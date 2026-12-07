# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Grouped QSA, with hidden-state index projection and raw prefix cache as inputs."""

import secrets

import torch

from tirx_kernels.test._rubin import (
    choose_device,
    compare_attention_rows,
    config_from_env,
    run_benchmark,
)
from . import baseline as native
from .ops import reference

TASK_NAME = "rubin_qsa_prefill"


def default_config():
    return config_from_env(warmup=3, iters=30, trials=3)


def make_workloads(config=None):
    cases = []
    for prefix, rows, budget, mode in (
        (0, 7, 2048, "short_tail"),
        (0, 2113, 2048, "regular"),
        (8059, 128, 2048, "regular"),
        (61, 8, 16, "regular"),
        (4093, 8, 2048, "regular"),
        (2051, 33, 2048, "regular"),
        (97, 13, 16, "discrete"),
        (4093, 8, 2048, "ties"),
        (61, 8, 16, "cutoff"),
        (2053, 8, 2048, "cutoff"),
        (61, 8, 16, "pool_cancellation"),
        (2053, 8, 2048, "pool_cancellation"),
        (4093, 8, 2048, "split_cancellation"),
        (61, 7, 16, "range"),
        (29, 7, 2048, "mantissa"),
    ):
        cases.append(
            dict(
                id=f"{prefix}-{rows}-{mode}",
                suite="official" if mode == "regular" else "stress",
                timed=mode == "regular",
                axes=dict(prefix=prefix, rows=rows, budget=budget, mode=mode),
            )
        )
    return cases


def make_inputs(entry, device):
    a = entry["axes"]
    prefix, rows = a["prefix"], a["rows"]
    length = prefix + rows
    gen = torch.Generator(device=device).manual_seed(secrets.randbits(63))

    def sample(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=gen)

    hidden, proj = sample(rows, 2560).round(), sample(640, 2560).round()
    raw, qw, kw = sample(prefix, 128), sample(128) / 8, sample(128) / 8
    phase = torch.arange(length, device=device)[:, None] * 1e7 ** (
        -torch.arange(32, device=device) / 32
    )
    phase = torch.cat([phase, phase], -1)
    cos, sin = phase.cos().bfloat16(), phase.sin().bfloat16()
    q, k, v = sample(rows, 24, 256), sample(length, 2, 256), sample(length, 2, 256)
    if a["mode"] == "ties":
        proj.zero_()
    if a["mode"] == "discrete":
        proj.zero_()
        proj[:512, 0] = 1
        hidden[:, 0] = 1
        raw.fill_(-1)
        raw[::8] = 8
        sin.zero_()
        cos.fill_(1)
        q.zero_()
        # Values identify visible token positions under uniform attention.
        v.zero_()
        ids = torch.arange(length, device=device)
        v[ids, :, ids % 256] = 1
    if a["mode"] == "cutoff":
        # Two groups straddle the last slot by less than one FP32 score ULP.
        hidden.zero_()
        hidden[:, 0] = 1
        proj.zero_()
        proj[:2, 0] = 1
        proj[2, 0] = 2**-14
        qw.zero_()
        kw.zero_()
        sin.zero_()
        cos.fill_(1)
        raw.zero_()
        raw[:, 0] = -1
        disputed = 4 * (a["budget"] // 4 - 1)
        raw[:disputed, :2] = 1
        raw[disputed:disputed + 8, 0] = 1
        raw[disputed:disputed + 4, 2] = -(2**-14)
        raw[disputed + 4:disputed + 8, 2] = 2**-14
        q.zero_()
        k.zero_()
        v.zero_()
        v[disputed:disputed + 4] = -1
        v[disputed + 4:disputed + 8] = 1
    if a["mode"] == "pool_cancellation":
        hidden.zero_()
        hidden[:, 0] = 1
        proj.zero_()
        proj[0, 0] = 1
        qw.zero_()
        kw.zero_()
        sin.zero_()
        cos.fill_(1)
        raw.zero_()
        raw[:, 0] = -1
        disputed = 4 * (a["budget"] // 4 - 1)
        raw[:disputed, 0] = 1
        # Sequential FP32 computes zero for the lower-ID group; FP64 gives 0.25.
        # The next group has a small, definite positive score.
        raw[disputed:disputed+4, 0] = raw.new_tensor([2**28, 1, -(2**28), 0])
        raw[disputed+4:disputed+8, :2] = 1
        q.zero_()
        k.zero_()
        v.zero_()
        v[disputed:disputed+4] = -1
        v[disputed+4:disputed+8] = 1
    if a["mode"] == "split_cancellation":
        # The first 2048 tokens win tied scores. The numerator is +1 after
        # cross-tile cancellation. A BF16 split numerator can erase it.
        proj.zero_()
        q.zero_()
        k.zero_()
        v.zero_()
        v[:128] = 1
        v[0] = 2
        v[1024:1152] = -1
        v[:128].mul_(4)
        v[1024:1152].mul_(4)
        v[0] = 5
    if a["mode"] == "mantissa":
        q.fill_(32)
        k.fill_(1)
        k[1::2] = 1 + 1 / 128
        v.fill_(-1)
        v[1::2] = 1
    if a["mode"] == "range":
        q.mul_(2**18)
        k.mul_(2**-18)
    return hidden, proj, raw, qw, kw, cos, sin, q, k, v, a["budget"]


def tirx_prepare(solution, *args):
    names = ("hidden", "projection", "prefix_keys", "qw", "kw", "cos", "sin", "q", "k", "v")
    data = dict(zip(names, args[:-1], strict=True))
    data["output"] = torch.empty_like(data["q"])
    data["new_keys"] = data["q"].new_empty(len(data["q"]), 128)
    return solution.setup(data, args[-1]), data


def tirx_run(call, data):
    call()
    return data["output"], data["new_keys"]


def compare(got, ref, *args):
    if len(got) != 2 or any(
        g.shape != r.shape or g.dtype != r.dtype or g.device != r.device for g, r in zip(got, ref)
    ):
        return False, float("inf"), float("inf"), float("inf"), 0.0, "wrong outputs"
    if not torch.equal(got[1], ref[1]):
        return False, float("inf"), float("inf"), float("inf"), 0.0, "raw cache update differs"
    return compare_attention_rows(got[0], ref[0])


def oracle(*args):
    out, keys = reference(*args)
    return out.bfloat16(), keys


def run_suite(*, candidate_fn, candidate_prepare_fn, compare_baseline=False, config=None, workloads=None):
    cfg = config or default_config()
    return run_benchmark(
        name=TASK_NAME,
        workloads=make_workloads(cfg) if workloads is None else workloads,
        make_inputs=make_inputs,
        baseline_fn=native.run if compare_baseline else None,
        baseline_prepare_fn=native.prepare if compare_baseline else None,
        reference_fn=oracle,
        compare_fn=compare,
        candidate_fn=candidate_fn,
        candidate_prepare_fn=candidate_prepare_fn,
        device=choose_device(cfg.device),
        warmup=cfg.warmup,
        iters=cfg.iters,
        trials=cfg.trials,
        atol=0.0,
        rtol=0.0,
        required_matched_ratio=1.0,
        group_axis="prefix",
        static_inputs=(1, 3, 4, 5, 6),
        graph_replay=True,
        require_all_cases=True,
        check_input_dependence=True,
        check_after_timing=True,
    )
