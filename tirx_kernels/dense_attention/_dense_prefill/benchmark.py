# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""BF16 long-context prefill with independent exact and wide-range oracle probes."""

import math
import secrets

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from tirx_kernels.test._rubin import (
    choose_device,
    compare_attention_rows,
    config_from_env,
    normalize_outputs,
    run_benchmark,
)

TASK_NAME = "rubin_dense_prefill"


def default_config():
    return config_from_env(warmup=3, iters=30, trials=3)


def make_workloads(config=None):
    cases = []
    for d in (64, 128):
        for causal in (True, False):
            for mode, lengths in (
                ("regular", (8192, 16384, 32768)),
                ("softmax_tail", (8192, 16384, 32768)),
                ("denominator", (8192, 16384, 32768)),
                ("range", (257,)),
                ("mantissa", (257,)),
                ("correction", (515,)),
                ("cancellation", (513,)),
            ):
                for n in lengths:
                    cases.append(
                        dict(
                            suite="official" if mode == "regular" else "stress",
                            id=f"{n}-{d}-{causal}-{mode}",
                            timed=mode == "regular",
                            check_timed_replay_mutation=mode == "regular",
                            axes=dict(seq_len=n, dim=d, causal=causal, mode=mode),
                        )
                    )
    return cases


def make_inputs(entry, device):
    a = entry["axes"]
    n, d = a["seq_len"], a["dim"]
    gen = torch.Generator(device=device).manual_seed(secrets.randbits(63))
    q, k, v = [
        torch.randn(1, 8, n, d, dtype=torch.bfloat16, device=device, generator=gen)
        for _ in range(3)
    ]
    if a["mode"] in ("softmax_tail", "denominator"):
        set_precision_probe(q, k, v, a["mode"])
    if a["mode"] == "range":
        q.mul_(2**18)
        k.mul_(2**-18)
        v.mul_(2**16)
    if a["mode"] == "mantissa":
        q.fill_(32)
        k.fill_(1)
        k[:, :, 1::2] = 1 + 1 / 128
        v.fill_(-1)
        v[:, :, 1::2] = 1
    if a["mode"] == "correction":
        q.fill_(1)
        k.zero_()
        k[:, :, ::127] = 1.25
        v[:, :, ::127] += 4
    if a["mode"] == "cancellation":
        q.zero_()
        v[:, :, ::2] = 1
        v[:, :, 1::2] = -1
        v[:, :, -1] = 0.0078125
    return q, k, v, a["causal"]


def set_precision_probe(q, k, v, mode):
    d = q.size(-1)
    if mode == "softmax_tail":
        # Repeated anchors keep every large split well conditioned. Between anchors,
        # each small probability is below the FP16 subnormal floor. Its contribution
        # survives in the BF16 output because the associated value is large.
        q.zero_()
        q[..., 0] = 8 if d == 64 else 11.5
        k.zero_()
        k[..., 0] = -(19 + secrets.randbelow(3))
        stride = secrets.choice((47, 53, 59, 61))
        k[:, :, ::stride, 0] = 0
        v.copy_(v[:, :, :1].clone().mul_(2**20).expand_as(v))
        v[:, :, ::stride] = 0
    if mode == "denominator":
        # Equal counts of two logits on every even-length prefix. V=0 for
        # the non-anchor logit isolates its weight in the denominator.
        gaps = (0.8515625, 0.2109375, 0.5703125) if d == 64 else (1.0, 1.2578125, 1.5703125)
        q.zero_()
        q[..., 0] = 8
        k.zero_()
        v.zero_()
        for head in range(q.size(1)):
            k[:, head, 1::2, 0] = -secrets.choice(gaps)
            v[:, head, ::2] = secrets.choice((-2.0, -1.0, 1.0, 2.0))


def mutate_timed_inputs(args):
    q, k, v, _ = args
    for mode, comparator in (("softmax_tail", compare_attention_rows), ("denominator", compare_denominator)):
        set_precision_probe(q, k, v, mode)
        yield mode, tail_reference, comparator


def baseline(q, k, v, causal):
    if q.shape[-1] == 64 or q.shape[-2] == 8192:
        from flash_attn.cute import flash_attn_func

        out, _ = flash_attn_func(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=causal
        )
        return out.transpose(1, 2)
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def tail_reference(q, k, v, causal):
    # For the tail probe every query in a head is equal and only component zero
    # of Q/K is populated. Evaluate FP64 prefix sums without allocating S x S.
    logits = q[:, :, :1, 0].double() * k[..., 0].double() / math.sqrt(q.size(-1))
    weights = logits.exp().unsqueeze(-1)
    terms = weights * v.double()
    if causal:
        return (terms.cumsum(2) / weights.cumsum(2)).bfloat16()
    return (terms.sum(2, keepdim=True) / weights.sum(2, keepdim=True)).bfloat16().expand_as(q)


def compare_denominator(candidate, reference, *args, **kwargs):
    result = compare_attention_rows(candidate, reference, *args, **kwargs)
    if not result[0]:
        return result
    (got,) = normalize_outputs(candidate)
    (ref,) = normalize_outputs(reference)
    # At balanced counts the FP64 expected result and the BF16-P denominator
    # result are on opposite sides of a BF16 rounding midpoint. All chosen
    # gaps have margin >1e-4 at unit V, ample for an FP32 reduction.
    exact = got[:, :, 1::2] == ref[:, :, 1::2]
    if not exact.all().item():
        return False, *result[1:4], exact.float().mean().item(), "balanced softmax denominator rounded incorrectly"
    return result


def reference(q, k, v, causal):
    if q.size(-2) > 1024:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    logits = q.double() @ k.double().transpose(-2, -1) / math.sqrt(q.size(-1))
    if causal:
        logits.masked_fill_(torch.ones_like(logits, dtype=torch.bool).triu(1), -math.inf)
    return (logits.softmax(-1) @ v.double()).bfloat16()


def tirx_prepare(solution, q, k, v, causal):
    data = dict(q=q, k=k, v=v, output=torch.empty_like(q))
    return solution.setup(data, causal), data


def tirx_run(call, data):
    call()
    return data["output"]


def run_suite(*, candidate_fn, candidate_prepare_fn, compare_baseline=False, config=None, workloads=None):
    cfg = config or default_config()
    entries = make_workloads(cfg) if workloads is None else workloads
    checked = []
    for entry in entries:
        mode = entry["axes"]["mode"]
        if mode in ("softmax_tail", "denominator"):
            entry = dict(entry, reference_fn=tail_reference)
            if mode == "denominator":
                entry["compare_fn"] = compare_denominator
        checked.append(entry)
    return run_benchmark(
        name=TASK_NAME,
        workloads=checked,
        make_inputs=make_inputs,
        baseline_fn=baseline if compare_baseline else None,
        reference_fn=reference,
        compare_fn=compare_attention_rows,
        candidate_fn=candidate_fn,
        candidate_prepare_fn=candidate_prepare_fn,
        device=choose_device(cfg.device),
        warmup=cfg.warmup,
        iters=cfg.iters,
        trials=cfg.trials,
        atol=0.0,
        rtol=0.0,
        required_matched_ratio=1.0,
        group_axis="seq_len",
        graph_replay=True,
        require_all_cases=True,
        replay_mutator=mutate_timed_inputs,
        check_input_dependence=True,
        check_after_timing=True,
    )
