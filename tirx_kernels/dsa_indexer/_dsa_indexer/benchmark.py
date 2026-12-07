# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""DSA signed, token-level indexer. Stable score ties prefer the larger token ID."""

import math
import secrets

import torch

from tirx_kernels.test._rubin import choose_device, config_from_env, run_benchmark

TASK_NAME = "rubin_dsa_indexer"


def default_config():
    return config_from_env(warmup=3, iters=30, trials=3)


def make_workloads(config=None):
    cases = []
    for length, budget, offset in (
        (65, 1, -1),
        (2049, 2048, 2045),
        (8192, 2048, 8064),
        (4097, 4096, 4093),
    ):
        for mode in ("signed", "ties", "range", "mantissa"):
            cases.append(
                dict(
                    suite="official" if mode == "signed" else "stress",
                    timed=mode == "signed",
                    id=f"{length}-{budget}-{mode}",
                    axes=dict(length=length, budget=budget, offset=offset, mode=mode),
                )
            )
    cases.append(
        dict(
            id="packed-mask",
            suite="stress",
            timed=False,
            check_replay_mutation=True,
            axes=dict(length=65, budget=3, offset=0, mode="packed"),
        )
    )
    for length, budget, mode in (
        (2049, 2048, "overflow"),
        (8192, 2048, "overflow"),
        (2049, 2048, "replay"),
        (8192, 2048, "replay"),
    ):
        cases.append(dict(
            id=f"{length}-{mode}", suite="stress", timed=False,
            check_replay_mutation=(mode == "replay"),
            axes=dict(length=length, budget=budget, offset=length, mode=mode),
        ))
    return cases


def make_inputs(entry, device):
    a = entry["axes"]
    gen = torch.Generator(device=device).manual_seed(secrets.randbits(63))

    def sample(shape):
        return torch.randint(-4, 5, shape, generator=gen, device=device).bfloat16()

    q, k, w = sample((16, 32, 128)), sample((a["length"], 128)), sample((16, 32)).float()
    if a["mode"] == "mantissa":
        q.zero_()
        q[:, 0, 0] = 1
        w.fill_(1)
        k.fill_(1)
        k[::2, 0] = 1 + 1 / 128
    if a["mode"] == "ties":
        k[1::2] = k[: len(k) // 2 * 2 : 2]
    if a["mode"] == "range":
        k.mul_(2**19)
        q.mul_(2**-19)
        w.mul_(2**12)
    if a["mode"] == "overflow":
        # Expected +/-2**127 is finite even though the double-ReLU rewrite overflows.
        q.zero_()
        k.zero_()
        w.zero_()
        q[:, 0, 0] = 1
        k[:, 0] = 1
        w[::2, 0] = 2.0**127
        w[1::2, 0] = -(2.0**127)
    qp, kp = [torch.tensor([0, n], device=device, dtype=torch.int32) for n in (len(q), len(k))]
    offsets = torch.tensor([a["offset"]], device=device, dtype=torch.int64)
    if a["mode"] == "packed":
        qp = qp.new_tensor([0, 3, 3, 11, 16])
        kp = kp.new_tensor([0, 5, 9, 14, len(k)])
        offsets = offsets.new_tensor([-2, 0, 0, 1])
    return q, k, w, qp, kp, offsets, a["budget"]


def mutate_replay_inputs(args):
    """Change one metadata tensor at a time, preserving all bound GPU addresses."""
    q, k, _, qp, kp, offsets, budget = args
    if len(offsets) == 1:
        # Exercise copy, drop-one and histogram paths across calls of a single graph.
        for offset in (-1, budget - 5, len(k) - 1):
            offsets.fill_(offset)
            yield f"offset={offset}"
    else:
        qp.copy_(qp.new_tensor([0, 1, 6, 13, len(q)]))
        yield "new query segment boundaries"
        kp.copy_(kp.new_tensor([0, 9, 15, 32, len(k)]))
        yield "new key segment boundaries"
        offsets.copy_(offsets.new_tensor([6, -3, 2, 18]))
        yield "new causal offsets"


def baseline(q, k, w, qp, kp, offsets, budget):
    from .tiled import run

    return run(q, k, w, qp, kp, offsets, budget)


def reference(q, k, w, qp, kp, offsets, budget):
    ids = torch.full((len(q), budget), -1, device=q.device, dtype=torch.int32)
    values = torch.full_like(ids, -math.inf, dtype=torch.float32)
    query_ptr, key_ptr = qp.tolist(), kp.tolist()
    for seg, offset in enumerate(offsets.tolist()):
        start, stop = query_ptr[seg : seg + 2]
        seg_keys = k[key_ptr[seg] : key_ptr[seg + 1]].double()
        dots = q[start:stop].double() @ seg_keys.T
        scores = (dots.relu() * w[start:stop].double()[:, :, None]).sum(1)
        for row in range(stop - start):
            count = min(max(offset + row + 1, 0), len(seg_keys))
            rank = scores[row, :count].flip([0]).argsort(descending=True, stable=True)
            selected = (count - 1 - rank[:budget]).sort().values
            ids[start + row, : len(selected)] = selected.int()
            values[start + row, : len(selected)] = scores[row, selected].float()
    return ids, values


def compare(got, ref, *args):
    failure = (False, math.inf, math.inf, math.inf, 0.0, "indices, scores or padding differ")
    if len(got) != 2 or any(
        g.shape != r.shape or g.device != r.device or g.dtype != r.dtype for g, r in zip(got, ref)
    ):
        return failure
    ids, scores = got
    if not torch.equal(ids, ref[0]) or not torch.equal(torch.isneginf(scores), ids == -1):
        return failure
    # FP32 head accumulation differs from the FP64 oracle under in-place perturbation.
    if not torch.allclose(scores[ids >= 0], ref[1][ids >= 0], rtol=8e-6, atol=0.002):
        return failure
    return True, 0.0, 0.0, 0.0, 1.0, "ok"


def tirx_prepare(solution, q, k, w, qp, kp, offsets, budget):
    shape = (len(q), budget)
    data = dict(
        q=q,
        k=k,
        w=w,
        cu_q=qp,
        cu_k=kp,
        offsets=offsets,
        ids=torch.empty(shape, dtype=torch.int32, device=q.device),
        scores=torch.empty(shape, dtype=torch.float32, device=q.device),
    )
    return solution.setup(data, budget), data


def tirx_run(call, data):
    call()
    return data["ids"], data["scores"]


def run_suite(*, candidate_fn, candidate_prepare_fn, compare_baseline=False, config=None, workloads=None):
    cfg = config or default_config()
    return run_benchmark(
        name=TASK_NAME,
        workloads=make_workloads(cfg) if workloads is None else workloads,
        make_inputs=make_inputs,
        baseline_fn=baseline if compare_baseline else None,
        reference_fn=reference,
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
        group_axis="length",
        replay_mutator=mutate_replay_inputs,
        graph_replay=True,
        require_all_cases=True,
        check_input_dependence=True,
        check_after_timing=True,
    )
