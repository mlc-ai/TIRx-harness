# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Compare independent reference and candidate processes on the same synthetic trajectory."""

import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

from .runtime import cache as C
from .runtime import model as M
from .synthetic import config, weights


def graph_step(call, cache):
    before = C.snapshot(cache)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()
    torch.cuda.current_stream().wait_stream(stream)
    C.restore(cache, before)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        logits = call()
    C.restore(cache, before)
    graph.replay()
    torch.cuda.synchronize()
    return logits.clone()


@torch.inference_mode()
def trajectory(role, output, rank, device):
    failures = []
    cfg = config()
    w = weights(cfg, rank, device)
    ref = M.FlashNextRank(cfg, w, rank, 4, device)
    for mode, q in (("decode", 1), ("verify", 4)):
        prompts = [[41, 73, 19, 107], [37, 53, 151]]
        plan = C.BlockPlan(2, q - 1, 1)
        cache = C.allocate_cache(cfg, 4, q - 1, plan.blocks_per_group, device)
        prefix_file = output / f"{mode}-prefix-{rank}.pt"
        if role == "reference":
            C.prefill(ref, cache, plan, prompts)
            torch.save({k: v.cpu() for k, v in cache.items()}, prefix_file)
        else:
            C.restore(cache, torch.load(prefix_file, map_location="cpu", weights_only=True))
        for step in range(2):
            queries = [[311 + 19 * b + 13 * step + j for j in range(q)] for b in range(2)]
            accepted = [1, 1] if q == 1 else [1, 3]
            prep = C.make_prepared(
                cfg, plan, [0, 1], queries, prompts, accepted if step else None, device
            )
            if role == "reference":
                call = M.FlashNextStep(ref, prep, cache, mode)
            else:
                from .solution import setup

                call = setup(
                    dict(
                        config=cfg.raw,
                        weights=w,
                        rank=rank,
                        world_size=4,
                        device=device,
                        prepared=prep,
                        cache=cache,
                        mode=mode,
                    )
                )
            logits = graph_step(call, cache)
            if logits.dtype != torch.float32 or logits.shape != (2 * q, cfg.vocab):
                raise AssertionError("Invalid full-vocabulary logits")
            observed = {"logits": logits, **cache}
            artifact = output / f"{mode}-{step}-{rank}.pt"
            if role == "reference":
                if not all(t.isfinite().all().item() for t in observed.values()):
                    raise AssertionError("Nonfinite reference output")
                torch.save({k: v.cpu() for k, v in observed.items()}, artifact)
            else:
                expected = torch.load(artifact, map_location="cpu", weights_only=True)
                if expected.keys() != observed.keys():
                    raise AssertionError("Cache view set differs")
                mismatches = []
                for key, actual in observed.items():
                    target = expected[key].to(device)
                    if actual.dtype != target.dtype or actual.shape != target.shape:
                        mismatches.append(f"{key}: shape or dtype differs")
                    elif not torch.equal(actual, target):
                        delta = (actual.float() - target.float()).abs()
                        mismatches.append(f"{key}: max_abs={delta.max().item():.8g}")
                if mismatches:
                    failures.append(
                        f"{mode} step {step} rank {rank}: {len(mismatches)} differing tensors; "
                        + ", ".join(mismatches[:3])
                    )
            for b in range(2):
                prompts[b].extend(queries[b][: accepted[b]])
            if rank == 0:
                print(role, mode, step, flush=True)
    all_failures = [None] * dist.get_world_size()
    dist.all_gather_object(all_failures, failures)
    if any(all_failures):
        raise AssertionError("\n".join(item for group in all_failures for item in group))


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Flash-Next requires four ranks")
        trajectory(sys.argv[1], Path(sys.argv[2]), rank, torch.device("cuda", rank))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
