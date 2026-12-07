# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Flash-Next cache."""

from __future__ import annotations

import torch

from .model import BF16, F32, GROUP_ATTN, GROUP_PLE, GROUP_RAW, FlashNextConfig, FlashNextStep, gdn_group, view_names

ATTN_BLOCK = 832
_PAD_ELEMS = 64

def ring_capacity(cfg: FlashNextConfig, num_spec: int) -> int:
    span = cfg.idx_ratio + num_spec
    return -(-span // cfg.idx_ratio) * cfg.idx_ratio

def view_shapes(cfg: FlashNextConfig, world: int, num_spec: int) -> dict:
    kh, vh = cfg.lin_k_heads // world, cfg.lin_v_heads // world
    conv_dim = 2 * kh * cfg.lin_k_dim + vh * cfg.lin_v_dim
    shapes = {}
    for key, name in view_names(cfg).items():
        i, kind = key
        if kind == "conv":
            shapes[key] = ((cfg.conv_kernel - 1 + num_spec, conv_dim), BF16, gdn_group(i))
        elif kind == "ssm":
            shapes[key] = ((vh, cfg.lin_v_dim, cfg.lin_k_dim), F32, gdn_group(i))
        elif kind == "ple":
            shapes[key] = ((cfg.ple_state_len + num_spec, cfg.hc_hidden), BF16, GROUP_PLE)
        elif kind == "raw":
            shapes[key] = ((ring_capacity(cfg, num_spec), 1, cfg.idx_dim + 12), BF16, GROUP_RAW)
        elif kind == "cmp":
            shapes[key] = ((ATTN_BLOCK // cfg.idx_ratio, 1, cfg.idx_dim), BF16, GROUP_ATTN)
        elif kind == "kv":
            shapes[key] = ((1, ATTN_BLOCK, 2 * cfg.head_dim), BF16, GROUP_ATTN)
    return shapes

def allocate_cache(cfg: FlashNextConfig, world: int, num_spec: int, blocks_per_group: list, device) -> dict:

    cache = {}
    names = view_names(cfg)
    for key, (inner, dtype, group) in view_shapes(cfg, world, num_spec).items():
        n = int(blocks_per_group[group])
        per = 1
        for d in inner:
            per *= d
        stride0 = per + _PAD_ELEMS
        storage = torch.zeros(n * stride0, dtype=dtype, device=device)
        strides = [stride0]
        acc = per
        for d in inner:
            acc //= d
            strides.append(acc)
        cache[names[key]] = storage.as_strided((n, *inner), strides)
    return cache

def cache_tensors(cache: dict) -> list:
    return [cache[k] for k in sorted(cache)]

def snapshot(cache: dict) -> dict:
    return {k: v.clone() for k, v in cache.items()}

def restore(cache: dict, saved: dict) -> None:
    for k, v in cache.items():
        v.copy_(saved[k])

class BlockPlan:

    def __init__(self, num_reqs: int, num_spec: int, attn_blocks_per_req: int):
        self.num_reqs = num_reqs
        self.num_spec = num_spec
        self.attn_blocks = attn_blocks_per_req
        slots = 1 + num_spec
        self.tables = []
        for g in range(4):
            self.tables.append(
                torch.arange(1, 1 + num_reqs * slots, dtype=torch.int32).view(num_reqs, slots)
            )
        self.tables.append(torch.arange(1, 1 + num_reqs, dtype=torch.int32).view(num_reqs, 1))
        self.tables.append(
            torch.arange(1, 1 + num_reqs * attn_blocks_per_req, dtype=torch.int32).view(num_reqs, attn_blocks_per_req)
        )
        self.blocks_per_group = [int(t.max()) + 1 for t in self.tables]

    def rows(self, reqs) -> list:
        idx = torch.as_tensor(list(reqs), dtype=torch.long)
        return [t[idx] for t in self.tables]

def make_prepared(
    cfg: FlashNextConfig,
    plan: BlockPlan,
    reqs: list,
    query_tokens: list,
    prefix_tokens: list,
    num_accepted: list | None,
    device,
) -> dict:

    lens = [len(q) for q in query_tokens]
    starts = [len(p) for p in prefix_tokens]
    tokens = torch.tensor([t for q in query_tokens for t in q], dtype=torch.int32)
    positions = torch.tensor([s + j for s, n in zip(starts, lens) for j in range(n)], dtype=torch.int64)
    qsl = torch.zeros(len(lens) + 1, dtype=torch.int32)
    qsl[1:] = torch.cumsum(torch.tensor(lens, dtype=torch.int32), 0)
    seq_lens = torch.tensor([s + n for s, n in zip(starts, lens)], dtype=torch.int32)
    tables = plan.rows(reqs)
    bt5 = tables[GROUP_ATTN]
    req_of_tok = torch.repeat_interleave(torch.arange(len(lens)), torch.tensor(lens))
    kv_slots = bt5[req_of_tok, positions // ATTN_BLOCK].long() * ATTN_BLOCK + positions % ATTN_BLOCK
    slot_mappings = torch.full((6, tokens.numel()), -1, dtype=torch.int64)
    slot_mappings[GROUP_ATTN] = kv_slots
    prepared = {
        "tokens": tokens,
        "positions": positions,
        "query_start_loc": qsl,
        "seq_lens": seq_lens,
        "slot_mappings": slot_mappings,
        "prior_num_accepted": torch.tensor(num_accepted or [1] * len(lens), dtype=torch.int32),
        "logits_indices": torch.arange(tokens.numel(), dtype=torch.int64),
        "cu_num_logits": qsl.clone(),
    }
    for g, t in enumerate(tables):
        prepared[f"block_table_{g}"] = t
    out = {k: v.to(device) for k, v in prepared.items()}
    out["prefix_token_ids"] = [torch.tensor(p, dtype=torch.int64) for p in prefix_tokens]
    return out

@torch.inference_mode()
def prefill(model, cache: dict, plan: BlockPlan, prompts: list, chunk: int = 2048) -> list:

    dev = model.device
    outs = []
    for r, prompt in enumerate(prompts):
        done = 0
        step = chunk or len(prompt)
        last = None
        while done < len(prompt):
            piece = prompt[done : done + step]
            prepared = make_prepared(model.cfg, plan, [r], [piece], [prompt[:done]], None, dev)
            prepared["logits_indices"] = torch.tensor([len(piece) - 1], device=dev)
            has_init = torch.tensor([1.0 if done else 0.0], device=dev)
            last = FlashNextStep(model, prepared, cache, "prefill", has_initial=has_init)()
            done += len(piece)
        outs.append(last)
    return outs
