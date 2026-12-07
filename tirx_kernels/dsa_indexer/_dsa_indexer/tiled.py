# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""BF16 tensor-core scoring and deterministic, segment-local TopK on Rubin."""

import torch
import triton
import triton.language as tl


@triton.jit
def _score_tiles(
    Q,
    K,
    W,
    QP,
    KP,
    OFF,
    SCORES,
    IDS,
    VALUES,
    NUM_KEYS: tl.constexpr,
    SEGMENTS: tl.constexpr,
    TILE: tl.constexpr,
    TOP_ONE: tl.constexpr,
):
    row = tl.program_id(0)
    token = tl.program_id(1) * TILE + tl.arange(0, TILE)
    head = tl.arange(0, 32)
    dim = tl.arange(0, 128)
    segment = 0
    for j in tl.static_range(1, SEGMENTS):
        segment += (row >= tl.load(QP + j)).to(tl.int32)
    query_start = tl.load(QP + segment)
    key_start = tl.load(KP + segment)
    key_end = tl.load(KP + segment + 1)
    visible = (token < key_end - key_start) & (token <= tl.load(OFF + segment) + row - query_start)
    q = tl.load(Q + (row * 32 + head[:, None]) * 128 + dim[None, :])
    k = tl.load(K + (key_start + token[:, None]) * 128 + dim[None, :], visible[:, None], 0)
    weights = tl.load(W + row * 32 + head)
    score = tl.where(
        visible,
        tl.sum(tl.maximum(tl.dot(q, tl.trans(k)), 0.0) * weights[:, None], axis=0),
        -float("inf"),
    )
    if TOP_ONE:
        best = tl.max(score, 0)
        idx = tl.max(tl.where(visible & (score == best), token, -1), 0)
        tl.store(IDS + row, idx)
        tl.store(VALUES + row, best)
    else:
        tl.store(SCORES + row * NUM_KEYS + token, score, token < NUM_KEYS)


@triton.jit
def _select_sorted_ids(
    SCORES, IDS, VALUES, NUM_KEYS: tl.constexpr, BUDGET: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    token = tl.arange(0, BLOCK)
    score = tl.load(SCORES + row * NUM_KEYS + token, token < NUM_KEYS, -float("inf"))
    if NUM_KEYS == BUDGET + 1:
        # At most one visible ID needs dropping. When all are visible, the
        # smaller ID loses the tie for the lowest score.
        needs_drop = tl.sum((score != -float("inf")).to(tl.int32), 0) > BUDGET
        worst = tl.min(tl.where(token < NUM_KEYS, score, float("inf")), 0)
        drop = tl.min(tl.where((score == worst) & (token < NUM_KEYS), token, NUM_KEYS), 0)
        selected = (score != -float("inf")) & (~needs_drop | (token != drop))
        slot = token - (needs_drop & (token > drop)).to(tl.int32)
        tl.store(IDS + row * BUDGET + slot, token, selected)
        tl.store(VALUES + row * BUDGET + slot, score, selected)
        missing = (token >= tl.sum(selected.to(tl.int32), 0)) & (token < BUDGET)
        tl.store(IDS + row * BUDGET + token, -1, missing)
        tl.store(VALUES + row * BUDGET + token, -float("inf"), missing)
        return
    ranked = tl.sort(score, descending=True)
    threshold = tl.sum(tl.where(token == BUDGET - 1, ranked, 0.0), 0)
    above = score > threshold
    at_cutoff = (score == threshold) & (score != -float("inf"))
    num_above = tl.sum(above.to(tl.int32), 0)
    take = above | (
        at_cutoff
        & (
            tl.cumsum(at_cutoff.to(tl.int32), 0)
            > tl.sum(at_cutoff.to(tl.int32), 0) - (BUDGET - num_above)
        )
    )
    slot = tl.cumsum(take.to(tl.int32), 0) - 1
    tl.store(IDS + row * BUDGET + slot, token, take)
    tl.store(VALUES + row * BUDGET + slot, score, take)
    missing = (token >= tl.sum(take.to(tl.int32), 0)) & (token < BUDGET)
    tl.store(IDS + row * BUDGET + token, -1, missing)
    tl.store(VALUES + row * BUDGET + token, -float("inf"), missing)


def run(q, k, weights, query_ptr, key_ptr, offsets, budget):
    row, num_keys = len(q), len(k)
    top_one = budget == 1 and num_keys <= 128
    ids = torch.empty((row, budget), device=q.device, dtype=torch.int32)
    vals = torch.empty_like(ids, dtype=torch.float32)
    scores = vals if top_one else torch.empty((row, num_keys), device=q.device)
    block = 64 if num_keys == budget + 1 else 128
    _score_tiles[(row, triton.cdiv(num_keys, block))](
        q,
        k,
        weights,
        query_ptr,
        key_ptr,
        offsets,
        scores,
        ids,
        vals,
        num_keys,
        len(offsets),
        block,
        top_one,
    )
    if not top_one:
        _select_sorted_ids[(row,)](
            scores, ids, vals, num_keys, budget, triton.next_power_of_2(max(num_keys, budget))
        )
    return ids, vals
