# This file is a TIRx port of code from DeepGEMM
# (https://github.com/deepseek-ai/DeepGEMM @ 559d79fb), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for DeepGEMM's SM100 FP4 paged MQA logits kernel."""

from __future__ import annotations


import numpy as np

from examples.support import aligned_copy

from examples.example import Defect, Example, Fault, covering, warned
from . import program
from tirx_kernels.ported.deepgemm import paged_mqa_logits_fp4 as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run",
         "context_len", "context_step"}


def case(label, *, batch_size=1, next_n=1, max_num_pages=4, page_size=64, head_dim=128, num_heads=64, num_sms=1,
         logits_dtype="float32", varlen=False, indices_pair_stride=1, context_len=None, context_step=0):
    """Batch ``b`` has ``context_len - b * context_step`` keys (default: all pages full)."""
    return {"label": label, "batch_size": batch_size, "next_n": next_n, "max_num_pages": max_num_pages,
            "num_pages": max_num_pages, "page_size": page_size, "head_dim": head_dim, "num_heads": num_heads,
            "num_sms": num_sms, "logits_dtype": logits_dtype, "varlen": varlen,
            "indices_pair_stride": indices_pair_stride,
            "context_len": max_num_pages * page_size if context_len is None else context_len,
            "context_step": context_step}


# A query atom is one or two tokens; each task is one 256-key split, one 128-key tile per math warpgroup, through each
# warpgroup's eight-stage KV ring and its TMEM ring (two stages; one when the atom has 128 heads' columns: two tokens
# of 64 heads); the Q ring has three stages (an atom). The schedule is DeepGEMM's metadata (``_schedule``): an equal
# share of splits per CTA, from the context lengths.
# Upstream on both kernels asks for review of shared reads of never-written bytes when an atom has fewer than 128
# head rows: the Q scale buffers are padded to 128 elements and the in-place transposes read the padding. On the
# original Racecheck also reports the weights' generic read vs the next Q TMA (records/deepgemm_sm100_fp4_paged_mqa_logits/plan.md's change) where the Q ring
# wraps (4 or more atoms on a CTA).
_PADDING = {"racecheck": "review", "synccheck": "review", "racecheck-port": "review", "synccheck-port": "review"}
_PADDING_RACE = {**_PADDING, "racecheck": "error"}
_DEEP, _TMEM1, _IDLE, _ODD, _SPLIT = ("deep_b7_step40", "n2_h64_tmem1", "one_page_sm4", "next3_h32_bf16",
                                      "sm2_split_query")
_SMALL_CASES = (
    # One CTA: 7 one-token atoms (Q ring), 3 splits each (21 tasks: the KV and TMEM rings of each group), contexts
    # 768, 728, ..., 528 (the last split partial).
    {**case(_DEEP, batch_size=7, max_num_pages=12, context_step=40), "expected_verdicts": _PADDING_RACE},
    # Two-token atoms of 64 heads: one TMEM stage, filled 6 times a group.
    case(_TMEM1, batch_size=2, next_n=2, max_num_pages=12),
    # One 40-key page: warpgroup 1's tile lies past the context; CTAs 1-3 have no task.
    {**case(_IDLE, num_sms=4, context_len=40), "expected_verdicts": _PADDING},
    # Three tokens: two atoms a batch, the second one token (its Q box overhangs the last batch's tokens).
    {**case(_ODD, batch_size=2, next_n=3, num_heads=32, logits_dtype="bfloat16"), "expected_verdicts": _PADDING_RACE},
    # Varlen: batches paired by the indices (an atom of two batches), page size 32.
    case("varlen_pairs_d128", batch_size=4, varlen=True, indices_pair_stride=2, page_size=32, head_dim=128,
         max_num_pages=8, context_len=250, context_step=30),
    # Two CTAs over 9 splits: CTA 0 takes batch 0 and two splits of batch 1, CTA 1 the third split of batch 1 (its
    # start in the middle of a query) and batch 2.
    {**case(_SPLIT, batch_size=3, num_sms=2, max_num_pages=12, context_len=768), "expected_verdicts": _PADDING},
)
_CHECKER_CASES = _SMALL_CASES
# The benchmark at its real shape on 148 CTAs (16 queries of 128 pages, every key): page size 64 and 32.
_PRESSURE_CASES = (
    {**case("pressure_b16_mp128_ps64", batch_size=16, max_num_pages=128, num_sms=148), "expected_verdicts": _PADDING},
    {**case("pressure_b16_mp128_ps32_bf16", batch_size=16, max_num_pages=128, page_size=32, num_sms=148,
            logits_dtype="bfloat16"), "expected_verdicts": _PADDING},
)
_COST_CASES = tuple({**case(f"cost_ctx{n}", batch_size=2, max_num_pages=n // 64, num_sms=2),
                    "series": "keys", "size": n} for n in (1024, 2048, 4096))
# The source has no benchmark list: its largest test shapes (16 queries of 128 pages) are the benchmark cases.
_GPU_BENCH_CASES = tuple(c for c in original.CONFIGS if (c["batch_size"], c["max_num_pages"]) == (16, 128))
# The original's configurations that, with the frontiers, pressure and benchmark rows, take every value and every
# pair of page size (pages a tile) and context length (splits a query).
_GPU_ONLY = covering(original.CONFIGS, pairs=("page_size", "max_num_pages"),
                     covered=_CHECKER_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES,
                     view=lambda c: {k: c.get(k) for k in ("batch_size", "next_n", "max_num_pages", "num_heads",
                                                          "head_dim", "page_size", "logits_dtype", "varlen")})


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


def _schedule(lens, split_kv, num_sms):
    """DeepGEMM's ``get_paged_mqa_logits_metadata``: an equal share of 256-key splits per SM, as (atom, split)."""
    prefix = np.concatenate([[0], np.cumsum([(int(n) + split_kv - 1) // split_kv for n in lens])])
    share, extra = divmod(int(prefix[-1]), num_sms)
    rows = []
    for sm in range(num_sms + 1):
        start = sm * share + min(sm, extra)
        atom = int(np.searchsorted(prefix, start, side="right")) - 1
        rows.append((atom, start - int(prefix[atom])) if atom < len(lens) else (len(lens), 0))
    return np.array(rows, np.int32)


def _lens(config):
    """Batch ``b``'s context length (every token of the batch)."""
    return np.array([config["context_len"] - i * config["context_step"] for i in range(config["batch_size"])],
                    np.int32)


def _schedule_meta(config):
    """The checker's schedule: DeepGEMM's metadata over the atoms; varlen on one CTA, the whole atom
    stream."""
    spec = original._make_config(**_config(config))
    if spec.varlen:
        assert spec.num_sms == 1
        return np.array([(0, 0), (spec.batch_size, 0)], np.int32)
    atom = 2 if spec.next_n >= 2 else 1
    return _schedule(np.repeat(_lens(config), (spec.next_n + atom - 1) // atom), spec.split_kv, spec.num_sms)


def _no_wait(link, frontiers, count=1):
    """The take of ``link`` removed (its arguments still evaluated)."""
    return Fault(f"mk.take({link}, ", f"(lambda *_, **__: None)({link}, ", {f: "error" for f in frontiers}, count)


_FAULTS = {
    # ---- the change (S1 Q ring): the Q loader overwrites weights the math threads read through the generic proxy,
    # without fence.proxy.async ----
    "no_q_proxy_fence": Fault(
        """                if reuse:
                    # Port: the math threads' generic weight reads before the TMA overwrite (records/deepgemm_sm100_fp4_paged_mqa_logits/plan.md).
                    txl.ptx.fence.proxy.async_.shared__cta()
""",
        "",
        {_DEEP: "error"}),
    "no_q_empty_wait": _no_wait("q_empty", (_DEEP,)),
    # ---- S1 KV ring: the commit's release; the MMA warp's transposed KV scales read by tcgen05.cp without
    # fence.proxy.async after the generic stores, or without the other lanes' stores ordered before the copy ----
    "no_kv_empty_wait": _no_wait("kv_empty", (_DEEP,)),
    "no_scale_proxy_fence": Fault(
        """                            smem_sf_kv, [umma_group_idx, kv_stage_idx], sfkv_base[0]
                        )
                        txl.ptx.fence.proxy.async_.shared__cta()
""",
        """                            smem_sf_kv, [umma_group_idx, kv_stage_idx], sfkv_base[0]
                        )
""",
        {_DEEP: "error"}),
    "no_transpose_warp_sync": Fault("            txl.cuda.warp_sync()\n\n        def load_num_kv",
                                    "\n        def load_num_kv", {_DEEP: "error"}),
    # ---- S1 TMEM ring (two stages; one stage at two tokens of 64 heads): the release fence, the loads, teardown ----
    # The math threads release the accumulator without tcgen05.fence::before_thread_sync after their loads.
    "no_accumulator_fence": warned(Fault(
        """                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(tm_empty,""",
        """                        mk.give(tm_empty,""",
        {_DEEP: "error", _TMEM1: "error"}), 'W-tcgen'),
    "no_load_wait": Fault("txl.ptx.tcgen05.wait__ld.sync.aligned()\n", "pass\n", {_DEEP: "error"}),
    # The math warps' last TMEM loads before warp 0 deallocates.
    "no_dealloc_barrier": Fault("                txl.ptx.bar.sync(8, txl.uint32(num_math_threads))\n", "",
                                {_DEEP: "error"}),
    # ---- S3: a warp's logits columns declared one column short (the partial last split); the Q stage's TMA
    # completion (the one-token atom's overhanging box) ----
    "short_logits": Fault(
        '* txl.cast(logits_stride, "uint64") + 32])',
        '* txl.cast(logits_stride, "uint64") + 31])',
        {_DEEP: "error"}),
    "no_q_full_wait": _no_wait("q_full", (_ODD,), count=2),
    # ---- S2: a CTA without a task loads no Q stage and returns none ----
    "idle_cta_returns_q": Fault("weight_read(q_stage[0], has_q_stage[0])", "weight_read(q_stage[0])",
                                {_IDLE: "error"}),
    # ---- S6: a CTA's schedule ends in the middle of a query: Q returns with its last task there ----
    "split_end_keeps_q": Fault(
        'txl.And(state["cur_q"][0] == end_q_atom_idx, state["cur_kv"][0] == end_kv))',
        "txl.bool(False))", {_SPLIT: "error"}),
}


class DeepgemmSm100Fp4PagedMqaLogits(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = frozenset(['context_len', 'context_step'])
    small = _SMALL_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/deepgemm_sm100_fp4_paged_mqa_logits/plan.md).
    defects = (
        Defect('no fence.proxy.async before Q TMA overwrites generically read weights', kind='proxy', ptx='9.7.9.26.2', control='no_q_proxy_fence', upstream='racecheck'),
    )

    def checker_inputs(self, config):
        from tirx_harness.numsim.cases import TensorMap

        spec = original._make_config(**_config(config))
        b, n, heads, dim, page, pages = (spec.batch_size, spec.next_n, spec.num_heads, spec.head_dim, spec.page_size,
                                         spec.num_pages)
        atom = 2 if spec.varlen or n >= 2 else 1
        lens = _lens(config)
        rng = np.random.default_rng(spec.seed)
        q = aligned_copy(rng.integers(0, 256, (b * n * heads, dim // 2)).astype(np.uint8))
        kv = aligned_copy(rng.integers(0, 256, (pages, page, dim // 2)).astype(np.uint8))
        # Packed UE8M0 scale words (four block-32 exponents near 2^0).
        sf_q = aligned_copy(rng.integers(124, 130, (b * n, heads, 4)).astype(np.uint8).view(np.uint32).reshape(b * n, heads))
        sf_kv = aligned_copy(rng.integers(124, 130, (pages, page, 4)).astype(np.uint8).view(np.uint32).reshape(pages, page))
        weights = aligned_copy(rng.standard_normal((b * n, heads), dtype=np.float32))
        schedule = _schedule_meta(config)
        if spec.varlen:
            # Paired batches advance by two.
            indices = np.arange(b, dtype=np.int32) // spec.indices_pair_stride
        else:
            indices = np.zeros(b, np.int32)

        def tensor_map(base, shape, strides, box, dtype, swizzle=None):
            packed = "align8_packed" if dtype == "float4_e2m1fn" else None
            return TensorMap(base=base, dtype=dtype, global_shape=shape, global_strides=strides, box_shape=box,
                             element_strides=(1,) * len(shape), swizzle=swizzle, fill_mode="none",
                             fp4_shared_layout=packed).numpy()

        return {
            "batch_size": np.uint32(b),
            "logits_stride": np.uint32(spec.logits_stride),
            "block_table_stride": np.uint32(spec.max_num_pages),
            "context_lens_flat": np.repeat(lens, n).astype(np.int32),
            "logits_flat": np.zeros(b * n * spec.logits_stride, np.float32 if spec.logits_dtype == "float32" else np.uint16),
            "block_table_flat": np.tile(np.arange(spec.max_num_pages, dtype=np.int32), b),
            "indices": indices,
            "schedule_meta_flat": schedule.ravel(),
            "tensor_map_q": tensor_map(q, (dim, b * n * heads), (dim // 2,), (dim, atom * heads), "float4_e2m1fn", "64B"),
            "tensor_map_sf_q": tensor_map(sf_q, (heads, b * n), (heads * 4,), (heads, atom), "uint32"),
            "tensor_map_kv": tensor_map(kv, (dim, page, pages), (dim // 2, dim * page // 2), (dim, page, 1), "float4_e2m1fn",
                                        "64B"),
            "tensor_map_sf_kv": tensor_map(sf_kv, (page, pages), (page * 4,), (page, 1), "uint32"),
            "tensor_map_weights": tensor_map(weights, (heads, b * n), (heads * 4,), (heads, atom), "float32"),
        }

    def checker_options(self, config):
        return {"num_sm": config["num_sms"]}


EXAMPLE = DeepgemmSm100Fp4PagedMqaLogits()
