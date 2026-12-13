# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ 7b5327b32907b9dd21d85a393d62f9573d7f0116), Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Persistent block-scaled interleaved-SwiGLU GEMM validation matrices: the released configurations that change the
synchronization, tails, every ring reused on one CTA (pair, cluster), the benchmark's per-CTA work, the benchmark
shapes."""

from contextlib import contextmanager

import numpy as np

from examples.example import warned, META, Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.cudnn.swiglu import dense_blockscaled_gemm_persistent_swiglu_interleaved_quant as original


@contextmanager
def _active_clusters(module, case):
    """``clusters``: the active-cluster count the launch plan assumes for the case's cluster size (the module's
    ``_MAX_ACTIVE_CLUSTERS``, a 148-SM occupancy table), set while the kernel is built. One cluster takes every
    item: the static schedule's deepest reuse."""
    count = case.get("clusters")
    if count is None:
        yield
        return
    table = module._MAX_ACTIVE_CLUSTERS
    size = case["cluster_shape_mn"][0] * case["cluster_shape_mn"][1]
    module._MAX_ACTIVE_CLUSTERS = {**table, size: count}
    clear = getattr(module._make_kernel, "cache_clear", lambda: None)
    clear()
    try:
        yield
    finally:
        module._MAX_ACTIVE_CLUSTERS = table
        clear()


_BY_LABEL = {c["label"]: c for c in original.CONFIGS + original.BENCH_CONFIGS}


def _one_cluster(label, base, **shape):
    return dict(_BY_LABEL[base], **shape, clusters=1, label=label)


def _synchronization(case):
    """The parameters that change the synchronization: tile (CTA pair, accumulator and staging stages), cluster
    (multicast masks, arrival counts), input ring depth and K tile, the SFC (fp8 C) and AMAX (fp4 in, bf16 C)
    epilogues, the TMA boxes (majors, AB12 and C widths)."""
    _, k_tile, c_stages, ab_stages = original._stage_parameters(case)
    return {"tile": tuple(case["mma_tiler_mn"]), "cluster": tuple(case["cluster_shape_mn"]),
            "ab_stages": ab_stages, "c_stages": c_stages, "k_tile": k_tile,
            "sfc": case["c_dtype"].startswith("float8_"),
            "amax": case["ab_dtype"] == "float4_e2m1fn" and case["c_dtype"] == "bfloat16",
            "a_major": case["a_major"], "b_major": case["b_major"], "c_major": case["c_major"],
            "ab12_bits": original._dtype_bits(case["ab12_dtype"]), "c_bits": original._dtype_bits(case["c_dtype"])}


# The original's extra cases (tails, N 192, SFC, AMAX, batch 2), and the pairwise cases that, with them, take every
# value of the synchronization parameters and every pair of tile, cluster, SFC and AMAX (example.covering).
_EXTRAS = tuple(dict(c) for c in original.CONFIGS if not c["label"].startswith("pair_"))
_RELEASED = _EXTRAS + covering(original.CONFIGS, pairs=("tile", "cluster", "sfc", "amax"), covered=_EXTRAS,
                               view=_synchronization)

_SMALL_CASES = _RELEASED + (
    # A 4x4 cluster of pairs over 2x2 tiles: 12 of its 16 CTAs are past M or N (empty boxes; they still load,
    # multicast and arrive). No released configuration has CTAs past M or N.
    dict(_BY_LABEL["pair_m512_n512_k256_e4_e8v32_f16_f32_kk_m_t256x128_c4x4_sf32_l1"], M=256, N=256,
         label="c4x4_past_m_n"),
    # One CTA (t128x128, AMAX: the release joins the four warps), 6 items of 2 K blocks: 12 K blocks on 4 input
    # stages, 6 items on 2 accumulator stages, 12 AB12 stores on 4 staging stages, 12 C stores on 2.
    _one_cluster("one_cta_t128x128_amax_6_items", "amax_m272_n320_k320_f4_e4v16_bf16_bf16_kk_m_t128x128_c1x1_sf32_l1",
                 M=768, N=128, K=512),
    # One pair (t256x256, one accumulator stage, SFC), 3 items of 2 K blocks: 6 K blocks on 2 stages, 3 items on 1,
    # 12 AB12 stores on 4, 12 C stores on 4.
    _one_cluster("one_pair_t256x256_sfc_3_items", "pair_m512_n1024_k256_e4_e8v32_f32_e5_kk_n_t256x256_c2x1_vf32_l1",
                 M=256, N=768, K=256),
    # One pair (t256x128, two accumulator stages), 6 items (batch 2) of 4 K blocks: 24 K blocks on 5 stages, 6 items
    # on 2, 12 AB12 stores on 4, 12 C stores on 2.
    _one_cluster("one_pair_t256x128_6_items", "cta2_l2_m256_n256_k256_e4_e8v32_bf16_bf16_kk_m_t256x128_c2x1_sf32_l2",
                 M=256, N=384, K=512),
    # One 4x4 cluster of pairs (t256x128), 5 items of 6 K blocks a CTA: 30 K blocks on 5 stages (A and B multicast,
    # 5 consumers a stage), 5 items on 2.
    _one_cluster("one_cluster_c4x4_5_items", "pair_m512_n512_k256_e4_e8v32_f16_f32_kk_m_t256x128_c4x4_sf32_l1",
                 M=512, N=2560, K=768),
)
# The benchmark's per-CTA (pair, cluster) work on one: 8192^3 with batch 2 puts 56 items on a CTA (t128x128) and
# 28 on a pair (t256x256, SFC); 4096^3 puts 5 items on a 4x4 cluster of pairs (t256x256).
_LARGE_CASES = (
    _one_cluster("large_cta_t128x128_56_items_k8192", "perf00_m8192_n8192_k8192_e4_e8v32_bf16_bf16_kk_m_t128x128_c1x1_sf32_l2",
                 M=128 * 28, N=128),
    _one_cluster("large_pair_t256x256_sfc_28_items_k8192", "perf01_m8192_n8192_k8192_f4_e4v16_f16_e4_kk_n_t256x256_c2x1_vf32_l2",
                 M=256, N=256 * 14),
    _one_cluster("large_cluster_c4x4_5_items_k4096", "perf10_m4096_n4096_k4096_f4_e8v32_bf16_e5_kk_n_t256x256_c4x4_sf32_l1",
                 M=512, N=1024 * 5),
)
# The timed benchmark (4096^3, batch 1) at its real shape: 148 CTAs of 7 items, pairs of 256x256 tiles, 4x4 clusters.
_PRESSURE_CASES = tuple(
    {**c, "label": "pressure_" + c["label"]} for c in original.BENCH_CONFIGS
    if c["M"] == 4096 and c["L"] == 1 and c["label"].startswith(("perf00_", "perf01_", "perf10_")))


# Upstream checkers on the original and the marker-erased program:
# - Racecheck asks for review of the original where a CTA reuses an accumulator stage: an epilogue tcgen05.ld and the
#   MMA that rewrites the stage are ordered only through a register dependency (change 2). Once it finds one, its
#   other workers stop and report an incomplete analysis, which may come first. The marker-erased program is clean.
# - With 32-element scale blocks and an FP8 C, each subtile pair converts all four of the tile's SFC scales,
#   three of which later pairs have not computed yet (the first tile reads uninitialized registers): only the
#   current pair's scale is used, so the outputs do not depend on them. Both checkers ask for review on the
#   original and on the program, which computes the same.
# - A float8_e5m2 TensorMap crashes the upstream model; with an FP32 C the C TensorMap's swizzle (enum 4) stops
#   their native frontend (incomplete). With both, the first TensorMap it reaches decides.
# - On the large frontiers Racecheck can reach an access record it has already retired when many checks share the
#   machine (`retired_records_unobserved`, 1 of 12 concurrent runs): it then reports an incomplete analysis.
UPSTREAM = ("racecheck", "synccheck", "racecheck-port", "synccheck-port")
UNINITIALIZED_SCALES = ("pair_m512_n1024_k256_e4_e8v32_bf16_e4_mk_n_t128x256_c1x1_sf32_l1",
                        "pair_m512_n1024_k256_e4_e8v32_e4_e4_kk_n_t256x256_c2x2_sf32_l1",
                        "pair_m512_n1024_k256_e4_e8v32_f16_e4_kk_n_t256x256_c4x1_sf32_l1",
                        "pair_m512_n1024_k256_f4_e4v16_f32_e4_kk_n_t256x256_c4x4_sf32_l1",
                        "sfc_m512_n1024_k320_e4_e8v32_bf16_e4_kk_n_t128x256_c1x1_sf32_l1")


def _upstream(case):
    e5m2 = "float8_e5m2" in (case["ab_dtype"], case["ab12_dtype"], case["c_dtype"])
    if e5m2 or case["c_dtype"] == "float32":
        verdicts = ("crash",) * e5m2 + ("incomplete",) * (case["c_dtype"] == "float32")
        return {checker: verdicts if len(verdicts) > 1 else verdicts[0] for checker in UPSTREAM}
    if case["label"] in UNINITIALIZED_SCALES:
        return {checker: "review" for checker in UPSTREAM}
    if "clusters" in case or case["label"].startswith("pressure_"):
        return {"racecheck": ("review", "incomplete")}
    return {}


def _with_upstream(cases):
    return tuple({**c, "expected_verdicts": _upstream(c)} for c in cases)


_SMALL_CASES, _LARGE_CASES, _PRESSURE_CASES = map(_with_upstream, (_SMALL_CASES, _LARGE_CASES, _PRESSURE_CASES))

_GPU_BENCH_CASES = tuple(c for c in original.BENCH_CONFIGS if c["M"] == 4096 and c["L"] == 1)


def _config(case):
    return {k: v for k, v in case.items() if k not in META and k != "clusters"}


# The original's configurations that, with the frontiers, pressure and benchmark rows, take every value of every
# parameter and every pair of values of its mode keys (example.covering).
_GPU_ONLY = covering(original.CONFIGS, pairs=original._MODE_KEYS,
                     covered=_SMALL_CASES + _LARGE_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES, view=_config)


def _aligned(size, dtype=np.uint8):
    dtype = np.dtype(dtype)
    storage = np.zeros(size * dtype.itemsize + 128, dtype=np.uint8)
    offset = (-storage.ctypes.data) % 128
    return storage[offset : offset + size * dtype.itemsize].view(dtype)


_CTA = "one_cta_t128x128_amax_6_items"
_PAIR1 = "one_pair_t256x256_sfc_3_items"
_PAIR2 = "one_pair_t256x128_6_items"
_C4X4 = "one_cluster_c4x4_5_items"
_TAIL = "tail_output_m272_n320_k320_e4_e8v32_bf16_bf16_kk_m_t128x128_c1x1_sf32_l1"
_C4X4_EMPTY = "c4x4_past_m_n"


def _error(*frontiers):
    return {f: {"verdict": "error"} for f in frontiers}


def _no_call(call, frontiers):
    """The one ``call(link, `` removed: its wait (take) or arrive / commit (give) gone."""
    return Fault(f"{call}, ", f"(lambda *_, **__: None)({call.split('(')[1]}, ", _error(*frontiers))


_FAULTS = {
    # ---- the repairs (records/cudnn_sm100_dense_blockscaled_gemm_persistent_swiglu_interleaved_quant/plan.md, changes 1-4) ----
    'final_read_wait': Fault(
        '                txl.ptx.cp.async_.bulk.wait_group(0)\n',
        '                txl.ptx.cp.async_.bulk.wait_group.read(0)\n',
        _error(_CTA, _TAIL)),
    'no_load_wait': Fault(
        '                    txl.ptx.tcgen05.wait__ld.sync.aligned()\n',
        '',
        _error(_CTA, _PAIR2)),
    'no_acc_fence': warned(Fault(
        '                    txl.ptx.tcgen05.fence__before_thread_sync()\n',
        '',
        _error(_CTA, _PAIR2)), 'W-tcgen'),
    # ---- the port's pair commits (cta_group::2) ----
    'commit_cta_group_1': Fault(
        ('        ab_empty = mk.link(mk.contracts.Mbarrier, ab_empty_bar, cta_group=cta_group, wait_hint=(_TRY_WAIT_TICKS if cluster_size == 16 else None),\n'
         '                                   cta_mask=ab_consumer_mask if cluster_size > 1 else None)\n'
         '        acc_full = mk.link(mk.contracts.Mbarrier, acc_full_bar, cta_group=cta_group, wait_hint=(_TRY_WAIT_TICKS if cluster_size == 16 else None),\n'),
        ('        ab_empty = mk.link(mk.contracts.Mbarrier, ab_empty_bar, wait_hint=(_TRY_WAIT_TICKS if cluster_size == 16 else None),\n'
         '                                   cta_mask=ab_consumer_mask if cluster_size > 1 else None)\n'
         '        acc_full = mk.link(mk.contracts.Mbarrier, acc_full_bar, wait_hint=(_TRY_WAIT_TICKS if cluster_size == 16 else None),\n'),
        _error(_PAIR2)),
    # ---- S1: each ring's reuse (input, accumulator, AB12 and C staging) ----
    'no_ab_empty_wait': _no_call("mk.take(ab_empty", (_CTA, _PAIR2)),
    'no_acc_empty_wait': _no_call("mk.take(acc_empty", (_PAIR1, _CTA)),
    # The AB12 and C stores' bulk groups interleave: each read wait also covers the other ring, so both go.
    'no_staging_read_waits': Fault(
        'txl.ptx.cp.async_.bulk.wait_group.read(', '(lambda *_: None)(', _error(_CTA, _PAIR1), count=2),
    # ---- the input stage's TMA completion, on partial M, N, K boxes (S3) ----
    'no_ab_full_wait': _no_call("mk.take(ab_full", (_TAIL,)),
    # ---- the generic-to-async proxy fence before the AB12 TMA store ----
    'no_store_proxy_fence': Fault(
        '                stage_ab12(ab12_write_stage)\n                txl.ptx.fence.proxy.async_.shared__cta()\n',
        '                stage_ab12(ab12_write_stage)\n',
        _error(_CTA)),
    # ---- S5 AMAX: lane 0 reads the four warps' maxima before they are written ----
    'no_amax_scratch_barrier': Fault(
        '                        txl.ptx.bar.sync(txl.uint32(1), txl.uint32(128))\n'
        '                        with txl.if_((warp == 0) & (lane == 0)):\n'
        '                            with txl.then_():\n'
        '                                block_amax',
        '                        with txl.if_((warp == 0) & (lane == 0)):\n'
        '                            with txl.then_():\n'
        '                                block_amax',
        _error(_CTA)),
    # ---- S4 (and S2: CTAs past M and N in a 4x4 cluster): the multicast input stage freed by one consumer ----
    'ab_empty_one_consumer': Fault(
        'ab_empty_bar.ptr_to([stage]), txl.uint32(ab_empty_arrivals)',
        'ab_empty_bar.ptr_to([stage]), txl.uint32(1)',
        _error(_C4X4, _C4X4_EMPTY)),
    # ---- S4: peers multicast into barriers not yet initialized (no cluster barrier after the init) ----
    'no_cluster_init_wait': Fault(
        '            txl.ptx.barrier.cluster.wait()\n',
        '            pass\n',
        _error(_C4X4_EMPTY, _C4X4)),
}


class CudnnSm100DenseBlockscaledGemmPersistentSwigluInterleavedQuant(Example):
    original, program = original, program
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    meta = frozenset(["clusters"])
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/cudnn_sm100_dense_blockscaled_gemm_persistent_swiglu_interleaved_quant/plan.md).
    defects = (
        Defect('no tcgen05.wait::ld before accumulator release', kind='async', ptx='9.7.18.6.4.5', control='no_load_wait'),
        Defect('no tcgen05 fence around acc_empty/acc_full handoff', kind='tcgen05', ptx='', control='no_acc_fence'),
        Defect('CTA-scope acc_empty arrive across a CTA pair', kind='scope', ptx='', control=None),
        Defect('cta_group::2 TMEM dealloc handshake at CTA scope', kind='scope', ptx='9.7.18.7.1', control=None),
    )

    def get_kernel(self, module, case):
        with _active_clusters(module, case):
            return module.get_kernel(**self.arguments(case), backend_config=self.backend)

    def checker_inputs(self, case):
        """Safe nonzero inputs; the values are checked on the GPU (the original's run_test)."""
        m, n, k, batch = (case[x] for x in ("M", "N", "K", "L"))
        ab_bits = original._dtype_bits(case["ab_dtype"])
        groups = original._ceil_div(k, 4 * case["sf_vec_size"])
        values = {
            "a": _aligned(m * k * batch * ab_bits // 8),
            "b": _aligned(n * k * batch * ab_bits // 8),
            "sfa": _aligned(batch * original._ceil_div(m, 128) * groups * 512),
            "sfb": _aligned(batch * original._ceil_div(n, 128) * groups * 512),
            "c": _aligned(m * (n // 2) * batch * original._dtype_bits(case["c_dtype"]) // 8),
            "ab12": _aligned(m * n * batch * original._dtype_bits(case["ab12_dtype"]) // 8),
            "amax": _aligned(1, np.float32),
            "sfc": _aligned(batch * original._ceil_div(m, 128)
                            * original._ceil_div(n // 2, 4 * case["sf_vec_size"]) * 512),
            "norm_const": np.ones(1, np.float32),
            "alpha": np.float32(case["alpha"]),
        }
        values["a"].fill(0x22 if ab_bits == 4 else 0x30)
        values["b"].fill(0x22 if ab_bits == 4 else 0x30)
        for name in ("sfa", "sfb"):
            values[name].fill(0x38 if case["sf_dtype"] == "float8_e4m3fn" else 0x7F)
        values["amax"].fill(-np.inf)
        return values

    def checker_options(self, case):
        return {}




EXAMPLE = CudnnSm100DenseBlockscaledGemmPersistentSwigluInterleavedQuant()
