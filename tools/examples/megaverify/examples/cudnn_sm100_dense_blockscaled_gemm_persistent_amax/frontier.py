# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ 7b5327b32907b9dd21d85a393d62f9573d7f0116), Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Persistent block-scaled AMAX GEMM validation matrices: the release's performance-covering modes, tails, every ring
reused on one CTA (one cluster), the benchmark's per-CTA work, the benchmark shapes."""

from contextlib import contextmanager

import numpy as np

from examples.example import META, Defect, Example, Fault, covering, warned
from . import program
from tirx_kernels.ported.cudnn.amax import dense_blockscaled_gemm_persistent_amax as original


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
    module._make_kernel.cache_clear()
    try:
        yield
    finally:
        module._MAX_ACTIVE_CLUSTERS = table
        module._make_kernel.cache_clear()


def _mode(label):
    """The performance representative with the mode label ``label`` (its 256^3 case)."""
    return next(original._make_case(mode) for mode in original._performance_representatives()
                if original._mode_label(mode) == label)


def _one_cluster(label, mode, M, N, K, L=1):
    return dict(_mode(mode), M=M, N=N, K=K, L=L, clusters=1, label=label)


_E4_BF16 = "e4_e8v32_bf16_kk_m_t128x128_c1x1_l1"       # ab 6, acc 2, c 3 stages (counter)
_F4_E4_N256_C1X2 = "f4_e4v16_e4_kk_m_t128x256_c1x2_l1"  # ab 4, acc 1, c 2 (counter)
_E4_F32_C4X4 = "e4_e8v32_f32_kk_n_t128x128_c4x4_l1"     # ab 5, acc 2, c 3 (counter)
_F4_E4 = "f4_e4v16_e4_kk_n_t128x128_c1x1_l1"            # ab 6, acc 2, c 2 (derived past 16 items a cluster)

_SMALL_CASES = (
    # The original's performance-covering modes at 256^3 (every dtype, layout, tile, ring depth, cluster up to 4x4;
    # the 4x4, 4x1 and 1x4 clusters have CTAs past M or N) and its tails (partial M, N, K tiles; batch 2).
    *[original._make_case(mode) for mode in original._performance_representatives()],
    *[dict(c) for c in original.CONFIGS if c["label"].startswith("tail_")],
    # One CTA, 17 items of one K block: past 16 items a cluster the fp8 output's staging stage is the subtile's
    # parity (derived); every ring turns: 17 K blocks on 6 input stages, 17 items on 2 accumulator stages, 68
    # stores on 2 staging stages.
    _one_cluster("one_cta_f4_e4_derived_17_items", _F4_E4, M=128 * 17, N=128, K=256),
    # One CTA, 6 items (batch 2) of 3 K blocks: 18 K blocks on 6 stages, 6 items on 2, 24 stores on 3 (counter).
    _one_cluster("one_cta_e4_bf16_l2_6_items", _E4_BF16, M=384, N=128, K=384, L=2),
    # One 1x2 cluster, 3 items of 3 K blocks a CTA: 9 K blocks on 4 stages (A multicast to the pair), 3 items on
    # the one 256-column accumulator stage, 24 stores on 2.
    _one_cluster("one_cluster_f4_e4_n256_c1x2_3_items", _F4_E4_N256_C1X2, M=384, N=512, K=768),
    # One 4x4 cluster, 5 items of 3 K blocks a CTA: 15 K blocks on 5 stages (A and B multicast, 7 consumers a
    # stage), 5 items on 2, 20 stores on 3.
    _one_cluster("one_cluster_e4_f32_c4x4_5_items", _E4_F32_C4X4, M=512 * 5, N=512, K=384),
)
# The benchmark's per-CTA (per-cluster) work on one CTA (cluster): 8192^3 with batch 2 puts 56 items on a CTA
# at c1x1; 4096^3 puts 10 items on a 4x4 cluster.
_LARGE_CASES = (
    _one_cluster("large_f4_e4_derived_56_items_k8192", _F4_E4, M=128 * 56, N=128, K=8192),
    _one_cluster("large_e4_bf16_56_items_k8192", _E4_BF16, M=128 * 56, N=128, K=8192),
    _one_cluster("large_e4_f32_c4x4_10_items_k4096", _E4_F32_C4X4, M=512 * 10, N=512, K=4096),
)
# The timed benchmark at its real shape (4096^3): 148 CTAs of 7 items, 74 pairs of 4 (N 256), 7 4x4 clusters of 10.
_PRESSURE_CASES = tuple(
    {**c, "label": "pressure_" + c["label"]} for c in original.BENCH_CONFIGS
    if c["M"] == 4096 and c["L"] == 1 and original._mode_label(c) in (_E4_BF16, _F4_E4_N256_C1X2, _E4_F32_C4X4))


# Upstream checkers on the original and the marker-erased program:
# - Racecheck asks for review of the original where a CTA reuses an accumulator stage: an epilogue tcgen05.ld and the
#   MMA that rewrites the stage are ordered only through a register dependency (change 2). Once it finds one, its
#   other workers stop and report an incomplete analysis, which may come first. The marker-erased program is clean.
# - With a float8_e5m2 TensorMap the upstream model crashes (no such dtype).
# - On the large frontiers Racecheck can reach an access record it has already retired when many checks share the
#   machine (`retired_records_unobserved`): it then reports an incomplete analysis.
def _upstream(case):
    if "float8_e5m2" in (case["ab_dtype"], case["c_dtype"]):
        return {checker: "crash" for checker in ("racecheck", "synccheck", "racecheck-port", "synccheck-port")}
    expected = {}
    if case["label"].startswith(("large_", "pressure_")):
        expected = {checker: ("clean", "incomplete") for checker in ("racecheck", "racecheck-port")}
    if "clusters" in case or case["label"].startswith("pressure_"):
        expected["racecheck"] = ("review", "incomplete")
    return expected


def _with_upstream(cases):
    return tuple({**c, "expected_verdicts": _upstream(c)} for c in cases)


_SMALL_CASES, _LARGE_CASES, _PRESSURE_CASES = map(_with_upstream, (_SMALL_CASES, _LARGE_CASES, _PRESSURE_CASES))

_GPU_BENCH_CASES = tuple(c for c in original.BENCH_CONFIGS if c["M"] == 4096 and c["L"] == 1)


def _config(case):
    return {k: v for k, v in case.items() if k not in META and k != "clusters"}


# The original's configurations that, with the frontiers, take every value of every parameter and every pair of
# values of its mode keys (example.covering).
_GPU_ONLY = covering(original.CONFIGS, pairs=original._MODE_KEYS,
                     covered=_SMALL_CASES + _LARGE_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES, view=_config)


def _aligned(size, dtype=np.uint8):
    dtype = np.dtype(dtype)
    storage = np.zeros(size * dtype.itemsize + 128, dtype=np.uint8)
    offset = (-storage.ctypes.data) % 128
    return storage[offset : offset + size * dtype.itemsize].view(dtype)


_DERIVED = "one_cta_f4_e4_derived_17_items"
_L2 = "one_cta_e4_bf16_l2_6_items"
_PAIR = "one_cluster_f4_e4_n256_c1x2_3_items"
_C4X4 = "one_cluster_e4_f32_c4x4_5_items"
_TAIL = "tail_m144_n160_k160_e4_e8v32_bf16_kk_m_t128x128_c1x1_l2"
_C4X4_EMPTY = "pair_m256_n256_k256_e4_e8v32_f32_kk_n_t128x128_c4x4_l1"


def _error(*frontiers):
    return {f: {"verdict": "error"} for f in frontiers}


def _no_call(call, frontiers):
    """The one ``call(link, `` removed: its wait (take) or arrive / commit (give) gone."""
    return Fault(f"{call}, ", f"(lambda *_, **__: None)({call.split('(')[1]}, ", _error(*frontiers))


_FAULTS = {
    # ---- the repairs (records/cudnn_sm100_dense_blockscaled_gemm_persistent_amax/plan.md, changes 1-3) ----
    'final_read_wait': Fault(
        '                txl.ptx.cp.async_.bulk.wait_group(0)\n',
        '                txl.ptx.cp.async_.bulk.wait_group.read(0)\n',
        _error(_DERIVED, _TAIL)),
    'no_load_wait': Fault(
        '                    txl.ptx.tcgen05.wait__ld.sync.aligned()\n',
        '',
        _error(_DERIVED, _PAIR)),
    'no_acc_fence': warned(Fault(
        '                    txl.ptx.tcgen05.fence__before_thread_sync()\n',
        '',
        _error(_DERIVED, _PAIR)), 'W-tcgen'),
    # ---- S1: each ring's reuse (input stages, accumulator stages, output staging) ----
    'no_ab_empty_wait': _no_call("mk.take(ab_empty", (_DERIVED, _L2)),
    'no_acc_empty_wait': _no_call("mk.take(acc_empty", (_PAIR, _L2)),
    'staging_ring_one_short': Fault(
        'wait_group.read(c_stages - 1)', 'wait_group.read(c_stages)', _error(_DERIVED, _L2, _PAIR)),
    # ---- S5: the derived staging stage (fp8 output past 16 items a cluster) on one stage ----
    'derived_stage_one_slot': Fault(
        '                    c_stage_index = txl.bitwise_and(subtile, txl.int32(1))\n',
        '                    c_stage_index = txl.int32(0)\n',
        _error(_DERIVED)),
    # ---- the input stage's TMA completion, on partial M, N, K boxes (S3) ----
    'no_ab_full_wait': _no_call("mk.take(ab_full", (_TAIL,)),
    # ---- the generic-to-async proxy fence before the output TMA store ----
    'no_store_proxy_fence': Fault(
        '                txl.ptx.fence.proxy.async_.shared__cta()\n',
        '',
        _error(_L2)),
    # ---- S5 AMAX: lane 0 reads the four warps' maxima before they are written ----
    'no_amax_scratch_barrier': Fault(
        '                    txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))\n'
        '                    with txl.if_((warp == 0) & (lane == 0)):\n',
        '                    with txl.if_((warp == 0) & (lane == 0)):\n',
        _error(_L2)),
    # ---- S4 (and S2: CTAs past M and N in a 4x4 cluster): the multicast input stage freed by one consumer ----
    'ab_empty_one_consumer': Fault(
        'ab_empty_bar.ptr_to([stage]), txl.uint32(cluster_m + cluster_n - 1)',
        'ab_empty_bar.ptr_to([stage]), txl.uint32(1)',
        _error(_PAIR, _C4X4, _C4X4_EMPTY)),
    # ---- S4: peers multicast into barriers not yet initialized (no cluster barrier after the init) ----
    'no_cluster_init_wait': Fault(
        '            txl.ptx.barrier.cluster.wait()\n',
        '            pass\n',
        _error(_C4X4_EMPTY, _PAIR)),
}


class CudnnSm100DenseBlockscaledGemmPersistentAmax(Example):
    original, program = original, program
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    meta = frozenset(["clusters"])
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/cudnn_sm100_dense_blockscaled_gemm_persistent_amax/plan.md).
    defects = (
        Defect('no tcgen05.wait::ld before accumulator release', kind='async', ptx='9.7.18.6.4.5', control='no_load_wait'),
        Defect('no tcgen05 fences around accumulator handoff (acc_full/acc_empty)', kind='tcgen05', ptx='', control='no_acc_fence'),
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
            "c": _aligned(m * n * batch * original._dtype_bits(case["c_dtype"]) // 8),
            "amax": _aligned(1, np.float32),
        }
        values["a"].fill(0x22 if ab_bits == 4 else 0x30)
        values["b"].fill(0x22 if ab_bits == 4 else 0x30)
        for name in ("sfa", "sfb"):
            values[name].fill(0x38 if case["sf_dtype"] == "float8_e4m3fn" else 0x7F)
        return values

    def checker_options(self, case):
        return {}




EXAMPLE = CudnnSm100DenseBlockscaledGemmPersistentAmax()
