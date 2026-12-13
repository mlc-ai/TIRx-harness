# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ 7b5327b32907b9dd21d85a393d62f9573d7f0116), Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Persistent SwiGLU GEMM validation matrices: the release's branch-covering modes, tails, every ring reused on one
CTA (pair, cluster), the benchmark's per-CTA work, the benchmark shapes."""

from contextlib import contextmanager

import numpy as np

from examples.example import warned, META, Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.cudnn.swiglu import dense_gemm_persistent_swiglu as original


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


def _modes():
    """The release's branch-covering modes (one per performance token set, 20)."""
    return original._minimal_cover(original._structural_modes(include_batch=False), original._performance_tokens)


_BASE = original.CONFIGS[0]   # bf16 in, f32 accumulator, bf16 out, K-major, t128x128, 1x1
_BY_LABEL = {c["label"]: c for c in original.BENCH_CONFIGS}


def _one_cluster(label, base, **shape):
    return dict(base, **shape, clusters=1, label=label)


_SMALL_CASES = (
    # The 20 branch-covering modes at 256^3 (every dtype, layout, tile, ring depth, cluster up to 16; the 16x1, 8x2,
    # 2x8 clusters have CTAs past M or N) and the original's tails.
    *[original._make_case(mode) for mode in _modes()],
    *[dict(c) for c in original.CONFIGS if c["label"].startswith("tail_")],
    # One CTA, 64-column tiles (one epilogue step a tile: the C slot alternates across tiles), 6 items of 3 K blocks:
    # 18 K blocks on 7 input stages, 6 items on 2 accumulator stages, 6 steps on 2 C and 4 AB12 slots.
    _one_cluster("one_cta_t128x64_6_items", _BASE, M=768, N=64, K=192, mma_tiler_mn=(128, 64)),
    # One pair (t256x128), 6 items of 3 K blocks: 18 K blocks on 7 stages, 6 items on 2, 12 steps.
    _one_cluster("one_pair_t256x128_6_items", _BASE, M=256, N=768, K=192, mma_tiler_mn=(256, 128),
                 cluster_shape_mn=(2, 1)),
    # One 4x4 cluster of pairs (t256x128, e5m2 MN-major), 5 items of 3 K blocks a CTA: 15 K blocks on 6 stages
    # (A and B multicast, 5 consumers a stage), 5 items on 2.
    _one_cluster("one_cluster_c4x4_5_items",
                 original._make_case(next(m for m in _modes() if original._mode_label(m)
                                          == "e5_f32_f32_bf16_mn_n_t256x128_c4x4_l1")),
                 M=512, N=2560, K=384),
)
# The benchmark's per-CTA (pair, cluster) work on one: 8192^3 with batch 2 puts 56 items on a CTA (t128x128) and 28
# on a pair (tf32, t256x256); 4096^3 puts 7 items on a 16x1 cluster (t256x192).
_LARGE_CASES = (
    _one_cluster("large_cta_t128x128_56_items_k8192", _BY_LABEL["perf00_m8192_n8192_k8192_bf16_f32_bf16_bf16_kk_m_t128x128_c1x1_l2"],
                 M=128 * 28, N=128),
    _one_cluster("large_pair_t256x256_28_items_k8192", _BY_LABEL["perf02_m8192_n8192_k8192_f32_f32_f32_bf16_kk_m_t256x256_c2x1_l2"],
                 M=256, N=256 * 14),
    _one_cluster("large_cluster_c16x1_7_items_k4096", _BY_LABEL["perf01_m4096_n4096_k4096_e4_f16_f16_f16_kk_m_t256x192_c16x1_l1"],
                 M=2048, N=192 * 7),
)
# The timed benchmark (4096^3, batch 1) at its real shape: 148 CTAs of 7 items, 16x1 clusters, tf32 pairs.
_PRESSURE_CASES = tuple(
    {**c, "label": "pressure_" + c["label"]} for c in original.BENCH_CONFIGS
    if c["M"] == 4096 and c["L"] == 1 and c["label"].startswith(("perf00_", "perf01_", "perf02_")))


# Upstream checkers on the original:
# - Racecheck reports change 1 wherever a CTA runs enough epilogue steps to reuse a C staging slot: a step's
#   stmatrix rewrites the slot (numbered by subtile) that the previous step's bulk store still reads.
# - With an e5m2 operand the upstream TensorMap model has no float8_e5m2 dtype and the cell crashes; with the
#   128B_ATOM_32B swizzle (enum 4, the f32/tf32 paths) its native frontend stops as incomplete.
C_SLOT_RACE = ("pair_m256_n256_k256_e4_f16_f16_f16_kk_m_t256x192_c16x1_l1",)
SWIZZLE_4 = ("pair_m256_n256_k256_f32_f32_f32_bf16_kk_m_t256x256_c2x1_l1",
             "pair_m256_n256_k256_f16_f32_f32_f16_mn_m_t256x128_c8x1_l1",
             "pair_m256_n256_k256_f32_f32_bf16_bf16_mn_m_t256x128_c8x2_l1",
             "pair_m256_n256_k256_f32_f32_bf16_bf16_mn_m_t128x128_c1x1_l1",
             "large_pair_t256x256_28_items_k8192",
             "pressure_perf02_m4096_n4096_k4096_f32_f32_f32_bf16_kk_m_t256x256_c2x1_l1")


UPSTREAM = ("racecheck", "synccheck", "racecheck-port", "synccheck-port")


def _upstream(case):
    if case["ab_dtype"] == "float8_e5m2":
        return {checker: "crash" for checker in UPSTREAM}
    if case["label"] in SWIZZLE_4:
        return {checker: "incomplete" for checker in UPSTREAM}
    if case["label"] in C_SLOT_RACE or "clusters" in case or case["label"].startswith("pressure_"):
        return {"racecheck": "error"}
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


def _aligned(size):
    storage = np.zeros(size + 128, dtype=np.uint8)
    offset = (-storage.ctypes.data) % 128
    return storage[offset : offset + size]


_CTA = "one_cta_t128x64_6_items"
_PAIR = "one_pair_t256x128_6_items"
_C4X4 = "one_cluster_c4x4_5_items"
_TAIL = "tail_m144_n192_k80_bf16_f32_bf16_bf16_kk_m_t128x128_c1x1_l1"
_C16X1 = "pair_m256_n256_k256_e4_f16_f16_f16_kk_m_t256x192_c16x1_l1"


def _error(*frontiers):
    return {f: {"verdict": "error"} for f in frontiers}


def _no_call(call, frontiers):
    """The one ``call(link, `` removed: its wait (take) or arrive / commit (give) gone."""
    return Fault(f"{call}, ", f"(lambda *_, **__: None)({call.split('(')[1]}, ", _error(*frontiers))


_FAULTS = {
    # ---- the repairs (records/cudnn_sm100_dense_gemm_persistent_swiglu/plan.md, changes 1-5) ----
    'c_slot_by_subtile': Fault(
        '                        c_stage = txl.bitwise_and((previous_subtiles + subtile) // 2, txl.int32(1))\n',
        '                        c_stage = txl.bitwise_and(previous_subtiles + subtile // 2, txl.int32(1))\n',
        _error(_CTA)),
    'read_wait_3': Fault(
        '                                txl.ptx.cp.async_.bulk.wait_group.read(1)\n',
        '                                txl.ptx.cp.async_.bulk.wait_group.read(3)\n',
        _error(_CTA, _PAIR)),
    'final_read_wait': Fault(
        '                txl.ptx.cp.async_.bulk.wait_group(0)\n',
        '                txl.ptx.cp.async_.bulk.wait_group.read(0)\n',
        _error(_CTA, _TAIL)),
    'no_load_wait': Fault(
        '                    txl.ptx.tcgen05.wait__ld.sync.aligned()\n',
        '',
        _error(_CTA, _PAIR)),
    'no_acc_fence': warned(Fault(
        '                    txl.ptx.tcgen05.fence__before_thread_sync()\n',
        '',
        _error(_CTA, _PAIR)), 'W-tcgen'),
    # ---- the port's pair commits (cta_group::2) ----
    'commit_cta_group_1': Fault(
        ('        ab_empty = mk.link(mk.contracts.Mbarrier, ab_empty_bar, cta_group=cta_group,\n'
         '                                   cta_mask=ab_consumer_mask if cta_group == 2 else None,\n'
         '                                   scope="cta")\n'
         '        acc_full = mk.link(mk.contracts.Mbarrier, acc_full_bar, cta_group=cta_group,\n'),
        ('        ab_empty = mk.link(mk.contracts.Mbarrier, ab_empty_bar,\n'
         '                                   cta_mask=ab_consumer_mask if cta_group == 2 else None,\n'
         '                                   scope="cta")\n'
         '        acc_full = mk.link(mk.contracts.Mbarrier, acc_full_bar,\n'),
        _error(_PAIR)),
    # ---- S1: the input and accumulator rings' reuse (the staging rings: read_wait_3) ----
    'no_ab_empty_wait': _no_call("mk.take(ab_empty", (_CTA, _PAIR)),
    'no_acc_empty_wait': _no_call("mk.take(acc_empty", (_CTA, _PAIR)),
    # ---- the input stage's TMA completion, on partial M, N, K boxes (S3) ----
    'no_ab_full_wait': _no_call("mk.take(ab_full", (_TAIL,)),
    # ---- the generic-to-async proxy fence before the step's TMA stores ----
    'no_store_proxy_fence': Fault(
        '                        stage_outputs(ab12_stage0, ab12_stage1, c_stage)\n'
        '                        txl.ptx.fence.proxy.async_.shared__cta()\n',
        '                        stage_outputs(ab12_stage0, ab12_stage1, c_stage)\n',
        _error(_CTA)),
    # ---- S4 (and S2: CTAs past M in a 16x1 cluster): the multicast input stage freed by one consumer ----
    'ab_empty_one_consumer': Fault(
        'ab_empty_bar.ptr_to([stage]), txl.uint32(ab_empty_arrivals)',
        'ab_empty_bar.ptr_to([stage]), txl.uint32(1)',
        _error(_C4X4, _C16X1)),
    # ---- S4: the last cluster wait of the setup. The two complete cluster barriers before it published every barrier
    # a peer's multicast or commit reaches; this one adds only tmem_dealloc (CTA pairs), whose remote arrive comes after
    # the work's cluster-scope release/acquire pairs, and no later barrier.cluster.arrive follows its unmatched arrive
    # (PTX: one arrival per completion). Removing it is not a defect. ----
    'no_cluster_init_wait': Fault(
        '        if cluster_size > 1:\n            txl.ptx.barrier.cluster.wait()\n        else:\n',
        '        if cluster_size > 1:\n            pass\n        else:\n',
        {f: {'verdict': 'clean'} for f in (_C4X4, _C16X1)}),
}


class CudnnSm100DenseGemmPersistentSwiglu(Example):
    original, program = original, program
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    meta = frozenset(["clusters"])
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/cudnn_sm100_dense_gemm_persistent_swiglu/plan.md).
    defects = (
        Defect('C staging slot numbered by subtile: slot reused under bulk read', kind='async', ptx='9.7.9.26.1', control='c_slot_by_subtile', upstream='racecheck'),
        Defect('wait_group.read 3 (upstream PipelineTmaStore(num_stages=num_ab12_stage) acquire, read(stages - 1)) leaves staging reads in flight on reuse: each bulk group holds 2 of the 4 AB12 slots and 1 of the 2 C slots', kind='async', ptx='9.7.9.26.1', control='read_wait_3', upstream='racecheck'),
        Defect('no tcgen05.wait::ld before accumulator release', kind='async', ptx='9.7.18.6.4.5', control='no_load_wait'),
        Defect('no tcgen05 fence around accumulator handoff', kind='tcgen05', ptx='', control='no_acc_fence'),
        Defect('CTA-scope acc_empty arrive/wait across CTA pair', kind='scope', ptx='', control=None),
        Defect('CTA-scope tmem_dealloc handshake across CTA pair', kind='scope', ptx='9.7.18.7.1', control=None),
    )

    def get_kernel(self, module, case):
        with _active_clusters(module, case):
            return module.get_kernel(**self.arguments(case), backend_config=self.backend)

    def checker_inputs(self, case):
        """Safe nonzero inputs; the values are checked on the GPU (the original's run_test)."""
        m, n, k, batch = (case[x] for x in ("M", "N", "K", "L"))
        ab_bits = original._dtype_bits(case["ab_dtype"])
        result = {
            "a": _aligned(m * k * batch * ab_bits // 8),
            "b": _aligned(n * k * batch * ab_bits // 8),
            "ab12": _aligned(m * n * batch * original._dtype_bits(case["ab12_dtype"]) // 8),
            "c": _aligned(m * (n // 2) * batch * original._dtype_bits(case["c_dtype"]) // 8),
            "alpha": np.float32(case["alpha"]),
        }
        if ab_bits == 8:
            result["a"].fill(0x30)
            result["b"].fill(0x28)
        elif case["ab_dtype"] == "float32":
            result["a"].view(np.float32).fill(0.125)
            result["b"].view(np.float32).fill(0.0625)
        else:
            bf16 = case["ab_dtype"] == "bfloat16"
            result["a"].view(np.uint16).fill(0x3E00 if bf16 else 0x3000)
            result["b"].view(np.uint16).fill(0x3D80 if bf16 else 0x2C00)
        return result

    def checker_options(self, case):
        return {}




EXAMPLE = CudnnSm100DenseGemmPersistentSwiglu()
