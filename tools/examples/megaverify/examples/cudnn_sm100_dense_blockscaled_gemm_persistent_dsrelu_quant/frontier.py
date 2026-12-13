# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Persistent block-scaled dSReLU GEMM validation matrices: the released configurations that change the
synchronization, tails, every ring reused on one CTA (pair, cluster), the benchmark's per-CTA work, the benchmark
shapes."""

from contextlib import contextmanager

import numpy as np

from examples.example import META, Defect, Example, Fault, covering, warned
from . import program
from tirx_kernels.ported.cudnn.dsrelu import dense_blockscaled_gemm_persistent_dsrelu_quant as original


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


_BY_LABEL = {c["label"]: c for c in original.CONFIGS}


def _one_cluster(label, base, **shape):
    return dict(_BY_LABEL[base], **shape, clusters=1, label=label)


# Released configurations kept as frontiers: every tile (CTA pair or not; 1 or 2 accumulator stages), every cluster
# shape (multicast masks, arrival counts; 4x4 and the 1x4 / 4x1 shapes have CTAs past M or N), AMAX on and off, every
# C and D dtype (staging and ring depth), every fp8 major (TMA boxes, wait spelling), and the tails.
_KEPT = (
    "anchor", "no_amax_fp4", "tail_mnk", "tail_cta1_n64", "tail_cta2_n192", "tile_128x192", "tile_256x64",
    "cluster_cta1_1x1", "cluster_cta1_1x2", "cluster_cta1_1x4", "cluster_cta1_2x1", "cluster_cta1_2x2",
    "cluster_cta1_2x4", "cluster_cta1_4x1", "cluster_cta1_4x2", "cluster_cta1_4x4", "cluster_cta2_2x2",
    "cluster_cta2_2x4", "cluster_cta2_4x1", "cluster_cta2_4x2", "cluster_cta2_4x4", "c_f16_d_f32", "c_f32_d_f16",
    "fp8e4_e8v32_mn", "major_float8_e4m3fn_kn", "major_float8_e4m3fn_mk", "major_float8_e5m2_kk",
    "explicit_amax_fp8",
)

_SMALL_CASES = tuple(dict(_BY_LABEL[label]) for label in _KEPT) + (
    # One pair (t256x256, one accumulator stage; AMAX; the release joins the warp), 4 items (batch 2) of 3 K blocks:
    # 12 K blocks on 5 input stages, 4 items on 1, 32 C loads and D stores on 2 stages each.
    _one_cluster("one_pair_t256x256_4_items", "anchor", M=256, N=512, K=768),
    # One pair (t256x128, two accumulator stages: the release joins the four warps), 6 items (batch 2) of 3 K
    # blocks: 18 K blocks on 6 stages, 6 items on 2, 24 C loads and D stores on 2.
    _one_cluster("one_pair_t256x128_6_items", "persistent_cta2", M=256, N=384, K=768),
    # One CTA (t128x128, two accumulator stages), 6 items (batch 2) of 3 K blocks: 18 K blocks on 5 stages, 6 items
    # on 2, 24 C loads and D stores on 2.
    _one_cluster("one_cta_t128x128_6_items", "persistent_cta1", M=384, N=128, K=768),
    # One 4x4 cluster of pairs, 4 items (batch 2) of 3 K blocks a CTA: 12 K blocks on 5 stages (A and B multicast,
    # 5 consumers a stage), 4 items on 1.
    _one_cluster("one_cluster_cta2_4x4_4_items", "cluster_cta2_4x4", M=512, N=2048, K=768),
)
# The benchmark's per-CTA (pair, cluster) work on one (batch 2, as the released specializations): 8192^3 with batch 2 puts 56 items (t256x128) and 28 items
# (t256x256) on a pair; 4096^3 with batch 2 puts 10 items on a 4x4 cluster (t128x256).
_LARGE_CASES = (
    _one_cluster("large_pair_t256x128_56_items_k8192", "persistent_cta2", M=256, N=128 * 28, K=8192),
    _one_cluster("large_pair_t256x256_28_items_k8192", "anchor", M=256, N=256 * 14, K=8192),
    _one_cluster("large_cluster_cta1_4x4_10_items_k4096", "cluster_cta1_4x4", M=512, N=1024 * 5, K=4096),
)
# The benchmark at its real shape: the timed anchor (4096^3), 148 single CTAs (4096^3, batch 2), 4x4 clusters.
_PRESSURE_CASES = tuple(
    {**c, "label": "pressure_" + c["label"]} for c in original.BENCH_CONFIGS
    if c["label"] in ("anchor_m4096_n4096_k4096_l1", "cover18_m4096_n4096_k4096_persistent_cta1",
                      "cover14_m4096_n4096_k4096_cluster_cta1_4x4"))


# Upstream checkers:
# - On the original, Racecheck asks for review where a CTA reuses an accumulator stage: an epilogue tcgen05.ld and
#   the MMA that rewrites the stage are ordered only through a register dependency (change 2). The marker-erased
#   program is clean there. Once it finds one, its other workers stop and report an incomplete analysis, which
#   may come first.
# - With a float8_e5m2 TensorMap the upstream model crashes (no such dtype).
def _upstream(case):
    if "float8_e5m2" in (case["ab_dtype"], case["c_dtype"], case["d_dtype"]):
        return {checker: "crash" for checker in ("racecheck", "synccheck", "racecheck-port", "synccheck-port")}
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
# parameter and every pair of values of its structure keys (example.covering).
_GPU_ONLY = covering(original.CONFIGS, pairs=original._STRUCTURE_KEYS,
                     covered=_SMALL_CASES + _LARGE_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES, view=_config)


def _aligned(size, dtype=np.uint8):
    dtype = np.dtype(dtype)
    storage = np.zeros(size * dtype.itemsize + 128, dtype=np.uint8)
    offset = (-storage.ctypes.data) % 128
    return storage[offset : offset + size * dtype.itemsize].view(dtype)


_PAIR1 = "one_pair_t256x256_4_items"
_PAIR2 = "one_pair_t256x128_6_items"
_CTA = "one_cta_t128x128_6_items"
_C4X4 = "one_cluster_cta2_4x4_4_items"
_TAIL = "tail_mnk"
_CTA1_4X4 = "cluster_cta1_4x4"


def _error(*frontiers):
    return {f: {"verdict": "error"} for f in frontiers}


def _no_call(call, frontiers):
    """The one ``call(link, `` removed: its wait (take) or arrive / commit (give) gone."""
    return Fault(f"{call}, ", f"(lambda *_, **__: None)({call.split('(')[1]}, ", _error(*frontiers))


_FAULTS = {
    # ---- the repairs (records/cudnn_sm100_dense_blockscaled_gemm_persistent_dsrelu_quant/plan.md, changes 1-4) ----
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
        ('        ab_empty = mk.link(mk.contracts.Mbarrier, ab_empty_bar, cta_group=cta_group, wait_hint=None if a_major == "m" or b_major == "n" else "none",\n'
         '                                   cta_mask=ab_consumer_mask if cluster_size > 1 else None)\n'
         '        acc_full = mk.link(mk.contracts.Mbarrier, acc_full_bar, cta_group=cta_group, wait_hint=None if a_major == "m" or b_major == "n" else "none",\n'),
        ('        ab_empty = mk.link(mk.contracts.Mbarrier, ab_empty_bar, wait_hint=None if a_major == "m" or b_major == "n" else "none",\n'
         '                                   cta_mask=ab_consumer_mask if cluster_size > 1 else None)\n'
         '        acc_full = mk.link(mk.contracts.Mbarrier, acc_full_bar, wait_hint=None if a_major == "m" or b_major == "n" else "none",\n'),
        _error(_PAIR1)),
    # ---- S1: each ring's reuse (input, accumulator, C input, D staging) ----
    'no_ab_empty_wait': _no_call("mk.take(ab_empty", (_CTA, _PAIR1)),
    'no_acc_empty_wait': _no_call("mk.take(acc_empty", (_PAIR1, _CTA)),
    'no_c_empty_wait': _no_call("mk.take(c_empty", (_CTA,)),
    'staging_ring_one_short': Fault(
        'wait_group.read(d_stages - 1)', 'wait_group.read(d_stages)', _error(_CTA, _PAIR1)),
    # ---- the C stage's release: the four warps' ld.shared before the TMA rewrites it ----
    'no_c_release_proxy_fence': Fault(
        '                txl.ptx.fence.proxy.async_.shared__cta()\n                txl.cuda.warp_sync()\n',
        '                txl.cuda.warp_sync()\n',
        _error(_CTA)),
    'no_c_release_warp_sync': Fault(
        '                txl.ptx.fence.proxy.async_.shared__cta()\n                txl.cuda.warp_sync()\n',
        '                txl.ptx.fence.proxy.async_.shared__cta()\n',
        _error(_CTA)),
    # ---- the C stage's TMA completion, on partial M, N, K boxes (S3) ----
    'no_c_full_wait': _no_call("mk.take(c_full", (_TAIL,)),
    'no_ab_full_wait': _no_call("mk.take(ab_full", (_TAIL,)),
    # ---- the generic-to-async proxy fence before the D TMA store ----
    'no_store_proxy_fence': Fault(
        '                        txl.ptx.fence.proxy.async_.shared__cta()\n'
        '                        txl.ptx.bar.sync(txl.uint32(1), txl.uint32(128))\n',
        '                        txl.ptx.bar.sync(txl.uint32(1), txl.uint32(128))\n',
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
        _error(_PAIR2)),
    # ---- S4 (and S2: CTAs past M and N in a 4x4 cluster): the multicast input stage freed by one consumer ----
    'ab_empty_one_consumer': Fault(
        'ab_empty_bar.ptr_to([stage]), txl.uint32(ab_empty_arrivals)',
        'ab_empty_bar.ptr_to([stage]), txl.uint32(1)',
        _error(_C4X4, _CTA1_4X4)),
    # ---- S4: peers multicast into barriers not yet initialized (no cluster barrier after the init) ----
    'no_cluster_init_wait': Fault(
        '            txl.ptx.barrier.cluster.wait()\n',
        '            pass\n',
        _error(_CTA1_4X4, _C4X4)),
}


class CudnnSm100DenseBlockscaledGemmPersistentDsreluQuant(Example):
    original, program = original, program
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    meta = frozenset(["clusters"])
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/cudnn_sm100_dense_blockscaled_gemm_persistent_dsrelu_quant/plan.md).
    defects = (
        Defect('no tcgen05.wait::ld before returning the accumulator', kind='async', ptx='9.7.18.6.4.5', control='no_load_wait'),
        Defect('no tcgen05 fences around the accumulator handoff', kind='tcgen05', ptx='', control='no_acc_fence'),
        Defect("CTA 1 arrives on CTA 0's acc_empty at CTA scope", kind='scope', ptx='', control=None),
        Defect('cta_group::2 TMEM dealloc handshake at CTA scope', kind='scope', ptx='9.7.18.7.1', control=None),
    )

    def get_kernel(self, module, case):
        with _active_clusters(module, case):
            return module.get_kernel(**_config(case))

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
            "d": _aligned(m * n * batch * original._dtype_bits(case["d_dtype"]) // 8),
            "prob": _aligned(batch * original._ceil_div(m, 128) * 128, np.float32),
            "dprob": _aligned(m * batch, np.float32),
            "amax": _aligned(1, np.float32),
            "alpha": np.float32(case["alpha"]),
        }
        values["a"].fill(0x22 if ab_bits == 4 else 0x30)
        values["b"].fill(0x22 if ab_bits == 4 else 0x30)
        for name in ("sfa", "sfb"):
            values[name].fill(0x38 if case["sf_dtype"] == "float8_e4m3fn" else 0x7F)
        if case["c_dtype"] == "bfloat16":
            values["c"].view(np.uint16).fill(0x3E80)
        else:
            values["c"].view(np.dtype(case["c_dtype"])).fill(0.25)
        values["prob"].fill(0.125)
        values["amax"].fill(-np.inf)
        return values

    def checker_options(self, case):
        return {}





EXAMPLE = CudnnSm100DenseBlockscaledGemmPersistentDsreluQuant()
