# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ 7b5327b32907b9dd21d85a393d62f9573d7f0116), Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""MoE block-scaled grouped GEMM dGLU+dBias frontiers: the original's configurations covering the synchronization
parameters, its boundaries, every record on one cluster (CTA, pair), the benchmark's per-CTA work, the benchmark
shapes. A specialization with the helper launch is one ordered launch sequence."""

import contextlib

import numpy as np

from examples.example import META, Defect, Example, Fault, covering, without_after_fence, warned

_PROGRAM = __import__("pathlib").Path(__file__).with_name("program.py")
from examples.support import aligned_zeros
from . import program
from tirx_kernels.ported.cudnn.dglu import moe_blockscaled_grouped_gemm_dglu_dbias as original
from tirx_kernels.ported.cudnn.dglu._moe_blockscaled_grouped_gemm_dglu_dbias import kernel as original_kernel, spec

_BACKEND = {"cuda": {"arch": "sm_100a"}}


def _config(case):
    return {key: value for key, value in case.items() if key not in META and key != "clusters"}


@contextlib.contextmanager
def clusters(case):
    """The case's persistent cluster count in the original's ``MAX_ACTIVE_CLUSTERS`` (program.py reads the same table)
    while its kernels are built; every kernel cache is cleared around it."""
    count = case.get("clusters")
    if count is None:
        yield
        return
    size = int(np.prod(case["cluster_shape_mn"]))
    real = spec.MAX_ACTIVE_CLUSTERS[size]
    caches = (original_kernel._make_kernel, program._make_kernel)
    for cache in caches:
        cache.cache_clear()
    spec.MAX_ACTIVE_CLUSTERS[size] = count
    try:
        yield
    finally:
        spec.MAX_ACTIVE_CLUSTERS[size] = real
        for cache in caches:
            cache.cache_clear()


def _by_label(table, label):
    return next(c for c in table if c["label"] == label)


def _one(name, like, table=None, **shape):
    """``like``'s mode on one cluster (CTA, pair) with ``shape``: every record on it."""
    return {**_by_label(table or original.CONFIGS, like), **shape, "label": name, "clusters": 1}


# One cluster (CTA, pair) takes every record. A single CTA, a pair and the dynamic ticket on one CTA run 6-8 records
# (the two record slots turn three times, the accumulator's two regions in both walk directions twice); the 1x4, 2x1
# and 2x2 clusters run 4-6 (their AB stages turn 4-12 times). Each scheduler (static stride, dynamic ticket on one
# CTA and broadcast to a cluster), each weight mode, FP4 and FP8 with output quantization, amax and dbias.
_DEEP = (
    _one("one_cta_static_fp4_t128_8_records",
         "tail_e4_t1280_n512_k512_dnst_sw_f4_e8v16_cbf16_dbf16_bk_t128x256_c1x1_bpa", group_m_list=[256, 256], K=1024),
    _one("one_pair_static_fp8_6_records",
         "tail_e4_t1024_n512_k512_dnst_sw_e4_e8v32_cbf16_de4_bk_t256x256_c2x1_bpvs", group_m_list=[256] * 3, K=1024),
    _one("one_cta_dynamic_fp8_8_records",
         "pair_e4_t1024_n512_k512_dndy_sw_e5_e8v32_ce5_de4_bn_t128x256_c1x1_pas", group_m_list=[256, 256]),
    _one("one_cluster_dynamic_c1x4_4_records",
         "pair_e4_t1024_n512_k512_dndy_ge_f4_e4v16_ce4_df32_bk_t128x256_c1x4_bp", group_m_list=[256, 256], K=1024),
    _one("one_pair_dynamic_discrete_ragged_6_records",
         "tail_e4_t1280_n512_k512_dcdy_sw_e4_e8v32_cbf16_de4_bk_t256x256_c2x1_bpv", group_m_list=[96, 320], K=1024),
    _one("one_cluster_static_discrete_pair_c2x2_4_records",
         "pair_e4_t1024_n512_k512_dcst_sw_e5_e8v32_cbf16_de4_bn_t256x256_c2x2_bpavs"),
)


def _sync_view(case):
    """The parameters that change the synchronization: helper launch and scheduler, the atom (pair or not), the
    cluster (multicast masks, consumer counts), the A/B and scale formats (MMA kind, K tile, scale copies, stage
    bytes), the C and D dtypes (C ring depth, the D_col staging and scale stores of an FP8 output), the B major (TMA
    copies), the dbias and amax reductions (their barriers)."""
    return {"weight_mode": case["weight_mode"], "sched": case["sched"], "tile_m": case["mma_tiler_mn"][0],
            "cluster": tuple(case["cluster_shape_mn"]), "ab_dtype": case["ab_dtype"],
            "sf": (case["sf_dtype"], case["sf_vec_size"]), "c_dtype": case["c_dtype"], "d_dtype": case["d_dtype"],
            "b_major": case["b_major"], "with_dbias": case["with_dbias"], "with_amax": case["with_amax"],
            "c_stages": spec.derive_for_config(_config(case))["num_c_stage"]}


# The helper launch depends on the weight mode and the scheduler together; the scale copies and their commits on the
# A/B format and the atom.
_SYNC_PAIRS = ("weight_mode", "sched", "tile_m", "ab_dtype")

# The original's CONFIGS that, with the deep frontiers, take every value of the synchronization parameters and every
# pair of the _SYNC_PAIRS (example.covering), on their own grids; and the boundaries: an empty expert in the walk,
# N 320 (a partial N box) with K 2048, 8 experts (more than the scheduler caches).
_MODES = covering(original.CONFIGS, pairs=_SYNC_PAIRS, covered=_DEEP, view=_sync_view)
_TAILS = tuple(_by_label(original.CONFIGS, label) for label in (
    "tail_e4_t1024_n512_k512_dnst_sw_e4_e8v32_cbf16_de4_bk_t256x256_c2x1_bpv",
    "tail_e4_t1024_n320_k2048_dnst_sw_f4_e8v16_cbf16_dbf16_bk_t128x256_c1x1_bpa",
    "tail_e8_t2048_n512_k512_dnst_sw_e4_e8v32_cbf16_de4_bk_t256x256_c2x1_bpv",
))

# The benchmark's per-CTA work on one cluster (CTA, pair) at its heaviest shape (8 experts x 4096 rows, N 4096,
# K 7168): a headline pair takes 28 records of 56 K tiles, a discrete FP8 CTA 28 (perf05), a dynamic FP4 2x4
# cluster 35 of 28 (perf10).
_LARGE = (
    _one("large_one_pair_headline_28_records_k7168",
         "perf00_e8_t32768_n4096_k7168_dnst_sw_e4_e8v32_cbf16_de4_bk_t256x256_c2x1_bpv", original.BENCH_CONFIGS,
         group_m_list=[1792], N=1024),
    _one("large_one_cta_discrete_28_records_k7168",
         "perf05_e8_t32768_n4096_k7168_dcst_sw_e5_e8v32_ce5_de4_bn_t128x256_c1x1_bpas", original.BENCH_CONFIGS,
         group_m_list=[1792], N=512),
    _one("large_one_cluster_dynamic_c2x4_35_records_k7168",
         "perf10_e8_t32768_n4096_k7168_dndy_sw_f4_e8v16_cf32_df32_bk_t128x256_c2x4_v", original.BENCH_CONFIGS,
         group_m_list=[256 * 35], N=1024),
)

# The benchmark at its real shape: the headline pairs at the deepest K (74 pairs of 14 records of 64 K tiles), FP8
# discrete single CTAs on 148 clusters, dynamic FP4 2x4 clusters.
_PRESSURE = tuple({**_by_label(original.BENCH_CONFIGS, label), "label": "pressure_" + label} for label in (
    "perf00_e8_t16384_n4096_k8192_dnst_sw_e4_e8v32_cbf16_de4_bk_t256x256_c2x1_bpv",
    "perf05_e4_t4096_n2048_k2048_dcst_sw_e5_e8v32_ce5_de4_bn_t128x256_c1x1_bpas",
    "perf10_e4_t4096_n2048_k2048_dndy_sw_f4_e8v16_cf32_df32_bk_t128x256_c2x4_v",
))


def _upstream(case):
    """The upstream checkers run one launch: with discrete weights the main kernel reads the helper's descriptors."""
    if case["weight_mode"] == "discrete":
        return {**case, "upstream_not_run": "ordered launches: the main kernel reads the helper's descriptors"}
    return case


_SMALL = tuple(_upstream(c) for c in _MODES + _TAILS + _DEEP)
_LARGE = tuple(_upstream(c) for c in _LARGE)
_PRESSURE = tuple(_upstream(c) for c in _PRESSURE)

# The benchmark sweep along tokens (4 experts, N 4096, K 2048, static dense CTA pairs).
_COST = tuple({**c, "series": "tokens", "size": c["group_m_list"][0] * len(c["group_m_list"])}
              for c in original.BENCH_CONFIGS
              if c["label"].startswith("sweep00_e4_") and c["label"].split("_")[4] == "k2048"
              and c["group_m_list"][0] <= 2048)

_BENCH = tuple(original.BENCH_CONFIGS)

# The original's CONFIGS that, with the frontiers, pressure and benchmark rows, take every value of every parameter
# and every pair of the _SYNC_PAIRS (example.covering).
_GPU_ONLY = covering(original.CONFIGS, pairs=_SYNC_PAIRS, covered=_SMALL + _LARGE + _PRESSURE + _BENCH, view=_config)

# One byte of 1.0 per element format (FP4 packs two), the scale 1.0, and 0.25 for C.
_ONE = {"float4_e2m1fn": 0x22, "float8_e4m3fn": 0x38, "float8_e5m2": 0x3C}
_SCALE_ONE = {"float8_e8m0fnu": 127, "float8_e4m3fn": 0x38}
_QUARTER = {"bfloat16": (np.uint16, 0x3E80), "float16": (np.uint16, 0x3400), "float32": (np.uint32, 0x3E800000),
            "float8_e4m3fn": (np.uint8, 0x28), "float8_e5m2": (np.uint8, 0x34)}


def _filled(size, value, dtype=np.uint8):
    values = aligned_zeros(size, np.uint8)
    values.view(dtype)[:] = value
    return values


_T128 = "one_cta_static_fp4_t128_8_records"
_PAIR = "one_pair_static_fp8_6_records"
_DYN1 = "one_cta_dynamic_fp8_8_records"
_DYN4 = "one_cluster_dynamic_c1x4_4_records"
_DYN_DISC = "one_pair_dynamic_discrete_ragged_6_records"
_DISC_PAIR = "one_cluster_static_discrete_pair_c2x2_4_records"
_N_TAIL = "tail_e4_t1024_n320_k2048_dnst_sw_f4_e8v16_cbf16_dbf16_bk_t128x256_c1x1_bpa"


def _without(text, frontiers, new=""):
    return Fault(text, new, {f: "error" for f in frontiers})


_FAULTS = {
    # ---- the repairs undone (records/cudnn_sm100_moe_blockscaled_grouped_gemm_dglu_dbias/plan.md, defects 1-6): one per (situation, mechanism) of each ----
    # Defect 1, the accumulator's early release (S1 accumulator, S4 pair): the release fence, the warp sync, the
    # acquire fence after the waits (no_fence_after_acc_full stands for the one after acc_empty), the pair scope.
    "no_release_fence": warned(_without("                              txl.ptx.tcgen05.fence__before_thread_sync()\n",
                                 (_T128, _PAIR)), 'W-tcgen'),
    "no_release_warp_sync": _without(
        "                              txl.cuda.warp_sync()\n"
        "                              with txl.if_(_elected()), txl.then_():\n",
        (_T128, _PAIR), new="                              with txl.if_(_elected()), txl.then_():\n"),
    "no_fence_after_acc_full": without_after_fence(
        _PROGRAM, 'owns=acc_region(txl.cast(acc_column, "int32"), R, rows=own_rows))',
        {f: "warning" for f in (_T128, _PAIR)}),
    # Defect 2, the pair's TMEM deallocation handshake (S4).
    # Defect 3, the helper-written TensorMaps (S5 discrete weights; no_b_tensormap_acquire stands for SFB's).
    "no_b_tensormap_acquire": _without(
        '                    txl.ptx["fence.proxy.tensormap::generic.acquire.gpu"](b_desc)\n', (_DISC_PAIR, _DYN_DISC)),
    # Defects 4 and 5, the dynamic scheduler's slot release and teardown on a cluster (S4, S6); a cluster that is
    # one pair orders the last arrival through the deallocation handshake (records/cudnn_sm100_moe_blockscaled_grouped_gemm_dglu_dbias/plan.md, defect 5).
    "no_sched_tail": _without('            if sched == "dynamic" and cluster_size > 1:\n                # The peers\' last',
                              (_DYN4,), new='            if False:\n                # The peers\' last'),
    # Defect 6, the last record's loads before the deallocation.
    "no_teardown_tmem_fence": _without(
        "                txl.ptx.tcgen05.wait__ld.sync.aligned()\n"
        "                txl.ptx.tcgen05.fence__before_thread_sync()\n", (_T128, _PAIR), new="                pass\n"),
    # ---- the original's synchronization, one per (situation, mechanism) ----
    # S4: a pair's commits reach both CTAs (tcgen05.commit multicast).
    "commit_cta_group_1": _without(
        'ab_empty = mk.link(mk.contracts.Mbarrier, ab_pipe.empty, wait_hint="none", cta_group=atom_thr,',
        (_PAIR,), new='ab_empty = mk.link(mk.contracts.Mbarrier, ab_pipe.empty, wait_hint="none",'),
    # S4 and S2: a multicast stage freed by one consumer (in the 1x4 cluster two CTAs are past N and still arrive);
    # the cluster barrier after the barrier init.
    "ab_empty_one_consumer": _without("ab_pipe.empty.ptr_to([stage]), txl.uint32(ab_empty_arrivals)",
                                      (_DYN4, _DISC_PAIR), new="ab_pipe.empty.ptr_to([stage]), txl.uint32(1)"),
    "no_cluster_init_wait": _without("            txl.ptx.barrier.cluster.wait()\n        else:\n", (_DISC_PAIR,),
                                     new="            pass\n        else:\n"),
    # S1 accumulator: the original's wait::ld before the early release.
    "no_release_load_wait": _without('                              txl.ptx["tcgen05.wait::ld.sync.aligned"]()\n',
                                     (_T128, _PAIR)),
    # S1: each ring's reuse (record slots, AB stages, the accumulator stage, C slots).
    "no_info_empty_wait": _without(
        "                    mk.take(info_empty, info_prod.stage, at=(info_prod.stage, info_prod.phase),\n"
        "                            owns=record_slot(info_prod.stage))\n", (_T128,)),
    "no_ab_empty_wait": _without(
        "                    mk.take(ab_empty, stage, at=(stage, ab_prod.phase), owns=ab_pieces(stage))\n",
        (_T128, _DISC_PAIR)),
    "no_acc_empty_wait": _without(
        "                    mk.take(acc_empty, acc_prod.stage, at=(acc_prod.stage, acc_prod.phase),\n"
        "                            owns=acc_region(txl.if_then_else(acc_prod.phase == txl.uint32(0), "
        "txl.int32(overlap),\n"
        "                                                             txl.int32(0)), ctas=pair))\n", (_T128, _PAIR)),
    "no_c_empty_wait": _without(
        "                        mk.take(c_empty, c_prod.stage, at=(c_prod.stage, c_prod.phase), owns=c_rows(c_prod.stage))\n",
        (_T128,)),
    # S1 C ring: the epilogue's generic reads of a C slot before the next TMA write (proxy fence).
    "no_c_proxy_fence": _without(
        '                          txl.ptx["fence.proxy.async.shared::cta"]()\n                          txl.cuda.warp_sync()\n',
        (_T128,), new="                          txl.cuda.warp_sync()\n"),
    # S6: the record the scheduler publishes (dynamic ticket on one CTA).
    "no_info_full_wait": _without(
        "                mk.take(info_full, state.stage, at=(state.stage, state.phase), owns=record_slot(state.stage, R))\n",
        (_DYN1, _T128)),
    # TMA completion (S3: the partial N box, K 2048); the commit completion of the accumulator.
    "no_ab_full_wait": _without(
        "                        mk.take(ab_full, ab_cons.stage, at=(ab_cons.stage, ab_cons.phase),\n"
        "                                owns=ab_slot(ab_cons.stage, R, ctas=pair))\n", (_N_TAIL, _T128)),
    "no_acc_full_wait": _without(
        "                  mk.take(acc_full, acc_cons.stage, at=(acc_cons.stage, acc_cons.phase),\n"
        '                          owns=acc_region(txl.cast(acc_column, "int32"), R, rows=own_rows))\n', (_T128,)),
    # The D staging (two bulk groups; D_col with an FP8 output): the read wait, the named barrier, the store's fence.
    "no_staging_read_wait": _without(
        '                          txl.ptx["cp.async.bulk.wait_group.read"](txl.uint32(0))\n', (_T128, _PAIR),
        new="                          pass\n"),
    "no_staging_barrier": _without(
        '                      txl.ptx["fence.proxy.async.shared::cta"]()\n'
        "                      txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))\n", (_T128,),
        new='                      txl.ptx["fence.proxy.async.shared::cta"]()\n'),
    "no_store_proxy_fence": _without(
        '                      txl.ptx["fence.proxy.async.shared::cta"]()\n'
        "                      txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))\n", (_T128,),
        new="                      txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))\n"),
    # S5 dbias: the column-sum transpose barrier; S5 amax: lane 0 of warp 0 reads the four warps' maxima.
    "no_dbias_transpose_barrier": _without(
        "                        txl.ptx.st.shared.b32(smem.ptr_to([slot]), fragment[n])\n"
        "                txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))\n", (_T128,),
        new="                        txl.ptx.st.shared.b32(smem.ptr_to([slot]), fragment[n])\n"),
    "no_amax_scratch_barrier": _without(
        "                        txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))\n"
        "                        with (\n"
        "                            txl.if_(txl.And(epi_warp == txl.int32(0), epi_lane == txl.int32(0))),",
        (_T128,), new="                        with (\n"
                      "                            txl.if_(txl.And(epi_warp == txl.int32(0), epi_lane == txl.int32(0))),"),
}


class CudnnSm100MoeBlockscaledGroupedGemmDgluDbias(Example):
    original, program = original, program
    backend = _BACKEND
    meta = frozenset({"clusters"})
    small = _SMALL
    large = _LARGE
    pressure = _PRESSURE
    gpu_only = _GPU_ONLY
    cost = _COST
    bench = _BENCH
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/cudnn_sm100_moe_blockscaled_grouped_gemm_dglu_dbias/plan.md).
    defects = (
        Defect("no tcgen05.fence::before_thread_sync before the accumulator's early release", kind="tcgen05",
               ptx="9.7.17.6.4.4", control="no_release_fence"),
        Defect("no tcgen05.fence::after_thread_sync after the acc_full and acc_empty waits", kind="tcgen05",
               ptx="9.7.17.6.4.4", control="no_fence_after_acc_full"),
        Defect("acc_empty arrive from CTA 1 at .cta scope", kind="scope", ptx="8.7", control=None),
        Defect("tmem_dealloc handshake at .cta scope across the CTA pair", kind="lifetime", ptx="9.7.17.7.1",
               control=None),
        Defect("TMEM deallocated after the last record's loads with no tcgen05.wait::ld and fence", kind="async",
               ptx="9.7.17.6.4.5", control="no_teardown_tmem_fence"),
        Defect("helper-written B and SFB TensorMaps used without fence.proxy.tensormap::generic.acquire",
               kind="proxy", ptx="8.9.4", control="no_b_tensormap_acquire"),
        Defect("dynamic scheduler's slot release at .cta scope across the cluster", kind="scope", ptx="8.7",
               control=None),
        Defect("peers' last scheduler-slot arrivals may reach the leader CTA after it exits", kind="lifetime",
               ptx="2.2.2", control="no_sched_tail"),
    )

    def __init__(self):
        super().__init__()
        self._targets = {}

    def get_kernel(self, module, case):
        """The launch sequence: the helper and the main kernel, or the main kernel alone."""
        with clusters(case):
            kernels = module.get_kernel(**self.arguments(case), backend_config=self.backend)
        return kernels[0] if len(kernels) == 1 else tuple(kernels)

    def checker_inputs(self, case):
        """Nonzero inputs (one dict per launch). Discrete weights are real expert allocations behind the pointer
        tables; the main kernel reads the descriptor images and the counter the helper launch writes."""
        config = _config(case)
        d = spec.derive_for_config(config)
        m, n, k, experts = d["tokens_total"], d["N"], d["K"], d["L"]
        n_out = d["n_out"]
        ab_bits = spec.dtype_bits(config["ab_dtype"])
        c_type, c_quarter = _QUARTER[config["c_dtype"]]
        d_bytes = m * n_out * spec.dtype_bits(config["d_dtype"]) // 8
        scale = _SCALE_ONE[config["sf_dtype"]]
        values = {
            "a": _filled(m * k * ab_bits // 8, _ONE[config["ab_dtype"]]),
            "b": _filled(experts * n * k * ab_bits // 8, _ONE[config["ab_dtype"]]),
            "sfa": _filled(int(np.prod(d["sf_shape_a"])), scale),
            "sfb": _filled(int(np.prod(d["sf_shape_b"])), scale),
            "c": _filled(m * n_out * spec.dtype_bits(config["c_dtype"]) // 8, c_quarter, c_type),
            "d_row": aligned_zeros(d_bytes, np.uint8),
        }
        if d["generate_sfd"]:
            values.update(d_col=aligned_zeros(d_bytes, np.uint8),
                          sfd_row=aligned_zeros(int(np.prod(d["sf_shape_d_row"])), np.uint8),
                          sfd_col=aligned_zeros(int(np.prod(d["sf_shape_d_col"])), np.uint8),
                          norm_const=np.array([0.01], np.float32))
        if d["generate_amax"]:
            values["amax"] = np.full(experts * 2, -np.inf, np.float32)
        values.update(padded_offsets=np.cumsum([spec.align_up(rows, spec.FIX_PAD_SIZE)
                                                for rows in config["group_m_list"]]).astype(np.int32),
                      alpha=np.linspace(0.5, 1, experts, dtype=np.float32),
                      beta=np.linspace(1, 1.5, experts, dtype=np.float32))
        if config["with_prob"]:
            values.update(prob=np.linspace(0.5, 1, m, dtype=np.float32), dprob=np.zeros(m, np.float32))
        if d["generate_dbias"]:
            values["dbias"] = aligned_zeros(experts * n_out * 2, np.uint8)
        if not d["needs_helper"]:
            return values
        values["workspace"] = aligned_zeros(d["workspace_bytes"], np.uint8)
        targets = {}
        if config["weight_mode"] == "discrete":
            for name in ("b", "sfb"):
                dense = values[name]
                stride = len(dense) // experts
                pointers = aligned_zeros(experts, np.int64)
                for expert in range(experts):
                    target = aligned_zeros(stride, np.uint8)
                    target[:] = dense[expert * stride:(expert + 1) * stride]
                    targets[f"{name}{expert}"] = target
                    pointers[expert] = target.ctypes.data
                values[name] = pointers
        self._targets[case["label"]] = targets
        discrete = config["weight_mode"] == "discrete"
        helper = {"b": values["b"] if discrete else values["padded_offsets"],
                  "sfb": values["sfb"] if discrete else values["padded_offsets"],
                  "workspace": values["workspace"]}
        return [helper, values]

    def checker_options(self, case):
        targets = self._targets.pop(case["label"], None)
        return {"allocations": targets} if targets else {}





EXAMPLE = CudnnSm100MoeBlockscaledGroupedGemmDgluDbias()
