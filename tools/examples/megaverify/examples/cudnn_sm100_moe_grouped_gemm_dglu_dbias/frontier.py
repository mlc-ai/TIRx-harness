# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""MoE grouped GEMM dGLU+dBias frontiers: the original's configurations covering the synchronization parameters, its
boundaries, every record on one cluster (CTA, pair), the benchmark's per-CTA work, the benchmark shapes. A
specialization with the helper launch is one ordered launch sequence."""

import contextlib

import numpy as np

from examples.example import META, Defect, Example, Fault, covering, without_after_fence, warned

_PROGRAM = __import__("pathlib").Path(__file__).with_name("program.py")
from examples.support import aligned_zeros
from . import program
from tirx_kernels.ported.cudnn.dglu import moe_grouped_gemm_dglu_dbias as original
from tirx_kernels.ported.cudnn.dglu._moe_grouped_gemm_dglu_dbias import kernel as original_kernel, spec

_BACKEND = {"cuda": {"arch": "sm_100a"}}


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
    """``like``'s mode (label prefix) on one cluster (CTA, pair) with ``shape``: every record on it."""
    base = next(c for c in (table or original.CONFIGS) if c["label"].startswith(like))
    return {**base, **shape, "label": name, "clusters": 1}


# One cluster (CTA, pair) takes every record: 5-12 records of 8 K tiles, so the two record slots, the two accumulator
# stages, every AB stage (3-5) and every C slot turn at least twice; each scheduler (static stride, dynamic ticket on
# one CTA and broadcast to a cluster), each weight mode, single CTAs and pairs, with and without multicast. In the
# 2x4 and 1x8 clusters the CTAs past N (cluster tile N 1024, 2048 > 512) still load, multicast and arrive.
_DEEP = (
    _one("one_cta_static_t128x256_8_records", "pair22", group_m_list=(256, 256)),
    _one("one_pair_static_t256x256_6_records", "pair23", group_m_list=(256,) * 3),
    _one("one_cluster_static_c2x4_5_records", "pair27", group_m_list=(256,) * 5),
    _one("one_cta_dynamic_t128x192_12_records", "tilen05"),
    _one("one_cluster_dynamic_c1x8_8_records", "pair20"),
    _one("one_cluster_static_discrete_pair_c2x4_5_records", "pair16", group_m_list=(256,) * 5),
    _one("one_cluster_dynamic_discrete_pair_c2x4_5_records", "pair00", group_m_list=(256,) * 5),
)


def _config(case):
    return {key: value for key, value in case.items() if key not in META and key != "clusters"}


def _sync_view(case):
    """The parameters that change the synchronization: helper launch and scheduler, the atom (pair or not), the tile
    N (epilogue subtiles, partial N boxes, ring depths), the cluster (multicast masks, consumer counts), the C and D
    dtypes and the B major (stage bytes, C ring depth, TMA copies per stage), the dbias reduction (its barrier)."""
    return {"weight_mode": case["weight_mode"], "sched": case["sched"], "tile": tuple(case["mma_tiler_mn"]),
            "cluster": tuple(case["cluster_shape_mn"]), "c_dtype": case["c_dtype"], "d_dtype": case["d_dtype"],
            "b_major": case["b_major"], "with_dbias": case["with_dbias"],
            "c_stages": spec.derive_for_config(_config(case))["num_c_stage"]}


# The helper launch depends on the weight mode and the scheduler together.
_SYNC_PAIRS = ("weight_mode", "sched")

# The original's CONFIGS that, with the deep frontiers, take every value of the synchronization parameters and every
# pair of weight mode and scheduler (example.covering), on their own grids (1-2 records a CTA; the c2x8, c1x16 and
# c2x4 pair clusters have CTAs past N); and the boundaries: an empty expert in the walk, N 320 (a partial N box) with
# 32 K tiles, 8 experts (more than the scheduler caches).
_MODES = covering(original.CONFIGS, pairs=_SYNC_PAIRS, covered=_DEEP, view=_sync_view)
_TAILS = tuple(c for c in original.CONFIGS if c["label"].startswith(("tail01_", "tail02_", "tail03_")))

# The benchmark's per-CTA work on one cluster (CTA, pair): at its heaviest shape (8 experts x 4096 rows, N 4096,
# K 7168) a 128x64 CTA takes 111 records, a headline pair 28, a dynamic 1x8 cluster 34, of 112 K tiles each.
_LARGE = (
    _one("large_one_cta_t128x64_112_records_k7168", "perf03", original.BENCH_CONFIGS,
         group_m_list=(256,), N=3584, K_dim=7168),
    _one("large_one_pair_t256x256_28_records_k7168", "perf00", original.BENCH_CONFIGS,
         group_m_list=(1792,), N=1024, K_dim=7168),
    _one("large_one_cluster_dynamic_c1x8_34_records_k7168", "perf08", original.BENCH_CONFIGS,
         group_m_list=(4352,), N=2048, K_dim=7168),
)

# The benchmark at its real shape: the headline pairs at the deepest K (74 pairs of 14 records of 128 K tiles), 128x64
# tiles on 148 CTAs (7 records), dynamic 2x8 clusters (7 clusters).
_PRESSURE = tuple({**_by_label(original.BENCH_CONFIGS, label), "label": "pressure_" + label} for label in (
    "perf00_e8_t16384_n4096_k8192_dnst_sw_cbf16_dbf16_bk_t256x256_c2x1_vb",
    "perf03_e4_t4096_n2048_k2048_dnst_sw_cbf16_dbf16_bk_t128x64_c1x1_vb",
    "perf01_e4_t4096_n2048_k2048_dndy_ge_cf16_df16_bn_t128x256_c2x8_s",
))


def _upstream(case):
    """Upstream verdicts on the original. Where a CTA reuses an accumulator stage, Racecheck asks for
    review of the epilogue's tcgen05.ld against the next MMA's write (no tcgen05.wait::ld); Synccheck is clean; both
    are clean on the marker-erased program. With the helper launch the main kernel reads the helper's descriptor
    images: the upstream checkers run one launch."""
    if spec.derive_for_config(_config(case))["needs_helper"] and case["weight_mode"] == "discrete":
        return {**case, "upstream_not_run": "ordered launches: the main kernel reads the helper's descriptors"}
    if case["label"] in _ACC_REUSE:
        return {**case, "expected_verdicts": {"racecheck": "review"}}
    return case


_ACC_REUSE = {c["label"] for c in _DEEP + _LARGE + _PRESSURE}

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
# and every pair of weight mode and scheduler (example.covering).
_GPU_ONLY = covering(original.CONFIGS, pairs=_SYNC_PAIRS, covered=_SMALL + _LARGE + _PRESSURE + _BENCH, view=_config)


def _aligned_fill(size, pattern, dtype=np.uint16):
    values = aligned_zeros(size, np.uint8)
    values.view(dtype)[:] = pattern
    return values


_T128 = "one_cta_static_t128x256_8_records"
_PAIR = "one_pair_static_t256x256_6_records"
_MCAST = "one_cluster_static_c2x4_5_records"
_DYN1 = "one_cta_dynamic_t128x192_12_records"
_DYN8 = "one_cluster_dynamic_c1x8_8_records"
_DISC_PAIR = "one_cluster_static_discrete_pair_c2x4_5_records"
_DYN_DISC = "one_cluster_dynamic_discrete_pair_c2x4_5_records"
_N_TAIL = "tail02_e2_t512_n320_k2048_dnst_sw_cbf16_dbf16_bk_t256x256_c2x1_vb"


def _without(text, frontiers, new=""):
    return Fault(text, new, {f: "error" for f in frontiers})


_FAULTS = {
    # ---- the repairs undone (records/cudnn_sm100_moe_grouped_gemm_dglu_dbias/plan.md, defects 1-5): one per (situation, mechanism) of each ----
    # Defect 1, the accumulator release (S1 accumulator ring, S4 pair): wait::ld, the release fence, the warp sync,
    # the acquire fence after the waits (no_fence_after_acc_full stands for the one after acc_empty), the pair scope.
    "no_load_wait": _without("                  txl.ptx.tcgen05.wait__ld.sync.aligned()\n", (_T128, _PAIR)),
    "no_release_fence": warned(_without("                  txl.ptx.tcgen05.fence__before_thread_sync()\n", (_T128, _PAIR)), 'W-tcgen'),
    "no_release_warp_sync": _without(
        "                  txl.cuda.warp_sync()\n                  with txl.if_(_elected()), txl.then_():\n",
        (_T128, _PAIR), new="                  with txl.if_(_elected()), txl.then_():\n"),
    "no_fence_after_acc_full": without_after_fence(_PROGRAM, "owns=acc_region(acc_cons.stage, R, rows=own_rows))",
                                                   {f: "warning" for f in (_T128, _PAIR)}),
    # Defect 2, the pair's TMEM deallocation handshake (S4).
    # Defect 3, the helper-written TensorMap (S5 discrete weights, tensormap proxy).
    "no_tensormap_acquire": _without('                    txl.ptx["fence.proxy.tensormap::generic.acquire.gpu"](b_desc)\n',
                                     (_DISC_PAIR, _DYN_DISC)),
    # Defects 4 and 5, the dynamic scheduler's slot release and teardown on a cluster (S4, S6).
    "no_sched_tail": _without('            if sched == "dynamic" and cluster_size > 1:\n                # The peers\' last',
                              (_DYN8, _DYN_DISC), new='            if False:\n                # The peers\' last'),
    # ---- the original's synchronization, one per (situation, mechanism) ----
    # S4: a pair's commits reach both CTAs (tcgen05.commit multicast).
    "commit_cta_group_1": _without(
        'ab_empty = mk.link(mk.contracts.Mbarrier, ab_pipe.empty, wait_hint="none", cta_group=atom_thr,',
        (_PAIR,), new='ab_empty = mk.link(mk.contracts.Mbarrier, ab_pipe.empty, wait_hint="none",'),
    # S4 and S2: a multicast stage freed by one consumer (the CTAs past N still arrive); the cluster barrier after
    # the barrier init (peers multicast into barriers not yet initialized).
    "ab_empty_one_consumer": _without("ab_pipe.empty.ptr_to([stage]), txl.uint32(ab_empty_arrivals)", (_MCAST,),
                                      new="ab_pipe.empty.ptr_to([stage]), txl.uint32(1)"),
    "no_cluster_init_wait": _without("            txl.ptx.barrier.cluster.wait()\n        else:\n", (_MCAST,),
                                     new="            pass\n        else:\n"),
    # S1: each ring's reuse (record slots, AB stages, accumulator stages, C slots).
    "no_info_empty_wait": _without(
        "                    mk.take(info_empty, info_prod.stage, at=(info_prod.stage, info_prod.phase),\n"
        "                            owns=record_slot(info_prod.stage))\n", (_T128,)),
    "no_ab_empty_wait": _without(
        "                    mk.take(ab_empty, stage, at=(stage, ab_prod.phase), owns=ab_pieces(stage))\n",
        (_T128, _MCAST)),
    "no_acc_empty_wait": _without(
        "                    mk.take(acc_empty, acc_prod.stage, at=(acc_prod.stage, acc_prod.phase),\n"
        "                            owns=acc_region(acc_prod.stage, ctas=pair))\n", (_T128, _PAIR)),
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
    # TMA completion (S3: the partial N box, 32 K tiles); the commit completion of the accumulator.
    "no_ab_full_wait": _without(
        "                        mk.take(ab_full, ab_cons.stage, at=(ab_cons.stage, ab_cons.phase),\n"
        "                                owns=ab_slot(ab_cons.stage, R, ctas=pair))\n", (_N_TAIL, _T128)),
    "no_acc_full_wait": _without(
        "                  mk.take(acc_full, acc_cons.stage, at=(acc_cons.stage, acc_cons.phase),\n"
        "                          owns=acc_region(acc_cons.stage, R, rows=own_rows))\n", (_T128,)),
    # The D staging (two bulk groups): the read wait (S1 staging reuse), the named barrier, the store's proxy fence.
    "no_staging_read_wait": _without(
        '                          txl.ptx["cp.async.bulk.wait_group.read"](txl.uint32(0))\n', (_T128,),
        new="                          pass\n"),
    "no_staging_barrier": _without(
        '                      txl.ptx["fence.proxy.async.shared::cta"]()\n'
        "                      txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))\n", (_T128,),
        new='                      txl.ptx["fence.proxy.async.shared::cta"]()\n'),
    "no_store_proxy_fence": _without(
        '                      txl.ptx["fence.proxy.async.shared::cta"]()\n'
        "                      txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))\n", (_T128,),
        new="                      txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))\n"),
    # S5 dbias: the column-sum transpose barrier.
    "no_dbias_transpose_barrier": _without(
        "                warp_base = dbias_warp_base()\n                txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))\n",
        (_T128,), new="                warp_base = dbias_warp_base()\n"),
}


class CudnnSm100MoeGroupedGemmDgluDbias(Example):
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
    # The original's defects the checker found (the port repairs them; records/cudnn_sm100_moe_grouped_gemm_dglu_dbias/plan.md).
    defects = (
        Defect("accumulator released before the epilogue lanes' tcgen05.ld complete (no wait::ld)", kind="async",
               ptx="9.7.17.8.5", control="no_load_wait"),
        Defect("no tcgen05.fence::before_thread_sync before the accumulator release", kind="tcgen05",
               ptx="9.7.17.6.4.4", control="no_release_fence"),
        Defect("no tcgen05.fence::after_thread_sync after the acc_full and acc_empty waits", kind="tcgen05",
               ptx="9.7.17.6.4.4", control="no_fence_after_acc_full"),
        Defect("acc_empty arrive from CTA 1 at .cta scope", kind="scope", ptx="8.7", control=None),
        Defect("tmem_dealloc handshake at .cta scope across the CTA pair", kind="lifetime", ptx="9.7.17.7.1",
               control=None),
        Defect("helper-written B TensorMap used without fence.proxy.tensormap::generic.acquire", kind="proxy",
               ptx="8.9.4", control="no_tensormap_acquire"),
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
        table; the main kernel reads the descriptor images and the counter the helper launch writes."""
        config = _config(case)
        d = spec.derive_for_config(config)
        m, n, k, experts = d["tokens_total"], d["N"], d["K"], d["L"]
        c_bytes = spec.dtype_bits(config["c_dtype"]) // 8
        d_bytes = spec.dtype_bits(config["d_dtype"]) // 8
        values = {
            "a": _aligned_fill(m * k * 2, 0x3E80),
            "b": _aligned_fill(experts * n * k * 2, 0x3E80),
            "c": aligned_zeros(m * 2 * n * c_bytes, np.uint8),
            "d_row": aligned_zeros(m * 2 * n * d_bytes, np.uint8),
            "padded_offsets": np.array(d["padded_offsets"], np.int32),
            "alpha": np.linspace(0.5, 1, experts, dtype=np.float32),
            "beta": np.linspace(1, 1.5, experts, dtype=np.float32),
            "prob": np.linspace(0.5, 1, m, dtype=np.float32),
            "dprob": np.zeros(m, np.float32),
        }
        values["c"].view({1: np.uint8, 2: np.uint16, 4: np.uint32}[c_bytes])[:] = (
            0x3E80 if config["c_dtype"] == "bfloat16" else 0x3400 if c_bytes == 2 else 0x3E800000)
        if d["generate_dbias"]:
            values["dbias"] = aligned_zeros(experts * 2 * n * 2, np.uint8)
        if not d["needs_helper"]:
            return values
        values["workspace"] = aligned_zeros(d["workspace_bytes"], np.uint8)
        targets = {}
        if config["weight_mode"] == "discrete":
            for expert in range(experts):
                targets[f"expert{expert}"] = _aligned_fill(n * k * 2, 0x3E80 + 0x10 * expert)
            values["b"] = aligned_zeros(experts, np.int64)
            values["b"][:] = [t.ctypes.data for t in targets.values()]
        self._targets[case["label"]] = targets
        helper = {"b": values["b"] if config["weight_mode"] == "discrete" else values["padded_offsets"],
                  "workspace": values["workspace"]}
        return [helper, values]

    def checker_options(self, case):
        targets = self._targets.pop(case["label"], None)
        return {"allocations": targets} if targets else {}





EXAMPLE = CudnnSm100MoeGroupedGemmDgluDbias()
