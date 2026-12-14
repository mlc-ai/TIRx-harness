# This file is a TIRx port of code from DeepGEMM
# (https://github.com/deepseek-ai/DeepGEMM @ 559d79fb), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for DeepGEMM's SM100 FP8/FP4 1D1D GEMM: the shared kernel, specialized through each of the
five public entries (`entry`) at a small persistent grid."""

from __future__ import annotations

import importlib
from dataclasses import replace

import numpy as np
from tirx_kernels.ported.deepgemm._sm100_fp8_fp4_gemm_1d1d.spec import (
    GemmType,
    Major,
    align_up,
    get_theoretical_mk_alignment,
    make_actual_ms,
)

from examples.example import warned, META, Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.deepgemm._sm100_fp8_fp4_gemm_1d1d import kernel as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "entry", "rows",
         "release", "run_m"}
_ENTRIES = {
    "dense": "fp8_gemm_1d1d",
    "bmm": "fp8_bmm",
    "m_contiguous": "m_grouped_fp8_gemm_contiguous",
    "m_masked": "m_grouped_fp8_gemm_masked",
    "k_grouped": "k_grouped_fp8_gemm_contiguous",
}


def _entry(config):
    return importlib.import_module(f"tirx_kernels.ported.deepgemm.{_ENTRIES[config['entry']]}")


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


def spec_of(config):
    """The entry's specialization; a `release` case keeps the 148-SM release geometry (tiles, stages, swap, cluster)
    and shrinks only the baked N and K and the grid."""
    entry = _entry(config)
    values = _config(config)
    if "release" not in config:
        return entry._spec_for(values)
    full = entry._spec_for({**values, "num_sms": 148})
    n, k, sms = config["release"]
    return replace(full, shape_n=n, shape_k=k, num_sms=sms)


def case(label, entry, **values):
    return {"label": label, "entry": entry, **values}


def release(label, entry, n_blocks, k_blocks, run_m, sms=2, **values):
    """A release config's geometry (from its own shape) at `n_blocks` x `k_blocks` blocks of N and K, `run_m` rows,
    on `sms` CTAs."""
    spec = _entry({"entry": entry})._spec_for({**values, "num_sms": 148})
    return {"label": label, "entry": entry, "release": (spec.block_n * n_blocks, spec.block_k * k_blocks, sms),
            "run_m": run_m, **values}


def dense(label, M, N, K, sms=2, **values):
    return case(f"dense_{label}", "dense", M=M, N=N, K=K, num_sms=sms, **values)


def bmm(label, expr, H, R, D, B, sms=2):
    return case(f"bmm_{label}", "bmm", expr=expr, H=H, R=R, D=D, B=B, num_sms=sms)


def m_contiguous(label, groups, m, N, K, sms=2, **values):
    return case(f"mcontig_{label}", "m_contiguous", num_groups=groups, expected_m_per_group=m, N=N, K=K, seed=3,
                num_sms=sms, **values)


def m_masked(label, rows, expected, N, K, sms=2, **values):
    return {**case(f"masked_{label}", "m_masked", num_groups=len(rows), expected_m_per_group=expected, N=N, K=K,
                   seed=0, num_sms=sms, **values), "rows": list(rows)}


def k_grouped(label, gran, alignment, sms=2, **values):
    return case(f"kgroup_{label}", "k_grouped", num_groups=3, M=128, N=128, expected_k_per_group=512, gran_k=gran,
                k_alignment=alignment, seed=2, num_sms=sms, **values)


# Rings: the K-block ring (`num_stages`, 4-11), the two accumulators, the two TMA store stages. The schedule is
# static and persistent (block `it * num_sms + cta`), its items set by the shapes and the grouped layouts. Clusters of
# two CTAs (`num_multicast` 2) share the MMA's commits and arrive on CTA 0's `with_sf` and `tmem_empty`.
_SMALL_CASES = (
    # One cluster, every ring reused (items >= 2 x 2 + 1, K blocks >= 2 x stages + 1 a CTA): the pair without swap
    # (5 items of 4 K blocks, 7 stages), the pair with swap-AB (10 items, 11 stages), one CTA a block (swap-AB,
    # accumulation: 5 items of 4 K blocks, 5 stages).
    dense("deep_pair", 1280, 128, 512),
    dense("deep_swap", 32, 2560, 512),
    dense("deep_single_acc", 2080, 128, 512, accumulate=True),
    dense("mnmn_fp32_acc", 128, 128, 1024, major_a="mn", major_b="mn", cd_dtype="fp32", accumulate=True),
    dense("bfp4", 256, 128, 1024, b_dtype="fp4"),
    dense("acc_bf16", 128, 128, 1024, accumulate=True),
    dense("swap_kmn", 32, 256, 1024, major_b="mn"),
    dense("m200_n96_k640_sm4", 200, 96, 640, sms=4),
    bmm("bhr_hdr_bhd", "bhr,hdr->bhd", 2, 256, 128, 256),
    bmm("bhd_hdr_bhr", "bhd,hdr->bhr", 2, 256, 128, 128),
    bmm("bhd_bhr_hdr", "bhd,bhr->hdr", 2, 128, 128, 1024),
    m_contiguous("g2_m129", 2, 129, 256, 1024),
    m_contiguous("g2_m129_psum", 2, 129, 256, 1024, use_psum_layout=True),
    m_contiguous("g2_m129_psum_zp", 2, 129, 256, 1024, use_psum_layout=True, ensure_zero_padding=True),
    m_contiguous("g2_m129_bfp4", 2, 129, 256, 1024, b_dtype="fp4"),
    m_contiguous("g2_m129_bmn", 2, 129, 256, 1024, major_b="mn"),
    m_masked("e128_0_129", (0, 129), 128, 128, 1024),
    m_masked("e20_1_31", (1, 31), 20, 128, 1024),
    m_masked("e128_bfp4", (128, 257), 128, 128, 1024, b_dtype="fp4"),
    k_grouped("gran32_al32", 32, 32),
    k_grouped("gran128_al128_empty", 128, 128, empty_group=True),
    k_grouped("gran32_al160_psum_short", 32, 160, use_psum_layout=True, short_first_group=True),
    k_grouped("gran128_al224_psum", 128, 224, use_psum_layout=True),
)


# The benchmark's per-CTA work on one cluster, in the benchmark's geometry: the dense N 7168, K 16384 row (7 items of
# 128 K blocks a CTA) and the M-grouped 4 x 8192, N 6144, K 7168 row (about 48 items of 56 K blocks a CTA).
_LARGE_CASES = (
    dense("large_m256_n1568_k16384", 256, 1568, 16384),
    m_contiguous("large_g4_m2688_n256_k7168", 4, 2688, 256, 7168),
)


def _bench(entry, label):
    module = importlib.import_module(f"tirx_kernels.ported.deepgemm.{_ENTRIES[entry]}")
    return next(c for c in module.BENCH_CONFIGS if c["label"] == label)


# Benchmark rows at their real shape on 148 CTAs: the dense row of the cost series, the lightest masked row (its
# masked counts the entry's own, `make_actual_ms`).
_MASKED_BENCH = _bench("m_masked", "g6_m1024_n4096_k2048")
_PRESSURE_CASES = (
    {**_bench("dense", "m4096_n7168_k2048"), "label": "pressure_dense_m4096_n7168_k2048", "entry": "dense",
     "num_sms": 148},
    {**_MASKED_BENCH, "label": "pressure_masked_g6_m1024_n4096_k2048", "entry": "m_masked", "num_sms": 148,
     "rows": list(make_actual_ms(_MASKED_BENCH["num_groups"], _MASKED_BENCH["expected_m_per_group"],
                                 _MASKED_BENCH["seed"]))},
)


def _upstream(c):
    """Upstream Racecheck and Synccheck ask for review where the scale-factor area rounds a tile up to 128 rows:
    the transposer reads (and the MMAs never use) the rows the TMA box does not fill, on each stage's first use.
    A CTA pair's port releases with mk's ``fence.release.sync_restrict::shared::cta.cluster`` helper, which
    upstream NumSim does not parse (its PTX table has no such row): the erased program is incomplete there."""
    spec = spec_of(c)
    expected = {}
    if not (spec.sf_block_m == spec.block_m and spec.sf_block_n == spec.block_n):
        expected = {"racecheck": "review", "synccheck": "review", "racecheck-port": "review", "synccheck-port": "review"}
    if spec.num_multicast == 2:
        expected.update({"racecheck-port": "incomplete", "synccheck-port": "incomplete"})
    return expected


def _with_upstream(cases):
    return tuple({**c, "expected_verdicts": _upstream(c)} if _upstream(c) else c for c in cases)


_SMALL_CASES, _LARGE_CASES, _PRESSURE_CASES = map(_with_upstream, (_SMALL_CASES, _LARGE_CASES, _PRESSURE_CASES))
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES


# The release geometry of M = 4096, N = 7168, K = 2048 on the full grid, N = 7168, K = 1024; M grows.
_COST_CASES = tuple(
    {**release(f"cost_m{m}", "dense", 32, 8, m, sms=148, M=4096, N=7168, K=2048), "series": "M", "size": m}
    for m in (1024, 2048, 4096)
)
# Every entry's own configurations (GPU test) and benchmark matrix (timing), each tagged with its entry.
_GPU_BENCH_CASES = tuple(
    {**config, "label": f"bench_{entry}_{config['label']}", "entry": entry} for entry, module in _ENTRIES.items()
    for config in importlib.import_module(f"tirx_kernels.ported.deepgemm.{module}").BENCH_CONFIGS
)

# The original's configurations of each entry that, with the frontiers, pressure and benchmark rows, take every value
# and every pair of the parameters that change the rings' use: the B scale granularity (FP4), accumulation and the
# B major (dense); the layout and zero padding (M-grouped contiguous); granularity, layout, empty and short groups
# (K-grouped). A parameter a case leaves at its default counts as that default.
_DEFAULTS = {
    "dense": {"major_a": "k", "major_b": "k", "accumulate": False, "cd_dtype": "bf16", "b_dtype": "fp8"},
    "bmm": {},
    "m_contiguous": {"major_b": "k", "b_dtype": "fp8", "use_psum_layout": False, "ensure_zero_padding": False},
    "m_masked": {"b_dtype": "fp8"},
    "k_grouped": {"use_psum_layout": False, "empty_group": False, "short_first_group": False},
}
_PAIRS = {
    "dense": ("b_dtype", "accumulate", "major_b"),
    "bmm": (),
    "m_contiguous": ("use_psum_layout", "ensure_zero_padding", "b_dtype"),
    "m_masked": (),
    "k_grouped": ("gran_k", "use_psum_layout", "empty_group", "short_first_group"),
}


def _gpu_only():
    chosen = ()
    for entry, module in _ENTRIES.items():
        defaults = _DEFAULTS[entry]

        def view(c):
            return {**defaults, **{k: v for k, v in c.items()
                                   if k not in META | {"entry", "seed", "num_sms", "rows", "release", "run_m"}}}

        configs = [{**c, "label": f"gpu_{entry}_{c['label']}", "entry": entry}
                   for c in importlib.import_module(f"tirx_kernels.ported.deepgemm.{module}").CONFIGS]
        covered = [c for c in _CHECKER_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES if c["entry"] == entry]
        chosen += covering(configs, pairs=_PAIRS[entry], covered=covered, view=view)
    return chosen


_GPU_ONLY = _gpu_only()

_DEEP_PAIR, _DEEP_SWAP, _DEEP_SINGLE = "dense_deep_pair", "dense_deep_swap", "dense_deep_single_acc"
_PAIR_DEEP = {_DEEP_PAIR: "error", _DEEP_SWAP: "error"}


def _removed(old, frontiers, count=1, new=""):
    return Fault(old, new, {f: "error" for f in frontiers}, count)


def _no_wait(old, frontiers):
    """The take whose ``mk.take(`` line is ``old`` removed (its arguments still evaluated)."""
    return Fault(old, old.replace("mk.take(", "(lambda *_, **__: None)("), {f: "error" for f in frontiers})


_STORE_RELEASE = ("                                        txl.ptx.fence.proxy.async_.shared__cta()\n"
                  "                                        txl.ptx.bar.sync(\n"
                  "                                            txl.uint32(EPILOGUE_NAMED_BARRIER),\n"
                  "                                            txl.uint32(num_store_threads),\n"
                  "                                        )\n")

def _accepted(fault):
    """A control that is not a defect: clean on its frontiers."""
    import dataclasses

    return dataclasses.replace(fault, expect={f: {"verdict": "clean"} for f in fault.expect})

_FAULTS = {
    # ---- the pair repair (S4): the transposer's and the epilogue's arrives on CTA 0 and the MMA's waits back at CTA
    # scope ----
    # ---- the scale-copy repair (S5 prefix-sum layout without zero padding): every SFA chunk copied whatever the
    # narrowed MMAs read ----
    # (With zero padding `use_effective_m` is false: the branch is not traced, so the control has no `_psum_zp` cell.)
    "copy_unread_scale_chunks": Fault(
        "                                                                if use_effective_m\n",
        "                                                                if False\n",
        {"mcontig_g2_m129_psum": "error"}),
    # ---- S1 K-block ring: the loader's wait for the commit (multicast to the pair; one CTA's own); the transposer's
    # proxy fence before rewriting a stage the previous MMAs read; its warp barrier between the in-place loads and
    # stores ----
    "no_empty_wait": _no_wait(
        "                                        mk.take(\n                                            empty,\n",
        (_DEEP_PAIR, _DEEP_SINGLE)),
    # Not a defect: the stage's TMA completion fences async -> generic (PTX 9.7.9.26.2), and the previous round's
    # tcgen05.cp read before these generic writes is an async-read -> generic-write proxy WAR, which is no error.
    "no_transpose_reuse_fence": _accepted(_removed(
        "                                # stores reuse the same shared bytes.\n"
        "                                txl.ptx.fence.proxy.async_.shared__cta()\n", (_DEEP_PAIR,),
        new="                                # stores reuse the same shared bytes.\n")),
    "no_transpose_warp_sync": _removed(
        "                                            txl.ptx.bar.warp.sync(txl.uint32(0xFFFFFFFF))\n"
        "                                            txl.ptx.st.shared.v4.u32(\n"
        "                                                smem_sfa",
        (_DEEP_PAIR,),
        new="                                            txl.ptx.st.shared.v4.u32(\n"
            "                                                smem_sfa"),
    # ---- S1 accumulators: the epilogue's commit wait, its release fence and loads (both epilogue forms) ----
    "no_tmem_full_wait": _no_wait("                            mk.take(\n                                tmem_full,\n",
                                  (_DEEP_PAIR,)),
    "no_accumulator_release_fence": warned(_removed(
        "txl.ptx.tcgen05.fence__before_thread_sync()\n"
        "                                                mk.give(\n"
        "                                                    tmem_empty,",
        (_DEEP_PAIR, _DEEP_SWAP), count=2,
        new="mk.give(\n                                                    tmem_empty,"), 'W-tcgen'),
    "no_load_wait": _removed("txl.ptx.tcgen05.wait__ld.sync.aligned()\n", (_DEEP_PAIR, _DEEP_SWAP), count=4,
                             new="pass\n"),
    # ---- S1 TMA store stages (both epilogue forms): the bulk read wait, the proxy fence, the named barrier ----
    "no_store_read_wait": _removed(
        "txl.ptx.cp.async_.bulk.wait_group(\n"
        "                                                    NUM_TMA_STORE_STAGES - 1\n"
        "                                                )",
        (_DEEP_PAIR, _DEEP_SWAP), count=2, new="pass"),
    "no_store_proxy_fence": _removed(
        _STORE_RELEASE, (_DEEP_PAIR, _DEEP_SWAP), count=2,
        new=_STORE_RELEASE.replace("                                        txl.ptx.fence.proxy.async_.shared__cta()\n",
                                   "")),
    "no_store_barrier": _removed(
        _STORE_RELEASE, (_DEEP_PAIR, _DEEP_SWAP), count=2,
        new="                                        txl.ptx.fence.proxy.async_.shared__cta()\n"),
    # ---- S2 / S3: the transposer reads a stage before its TMA completes (partial boxes; the items after an empty
    # group) ----
    "no_full_wait": _no_wait("                                mk.take(\n                                    full,\n",
                             ("dense_m200_n96_k640_sm4", "masked_e128_0_129", "kgroup_gran128_al128_empty")),
    # ---- S4: CTA 0 deallocates and exits while CTA 1 still uses the pair's Tensor Memory and barriers ----
    "no_teardown_cluster_barrier": _removed(
        "            txl.ptx.barrier.cluster.wait.acquire.aligned()\n        else:\n"
        "            txl.ptx.bar.sync(txl.uint32(0))\n\n        # The allocating warp",
        (_DEEP_PAIR,),
        new="        else:\n            txl.ptx.bar.sync(txl.uint32(0))\n\n        # The allocating warp"),
}


# ---- offline inputs: host TensorMaps over zeroed, 128-byte aligned arrays ---------------------------------------

def _aligned_zeros(shape, dtype):
    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    storage = np.zeros(n + 128, np.uint8)
    offset = -storage.ctypes.data % 128
    return storage[offset : offset + n].view(dtype).reshape(shape)


def _tensor_map(base, shape, strides, box, dtype, swizzle=0):
    if swizzle:
        element_bytes = {"bfloat16": 2, "float32": 4}.get(dtype, 1)
        box = (swizzle // element_bytes, *box[1:])
    from tirx_harness.numsim.cases import TensorMap  # checker inputs only
    return TensorMap(
        base=base,
        global_shape=shape,
        global_strides=strides,
        box_shape=box,
        element_strides=(1,) * len(shape),
        dtype=dtype,
        swizzle=f"{swizzle}B" if swizzle else None,
        fill_mode="none",
        fp4_shared_layout="align16_padded" if dtype == "float4_e2m1fn" else None,
    ).numpy()


def _inputs(spec, m, n, k, *, groups_a=1, groups_b=1, groups_cd=1, sf_groups_a=1, sf_groups_b=1, sf_rows=None,
            layout=None, batch=None):
    """Arguments for an `m` x `n` x `k` problem; group counts fold groups into the outer extents, `batch` makes the
    A/B/C-D descriptors rank 3 (the batched entry)."""

    def operand(mn, groups, major, dtype, load_mn, swizzle):
        packed = dtype == "fp4"
        inner, outer = (k, mn * groups) if major == Major.K else (mn, k * groups)
        row = inner // 2 if packed else inner
        box = (spec.block_k, load_mn) if major == Major.K else (load_mn, spec.block_k)
        tdtype = "float4_e2m1fn" if packed else "float8_e4m3fn"
        if batch is None:
            return _tensor_map(_aligned_zeros((outer, row), np.uint8), (inner, outer), (row,), box, tdtype, swizzle)
        base = _aligned_zeros((batch, outer, row), np.uint8)
        return _tensor_map(base, (inner, outer, batch), (row, outer * row), (*box, 1), tdtype, swizzle)

    ma, nb = (m + 3) // 4 * 4, (n + 3) // 4 * 4
    batches = batch or 1
    ra = sf_rows if sf_rows is not None else (k + 4 * spec.gran_k_a - 1) // (4 * spec.gran_k_a) * sf_groups_a * batches
    rb = sf_rows if sf_rows is not None else (k + 4 * spec.gran_k_b - 1) // (4 * spec.gran_k_b) * sf_groups_b * batches
    sfa, sfb = _aligned_zeros((ra, ma), np.uint32), _aligned_zeros((rb, nb), np.uint32)
    sfa.fill(0x7F7F7F7F)
    sfb.fill(0x7F7F7F7F)
    fp32 = spec.cd_dtype == "fp32"
    dtype, itemsize = ("float32", 4) if fp32 else ("bfloat16", 2)
    if batch is None:
        d = _aligned_zeros((groups_cd * m, n), np.float32 if fp32 else np.uint16)
        cd = _tensor_map(d, (n, groups_cd * m), (n * itemsize,), (spec.store_block_n, spec.store_block_m), dtype,
                         spec.swizzle_cd_mode)
    else:
        d = _aligned_zeros((batch, m, n), np.float32 if fp32 else np.uint16)
        cd = _tensor_map(d, (n, m, batch), (n * itemsize, m * n * itemsize),
                         (spec.store_block_n, spec.store_block_m, 1), dtype, spec.swizzle_cd_mode)
    return {
        "grouped_layout": np.asarray([0] if layout is None else layout, dtype=np.int32),
        "grouped_len": np.int32(1 if layout is None else len(layout)),
        "shape_m": np.int32(m),
        "shape_n": np.int32(n),
        "shape_k": np.int32(k),
        "tensor_map_a": operand(m, groups_a, spec.major_a, spec.a_dtype, spec.load_block_m, spec.swizzle_a_mode),
        "tensor_map_b": operand(n, groups_b, spec.major_b, spec.b_dtype, spec.load_block_n, spec.swizzle_b_mode),
        "tensor_map_sfa": _tensor_map(sfa, (ma, ra), (ma * 4,), (spec.block_m, 1), "uint32"),
        "tensor_map_sfb": _tensor_map(sfb, (nb, rb), (nb * 4,), (spec.block_n, 1), "uint32"),
        "tensor_map_cd": cd,
    }


class DeepgemmSm100Fp8Fp4Gemm1d1d(Example):
    original, program = original, program

    def gpu_entry(self, case):
        """The entry's public module, whose run_test the GPU test runs."""
        return _entry(case)
    backend = _OFFLINE_BACKEND
    meta = frozenset(['entry', 'release', 'rows', 'run_m'])
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/deepgemm_sm100_fp8_fp4_gemm_1d1d/plan.md).
    defects = (
        Defect('with_sf pair handoff at CTA scope (CTA 1 -> CTA 0 MMA)', kind='scope', ptx='8.7', control=None),
        Defect('tmem_empty pair handoff at CTA scope (CTA 1 -> CTA 0 MMA)', kind='scope', ptx='8.7', control=None),
        Defect('unread SFA chunk tcgen05.cp copies unordered (effective M)', kind='async', ptx='9.7.18.6.2', control='copy_unread_scale_chunks'),
    )

    def get_kernel(self, module, case):
        return module.build_kernel(spec_of(case), backend_config=self.backend)

    def checker_inputs(self, config):
        spec = spec_of(config)
        values = _config(config)
        entry = config["entry"]
        n, k = spec.shape_n, spec.shape_k
        if entry == "dense":
            return _inputs(spec, config.get("run_m", values["M"]), n, k)
        if entry == "bmm":
            batch, m, _, _ = _entry(config).shape_of(values["expr"], H=values["H"], R=values["R"], D=values["D"],
                                                     B=values["B"])
            return _inputs(spec, m, n, k, batch=batch)
        if entry == "m_masked":
            rows = config["rows"]
            return _inputs(spec, _entry(config).MAX_M, n, k, groups_a=len(rows), groups_b=len(rows), groups_cd=len(rows),
                           sf_groups_a=len(rows), sf_groups_b=len(rows), layout=rows)
        if entry == "m_contiguous":
            groups = values["num_groups"]
            real = make_actual_ms(groups, values["expected_m_per_group"], values["seed"])
            aligned = [align_up(x, get_theoretical_mk_alignment()) for x in real]
            m = sum(aligned)
            psum = spec.gemm_type is GemmType.M_GROUPED_CONTIGUOUS_WITH_PSUM_LAYOUT
            layout = [] if psum else np.full(m, -1, np.int32)
            start = 0
            for group, (actual, padded) in enumerate(zip(real, aligned)):
                if psum:
                    layout.append(start + actual)
                else:
                    layout[start : start + actual] = group
                start += padded
            return _inputs(spec, m, n, k, groups_b=groups, sf_groups_b=groups, layout=layout)
        if entry == "k_grouped":
            gran, alignment = values["gran_k"], values["k_alignment"]
            real, aligned = _entry(config).make_ks(
                num_groups=values["num_groups"], expected_k_per_group=values["expected_k_per_group"],
                k_alignment=alignment, seed=values["seed"], empty_group=values.get("empty_group", False),
                short_first_group=values.get("short_first_group", False))
            if spec.gemm_type is GemmType.K_GROUPED_CONTIGUOUS_WITH_PSUM_LAYOUT:
                layout, cursor = [], 0
                for real_k in real:
                    cursor = (cursor + alignment - 1) // alignment * alignment + real_k
                    layout.append(cursor)
                total = (cursor + alignment - 1) // alignment * alignment
                sf_rows = sum((x + 4 * gran - 1) // (4 * gran) for x in real)
            else:
                layout, total = aligned, sum(aligned)
                sf_rows = sum((x + 4 * gran - 1) // (4 * gran) for x in aligned)
            return _inputs(spec, values["M"], n, total, groups_cd=values["num_groups"], sf_rows=sf_rows, layout=layout)
        raise ValueError(entry)


EXAMPLE = DeepgemmSm100Fp8Fp4Gemm1d1d()
