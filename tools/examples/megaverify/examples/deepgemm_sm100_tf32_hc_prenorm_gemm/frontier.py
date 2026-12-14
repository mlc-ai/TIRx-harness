# This file is a TIRx port of code from DeepGEMM
# (https://github.com/deepseek-ai/DeepGEMM @ 559d79fb), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for the pinned DeepGEMM TF32 HC prenorm GEMM."""

from __future__ import annotations


import numpy as np

from examples.example import warned, Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.deepgemm import tf32_hc_prenorm_gemm as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_ACCEPTANCE_KEYS = {
    "label",
    "series",
    "size",
    "expected_verdicts",
}


def case(
    label,
    *,
    m=13,
    n=24,
    k=256,
    num_splits=1,
    seed=0,
    num_sms=2,
    enable_pdl=False,
):
    return {
        "label": label,
        "m": m,
        "n": n,
        "k": k,
        "num_splits": num_splits,
        "seed": seed,
        "num_sms": num_sms,
        "enable_pdl": enable_pdl,
    }


_ORIGINAL_CLEAN = {
    "racecheck": "clean",
    "synccheck": "clean",
    "racecheck-port": "clean",
    "synccheck-port": "clean",
}
_ORIGINAL_WRAP_RACE = {
    "racecheck": "error",
    "synccheck": "clean",
    "racecheck-port": "clean",
    "synccheck-port": "clean",
}


def checked_case(label, *, wraps=False, **kwargs):
    return {
        **case(label, **kwargs),
        "expected_verdicts": (_ORIGINAL_WRAP_RACE if wraps else _ORIGINAL_CLEAN),
    }


# Each CTA owns one (M block, K split): K blocks / splits stages through the 12-stage shared ring (block N 32) and the
# two-stage cast ring; a split takes one more K block while the remainder lasts. Up to 16 K blocks a CTA the cast
# warps deposit with `.x1`, above with `.x8`; the loader's proxy fence exists only when the ring wraps.
_SMALL_CASES = (
    # 4 K blocks: no wrap, `.x1`.
    checked_case("no_wrap_x1_check", k=256),
    # 16 K blocks: the shared ring wraps once (`.x1` at most 16); two M blocks.
    checked_case("wrap_x1_check", m=65, k=1024, wraps=True),
    # 26 K blocks on one CTA: the shared ring's stages 0-1 used three times (2 x 12 + 1), `.x8`.
    checked_case("deep_x8_check", k=1664, wraps=True),
    # 22 K blocks in 3 splits (8, 7, 7): the remainder split; partial second M block (65 rows).
    checked_case("split_tail_check", m=65, k=1408, num_splits=3),
    # 137 rows (third M block partial) in 2 splits of 16 K blocks: the rank-3 output.
    checked_case("multi_m_split_check", m=137, k=2048, num_splits=2, wraps=True),
    # N 32: the output box unclipped (N 24 clips 8 columns).
    checked_case("block_n32_check", n=32, k=1280, wraps=True),
)

# The benchmark's heaviest per-CTA work (M 8192, K 28672, one split: 448 K blocks a CTA) on one CTA: the original's
# test configuration M 13, K 28672.
_LARGE_CASES = (
    {**original.DEEPGEMM_TEST_COVERAGE[0], "label": "large_" + original.DEEPGEMM_TEST_COVERAGE[0]["label"],
     "enable_pdl": False, "num_sms": 2, "expected_verdicts": _ORIGINAL_WRAP_RACE},
)
# Benchmark rows at their real shape and the original's default budget (num_sms 148): the `.x1` row of the largest
# split count (112 CTAs of 4 K blocks), the heaviest per-CTA `.x8` row (128 CTAs of 448 K blocks).
_PRESSURE_CASES = (
    {**original.CONFIGS[0], "label": "pressure_" + original.CONFIGS[0]["label"], "enable_pdl": False,
     "expected_verdicts": _ORIGINAL_CLEAN},
    {**original.CONFIGS[48], "label": "pressure_" + original.CONFIGS[48]["label"], "enable_pdl": False,
     "expected_verdicts": _ORIGINAL_WRAP_RACE},
)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES


def _cost(source_config, *, series, size):
    return {
        **source_config,
        "label": f"cost_{series}_{size}",
        "series": series,
        "size": size,
        "enable_pdl": False,
        "num_sms": 2,
    }


# The M series uses three entries from the source's production benchmark matrix.
# The K series uses the source's explicit test matrix at fixed M and split count.
_COST_CASES = tuple(
    _cost(original.CONFIGS[index], series="rows", size=original.CONFIGS[index]["m"])
    for index in (1, 5, 15)
) + tuple(
    _cost(
        original._make_case(m=13, n=24, k=k, num_splits=1, seed=4100 + i),
        series="hidden",
        size=k,
    )
    for i, k in enumerate((7168, 7680, 28672))
)


_GPU_BENCH_CASES = tuple(original.LEGACY_CONFIGS)
# The original's test matrix configurations that, with the frontiers, pressure and benchmark rows, take every value
# and every pair of K and split count (the K blocks a CTA: deposit form and wrap).
_GPU_ONLY = covering(original.DEEPGEMM_TEST_COVERAGE, pairs=("k", "num_splits"),
                     covered=_CHECKER_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES,
                     view=lambda c: {key: c[key] for key in ("m", "n", "k", "num_splits")})


def _config(config):
    return {key: value for key, value in config.items() if key not in _ACCEPTANCE_KEYS}


def _aligned_zeros(shape, dtype, alignment=128):
    dtype = np.dtype(dtype)
    size = int(np.prod(shape)) * dtype.itemsize
    storage = np.zeros(size + alignment, dtype=np.uint8)
    offset = (-storage.ctypes.data) % alignment
    return storage[offset : offset + size].view(dtype).reshape(shape)


def _tensor_map(base, dims, strides, box, dtype, tma_dtype=None):
    from tirx_harness.numsim.cases import TensorMap  # checker inputs only
    return TensorMap(
        base=base,
        global_shape=dims,
        global_strides=strides,
        box_shape=box,
        element_strides=(1,) * len(dims),
        dtype=dtype,
        tma_dtype=tma_dtype,
        swizzle="128B",
        fill_mode="none",
    ).numpy()


# The source's PDL specialization (every thread waits before its first global access).
_PDL_CASES = ({**_SMALL_CASES[0], "label": "no_wrap_x1_check_pdl", "enable_pdl": True},)
_SMALL_CASES = _SMALL_CASES + _PDL_CASES
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
_NO_WRAP, _WRAP, _DEEP, _SPLIT = "no_wrap_x1_check", "wrap_x1_check", "deep_x8_check", "split_tail_check"


_FAULTS = {
    'missing_smem_empty_take': Fault(
        ('                            mk.take(\n'
         '                                smem_empty,\n'
         '                                txl.cast(s, "int64") - num_stages,\n'
         '                                at=(stage_idx[0], txl.cast(tma_state.phase, "uint32")),\n'
         '                                owns=shared_stage(stage_idx[0]),\n'
         '                            )\n'),
        '                            pass  # fault: smem-empty take is absent\n',
        {_DEEP: 'error'}),
    'missing_smem_full_take': Fault(
        ('                    mk.take(\n'
         '                        smem_full,\n'
         '                        s,\n'
         '                        at=(stage_idx[0], txl.cast(cast_smem_state.phase, "uint32")),\n'
         '                        owns=(*shared_stage(stage_idx[0]), *source_inputs),\n'
         '                    )\n'),
        '                    pass  # fault: smem-full take is absent\n',
        {_SPLIT: 'error'}),
    'missing_cast_empty_take': Fault(
        ('                    mk.take(\n'
         '                        cast_empty,\n'
         '                        txl.cast(s, "int64") - num_cast_stages,\n'
         '                        at=(\n'
         '                            cast_stage_idx[0],\n'
         '                            txl.cast(cast_tmem_state.phase, "uint32"),\n'
         '                        ),\n'
         '                        owns=cast_stage(cast_stage_idx[0]),\n'
         '                    )\n'),
        '                    pass  # fault: cast-empty take is absent\n',
        {_DEEP: 'error'}),
    'missing_cast_full_take': Fault(
        ('                        mk.take(\n'
         '                            cast_full,\n'
         '                            s,\n'
         '                            at=(\n'
         '                                cast_stage_idx[0],\n'
         '                                txl.cast(mma_cast_state.phase, "uint32"),\n'
         '                            ),\n'
         '                            owns=(\n'
         '                                *cast_stage(cast_stage_idx[0]),\n'
         '                                *shared_stage(stage_idx[0]),\n'
         '                            ),\n'
         '                        )\n'),
        '                        pass  # fault: cast-full take is absent\n',
        {'no_wrap_x1_check': {'verdict': 'error'}}),
    'missing_output_ready_take': Fault(
        '                mk.take(output_ready, 0, at=(0, 0), owns=output_fragment)\n',
        '                pass  # fault: output-ready take is absent\n',
        {'no_wrap_x1_check': {'verdict': 'error'}}),
    'missing_output_staged_take': Fault(
        ('                mk.take(\n'
         '                    output_staged,\n'
         '                    block_idx[0],\n'
         '                    at=(0,),\n'
         '                    owns=R(smem_cd_mma),\n'
         '                )\n'),
        '                pass  # fault: output-staged take is absent\n',
        {'no_wrap_x1_check': {'verdict': 'error'}}),
    'missing_after_thread_sync': warned(Fault(
        '                        txl.ptx.tcgen05.fence__after_thread_sync()\n',
        '                        pass  # fault: MMA after-thread-sync is absent\n',
        {'no_wrap_x1_check': {'verdict': 'error'}}), 'W-tcgen'),
    'missing_cast_before_thread_sync': warned(Fault(
        '                    txl.ptx.tcgen05.fence__before_thread_sync()\n',
        '                    pass  # fault: cast before-thread-sync is absent\n',
        {_NO_WRAP: 'error', _DEEP: 'error'}), 'W-tcgen'),
    'missing_output_before_thread_sync': warned(Fault(
        ('                # 128-thread barrier before warp 1 deallocates Tensor Memory.\n'
         '                txl.ptx.tcgen05.fence__before_thread_sync()\n'
         '                txl.ptx.fence.proxy.async_.shared__cta()\n'),
        ('                # 128-thread barrier before warp 1 deallocates Tensor Memory.\n'
         '                pass  # fault: output before-thread-sync is absent\n'
         '                txl.ptx.fence.proxy.async_.shared__cta()\n'),
        {'no_wrap_x1_check': {'verdict': 'error'}}), 'W-tcgen'),
    'missing_shared_proxy_fence': Fault(
        '                                    txl.ptx.fence.proxy.async_.shared__cta()\n',
        '                                    pass  # fault: generic-to-async shared proxy fence is absent\n',
        {'wrap_x1_check': {'verdict': 'error'}}),
    'missing_pdl_wait': Fault(
        '        txl.ptx.griddepcontrol.wait()\n',
        '        pass  # fault: no griddepcontrol.wait\n',
        {'no_wrap_x1_check_pdl': {'verdict': 'error'}}),
    # The other two fences of the TMEM repair: after the epilogue warps' output-ready wait, after the cast warps'
    # cast-empty wait (the cast ring's reuse).
    'missing_output_after_thread_sync': warned(Fault(
        ('                mk.take(output_ready, 0, at=(0, 0), owns=output_fragment)\n'
         '                txl.ptx.tcgen05.fence__after_thread_sync()\n'),
        '                mk.take(output_ready, 0, at=(0, 0), owns=output_fragment)\n',
        {_NO_WRAP: 'error'}), 'W-tcgen'),
    'missing_cast_empty_after_thread_sync': warned(Fault(
        ('                    txl.ptx.tcgen05.fence__after_thread_sync()\n'
         '\n'
         '                    def sqr_fma'),
        '\n                    def sqr_fma',
        {_DEEP: 'error'}), 'W-tcgen'),
    # The epilogue warps' TMEM loads complete before their shared stores and the release.
    'missing_output_load_wait': Fault(
        '                    txl.ptx.tcgen05.wait__ld.sync.aligned()\n', '', {_NO_WRAP: 'error'}),
}


class DeepgemmSm100Tf32HcPrenormGemm(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/deepgemm_sm100_tf32_hc_prenorm_gemm/plan.md).
    defects = (
        Defect("no tcgen05.fence::after_thread_sync after MMA's cast-full wait", kind='tcgen05', ptx='', control='missing_after_thread_sync'),
        Defect('no tcgen05.fence::after_thread_sync after output-ready wait', kind='tcgen05', ptx='',
               control='missing_output_after_thread_sync'),
        Defect('no tcgen05.fence::after_thread_sync after cast-empty wait', kind='tcgen05', ptx='',
               control='missing_cast_empty_after_thread_sync'),
        Defect('no tcgen05.fence::before_thread_sync before cast-full arrival', kind='tcgen05', ptx='', control='missing_cast_before_thread_sync'),
        Defect('no before_thread_sync before barrier preceding TMEM dealloc', kind='lifetime', ptx='', control='missing_output_before_thread_sync'),
        Defect('no generic-to-async proxy fence before TMA reuse of input slot', kind='proxy', ptx='8.6', control='missing_shared_proxy_fence', upstream='racecheck'),
    )

    def kernel(self, config):
        values = _config(config)
        enable_pdl = bool(values.pop("enable_pdl", True))
        migrated = program.get_kernel(
            **values,
            enable_pdl=enable_pdl,
            backend_config=_OFFLINE_BACKEND,
        )
        return migrated

    def checker_inputs(self, config):
        values = _config(config)
        values.pop("enable_pdl", None)
        c = program._make_config(**values)
        a = _aligned_zeros((c.m, c.k), np.uint16)
        a.fill(0x3F80)
        b = _aligned_zeros((c.n, c.k), np.float32)
        b.fill(0.25)
        d = _aligned_zeros(c.d_shape, np.float32)
        sqr = _aligned_zeros(c.sqr_sum_shape, np.float32)
        if c.num_splits == 1:
            d_map = _tensor_map(
                d, (c.n, c.m), (c.n * 4,), (c.block_n, c.block_m), "float32"
            )
        else:
            d_map = _tensor_map(
                d,
                (c.n, c.m, c.num_splits),
                (c.n * 4, c.m * c.n * 4),
                (c.block_n, c.block_m, 1),
                "float32",
            )
        return {
            "shape_m": np.uint32(c.m),
            "a": a.reshape(-1),
            "b": b.reshape(-1),
            "d": d.reshape(-1),
            "sqr_sum": sqr.reshape(-1),
            "a_map": _tensor_map(
                a, (c.k, c.m), (c.k * 2,), (c.block_k, c.block_m), "bfloat16"
            ),
            "b_map": _tensor_map(
                b,
                (c.k, c.n),
                (c.k * 4,),
                (min(c.block_k * 4, 128) // 4, c.block_n),
                "float32",
                "tf32",
            ),
            "d_map": d_map,
        }


EXAMPLE = DeepgemmSm100Tf32HcPrenormGemm()
