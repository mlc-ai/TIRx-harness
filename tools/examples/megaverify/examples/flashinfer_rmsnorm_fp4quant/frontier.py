# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400e330fb2debe0bf8730d9424a1d37927f), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for the pinned FlashInfer RMSNorm/FP4 source."""

from __future__ import annotations


import ml_dtypes
import numpy as np
from tvm_tirx.ir.stmt import RegionStmt, SeqStmt
from tvm_tirx.tirx import const as tirx_const

from examples.example import Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.norm import rmsnorm_fp4quant as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_UPSTREAM_TAIL_REVIEW = {
    "racecheck": "review",
    "synccheck": "review",
    "racecheck-port": "review",
    "synccheck-port": "review",
}
_ORIGINAL_CLUSTER_RACE = {
    "racecheck": "error",
    "synccheck": "clean",
    "racecheck-port": "clean",
    "synccheck-port": "clean",
}


def case(
    label,
    *,
    input_dtype="float16",
    M=3,
    H=64,
    block_size=16,
    scale_format="e4m3",
    swizzled=False,
    enable_pdl=False,
    eps=1e-6,
    global_scale_mode="computed",
    data_mode="random",
):
    result = original._cfg(
        label,
        input_dtype,
        H,
        M=M,
        block_size=block_size,
        scale_format=scale_format,
        swizzled=swizzled,
        enable_pdl=enable_pdl,
        eps=eps,
        global_scale_mode=global_scale_mode,
        data_mode=data_mode,
    )
    result["label"] = label
    return result


def review_case(label, **kwargs):
    return {**case(label, **kwargs), "expected_verdicts": _UPSTREAM_TAIL_REVIEW}


_SMALL_CASES = (
    review_case("nv_fp16_subwarp_check", M=17, H=64),
    review_case(
        "mx_bf16_subwarp_check",
        input_dtype="bfloat16",
        M=17,
        H=64,
        block_size=32,
        scale_format="ue8m0",
        global_scale_mode="none",
    ),
    {
        **case(
            "nv_bf16_column_tail_swizzled_check",
            input_dtype="bfloat16",
            M=129,
            H=80,
            swizzled=True,
        ),
        "expected_verdicts": _UPSTREAM_TAIL_REVIEW,
    },
    review_case("nv_bf16_tpr64_check", input_dtype="bfloat16", H=3088),
    {
        **case(
            "nv_bf16_cluster2_check",
            input_dtype="bfloat16",
            M=1,
            H=131072,
        ),
        "expected_verdicts": _ORIGINAL_CLUSTER_RACE,
    },
    {
        **case(
            "nv_bf16_cluster4_check",
            input_dtype="bfloat16",
            M=1,
            H=262144,
        ),
        "expected_verdicts": _ORIGINAL_CLUSTER_RACE,
    },
    {
        **case(
            "nv_bf16_cluster8_check",
            input_dtype="bfloat16",
            M=1,
            H=524288,
        ),
        "expected_verdicts": _ORIGINAL_CLUSTER_RACE,
    },
    {
        **case(
            "nv_bf16_cluster16_check",
            input_dtype="bfloat16",
            M=1,
            H=1048576,
        ),
        "expected_verdicts": _ORIGINAL_CLUSTER_RACE,
    },
)


# The benchmark rows of distinct per-CTA work (two, four and one warps per row) at their real shape; the global,
# swizzled and MX rows do the work of the first on the same synchronization.
_LARGE_CASES = tuple(
    {**config, "label": "large_" + config["label"]}
    for config in original.BENCH_CONFIGS
    if not config["enable_pdl"] and config["label"].split("_bf16_")[0] in ("bench_nv", "bench_nv_large", "bench_nv_3d")
)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": size}


_COST_CASES = tuple(
    _cost(
        f"cost_{short}_m{M}",
        series=f"{short}_rows",
        size=M,
        input_dtype="bfloat16",
        M=M,
        H=4096,
        block_size=block_size,
        scale_format=scale_format,
        global_scale_mode=global_scale_mode,
    )
    for short, block_size, scale_format, global_scale_mode in (
        ("nv", 16, "e4m3", "none"),
        ("mx", 32, "ue8m0", "none"),
    )
    for M in (1, 32, 128)
) + tuple(
    _cost(
        f"cost_{short}_h{H}",
        series=f"{short}_hidden",
        size=H,
        input_dtype="bfloat16",
        M=32,
        H=H,
        block_size=block_size,
        scale_format=scale_format,
        global_scale_mode=global_scale_mode,
    )
    for short, block_size, scale_format, global_scale_mode in (
        ("nv", 16, "e4m3", "none"),
        ("mx", 32, "ue8m0", "none"),
    )
    for H in (1024, 4096, 8192)
)


_GPU_CASES = tuple(config for config in original.CONFIGS if not config["enable_pdl"])
_GPU_LABELS = {config["label"] for config in _GPU_CASES}
_GPU_BENCH_CASES = tuple(
    config
    for config in original.BENCH_CONFIGS
    if not config["enable_pdl"] and config["label"] not in _GPU_LABELS
)


_ACCEPTANCE_KEYS = {
    "label",
    "series",
    "size",
    "expected_verdicts",
}


def _config(config):
    return {key: value for key, value in config.items() if key not in _ACCEPTANCE_KEYS}


def _bind_cost_launch(kernel, config):
    """Bind the equal static row grid required by NumSim's cost floor."""
    if len(kernel.body.seq) != 1:
        raise RuntimeError("expected one RMSNorm/FP4 device-entry region")
    entry = kernel.body.seq[0]
    rows = int(original._source_config(int(config["H"]))["rows"])
    args = list(entry.args)
    args[0] = tirx_const((int(config["M"]) + rows - 1) // rows, "int32")
    rebound = RegionStmt(
        entry.op,
        args,
        entry.body_params,
        entry.attrs,
        entry.body,
        entry.result_vars,
        entry.loc,
    )
    return kernel.with_body(SeqStmt([rebound], loc=kernel.body.loc))


_PDL_CASES = tuple(
    {**c, "label": c["label"] + "_pdl", "enable_pdl": True}
    for c in _SMALL_CASES
    if c["label"] in ("nv_fp16_subwarp_check", "nv_bf16_cluster2_check")
)
_CHECKER_CASES = _CHECKER_CASES + _PDL_CASES
_GPU_CASES = tuple(original.CONFIGS)
_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)
# A configuration's parameters (``case`` is a name only).
def _same_as(config):
    return {key: value for key, value in _config(config).items() if key != "case"}


# The original's configurations that, with the frontiers, take every value of every parameter and every pair of
# values of the interacting ones (example.covering).
_GPU_ONLY = covering(
    _GPU_CASES,
    pairs=("input_dtype", "input_ndim", "block_size", "scale_format", "swizzled", "global_scale_mode", "enable_pdl"),
    covered=_CHECKER_CASES + tuple(_GPU_BENCH_CASES),
    view=_same_as,
)


def _without(old, frontiers, new="", count=1):
    return Fault(old, new, {f: "error" for f in frontiers}, count)


_FAULTS = {
    'missing_quantize_take': Fault(
        '                mk.take(launcher, item, owns=item_owns)\n',
        '                pass  # fault: quantize loan is absent\n',
        {'nv_fp16_subwarp_check': {'verdict': 'error'}}),
    'missing_partial_target_give': Fault(
        ('                    mk.give(\n'
         '                        sums,\n'
         '                        block_x,\n'
         '                        at=(0, 0),\n'
         '                        owns=partial_owns,\n'
         '                        completion="target",\n'
         '                    )\n'),
        '                    pass  # fault: target payload is not given\n',
        {'nv_bf16_cluster2_check': {'verdict': 'error'}}),
    'missing_sum_take': Fault(
        '                mk.take(sums, block_x, at=(0, 0), owns=reduction_owns)\n',
        '                pass  # fault: source mbarrier wait is absent\n',
        {'nv_bf16_cluster2_check': {'verdict': 'error'}}),
    'restore_original_cluster_output_loop': Fault(
        ('    scale_blocks_per_thread = _ceil_div(scale_blocks_per_cta, tpr)\n'
         '    use_e4m3_scale = block_size == 16 or scale_format == "e4m3"\n'
         '    row_lane_xors = tuple(\n'
         '        lane_xor for lane_xor in (1, 2, 4, 8, 16) if lane_xor < min(tpr, 32)\n'
         '    )\n'
         '    full_lane_xors = (1, 2, 4, 8, 16)\n'
         '\n'
         '    def kernel_body(x, weight, y, scales, global_scale, runtime_M, runtime_eps):\n'
         '        # TIRX_TRANSCRIBE_START flashinfer_rmsnorm_fp4quant\n'
         '        if cluster_n > 1:\n'
         '            block_x_raw, block_y_raw = (\n'
         '                txl.cuda.block_idx("x"),\n'
         '                txl.cuda.block_idx("y"),\n'
         '            )\n'
         '            _, cta_rank_raw = (\n'
         '                txl.cuda.cluster_cta_id("x"),\n'
         '                txl.cuda.cluster_cta_id("y"),\n'
         '            )\n'
         '            block_y: txl.int32 = txl.cast(block_y_raw, "int32")\n'
         '            cta_rank: txl.int32 = txl.cast(cta_rank_raw, "int32")\n'
         '        else:\n'
         '            block_x_raw = txl.cuda.block_idx("x")\n'
         '            block_y = txl.int32(0)\n'
         '            cta_rank = txl.int32(0)\n'
         '        tid = txl.thread_id()\n'
         '\n'
         '        if enable_pdl:\n'
         '            txl.ptx.griddepcontrol.wait()\n'
         '\n'
         '        fp4_max_rcp: txl.float32 = _rcp_approx_ftz(txl.float32(6.0))\n'
         '        block_x: txl.int32 = txl.cast(block_x_raw, "int32")\n'
         '        row_in_cta: txl.int32 = tid // tpr\n'
         '        thread_in_row: txl.int32 = tid % tpr\n'
         '        actual_row: txl.int32 = block_x * rows + row_in_cta\n'
         '        row_valid: txl.bool = actual_row < runtime_M\n'
         '        warp: txl.int32 = tid // 32\n'
         '        lane: txl.int32 = tid % 32\n'
         '        row_warp: txl.int32 = warp // warps_per_row\n'
         '        warp_in_row: txl.int32 = warp % warps_per_row\n'
         '\n'
         '        smem = txl.smem_pool()\n'
         '        shared_raw = smem.alloc(\n'
         '            (mbar_offset if cluster_n > 1 else smem_bytes,),\n'
         '            "uint8",\n'
         '            align=1024,\n'
         '        )\n'
         '        launcher = mk.link()\n'
         '        if cluster_n > 1:\n'
         '            sums_bar = txl.MBarrier(smem, 1)\n'
         '            sums = mk.link(mk.contracts.Mbarrier, sums_bar, domain="cluster")\n'
         '\n'
         '        if cluster_n > 1:\n'
         '            with txl.if_(tid == 0), txl.then_():\n'
         '                txl.ptx.mbarrier.init.shared.b64(sums_bar.ptr_to([0]), txl.uint32(1))\n'
         '            txl.ptx.fence.mbarrier_init.release.cluster()\n'
         '            txl.ptx.barrier.cluster.arrive.relaxed()\n'
         '            txl.ptx.barrier.cluster.wait()\n'
         '\n'
         '        thread_item = (actual_row * cluster_n + block_y) * threads + tid\n'
         '\n'
         '        def finish_reduction(sum_sq):\n'
         '            if H & (H - 1) == 0:\n'
         '                shifted: txl.float32 = _fma_rn_f32(\n'
         '                    sum_sq, txl.float32(1.0 / H), runtime_eps\n'
         '                )\n'
         '            else:\n'
         '                mean_sq: txl.float32 = _div_rn_f32(sum_sq, txl.float32(H))\n'
         '                shifted = _add_f32(mean_sq, runtime_eps)\n'
         '            rstd: txl.float32 = _rsqrt_approx_ftz(shifted)\n'
         '\n'
         '            global_scale_value: txl.float32 = txl.float32(0.0)\n'
         '            global_scale_owns = (R(global_scale[0:1]),)\n'
         '            if use_e4m3_scale:\n'
         '                mk.take(launcher, block_x, owns=global_scale_owns)\n'
         '                scale_bits = txl.alloc_local((1,), "uint32")\n'
         '                txl.ptx.ld.global_.b32(scale_bits[0], global_scale.ptr_to([0]))\n'
         '                global_scale_value = txl.reinterpret(scale_bits[0], ty="float32")\n'
         '\n'
         '            if cluster_n > 1:\n'
         '                txl.ptx.barrier.cluster.arrive.relaxed()\n'
         '                txl.ptx.barrier.cluster.wait()\n'
         '            else:\n'
         '                txl.ptx.bar.sync(txl.uint32(0))\n'
         '\n'
         '            if use_e4m3_scale:\n'
         '                mk.give(launcher, block_x, owns=global_scale_owns)\n'
         '            return rstd, global_scale_value\n'
         '\n'
         '        col_start = block_y * cols\n'
         '\n'
         '        def fragment_set(piece):\n'
         '            return mk.permission.each(vec_blocks, piece)\n'
         '\n'
         '        def valid_row_piece(permission, buffer, start, end):\n'
         '            row_start = txl.cast(actual_row, "int64") * txl.int64(H)\n'
         '            begin = txl.if_then_else(row_valid, row_start + start, txl.int64(0))\n'
         '            limit = txl.if_then_else(row_valid, row_start + end, txl.int64(0))\n'
         '            return permission(buffer[begin:limit])\n'
         '\n'
         '        input_owns = fragment_set(\n'
         '            lambda vb: valid_row_piece(\n'
         '                R,\n'
         '                x,\n'
         '                txl.min(col_start + (thread_in_row + vb * tpr) * 8, H),\n'
         '                txl.min(col_start + (thread_in_row + vb * tpr) * 8 + 8, H),\n'
         '            )\n'
         '        )\n'
         '        staged_owns = fragment_set(\n'
         '            lambda vb: W(\n'
         '                shared_raw[\n'
         '                    (row_in_cta * cols + (thread_in_row + vb * tpr) * 8) * 2 : (\n'
         '                        row_in_cta * cols + (thread_in_row + vb * tpr) * 8 + 8\n'
         '                    )\n'
         '                    * 2\n'
         '                ]\n'
         '            )\n'
         '        )\n'
         '        reduction_scratch_owns = (\n'
         '            tuple(\n'
         '                W(\n'
         '                    shared_raw[\n'
         '                        reduce_base + (row_in_cta + partial * rows) * 4 : reduce_base\n'
         '                        + (row_in_cta + partial * rows + 1) * 4\n'
         '                    ]\n'
         '                )\n'
         '                for partial in range(warps_per_row)\n'
         '            )\n'
         '            if cluster_n == 1 and warps_per_row > 1\n'
         '            else ()\n'
         '        )\n'
         '\n'
         '        with mk.task("statistics", actual_row):\n'
         '            mk.take(launcher, thread_item, owns=input_owns)\n'
         '            mk.take(launcher, thread_item, owns=staged_owns)\n'
         '            if reduction_scratch_owns:\n'
         '                mk.take(launcher, actual_row, owns=reduction_scratch_owns)\n'
         '            for vb in range(vec_blocks):\n'
         '                local_col: txl.int32 = (thread_in_row + vb * tpr) * 8\n'
         '                absolute_col: txl.int32 = block_y * cols + local_col\n'
         '                col_valid: txl.bool = absolute_col < H\n'
         '                with txl.if_(row_valid), txl.then_():\n'
         '                    source_bytes: txl.uint32 = txl.uint32(16)\n'
         '                    if not full_columns:\n'
         '                        source_bytes = txl.cast(\n'
         '                            txl.if_then_else(col_valid, 16, 0), "uint32"\n'
         '                        )\n'
         '                    x_offset: txl.int64 = txl.cast(actual_row, "int64") * txl.int64(\n'
         '                        H\n'
         '                    ) + txl.cast(absolute_col, "int64")\n'
         '                    txl.ptx["cp.async.ca.shared.global"](\n'
         '                        shared_raw.ptr_to([(row_in_cta * cols + local_col) * 2]),\n'
         '                        x.ptr_to([x_offset]),\n'
         '                        16,\n'
         '                        source_bytes,\n'
         '                    )\n'
         '            txl.ptx.cp.async_.commit_group()\n'
         '            txl.ptx.cp.async_.wait_group(0)\n'
         '\n'
         '            x_words = txl.alloc_local((packed_pairs,), "uint32")\n'
         '            for vb in range(vec_blocks):\n'
         '                local_col: txl.int32 = (thread_in_row + vb * tpr) * 8\n'
         '                txl.ptx.ld.shared.v4.b32(\n'
         '                    x_words[vb * 4],\n'
         '                    x_words[vb * 4 + 1],\n'
         '                    x_words[vb * 4 + 2],\n'
         '                    x_words[vb * 4 + 3],\n'
         '                    shared_raw.ptr_to([(row_in_cta * cols + local_col) * 2]),\n'
         '                )\n'
         '\n'
         '            x_f32_pairs = txl.alloc_local((packed_pairs,), "uint64")\n'
         '            for pair in range(packed_pairs):\n'
         '                low_bits = txl.alloc_local((1,), "uint16")\n'
         '                high_bits = txl.alloc_local((1,), "uint16")\n'
         '                txl.ptx.mov.b32(low_bits[0], high_bits[0], x_words[pair])\n'
         '                low_x: txl.float32 = _cvt_to_f32(low_bits[0], input_dtype)\n'
         '                high_x: txl.float32 = _cvt_to_f32(high_bits[0], input_dtype)\n'
         '                txl.ptx.mov.b64(x_f32_pairs[pair], low_x, high_x)\n'
         '\n'
         '            x_sq = txl.alloc_local((total_values,), "float32")\n'
         '            for pair in range(packed_pairs):\n'
         '                product = txl.alloc_local((1,), "uint64")\n'
         '                txl.ptx.mul.f32x2(product[0], x_f32_pairs[pair], x_f32_pairs[pair])\n'
         '                txl.ptx.mov.b64(x_sq[pair * 2], x_sq[pair * 2 + 1], product[0])\n'
         '\n'
         '            local_sum = txl.local_scalar("float32", init=txl.float32(0.0))\n'
         '            for value in range(total_values):\n'
         '                txl.assign(local_sum, _add_f32(local_sum, x_sq[value]))\n'
         '\n'
         '            txl.assign(local_sum, _butterfly_sum_f32(local_sum, row_lane_xors))\n'
         '            warp_sum: txl.float32 = local_sum\n'
         '            if warps_per_row > 1 and cluster_n == 1:\n'
         '                with txl.if_(lane == 0), txl.then_():\n'
         '                    reduce_index: txl.int32 = row_warp + warp_in_row * rows\n'
         '                    txl.ptx.st.shared.b32(\n'
         '                        shared_raw.ptr_to([reduce_base + reduce_index * 4]),\n'
         '                        txl.reinterpret(warp_sum, ty="uint32"),\n'
         '                    )\n'
         '                txl.ptx.bar.sync(txl.uint32(0))\n'
         '                final_sum = txl.local_scalar("float32", init=txl.float32(0.0))\n'
         '                with txl.if_(lane < warps_per_row), txl.then_():\n'
         '                    reduce_word = txl.alloc_local((1,), "uint32")\n'
         '                    reduce_index: txl.int32 = row_warp + lane * rows\n'
         '                    txl.ptx.ld.shared.b32(\n'
         '                        reduce_word[0],\n'
         '                        shared_raw.ptr_to([reduce_base + reduce_index * 4]),\n'
         '                    )\n'
         '                    txl.assign(final_sum, txl.reinterpret(reduce_word[0], ty="float32"))\n'
         '                txl.assign(final_sum, _butterfly_sum_f32(final_sum, full_lane_xors))\n'
         '                sum_sq: txl.float32 = final_sum\n'
         '            elif cluster_n > 1:\n'
         '                with (\n'
         '                    txl.if_(warp == 0),\n'
         '                    txl.then_(),\n'
         '                    txl.if_(txl.cuda.elect_sync()),\n'
         '                    txl.then_(),\n'
         '                ):\n'
         '                    mk.give(\n'
         '                        sums,\n'
         '                        block_x,\n'
         '                        at=(0, 0),\n'
         '                        owns=(),\n'
         '                        completion="target",\n'
         '                        tx=expected_bytes,\n'
         '                    )\n'
         '                with txl.if_(lane < cluster_n), txl.then_():\n'
         '                    reduce_index: txl.int32 = (\n'
         '                        row_warp + warp_in_row * rows + cta_rank * rows * warps_per_row\n'
         '                    )\n'
         '                    partial_owns = (\n'
         '                        W(\n'
         '                            shared_raw[\n'
         '                                reduce_base + reduce_index * 4 : reduce_base\n'
         '                                + (reduce_index + 1) * 4\n'
         '                            ],\n'
         '                            ctas=(lane, lane + 1),\n'
         '                        ),\n'
         '                    )\n'
         '                    mk.take(launcher, block_x, owns=partial_owns)\n'
         '                    peer_reduce: txl.uint32 = _mapa_u32(\n'
         '                        shared_raw.ptr_to([reduce_base + reduce_index * 4]),\n'
         '                        lane,\n'
         '                    )\n'
         '                    peer_mbar: txl.uint32 = _mapa_u32(sums_bar.ptr_to([0]), lane)\n'
         '                    txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.f32(\n'
         '                        peer_reduce, warp_sum, peer_mbar\n'
         '                    )\n'
         '                    mk.give(\n'
         '                        sums,\n'
         '                        block_x,\n'
         '                        at=(0, 0),\n'
         '                        owns=partial_owns,\n'
         '                        completion="target",\n'
         '                    )\n'
         '            else:\n'
         '                sum_sq = warp_sum\n'
         '\n'
         '            if cluster_n == 1:\n'
         '                rstd, global_scale_value = finish_reduction(sum_sq)\n'
         '            mk.give(launcher, thread_item, owns=input_owns)\n'
         '            mk.give(launcher, thread_item, owns=staged_owns)\n'
         '            if reduction_scratch_owns:\n'
         '                mk.give(launcher, actual_row, owns=reduction_scratch_owns)\n'
         '\n'
         '        if cluster_n > 1:\n'
         '            reduction_owns = tuple(\n'
         '                R(\n'
         '                    shared_raw[\n'
         '                        txl.min(\n'
         '                            reduce_base\n'
         '                            + (\n'
         '                                row_warp\n'
         '                                + (partial % warps_per_row) * rows\n'
         '                                + (partial // warps_per_row) * rows * warps_per_row\n'
         '                            )\n'
         '                            * 4,\n'
         '                            mbar_offset,\n'
         '                        ) : txl.min(\n'
         '                            reduce_base\n'
         '                            + (\n'
         '                                row_warp\n'
         '                                + (partial % warps_per_row) * rows\n'
         '                                + (partial // warps_per_row) * rows * warps_per_row\n'
         '                            )\n'
         '                            * 4\n'
         '                            + 4,\n'
         '                            mbar_offset,\n'
         '                        )\n'
         '                    ]\n'
         '                )\n'
         '                for partial in (\n'
         '                    lane + iteration * 32\n'
         '                    for iteration in range(_ceil_div(total_partials_per_row, 32))\n'
         '                )\n'
         '            )\n'
         '            with mk.task("reduce", thread_item):\n'
         '                mk.take(sums, block_x, at=(0, 0), owns=reduction_owns)\n'
         '                final_sum = txl.local_scalar("float32", init=txl.float32(0.0))\n'
         '                for iteration in range(_ceil_div(total_partials_per_row, 32)):\n'
         '                    partial: txl.int32 = lane + iteration * 32\n'
         '                    with txl.if_(partial < total_partials_per_row), txl.then_():\n'
         '                        partial_warp: txl.int32 = partial % warps_per_row\n'
         '                        partial_cta: txl.int32 = partial // warps_per_row\n'
         '                        reduce_index: txl.int32 = (\n'
         '                            row_warp\n'
         '                            + partial_warp * rows\n'
         '                            + partial_cta * rows * warps_per_row\n'
         '                        )\n'
         '                        reduce_word = txl.alloc_local((1,), "uint32")\n'
         '                        txl.ptx.ld.shared.b32(\n'
         '                            reduce_word[0],\n'
         '                            shared_raw.ptr_to([reduce_base + reduce_index * 4]),\n'
         '                        )\n'
         '                        txl.assign(\n'
         '                            final_sum,\n'
         '                            _add_f32(\n'
         '                                final_sum,\n'
         '                                txl.reinterpret(reduce_word[0], ty="float32"),\n'
         '                            ),\n'
         '                        )\n'
         '                txl.assign(\n'
         '                    final_sum,\n'
         '                    _butterfly_sum_f32(final_sum, full_lane_xors),\n'
         '                )\n'
         '                sum_sq = final_sum\n'
         '                rstd, global_scale_value = finish_reduction(sum_sq)\n'
         '                mk.give(launcher, thread_item, owns=reduction_owns)\n'
         '\n'
         '        def quantize_scale_block(sf_index):\n'
         '            block_start = txl.min(sf_index * block_size, H)\n'
         '            block_end = txl.min(sf_index * block_size + block_size, H)\n'
         '            row_start = txl.cast(actual_row, "int64") * txl.int64(H)\n'
         '            y_row_start = txl.cast(actual_row, "int64") * txl.int64(H // 2)\n'
         '            sf_valid = sf_index < num_scale_blocks\n'
         '            raw_scale_offset = _scale_offset(\n'
         '                actual_row, sf_index, H, block_size, swizzled\n'
         '            )\n'
         '            scale_begin = txl.if_then_else(\n'
         '                sf_valid, txl.cast(raw_scale_offset, "int64"), txl.int64(0)\n'
         '            )\n'
         '            scale_limit = txl.if_then_else(\n'
         '                sf_valid,\n'
         '                txl.cast(raw_scale_offset, "int64") + txl.int64(1),\n'
         '                txl.int64(0),\n'
         '            )\n'
         '            item_owns = (\n'
         '                R(x[row_start + block_start : row_start + block_end]),\n'
         '                R(weight[block_start:block_end]),\n'
         '                W(y[y_row_start + block_start // 2 : y_row_start + block_end // 2]),\n'
         '                W(scales[scale_begin:scale_limit]),\n'
         '            )\n'
         '            scale_item_span = tpr * scale_blocks_per_thread\n'
         '            item = (\n'
         '                (actual_row * cluster_n + block_y) * scale_item_span\n'
         '                + sf_index\n'
         '                - block_y * scale_blocks_per_cta\n'
         '            )\n'
         '            with mk.task("quantize", item):\n'
         '                mk.take(launcher, item, owns=item_owns)\n'
         '                _process_scale_block(\n'
         '                    x,\n'
         '                    weight,\n'
         '                    y,\n'
         '                    scales,\n'
         '                    actual_row,\n'
         '                    sf_index,\n'
         '                    rstd,\n'
         '                    global_scale_value,\n'
         '                    fp4_max_rcp,\n'
         '                    H=H,\n'
         '                    block_size=block_size,\n'
         '                    scale_format=scale_format,\n'
         '                    swizzled=swizzled,\n'
         '                    input_dtype=input_dtype,\n'
         '                )\n'
         '                mk.give(launcher, item, owns=item_owns)\n'
         '\n'
         '        with txl.if_(row_valid), txl.then_():\n'
         '            if scale_blocks_per_thread <= 7:\n'
         '                for scale_iteration in range(scale_blocks_per_thread):\n'
         '                    sf_index: txl.int32 = (\n'
         '                        block_y * scale_blocks_per_cta\n'
         '                        + thread_in_row\n'
         '                        + scale_iteration * tpr\n'
         '                    )\n'
         '                    quantize_scale_block(sf_index)\n'
         '            else:\n'
         '                scale_iteration = txl.local_scalar("int32", init=txl.int32(0))\n'
         '                with txl.while_(scale_iteration < scale_blocks_per_thread):\n'
         '                    sf_index0: txl.int32 = (\n'
         '                        block_y * scale_blocks_per_cta\n'
         '                        + thread_in_row\n'
         '                        + scale_iteration * tpr\n'
         '                    )\n'
         '                    quantize_scale_block(sf_index0)\n'
         '                    sf_index1: txl.int32 = (\n'
         '                        block_y * scale_blocks_per_cta\n'
         '                        + thread_in_row\n'),
        ('    scale_blocks_per_thread = _ceil_div(num_scale_blocks, tpr)\n'
         '    use_e4m3_scale = block_size == 16 or scale_format == "e4m3"\n'
         '    row_lane_xors = tuple(\n'
         '        lane_xor for lane_xor in (1, 2, 4, 8, 16) if lane_xor < min(tpr, 32)\n'
         '    )\n'
         '    full_lane_xors = (1, 2, 4, 8, 16)\n'
         '\n'
         '    def kernel_body(x, weight, y, scales, global_scale, runtime_M, runtime_eps):\n'
         '        # TIRX_TRANSCRIBE_START flashinfer_rmsnorm_fp4quant\n'
         '        if cluster_n > 1:\n'
         '            block_x_raw, block_y_raw = (\n'
         '                txl.cuda.block_idx("x"),\n'
         '                txl.cuda.block_idx("y"),\n'
         '            )\n'
         '            _, cta_rank_raw = (\n'
         '                txl.cuda.cluster_cta_id("x"),\n'
         '                txl.cuda.cluster_cta_id("y"),\n'
         '            )\n'
         '            block_y: txl.int32 = txl.cast(block_y_raw, "int32")\n'
         '            cta_rank: txl.int32 = txl.cast(cta_rank_raw, "int32")\n'
         '        else:\n'
         '            block_x_raw = txl.cuda.block_idx("x")\n'
         '            block_y = txl.int32(0)\n'
         '            cta_rank = txl.int32(0)\n'
         '        tid = txl.thread_id()\n'
         '\n'
         '        if enable_pdl:\n'
         '            txl.ptx.griddepcontrol.wait()\n'
         '\n'
         '        fp4_max_rcp: txl.float32 = _rcp_approx_ftz(txl.float32(6.0))\n'
         '        block_x: txl.int32 = txl.cast(block_x_raw, "int32")\n'
         '        row_in_cta: txl.int32 = tid // tpr\n'
         '        thread_in_row: txl.int32 = tid % tpr\n'
         '        actual_row: txl.int32 = block_x * rows + row_in_cta\n'
         '        row_valid: txl.bool = actual_row < runtime_M\n'
         '        warp: txl.int32 = tid // 32\n'
         '        lane: txl.int32 = tid % 32\n'
         '        row_warp: txl.int32 = warp // warps_per_row\n'
         '        warp_in_row: txl.int32 = warp % warps_per_row\n'
         '\n'
         '        smem = txl.smem_pool()\n'
         '        shared_raw = smem.alloc(\n'
         '            (mbar_offset if cluster_n > 1 else smem_bytes,),\n'
         '            "uint8",\n'
         '            align=1024,\n'
         '        )\n'
         '        launcher = mk.link()\n'
         '        if cluster_n > 1:\n'
         '            sums_bar = txl.MBarrier(smem, 1)\n'
         '            sums = mk.link(mk.contracts.Mbarrier, sums_bar, domain="cluster")\n'
         '\n'
         '        if cluster_n > 1:\n'
         '            with txl.if_(tid == 0), txl.then_():\n'
         '                txl.ptx.mbarrier.init.shared.b64(sums_bar.ptr_to([0]), txl.uint32(1))\n'
         '            txl.ptx.fence.mbarrier_init.release.cluster()\n'
         '            txl.ptx.barrier.cluster.arrive.relaxed()\n'
         '            txl.ptx.barrier.cluster.wait()\n'
         '\n'
         '        thread_item = (actual_row * cluster_n + block_y) * threads + tid\n'
         '\n'
         '        def finish_reduction(sum_sq):\n'
         '            if H & (H - 1) == 0:\n'
         '                shifted: txl.float32 = _fma_rn_f32(\n'
         '                    sum_sq, txl.float32(1.0 / H), runtime_eps\n'
         '                )\n'
         '            else:\n'
         '                mean_sq: txl.float32 = _div_rn_f32(sum_sq, txl.float32(H))\n'
         '                shifted = _add_f32(mean_sq, runtime_eps)\n'
         '            rstd: txl.float32 = _rsqrt_approx_ftz(shifted)\n'
         '\n'
         '            global_scale_value: txl.float32 = txl.float32(0.0)\n'
         '            global_scale_owns = (R(global_scale[0:1]),)\n'
         '            if use_e4m3_scale:\n'
         '                mk.take(launcher, block_x, owns=global_scale_owns)\n'
         '                scale_bits = txl.alloc_local((1,), "uint32")\n'
         '                txl.ptx.ld.global_.b32(scale_bits[0], global_scale.ptr_to([0]))\n'
         '                global_scale_value = txl.reinterpret(scale_bits[0], ty="float32")\n'
         '\n'
         '            if cluster_n > 1:\n'
         '                txl.ptx.barrier.cluster.arrive.relaxed()\n'
         '                txl.ptx.barrier.cluster.wait()\n'
         '            else:\n'
         '                txl.ptx.bar.sync(txl.uint32(0))\n'
         '\n'
         '            if use_e4m3_scale:\n'
         '                mk.give(launcher, block_x, owns=global_scale_owns)\n'
         '            return rstd, global_scale_value\n'
         '\n'
         '        col_start = block_y * cols\n'
         '\n'
         '        def fragment_set(piece):\n'
         '            return mk.permission.each(vec_blocks, piece)\n'
         '\n'
         '        def valid_row_piece(permission, buffer, start, end):\n'
         '            row_start = txl.cast(actual_row, "int64") * txl.int64(H)\n'
         '            begin = txl.if_then_else(row_valid, row_start + start, txl.int64(0))\n'
         '            limit = txl.if_then_else(row_valid, row_start + end, txl.int64(0))\n'
         '            return permission(buffer[begin:limit])\n'
         '\n'
         '        input_owns = fragment_set(\n'
         '            lambda vb: valid_row_piece(\n'
         '                R,\n'
         '                x,\n'
         '                txl.min(col_start + (thread_in_row + vb * tpr) * 8, H),\n'
         '                txl.min(col_start + (thread_in_row + vb * tpr) * 8 + 8, H),\n'
         '            )\n'
         '        )\n'
         '        staged_owns = fragment_set(\n'
         '            lambda vb: W(\n'
         '                shared_raw[\n'
         '                    (row_in_cta * cols + (thread_in_row + vb * tpr) * 8) * 2 : (\n'
         '                        row_in_cta * cols + (thread_in_row + vb * tpr) * 8 + 8\n'
         '                    )\n'
         '                    * 2\n'
         '                ]\n'
         '            )\n'
         '        )\n'
         '        reduction_scratch_owns = (\n'
         '            tuple(\n'
         '                W(\n'
         '                    shared_raw[\n'
         '                        reduce_base + (row_in_cta + partial * rows) * 4 : reduce_base\n'
         '                        + (row_in_cta + partial * rows + 1) * 4\n'
         '                    ]\n'
         '                )\n'
         '                for partial in range(warps_per_row)\n'
         '            )\n'
         '            if cluster_n == 1 and warps_per_row > 1\n'
         '            else ()\n'
         '        )\n'
         '\n'
         '        with mk.task("statistics", actual_row):\n'
         '            mk.take(launcher, thread_item, owns=input_owns)\n'
         '            mk.take(launcher, thread_item, owns=staged_owns)\n'
         '            if reduction_scratch_owns:\n'
         '                mk.take(launcher, actual_row, owns=reduction_scratch_owns)\n'
         '            for vb in range(vec_blocks):\n'
         '                local_col: txl.int32 = (thread_in_row + vb * tpr) * 8\n'
         '                absolute_col: txl.int32 = block_y * cols + local_col\n'
         '                col_valid: txl.bool = absolute_col < H\n'
         '                with txl.if_(row_valid), txl.then_():\n'
         '                    source_bytes: txl.uint32 = txl.uint32(16)\n'
         '                    if not full_columns:\n'
         '                        source_bytes = txl.cast(\n'
         '                            txl.if_then_else(col_valid, 16, 0), "uint32"\n'
         '                        )\n'
         '                    x_offset: txl.int64 = txl.cast(actual_row, "int64") * txl.int64(\n'
         '                        H\n'
         '                    ) + txl.cast(absolute_col, "int64")\n'
         '                    txl.ptx["cp.async.ca.shared.global"](\n'
         '                        shared_raw.ptr_to([(row_in_cta * cols + local_col) * 2]),\n'
         '                        x.ptr_to([x_offset]),\n'
         '                        16,\n'
         '                        source_bytes,\n'
         '                    )\n'
         '            txl.ptx.cp.async_.commit_group()\n'
         '            txl.ptx.cp.async_.wait_group(0)\n'
         '\n'
         '            x_words = txl.alloc_local((packed_pairs,), "uint32")\n'
         '            for vb in range(vec_blocks):\n'
         '                local_col: txl.int32 = (thread_in_row + vb * tpr) * 8\n'
         '                txl.ptx.ld.shared.v4.b32(\n'
         '                    x_words[vb * 4],\n'
         '                    x_words[vb * 4 + 1],\n'
         '                    x_words[vb * 4 + 2],\n'
         '                    x_words[vb * 4 + 3],\n'
         '                    shared_raw.ptr_to([(row_in_cta * cols + local_col) * 2]),\n'
         '                )\n'
         '\n'
         '            x_f32_pairs = txl.alloc_local((packed_pairs,), "uint64")\n'
         '            for pair in range(packed_pairs):\n'
         '                low_bits = txl.alloc_local((1,), "uint16")\n'
         '                high_bits = txl.alloc_local((1,), "uint16")\n'
         '                txl.ptx.mov.b32(low_bits[0], high_bits[0], x_words[pair])\n'
         '                low_x: txl.float32 = _cvt_to_f32(low_bits[0], input_dtype)\n'
         '                high_x: txl.float32 = _cvt_to_f32(high_bits[0], input_dtype)\n'
         '                txl.ptx.mov.b64(x_f32_pairs[pair], low_x, high_x)\n'
         '\n'
         '            x_sq = txl.alloc_local((total_values,), "float32")\n'
         '            for pair in range(packed_pairs):\n'
         '                product = txl.alloc_local((1,), "uint64")\n'
         '                txl.ptx.mul.f32x2(product[0], x_f32_pairs[pair], x_f32_pairs[pair])\n'
         '                txl.ptx.mov.b64(x_sq[pair * 2], x_sq[pair * 2 + 1], product[0])\n'
         '\n'
         '            local_sum = txl.local_scalar("float32", init=txl.float32(0.0))\n'
         '            for value in range(total_values):\n'
         '                txl.assign(local_sum, _add_f32(local_sum, x_sq[value]))\n'
         '\n'
         '            txl.assign(local_sum, _butterfly_sum_f32(local_sum, row_lane_xors))\n'
         '            warp_sum: txl.float32 = local_sum\n'
         '            if warps_per_row > 1 and cluster_n == 1:\n'
         '                with txl.if_(lane == 0), txl.then_():\n'
         '                    reduce_index: txl.int32 = row_warp + warp_in_row * rows\n'
         '                    txl.ptx.st.shared.b32(\n'
         '                        shared_raw.ptr_to([reduce_base + reduce_index * 4]),\n'
         '                        txl.reinterpret(warp_sum, ty="uint32"),\n'
         '                    )\n'
         '                txl.ptx.bar.sync(txl.uint32(0))\n'
         '                final_sum = txl.local_scalar("float32", init=txl.float32(0.0))\n'
         '                with txl.if_(lane < warps_per_row), txl.then_():\n'
         '                    reduce_word = txl.alloc_local((1,), "uint32")\n'
         '                    reduce_index: txl.int32 = row_warp + lane * rows\n'
         '                    txl.ptx.ld.shared.b32(\n'
         '                        reduce_word[0],\n'
         '                        shared_raw.ptr_to([reduce_base + reduce_index * 4]),\n'
         '                    )\n'
         '                    txl.assign(final_sum, txl.reinterpret(reduce_word[0], ty="float32"))\n'
         '                txl.assign(final_sum, _butterfly_sum_f32(final_sum, full_lane_xors))\n'
         '                sum_sq: txl.float32 = final_sum\n'
         '            elif cluster_n > 1:\n'
         '                with (\n'
         '                    txl.if_(warp == 0),\n'
         '                    txl.then_(),\n'
         '                    txl.if_(txl.cuda.elect_sync()),\n'
         '                    txl.then_(),\n'
         '                ):\n'
         '                    mk.give(\n'
         '                        sums,\n'
         '                        block_x,\n'
         '                        at=(0, 0),\n'
         '                        owns=(),\n'
         '                        completion="target",\n'
         '                        tx=expected_bytes,\n'
         '                    )\n'
         '                with txl.if_(lane < cluster_n), txl.then_():\n'
         '                    reduce_index: txl.int32 = (\n'
         '                        row_warp + warp_in_row * rows + cta_rank * rows * warps_per_row\n'
         '                    )\n'
         '                    partial_owns = (\n'
         '                        W(\n'
         '                            shared_raw[\n'
         '                                reduce_base + reduce_index * 4 : reduce_base\n'
         '                                + (reduce_index + 1) * 4\n'
         '                            ],\n'
         '                            ctas=(lane, lane + 1),\n'
         '                        ),\n'
         '                    )\n'
         '                    mk.take(launcher, block_x, owns=partial_owns)\n'
         '                    peer_reduce: txl.uint32 = _mapa_u32(\n'
         '                        shared_raw.ptr_to([reduce_base + reduce_index * 4]),\n'
         '                        lane,\n'
         '                    )\n'
         '                    peer_mbar: txl.uint32 = _mapa_u32(sums_bar.ptr_to([0]), lane)\n'
         '                    txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.f32(\n'
         '                        peer_reduce, warp_sum, peer_mbar\n'
         '                    )\n'
         '                    mk.give(\n'
         '                        sums,\n'
         '                        block_x,\n'
         '                        at=(0, 0),\n'
         '                        owns=partial_owns,\n'
         '                        completion="target",\n'
         '                    )\n'
         '            else:\n'
         '                sum_sq = warp_sum\n'
         '\n'
         '            if cluster_n == 1:\n'
         '                rstd, global_scale_value = finish_reduction(sum_sq)\n'
         '            mk.give(launcher, thread_item, owns=input_owns)\n'
         '            mk.give(launcher, thread_item, owns=staged_owns)\n'
         '            if reduction_scratch_owns:\n'
         '                mk.give(launcher, actual_row, owns=reduction_scratch_owns)\n'
         '\n'
         '        if cluster_n > 1:\n'
         '            reduction_owns = tuple(\n'
         '                R(\n'
         '                    shared_raw[\n'
         '                        txl.min(\n'
         '                            reduce_base\n'
         '                            + (\n'
         '                                row_warp\n'
         '                                + (partial % warps_per_row) * rows\n'
         '                                + (partial // warps_per_row) * rows * warps_per_row\n'
         '                            )\n'
         '                            * 4,\n'
         '                            mbar_offset,\n'
         '                        ) : txl.min(\n'
         '                            reduce_base\n'
         '                            + (\n'
         '                                row_warp\n'
         '                                + (partial % warps_per_row) * rows\n'
         '                                + (partial // warps_per_row) * rows * warps_per_row\n'
         '                            )\n'
         '                            * 4\n'
         '                            + 4,\n'
         '                            mbar_offset,\n'
         '                        )\n'
         '                    ]\n'
         '                )\n'
         '                for partial in (\n'
         '                    lane + iteration * 32\n'
         '                    for iteration in range(_ceil_div(total_partials_per_row, 32))\n'
         '                )\n'
         '            )\n'
         '            with mk.task("reduce", thread_item):\n'
         '                mk.take(sums, block_x, at=(0, 0), owns=reduction_owns)\n'
         '                final_sum = txl.local_scalar("float32", init=txl.float32(0.0))\n'
         '                for iteration in range(_ceil_div(total_partials_per_row, 32)):\n'
         '                    partial: txl.int32 = lane + iteration * 32\n'
         '                    with txl.if_(partial < total_partials_per_row), txl.then_():\n'
         '                        partial_warp: txl.int32 = partial % warps_per_row\n'
         '                        partial_cta: txl.int32 = partial // warps_per_row\n'
         '                        reduce_index: txl.int32 = (\n'
         '                            row_warp\n'
         '                            + partial_warp * rows\n'
         '                            + partial_cta * rows * warps_per_row\n'
         '                        )\n'
         '                        reduce_word = txl.alloc_local((1,), "uint32")\n'
         '                        txl.ptx.ld.shared.b32(\n'
         '                            reduce_word[0],\n'
         '                            shared_raw.ptr_to([reduce_base + reduce_index * 4]),\n'
         '                        )\n'
         '                        txl.assign(\n'
         '                            final_sum,\n'
         '                            _add_f32(\n'
         '                                final_sum,\n'
         '                                txl.reinterpret(reduce_word[0], ty="float32"),\n'
         '                            ),\n'
         '                        )\n'
         '                txl.assign(\n'
         '                    final_sum,\n'
         '                    _butterfly_sum_f32(final_sum, full_lane_xors),\n'
         '                )\n'
         '                sum_sq = final_sum\n'
         '                rstd, global_scale_value = finish_reduction(sum_sq)\n'
         '                mk.give(launcher, thread_item, owns=reduction_owns)\n'
         '\n'
         '        def quantize_scale_block(sf_index):\n'
         '            block_start = txl.min(sf_index * block_size, H)\n'
         '            block_end = txl.min(sf_index * block_size + block_size, H)\n'
         '            row_start = txl.cast(actual_row, "int64") * txl.int64(H)\n'
         '            y_row_start = txl.cast(actual_row, "int64") * txl.int64(H // 2)\n'
         '            sf_valid = sf_index < num_scale_blocks\n'
         '            raw_scale_offset = _scale_offset(\n'
         '                actual_row, sf_index, H, block_size, swizzled\n'
         '            )\n'
         '            scale_begin = txl.if_then_else(\n'
         '                sf_valid, txl.cast(raw_scale_offset, "int64"), txl.int64(0)\n'
         '            )\n'
         '            scale_limit = txl.if_then_else(\n'
         '                sf_valid,\n'
         '                txl.cast(raw_scale_offset, "int64") + txl.int64(1),\n'
         '                txl.int64(0),\n'
         '            )\n'
         '            item_owns = (\n'
         '                R(x[row_start + block_start : row_start + block_end]),\n'
         '                R(weight[block_start:block_end]),\n'
         '                W(y[y_row_start + block_start // 2 : y_row_start + block_end // 2]),\n'
         '                W(scales[scale_begin:scale_limit]),\n'
         '            )\n'
         '            scale_item_span = tpr * scale_blocks_per_thread\n'
         '            item = (\n'
         '                (actual_row * cluster_n + block_y) * scale_item_span\n'
         '                + sf_index\n'
         '                - block_y * scale_blocks_per_cta\n'
         '            )\n'
         '            with mk.task("quantize", item):\n'
         '                mk.take(launcher, item, owns=item_owns)\n'
         '                _process_scale_block(\n'
         '                    x,\n'
         '                    weight,\n'
         '                    y,\n'
         '                    scales,\n'
         '                    actual_row,\n'
         '                    sf_index,\n'
         '                    rstd,\n'
         '                    global_scale_value,\n'
         '                    fp4_max_rcp,\n'
         '                    H=H,\n'
         '                    block_size=block_size,\n'
         '                    scale_format=scale_format,\n'
         '                    swizzled=swizzled,\n'
         '                    input_dtype=input_dtype,\n'
         '                )\n'
         '                mk.give(launcher, item, owns=item_owns)\n'
         '\n'
         '        with txl.if_(row_valid), txl.then_():\n'
         '            if scale_blocks_per_thread <= 7:\n'
         '                for scale_iteration in range(scale_blocks_per_thread):\n'
         '                    sf_index: txl.int32 = (\n'
         '                        thread_in_row\n'
         '                        + scale_iteration * tpr\n'
         '                    )\n'
         '                    quantize_scale_block(sf_index)\n'
         '            else:\n'
         '                scale_iteration = txl.local_scalar("int32", init=txl.int32(0))\n'
         '                with txl.while_(scale_iteration < scale_blocks_per_thread):\n'
         '                    sf_index0: txl.int32 = (\n'
         '                        thread_in_row\n'
         '                        + scale_iteration * tpr\n'
         '                    )\n'
         '                    quantize_scale_block(sf_index0)\n'
         '                    sf_index1: txl.int32 = (\n'
         '                        thread_in_row\n'),
        {'nv_bf16_cluster2_check': {'verdict': 'error'}}),
    'missing_pdl_wait': Fault(
        '            txl.ptx.griddepcontrol.wait()\n',
        '            pass  # fault: no griddepcontrol.wait\n',
        {'nv_fp16_subwarp_check_pdl': {'verdict': 'error'}}),
    # ---- the original's synchronization removed ----
    'no_mbarrier_init_fence': _without(
        '            txl.ptx.fence.mbarrier_init.release.cluster()\n', ('nv_bf16_cluster2_check',)),
    # The cluster's only cross-CTA traffic is the partials' st.async into each peer, which every CTA's sums wait
    # completes (complete_tx) before it reads them or exits; the barrier's arrive is relaxed (it releases nothing) and
    # a CTA handles one row block (no slot is reused). Removing it is not a defect.
    'no_final_cluster_barrier': Fault(
        ('            if cluster_n > 1:\n'
         '                txl.ptx.barrier.cluster.arrive.relaxed()\n'
         '                txl.ptx.barrier.cluster.wait()\n'),
        '            if cluster_n > 1:\n                pass\n',
        {'nv_bf16_cluster2_check': {'verdict': 'clean'}}),
    'no_block_reduce_bar_sync': _without(
        '                txl.ptx.bar.sync(txl.uint32(0))\n                final_sum = ',
        ('nv_bf16_tpr64_check',), new='                final_sum = '),
    'no_cp_async_wait': _without(
        '            txl.ptx.cp.async_.wait_group(0)\n', ('nv_fp16_subwarp_check',)),
    'no_sums_expect_tx_give': _without(
        ('                    mk.give(\n'
         '                        sums,\n'
         '                        block_x,\n'
         '                        at=(0, 0),\n'
         '                        owns=(),\n'),
        ('nv_bf16_cluster2_check',),
        new=('                    (lambda *_, **__: None)(\n'
             '                        sums,\n'
             '                        block_x,\n'
             '                        at=(0, 0),\n'
             '                        owns=(),\n')),
    # ---- the boundary: rows past M skip the quantization ----
    'quantize_past_rows': _without(
        '        with txl.if_(row_valid), txl.then_():\n            if scale_blocks_per_thread <= 7:\n',
        ('nv_fp16_subwarp_check',),
        new='        with txl.if_(txl.bool(True)), txl.then_():\n            if scale_blocks_per_thread <= 7:\n'),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferRmsnormFp4quant(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flashinfer_rmsnorm_fp4quant/plan.md).
    defects = (
        Defect('cluster CTAs all write the same outputs (no block_y offset)', kind='same-value', ptx='8.7.1', control='restore_original_cluster_output_loop', upstream='racecheck'),
    )

    def kernel(self, config):
        values = _config(config)
        migrated = program.get_kernel(**values, backend_config=_OFFLINE_BACKEND)
        if "series" in config:
            migrated = _bind_cost_launch(migrated, config)
        return migrated

    def checker_inputs(self, config):
        c = _config(config)
        M, H = int(c["M"]), int(c["H"])
        host_dtype = np.float16 if c["input_dtype"] == "float16" else ml_dtypes.bfloat16
        mode = str(c.get("global_scale_mode", "computed"))
        global_scale = {"zero": 0.0, "nonunit": 3.25}.get(mode, 1.0)
        return {
            "x": np.linspace(-1, 1, M * H, dtype=np.float32).astype(host_dtype),
            "weight": np.linspace(0.5, 1.5, H, dtype=np.float32).astype(host_dtype),
            "y": np.zeros(M * (H // 2), dtype=np.uint8),
            "scales": np.zeros(original._scale_storage_size(c), dtype=np.uint8),
            "global_scale": np.array([global_scale], dtype=np.float32),
            "runtime_M": M,
            "runtime_eps": float(c["eps"]),
        }





EXAMPLE = FlashinferRmsnormFp4quant()
