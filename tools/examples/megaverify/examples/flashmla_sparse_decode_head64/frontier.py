# This file is a TIRx port of code from FlashMLA
# (https://github.com/deepseek-ai/FlashMLA @ 9241ae3e), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashMLA's sparse decode head64 kernels (main and split combine)."""

from __future__ import annotations

import contextlib
import types

import ml_dtypes
import numpy as np

from examples.example import warned, Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.flashmla import sparse_decode_head64 as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
# "kernel": the kernel MK checks ("main" or "combine"; the GPU runs both); "sms": the SM count the schedule is
# built for (the original's entry reads it from the device); "q_scale": Q multiplied after the original's
# prepare_data, so that a later block raises a row maximum by more than 6 (the O rescale).
_META = frozenset({"kernel", "sms", "q_scale", "upstream_not_run"})


# Upstream verdicts (records/flashmla_sparse_decode_head64/plan.md, known gaps). On a CTA with several requests Synccheck (both programs) and Racecheck
# on the marker-erased program stop in a deadlock: their count of the divergent request barrier; Racecheck on the
# original reports the epilogue's missing proxy fence.
_SEVERAL_REQUESTS = {"racecheck": "error", "synccheck": "error", "racecheck-port": "error", "synccheck-port": "error"}


def case(label, model_type, b, s_q, topk, sms, *, kernel="main", **options):
    page = options.pop("page_block_size", 64)
    s_kv = options.pop("s_kv", 512)
    return {"label": label, "kernel": kernel, "sms": sms, "model_type": model_type, "b": b, "s_q": s_q,
            "s_kv": s_kv, "topk": topk, "page_block_size": page, **options}


_MODEL1_EXTRA = {"extra_s_kv": 1024, "extra_topk": 384, "extra_page_block_size": 2, "have_extra_topk_length": True}
_MODEL1_XP64 = {"extra_s_kv": 1024, "extra_topk": 512, "extra_page_block_size": 64}

# Schedules (partition: requests [blocks)): every frontier but the first splits a request between partitions;
# "sms" is the SM count the host scheduler divides by the queries.
_SMALL_CASES = (
    # One CTA walks three requests of three blocks: the data ring (two stages) and the index ring (four) wrap twice,
    # requests start on either stage, the per-request staging crosses requests (S1, S6).
    case("v32_persistent_b3_t192", "V32", 3, 1, 192, 1, have_attn_sink=True, expected_verdicts=_SEVERAL_REQUESTS),
    # p0: request 0, request 1 [0, 4) (last split); p1: request 1 [4, 7) (first split), request 2; p2: request 3.
    # Q scaled: O rescales.
    case("v32_split_b4", "V32", 4, 1, 448, 3, have_attn_sink=True, q_scale=256, expected_verdicts=_SEVERAL_REQUESTS),
    # Per-request top-k lengths, two queries (six CTAs), a split request.
    case("v32_lengths_split", "V32", 4, 2, 448, 6, have_attn_sink=True, have_topk_length=True, seed=1, expected_verdicts=_SEVERAL_REQUESTS),
    # No sink; one-block requests between longer ones (lengths 33 and 46).
    case("v32_lengths_nosink", "V32", 5, 1, 384, 3, have_topk_length=True, seed=2, expected_verdicts=_SEVERAL_REQUESTS),
    # MODEL1 with an extra cache and its per-request length (one to seven blocks): the extra TensorMaps and indices.
    case("model1_extra_split", "MODEL1", 4, 1, 128, 3, have_attn_sink=True, q_scale=256, **_MODEL1_EXTRA, expected_verdicts=_SEVERAL_REQUESTS),
    # Two requests (the original's PDL specialization), invalid indices, both requests split; a one-block piece.
    case("v32_pdl_invalid", "V32", 2, 1, 640, 4, inject_invalid_indices=True, expected_verdicts=_SEVERAL_REQUESTS),
    # MODEL1 PDL with the extra cache of 64-token pages; two queries, eight CTAs.
    case("model1_pdl_xp64", "MODEL1", 2, 2, 128, 8, have_attn_sink=True, **_MODEL1_XP64, expected_verdicts=_SEVERAL_REQUESTS),
    # Every index invalid: empty rows (no valid key).
    case("model1_all_invalid", "MODEL1", 3, 1, 128, 1, have_attn_sink=True, is_all_indices_invalid=True, expected_verdicts=_SEVERAL_REQUESTS),
    # Two requests on six CTAs: inactive partitions.
    case("v32_pdl_inactive", "V32", 2, 2, 320, 6,
         expected_verdicts={"racecheck": "review", "racecheck-port": "review"}),
    # The combine kernel on split requests: with a sink, with PDL and without, with PDL and a sink.
    case("combine_v32_split", "V32", 4, 1, 448, 3, kernel="combine", have_attn_sink=True,
         expected_verdicts={"racecheck": "error", "synccheck": "error", "racecheck-port": "error", "synccheck-port": "error"}),
    case("combine_pdl", "V32", 2, 1, 640, 4, kernel="combine", inject_invalid_indices=True),
    case("combine_pdl_sink", "MODEL1", 2, 2, 128, 8, kernel="combine", have_attn_sink=True, **_MODEL1_XP64),
)
# The benchmark's per-CTA work: the top-k 16384 rows put about 512 blocks on a CTA (148 requests of 256 blocks over
# 74 partitions a query); here one CTA walks two such requests, for each model.
_LARGE_CASES = (
    case("large_v32_b2_topk16384_sms1", "V32", 2, 1, 16384, 1, s_kv=32768, have_attn_sink=True,
         expected_verdicts=_SEVERAL_REQUESTS),
    case("large_model1_b2_topk16384_sms1", "MODEL1", 2, 1, 16384, 1, s_kv=32768, have_attn_sink=True,
         expected_verdicts=_SEVERAL_REQUESTS),
)
_BENCH = {c["label"]: c for c in original.CONFIGS}


def _pressure(label, verdicts):
    """A benchmark row at its shape on the real SM count."""
    return {**case(f"pressure_{label}", **{k: v for k, v in _BENCH[label].items() if k != "label"}, sms=148),
            "expected_verdicts": verdicts}


# Benchmark rows at their shape (148 CTAs over two queries): V32's top-k 2048 at batch 128 (32-block requests split
# over two or three CTAs; clean in 446 s), MODEL1 at batch 64 with the 512-token extra cache (one or two requests a
# CTA; recorded as a large frontier, 45 s), MODEL1 at batch 256 with the per-request extra length (the largest MODEL1
# grid of requests).
_PRESSURE_CASES = (
    _pressure("deepseek_v4_v32_b128_sq2_sk32768_topk2048_p64", {"racecheck": "error", "racecheck-port": "review"}),
    _pressure("model1_b64_sq2_sk16384_topk128_p256_xsk16384_xtopk512_xp64",
              {"racecheck": "error", "racecheck-port": "review"}),
    _pressure("model1_b256_sq2_sk16384_topk128_p256_xsk16384_xtopk1024_xp2_xtopklen",
              {"racecheck": "error", "racecheck-port": "review"}),
)
_COST_CASES = tuple(
    {**case(f"cost_model1_b{b}", "MODEL1", b, 2, 128, 148, s_kv=16384, page_block_size=256, have_attn_sink=True,
            extra_s_kv=16384, extra_topk=512, extra_page_block_size=64), "series": "batch", "size": b}
    for b in (16, 32, 64))
_GPU_BENCH_CASES = tuple(original.CONFIGS)
# Every configuration is a benchmark row: nothing is left for gpu_only.
_GPU_ONLY = covering(original.CONFIGS, pairs=("model_type", "b", "extra_topk"),
                     covered=_SMALL_CASES + _LARGE_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES,
                     view=lambda c: {k: v for k, v in c.items() if k not in _META and k not in (
                         "label", "series", "size", "expected_verdicts")})


def _config(config):
    return {key: value for key, value in config.items()
            if key not in _META and key not in ("label", "series", "size", "expected_verdicts", "upstream_not_run")}


@contextlib.contextmanager
def _sm_count(sms, cpu):
    """The original's entry builds the schedule for this device's SM count: give it ``sms`` instead."""
    import torch

    if sms is None:
        yield
        return
    saved = torch.cuda.get_device_properties, torch.cuda.is_available, torch.cuda.current_device
    real = saved[0]

    def properties(*args, **kwargs):
        major, minor = (10, 0) if cpu else (real(*args, **kwargs).major, real(*args, **kwargs).minor)
        return types.SimpleNamespace(major=major, minor=minor, multi_processor_count=sms)

    torch.cuda.get_device_properties = properties
    if cpu:
        torch.cuda.is_available, torch.cuda.current_device = (lambda: True), (lambda: 0)
    try:
        yield
    finally:
        torch.cuda.get_device_properties, torch.cuda.is_available, torch.cuda.current_device = saved


def _prepare(config, device):
    with _sm_count(config.get("sms"), device == "cpu"):
        data = original.prepare_data(**_config(config), device=device)
    if config.get("q_scale"):
        data["q"].mul_(config["q_scale"])
    return data


# ---- checker inputs: the original's launch arguments (_tirx_main_args / _tirx_combine_args) as NumPy arrays ------
_KEEP = []


def _host(tensor):
    """A 128-byte aligned NumPy copy of a contiguous 1-D CPU tensor (TensorMap bases must be aligned)."""
    import torch

    tensor = tensor.contiguous()
    raw = tensor.view(torch.uint8).numpy() if tensor.dtype != torch.uint8 else tensor.numpy()
    store = np.zeros(raw.size + 256, np.uint8)
    offset = (-store.ctypes.data) % 128
    out = store[offset:offset + raw.size]
    out[:] = raw
    _KEEP.append(store)
    dtype = {torch.bfloat16: ml_dtypes.bfloat16, torch.float32: np.float32, torch.int32: np.int32,
             torch.uint8: np.uint8}[tensor.dtype]
    return out.view(dtype)


def _tensor_map(base, dtype, dims, strides, box, swizzle):
    from tirx_harness.numsim.cases import TensorMap

    return TensorMap(base=base, dtype=dtype, global_shape=dims, global_strides=strides, box_shape=box,
                     element_strides=(1,) * len(dims), swizzle=swizzle).numpy()


_STRIDES = ("stride_q_b", "stride_q_s_q", "stride_q_h_q", "stride_kv_block", "stride_kv_row", "stride_indices_b",
            "stride_indices_s_q", "stride_lse_b", "stride_lse_s_q", "stride_o_b", "stride_o_s_q", "stride_o_h_q",
            "stride_extra_kv_block", "stride_extra_kv_row", "stride_extra_indices_b", "stride_extra_indices_s_q",
            "stride_lse_accum_split", "stride_lse_accum_s_q", "stride_o_accum_split", "stride_o_accum_s_q",
            "stride_o_accum_h_q")


def _main_inputs(data):
    import torch

    cfg, shape = data["config"], data["shape"]
    is_v32 = cfg.normalized_model_type is original.ModelType.V32
    d_nope = 512 if is_v32 else 448
    tma_k_stride = 656 if is_v32 else 576
    rope_start = (d_nope + (16 if is_v32 else 0)) // original.BF16_BYTES

    def flat(tensor, extent):
        return _host(tensor.as_strided((extent,), (1,), storage_offset=tensor.storage_offset()))

    q = flat(data["q"], cfg.b * data["stride_q_b"])
    kv = _host(data["kv_storage"].view(torch.bfloat16))
    indices = flat(data["indices"], (cfg.b - 1) * data["stride_indices_b"]
                   + (cfg.s_q - 1) * data["stride_indices_s_q"] + cfg.topk)
    out = flat(data["out"], cfg.b * data["stride_o_b"])
    if data["extra_kv_storage"] is not None:
        extra_kv = _host(data["extra_kv_storage"].view(torch.bfloat16))
        extra_indices = flat(data["extra_indices"], max(1, (cfg.b - 1) * data["stride_extra_indices_b"]
                                                        + (cfg.s_q - 1) * data["stride_extra_indices_s_q"]
                                                        + cfg.extra_topk))
    else:
        extra_kv, extra_indices = kv, indices

    def kv_maps(array, rows):
        rope = _tensor_map(array[rope_start:], "bfloat16", (64, rows), (tma_k_stride,), (32 if is_v32 else 64, 1),
                           "64B" if is_v32 else "128B")
        nope = _tensor_map(array.view(np.int64), "int64", (d_nope // 8, rows), (tma_k_stride,), (d_nope // 8, 1),
                           None)
        return rope, nope

    kv_rope, kv_nope = kv_maps(kv, shape["num_tma_rows"])
    extra_rope, extra_nope = kv_maps(extra_kv, shape["extra_num_tma_rows"]) if cfg.extra_topk else (kv_rope, kv_nope)
    q_strides = tuple(data[k] * 2 for k in ("stride_q_h_q", "stride_q_s_q", "stride_q_b"))
    inputs = {
        "q": q, "kv": kv, "indices": indices, "topk_length": _host(data["topk_length"]),
        "attn_sink": _host(data["attn_sink"][:original.B_H]),
        "lse": flat(data["lse"], (cfg.b - 1) * data["stride_lse_b"] + (cfg.s_q - 1) * data["stride_lse_s_q"]
                    + original.B_H),
        "out": out,
        "lse_accum": flat(data["lse_accum"], (shape["split_rows"] - 1) * data["stride_lse_accum_split"]
                          + (cfg.s_q - 1) * data["stride_lse_accum_s_q"] + original.B_H),
        "o_accum": flat(data["o_accum"], (shape["split_rows"] - 1) * data["stride_o_accum_split"]
                        + (cfg.s_q - 1) * data["stride_o_accum_s_q"]
                        + (original.B_H - 1) * data["stride_o_accum_h_q"] + original.D_V),
        "tile_scheduler_metadata": _host(data["tile_scheduler_metadata"].reshape(-1)),
        "num_splits": _host(data["num_splits"]),
        "extra_kv": extra_kv, "extra_indices": extra_indices,
        "extra_topk_length": _host(data["extra_topk_length"]),
        "kv_rope_tensormap": kv_rope, "kv_nope_tensormap": kv_nope,
        "extra_kv_rope_tensormap": extra_rope, "extra_kv_nope_tensormap": extra_nope,
        "q_strided_tensormap": _tensor_map(q, "bfloat16", (cfg.d_qk, original.B_H, cfg.s_q, cfg.b), q_strides,
                                           (64, original.B_H, 1, 1), "128B"),
        "out_tensormap": _tensor_map(out, "bfloat16", (original.D_V, original.B_H, cfg.s_q, cfg.b),
                                     tuple(data[k] * 2 for k in ("stride_o_h_q", "stride_o_s_q", "stride_o_b")),
                                     (64, original.B_H, 1, 1), "128B"),
        "sm_scale_div_log2": np.float32(data["sm_scale_div_log2"]),
        **{key: np.int32(data[key]) for key in _STRIDES},
        "tma_coords_step_per_block": np.int32(data["stride_kv_block"] // tma_k_stride),
        "tma_coords_step_per_extra_block": np.int32(data["stride_extra_kv_block"] // tma_k_stride),
        "b": np.int32(cfg.b), "s_q": np.int32(cfg.s_q), "topk": np.int32(cfg.topk),
        "extra_topk": np.int32(cfg.extra_topk), "num_blocks": np.int32(shape["num_blocks"]),
        "extra_num_blocks": np.int32(shape["extra_num_blocks"]), "page_block_size": np.int32(cfg.page_block_size),
        "extra_page_block_size": np.int32(shape["extra_page_block_size"]),
        "num_sm_parts": np.int32(shape["num_sm_parts"]),
    }
    if is_v32:
        inputs["q_tail_tensormap"] = _tensor_map(q, "bfloat16", (32, original.B_H, cfg.d_qk // 32, cfg.s_q, cfg.b),
                                                 (q_strides[0], 64, q_strides[1], q_strides[2]),
                                                 (32, original.B_H, 2, 1, 1), "64B")
    return inputs


def _combine_inputs(data, seed):
    import torch

    cfg = data["config"]
    generator = torch.Generator().manual_seed(seed)
    # The main kernel's partial results: random values in place of its output.
    lse_accum = torch.randn(data["lse_accum"].shape, generator=generator)
    o_accum = torch.randn(data["o_accum"].shape, generator=generator)
    inputs = {
        "lse": _host(data["lse"].reshape(-1)), "out": _host(data["out"].reshape(-1)),
        "lse_accum": _host(lse_accum.reshape(-1)), "o_accum": _host(o_accum.reshape(-1)),
        "num_splits": _host(data["num_splits"]),
        **{key: np.int32(data[key]) for key in (
            "stride_lse_b", "stride_lse_s_q", "stride_o_b", "stride_o_s_q", "stride_o_h_q",
            "stride_lse_accum_split", "stride_lse_accum_s_q", "stride_o_accum_split", "stride_o_accum_s_q",
            "stride_o_accum_h_q")},
        "b": np.int32(cfg.b), "s_q": np.int32(cfg.s_q), "h_q": np.int32(cfg.h_q), "d_v": np.int32(cfg.d_v),
        "num_sm_parts": np.int32(data["shape"]["num_sm_parts"]), "attn_sink": _host(data["attn_sink"]),
    }
    return inputs


def _kernel_pair(module, config, sms):
    """(main, combine) of ``module`` for ``config`` at ``sms`` SMs, as the original's get_kernel builds them."""
    cfg = original._cfg(**_config(config))
    num_sm_parts = max(sms // cfg.s_q, 1)
    max_splits = next(bucket for bucket in (32, 64, 96, 128, 160) if num_sm_parts <= bucket)
    use_pdl = cfg.b == 2
    main = module.make_main_kernel(cfg.normalized_model_type, original._main_presence_mask(cfg), use_pdl,
                                   backend_config=_OFFLINE_BACKEND).func
    combine = module.make_combine_kernel(max_splits, cfg.have_attn_sink, use_pdl,
                                         backend_config=_OFFLINE_BACKEND).func
    return main, combine


_E = "error"
_FAULTS = {
    # --- the original's code at the repaired sites (records/flashmla_sparse_decode_head64/plan.md, differences) ---
    # WG0's last Tensor Memory loads not fenced before the request barrier that precedes the deallocation.
    "no_last_load_fence": warned(Fault(
        """                        # Port: the last Tensor Memory loads before the barrier that orders the deallocation (records/flashmla_sparse_decode_head64/plan.md).
                        txl.ptx.tcgen05.fence__before_thread_sync()
""", "", {"v32_persistent_b3_t192": _E}), 'W-tcgen'),
    # The MMA warp's Q TMA overwrites K stage 0 with no completion of the last PV observed by its own task.
    "no_last_pv_wait": Fault(
        """                                mk.take(sv_done_l, last_stage, at=(last_stage, last_phase), owns=q_arena() + q_tmem())
""", "", {"v32_persistent_b3_t192": _E, "model1_extra_split": _E}),
    # --- synchronizations of the original the frontiers execute ---
    # The dequant warps' NoPE stores read by QK/PV without fence.proxy.async before nope_ready.
    "no_nope_proxy_fence": Fault(
        """                            txl.ptx.fence.proxy.async_.shared__cta()
                            # The stage's NoPE;""", """                            # The stage's NoPE;""",
        {"v32_persistent_b3_t192": _E}),
    # The combine's weights read by every lane without the warp's __syncwarp.
    # The O rescale's Tensor Memory stores not fenced before so_ready (the PV writes O next).
    "no_rescale_fence": warned(Fault(
        """                                txl.ptx.tcgen05.fence__before_thread_sync()

                            txl.ptx.fence.proxy.async_.shared__cta()""",
        """
                            txl.ptx.fence.proxy.async_.shared__cta()""", {"v32_split_b4": _E, "model1_extra_split": _E}), 'W-tcgen'),
    "combine_no_warp_sync": Fault("            txl.cuda.warp_sync()\n", "", {"combine_v32_split": _E}),
    # The combine reads the main kernel's partial results before griddepcontrol.wait.
    "combine_no_pdl_wait": Fault("            txl.ptx.griddepcontrol.wait()\n", "            pass\n", {"combine_pdl": _E}),
    # --- each link's payload dropped: the taker must find the memory missing ---
    "so_ready_no_s": Fault(
        "owns=tm(400, 64, warp=warp_idx) + tm(0, 256, warp=warp_idx) + (s_arena(),))",
        "owns=tm(400, 64, warp=warp_idx) + tm(0, 256, warp=warp_idx))", {"v32_persistent_b3_t192": _E}),
    "qk_done_no_p": Fault(
        "owns=tm(400, 64) + tm(0, txl.if_then_else(later, 256, 0)) + (piece(s_lo, s_hi, later),)",
        "owns=tm(0, txl.if_then_else(later, 256, 0)) + (piece(s_lo, s_hi, later),)", {"v32_persistent_b3_t192": _E}),
    "sv_done_no_staging": Fault(
        "+ tm(0, txl.if_then_else(final, 256, 0)) + (piece(s_lo, s_hi, final),) + out_pieces(final)",
        "+ tm(0, txl.if_then_else(final, 256, 0)) + (piece(s_lo, s_hi, final),)", {"v32_persistent_b3_t192": _E}),
    "last_store_done_no_staging": Fault(
        "mk.give(last_store_done_l, 0, at=(0,), owns=out_pieces())",
        "mk.give(last_store_done_l, 0, at=(0,), owns=())", {"v32_persistent_b3_t192": _E}),
    "raw_ready_no_k1": Fault(
        """                                            owns=raw_all(rs_buf.stage) + (kn(1, block_idx == start_block),
                                                                         raw_out(1 - rs_buf.stage, unused)),
                                            completion="target", tx=B_TOPK * d_nope)""",
        """                                            owns=raw_all(rs_buf.stage) + (raw_out(1 - rs_buf.stage, unused),),
                                            completion="target", tx=B_TOPK * d_nope)""", {"v32_persistent_b3_t192": _E}),
    "raw_free_no_stage": Fault(
        "owns=(raw_out(rs_buf.stage, txl.Not(last)), raw_rest(rs_buf.stage)))",
        "owns=(raw_rest(rs_buf.stage),))", {"v32_split_b4": _E}),
    "rope_ready_no_rope": Fault(
        """                                            owns=(kr(rs_buf.stage), kr(1 - rs_buf.stage, unused)),
                                            completion="target\"""",
        """                                            owns=(kr(1 - rs_buf.stage, unused),),
                                            completion="target\"""", {"v32_persistent_b3_t192": _E}),
    "valid_free_no_word": Fault(
        "mk.give(valid_free_l, rs_index.stage, at=(rs_index.stage,), owns=valid_bits(rs_index.stage))",
        "mk.give(valid_free_l, rs_index.stage, at=(rs_index.stage,), owns=())", {"v32_split_b4": _E}),
}


class FlashmlaSparseDecodeHead64(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = _META
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flashmla_sparse_decode_head64/plan.md).
    defects = (
        Defect("TMEM dealloc without fencing the other warps' last tcgen05.ld", kind="tcgen05", ptx="9.7.17",
               control="no_last_load_fence"),
    )

    def get_kernel(self, module, case):
        pair = _kernel_pair(module, case, case["sms"])
        return pair[1] if case.get("kernel") == "combine" else pair[0]

    def checker_inputs(self, config):
        data = _prepare(config, "cpu")
        if config.get("kernel") == "combine":
            return _combine_inputs(data, data["config"].seed)
        return _main_inputs(data)

    def _sms(self, config):
        from tirx_kernels.runner import hardware_num_sms

        # A timed case runs at the original's own entry: this device's SM count (the compile profile's).
        return config.get("sms") or hardware_num_sms()


EXAMPLE = FlashmlaSparseDecodeHead64()
