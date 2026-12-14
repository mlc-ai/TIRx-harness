# This file is a TIRx port of code from flash-attention-fp4
# (https://github.com/hao-ai-lab/flash-attention-fp4 @ 5aa37a9680f7b76a11799b5f4846100ed5a3e6d8),
# Copyright (c) 2022, the respective contributors, as shown by
# licenses/AUTHORS.flash-attention.txt
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for block-scaled FlashAttention-4 forward (SM103): every Q/K and V format, head dims 128 and
64, causal and persistent schedules, GQA, sq != sk, odd block counts, the benchmark's per-CTA work."""

from __future__ import annotations

import math
import os
from contextlib import contextmanager

import numpy as np

from examples.example import Defect, Example, Fault, covering, warned, without_after_fence
from examples.support import aligned_copy

from . import program
from tirx_kernels.ported.flashattention import flash_attention4_fp4 as original

_PROGRAM = __import__("pathlib").Path(__file__).with_name("program.py")
# tcgen05.ld.red exists from sm_103f on (PTX ISA, tcgen05.ld target notes): no sm_100a build.
_OFFLINE_BACKEND = {"cuda": {"arch": "sm_103a"}}
_NO_SM103 = "sm_103a only (tcgen05.ld.red); no SM103 GPU locally or on KCoral (B200, sm_100a)"


def case(label, qk, pv, *, batch_size=1, seq_len_q=256, seq_len_kv=None, num_qo_heads=1, num_kv_heads=None,
         head_dim=128, is_causal=False, sms=None):
    """The original's case (``_cfg``); ``sms``: the SM count its launch plan reads (``hardware_num_sms``): a
    non-causal launch runs min(sms, tiles) CTAs, each looping over every sms-th tile."""
    result = original._cfg(qk, pv, batch_size, seq_len_q, seq_len_kv or seq_len_q, num_qo_heads,
                           num_kv_heads or num_qo_heads, head_dim, is_causal)
    result["label"] = label
    if sms is not None:
        result["sms"] = sms
    return result


@contextmanager
def _sms(count):
    """``hardware_num_sms`` returns ``count`` while a kernel is built (radix_topk_single_cta precedent)."""
    name = "TIRX_PREPARE_NUM_SMS"
    old = os.environ.get(name)
    if count is not None:
        os.environ[name] = str(count)
    try:
        yield
    finally:
        if count is not None:
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old


# A tile is two 128-row Q stages; a block is 128 keys, loaded as K then V into one ring (kv_stage slots: NVFP4 Q/K
# with BF16 or FP8 V 4, NVFP4 V 13, MXFP8 V 7; MXFP8 Q/K 3 and 4; head dim 64 10 and 20). One CTA (sms 1) loops over
# every tile, so each ring, the statistics cells, the output staging and Tensor Memory are reused across tiles.
_SMALL = (
    # GQA 2, four tiles of four blocks on one CTA: 32 loads on four slots.
    case("nvfp4_bf16_s512_h2kv1_sms1", "nvfp4", "bf16", seq_len_q=512, num_qo_heads=2, num_kv_heads=1, sms=1),
    case("nvfp4_fp8_s512_sms1", "nvfp4", "fp8", seq_len_q=512, sms=1),
    # Quantized P (E4M3 scales into sSFP, the P/V scale copy into SL): two tiles of eight blocks, 32 loads on 13
    # slots.
    case("nvfp4_nvfp4_q512_kv1024_sms1", "nvfp4", "nvfp4", seq_len_q=512, seq_len_kv=1024, sms=1),
    # Quantized P with E8M0 scales, seven slots.
    case("nvfp4_mxfp8_s512_h2_sms1", "nvfp4", "mxfp8", seq_len_q=512, num_qo_heads=2, sms=1),
    # MXFP8 Q/K (the only mode with the L2 prefetch), three slots.
    case("mxfp8_bf16_s512_sms1", "mxfp8", "bf16", seq_len_q=512, sms=1),
    # Three 128-row blocks: the second tile's stage 1 lies past the sequence (empty boxes, all keys masked).
    case("mxfp8_fp8_s384_sms1", "mxfp8", "fp8", seq_len_q=384, sms=1),
    # Head dim 64 (SL of 8 columns, 10 and 20 slots).
    case("nvfp4_bf16_d64_s1024_sms1", "nvfp4", "bf16", seq_len_q=1024, head_dim=64, sms=1),
    case("nvfp4_fp8_d64_s512_h2kv1_causal", "nvfp4", "fp8", seq_len_q=512, num_qo_heads=2, num_kv_heads=1,
         head_dim=64, is_causal=True),
    # Causal (one CTA a tile, LPT order, the masked and the unmasked loops), the odd block count.
    case("nvfp4_bf16_s384_causal", "nvfp4", "bf16", seq_len_q=384, is_causal=True),
    # Causal with sq < sk: the first tile's blocks start past zero keys.
    case("nvfp4_nvfp4_q256_kv1024_causal", "nvfp4", "nvfp4", seq_len_q=256, seq_len_kv=1024, is_causal=True),
)
_B, _P, _C = "nvfp4_bf16_s512_h2kv1_sms1", "nvfp4_nvfp4_q512_kv1024_sms1", "nvfp4_bf16_s384_causal"
# The benchmark's per-CTA work (non-causal: min(SMs, tiles) CTAs, 148 SMs): b4 s4096 h32 is 2048 tiles, 14 a CTA of 32
# blocks; causal s32768: one tile a CTA, the last of 256 blocks.
_LARGE = (
    case("large_nvfp4_bf16_q3584_kv4096_sms1", "nvfp4", "bf16", seq_len_q=3584, seq_len_kv=4096, sms=1),
    case("large_nvfp4_nvfp4_q3584_kv4096_sms1", "nvfp4", "nvfp4", seq_len_q=3584, seq_len_kv=4096, sms=1),
    case("large_nvfp4_bf16_q256_kv32768_causal", "nvfp4", "bf16", seq_len_q=256, seq_len_kv=32768, is_causal=True),
)
# b1 s32768 h16 (2048 tiles, 14 a CTA of 256 blocks: the heaviest per-CTA work) on one CTA; the largest
# non-causal grid at its shape (b4 s4096 h32 on 148 CTAs).
_PRESSURE = (
    case("pressure_nvfp4_bf16_q3584_kv32768_sms1", "nvfp4", "bf16", seq_len_q=3584, seq_len_kv=32768, sms=1),
    case("pressure_nvfp4_bf16_b4_s4096_h32_sms148", "nvfp4", "bf16", batch_size=4, seq_len_q=4096, num_qo_heads=32,
         sms=148),
)
_FRONTIERS = _SMALL + _LARGE + _PRESSURE


def _random_bytes(rng, shape, *, nan_free_e4m3=False):
    data = rng.integers(0, 256, shape, dtype=np.uint8)
    if nan_free_e4m3:  # E4M3 NaN is S.1111.111: clear the low bit
        data = np.where((data & 0x7F) == 0x7F, data ^ 1, data).astype(np.uint8)
    return data


def _scales(rng, count, e8m0):
    """Scale bytes near 1: E8M0 2^-2..2^2, or E4M3 0.5..2."""
    if e8m0:
        return rng.integers(125, 130, count, dtype=np.uint8)
    return rng.integers(0x30, 0x41, count, dtype=np.uint8)


def _inputs(c):
    """The checker's data (numpy, seed 0): random Q/K/V codes and scales near 1, so the row maximum rises over some
    blocks and not others (the correction warpgroup's rescale branch)."""
    b, sq, sk = c["batch_size"], c["seq_len_q"], c["seq_len_kv"]
    h, hk, d = c["num_qo_heads"], c["num_kv_heads"], c["head_dim"]
    spec = original.Spec(c["qk_format"], c["pv_format"], d, c["is_causal"], h, hk)
    rng = np.random.default_rng(0)
    qk_bytes = d * spec.q_width // 8
    e4m3_qk = c["qk_format"] == "mxfp8"
    data = {
        "q": _random_bytes(rng, (b, sq, h, qk_bytes), nan_free_e4m3=e4m3_qk),
        "k": _random_bytes(rng, (b, sk, hk, qk_bytes), nan_free_e4m3=e4m3_qk),
        "out_tirx": np.zeros((b, sq, h, d), np.uint16),
        "q_sf_storage": _scales(rng, b * h * sq * d // spec.sf_vec_size, spec.sf_e8m0),
        "k_sf_storage": _scales(rng, b * hk * sk * d // spec.sf_vec_size, spec.sf_e8m0),
    }
    if spec.pv_format == "bf16":
        data["v"] = (rng.standard_normal((b, sk, hk, d)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    elif spec.pv_format == "fp8":
        data["v"] = _random_bytes(rng, (b, sk, hk, d), nan_free_e4m3=True)
    else:  # K-major
        data["v"] = _random_bytes(rng, (b, hk, d, sk * spec.v_width // 8), nan_free_e4m3=spec.pv_format == "mxfp8")
        data["v_sf_storage"] = _scales(rng, b * hk * d * sk // spec.sf_vec_size_pv, spec.sf_pv_e8m0)
    return spec, {key: aligned_copy(value) for key, value in data.items()}


def _arguments(case):
    return {key: case[key] for key in ("qk_format", "pv_format", "batch_size", "seq_len_q", "seq_len_kv",
                                       "num_qo_heads", "num_kv_heads", "head_dim", "is_causal")}


_GPU_BENCH = tuple(original.BENCH_CONFIGS)
_GPU_ONLY = covering(original.CONFIGS, pairs=("qk_format", "pv_format", "is_causal"), covered=_FRONTIERS + _GPU_BENCH,
                     view=_arguments)


class FlashAttention4Fp4(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = frozenset(["sms"])
    small = _SMALL
    large = _LARGE
    pressure = _PRESSURE
    gpu_only = _GPU_ONLY
    # The benchmark's axis: keys per tile (one tile of 256 queries), unquantized and quantized P.
    cost = tuple({**case(f"cost_{pv}_kv{n}", "nvfp4", pv, seq_len_kv=n), "series": f"keys_{pv}", "size": n}
                 for pv in ("bf16", "nvfp4") for n in (1024, 2048, 4096))
    bench = _GPU_BENCH
    gpu_skip = {c["label"]: _NO_SM103 for c in _FRONTIERS + tuple(_GPU_ONLY)}
    faults = {
        # ---- change 1 (tcgen05.wait::ld before Tensor Memory a thread loaded is handed on) ----
        # The epilogue returns O to the next tile's first PV, and the columns to the deallocation, before its loads
        # complete (the source).
        "no_epilogue_wait_ld": Fault(
            """                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(p_first, stage, at=(stage,), owns=output(stage, warp=warp_in_wg))""",
            """                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(p_first, stage, at=(stage,), owns=output(stage, warp=warp_in_wg))""",
            {_B: "error", _C: "error"}),
        # ---- change 2 (tcgen05.fence::before_thread_sync before a thread arrival handing Tensor Memory on) ----
        # Softmax returns its scale columns for the other stage's scale copy without the fence after its loads.
        "no_scale_return_fence": warned(Fault(
            """                # Port: the score loads before the next scale copy overwrites SL[stage] (records/flash_attention4_fp4/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
""",
            "",
            {_B: "error"}), "W-tcgen"),
        # Softmax publishes P's parts without the fence after its stores (stores read by the PV).
        "no_p_fence": warned(Fault(
            """                # Port: the lanes' P stores before the MMA warp reads them (records/flash_attention4_fp4/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
""",
            "",
            {_B: "error"}, count=2), "W-tcgen"),
        # The rescale returns O to the next PV without the fence after its accesses.
        "no_rescale_return_fence": warned(Fault(
            """                        # Port: the lanes' O accesses before the next PV (records/flash_attention4_fp4/plan.md).
                        txl.ptx.tcgen05.fence__before_thread_sync()
""",
            "",
            {_B: "error"}), "W-tcgen"),
        # The epilogue returns O to the next tile's first PV without the fence after its loads.
        "no_epilogue_fence": warned(Fault(
            """                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(p_first, stage, at=(stage,), owns=output(stage, warp=warp_in_wg))""",
            """                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    mk.give(p_first, stage, at=(stage,), owns=output(stage, warp=warp_in_wg))""",
            {_B: "error"}), "W-tcgen"),
        # ---- change 3 (tcgen05.fence::after_thread_sync after a wait before tcgen05 accesses) ----
        # The rescale accesses O without the fence after the statistics barrier.
        "no_rescale_fence": warned(Fault(
            """                            # (records/flash_attention4_fp4/plan.md).
                            txl.ptx.tcgen05.fence__after_thread_sync()
""",
            """                            # (records/flash_attention4_fp4/plan.md).
""",
            {_B: "error"}), "W-tcgen"),
        # Softmax loads S after the MMA's commit without the fence after its wait.
        "no_score_fence": without_after_fence(_PROGRAM, "mk.take(score_full, stage, at=(stage, si_phase),",
                                              {_B: "warning"}),
        # The epilogue loads O after the last PV's commit without the fence after its wait.
        "no_output_fence": without_after_fence(
            _PROGRAM, "mk.take(output_full, stage, at=(stage, o_phase), owns=output(stage, warp=warp_in_wg))",
            {_B: "warning"}),
        # The scale copy after the steady-state scale-column wait without the moved fence.
        "no_scale_column_fence": without_after_fence(
            _PROGRAM, "mk.take(scale_free, stage, at=(stage, sfqk_phase), owns=scale_cols(1 - stage))",
            {_B: "warning"}),
        # The PV after the P publication without the fence after its wait.
        "no_p_take_fence": without_after_fence(_PROGRAM, "mk.take(p_last, stage, at=(stage, p_phase)",
                                               {_B: "warning"}),
        # ---- the source's synchronization, one control per link ----
        # The load warp refills a K/V slot without waiting for the MMA's release.
        "no_kv_empty_take": Fault(
            """                        mk.take(kv_empty, slot, at=(slot, kv.phase), owns=kv_slot(slot))
""",
            "",
            {_B: "error"}, count=2),
        # The MMA reads a Q stage without waiting for its TMA load.
        "no_q_full_take": Fault(
            """                        mk.take(q_full, stage, at=(stage, q_phase), owns=q_stage(stage))
""",
            "",
            {_B: "error"}),
        # The MMA releases a Q stage for the next tile by a thread arrival, before its reads complete.
        "q_release_by_thread": Fault(
            """mk.give(q_empty, stage, at=(stage,), owns=q_stage(stage), completion="tcgen05")""",
            """mk.give(q_empty, stage, at=(stage,), owns=q_stage(stage), completion="thread")""",
            {_B: "error"}),
        # The next scale copy overwrites a stage's scale columns without waiting for softmax's score loads.
        "no_scale_free_take": Fault(
            """                            mk.take(scale_free, stage, at=(stage, sfqk_phase), owns=scale_cols(1 - stage))
""",
            "",
            {_B: "error"}),
        # The PV's second part reads P without waiting for its publication.
        "no_p_last_take": Fault(
            """                            mk.take(p_last, stage, at=(stage, p_phase), owns=score_rest(stage))
""",
            "",
            {_B: "error"}),
        # Softmax publishes P's first part before its stores complete.
        "no_p_wait_st": Fault(
            """                txl.ptx.tcgen05.wait__st.sync.aligned()
                # Port: the lanes' P stores before the MMA warp reads them (records/flash_attention4_fp4/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
                mk.give(p_first""",
            """                # Port: the lanes' P stores before the MMA warp reads them (records/flash_attention4_fp4/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
                mk.give(p_first""",
            {_B: "error"}),
        # Softmax overwrites its statistics cell without waiting for the correction warpgroup's read.
        "no_stats_free_take": Fault(
            """                mk.take(stats_free, stage, at=(stage, corr_phase), owns=stats_cell(stage))
                if not quant_pv:""",
            """                if not quant_pv:""",
            {_B: "error"}),
        # The epilogue reads O without waiting for the last PV.
        "no_output_full_take": Fault(
            """                    mk.take(output_full, stage, at=(stage, o_phase), owns=output(stage, warp=warp_in_wg))
""",
            "",
            {_B: "error"}),
        # The epilogue refills an output staging buffer without waiting for the store warp's bulk read.
        "no_stage_empty_take": Fault(
            """                    mk.take(stage_empty, stage, at=(stage, ce_phase), owns=staged_output(stage))
""",
            "",
            {_B: "error"}),
        # The store warp releases the first staging buffer before its bulk store has read it.
        "no_store_wait_group": Fault(
            """                    txl.ptx.cp.async_.bulk.wait_group.read(1)
""",
            "",
            {_B: "error"}),
        # The epilogue hands the staged output to the store warp's TMA without the proxy fence.
        "no_epilogue_proxy_fence": Fault(
            """                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(stage_full""",
            """                    mk.give(stage_full""",
            {_B: "error"}),
        # Quantized V: the P scales reach the MMA's tcgen05.cp without the source's proxy fence.
        "no_p_scale_proxy_fence": Fault(
            """                    txl.ptx.fence.proxy.async_.shared__cta()
                # P -> TMEM""",
            """                # P -> TMEM""",
            {_P: "error"}),
    }
    # The original's defects the checker found (the port repairs them; records/flash_attention4_fp4/plan.md).
    defects = (
        Defect("no tcgen05.wait::ld before the epilogue returns O and the deallocation", kind="async",
               ptx="9.7.17.6.4.5", control="no_epilogue_wait_ld"),
        Defect("no fence::before_thread_sync before TMEM-handoff arrives", kind="tcgen05", ptx="9.7.17.6.3",
               control="no_p_fence"),
        Defect("no fence::after_thread_sync after waits before tcgen05 ops", kind="tcgen05", ptx="9.7.17.6.3",
               control="no_rescale_fence"),
    )

    def get_kernel(self, module, case):
        with _sms(case.get("sms")):
            return module.get_kernel(**self.arguments(case), backend_config=self.backend)

    def checker_inputs(self, c):
        from unittest.mock import patch

        from tirx_harness.numsim.cases import TensorMap

        spec, data = _inputs(c)

        def encode(tensor, dtype, dims, strides, box, swizzle_bytes):
            return TensorMap(base=tensor, dtype=dtype, global_shape=dims, global_strides=strides, box_shape=box,
                             element_strides=(1,) * len(dims), swizzle=f"{swizzle_bytes}B" if swizzle_bytes else "none",
                             fill_mode="none").numpy()

        with patch.object(original, "_encode_tensor_map", encode):
            maps = original.build_tensor_maps(spec, data, c)
        names = ["tmap_q", "tmap_k", "tmap_v", "tmap_o", "tmap_sfq", "tmap_sfk"] + (["tmap_sfv"] if spec.quant_pv
                                                                                    else [])
        scale = np.float32(math.log2(math.e) / math.sqrt(c["head_dim"]))
        return {**dict(zip(names, maps, strict=True)), "softmax_scale_log2": scale}




EXAMPLE = FlashAttention4Fp4()
