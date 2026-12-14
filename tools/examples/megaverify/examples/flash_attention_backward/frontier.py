# This file is a TIRx port of code from flash-attention
# (https://github.com/Dao-AILab/flash-attention @ d7e4dba3),
# Copyright (c) 2025, Ted Zadouri, Markus Hoehnerbach, Jay Shah, Tri Dao.
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for the SM100 two-CTA FlashAttention backward (preprocess, core, output cast)."""

from __future__ import annotations

import math

import numpy as np

from examples.example import Defect, Example, Fault, covering, without_after_fence, warned

_PROGRAM = __import__("pathlib").Path(__file__).with_name("program.py")
from examples.support import aligned_copy

from . import program
from tirx_kernels.ported.flashattention import flash_attention_backward as original


def case(label, *, kernel="core", batch_size=1, seq_len=512, num_heads=1, is_causal=False):
    """``kernel``: the kernel MK checks, ``preprocess``, ``core`` or ``cast`` (the GPU runs the case's whole
    pipeline)."""
    return {"label": label, "kernel": kernel, "batch_size": batch_size, "seq_len": seq_len, "num_heads": num_heads,
            "head_dim": 128, "is_causal": is_causal}


# Upstream on the marker-erased core: NumSim does not model the shared=True contract's
# fence.release.sync_restrict::shared::cta.cluster helper (incomplete); on the original both are clean.
_PORT_INCOMPLETE = {"expected_verdicts": {"racecheck-port": "incomplete", "synccheck-port": "incomplete"}}


def core(label, **overrides):
    return {**case(label, **overrides), **_PORT_INCOMPLETE}


_SMALL_CASES = (
    # Two clusters of four Q tiles: every single-stage stream, the S/dQ and dP/dS Tensor Memory aliases and the
    # DSMEM exchange are reused three times; the dQ staging ring (4 slots, 8 stages a tile) wraps; both clusters
    # reduce-add into every dQ row.
    core("s512_h1"),
    # Causal: cluster 0 visits four Q tiles (the first two masked), cluster 1 two (both masked).
    core("s512_h1_causal", is_causal=True),
    # Two heads, two batches: TMA boxes and LSE/dPsum rows of other heads and batches; one Q tile a cluster
    # beyond the first (the loop's single trip).
    core("b2_h2_s256", batch_size=2, num_heads=2, seq_len=256),
    case("preprocess_b2_h2_s256", kernel="preprocess", batch_size=2, num_heads=2, seq_len=256),
    case("cast_b2_h3_s256", kernel="cast", batch_size=2, num_heads=3, seq_len=256),
)
# The benchmark's per-cluster work: S 8192, 64 Q tiles a cluster (one head of b1_s8192_h16_noncausal; the causal
# rows' first cluster visits as many).
_LARGE_CASES = (
    case("large_b1_h1_s8192", seq_len=8192),
)
# Benchmark rows at their shape: the two shortest causal core rows (128 and 256 clusters), the preprocess and the
# cast at the largest (b4_s8192_h16; their per-CTA work is the small frontiers').
_PRESSURE_CASES = (
    case("pressure_b1_s2048_h16_causal", seq_len=2048, num_heads=16, is_causal=True),
    case("pressure_b1_s4096_h16_causal", seq_len=4096, num_heads=16, is_causal=True),
    case("pressure_preprocess_b4_s8192_h16", kernel="preprocess", batch_size=4, seq_len=8192, num_heads=16),
    case("pressure_cast_b4_s8192_h16", kernel="cast", batch_size=4, seq_len=8192, num_heads=16),
)
_COST_CASES = tuple(
    {**case(f"cost_s{n}", seq_len=n), "series": "seq_len", "size": n} for n in (512, 1024, 2048))
_GPU_BENCH_CASES = tuple(
    {"label": c["label"], "batch_size": c["batch_size"], "seq_len": c["seq_len"], "num_heads": c["num_heads"],
     "head_dim": c["head_dim"], "is_causal": c["is_causal"]} for c in original.CONFIGS)

# Every configuration is a benchmark row: nothing is left for gpu_only.
_GPU_ONLY = covering(_GPU_BENCH_CASES, pairs=("batch_size", "seq_len", "is_causal"),
                     covered=_SMALL_CASES + _LARGE_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES,
                     view=lambda c: {k: c[k] for k in ("batch_size", "seq_len", "num_heads", "is_causal")})

_ERROR = {"verdict": "error"}
_RING = "s512_h1"



def _drop(text, frontiers=(_RING,), count=1):
    """``text`` removed from the program."""
    return Fault(text, "", {f: _ERROR for f in frontiers}, count)


def _swap(old, new, frontiers=(_RING,), count=1):
    return Fault(old, new, {f: _ERROR for f in frontiers}, count)


def _port(comment, line):
    """A repair line of the program (its records/flash_attention_backward/plan.md comment and the line) removed."""
    indent = line[: len(line) - len(line.lstrip())]
    return _drop(f"{indent}# Port: {comment} (records/flash_attention_backward/plan.md).\n{line}\n")


_AFTER = "txl.ptx.tcgen05.fence__after_thread_sync()"
_BEFORE = "txl.ptx.tcgen05.fence__before_thread_sync()"
_IND = " " * 16


def _no_take_fence(take):
    """A Tensor Memory link's take without its tcgen05.fence::after_thread_sync (the original's wait alone)."""
    assert take.endswith(")")
    return without_after_fence(_PROGRAM, take, {_RING: "warning"})


_FAULTS = {
    # ---- each repair undone (records/flash_attention_backward/plan.md, changes 1-6) ----
    # 1. tcgen05.fence::after_thread_sync after the waits that hand Tensor Memory over.
    "no_fence_after_s_full": _no_take_fence(
        "mk.take(s_full, 0, at=(0, gemm_s_ph.phase), owns=tm(strip_off, strip_off + STRIP_SIZE, rows, None))"),
    "no_fence_after_dv_dk_full": _no_take_fence("    W(epi_buffer)))"),
    "no_fence_after_p_full": _no_take_fence(
        "mk.take(p_full, 0, at=(0, strip_ready_ph.phase), owns=tm(0, txl.Select(step == 0, 128, 64)))"),
    "no_fence_after_last_dq_free": Fault(
        "owns=tm(64, 128))\n                txl.ptx.tcgen05.fence__after_thread_sync()\n                dq_tmem_free_ph.advance()",
        "owns=tm(64, 128))\n                dq_tmem_free_ph.advance()", {_RING: {"verdict": "warning", "pattern": "accepted: W-tcgen"}}),
    "no_fence_after_s_loads_barrier": warned(_port(
        "the other warpgroup's S loads before the P stores over them", " " * 24 + _AFTER), 'W-tcgen'),
    # 1. tcgen05.fence::before_thread_sync before the synchronization that releases Tensor Memory.
    "no_fence_before_s_free": warned(_port("the S loads before the arrivals and the barrier that release S", _IND + _BEFORE), 'W-tcgen'),
    "no_fence_before_p_full": warned(_port("the P stores before the barrier and strip_ready", _IND + _BEFORE), 'W-tcgen'),
    "no_fence_before_dealloc": warned(_port("the accumulator loads before the deallocation's barrier", " " * 12 + _BEFORE), 'W-tcgen'),
    # 2. The leader-bound Tensor Memory handoffs at the original's CTA scope.
    # 3. The dS exchange's relay at the original's CTA scope.
    "no_warp_sync_s_free": _port("every lane's S loads before lane 0's arrive", _IND + "txl.cuda.warp_sync()"),
    # 5. The epilogue's stores over K/V after the MMAs' async-proxy reads, without a proxy fence as in the original.
    # 6. The deallocation's pair synchronization at the original's CTA scope.
    # ---- each of the original's waits removed (links: the take) ----
    "no_q_full": _drop("                    mk.take(q_full, 0, at=(0, q_ph.phase), owns=W(Q_row[0], ctas=pair))\n"),
    "no_q_empty": _drop("                mk.take(q_empty, 0, at=(0, q_cons_ph.phase), owns=W(Q_row[0]))\n"),
    "no_s_full": _drop("                mk.take(s_full, 0, at=(0, gemm_s_ph.phase), owns=tm(strip_off, strip_off + "
                       "STRIP_SIZE, rows, None))\n"),
    "no_p_full": _drop("                    mk.take(p_full, 0, at=(0, strip_ready_ph.phase), owns=tm(0, txl.Select("
                       "step == 0, 128, 64)))\n"),
    "no_ds_full": _drop("                mk.take(ds_full, 0, at=(0, relay_ph.phase), owns=exchanged)\n"),
    "no_ds_relay": _drop("                    mk.take(ds_relay, 0, at=(0, wg0_smem_ph.phase), owns=(W(dS_exch, "
                         "ctas=pair), W(dS_send, ctas=pair)))\n"),
    "no_lse_full_wait": _drop("                mk.take(lse_full, 0, at=(0, lse_ph.phase), owns=R(sLSE))\n"),
    "no_lse_empty_wait": _drop("                mk.take(lse_empty, 0, at=(0, lse_cons_ph.phase), owns=W(sLSE))\n"),
    "no_p_store_barrier": _drop("""                    if stage == 0:
                        txl.ptx.bar.sync(txl.uint32(8), 256)
""", count=1),
    "no_exchange_barrier": _swap('                txl.ptx.fence.proxy.async_.shared__cta()\n                txl.ptx.bar.sync(txl.uint32(8), 256)\n\n                # This fence/rendezvous', '                txl.ptx.fence.proxy.async_.shared__cta()\n\n                # This fence/rendezvous'),
    "no_s_wait_ld": _swap('                txl.ptx.tcgen05.wait__ld.sync.aligned()\n                # Port: the S loads', '                # Port: the S loads'),
    "no_p_wait_st": _swap('                txl.ptx.tcgen05.wait__st.sync.aligned()\n                # Port: the P stores', '                # Port: the P stores'),
    "no_epilogue_store_barrier": _drop("""                txl.ptx.bar.sync(txl.cast(wg_bar, "uint32"), 128)
"""),
    "no_epilogue_store_proxy_fence": _swap('                txl.ptx.fence.proxy.async_.shared__cta()\n                txl.ptx.bar.sync(txl.cast(wg_bar, "uint32"), 128)', '                txl.ptx.bar.sync(txl.cast(wg_bar, "uint32"), 128)'),
    "no_reduce_store_barrier": _swap('                    txl.ptx.fence.proxy.async_.shared__cta()\n                    txl.cuda.warpgroup_sync(4)\n', '                    txl.ptx.fence.proxy.async_.shared__cta()\n'),
    "no_reduce_store_proxy_fence": _swap('                    txl.ptx.fence.proxy.async_.shared__cta()\n                    txl.cuda.warpgroup_sync(4)\n\n', '                    txl.cuda.warpgroup_sync(4)\n\n'),
    "no_reduce_slot_wait": _drop("                        txl.ptx.cp.async_.bulk.wait_group(DQ_STAGES - 1)\n"),
    "short_q_box": _swap("owns=R(row_box(q_row_map, m_st + id_in_pair * B_N, B_N)))",
                         "owns=R(row_box(q_row_map, m_st + id_in_pair * B_N, B_N - 1)))", ("b2_h2_s256",)),
    "short_dq_rows": _swap("owns=ADD(col_box(dq_map, 0, HEAD_DIM, m_st_cta, DQ_M_PER_CTA)))",
                           "owns=ADD(col_box(dq_map, 0, HEAD_DIM, m_st_cta, DQ_M_PER_CTA - 1)))"),
    "short_dkdv_box": _swap("owns=W(col_box(tensormap, compute_wg * EPI_N, EPI_N, n_st_cta, CTA_N)))",
                            "owns=W(col_box(tensormap, compute_wg * EPI_N, EPI_N, n_st_cta, CTA_N - 1)))"),
    "preprocess_short_dq_rows": _swap("W(dQ_accum_g[rows * D : (rows + PRE_ROWS_PER_BLOCK) * D]),",
                                      "W(dQ_accum_g[rows * D : (rows + PRE_ROWS_PER_BLOCK) * D - 1]),",
                                      ("preprocess_b2_h2_s256",)),
    "cast_short_rows": _swap("num_groups * CAST_GROUP_WIDTH)]))", "num_groups * CAST_GROUP_WIDTH) - 1]))",
                             ("cast_b2_h3_s256",)),
}


def _maps(values, dq_acc, b, h, s):
    """The core's ten TensorMaps over the checker's arrays (original.build_tensor_maps with NumSim's encoder)."""
    from unittest.mock import patch

    from tirx_harness.numsim.cases import TensorMap  # checker inputs only

    def encode(tensor, dtype, rank, global_dims, global_strides, box_dims, swizzle, l2_promotion):
        return TensorMap(base=tensor, dtype=dtype, global_shape=global_dims, global_strides=global_strides,
                         box_shape=box_dims, element_strides=(1,) * rank,
                         swizzle={0: None, 3: "128B"}[swizzle], fill_mode="none").numpy()

    with patch.object(original, "_encode", encode):
        return original.build_tensor_maps(*(values[k] for k in ("Q", "K", "V", "dO", "dK", "dV")), dq_acc,
                                          b, h, s, 128)


class FlashAttentionBackward(Example):
    original, program = original, program
    meta = frozenset(["kernel"])
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flash_attention_backward/plan.md, changes 1-3, 5, 6). Upstream Racecheck
    # and Synccheck report none of them on the original.
    defects = (
        Defect("no tcgen05.fence around the Tensor Memory handoffs", kind="tcgen05", ptx="9.7.17.6.4",
               control="no_fence_after_s_full"),
        Defect("CTA-scope arrive and wait for the leader-bound Tensor Memory handoffs of the CTA pair", kind="scope",
               ptx="9.7.14.16.16", control=None),
        Defect("CTA-scope relay arrive carrying the dS exchange to the leader's dQ MMA", kind="scope",
               ptx="9.7.14.16.16", control=None),
        Defect("dS_send rewritten with the copy's completion seen only through the peer's CTA-scope relay",
               kind="scope", ptx="9.7.9.26.1", control=None),
        Defect("CTA-scope pair handshake before the cta_group::2 Tensor Memory deallocation", kind="lifetime",
               ptx="9.7.17.7.1", control=None),
    )

    def get_kernel(self, module, case):
        """The kernel MK checks: one of the pipeline's three."""
        a = self.arguments(case)
        if module is original:
            scale = 1.0 / math.sqrt(a["head_dim"])
            b, s, h, d = a["batch_size"], a["seq_len"], a["num_heads"], a["head_dim"]
            if case["kernel"] == "preprocess":
                return original.build_preprocess(b, s, h, d, backend_config=self.backend).func
            if case["kernel"] == "cast":
                return original.build_cast_f32_to_f16(b, s, h, d, scale, backend_config=self.backend).func
            return original.get_kernel(**a, backend_config=self.backend)
        return module.get_kernel(case["kernel"], **a, backend_config=self.backend)

    def checker_inputs(self, config):
        c = self.arguments(config)
        b, s, h, d = c["batch_size"], c["seq_len"], c["num_heads"], 128
        rng = np.random.default_rng(37)

        def half(shape):
            return aligned_copy((0.5 * rng.standard_normal(shape, dtype=np.float32)).astype(np.float16))

        rows = (b, h, s)
        kernel = config["kernel"]
        if kernel == "preprocess":
            return {"dO_g": half(b * s * h * d), "O_g": half(b * s * h * d),
                    "LSE_g": rng.standard_normal(b * h * s, dtype=np.float32),
                    "dpsum_g": np.zeros(b * h * s, np.float32), "LSE_log2_g": np.zeros(b * h * s, np.float32),
                    "dQ_accum_g": aligned_copy(np.zeros(b * h * s * d, np.float32))}
        if kernel == "cast":
            return {"src": rng.standard_normal(b * h * s * d, dtype=np.float32),
                    "dst": np.zeros(b * s * h * d, np.float16)}
        values = {name: half((b, s, h, d)) for name in ("Q", "K", "V", "dO")}
        values.update({name: aligned_copy(np.zeros((b, s, h, d), np.float16)) for name in ("dK", "dV")})
        dq_acc = aligned_copy(np.zeros((b, h, s, d), np.float32))
        maps = _maps(values, dq_acc, b, h, s)
        lse2 = aligned_copy(np.full(rows, math.log2(s) + 4.0, np.float32))
        dpsum = aligned_copy(0.1 * rng.standard_normal(rows, dtype=np.float32))
        names = ("q_row_map", "q_col_map", "k_row_map", "k_col_map", "v_row_map", "do_row_map", "do_col_map",
                 "dk_map", "dv_map", "dq_map")
        return {"Q_g": values["Q"].reshape(-1), "K_g": values["K"].reshape(-1), "V_g": values["V"].reshape(-1),
                "dO_g": values["dO"].reshape(-1), "LSE_g": lse2.reshape(-1), "dpsum_g": dpsum.reshape(-1),
                "dK_g": values["dK"].reshape(-1), "dV_g": values["dV"].reshape(-1), "dQ_acc_g": dq_acc.reshape(-1),
                **dict(zip(names, maps, strict=True))}





EXAMPLE = FlashAttentionBackward()
