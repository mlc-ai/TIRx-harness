# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400)
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# SPDX-FileCopyrightText: Copyright TIRx authors

"""SM100a FP16 GDN prefill transcribed from FlashInfer's frozen CuTeDSL kernel.

The implementation follows the frozen CuTeDSL source order and preserves its
CUDA/PTX details instead of reorganizing them into a separate implementation.

Upstream source: flashinfer/gdn_kernels/blackwell/gated_delta_net_chunked.py.
"""

# txl.kernel traces concrete annotation objects; postponed annotations would turn them into strings.
import ctypes
import math
from dataclasses import dataclass, fields
from functools import lru_cache
from typing import Any
from unittest import SkipTest

import torch
import torch.nn.functional as F

import tirx_kernels.tirx_lite as txl
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import R, W
from types import SimpleNamespace
from tvm_tirx.script.ir_builder import IRBuilder

MK_FACTORIES = ("make_kernel",)

D_HEAD = 128
CHUNK = 64
PAIR_TOKENS = 128  # tokens per CG0 pair-iteration
STAGE_BYTES = CHUNK * D_HEAD * 2  # one K/Q/V stage: 16 KB (f16)
TMEM_COLS = 512
DESCRIPTOR_SLOT_BYTES = 128
DESCRIPTOR_SLOTS = 4
DESCRIPTOR_BYTES_PER_CTA = DESCRIPTOR_SLOT_BYTES * DESCRIPTOR_SLOTS

# tmem column table — orig:L145-150. Hand constants, exactly as orig.
TM_STATE = 0  # recurrent state S (f32, 128 cols)
TM_QSTATE = 128  # QS, then QKV accumulator (f32, 64 cols)
TM_SINPUT = 192  # f16 state input, ts-A operand (64 cols)
TM_CG0 = 256  # KK/QK accumulators, 2 stages x 64 cols
TM_CG1 = 384  # KS / NV accumulator (f32, 64 cols)
TM_SHARED = 448  # NV (f16) at +0, decayed-V (f16) at +32

# named barrier ids / counts, exactly as orig hand-assigns them — orig:L152-155
BAR_TMEM, BAR_TMEM_N = 1, 320  # cg0 + cg1 + mma0 + mma1
BAR_INV, BAR_INV_N = 2, 128  # cg0
BAR_DEALLOC = 3  # cg1 warpgroup_sync
BAR_STATE, BAR_STATE_N = 4, 128  # cg1

# tcgen05 instruction descriptors — hardcoded u32 bit patterns (orig:L962/981/1017);
# no instruction exists to build one, the ISA defines the bit fields.
ID_KK = 0x04100010  # m64  n64  k16, f16*f16 -> f32
ID_TS = 0x08100010  # m128 n64  k16, f16*f16 -> f32
ID_KV = 0x08210010  # m128 n128 k16, f16*f16 -> f32, B col-major

MMA_SS = "tcgen05.mma.cta_group::1.kind::f16"
MMA_K8 = "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
MMA_K16 = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
LDM_X1 = "ldmatrix.sync.aligned.m8n8.x1.shared.b16"
LDM_X1T = "ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16"
LDM_X4 = "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
LDM_X4T = "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"
LDM_X4T_V = "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"
STM_X1 = "stmatrix.sync.aligned.m8n8.x1.shared.b16"
STM_X4 = "stmatrix.sync.aligned.m8n8.x4.shared.b16"
STM_X4T_O = "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16"
TC_LD_256 = "tcgen05.ld.sync.aligned.16x256b.x8.b32"
TC_ST_256 = "tcgen05.st.sync.aligned.16x256b.x8.b32"
TC_ST_128 = "tcgen05.st.sync.aligned.16x128b.x8.b32"
TC_LD_32 = "tcgen05.ld.sync.aligned.32x32b.x32.b32"
TC_ST_32 = "tcgen05.st.sync.aligned.32x32b.x32.b32"
TC_ST_16 = "tcgen05.st.sync.aligned.32x32b.x16.b32"
TC_LD_CG0 = "tcgen05.ld.sync.aligned.16x32bx2.x16.b32"
WAIT_LD = "tcgen05.wait::ld.sync.aligned"
WAIT_ST = "tcgen05.wait::st.sync.aligned"
LD_G_V4 = "ld.global.L1::no_allocate.v4.b32"
ST_G_V4 = "st.global.L1::no_allocate.v4.b32"
FENCE_ASYNC = "fence.proxy.async.shared::cta"
TMAP_ACQ = "fence.proxy.tensormap::generic.acquire.gpu"
TMAP_REL = "fence.proxy.tensormap::generic.release.gpu"
CP_ASYNC = "cp.async.ca.shared.global"
CP_ASYNC_ARRIVE = "cp.async.mbarrier.arrive.noinc.shared::cta.b64"
BULK_WAIT = "cp.async.bulk.wait_group.read"
BULK_COMMIT = "cp.async.bulk.commit_group"


def tmem_row(n):
    """Row field of a tmem address — bits [22:16]. Plain arithmetic."""
    return n << 16


def make_kernel(HQ: int, HV: int, *, _analysis_grid=None, backend_config=None):
    """Trace the kernel for one (HQ, HV) specialization. HQ/HV are baked."""
    SUBHEADS = HV // HQ  # value sub-heads per q head
    RANK = 3 if HQ == HV else 4  # V/O tensormap rank
    TMA_G2S_QK = (
        "cp.async.bulk.tensor.3d.shared::cta.global.tile"
        ".mbarrier::complete_tx::bytes.cta_group::1.L2::cache_hint"
    )
    TMA_G2S_V = (
        f"cp.async.bulk.tensor.{RANK}d.shared::cta.global.tile"
        ".mbarrier::complete_tx::bytes.cta_group::1.L2::cache_hint"
    )
    TMA_S2G_O = f"cp.async.bulk.tensor.{RANK}d.global.shared::cta.tile.bulk_group.L2::cache_hint"

    @txl.kernel()
    def gdn_prefill(
        q: txl.Tensor((txl.int64(),), "float16"),
        k: txl.Tensor((txl.int64(),), "float16"),
        v: txl.Tensor((txl.int64(),), "float16"),
        gate: txl.Tensor((txl.int64(),), "float32"),
        beta: txl.Tensor((txl.int64(),), "float32"),
        o: txl.Tensor((txl.int64(),), "float16"),
        cu_seqlens: txl.Tensor((txl.int64(),), "int32"),
        initial_state: txl.Tensor((txl.int64(),), "float32"),
        final_state: txl.Tensor((txl.int64(),), "float32"),
        q_map: txl.Ptr(txl.TensorMap),
        k_map: txl.Ptr(txl.TensorMap),
        v_map: txl.Ptr(txl.TensorMap),
        o_map: txl.Ptr(txl.TensorMap),
        desc_ws: txl.Tensor((txl.int64(),), "int8"),  # per-CTA descriptor workspace (orig: int8)
        total_tokens: "int64",
        num_sequences: "int32",
        num_sms: "int32",
        scale: "float32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=(
                    txl.min(num_sequences * HV, num_sms)
                    if _analysis_grid is None
                    else _analysis_grid
                ),
                block=12 * 32,
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        total_work = num_sequences * HV
        grid_x = txl.min(total_work, num_sms)

        # ---------------- roles — orig:L1490+ ------------------------------
        # Explicit warp ids: the id->role map is greppable when the profiler
        # says "warp 10 is stuck". regs= is the ABSOLUTE setmaxnreg target; the
        # direction is inferred from the pinned entry allocation (65536/384 ->
        # 168 at launch). tirx-lite checks the exact partition of 0..11, contiguity,
        # regs 8-aligned in [24,256], budget <= 65536, and setmaxnreg
        # warpgroup-uniformity. orig satisfies every one, checked nowhere.

        sp = txl.specialize()
        cg0 = sp.role("cg0", warps=[0, 1, 2, 3], regs=224)  # UT + inverse
        cg1 = sp.role("cg1", warps=[4, 5, 6, 7], regs=256)  # state keeper
        mma0 = sp.role("mma0", warps=[8], regs=24)  # KK/QK issuer
        tma = sp.role("tma", warps=[9], regs=24)  # Q/K/V loader
        mma1 = sp.role("mma1", warps=[10], regs=24)  # state-path issuer
        aux = sp.role("aux", warps=[11], regs=24)  # gate/beta + O store
        # ---------------- pipes — orig:L126-143 ----------------------------
        # IN-TREE lang.Pipeline / MBarrier, used raw. The ctor builds and inits
        # the full/empty pair (leader = CTA thread 0); the kind tags pick
        # TMABar/TCGen05Bar/MBarrier; init_full/init_empty are orig
        # PIPELINE_SPECS' last two columns, unchanged. Declaration order
        # reproduces orig's barrier byte layout (offsets 0..560).
        smem = txl.smem_pool()
        p_k_full = txl.TMABar(smem, 4)
        p_k_full.init(1)
        p_k_empty = txl.TCGen05Bar(smem, 4)
        p_k_empty.init(2)
        p_k = SimpleNamespace(stages=4, full=p_k_full, empty=p_k_empty)
        #   init_empty=2: mma0 AND mma1 each commit every K stage
        p_q_full = txl.TMABar(smem, 2)
        p_q_full.init(1)
        p_q_empty = txl.TCGen05Bar(smem, 2)
        p_q_empty.init(2)
        p_q = SimpleNamespace(stages=2, full=p_q_full, empty=p_q_empty)
        p_v_full = txl.TMABar(smem, 3)
        p_v_full.init(1)
        p_v_empty = txl.MBarrier(smem, 3)
        p_v_empty.init(4)
        p_v = SimpleNamespace(stages=3, full=p_v_full, empty=p_v_empty)
        #   init_empty=4: lane 0 of each cg1 warp releases
        p_gate_full = txl.MBarrier(smem, 5)
        p_gate_full.init(32)
        p_gate_empty = txl.MBarrier(smem, 5)
        p_gate_empty.init(256)
        p_gate = SimpleNamespace(stages=5, full=p_gate_full, empty=p_gate_empty)
        #   32 aux lanes produce; 128 cg0 + 128 cg1 threads release
        p_beta_full = txl.MBarrier(smem, 5)
        p_beta_full.init(32)
        p_beta_empty = txl.MBarrier(smem, 5)
        p_beta_empty.init(128)
        p_beta = SimpleNamespace(stages=5, full=p_beta_full, empty=p_beta_empty)
        #   full side arrives via cp.async.mbarrier.arrive.noinc (32 lanes)
        p_qs_full = txl.TCGen05Bar(smem, 1)
        p_qs_full.init(1)
        p_qs_empty = txl.MBarrier(smem, 1)
        p_qs_empty.init(128)
        p_qs = SimpleNamespace(stages=1, full=p_qs_full, empty=p_qs_empty)
        p_kv_full = txl.TCGen05Bar(smem, 1)
        p_kv_full.init(1)
        p_kv_empty = txl.MBarrier(smem, 1)
        p_kv_empty.init(128)
        p_kv = SimpleNamespace(stages=1, full=p_kv_full, empty=p_kv_empty)
        #   state acc: TWO producers alternate in time (cg1 initial-state store
        #   vs mma1 state MMA), so init_full stays 1 — the skipping producer
        #   just advances its PipelineState past foreign rounds
        p_cg0_full = txl.TCGen05Bar(smem, 2)
        p_cg0_full.init(1)
        p_cg0_empty = txl.MBarrier(smem, 2)
        p_cg0_empty.init(128)
        p_cg0 = SimpleNamespace(stages=2, full=p_cg0_full, empty=p_cg0_empty)
        p_cg1_full = txl.TCGen05Bar(smem, 1)
        p_cg1_full.init(1)
        p_cg1_empty = txl.MBarrier(smem, 1)
        p_cg1_empty.init(128)
        p_cg1 = SimpleNamespace(stages=1, full=p_cg1_full, empty=p_cg1_empty)
        p_ainv_full = txl.MBarrier(smem, 3)
        p_ainv_full.init(128)
        p_ainv_empty = txl.TCGen05Bar(smem, 3)
        p_ainv_empty.init(1)
        p_ainv = SimpleNamespace(stages=3, full=p_ainv_full, empty=p_ainv_empty)
        p_qk_full = txl.MBarrier(smem, 2)
        p_qk_full.init(128)
        p_qk_empty = txl.TCGen05Bar(smem, 2)
        p_qk_empty.init(1)
        p_qk = SimpleNamespace(stages=2, full=p_qk_full, empty=p_qk_empty)
        p_sinp_full = txl.MBarrier(smem, 1)
        p_sinp_full.init(128)
        p_sinp_empty = txl.TCGen05Bar(smem, 1)
        p_sinp_empty.init(1)
        p_sinp = SimpleNamespace(stages=1, full=p_sinp_full, empty=p_sinp_empty)
        m_vks = txl.MBarrier(smem, 1)  # bare mbarriers (one-way signals):
        m_nv = txl.MBarrier(smem, 1)  # orig empty barriers 488/504/520
        m_dcy = txl.MBarrier(smem, 1)  # are dead — no recycle side exists
        m_vks.init(128)
        m_nv.init(128)
        m_dcy.init(128)
        p_o_full = txl.MBarrier(smem, 2)
        p_o_full.init(128)
        p_o_empty = txl.MBarrier(smem, 2)
        p_o_empty.init(32)
        p_o = SimpleNamespace(stages=2, full=p_o_full, empty=p_o_empty)

        # ---------------- smem plan — orig:L113-123 ------------------------
        # ONE primitive. Stages are the leading dimension — an ordinary
        # coordinate passed to the operand constructors, no subviews.
        # swizzle=None is the IDENTITY: a plain row-major tirx buffer.
        # swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM is a COMPOSED layout, not a bare xor: the alloc's
        # last two dims are tiled into [8, 128B/elem] atoms and the xor applies
        # INSIDE each atom. All four constructors derive from that layout.
        s_tmem_addr = smem.alloc((1,), "int32", align=4)  # tcgen05.alloc mailbox
        s_q = smem.alloc((2, CHUNK, D_HEAD), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_k = smem.alloc((4, CHUNK, D_HEAD), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_v = smem.alloc((3, D_HEAD, CHUNK), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_ainv = smem.alloc((3, CHUNK, CHUNK), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_qk = smem.alloc((2, CHUNK, CHUNK), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_o = smem.alloc((2, D_HEAD, CHUNK), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_cumsumlog = smem.alloc((5, CHUNK), "float32", align=4)  # plain tirx buffers
        s_cumprod = smem.alloc((5, CHUNK), "float32", align=4)  # (orig:L121-123)
        s_beta = smem.alloc((5, CHUNK), "float32", align=4)

        launcher = mk.link()
        # Mutable TensorMap images move between an elected lane and the whole
        # TMA warp at the source kernel's existing __syncwarp points.  The
        # contract is metadata-only: give publishes at the next warp_sync and
        # take acquires at the preceding one.
        descriptor_join = mk.link(mk.contracts.WarpSync)
        state_join = mk.link(
            mk.contracts.NamedBarrier,
            count=BAR_STATE_N,
            rendezvous=True,
        )
        boundaries = {}
        tmem_pipelines = {"qs", "kv", "cg0", "cg1", "sinp"}
        for name, pipe in (("k", p_k), ("q", p_q), ("v", p_v),
                           ("gate", p_gate), ("beta", p_beta), ("qs", p_qs),
                           ("kv", p_kv), ("cg0", p_cg0), ("cg1", p_cg1),
                           ("ainv", p_ainv), ("qk", p_qk), ("sinp", p_sinp), ("o", p_o)):
            boundaries[name, "full"] = mk.link(
                mk.contracts.Mbarrier, pipe.full
            )
            boundaries[name, "empty"] = mk.link(
                mk.contracts.Mbarrier, pipe.empty
            )
        b_vks = mk.link(mk.contracts.Mbarrier, m_vks)
        b_nv = mk.link(mk.contracts.Mbarrier, m_nv)
        b_dcy = mk.link(mk.contracts.Mbarrier, m_dcy)
        q_payload = txl.decl_tensor((total_tokens, HQ, D_HEAD), "float16", data=q.data)
        k_payload = txl.decl_tensor((total_tokens, HQ, D_HEAD), "float16", data=k.data)
        v_payload = txl.decl_tensor((total_tokens, HV, D_HEAD), "float16", data=v.data)
        o_payload = txl.decl_tensor((total_tokens, HV, D_HEAD), "float16", data=o.data)
        gate_payload = txl.decl_tensor((total_tokens, HV), "float32", data=gate.data)
        beta_payload = txl.decl_tensor((total_tokens, HV), "float32", data=beta.data)
        initial_payload = txl.decl_tensor(
            (num_sequences, HV, D_HEAD, D_HEAD), "float32", data=initial_state.data
        )
        final_payload = txl.decl_tensor(
            (num_sequences, HV, D_HEAD, D_HEAD), "float32", data=final_state.data
        )

        descriptor_slots = txl.decl_tensor((num_sms, 4, 128), "int8", data=desc_ws.data)
        IRBuilder.name("descriptor_slots", descriptor_slots)

        def tma_input_source(payload, off, hi, head, active=True):
            """The global rows one elected TMA issue reads asynchronously."""
            begin = txl.min(off, hi)
            end = txl.min(off + txl.int64(CHUNK), hi)
            if active is not True:
                end = txl.if_then_else(active, end, begin)
            return R(payload[begin:end, head, :])

        def descriptor_image(tensor_map):
            return txl.decl_tensor(
                (128,),
                "uint8",
                data=txl.reinterpret(txl.address_of(tensor_map), ty=txl.Ptr(txl.uint8)),
            )

        IRBuilder.name("initial_payload", initial_payload)
        IRBuilder.name("final_payload", final_payload)

        def tc(col, width, access=W, row=0, rows=128):
            return access((s_tmem_addr, row, row + rows, col, col + width))

        def tc_rows(col, width, access=R):
            return tuple(tc(col, width, access, 32*w, 32) for w in range(4))

        def cg_fragment(col, width, access=W, rows=32):
            return tc(col, width, access, txl.warp_id_in_role()*32, rows)

        def tc_cg0(slot):
            return tuple(tc(TM_CG0+slot*64,64,W,32*w,16) for w in range(4))

        def vo_fragment(buf, slot, access=W):
            w = txl.warp_id_in_role()
            return access(buf.buf[slot, (w//2)*64:(w//2+1)*64, (w%2)*32:(w%2+1)*32])

        def signal_phase(work, chunk):
            return chunk & 1

        def cached_phase(st, slot):
            # At most one ring wrap separates this cached stage and cursor.
            return st.phase ^ txl.cast(slot >= st.stage, "int32")

        def first_payload(name, slot):
            if name == "k": return (W(s_k[slot]),)
            if name == "q": return (W(s_q[slot]),)
            if name == "v": return (W(s_v[slot]),)
            if name == "gate": return (W(s_cumsumlog[slot]), W(s_cumprod[slot]))
            if name == "beta": return (W(s_beta[slot]),)
            if name == "ainv": return (W(s_ainv[slot]),)
            if name == "qk": return (W(s_qk[slot]),)
            if name == "o": return (W(s_o[slot]),)
            if name == "qs": return (tc(TM_QSTATE, 64),)
            if name == "kv": return (tc(TM_STATE, 128),)
            if name == "cg0": return tc_cg0(slot)
            if name == "cg1": return (tc(TM_CG1, 64),)
            if name == "sinp": return (tc(TM_SINPUT, 64),)
            raise AssertionError(name)

        for name, pipe in (("k", p_k), ("q", p_q), ("v", p_v),
                           ("gate", p_gate), ("beta", p_beta), ("qs", p_qs),
                           ("kv", p_kv), ("cg0", p_cg0), ("cg1", p_cg1),
                           ("ainv", p_ainv), ("qk", p_qk), ("sinp", p_sinp), ("o", p_o)):
            for slot in range(pipe.stages):
                mk.give(boundaries[name, "empty"], slot + pipe.stages,
                    at=(slot, 1), completion="init", owns=first_payload(name, slot))

        # publish the mbarrier.init stores before any use — orig:L1477-1481
        with txl.if_(txl.thread_id() == 0), txl.then_():
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()

        # named barriers — hardcoded id/count, exactly as orig hand-assigns
        def bar_tmem():  # orig id=1, count 320
            txl.ptx.bar.sync(txl.uint32(BAR_TMEM), txl.uint32(BAR_TMEM_N))

        def bar_inv():  # orig id=2, count 128
            txl.ptx.bar.sync(txl.uint32(BAR_INV), txl.uint32(BAR_INV_N))

        def bar_state():  # orig id=4, count 128
            txl.ptx.bar.sync(txl.uint32(BAR_STATE), txl.uint32(BAR_STATE_N))

        # ---------------- mutable TMA descriptors — orig:L1469-1474 --------
        # A mutable descriptor is a raw pointer to a CTA-private 128B slot in
        # the global workspace; every tensormap op below is bare PTX on it.
        desc_base = txl.cast(txl.cta_id(), "int64") * txl.int64(512)
        d_q = desc_ws.ptr_to([desc_base])
        d_k = desc_ws.ptr_to([desc_base + txl.int64(128)])
        d_v = desc_ws.ptr_to([desc_base + txl.int64(256)])
        d_o = desc_ws.ptr_to([desc_base + txl.int64(384)])

        # ---------------- shared user closures -----------------------------
        # (the tcgen05 disable-output-lane masks are txl.idioms.mma_chain's
        # default — four zero u32s, i.e. no lane disabled)

        def elect():
            return txl.cuda.elect_sync()

        def elect_local():
            """One elected lane, materialized into a local.

            txl.idioms.mma_chain takes `pred` rather than electing internally (G3:
            a warp-collective emitted inside the helper would land wherever the
            helper is called, including inside a guard). One of these per chain
            reproduces the frozen kernel's leader for every phase of that chain.
            """
            e = txl.local_scalar("uint32")
            txl.assign(e, txl.cuda.elect_sync())
            return e

        def mma_desc(view, *, transpose=False):
            addr = txl.cuda.cvta_generic_to_shared(view.ptr_to(0, 0))
            desc_lo = txl.cast((addr >> 4) & txl.uint32(0x3FFF), "uint64")
            if transpose:
                return txl.uint64(0x4000404002000000) | (desc_lo + txl.uint64(0x02000000))
            return txl.uint64(0x4000404000010000) | desc_lo

        def mma0_chain(d, a, b, pred):
            """The frozen MMA0 chain: one descriptor pair, eight runtime phases."""
            a_desc = mma_desc(a)
            b_desc = a_desc if a is b else mma_desc(b)
            with txl.serial(8) as kp:
                phase_off = txl.cast((kp & 3) * 2 + (kp >> 2) * 512, "uint64")
                txl.ptx[MMA_SS](
                    txl.cast(d, "uint32"),
                    a_desc + phase_off,
                    b_desc + phase_off,
                    txl.uint32(ID_KK),
                    txl.uint32(0),
                    txl.uint32(0),
                    txl.uint32(0),
                    txl.uint32(0),
                    txl.ptx.pred(txl.cast(kp != 0, "uint32")),
                    pred=pred,
                )

        def mma1_chain(d, a, b, *, phases, transpose_b, accumulate, pred):
            """The frozen MMA1 chain, kept rolled in the emitted CUDA."""
            b_desc = mma_desc(b, transpose=transpose_b)
            with txl.serial(phases) as kp:
                phase_off = (
                    txl.cast(kp * 128, "uint64")
                    if transpose_b
                    else txl.cast((kp & 3) * 2 + (kp >> 2) * 512, "uint64")
                )
                enable_input_d = txl.uint32(1) if accumulate else txl.cast(kp != 0, "uint32")
                txl.ptx[MMA_SS](
                    txl.cast(d, "uint32"),
                    txl.cast(a + kp * 8, "uint32"),
                    b_desc + phase_off,
                    txl.uint32(ID_KV if transpose_b else ID_TS),
                    txl.uint32(0),
                    txl.uint32(0),
                    txl.uint32(0),
                    txl.uint32(0),
                    txl.ptx.pred(enable_input_d),
                    pred=pred,
                )

        def elected():
            return txl.cuda.elect_sync() != txl.uint32(0)

        def work_coords(work):  # orig:L1509-1524
            work_u32 = txl.cast(work, "uint32")
            remain = udiv_const(work_u32, HV)
            head = txl.cast(work_u32 - remain * txl.uint32(HV), "int32")
            # The valid-work guard proves remain < num_sequences, so the frozen
            # fast-divmod remainder has its quotient known zero.
            batch = txl.cast(remain, "int32")
            bounds = txl.alloc_local([2], "int32")
            # Keep these scalar: an odd batch index is only four-byte aligned.
            txl.ptx.ld.global_.s32(bounds[0], cu_seqlens.ptr_to([batch]))
            txl.ptx.ld.global_.s32(bounds[1], cu_seqlens.ptr_to([batch + 1]))
            lo = txl.cast(bounds[0], "int64")
            hi = txl.cast(bounds[1], "int64")
            return batch, head, lo, hi, txl.cast(hi - lo, "int32")

        if HQ == HV:

            def head_split(head):  # orig:L2436-2440
                return head, txl.int32(0)

        else:

            def head_split(head):
                qk_head = txl.cast(udiv_const(txl.cast(head, "uint32"), SUBHEADS), "int32")
                return qk_head, head - qk_head * SUBHEADS

        # Register-level spellings this kernel uses. These are NOT library
        # material: each is one instruction, or one instruction shape used at a
        # single site, so the knowledge lives in the comment beside it rather
        # than in an API. (Structure earns an API; spelling does not — the
        # multi-instruction shapes that DID earn one are txl.idioms.mma_chain,
        # warp_scan_add and cast_f16x2_to_f32x2.)
        #
        # Provenance of the one that moved out: the f16x2 widening is
        # orig:L499-508. orig spells it as pure expressions (mask/shift ->
        # reinterpret -> widen); txl.idioms.cast_f16x2_to_f32x2 spells the
        # instructions (mov.b32 {lo,hi} + 2x cvt.f32.f16) and compiles to
        # byte-identical SASS -- see idioms_NOTES.md.

        def f2(a, b):
            """The packed f32x2 operand {a, b} — one 64-bit value."""
            return txl.cuda.make_float2(a, b)

        def pack_f16x2(dst, a, b):
            # PTX's two-source packed conversion puts its SECOND operand in the
            # low half (CUDA's float2->half2 helper emits the same b,a order).
            txl.ptx.cvt.rn.f16x2.f32(dst, b, a)

        def scale_pair(vals, i, *factors):
            """vals[2i:2i+2] *= factors, as a chain of packed f32x2 multiplies.

            mul.rn.f32x2 takes ONE 64-bit destination and two 64-bit sources —
            not a two-element float window, which is the natural-looking and
            wrong spelling (gdn_port_NOTES.md §3.2). The packed value stays in
            one uint64 across the whole chain and is unpacked once at the end
            (orig:L1615-1628): unpacking between multiplies hands the CUDA
            bridge two float2 rebuilds per step that it does not always fold
            away. Each factor is itself 64-bit — f2(...) or a uint64 loaded
            straight out of smem (orig:L1691).
            """
            t = txl.local_scalar("uint64")
            txl.ptx.mul.rn.f32x2(t, f2(vals[2 * i], vals[2 * i + 1]), factors[0])
            for factor2 in factors[1:]:
                txl.ptx.mul.rn.f32x2(t, t, factor2)
            txl.assign(vals[2 * i], txl.cuda.float2_x(t))
            txl.assign(vals[2 * i + 1], txl.cuda.float2_y(t))

        def neg_pack(dst_word, a, b):  # orig:L486-497
            # One sub.rn.f32x2 (from +0) + one cvt.rn.f16x2.f32. DPS keeps the
            # CUDA bridge from duplicating the expression (orig's own comment):
            # the value-returning form emits two standalone PTX subs.
            neg = txl.local_scalar("uint64")
            txl.ptx.sub.rn.f32x2(neg, f2(txl.float32(0.0), txl.float32(0.0)), f2(a, b))
            pack_f16x2(dst_word, txl.cuda.float2_x(neg), txl.cuda.float2_y(neg))

        def udiv_const(value, divisor):
            """value // divisor for a NONNEGATIVE value and a constant divisor.

            orig:_udiv_u32_const hand-rolled the magic multiply
            ((n * 0xAAAAAAAB) >> 33 for /3, >> 37 for /48). Measured: that is
            pessimal. ptxas already emits the magic multiply for the spelled
            division — IMAD.HI.U32 + SHF.R.U32.HI, two instructions, where the
            hand-written 64-bit form takes five. What the frozen kernel was
            right about is the CAST: signed n/3 costs 4 instructions and n%3
            costs 6, the extras being sign correction. See idioms_NOTES.md §2.
            """
            return txl.cast(value, "uint32") // txl.uint32(divisor)

        def replace_desc(dsc, addr, dim1, dim2, dim3, s0, s1, s2):
            # Frozen TensorMapManager field order — orig:L380-393.
            R = "tensormap_replace.tile"
            # .b64 wants a 64-bit *value*: the tensor base address, not a
            # pointer expression.
            txl.ptx[f"{R}.global_address.global.b1024.b64"](dsc, txl.reinterpret(addr, ty="uint64"))
            txl.ptx[f"{R}.global_dim.global.b1024.b32"](dsc, 0, txl.uint32(128))
            txl.ptx[f"{R}.global_dim.global.b1024.b32"](dsc, 1, txl.cast(dim1, "uint32"))
            txl.ptx[f"{R}.global_stride.global.b1024.b64"](dsc, 0, txl.cast(s0, "uint64"))
            txl.ptx[f"{R}.global_dim.global.b1024.b32"](dsc, 2, txl.cast(dim2, "uint32"))
            txl.ptx[f"{R}.global_stride.global.b1024.b64"](dsc, 1, txl.cast(s1, "uint64"))
            txl.ptx[f"{R}.global_dim.global.b1024.b32"](dsc, 3, txl.cast(dim3, "uint32"))
            txl.ptx[f"{R}.global_stride.global.b1024.b64"](dsc, 2, txl.cast(s2, "uint64"))
            txl.ptx[f"{R}.global_dim.global.b1024.b32"](dsc, 4, txl.uint32(1))
            txl.ptx[f"{R}.global_stride.global.b1024.b64"](dsc, 3, txl.uint64(0))

        def replace_vo_desc(dsc, buf, hi):  # V/O share geometry
            if HQ == HV:
                replace_desc(dsc, buf, hi, HV, 1, 2 * D_HEAD * HV, 2 * D_HEAD, 0)
            else:
                replace_desc(
                    dsc, buf, hi, SUBHEADS, HQ, 2 * D_HEAD * HV, 2 * D_HEAD, 2 * D_HEAD * SUBHEADS
                )

        def copy_desc(dsc, m):  # 128B = 2x v4.u64 round trips — orig:L338-347
            tmp = txl.alloc_local([4], "uint64")
            src = txl.reinterpret(txl.address_of(m), ty="uint64")
            dst = txl.reinterpret(dsc, ty="uint64")
            for half in range(2):
                off = txl.uint64(half * 32)
                txl.ptx.ld.global_.v4.b64(
                    tmp[0], tmp[1], tmp[2], tmp[3], txl.reinterpret(src + off, ty="handle")
                )
                txl.ptx.st.global_.v4.b64(
                    txl.reinterpret(dst + off, ty="handle"), tmp[0], tmp[1], tmp[2], tmp[3]
                )

        def tmem_preamble():  # mailbox reload — orig:L1494-1496
            bar_tmem()
            tm = txl.alloc_local([1], "int32")
            txl.ptx.ld.volatile.shared.s32(tm[0], txl.address_of(s_tmem_addr[0]))
            return tm

        def tmem_at(tm, col, row_bits=0):
            return txl.cast(tm[0] + col + row_bits, "uint32")

        def drain(pipe, st):  # producer tail: acquire all stages before exit
            for _ in range(pipe.stages):
                pipe.empty.wait(st.stage, st.phase)
                st.advance()

        # ==================================================================
        # CG0: gate/beta -> decay transfer, KK -> (I - tril(beta*T*KK))^-1,
        #      QK epilogue.                              orig:L1491-1787
        # ==================================================================
        with cg0:
            # ring states: (depth, initial phase) — consumer full-wait starts
            # 0, producer empty-wait starts 1.
            st_gate = txl.PipelineState(5, phase=0)  # consumer, p_gate
            st_beta = txl.PipelineState(5, phase=0)  # consumer, p_beta
            st_acc = txl.PipelineState(2, phase=0)  # consumer, p_cg0
            st_ainv = txl.PipelineState(3, phase=1)  # producer, p_ainv
            st_qk = txl.PipelineState(2, phase=1)  # producer, p_qk
            tmem = tmem_preamble()

            tid0 = txl.tid_in_role()
            lane = txl.lane_id()
            # Per-thread coordinate algebra of the CG0 fragment: USER code,
            # logical coords only — the tile applies atom tiling + the
            # intra-atom xor.                            orig:L1530-1533
            row0 = txl.local_scalar("int32", init=((tid0 >> 1) & 48) | (tid0 & 15))
            cb0 = txl.local_scalar("int32", init=tid0 & 16)
            # tmem row field: (thread << 16) & 0x600000 == warp_in_role * 32
            rowbits0 = txl.local_scalar("int32", init=(tid0 << 16) & 0x600000)

            def cg0_acc_ld(frag, stage):  # orig:L541-552
                # Ld16x32bx2/Repetition16 is two native x16 loads; `16` is
                # immHalfSplitoff (ISA 9.7.17.8.3, "taddr+immHalfSplitoff").
                addr = tmem_at(tmem, TM_CG0 + stage * 64, rowbits0)
                txl.ptx[TC_LD_CG0](*(frag[i] for i in range(16)), addr, 16)
                txl.ptx[TC_LD_CG0](*(frag[16 + i] for i in range(16)), addr + txl.uint32(32), 16)

            def cg0_store_frag(view, vals):  # orig:L555-568
                words = txl.alloc_local([16], "uint32")
                for p in range(16):
                    pack_f16x2(words[p], vals[2 * p], vals[2 * p + 1])
                for j, dc in enumerate((0, 8, 32, 40)):
                    txl.ptx["st.shared.v4.b32"](
                        view.ptr_to(row0, cb0 + dc),
                        words[4 * j],
                        words[4 * j + 1],
                        words[4 * j + 2],
                        words[4 * j + 3],
                    )

            def cg0_load_frag(view, vals):  # orig:L571-591
                words = txl.alloc_local([16], "uint32")
                for j, dc in enumerate((0, 8, 32, 40)):
                    txl.ptx["ld.shared.v4.b32"](
                        words[4 * j],
                        words[4 * j + 1],
                        words[4 * j + 2],
                        words[4 * j + 3],
                        view.ptr_to(row0, cb0 + dc),
                    )
                for p in range(16):
                    txl.idioms.cast_f16x2_to_f32x2(vals, p, words[p])

            # --- hierarchical 64x64 unit-lower-triangular inverse ---------
            # Register/warp choreography is irreducible; tirx-lite only removes the
            # hand-xor'd smem addresses (logical coords go through the
            # swizzled tile).                            orig:L595-759
            def invert_diag_8x8(av, block8):  # orig:L595-624
                r = block8 + (lane & 7)
                words = txl.alloc_local([4], "uint32")
                txl.ptx["ld.shared.v4.b32"](
                    words[0], words[1], words[2], words[3], av.ptr_to(r, block8)
                )
                row = [txl.local_scalar("float32") for _ in range(8)]
                for p in range(4):
                    txl.idioms.cast_f16x2_to_f32x2(row, p, words[p])
                for i in range(8):
                    with txl.if_((lane & 7) == i), txl.then_():
                        txl.assign(row[i], txl.float32(1.0))
                rs = txl.local_scalar("float32")
                pv = txl.local_scalar("uint32")
                for src in range(7):
                    # CuTe emits exact neg.f32 here; neg.ftz.f32 cannot be
                    # folded into its select/conversion consumers by ptxas.
                    txl.ptx.neg.f32(rs, row[src])
                    for i in range(7):
                        if i < src:  # Python-const compare
                            # The DPS destination pins this warp collective
                            # here, before the guard. A lazy value-returning
                            # intrinsic has no statement to sit on in a traced
                            # body and would be emitted at its USE site --
                            # inside `(lane & 7) > src`, where the excluded
                            # lanes never reach the shuffle and the whole CTA
                            # deadlocks.  Width 8 maps to segmask/clamp
                            # ``((32 - 8) << 8) | 0x1f`` == 0x181f.
                            txl.ptx.shfl_sync.idx.b32(
                                pv,
                                txl.reinterpret(row[i], ty="uint32"),
                                txl.uint32(src),
                                txl.uint32(0x181F),
                                txl.uint32(0xFFFFFFFF),
                            )
                            with txl.if_((lane & 7) > src), txl.then_():
                                txl.assign(row[i], row[i] + rs * txl.reinterpret(pv, ty="float32"))
                    with txl.if_((lane & 7) > src), txl.then_():
                        txl.assign(row[src], rs)
                for p in range(4):
                    pack_f16x2(words[p], row[2 * p], row[2 * p + 1])
                txl.ptx["st.shared.v4.b32"](
                    av.ptr_to(r, block8), words[0], words[1], words[2], words[3]
                )

            def ldm_x4(insn, dst, av, base_row, base_col):
                # orig:L658-673 — the .trans modifier changes each matrix's
                # load semantics, not the lane-group-to-matrix address map.
                lm = lane >> 3
                row = base_row + (lane & 7) + (lm & 1) * 8
                col = base_col + (lm >> 1) * 8
                txl.ptx[insn](dst[0], dst[1], dst[2], dst[3], av.ptr_to(row, col))

            def stm_x4(src, av, base_row, base_col):  # orig:L676-684
                lm = lane >> 3
                row = base_row + (lane & 7) + (lm & 1) * 8
                col = base_col + (lm >> 1) * 8
                txl.ptx[STM_X4](av.ptr_to(row, col), src[0], src[1], src[2], src[3])

            def mma_k8_zero(acc, a, b):
                txl.ptx[MMA_K8](
                    acc[0],
                    acc[1],
                    acc[2],
                    acc[3],
                    a[0],
                    a[1],
                    b[0],
                    txl.float32(0.0),
                    txl.float32(0.0),
                    txl.float32(0.0),
                    txl.float32(0.0),
                )

            def mma_k16(acc, a, b, acc_off, b_off, accumulate):
                c = [acc[acc_off + i] for i in range(4)] if accumulate else [txl.float32(0.0)] * 4
                txl.ptx[MMA_K16](
                    *(acc[acc_off + i] for i in range(4)),
                    a[0],
                    a[1],
                    a[2],
                    a[3],
                    b[b_off],
                    b[b_off + 1],
                    *c,
                )

            def inverse_8_to_16(av, b16):  # orig:L627-655
                a = txl.alloc_local([2], "uint32")
                b = txl.alloc_local([1], "uint32")
                acc = txl.alloc_local([4], "float32")
                dm = txl.local_scalar("uint32")
                cm = txl.local_scalar("uint32")
                txl.ptx[LDM_X1](dm, av.ptr_to(b16 + 8 + (lane & 7), b16 + 8))
                txl.ptx[LDM_X1T](cm, av.ptr_to(b16 + 8 + (lane & 7), b16))
                txl.assign(a[0], dm)
                txl.assign(a[1], dm)
                txl.assign(b[0], cm)
                mma_k8_zero(acc, a, b)
                neg_pack(a[0], acc[0], acc[1])
                neg_pack(a[1], acc[2], acc[3])
                txl.ptx[LDM_X1T](b[0], av.ptr_to(b16 + (lane & 7), b16))
                mma_k8_zero(acc, a, b)
                pack_f16x2(dm, acc[0], acc[1])
                txl.ptx[STM_X1](av.ptr_to(b16 + 8 + (lane & 7), b16), dm)

            def inverse_16_to_32(av, b32):  # orig:L687-705
                a = txl.alloc_local([4], "uint32")
                b = txl.alloc_local([4], "uint32")
                acc = txl.alloc_local([8], "float32")
                out = txl.alloc_local([4], "uint32")
                ldm_x4(LDM_X4, a, av, b32 + 16, b32 + 16)
                ldm_x4(LDM_X4T, b, av, b32 + 16, b32)
                mma_k16(acc, a, b, 0, 0, False)
                mma_k16(acc, a, b, 4, 2, False)
                for p in range(4):
                    neg_pack(a[p], acc[2 * p], acc[2 * p + 1])
                ldm_x4(LDM_X4T, b, av, b32, b32)
                mma_k16(acc, a, b, 0, 0, False)
                mma_k16(acc, a, b, 4, 2, False)
                for p in range(4):
                    pack_f16x2(out[p], acc[2 * p], acc[2 * p + 1])
                stm_x4(out, av, b32 + 16, b32)

            def inverse_32_to_64(av, half_warp):  # orig:L708-759
                rb = 32 + half_warp * 16
                a0 = txl.alloc_local([4], "uint32")
                a1 = txl.alloc_local([4], "uint32")
                b00 = txl.alloc_local([4], "uint32")
                b01 = txl.alloc_local([4], "uint32")
                b10 = txl.alloc_local([4], "uint32")
                b11 = txl.alloc_local([4], "uint32")
                acc = txl.alloc_local([16], "float32")
                pa = txl.alloc_local([8], "uint32")
                o0 = txl.alloc_local([4], "uint32")
                o1 = txl.alloc_local([4], "uint32")
                ldm_x4(LDM_X4, a0, av, rb, 32)
                ldm_x4(LDM_X4, a1, av, rb, 48)
                ldm_x4(LDM_X4T, b00, av, 32, 0)
                ldm_x4(LDM_X4T, b01, av, 32, 16)
                ldm_x4(LDM_X4T, b10, av, 48, 0)
                ldm_x4(LDM_X4T, b11, av, 48, 16)
                mma_k16(acc, a0, b00, 0, 0, False)
                mma_k16(acc, a0, b00, 4, 2, False)
                mma_k16(acc, a0, b01, 8, 0, False)
                mma_k16(acc, a0, b01, 12, 2, False)
                mma_k16(acc, a1, b10, 0, 0, True)
                mma_k16(acc, a1, b10, 4, 2, True)
                mma_k16(acc, a1, b11, 8, 0, True)
                mma_k16(acc, a1, b11, 12, 2, True)
                for p in range(8):
                    neg_pack(pa[p], acc[2 * p], acc[2 * p + 1])
                ldm_x4(LDM_X4T, b00, av, 0, 0)
                ldm_x4(LDM_X4T, b01, av, 0, 16)
                ldm_x4(LDM_X4T, b10, av, 16, 0)
                ldm_x4(LDM_X4T, b11, av, 16, 16)
                for i in range(4):
                    txl.assign(a0[i], pa[i])
                    txl.assign(a1[i], pa[4 + i])
                mma_k16(acc, a0, b00, 0, 0, False)
                mma_k16(acc, a0, b00, 4, 2, False)
                mma_k16(acc, a0, b01, 8, 0, False)
                mma_k16(acc, a0, b01, 12, 2, False)
                mma_k16(acc, a1, b10, 0, 0, True)
                mma_k16(acc, a1, b10, 4, 2, True)
                mma_k16(acc, a1, b11, 8, 0, True)
                mma_k16(acc, a1, b11, 12, 2, True)
                for p in range(4):
                    pack_f16x2(o0[p], acc[2 * p], acc[2 * p + 1])
                    pack_f16x2(o1[p], acc[8 + 2 * p], acc[8 + 2 * p + 1])
                bar_inv()
                stm_x4(o0, av, rb, 0)
                stm_x4(o1, av, rb, 16)

            lw = txl.warp_id_in_role()  # 0..3
            work = txl.alloc_local([1], "int32")
            txl.assign(work[0], txl.cta_id())
            with txl.while_(work[0] < total_work):
                batch, head, lo, hi, seqlen = work_coords(work[0])
                qk_head, _ = head_split(head)
                with txl.serial(txl.ceildiv(seqlen, PAIR_TOKENS)) as _pair:
                    with mk.task("decay_transfer_pair", work[0]*txl.int64(total_tokens+1)+_pair):
                        # decay transfer for both chunks: hold TWO gate stages —
                        # copy each stage, then advance.          orig:L1537-1580
                        g2 = txl.alloc_local([2], "int32")
                        for j in range(2):
                            txl.assign(g2[j], st_gate.stage)
                            mk.take(boundaries["gate", "full"], g2[j]+5*(st_gate.phase), at=(g2[j], st_gate.phase), owns=R(s_cumsumlog[g2[j]]))
                            st_gate.advance()
                        transfer = [txl.alloc_local([32], "float32") for _ in range(2)]
                        rlog = txl.alloc_local([2], "float32")
                        for j in range(2):
                            txl.ptx.ld.shared.f32(rlog[j], txl.address_of(s_cumsumlog[g2[j], row0]))
                        clog = txl.alloc_local([2], "float32")
                        for i in range(32):
                            col = cb0 + i + (16 if i >= 16 else 0)  # orig:L1558
                            for j in range(2):
                                txl.assign(transfer[j][i], txl.float32(0.0))
                            # The frozen source guards the LDS + MUFU behind the
                            # Select's short-circuit; ex2's DPS shape would
                            # otherwise hoist both out unconditionally, so keep
                            # them under the same guard.        orig:L1560-1576
                            with txl.if_(row0 >= col), txl.then_():
                                for j in range(2):
                                    txl.ptx.ld.shared.f32(clog[j], txl.address_of(s_cumsumlog[g2[j], col]))
                                for j in range(2):
                                    txl.ptx.ex2.approx.ftz.f32(transfer[j][i], rlog[j] - clog[j])
                        for j in range(2):
                            mk.give(boundaries["gate", "empty"], g2[j]+5*(cached_phase(st_gate, g2[j])), at=(g2[j], cached_phase(st_gate, g2[j])), owns=R(s_cumsumlog[g2[j]]), completion="thread")  # release

                    with mk.task("inverse_pair", work[0]*txl.int64(total_tokens+1)+_pair):
                        b2s = txl.alloc_local([2], "int32")  # orig:L1582-1595
                        for j in range(2):
                            txl.assign(b2s[j], st_beta.stage)
                            beta_off = lo + txl.cast((_pair * 2 + j) * CHUNK, "int64")
                            beta_sources = tuple(
                                R(
                                    beta_payload[
                                        txl.min(beta_off + txl.cast(lane + 32 * i, "int64"), hi):
                                        txl.if_then_else(
                                            lw == 0,
                                            txl.min(
                                                beta_off + txl.cast(lane + 32 * i + 1, "int64"),
                                                hi,
                                            ),
                                            txl.min(
                                                beta_off + txl.cast(lane + 32 * i, "int64"),
                                                hi,
                                            ),
                                        ),
                                        head,
                                    ]
                                )
                                for i in range(2)
                            )
                            mk.take(
                                boundaries["beta", "full"],
                                b2s[j]+5*(st_beta.phase),
                                at=(b2s[j], st_beta.phase),
                                owns=(R(s_beta[b2s[j]]),) + beta_sources,
                            )
                            mk.give(launcher, _pair*2+j, owns=beta_sources)
                            st_beta.advance()
                        brow = txl.alloc_local([2], "float32")
                        for j in range(2):
                            txl.ptx.ld.shared.f32(brow[j], txl.address_of(s_beta[b2s[j], row0]))

                        # KK_j -> beta*T*KK -> s_ainv stage_j     orig:L1597-1661
                        a2 = txl.alloc_local([2], "int32")  # held p_ainv stages
                        kk = txl.alloc_local([32], "float32")
                        for j in range(2):
                            txl.assign(a2[j], st_ainv.stage)
                            mk.take(boundaries["ainv", "empty"], a2[j]+3*(st_ainv.phase), at=(a2[j], st_ainv.phase), owns=W(s_ainv[a2[j]]))  # acquire
                            st_ainv.advance()
                            mk.take(boundaries["cg0", "full"], st_acc.stage+2*(st_acc.phase), at=(st_acc.stage, st_acc.phase), owns=cg_fragment(TM_CG0+st_acc.stage*64,64,rows=16))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            cg0_acc_ld(kk, st_acc.stage)
                            for p in range(16):  # orig:L1613-1628
                                scale_pair(
                                    kk,
                                    p,
                                    f2(transfer[j][2 * p], transfer[j][2 * p + 1]),
                                    f2(brow[j], brow[j]),
                                )
                            # Finish each true reader before its original empty publication.
                            txl.ptx[WAIT_LD]()
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            mk.give(boundaries["cg0", "empty"], st_acc.stage+2*(st_acc.phase), at=(st_acc.stage, st_acc.phase), owns=cg_fragment(TM_CG0+st_acc.stage*64,64,rows=16), completion="thread")  # release
                            st_acc.advance()
                            cg0_store_frag(s_ainv[a2[j]], kk)

                        # hierarchical inverse on both stages      orig:L1663-1680
                        my = txl.local_scalar("int32", init=a2[0])
                        with txl.if_((lw >> 1) == 1), txl.then_():
                            txl.assign(my, a2[1])
                        bar_inv()
                        # a2[j] / my[0] are int LOCALS, not PipelineState vars: a
                        # view captures the stage EXPRESSION, so a view of
                        # st_ainv.stage would rebind under the advance() above.
                        # Copying the stage out first is what makes these views
                        # safe to build here.
                        invert_diag_8x8(s_ainv[my], (((lw & 1) * 32 + lane) >> 3) * 8)
                        bar_inv()
                        inverse_8_to_16(s_ainv[a2[0]], lw * 16)
                        inverse_8_to_16(s_ainv[a2[1]], lw * 16)
                        bar_inv()
                        inverse_16_to_32(s_ainv[my], (lw & 1) * 32)
                        bar_inv()
                        inverse_32_to_64(s_ainv[my], lw & 1)
                        bar_inv()

                        # publish Ainv_j * beta_col, release beta  orig:L1682-1737
                        inv = txl.alloc_local([32], "float32")
                        bcol = txl.local_scalar("uint64")
                        for j in range(2):
                            cg0_load_frag(s_ainv[a2[j]], inv)
                            for p in range(16):
                                c = cb0 + p * 2 + (16 if p >= 8 else 0)  # orig:L1687
                                txl.ptx.ld.shared.u64(bcol, txl.address_of(s_beta[b2s[j], c]))
                                scale_pair(inv, p, bcol)
                            cg0_store_frag(s_ainv[a2[j]], inv)
                            txl.ptx[FENCE_ASYNC]()
                            mk.give(boundaries["ainv", "full"], a2[j]+3*((cached_phase(st_ainv,a2[j])^1)), at=(a2[j], (cached_phase(st_ainv,a2[j])^1)), owns=W(s_ainv[a2[j]]), completion="thread")  # commit
                            mk.give(boundaries["beta", "empty"], b2s[j]+5*(cached_phase(st_beta,b2s[j])), at=(b2s[j], cached_phase(st_beta,b2s[j])), owns=R(s_beta[b2s[j]]), completion="thread")  # release beta

                    # QK epilogue: acc * transfer_j * scale    orig:L1740-1782
                    with mk.task("masked_qk_pair", work[0]*txl.int64(total_tokens+1)+_pair):
                        q2 = txl.alloc_local([2], "int32")
                        for j in range(2):
                            txl.assign(q2[j], st_qk.stage)
                            mk.take(boundaries["qk", "empty"], q2[j]+2*st_qk.phase, at=(q2[j], st_qk.phase), owns=W(s_qk[q2[j]]))  # acquire
                            st_qk.advance()
                            mk.take(boundaries["cg0", "full"], st_acc.stage+2*(st_acc.phase), at=(st_acc.stage, st_acc.phase), owns=cg_fragment(TM_CG0+st_acc.stage*64,64,rows=16))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            cg0_acc_ld(kk, st_acc.stage)
                            for p in range(16):
                                scale_pair(
                                    kk,
                                    p,
                                    f2(transfer[j][2 * p], transfer[j][2 * p + 1]),
                                    f2(scale, scale),
                                )
                            cg0_store_frag(s_qk[q2[j]], kk)
                            txl.ptx[FENCE_ASYNC]()
                            txl.ptx[WAIT_LD]()
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            mk.give(boundaries["cg0", "empty"], st_acc.stage+2*(st_acc.phase), at=(st_acc.stage, st_acc.phase), owns=cg_fragment(TM_CG0+st_acc.stage*64,64,rows=16), completion="thread")  # release acc
                            st_acc.advance()
                            mk.give(boundaries["qk", "full"], q2[j]+2*(cached_phase(st_qk,q2[j]) ^ 1), at=(q2[j], (cached_phase(st_qk,q2[j]) ^ 1)), owns=W(s_qk[q2[j]]), completion="thread")  # commit
                txl.assign(work[0], work[0] + grid_x)
            drain(p_ainv, st_ainv)  # orig:L1784-1787
            drain(p_qk, st_qk)

        # ==================================================================
        # CG1: recurrent-state keeper + O epilogue.       orig:L1789-2143
        # ==================================================================
        with cg1:
            st_v = txl.PipelineState(3, phase=0)  # consumer, p_v
            st_g1 = txl.PipelineState(5, phase=0)  # consumer, p_gate
            st_cg1c = txl.PipelineState(1, phase=0)  # consumer, p_cg1
            st_kvc = txl.PipelineState(1, phase=0)  # consumer, p_kv
            st_qsc = txl.PipelineState(1, phase=0)  # consumer, p_qs
            st_kvp = txl.PipelineState(1, phase=1)  # producer, p_kv (ring shared
            #   with mma1's producer state — see the skip advances)
            st_sinp = txl.PipelineState(1, phase=1)  # producer, p_sinp
            st_op = txl.PipelineState(2, phase=1)  # producer, p_o

            # tmem alloc by owner warp 0, result via mailbox — orig:L1792-1795
            with txl.if_(txl.warp_id_in_role() == 0), txl.then_():
                txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                    txl.address_of(s_tmem_addr[0]), txl.uint32(TMEM_COLS)
                )
            tmem = tmem_preamble()

            tid1 = txl.tid_in_role()
            lane1 = txl.lane_id()
            rowbits1 = (tid1 << 16) & 0x600000

            def cg1_acc_ld(fr, col):  # orig:L793-803
                addr = tmem_at(tmem, col, rowbits1)
                txl.ptx[TC_LD_256](*(fr[i] for i in range(32)), addr)
                txl.ptx[TC_LD_256](
                    *(fr[32 + i] for i in range(32)), addr + txl.uint32(tmem_row(16))
                )

            def cg1_acc_st(fr, col):  # orig:L805-815
                addr = tmem_at(tmem, col, rowbits1)
                txl.ptx[TC_ST_256](addr, *(fr[i] for i in range(32)))
                txl.ptx[TC_ST_256](
                    addr + txl.uint32(tmem_row(16)), *(fr[32 + i] for i in range(32))
                )

            def cg1_f16_st_half(col, words, half):  # orig:L817-824
                addr = tmem_at(tmem, col, rowbits1) + txl.uint32(tmem_row(16 * half))
                txl.ptx[TC_ST_128](addr, *(words[half * 16 + i] for i in range(16)))

            def vo_octets(view):
                """The eight x4-trans octets of a V/O fragment — orig:L833-885.

                orig hand-computes a physical byte offset with the 128B swizzle
                xor folded in, plus a sign-dependent +-32 for the second half.
                Audited (see gdn_port_NOTES.md): that byte map is EXACTLY what
                this swizzled tile produces for the logical coordinates below,
                for all 128 x 2 x 4 sites -- the xor and the +-32 are what the
                composed layout re-applies, so neither belongs in user code.
                """
                for half in range(2):
                    for band in range(4):
                        row = (tid1 & 7) | ((tid1 & 16) >> 1) | (tid1 & 64) | (band << 4)
                        col = (tid1 & 40) | (half << 4)
                        yield half * 16 + band * 4, view.ptr_to(row, col)

            def load_v_frag(vw, view):  # orig:L852-867
                for oo, addr in vo_octets(view):
                    txl.ptx[LDM_X4T_V](vw[oo], vw[oo + 1], vw[oo + 2], vw[oo + 3], addr)

            def store_o_frag(words, view):  # orig:L870-885
                for oo, addr in vo_octets(view):
                    txl.ptx[STM_X4T_O](addr, words[oo], words[oo + 1], words[oo + 2], words[oo + 3])

            def state_gidx(batch, head):  # orig:L894-897
                t = txl.cast(tid1 & 127, "int64")
                return (
                    txl.cast(batch, "int64") * txl.int64(HV) + txl.cast(head, "int64")
                ) * txl.int64(D_HEAD * D_HEAD) + t * txl.int64(D_HEAD)

            def load_initial_state(batch, head):  # orig:L888-912
                with mk.task("load_initial_state", work[0]):
                    # acquire the kv ring (empty-wait), fill S, software-arrive the
                    # FULL side (init_full=1: alternates with mma1's tcgen05.commit)
                    mk.take(boundaries["kv", "empty"], st_kvp.stage+1*(st_kvp.phase), at=(st_kvp.stage, st_kvp.phase), owns=cg_fragment(TM_STATE,128))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    mk.take(launcher, work[0], owns=R(initial_payload[batch,head,tid1,:]))
                    base = state_gidx(batch, head)
                    sub = txl.alloc_local([32], "uint32")
                    for s in range(4):
                        for vec in range(8):
                            txl.ptx[LD_G_V4](
                                sub[vec * 4],
                                sub[vec * 4 + 1],
                                sub[vec * 4 + 2],
                                sub[vec * 4 + 3],
                                initial_state.ptr_to([base + s * 32 + vec * 4]),
                            )
                        txl.ptx[TC_ST_32](
                            tmem_at(tmem, TM_STATE + s * 32, rowbits1), *(sub[i] for i in range(32))
                        )
                    txl.ptx[WAIT_ST]()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(
                        state_join,
                        work[0],
                        at=(BAR_STATE,),
                        owns=cg_fragment(TM_STATE,128),
                        completion="thread",
                    )
                    # Each lane returns the row it loaded, after its own loads.
                    mk.give(
                        launcher,
                        work[0],
                        owns=R(initial_payload[batch,head,tid1,:]),
                    )
                # The rendezvous's take: a give and its take belong to different Tiles (records/flashinfer_gdn_prefill_sm100/plan.md).
                with mk.task("join_initial_state", work[0]):
                    joined_state = tuple(
                        tc(
                            TM_STATE,
                            128,
                            W,
                            32 * warp,
                            txl.if_then_else((tid1 & 127) == 0, 32, 0),
                        )
                        for warp in range(4)
                    )
                    mk.take(
                        state_join,
                        work[0],
                        at=(BAR_STATE,),
                        owns=joined_state,
                    )
                    with txl.if_((tid1 & 127) == 0), txl.then_():
                        # p_kv's full side has TWO producers of different KINDS:
                        # mma1 commits it from the matrix engine (TCGen05Bar), cg1
                        # signals it in software here. `full="tcgen05"` names only
                        # the first, so this one is spelled as the instruction it
                        # is — orig:L911-912 (_software_commit).
                        mk.give(boundaries["kv", "full"], st_kvp.stage+1*((st_kvp.phase ^ 1)), at=(st_kvp.stage, (st_kvp.phase ^ 1)), owns=tc_rows(TM_STATE,128,W), completion="thread")  # guarded arrive ...
                    st_kvp.advance()  # ... unguarded advance

            def store_final_state(batch, head):  # orig:L928-949
                with mk.task("store_final_state", work[0]):
                    mk.take(boundaries["kv", "full"], st_kvc.stage+1*(st_kvc.phase), at=(st_kvc.stage, st_kvc.phase), owns=(cg_fragment(TM_STATE,128),cg_fragment(TM_SHARED+32,32)))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    mk.take(launcher, work[0], owns=W(final_payload[batch,head,tid1,:]))
                    base = state_gidx(batch, head)
                    sub = txl.alloc_local([32], "uint32")
                    for s in range(4):
                        txl.ptx[TC_LD_32](
                            *(sub[i] for i in range(32)), tmem_at(tmem, TM_STATE + s * 32, rowbits1)
                        )
                        for vec in range(8):
                            txl.ptx[ST_G_V4](
                                final_state.ptr_to([base + s * 32 + vec * 4]),
                                sub[vec * 4],
                                sub[vec * 4 + 1],
                                sub[vec * 4 + 2],
                                sub[vec * 4 + 3],
                            )
                    txl.ptx[WAIT_LD]()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(boundaries["kv", "empty"], st_kvc.stage+1*(st_kvc.phase), at=(st_kvc.stage, st_kvc.phase), owns=cg_fragment(TM_STATE,128), completion="thread")
                    mk.give(launcher, work[0], owns=(W(final_payload[batch,head,tid1,:]),cg_fragment(TM_SHARED+32,32)))
                    st_kvc.advance()

            work = txl.alloc_local([1], "int32")
            txl.assign(work[0], txl.cta_id())
            with txl.while_(work[0] < total_work):
                batch, head, lo, hi, seqlen = work_coords(work[0])
                chunks = txl.ceildiv(seqlen, PAIR_TOKENS) * 2
                with txl.if_(chunks > 0):
                    with txl.then_():
                        load_initial_state(batch, head)
                        cp2 = txl.local_scalar("float32")
                        sv = txl.alloc_local([128], "float32")
                        sw = txl.alloc_local([64], "uint32")
                        cumprod_f = txl.alloc_local([16], "float32")
                        decay_f = txl.alloc_local([16], "float32")
                        cl2 = txl.alloc_local([2], "float32")
                        ll = txl.local_scalar("float32")
                        dd = txl.local_scalar("uint64")
                        fr = txl.alloc_local([64], "float32")
                        vw = txl.alloc_local([32], "uint32")
                        w1 = txl.local_scalar("uint32")
                        nvw = txl.alloc_local([32], "uint32")
                        dw = txl.alloc_local([32], "uint32")
                        cbase = (tid1 << 1) & 6
                        with txl.serial(chunks) as chunk:  # orig:L1850
                            with txl.if_((chunk & 1) == 0), txl.then_():
                                # kv skip(2): mma1 produces these two rounds; a
                                # depth-1 ring makes two advances phase-neutral,
                                # kept as the visible ledger of foreign rounds
                                st_kvp.advance()
                                st_kvp.advance()

                            with mk.task("prepare_state", work[0]*txl.int64(total_tokens+1)+chunk):
                                mk.take(boundaries["gate", "full"], st_g1.stage+5*(st_g1.phase), at=(st_g1.stage, st_g1.phase), owns=(R(s_cumsumlog[st_g1.stage]),R(s_cumprod[st_g1.stage])))
                                txl.ptx.ld.shared.f32(
                                    cp2, txl.address_of(s_cumprod[st_g1.stage, 63])
                                )  # cumprod_all — orig:L1861-1864

                                # state -> f16 state-input tmem; decay in place
                                mk.take(boundaries["kv", "full"], st_kvc.stage+1*(st_kvc.phase), at=(st_kvc.stage, st_kvc.phase), owns=(cg_fragment(TM_STATE,128),cg_fragment(TM_SHARED+32,txl.if_then_else(chunk > 0, 32, 0))))
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                mk.take(boundaries["sinp", "empty"], st_sinp.stage+1*(st_sinp.phase), at=(st_sinp.stage, st_sinp.phase), owns=cg_fragment(TM_SINPUT,64))
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                for s in range(4):
                                    txl.ptx[TC_LD_32](
                                        *(sv[s * 32 + i] for i in range(32)),
                                        tmem_at(tmem, TM_STATE + s * 32, rowbits1),
                                    )
                                for p in range(64):  # orig:L1884-1888
                                    pack_f16x2(sw[p], sv[2 * p], sv[2 * p + 1])
                                for s in range(4):
                                    txl.ptx[TC_ST_16](
                                        tmem_at(tmem, TM_SINPUT + s * 16, rowbits1),
                                        *(sw[s * 16 + i] for i in range(16)),
                                    )
                                txl.ptx[WAIT_ST]()
                                txl.ptx.tcgen05.fence__before_thread_sync()
                                mk.give(boundaries["sinp", "full"], st_sinp.stage+1*((st_sinp.phase ^ 1)), at=(st_sinp.stage, (st_sinp.phase ^ 1)), owns=cg_fragment(TM_SINPUT,64), completion="thread")  # commit, all 128
                                st_sinp.advance()
                                for p in range(64):  # orig:L1896-1907
                                    scale_pair(sv, p, f2(cp2, cp2))
                                for s in range(4):
                                    txl.ptx[TC_ST_32](
                                        tmem_at(tmem, TM_STATE + s * 32, rowbits1),
                                        *(sv[s * 32 + i] for i in range(32)),
                                    )
                                txl.ptx[WAIT_ST]()
                                txl.ptx.tcgen05.fence__before_thread_sync()
                                mk.give(boundaries["kv", "empty"], st_kvc.stage+1*(st_kvc.phase), at=(st_kvc.stage, st_kvc.phase), owns=cg_fragment(TM_STATE,128), completion="thread")  # orig:L1917
                                st_kvc.advance()

                                # per-column decay factors        orig:L1921-1960
                                txl.ptx.ld.shared.f32(ll, txl.address_of(s_cumsumlog[st_g1.stage, 63]))
                                for g in range(8):
                                    col = cbase + g * 8
                                    txl.ptx["ld.shared.v2.f32"](
                                        cumprod_f[2 * g],
                                        cumprod_f[2 * g + 1],
                                        txl.address_of(s_cumprod[st_g1.stage, col]),
                                    )
                                    txl.ptx["ld.shared.v2.f32"](
                                        cl2[0], cl2[1], txl.address_of(s_cumsumlog[st_g1.stage, col])
                                    )
                                    # Frozen PTX spells this as scalar negations
                                    # feeding add.rn.f32x2; ptxas folds them into
                                    # the packed subtraction, so express that.
                                    txl.ptx.sub.rn.f32x2(dd, f2(ll, ll), f2(cl2[0], cl2[1]))
                                    txl.ptx.ex2.approx.ftz.f32(decay_f[2 * g], txl.cuda.float2_x(dd))
                                    txl.ptx.ex2.approx.ftz.f32(decay_f[2 * g + 1], txl.cuda.float2_y(dd))
                                mk.give(boundaries["gate", "empty"], st_g1.stage+5*(st_g1.phase), at=(st_g1.stage, st_g1.phase), owns=(R(s_cumsumlog[st_g1.stage]),R(s_cumprod[st_g1.stage])), completion="thread")  # release gate
                                st_g1.advance()

                                mk.give(launcher, chunk, owns=cg_fragment(TM_SHARED+32,txl.if_then_else(chunk > 0, 32, 0)))
                            with mk.task("prepare_vks", work[0]*txl.int64(total_tokens+1)+chunk):
                                mk.take(launcher, chunk, owns=cg_fragment(TM_SHARED,32))
                                # VKS = V - KS*cumprod -> f16 tmem  orig:L1962-2005
                                v_source = tma_input_source(
                                    v_payload,
                                    lo + txl.cast(chunk * CHUNK, "int64"),
                                    hi,
                                    head,
                                    txl.And(txl.warp_id_in_role() == 0, lane1 == 0),
                                )
                                mk.take(
                                    boundaries["v", "full"],
                                    st_v.stage+3*(st_v.phase),
                                    at=(st_v.stage, st_v.phase),
                                    owns=(vo_fragment(s_v,st_v.stage,R), v_source),
                                )
                                load_v_frag(vw, s_v[st_v.stage])
                                # Repair: the next TMA load of this V stage writes it through the async proxy; each
                                # reading lane orders its generic reads before that (PTX 9.7.9.26.2, 8.9.5).
                                txl.ptx[FENCE_ASYNC]()
                                mk.take(boundaries["cg1", "full"], st_cg1c.stage+1*(st_cg1c.phase), at=(st_cg1c.stage, st_cg1c.phase), owns=cg_fragment(TM_CG1,64))
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                cg1_acc_ld(fr, TM_CG1)
                                txl.ptx[WAIT_LD]()
                                for h in range(2):
                                    for g in range(8):
                                        for rep in range(2):
                                            p = h * 16 + g * 2 + rep
                                            scale_pair(
                                                fr, p, f2(cumprod_f[2 * g], cumprod_f[2 * g + 1])
                                            )
                                txl.ptx.tcgen05.fence__before_thread_sync()
                                mk.give(boundaries["cg1", "empty"], st_cg1c.stage+1*(st_cg1c.phase), at=(st_cg1c.stage, st_cg1c.phase), owns=cg_fragment(TM_CG1,64), completion="thread")  # release KS
                                st_cg1c.advance()
                                for p in range(32):  # orig:L1998-2002
                                    pack_f16x2(w1, fr[2 * p], fr[2 * p + 1])
                                    txl.ptx.sub.f16x2(vw[p], vw[p], w1)
                                # VKS lands in the SHARED-input slot, not the Sf16
                                # slot. orig:L2003 stores to TMEM_SHARED_INPUT_COL;
                                # the sketch aliased it onto TM_SINPUT, which is
                                # still live -- mma1 releases p_sinp only after the
                                # QS MMA -- so the Sf16 operand got clobbered
                                # mid-MMA and chunk 0's QS came out garbage.
                                for half in range(2):
                                    cg1_f16_st_half(TM_SHARED, vw, half)
                                txl.ptx[WAIT_ST]()
                                txl.ptx.tcgen05.fence__before_thread_sync()
                                mk.give(b_vks, signal_phase(work[0],chunk), at=(0,signal_phase(work[0],chunk)), owns=cg_fragment(TM_SHARED,32), completion="thread")  # one-way signal

                                mk.give(
                                    launcher,
                                    chunk,
                                    owns=(vo_fragment(s_v,st_v.stage,R), v_source),
                                )
                            with mk.task("scale_qs", work[0]*txl.int64(total_tokens+1)+chunk):
                                # QS *= cumprod * scale            orig:L2007-2036
                                mk.take(boundaries["qs", "full"], st_qsc.stage+1*(st_qsc.phase), at=(st_qsc.stage, st_qsc.phase), owns=cg_fragment(TM_QSTATE,64))
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                cg1_acc_ld(fr, TM_QSTATE)
                                txl.ptx[WAIT_LD]()
                                for h in range(2):
                                    for g in range(8):
                                        for rep in range(2):
                                            p = h * 16 + g * 2 + rep
                                            scale_pair(
                                                fr,
                                                p,
                                                f2(cumprod_f[2 * g], cumprod_f[2 * g + 1]),
                                                f2(scale, scale),
                                            )
                                cg1_acc_st(fr, TM_QSTATE)
                                txl.ptx[WAIT_ST]()
                                txl.ptx.tcgen05.fence__before_thread_sync()
                                mk.give(boundaries["qs", "empty"], st_qsc.stage+1*(st_qsc.phase), at=(st_qsc.stage, st_qsc.phase), owns=cg_fragment(TM_QSTATE,64), completion="thread")
                                st_qsc.advance()

                            with mk.task("prepare_nv", work[0]*txl.int64(total_tokens+1)+chunk):
                                mk.take(launcher, chunk, owns=(vo_fragment(s_v,st_v.stage,R),cg_fragment(TM_SHARED+32,32)))
                                # NV (f16) + decayed-V (f16) inputs orig:L2038-2097
                                mk.take(boundaries["cg1", "full"], st_cg1c.stage+1*(st_cg1c.phase), at=(st_cg1c.stage, st_cg1c.phase), owns=(cg_fragment(TM_CG1,64),cg_fragment(TM_SHARED,32)))
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                with txl.if_(lane1 == 0), txl.then_():
                                    mk.give(boundaries["v", "empty"], st_v.stage+3*(st_v.phase), at=(st_v.stage, st_v.phase), owns=vo_fragment(s_v,st_v.stage,R), completion="thread")  # init_empty=4:
                                st_v.advance()  # guarded arrive, unguarded advance
                                cg1_acc_ld(fr, TM_CG1)
                                txl.ptx[WAIT_LD]()
                                for p in range(32):
                                    pack_f16x2(nvw[p], fr[2 * p], fr[2 * p + 1])
                                txl.ptx.tcgen05.fence__before_thread_sync()
                                mk.give(boundaries["cg1", "empty"], st_cg1c.stage+1*(st_cg1c.phase), at=(st_cg1c.stage, st_cg1c.phase), owns=cg_fragment(TM_CG1,64), completion="thread")  # release NV
                                st_cg1c.advance()
                                for h in range(2):
                                    for g in range(8):
                                        for rep in range(2):
                                            p = h * 16 + g * 2 + rep
                                            scale_pair(fr, p, f2(decay_f[2 * g], decay_f[2 * g + 1]))
                                for half in range(2):  # interleaved halves
                                    cg1_f16_st_half(TM_SHARED, nvw, half)
                                    for p in range(16):
                                        pq = half * 16 + p
                                        pack_f16x2(dw[pq], fr[2 * pq], fr[2 * pq + 1])
                                    cg1_f16_st_half(TM_SHARED + 32, dw, half)
                                txl.ptx[WAIT_ST]()
                                txl.ptx.tcgen05.fence__before_thread_sync()
                                mk.give(b_nv, signal_phase(work[0],chunk), at=(0,signal_phase(work[0],chunk)), owns=cg_fragment(TM_SHARED,32), completion="thread")
                                mk.give(b_dcy, signal_phase(work[0],chunk), at=(0,signal_phase(work[0],chunk)), owns=cg_fragment(TM_SHARED+32,32), completion="thread")

                            with mk.task("prepare_output", work[0]*txl.int64(total_tokens+1)+chunk):
                                # O epilogue through the s_o ring   orig:L2099-2118
                                mk.take(boundaries["o", "empty"], st_op.stage+2*(st_op.phase), at=(st_op.stage, st_op.phase), owns=vo_fragment(s_o,st_op.stage))
                                mk.take(boundaries["qs", "full"], st_qsc.stage+1*(st_qsc.phase), at=(st_qsc.stage, st_qsc.phase), owns=(cg_fragment(TM_QSTATE,64),cg_fragment(TM_SHARED,32)))
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                cg1_acc_ld(fr, TM_QSTATE)
                                for p in range(32):
                                    pack_f16x2(nvw[p], fr[2 * p], fr[2 * p + 1])
                                store_o_frag(nvw, s_o[st_op.stage])
                                txl.ptx[FENCE_ASYNC]()
                                txl.ptx[WAIT_LD]()  # Retire QKV reads before the next QS overwrite.
                                txl.ptx.tcgen05.fence__before_thread_sync()
                                mk.give(boundaries["qs", "empty"], st_qsc.stage+1*(st_qsc.phase), at=(st_qsc.stage, st_qsc.phase), owns=cg_fragment(TM_QSTATE,64), completion="thread")  # release QKV
                                st_qsc.advance()
                                mk.give(boundaries["o", "full"], st_op.stage+2*((st_op.phase ^ 1)), at=(st_op.stage, (st_op.phase ^ 1)), owns=vo_fragment(s_o,st_op.stage), completion="thread")  # commit O
                                st_op.advance()
                                mk.give(launcher, chunk, owns=cg_fragment(TM_SHARED,32))
                        store_final_state(batch, head)
                    with txl.else_():  # orig:L2132-2134
                        with mk.task("copy_empty_state", work[0]):
                            mk.take(launcher,work[0],owns=(R(initial_payload[batch,head,tid1,:]),W(final_payload[batch,head,tid1,:])))
                            base = state_gidx(batch, head)
                            sval = txl.local_scalar("float32")
                            # The source deliberately keeps this loop rolled.
                            with txl.serial(D_HEAD) as key:
                                txl.ptx.ld.global_.f32(
                                    sval, initial_state.ptr_to([base + txl.cast(key, "int64")])
                                )
                                txl.ptx.st.global_.f32(
                                    final_state.ptr_to([base + txl.cast(key, "int64")]), sval
                                )
                            mk.give(launcher,work[0],owns=(R(initial_payload[batch,head,tid1,:]),W(final_payload[batch,head,tid1,:])))
                txl.assign(work[0], work[0] + grid_x)
            # tmem dealloc by owner at role exit — orig:L2136-2143
            txl.cuda.warpgroup_sync(BAR_DEALLOC)
            with txl.if_(txl.warp_id_in_role() == 0), txl.then_():
                txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
                txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                    txl.cast(tmem[0], "uint32"), txl.uint32(TMEM_COLS)
                )
            drain(p_o, st_op)
            drain(p_sinp, st_sinp)

        # ==================================================================
        # MMA issuer 0: KK0,KK1,QK0,QK1 per pair.         orig:L2144-2260
        # ==================================================================
        with mma0:
            for m in (q_map, k_map, v_map, o_map):  # orig:L1484-1488
                txl.ptx.prefetch.tensormap(txl.address_of(m))
            st_k = txl.PipelineState(4, phase=0)  # consumer, p_k
            st_q = txl.PipelineState(2, phase=0)  # consumer, p_q
            st_ap = txl.PipelineState(2, phase=1)  # producer, p_cg0
            tmem = tmem_preamble()

            work = txl.alloc_local([1], "int32")
            txl.assign(work[0], txl.cta_id())
            with txl.while_(work[0] < total_work):
                batch, head, lo, hi, seqlen = work_coords(work[0])
                qk_head, _ = head_split(head)
                with txl.serial(txl.ceildiv(seqlen, PAIR_TOKENS)) as _pair:
                    # K/Q stages stay in flight across the whole pair, so copy
                    # each stage and advance immediately; the arrays are
                    # released in orig's commit order at the end.
                    with mk.task("mma0_pair", work[0]*txl.int64(total_tokens+1)+_pair):
                        ks2 = txl.alloc_local([2], "int32")
                        qs2 = txl.alloc_local([2], "int32")
                        kviews = []
                        for j in range(2):  # KK_j = Kj @ Kj^T
                            mk.take(boundaries["cg0", "empty"], st_ap.stage+2*(st_ap.phase), at=(st_ap.stage, st_ap.phase), owns=tc_cg0(st_ap.stage))  # acquire
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            txl.assign(ks2[j], st_k.stage)
                            k_source = tma_input_source(
                                k_payload,
                                lo + txl.cast((_pair * 2 + j) * CHUNK, "int64"),
                                hi,
                                qk_head,
                                txl.lane_id() == 0,
                            )
                            mk.take(
                                boundaries["k", "full"],
                                ks2[j]+4*(st_k.phase),
                                at=(ks2[j], st_k.phase),
                                owns=(R(s_k[ks2[j]]), k_source),
                            )
                            mk.give(launcher, _pair*2+j, owns=k_source)
                            st_k.advance()
                            # ks2[j] is an int local, so this view stays valid for
                            # the whole pair — st_k has already advanced past it.
                            # The SAME view object on both sides: K @ K^T encodes
                            # one descriptor, not two. k_range defaults to the
                            # tile's full 128-element k axis (8 phases at mma_k=16)
                            # and the B128 K-major walk comes from the tile layout
                            # — orig:L952-968.
                            kv = s_k[ks2[j]]
                            mma0_chain(tmem[0] + TM_CG0 + st_ap.stage * 64, kv, kv, elect_local())
                            with txl.if_(elect() != 0), txl.then_():
                                mk.give(boundaries["cg0", "full"], st_ap.stage+2*((st_ap.phase ^ 1)), at=(st_ap.stage, (st_ap.phase ^ 1)), owns=tc_cg0(st_ap.stage), completion="tcgen05")  # commit
                            st_ap.advance()
                            kviews.append(kv)
                        for j in range(2):  # QK_j = Qj @ Kj^T
                            txl.assign(qs2[j], st_q.stage)
                            q_source = tma_input_source(
                                q_payload,
                                lo + txl.cast((_pair * 2 + j) * CHUNK, "int64"),
                                hi,
                                qk_head,
                                txl.lane_id() == 0,
                            )
                            mk.take(
                                boundaries["q", "full"],
                                qs2[j]+2*(st_q.phase),
                                at=(qs2[j], st_q.phase),
                                owns=(R(s_q[qs2[j]]), q_source),
                            )
                            mk.give(launcher, _pair*2+j, owns=q_source)
                            st_q.advance()
                            mk.take(boundaries["cg0", "empty"], st_ap.stage+2*(st_ap.phase), at=(st_ap.stage, st_ap.phase), owns=tc_cg0(st_ap.stage))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            mma0_chain(
                                tmem[0] + TM_CG0 + st_ap.stage * 64,
                                s_q[qs2[j]],
                                kviews[j],
                                elect_local(),
                            )
                            with txl.if_(elect() != 0), txl.then_():
                                mk.give(boundaries["cg0", "full"], st_ap.stage+2*((st_ap.phase ^ 1)), at=(st_ap.stage, (st_ap.phase ^ 1)), owns=tc_cg0(st_ap.stage), completion="tcgen05")
                            st_ap.advance()
                        # Matrix-engine releases are commits, in Q0,Q1,K0,K1 order.
                        for j in range(2):
                            with txl.if_(elect() != 0), txl.then_():
                                mk.give(boundaries["q", "empty"], qs2[j]+2*(cached_phase(st_q,qs2[j])), at=(qs2[j], cached_phase(st_q,qs2[j])), owns=R(s_q[qs2[j]]), completion="tcgen05")
                        for j in range(2):
                            with txl.if_(elect() != 0), txl.then_():
                                mk.give(boundaries["k", "empty"], ks2[j]+4*(cached_phase(st_k,ks2[j])), at=(ks2[j], cached_phase(st_k,ks2[j])), owns=R(s_k[ks2[j]]), completion="tcgen05")
                txl.assign(work[0], work[0] + grid_x)
            drain(p_cg0, st_ap)

        # ==================================================================
        # TMA loader: mutate descriptors per work item, stream K,Q,V.
        #                                                 orig:L2405-2592
        # ==================================================================
        with tma:
            st_kp = txl.PipelineState(4, phase=1)  # producer, p_k
            st_qp = txl.PipelineState(2, phase=1)  # producer, p_q
            st_vp = txl.PipelineState(3, phase=1)  # producer, p_v
            # copy the three by-value TensorMap payloads into the CTA slots
            # once, Q -> K -> V — orig:L2416-2428
            with txl.if_(txl.cta_id() < total_work), txl.then_():
                for slot, (dsc, m) in enumerate(((d_q, q_map), (d_k, k_map), (d_v, v_map))):
                    with txl.if_(elected()), txl.then_():
                        image = descriptor_image(m)
                        with mk.task("seed_descriptor",slot):
                            regions = (R(image[:64]),W(descriptor_slots[txl.cta_id(),slot,:]))
                            mk.take(launcher,slot,owns=regions)
                            copy_desc(dsc, m)
                            mk.give(launcher,slot,owns=R(image[:64]))
                            mk.give(
                                descriptor_join,
                                slot,
                                owns=W(descriptor_slots[txl.cta_id(),slot,:]),
                            )
                    txl.cuda.warp_sync()
                    with mk.task("publish_seeded_descriptor", slot):
                        descriptor = R(descriptor_slots[txl.cta_id(),slot,:])
                        mk.take(descriptor_join, slot, owns=descriptor)
                        mk.give(launcher, slot, owns=descriptor)
                txl.ptx.fence.acq_rel.cta()

            def load_chunk(off, chunk_idx, head, qk_head, sub):  # orig:L1098-1170
                # TMA dst is the box BASE ADDRESS (extent comes from the
                # tensormap): K/Q boxes land at column d, V boxes at row d.
                specs = (
                    (
                        "k", s_k, k_payload, qk_head,
                        d_k,
                        p_k,
                        st_kp,
                        TMA_G2S_QK,
                        lambda t, d: s_k[t].ptr_to(0, d),
                        lambda d: (txl.int32(d), txl.cast(off, "int32"), qk_head),
                    ),
                    (
                        "q", s_q, q_payload, qk_head,
                        d_q,
                        p_q,
                        st_qp,
                        TMA_G2S_QK,
                        lambda t, d: s_q[t].ptr_to(0, d),
                        lambda d: (txl.int32(d), txl.cast(off, "int32"), qk_head),
                    ),
                    (
                        "v", s_v, v_payload, head,
                        d_v,
                        p_v,
                        st_vp,
                        TMA_G2S_V,
                        lambda t, d: s_v[t].ptr_to(d, 0),
                        lambda d: (
                            (txl.int32(d), txl.cast(off, "int32"), sub, qk_head)
                            if RANK == 4
                            else (txl.int32(d), txl.cast(off, "int32"), head)
                        ),
                    ),
                )
                for name, buf, backing, input_head, dsc, pipe, st, insn, dst, coords in specs:
                    issuer = txl.local_scalar("uint32")
                    txl.assign(issuer, txl.cast(elected(), "uint32"))
                    with mk.task("load_"+name, work[0]*txl.int64(total_tokens+1)+chunk_idx):
                        mk.take(boundaries[name,"empty"],st.stage+pipe.stages*st.phase,at=(st.stage,st.phase),owns=W(buf[st.stage]))  # acquire
                        source = tma_input_source(backing, off, hi, input_head)
                        descriptor = R(descriptor_slots[txl.cta_id(), {"k":1,"q":0,"v":2}[name], :])
                        with txl.if_(issuer != 0), txl.then_():
                            mk.take(launcher,chunk_idx,owns=(source,descriptor))
                            with txl.if_(chunk_idx == 0), txl.then_():  # orig:L1122-1124
                                txl.ptx[TMAP_ACQ](dsc)  # size operand is the ISA's literal 128
                            # TMABar.arrive(tx_count=) IS arrive.expect_tx — the
                            # in-tree spelling of tx accounting.   orig:L1129
                            mk.give(boundaries[name,"full"],st.stage+pipe.stages*(st.phase^1),at=(st.stage,st.phase^1),owns=(),completion="target",tx=STAGE_BYTES)
                            for d in (0, 64):  # two boxes, one transaction
                                txl.ptx[insn](
                                    dst(st.stage, d),
                                    dsc,
                                    *coords(d),
                                    pipe.full.ptr_to([st.stage]),
                                    txl.uint64(0),
                                )
                            mk.give(
                                boundaries[name,"full"],
                                st.stage+pipe.stages*(st.phase^1),
                                at=(st.stage,st.phase^1),
                                owns=(W(buf[st.stage]), source),
                                completion="target",
                            )
                            # The TensorMap consume is synchronous at issue;
                            # only the backing rows stay with the target
                            # completion above.
                            mk.give(launcher,chunk_idx,owns=descriptor)
                        st.advance()

            work = txl.alloc_local([1], "int32")
            txl.assign(work[0], txl.cta_id())
            with txl.while_(work[0] < total_work):
                batch, head, lo, hi, seqlen = work_coords(work[0])
                qk_head, sub = head_split(head)
                chunks = txl.ceildiv(seqlen, PAIR_TOKENS) * 2
                valid = txl.ceildiv(seqlen, CHUNK)
                with txl.if_(chunks > 0), txl.then_():
                    descriptor_group = descriptor_slots[txl.cta_id(), 0:3, :]
                    with mk.task("join_descriptors_for_update", work[0]):
                        descriptors = R(descriptor_group)
                        mk.take(launcher, work[0], owns=descriptors)
                        mk.give(descriptor_join, work[0], owns=descriptors)
                    with mk.task("prepare_descriptors", work[0]):
                        with txl.if_(elected()), txl.then_():
                            txl.ptx[BULK_WAIT](0)
                        txl.cuda.warp_sync()  # orig:L2452-2455
                        with txl.if_(elected()), txl.then_():  # orig:L2456-2484
                            mk.take(descriptor_join, work[0], owns=W(descriptor_group))
                            replace_desc(
                                d_q,
                                txl.address_of(q[txl.int64(0)]),
                                hi,
                                HQ,
                                1,
                                2 * D_HEAD * HQ,
                                2 * D_HEAD,
                                0,
                            )
                            replace_desc(
                                d_k,
                                txl.address_of(k[txl.int64(0)]),
                                hi,
                                HQ,
                                1,
                                2 * D_HEAD * HQ,
                                2 * D_HEAD,
                                0,
                            )
                            replace_vo_desc(d_v, txl.address_of(v[txl.int64(0)]), hi)
                            mk.give(descriptor_join, work[0], owns=W(descriptor_group))
                        txl.cuda.warp_sync()
                        txl.ptx[TMAP_REL]()
                    with mk.task("publish_updated_descriptors", work[0]):
                        descriptors = R(descriptor_group)
                        mk.take(descriptor_join, work[0], owns=descriptors)
                        mk.give(launcher, work[0], owns=descriptors)
                    # all-but-last valid, explicit last valid, then even-pair
                    # padding; each call itself is K -> Q -> V.  orig:L2488-2586
                    with txl.serial(valid - 1) as c:
                        load_chunk(lo + txl.cast(c * CHUNK, "int64"), c, head, qk_head, sub)
                    load_chunk(
                        lo + txl.cast((valid - 1) * CHUNK, "int64"), valid - 1, head, qk_head, sub
                    )
                    with txl.serial(valid, chunks) as c:  # padding chunks
                        load_chunk(lo + txl.cast(c * CHUNK, "int64"), c, head, qk_head, sub)
                txl.assign(work[0], work[0] + grid_x)
            drain(p_q, st_qp)  # orig:L2590-2592
            drain(p_k, st_kp)
            drain(p_v, st_vp)

        # ==================================================================
        # MMA issuer 1: KS, QS, NV, QKV, state update.    orig:L2261-2404
        # ==================================================================
        with mma1:
            mma_read = lambda region: R(region)
            mma_write = lambda region: W(region)
            st_k1 = txl.PipelineState(4, phase=0)  # consumer, p_k
            st_q1 = txl.PipelineState(2, phase=0)  # consumer, p_q
            st_ac = txl.PipelineState(3, phase=0)  # consumer, p_ainv
            st_qkc = txl.PipelineState(2, phase=0)  # consumer, p_qk
            st_sc = txl.PipelineState(1, phase=0)  # consumer, p_sinp
            st_vks = txl.PipelineState(1, phase=0)  # consumer, m_vks
            st_nv = txl.PipelineState(1, phase=0)  # consumer, m_nv
            st_dcy = txl.PipelineState(1, phase=0)  # consumer, m_dcy
            st_c1p = txl.PipelineState(1, phase=1)  # producer, p_cg1
            st_qsp = txl.PipelineState(1, phase=1)  # producer, p_qs
            st_kvp = txl.PipelineState(1, phase=1)  # producer, p_kv (shared ring
            #   with cg1's initial-state store — see the skip advance)
            tmem = tmem_preamble()

            # Every chain below is ts-form: A is a TMEM address and B a stage
            # view. Both the per-phase TMEM a-step (8 columns for f16) and the
            # phase count come from the operands, so neither appears here.
            #   orig:L971-987 (k128), orig:L990-1005 (k64), orig:L1008-1023
            #   (KV, the only MN-major B operand — its ID_KV sets trans_b, and
            #   the chain decodes that bit rather than being told).

            work = txl.alloc_local([1], "int32")
            txl.assign(work[0], txl.cta_id())
            with txl.while_(work[0] < total_work):
                batch, head, lo, hi, seqlen = work_coords(work[0])
                chunks = txl.ceildiv(seqlen, PAIR_TOKENS) * 2
                with txl.serial(chunks) as chunk:
                    with mk.task("mma1_chunk", work[0]*txl.int64(total_tokens+1)+chunk):
                        mk.take(boundaries["k", "full"], st_k1.stage+4*(st_k1.phase), at=(st_k1.stage, st_k1.phase), owns=R(s_k[st_k1.stage]))  # held to the end
                        kv = s_k[st_k1.stage]  # ephemeral: used before st_k1 advances
                        mk.take(boundaries["q", "full"], st_q1.stage+2*(st_q1.phase), at=(st_q1.stage, st_q1.phase), owns=R(s_q[st_q1.stage]))
                        qv = s_q[st_q1.stage]

                        mk.take(boundaries["cg1", "empty"], st_c1p.stage+1*(st_c1p.phase), at=(st_c1p.stage, st_c1p.phase), owns=tc_rows(TM_CG1,64,mma_write))  # KS acquire
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        mk.take(boundaries["sinp", "full"], st_sc.stage+1*(st_sc.phase), at=(st_sc.stage, st_sc.phase), owns=tc_rows(TM_SINPUT,64, access=mma_read))  # Sf16 ready
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        mma1_chain(  # KS = Sf16 @ K
                            tmem[0] + TM_CG1,
                            a=tmem[0] + TM_SINPUT,
                            b=kv,
                            phases=8,
                            transpose_b=False,
                            pred=elect_local(),
                            accumulate=False,
                        )
                        with txl.if_(elect() != 0), txl.then_():
                            mk.give(boundaries["cg1", "full"], st_c1p.stage+1*((st_c1p.phase ^ 1)), at=(st_c1p.stage, (st_c1p.phase ^ 1)), owns=tc_rows(TM_CG1,64,mma_write), completion="tcgen05")  # tcgen05.commit
                        st_c1p.advance()

                        mk.take(boundaries["qs", "empty"], st_qsp.stage+1*(st_qsp.phase), at=(st_qsp.stage, st_qsp.phase), owns=tc_rows(TM_QSTATE,64,mma_write))  # QS acquire
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        mma1_chain(  # QS = Sf16 @ Q
                            tmem[0] + TM_QSTATE,
                            a=tmem[0] + TM_SINPUT,
                            b=qv,
                            phases=8,
                            transpose_b=False,
                            pred=elect_local(),
                            accumulate=False,
                        )
                        with txl.if_(elect() != 0), txl.then_():
                            mk.give(boundaries["qs", "full"], st_qsp.stage+1*((st_qsp.phase ^ 1)), at=(st_qsp.stage, (st_qsp.phase ^ 1)), owns=tc_rows(TM_QSTATE,64,mma_write), completion="tcgen05")
                        st_qsp.advance()
                        with txl.if_(elect() != 0), txl.then_():
                            mk.give(boundaries["sinp", "empty"], st_sc.stage+1*(st_sc.phase), at=(st_sc.stage, st_sc.phase), owns=tc_rows(TM_SINPUT,64, access=mma_read), completion="tcgen05")  # release
                        st_sc.advance()
                        with txl.if_(elect() != 0), txl.then_():
                            mk.give(boundaries["q", "empty"], st_q1.stage+2*(st_q1.phase), at=(st_q1.stage, st_q1.phase), owns=R(s_q[st_q1.stage]), completion="tcgen05")  # release
                        st_q1.advance()

                        mk.take(boundaries["cg1", "empty"], st_c1p.stage+1*(st_c1p.phase), at=(st_c1p.stage, st_c1p.phase), owns=tc_rows(TM_CG1,64,mma_write))  # NV acquire
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        mk.take(b_vks, st_vks.phase, at=(0,st_vks.phase), owns=tc_rows(TM_SHARED,32, access=mma_read))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        st_vks.advance()
                        mk.take(boundaries["ainv", "full"], st_ac.stage+3*(st_ac.phase), at=(st_ac.stage, st_ac.phase), owns=R(s_ainv[st_ac.stage]))
                        mma1_chain(  # NV = VKS @ Ainv -- A is the SHARED slot
                            tmem[0] + TM_CG1,
                            a=tmem[0] + TM_SHARED,
                            b=s_ainv[st_ac.stage],
                            phases=4,
                            transpose_b=False,
                            pred=elect_local(),
                            accumulate=False,  # NV overwrites
                        )
                        with txl.if_(elect() != 0), txl.then_():
                            mk.give(boundaries["cg1", "full"], st_c1p.stage+1*((st_c1p.phase ^ 1)), at=(st_c1p.stage, (st_c1p.phase ^ 1)), owns=tc_rows(TM_CG1,64,mma_write)+tc_rows(TM_SHARED,32, access=mma_read), completion="tcgen05")
                        st_c1p.advance()
                        with txl.if_(elect() != 0), txl.then_():
                            mk.give(boundaries["ainv", "empty"], st_ac.stage+3*(st_ac.phase), at=(st_ac.stage, st_ac.phase), owns=R(s_ainv[st_ac.stage]), completion="tcgen05")  # release
                        st_ac.advance()

                        mk.take(boundaries["qs", "empty"], st_qsp.stage+1*(st_qsp.phase), at=(st_qsp.stage, st_qsp.phase), owns=tc_rows(TM_QSTATE,64,mma_write))  # QKV acquire
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        mk.take(boundaries["qk", "full"], st_qkc.stage+2*(st_qkc.phase), at=(st_qkc.stage, st_qkc.phase), owns=R(s_qk[st_qkc.stage]))
                        qkv = s_qk[st_qkc.stage]
                        mk.take(b_nv, st_nv.phase, at=(0,st_nv.phase), owns=tc_rows(TM_SHARED,32, access=mma_read))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        st_nv.advance()
                        mma1_chain(  # QKV += QK @ NV
                            tmem[0] + TM_QSTATE,
                            a=tmem[0] + TM_SHARED,
                            b=qkv,
                            phases=4,
                            transpose_b=False,
                            pred=elect_local(),
                            accumulate=True,  # always accumulates QS
                        )
                        with txl.if_(elect() != 0), txl.then_():
                            mk.give(boundaries["qk", "empty"], st_qkc.stage+2*(st_qkc.phase), at=(st_qkc.stage, st_qkc.phase), owns=R(s_qk[st_qkc.stage]), completion="tcgen05")
                        st_qkc.advance()
                        with txl.if_(elect() != 0), txl.then_():
                            mk.give(boundaries["qs", "full"], st_qsp.stage+1*((st_qsp.phase ^ 1)), at=(st_qsp.stage, (st_qsp.phase ^ 1)), owns=tc_rows(TM_QSTATE,64,mma_write)+tc_rows(TM_SHARED,32, access=mma_read), completion="tcgen05")
                        st_qsp.advance()

                        with txl.if_(chunk == 0), txl.then_():  # orig:L2384-2385
                            st_kvp.advance()  # skip cg1's initial-state round
                        mk.take(boundaries["kv", "empty"], st_kvp.stage+1*(st_kvp.phase), at=(st_kvp.stage, st_kvp.phase), owns=tc_rows(TM_STATE,128,mma_write))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        mk.take(b_dcy, st_dcy.phase, at=(0,st_dcy.phase), owns=tc_rows(TM_SHARED+32,32, access=mma_read))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        st_dcy.advance()
                        mma1_chain(  # S += decayV @ K^T
                            # ID_KV's trans_b bit is what makes this B mn-major;
                            # the descriptor and phase walk both use that form.
                            tmem[0] + TM_STATE,
                            a=tmem[0] + TM_SHARED + 32,
                            b=s_k[st_k1.stage],
                            phases=4,
                            transpose_b=True,
                            pred=elect_local(),
                            accumulate=True,
                        )
                        with txl.if_(elect() != 0), txl.then_():
                            mk.give(boundaries["kv", "full"], st_kvp.stage+1*((st_kvp.phase ^ 1)), at=(st_kvp.stage, (st_kvp.phase ^ 1)), owns=tc_rows(TM_STATE,128,mma_write)+tc_rows(TM_SHARED+32,32, access=mma_read), completion="tcgen05")
                        st_kvp.advance()
                        with txl.if_(elect() != 0), txl.then_():
                            mk.give(boundaries["k", "empty"], st_k1.stage+4*(st_k1.phase), at=(st_k1.stage, st_k1.phase), owns=R(s_k[st_k1.stage]), completion="tcgen05")  # release
                        st_k1.advance()
                txl.assign(work[0], work[0] + grid_x)
            drain(p_cg1, st_c1p)
            drain(p_qs, st_qsp)
            drain(p_kv, st_kvp)

        # ==================================================================
        # AUX: gate/beta side-band producer + O store.    orig:L2595-2790
        # ==================================================================
        with aux:
            st_gp = txl.PipelineState(5, phase=1)  # producer, p_gate
            st_bp = txl.PipelineState(5, phase=1)  # producer, p_beta
            st_oc = txl.PipelineState(2, phase=0)  # consumer, p_o
            lane_a = txl.lane_id()
            with txl.if_(txl.cta_id() < total_work), txl.then_():  # orig:L2607-2611
                with txl.if_(elected()), txl.then_():
                    image = descriptor_image(o_map)
                    with mk.task("seed_descriptor",3):
                        regions = (R(image[:64]),W(descriptor_slots[txl.cta_id(),3,:]))
                        mk.take(launcher,3,owns=regions)
                        copy_desc(d_o, o_map)
                        mk.give(launcher,3,owns=R(image[:64]))
                        mk.give(
                            descriptor_join,
                            3,
                            owns=W(descriptor_slots[txl.cta_id(),3,:]),
                        )
                txl.cuda.warp_sync()
                with mk.task("publish_seeded_descriptor", 3):
                    descriptor = R(descriptor_slots[txl.cta_id(),3,:])
                    mk.take(descriptor_join, 3, owns=descriptor)
                    mk.give(launcher, 3, owns=descriptor)
                txl.ptx.fence.acq_rel.cta()

            def produce_gate_beta(off, head, is_last, hi):  # orig:L1173-1276
                # `is_last` is a RUNTIME predicate. Both last-tile comparisons
                # stay confined to the last-tile branch, matching the frozen
                # predicate lifetime — orig:L1194-1195.
                pos = [off + txl.cast(lane_a, "int64"), off + txl.cast(lane_a + 32, "int64")]
                gsrc = [gate.ptr_to([p * txl.int64(HV) + txl.cast(head, "int64")]) for p in pos]
                bsrc = [beta.ptr_to([p * txl.int64(HV) + txl.cast(head, "int64")]) for p in pos]
                g = txl.alloc_local([2], "float32")
                valid = txl.alloc_local([2], "int32")
                with mk.task("load_gate", (work[0]*txl.int64(total_tokens+1)+off, lane_a)):
                    mk.take(launcher,off,owns=tuple(R(gate_payload[txl.min(pos[i],hi):txl.min(pos[i]+1,hi),head]) for i in range(2)))
                    for i in range(2):
                        txl.assign(g[i], txl.float32(1.0))
                        txl.assign(valid[i], txl.int32(1))
                    with txl.if_(is_last):
                        with txl.then_():
                            for i in range(2):
                                txl.assign(valid[i], txl.cast(pos[i] < hi, "int32"))
                            for i in range(2):
                                with txl.if_(valid[i] != 0), txl.then_():
                                    txl.ptx.ld.global_.f32(g[i], gsrc[i])
                        with txl.else_():
                            for i in range(2):
                                txl.ptx.ld.global_.f32(g[i], gsrc[i])
                    for i in range(2):
                        txl.ptx.lg2.approx.ftz.f32(g[i], g[i] + txl.float32(1.0e-10))
                    # inclusive +-scan over the warp's 64 gates — orig:L1223-1230.
                    # chain=True joins the two 32-element half-scans into one
                    # 64-element sequence; it is opt-in because the neutral reading
                    # of "scan 2 values" is two independent scans.
                    txl.idioms.warp_scan_add(g, 2, lane_a)  # one 64-token sequence
                    cp_ = txl.alloc_local([2], "float32")
                    for i in range(2):
                        txl.ptx.ex2.approx.ftz.f32(cp_[i], g[i])

                    # The register scan precedes stage acquisition in the frozen
                    # source.
                    mk.take(boundaries["gate", "empty"], st_gp.stage+5*(st_gp.phase), at=(st_gp.stage, st_gp.phase), owns=tuple(W(buf[st_gp.stage,lane_a+32*i:lane_a+32*i+1]) for buf in (s_cumsumlog,s_cumprod) for i in range(2)))  # acquire
                    for i in range(2):
                        txl.ptx.st.shared.f32(
                            txl.address_of(s_cumsumlog[st_gp.stage, lane_a + 32 * i]), g[i]
                        )
                    for i in range(2):
                        txl.ptx.st.shared.f32(
                            txl.address_of(s_cumprod[st_gp.stage, lane_a + 32 * i]), cp_[i]
                        )
                    mk.give(boundaries["gate", "full"], st_gp.stage+5*((st_gp.phase ^ 1)), at=(st_gp.stage, (st_gp.phase ^ 1)), owns=tuple(W(buf[st_gp.stage,lane_a+32*i:lane_a+32*i+1]) for buf in (s_cumsumlog,s_cumprod) for i in range(2)), completion="thread")  # commit: 32 per-lane arrives
                    st_gp.advance()

                    mk.give(launcher,off,owns=tuple(R(gate_payload[txl.min(pos[i],hi):txl.min(pos[i]+1,hi),head]) for i in range(2)))
                beta_sources = tuple(
                    R(beta_payload[txl.min(pos[i],hi):txl.min(pos[i]+1,hi),head])
                    for i in range(2)
                )
                with mk.task("load_beta", (work[0]*txl.int64(total_tokens+1)+off, lane_a)):
                    mk.take(launcher,off,owns=beta_sources)
                    mk.take(boundaries["beta", "empty"], st_bp.stage+5*(st_bp.phase), at=(st_bp.stage, st_bp.phase), owns=tuple(W(s_beta[st_bp.stage,lane_a+32*i:lane_a+32*i+1]) for i in range(2)))  # acquire
                    bdst = [txl.address_of(s_beta[st_bp.stage, lane_a + 32 * i]) for i in range(2)]
                    with txl.if_(is_last):
                        with txl.then_():
                            # The async arrival publishes copies, not generic
                            # pre-stores. Zero-fill invalid rows through the same
                            # cp.async completion as valid beta loads.
                            for i in range(2):
                                txl.ptx[CP_ASYNC](
                                    bdst[i], bsrc[i], 4,
                                    txl.if_then_else(valid[i] != 0, txl.uint32(4), txl.uint32(0)),
                                )
                        with txl.else_():
                            for i in range(2):
                                txl.ptx[CP_ASYNC](bdst[i], bsrc[i], 4, 4)
                    # the full side commits by transaction, no software arrive:
                    mk.give(
                        boundaries["beta", "full"],
                        st_bp.stage+5*((st_bp.phase ^ 1)),
                        at=(st_bp.stage, (st_bp.phase ^ 1)),
                        owns=tuple(
                            W(s_beta[st_bp.stage,lane_a+32*i:lane_a+32*i+1])
                            for i in range(2)
                        ) + beta_sources,
                        completion="cp_async",
                    )
                    st_bp.advance()
            def store_o(off, head, qk_head, sub):  # orig:L1278-1321
                issuer = txl.local_scalar("uint32")
                txl.assign(issuer, txl.cast(elected(), "uint32"))
                with mk.task("store_output",work[0]*txl.int64(total_tokens+1)+off):
                    output = W(o_payload[txl.min(off,hi):txl.min(off+CHUNK,hi),head,:])
                    descriptor = R(descriptor_slots[txl.cta_id(),3,:])
                    source = R(
                        s_o.buf[
                            st_oc.stage,
                            0:txl.if_then_else(issuer != 0, D_HEAD, 0),
                            0:CHUNK,
                        ]
                    )
                    mk.take(
                        boundaries["o", "full"],
                        st_oc.stage+2*(st_oc.phase),
                        at=(st_oc.stage, st_oc.phase),
                        owns=source,
                    )
                    with txl.if_(issuer != 0), txl.then_():
                        mk.take(launcher,off,owns=(output,descriptor))
                        for d in (0, 64):
                            coords = (
                                (txl.int32(d), txl.cast(off, "int32"), sub, qk_head)
                                if RANK == 4
                                else (txl.int32(d), txl.cast(off, "int32"), head)
                            )
                            txl.ptx[TMA_S2G_O](d_o, *coords, s_o[st_oc.stage].ptr_to(d, 0), txl.uint64(0))
                        txl.ptx[BULK_COMMIT]()
                        # The output rows are written by the bulk store until the launch ends (the source waits only
                        # for its reads): they stay with this Tile.
                        # wait only until the bulk ops have finished READING their
                        # source, which is all the O epilogue needs.
                        txl.ptx[BULK_WAIT](0)
                        mk.give(launcher,off,owns=descriptor)
                    mk.give(boundaries["o", "empty"], st_oc.stage+2*(st_oc.phase), at=(st_oc.stage, st_oc.phase), owns=source, completion="thread")  # release: per-lane arrives
                    st_oc.advance()
            work = txl.alloc_local([1], "int32")
            txl.assign(work[0], txl.cta_id())
            with txl.while_(work[0] < total_work):
                batch, head, lo, hi, seqlen = work_coords(work[0])
                qk_head, sub = head_split(head)
                valid = txl.ceildiv(seqlen, CHUNK)
                chunks = txl.ceildiv(seqlen, PAIR_TOKENS) * 2
                with txl.if_(chunks > 0), txl.then_():
                    output_descriptor = descriptor_slots[txl.cta_id(), 3, :]
                    with mk.task("join_output_descriptor_for_update", work[0]):
                        descriptor = R(output_descriptor)
                        mk.take(launcher, work[0], owns=descriptor)
                        mk.give(descriptor_join, work[0], owns=descriptor)
                    with mk.task("prepare_output_descriptor", work[0]):
                        with txl.if_(elected()), txl.then_():
                            txl.ptx[BULK_WAIT](0)
                        txl.cuda.warp_sync()  # orig:L2636-2638
                        with txl.if_(elected()), txl.then_():
                            mk.take(descriptor_join, work[0], owns=W(output_descriptor))
                            replace_vo_desc(d_o, txl.address_of(o[txl.int64(0)]), hi)
                            mk.give(descriptor_join, work[0], owns=W(output_descriptor))
                        txl.cuda.warp_sync()  # orig:L2639-2663
                        txl.ptx[TMAP_REL]()
                        with txl.if_(elected()), txl.then_():
                            txl.ptx[TMAP_ACQ](d_o)  # orig:L2664-2665
                    with mk.task("publish_updated_output_descriptor", work[0]):
                        descriptor = R(output_descriptor)
                        mk.take(descriptor_join, work[0], owns=descriptor)
                        mk.give(launcher, work[0], owns=descriptor)
                    # exact fixed lookahead (0,1), then (2,3), then chunk+4
                    # immediately before the current O store.  orig:L2669-2699
                    for c in range(2):
                        produce_gate_beta(
                            lo + txl.int64(c * CHUNK), head, txl.int32(c) >= valid - 1, hi
                        )
                    with txl.if_(chunks > 2), txl.then_():
                        for c in range(2, 4):
                            produce_gate_beta(
                                lo + txl.int64(c * CHUNK), head, txl.int32(c) >= valid - 1, hi
                            )
                    with txl.serial(chunks) as c:  # steady state: +4 lookahead
                        coff = lo + txl.cast(c * CHUNK, "int64")
                        with txl.if_(c + 4 < chunks), txl.then_():
                            produce_gate_beta(
                                coff + txl.int64(4 * CHUNK), head, c + 4 >= valid - 1, hi
                            )
                        store_o(coff, head, qk_head, sub)
                txl.assign(work[0], work[0] + grid_x)
            drain(p_gate, st_gp)
            drain(p_beta, st_bp)

    return gdn_prefill


HEAD_PAIRS = ((2, 8), (4, 16), (8, 32), (16, 64), (16, 32), (16, 48), (16, 16), (32, 32))

SEQ_CASES = (
    ((65536,), "1x65536"),
    ((32768,), "1x32768"),
    ((16384,), "1x16384"),
    ((8192,), "1x8192"),
    ((4096,), "1x4096"),
    ((2048,), "1x2048"),
    ((6144, 2048), "6144+2048"),
    ((4096, 4096), "4096+4096"),
    ((2048, 6144), "2048+6144"),
    ((1024, 7168), "1024+7168"),
    ((2048,) * 4, "2048x4"),
    ((1024,) * 8, "1024x8"),
    ((8192,) * 8, "8192x8"),
    ((8192,) * 16, "8192x16"),
    ((8192,) * 32, "8192x32"),
)


@dataclass(frozen=True, slots=True)
class GDNPrefillSM100Config:
    label: str
    hq: int
    hv: int
    seq_lens: tuple[int, ...]
    seed: int = 0

    def validate(self) -> None:
        if (self.hq, self.hv) not in HEAD_PAIRS:
            raise ValueError(f"unsupported GDN head specialization {(self.hq, self.hv)}")
        if not self.seq_lens or any(length <= 0 for length in self.seq_lens):
            raise ValueError("seq_lens must be non-empty and positive")

    @property
    def num_sequences(self) -> int:
        return len(self.seq_lens)

    @property
    def total_tokens(self) -> int:
        return sum(self.seq_lens)


CONFIGS = [
    {
        "label": f"hq{hq}_hv{hv}_s{seq_label}",
        "hq": hq,
        "hv": hv,
        "seq_lens": seq_lens,
        "seed": 10000 + head_idx * len(SEQ_CASES) + seq_idx,
    }
    for head_idx, (hq, hv) in enumerate(HEAD_PAIRS)
    for seq_idx, (seq_lens, seq_label) in enumerate(SEQ_CASES)
]

KERNEL_META = {
    "name": "gdn_prefill_sm100",
    "category": "ported.flashinfer",
    "runtime_cuda_archs": ["sm_100a", "sm_103a", "sm_107a"],
    "reference_requirements": (
        {
            "package": "flashinfer-python",
            "git": {
                "url": "https://github.com/flashinfer-ai/flashinfer.git",
                "commit": "f2e04400e330fb2debe0bf8730d9424a1d37927f",
            },
            "import": "flashinfer",
        },
        {"package": "nvidia-cutlass-dsl", "specifier": "==4.8.0.dev0", "import": "cutlass"},
    ),
}


def _cfg(**kwargs: Any) -> GDNPrefillSM100Config:
    cfg_fields = {field.name for field in fields(GDNPrefillSM100Config)}
    cfg_kwargs = {key: value for key, value in kwargs.items() if key in cfg_fields}
    if "seq_lens" in cfg_kwargs:
        cfg_kwargs["seq_lens"] = tuple(int(length) for length in cfg_kwargs["seq_lens"])
    if "label" not in cfg_kwargs:
        cfg_kwargs["label"] = "custom"
    cfg = GDNPrefillSM100Config(**cfg_kwargs)
    cfg.validate()
    return cfg


class _AlignedTensorMap:
    """Host storage for one 64-byte-aligned, 128-byte TensorMap payload."""

    def __init__(self) -> None:
        self._storage = ctypes.create_string_buffer(128 + 64)
        base = ctypes.addressof(self._storage)
        self.ptr = ctypes.c_void_p((base + 63) & ~63)


def _encode_tensor_map(
    tensor: torch.Tensor, *, global_dims: tuple[int, ...], global_strides_bytes: tuple[int, ...]
) -> _AlignedTensorMap:
    """Encode the frozen 64x64 FP16, B128-swizzled TMA tile."""
    import tvm_ffi

    import tvm_tirx  # noqa: F401 (registers runtime global functions)

    rank = len(global_dims)
    if rank not in (3, 4):
        raise ValueError(f"GDN TensorMap rank must be 3 or 4, got {rank}")
    if len(global_strides_bytes) != rank - 1:
        raise ValueError("TensorMap global stride count must be rank - 1")

    descriptor = _AlignedTensorMap()
    box_dims = (64, 64, *((1,) * (rank - 2)))
    element_strides = (1,) * rank
    encode = tvm_ffi.get_global_func("runtime.cuTensorMapEncodeTiled")
    encode(
        descriptor.ptr,
        "float16",
        rank,
        ctypes.c_void_p(int(tensor.data_ptr())),
        *global_dims,
        *global_strides_bytes,
        *box_dims,
        *element_strides,
        0,  # CU_TENSOR_MAP_INTERLEAVE_NONE
        3,  # CU_TENSOR_MAP_SWIZZLE_128B
        3,  # CU_TENSOR_MAP_L2_PROMOTION_L2_256B
        0,  # CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    )
    return descriptor


def _build_tensor_maps(case: dict[str, Any]) -> dict[str, _AlignedTensorMap]:
    """Build Q/K/V/O descriptors with the exact frozen logical coordinates."""
    cfg: GDNPrefillSM100Config = case["config"]
    qk_dims = (D_HEAD, cfg.total_tokens, cfg.hq)
    qk_strides = (2 * D_HEAD * cfg.hq, 2 * D_HEAD)

    if cfg.hq == cfg.hv:
        vo_dims = (D_HEAD, cfg.total_tokens, cfg.hv)
        vo_strides = (2 * D_HEAD * cfg.hv, 2 * D_HEAD)
    else:
        value_heads_per_q_head = cfg.hv // cfg.hq
        vo_dims = (D_HEAD, cfg.total_tokens, value_heads_per_q_head, cfg.hq)
        vo_strides = (2 * D_HEAD * cfg.hv, 2 * D_HEAD, 2 * D_HEAD * value_heads_per_q_head)

    return {
        "q": _encode_tensor_map(case["q"], global_dims=qk_dims, global_strides_bytes=qk_strides),
        "k": _encode_tensor_map(case["k"], global_dims=qk_dims, global_strides_bytes=qk_strides),
        "v": _encode_tensor_map(case["v"], global_dims=vo_dims, global_strides_bytes=vo_strides),
        "o": _encode_tensor_map(case["o"], global_dims=vo_dims, global_strides_bytes=vo_strides),
    }


def _tirx_args(case: dict[str, Any]) -> tuple[Any, ...]:
    tensor_maps = case["tensor_maps"]
    return (
        case["q"].view(-1),
        case["k"].view(-1),
        case["v"].view(-1),
        case["gate"].view(-1),
        case["beta"].view(-1),
        case["o"].view(-1),
        case["cu_seqlens"],
        case["initial_state"].view(-1),
        case["final_state"].view(-1),
        tensor_maps["q"].ptr,
        tensor_maps["k"].ptr,
        tensor_maps["v"].ptr,
        tensor_maps["o"].ptr,
        case["descriptor_workspace"],
        case["total_tokens"],
        case["num_sequences"],
        case["num_sms"],
        case["scale"],
    )


@lru_cache(maxsize=1)
def _load_oracle():
    from flashinfer.gdn_kernels.blackwell.gdn_prefill import chunk_gated_delta_rule_sm100

    return chunk_gated_delta_rule_sm100


def _run_oracle(case: dict[str, Any], output: torch.Tensor, final_state: torch.Tensor) -> None:
    oracle = _load_oracle()
    oracle(
        case["q"],
        case["k"],
        case["v"],
        case["gate"],
        case["beta"],
        output,
        case["cu_seqlens"],
        case["initial_state"],
        final_state,
        case["scale"],
    )


def prepare_data(**kwargs: Any) -> dict[str, Any]:
    cfg = _cfg(**kwargs)
    device = kwargs.get("device", "cuda")
    if not torch.cuda.is_available() or torch.device(device).type != "cuda":
        raise SkipTest("CUDA is required for GDN prefill SM100")
    generator = torch.Generator(device=device)
    generator.manual_seed(cfg.seed)

    q = torch.randn(
        (cfg.total_tokens, cfg.hq, D_HEAD), dtype=torch.float16, device=device, generator=generator
    )
    k = F.normalize(
        torch.randn(
            (cfg.total_tokens, cfg.hq, D_HEAD),
            dtype=torch.float32,
            device=device,
            generator=generator,
        ),
        p=2,
        dim=-1,
    ).to(torch.float16)
    v = torch.randn(
        (cfg.total_tokens, cfg.hv, D_HEAD), dtype=torch.float16, device=device, generator=generator
    )
    gate = torch.rand(
        (cfg.total_tokens, cfg.hv), dtype=torch.float32, device=device, generator=generator
    )
    beta = torch.rand(
        (cfg.total_tokens, cfg.hv), dtype=torch.float32, device=device, generator=generator
    ).sigmoid()
    initial_state = torch.randn(
        (cfg.num_sequences, cfg.hv, D_HEAD, D_HEAD),
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    final_state = torch.zeros_like(initial_state)
    o = torch.empty_like(v)

    endpoints = [0]
    for length in cfg.seq_lens:
        endpoints.append(endpoints[-1] + length)
    cu_seqlens = torch.tensor(endpoints, dtype=torch.int32, device=device)
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    descriptor_workspace = torch.empty(
        (num_sms * DESCRIPTOR_BYTES_PER_CTA,), dtype=torch.int8, device=device
    )

    case = {
        "config": cfg,
        "q": q,
        "k": k,
        "v": v,
        "gate": gate,
        "beta": beta,
        "o": o,
        "cu_seqlens": cu_seqlens,
        "initial_state": initial_state,
        "final_state": final_state,
        "descriptor_workspace": descriptor_workspace,
        "total_tokens": cfg.total_tokens,
        "num_sequences": cfg.num_sequences,
        "num_sms": num_sms,
        "scale": 1.0 / math.sqrt(D_HEAD),
    }
    case["tensor_maps"] = _build_tensor_maps(case)
    return case


def get_kernel(*, backend_config=None, **kwargs: Any):
    cfg = _cfg(**kwargs)
    return make_kernel(cfg.hq, cfg.hv, backend_config=backend_config).func


def prepare_bench(*, backend_config=None, **kwargs: Any):
    """Specialize and compile before the workload receives a GPU."""
    from tirx_kernels.runner import compile_kernel, prepared_gpu_benchmark

    state = {
        "config": dict(kwargs),
        "executable": compile_kernel(
            get_kernel(**kwargs, backend_config=backend_config), backend_config=backend_config
        ),
    }
    return prepared_gpu_benchmark(run_gpu, state, backend_config=backend_config)


def run_test(*, backend_config=None, **kwargs: Any) -> None:
    if not torch.cuda.is_available():
        raise SkipTest("CUDA is required for GDN prefill SM100")
    capability = torch.cuda.get_device_capability()
    if capability[0] != 10:
        raise SkipTest(f"GDN prefill SM100 requires compute capability 10.x, got {capability}")

    from tirx_kernels.runner import compile_kernel

    case = prepare_data(**kwargs)
    executable = compile_kernel(
        get_kernel(**kwargs, backend_config=backend_config), backend_config=backend_config
    )
    executable(*_tirx_args(case))
    torch.cuda.synchronize()

    reference_o = torch.empty_like(case["o"])
    reference_state = torch.empty_like(case["final_state"])
    _run_oracle(case, reference_o, reference_state)
    torch.cuda.synchronize()

    for name, tensor in (
        ("tirx output", case["o"]),
        ("tirx final state", case["final_state"]),
        ("frozen output", reference_o),
        ("frozen final state", reference_state),
    ):
        if not torch.isfinite(tensor).all():
            raise AssertionError(f"{name} contains non-finite values")

    torch.testing.assert_close(case["o"], reference_o, atol=2e-3, rtol=1e-3)
    torch.testing.assert_close(case["final_state"], reference_state, atol=1e-3, rtol=1e-4)
    case["config"].validate()


def run_gpu(
    prepared,
    *,
    warmup: int | None = None,
    repeat: int | None = None,
    timer: str | None = None,
    backend_config=None,
    **kwargs: Any,
) -> dict[str, Any]:
    config = dict(prepared["config"])
    config.update(kwargs)
    kwargs = config
    executable = prepared["executable"]
    rounds = kwargs.pop("rounds", 5)
    cooldown_s = kwargs.pop("cooldown_s", 1.0)
    if not torch.cuda.is_available():
        raise SkipTest("CUDA is required for GDN prefill SM100 benchmark")
    capability = torch.cuda.get_device_capability()
    if capability[0] != 10:
        raise SkipTest(f"GDN prefill SM100 requires compute capability 10.x, got {capability}")

    from tirx_kernels.runner import bench

    case = prepare_data(**kwargs)
    args = _tirx_args(case)

    def _flashinfer_cutedsl_builder():
        reference_o = torch.empty_like(case["o"])
        reference_state = torch.empty_like(case["final_state"])

        # First execution performs CuTeDSL JIT and initializes its persistent
        # workspace; subsequent executions are launch-only warmups.
        _run_oracle(case, reference_o, reference_state)
        for _ in range(2):
            _run_oracle(case, reference_o, reference_state)
        torch.cuda.synchronize()

        def launch():
            _run_oracle(case, reference_o, reference_state)

        return launch

    return bench(
        {"tirx": lambda: executable(*args)},
        warmup=warmup,
        repeat=repeat,
        timer=timer,
        references={"flashinfer_cutedsl": _flashinfer_cutedsl_builder},
        rounds=rounds,
        cooldown_s=cooldown_s,
    )


def run_bench(
    *,
    warmup: int | None = None,
    repeat: int | None = None,
    timer: str | None = None,
    backend_config=None,
    **kwargs: Any,
) -> dict[str, Any]:
    config = dict(kwargs)
    protocol = {name: config.pop(name) for name in ("rounds", "cooldown_s") if name in config}
    prepared = prepare_bench(**config, backend_config=backend_config)
    return prepared.run_gpu(warmup=warmup, repeat=repeat, timer=timer, **protocol)


__all__ = ["CONFIGS", "KERNEL_META", "get_kernel", "prepare_data", "run_bench", "run_test"]
