# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""KDA backward for packed sequences (original.py), decomposed into MK tasks and links.

The five kernel factories are the original's bodies with their synchronization declared (records/kda_backward_packed/plan.md); the host side
(schedules, setup, data, configurations) and the module-level helpers are the original's, imported.
"""

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import R, W

from tirx_kernels.kda.kda_backward_packed import (  # noqa: F401
    A_BYTES,
    AQK_BYTES,
    BULK_COMMIT,
    BULK_WAIT,
    BULK_WAIT_READ,
    CHUNK,
    D,
    FENCE_ASYNC,
    G_BYTES,
    KV_BYTES,
    MMA_SS,
    Op,
    SBO_UNITS,
    TC_FENCE_AFTER,
    TC_FENCE_BEFORE,
    TC_LD32,
    TC_LD4,
    TC_LD8,
    TC_LD_HALF32,
    TC_ST16,
    TC_ST32,
    TC_ST8,
    TMA_LD,
    TMA_PREFETCH,
    TMA_ST,
    UNITS_PER_STAGE,
    WAIT_LD,
    WAIT_ST,
    _CUDA_MBAR_WAIT,
    _gate_offset,
    _load_bf16_f32,
    _load_gate,
    _needs_stable,
    _ptx_mbarrier_wait,
    _state_needs_stable,
    idesc,
    mma_chain,
    mma_chain_ta,
)

MK_FACTORIES = (
    "make_range_guard",
    "make_native_mega_kernel",
    "make_mega_kernel",
    "make_retry_mega_kernel",
    "make_native_fused_kernel",
    "make_fused_kernel",
)


def make_range_guard(HV, PARTS, *, backend_config=None):
    @txl.kernel()
    def guard(
        v: txl.Tensor((txl.int64(),), "bfloat16"),
        do: txl.Tensor((txl.int64(),), "bfloat16"),
        h0: txl.Tensor((txl.int64(),), "float32"),
        dht: txl.Tensor((txl.int64(),), "float32"),
        g: txl.Tensor((txl.int64(),), "float32"),
        cu: txl.Tensor((txl.int64(),), "int64"),
        flags: txl.Tensor((txl.int64(),), "int32"),
        num_entries: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=num_entries, block=4 * 32),
            backend_config=backend_config,
        )

        guard_tid = txl.thread_id()
        guard_entry = txl.cast(txl.cta_id(), "int32")
        guard_chain = guard_entry // PARTS
        guard_partition = guard_entry % PARTS
        guard_seq = guard_chain // HV
        guard_hv = guard_chain % HV
        launcher = mk.link()
        # Views of the flat inputs the permissions name (no instruction).
        g3 = txl.decl_tensor((g.shape[0] // (HV * D), HV, D), "float32", data=g.data)
        v3 = txl.decl_tensor((v.shape[0] // (HV * D), HV, D), "bfloat16", data=v.data)
        do3 = txl.decl_tensor((do.shape[0] // (HV * D), HV, D), "bfloat16", data=do.data)
        with mk.task("guard_entry", guard_entry):
            mk.take(launcher, guard_entry, owns=R(cu[guard_seq : guard_seq + 2]))
            guard_bos = txl.local_scalar("int64")
            guard_eos = txl.local_scalar("int64")
            txl.ptx.ld.global_.s64(guard_bos, cu.ptr_to([guard_seq]))
            txl.ptx.ld.global_.s64(guard_eos, cu.ptr_to([guard_seq + 1]))
            mk.take(
                launcher,
                guard_entry,
                owns=(
                    R(g3[guard_bos:guard_eos, guard_hv, :]),
                    R(v3[guard_bos:guard_eos, guard_hv, :]),
                    R(do3[guard_bos:guard_eos, guard_hv, :]),
                    R(h0[txl.cast(guard_chain, "int64") * (D * D) : txl.cast(guard_chain, "int64") * (D * D) + D * D]),
                    R(dht[txl.cast(guard_chain, "int64") * (D * D) : txl.cast(guard_chain, "int64") * (D * D) + D * D]),
                    W(flags[guard_entry : guard_entry + 1]),
                ),
            )
            guard_bad_gate = txl.local_scalar("bool", init=False)
            guard_chunk = txl.local_scalar("int64", init=txl.cast(guard_tid // 32, "int64"))
            with txl.while_(guard_bos + 64 * guard_chunk < guard_eos):
                # Each warp issues four independent chunk-end loads before consuming
                # them. Clamping the final group only duplicates the last real end;
                # the CTA-wide existential gate predicate is unchanged.
                guard_gates = txl.alloc_local([16], "float32")
                for batch in range(4):
                    guard_token = txl.min(
                        guard_bos + 64 * (guard_chunk + 4 * batch) + 63, guard_eos - 1
                    )
                    guard_pos = (guard_token * HV + guard_hv) * D + (guard_tid % 32) * 4
                    txl.ptx["ld.global.v4.f32"](
                        *(guard_gates[4 * batch + z] for z in range(4)), g.ptr_to([guard_pos])
                    )
                for z in range(16):
                    txl.assign(guard_bad_gate, guard_bad_gate | (guard_gates[z] < txl.float32(-4.0)))
                txl.assign(guard_chunk, guard_chunk + txl.int64(16))
            guard_gate_count = txl.local_scalar("uint32")
            txl.ptx.bar.red.popc.u32(
                guard_gate_count, txl.uint32(0), txl.uint32(128), txl.ptx.pred(guard_bad_gate)
            )
            guard_bad = txl.local_scalar("bool", init=False)
            with txl.if_(guard_gate_count != txl.uint32(0)), txl.then_():
                guard_token = txl.local_scalar(
                    "int64", init=guard_bos + txl.cast(guard_tid // 8 + 16 * guard_partition, "int64")
                )
                with txl.while_(guard_token < guard_eos):
                    guard_pos = (guard_token * HV + guard_hv) * D + (guard_tid % 8) * 16
                    for inputs in (v, do):
                        words = txl.alloc_local([8], "uint32")
                        txl.ptx["ld.global.v8.b32"](
                            *(words[z] for z in range(8)), inputs.ptr_to([guard_pos])
                        )
                        for z in range(8):
                            word = words[z]
                            txl.assign(
                                guard_bad,
                                guard_bad
                                | ((word & txl.uint32(0x7FFF)) > txl.uint32(0x4080))
                                | (
                                    ((word >> txl.uint32(16)) & txl.uint32(0x7FFF)) > txl.uint32(0x4080)
                                ),
                            )
                    txl.assign(guard_token, guard_token + txl.int64(16 * PARTS))
                guard_state_i = txl.local_scalar("int32", init=guard_tid * 4 + 512 * guard_partition)
                with txl.while_(guard_state_i < txl.int32(D * D)):
                    guard_pos = txl.cast(guard_chain, "int64") * (D * D) + guard_state_i
                    for inputs in (h0, dht):
                        words = txl.alloc_local([4], "uint32")
                        txl.ptx["ld.global.v4.b32"](
                            *(words[z] for z in range(4)), inputs.ptr_to([guard_pos])
                        )
                        for z in range(4):
                            txl.assign(
                                guard_bad,
                                guard_bad
                                | ((words[z] & txl.uint32(0x7FFFFFFF)) > txl.uint32(0x3F800000)),
                            )
                    txl.assign(guard_state_i, guard_state_i + txl.int32(512 * PARTS))
            guard_count = txl.local_scalar("uint32")
            txl.ptx.bar.red.popc.u32(
                guard_count, txl.uint32(0), txl.uint32(128), txl.ptx.pred(guard_bad)
            )
            with txl.if_(guard_tid == 0), txl.then_():
                guard_mode = txl.Select(
                    guard_gate_count != txl.uint32(0), txl.uint32(1), txl.uint32(0)
                ) | txl.Select(guard_count != txl.uint32(0), txl.uint32(2), txl.uint32(0))
                txl.ptx.st.global_.u32(flags.ptr_to([guard_entry]), guard_mode)

    return guard


def make_native_mega_kernel(HQ: int, HV: int, static_grid=None, *, backend_config=None):
    txl.MBarrier._wait = _ptx_mbarrier_wait
    G = HV // HQ
    HALF_DA_READOUT = HQ < 96
    HALF_XY_READOUT = HQ < 96
    HQK64 = txl.int64(HQ * D)
    G = HV // HQ
    HQK = HQ * D
    HVK = HV * D
    HVK64 = txl.int64(HVK)

    F_KV, F_AKK, F_HS, F_G, F_KG, F_KBG, F_VB = 0, 4, 6, 10, 14, 18, 22

    B_QK, B_DO, B_G, B_AQK, B_AKK, B_T2, B_DHB, B_DV2 = 0, 4, 8, 12, 13, 14, 16, 20

    MAXSEQ = 64
    TM_H, TM_W0, TM_U0, TM_KT, TM_VT = 0, 128, 256, 384, 448
    TM_DH, TM_BW, TM_DV2, TM_QT, TM_KTB, TM_T1, TM_KB = 0, 128, 192, 256, 320, 384, 448

    T1, T2, T3, T5, T6, DHB = 0, 2, 4, 8, 10, 12
    DV2, ZT, DVB, DAM = 6, 8, 6, 9
    PB0, PB1 = 12, 14
    ST_Q, ST_K, ST_V, ST_G = 12, 14, 16, 8
    S_DO, S_H, S_AQK, S_AKK = 18, 20, 24, 25
    IN_BYTES = 3 * CHUNK * D * 2
    EG_BYTES = CHUNK * D * 2
    DO_BYTES = CHUNK * D * 2
    H_BYTES = D * D * 2

    TM_ADQ, TM_ADK = 0, 64
    S1, S2, S3, S4, S6, S5 = 128, 192, 256, 320, 384, 448
    TMEM_COLS = 512

    @txl.kernel()
    def kda_bwd_native_mega(
        q: txl.Tensor((txl.int64(),), "bfloat16"),
        k: txl.Tensor((txl.int64(),), "bfloat16"),
        v: txl.Tensor((txl.int64(),), "bfloat16"),
        beta: txl.Tensor((txl.int64(),), "bfloat16"),
        aqk: txl.Tensor((txl.int64(),), "bfloat16"),
        akk: txl.Tensor((txl.int64(),), "bfloat16"),
        g: txl.Tensor((txl.int64(),), "float32"),
        egcache: txl.Tensor((txl.int64(),), "bfloat16"),
        do: txl.Tensor((txl.int64(),), "bfloat16"),
        dht: txl.Tensor((txl.int64(),), "float32"),
        h0: txl.Tensor((txl.int64(),), "float32"),
        hsnap: txl.Tensor((txl.int64(),), "bfloat16"),
        dhsnap: txl.Tensor((txl.int64(),), "bfloat16"),
        cu_seqlens: txl.Tensor((txl.int64(),), "int64"),
        dq: txl.Tensor((txl.int64(),), "float32"),
        dk: txl.Tensor((txl.int64(),), "float32"),
        dv: txl.Tensor((txl.int64(),), "bfloat16"),
        db: txl.Tensor((txl.int64(),), "float32"),
        dg: txl.Tensor((txl.int64(),), "float32"),
        dh0: txl.Tensor((txl.int64(),), "float32"),
        stream_counter: txl.Tensor((txl.int64(),), "int32"),
        flags: txl.Tensor((txl.int64(),), "int64"),
        stream_tab: txl.Tensor((txl.int64(),), "int32"),
        item_tab: txl.Tensor((txl.int64(),), "int32"),
        seq_tab: txl.Tensor((txl.int64(),), "int32"),
        q_map: txl.Ptr(txl.TensorMap),
        k_map: txl.Ptr(txl.TensorMap),
        v_map: txl.Ptr(txl.TensorMap),
        g_map: txl.Ptr(txl.TensorMap),
        eg_map: txl.Ptr(txl.TensorMap),
        do_map: txl.Ptr(txl.TensorMap),
        aqk_map: txl.Ptr(txl.TensorMap),
        akk_map: txl.Ptr(txl.TensorMap),
        h_map: txl.Ptr(txl.TensorMap),
        dh_map: txl.Ptr(txl.TensorMap),
        scale: "float32",
        num_seqs: "int32",
        num_items: "int32",
        num_ctas: "int32",
        epoch: "int32",
        range_flags: txl.Tensor((txl.int64(),), "int32"),
        range_entries: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=num_ctas if static_grid is None else static_grid, block=12 * 32
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        native_modes = txl.local_scalar("uint32", init=txl.uint32(0))
        native_idx = txl.local_scalar("int32", init=txl.thread_id())
        with txl.while_(native_idx < range_entries):
            native_part = txl.local_scalar("uint32")
            txl.ptx.ld.global_.u32(native_part, range_flags.ptr_to([native_idx]))
            txl.assign(native_modes, native_modes | native_part)
            txl.assign(native_idx, native_idx + txl.int32(384))
        native_pred = txl.local_scalar("bool", init=(native_modes & txl.uint32(1)) != txl.uint32(0))
        native_count = txl.local_scalar("uint32")
        txl.ptx.bar.red.popc.u32(
            native_count, txl.uint32(0), txl.uint32(384), txl.ptx.pred(native_pred)
        )
        with txl.if_(native_count != txl.uint32(0)), txl.then_():
            txl.return_(txl.int32(0))
        for buf in (q, k, v, aqk, akk, g, egcache, do, hsnap, dhsnap):
            txl.keep_alive(buf.data)
        num_chains = num_seqs * txl.int32(HV)
        num_streams = num_chains * txl.int32(2)
        total_work = num_streams + num_items
        cta = txl.local_scalar("int32", init=txl.cast(txl.cta_id(), "int32"))
        ITEM_RING = 4

        ep64 = txl.local_scalar("int64", init=txl.cast(epoch, "int64") * txl.int64(1 << 32))

        sp = txl.specialize()
        cg = sp.role("cg", warps=list(range(8)), regs=208)
        auxg = sp.warpgroup("aux", warps=[8, 9, 10, 11], regs=88)
        loader = sp.role("loader", warps=[8], group=auxg)
        mma = sp.role("mma", warps=[9], group=auxg)
        w10 = sp.role("w10", warps=[10], group=auxg)
        w11 = sp.role("w11", warps=[11], group=auxg)

        smem = txl.smem_pool()
        s_tmem = smem.alloc((4,), "int32", align=16)

        p_kv = txl.Pipeline(smem, 1, full="tma", empty="tcgen05")
        p_akk1 = txl.Pipeline(smem, 2, full="tma", empty="tcgen05")
        p_tiles = txl.Pipeline(smem, 2, full="mbar", empty="tcgen05", init_full=256)
        p_hs = txl.Pipeline(smem, 1, full="mbar", empty="mbar", init_full=256, init_empty=9)
        p_w = txl.Pipeline(smem, 2, full="tcgen05", empty="mbar", init_empty=256)
        p_vn = txl.Pipeline(smem, 1, full="tcgen05", empty="mbar", init_empty=256)
        p_g = txl.Pipeline(smem, 1, full="tma", empty="mbar", init_full=33, init_empty=256)
        b_kvT_done = txl.TCGen05Bar(smem, 1)
        b_kvT_done.init(1)
        b_kv_read = txl.MBarrier(smem, 1)
        b_kv_read.init(256)

        p_qk = txl.Pipeline(smem, 1, full="tma", empty="tcgen05")
        b_qkT_done = txl.TCGen05Bar(smem, 1)
        b_qkT_done.init(1)
        b_qk_read = txl.MBarrier(smem, 1)
        b_qk_read.init(256)
        b_g_full = txl.TMABar(smem, 1)
        b_g_full.init(33)
        b_g_free = txl.MBarrier(smem, 1)
        b_g_free.init(256)
        b_bdo_full = txl.TMABar(smem, 2)
        b_bdo_full.init(1)
        b_baqk_full = txl.TMABar(smem, 1)
        b_baqk_full.init(1)
        b_baqk_masked = txl.MBarrier(smem, 1)
        b_baqk_masked.init(32)
        b_baqk_empty = txl.TCGen05Bar(smem, 1)
        b_baqk_empty.init(1)
        b_bakk_full = txl.TMABar(smem, 1)
        b_bakk_full.init(1)
        b_bakk_empty = txl.TCGen05Bar(smem, 1)
        b_bakk_empty.init(1)
        b_dhb_stored = txl.MBarrier(smem, 1)
        b_dhb_stored.init(1)
        MB = {}
        for nm in ("prep_ready", "wT_ready", "dhb_ready", "dv2T_ready"):
            MB[nm] = txl.MBarrier(smem, 1)
            MB[nm].init(256)
        TC = {}
        for nm in ("W_done", "dv2_done", "dh_done"):
            TC[nm] = txl.TCGen05Bar(smem, 1)
            TC[nm].init(1)

        b_in_full = txl.TMABar(smem, 1)
        b_in_full.init(33)
        b_eg_full = txl.TMABar(smem, 1)
        b_eg_full.init(1)
        b_mid_free = txl.MBarrier(smem, 1)
        b_mid_free.init(256)
        b_qk_free = txl.MBarrier(smem, 1)
        b_qk_free.init(256)
        b_do_full = txl.TMABar(smem, 1)
        b_do_full.init(1)
        b_h_full = txl.TMABar(smem, 1)
        b_h_full.init(1)
        b_dhb_full = txl.TMABar(smem, 1)
        b_dhb_full.init(1)
        b_aqk_full = txl.TMABar(smem, 1)
        b_aqk_full.init(1)
        b_akk_full = txl.TMABar(smem, 2)
        b_akk_full.init(1)
        b_do_empty = txl.TCGen05Bar(smem, 1)
        b_do_empty.init(1)
        b_h_free = txl.MBarrier(smem, 1)
        b_h_free.init(256)
        b_aqk_empty = txl.TCGen05Bar(smem, 1)
        b_aqk_empty.init(1)
        b_akk_empty = txl.TCGen05Bar(smem, 2)
        b_akk_empty.init(1)
        mbg_names = [
            "t_early",
            "zT_ready",
            "vnT_ready",
            "dv2T_ready",
            "dAqk_tile_ready",
            "dAm_ready",
            "X_ready",
            "intra_ready",
            "dv_epi_done",
        ]
        MBG = {}
        for nm in mbg_names:
            MBG[nm] = txl.MBarrier(smem, 1)
            MBG[nm].init(256)
        b_dg0_ready = txl.MBarrier(smem, 1)
        b_dg0_ready.init(256)
        b_aqk_masked = txl.MBarrier(smem, 1)
        b_aqk_masked.init(64)
        b_akk_masked = txl.MBarrier(smem, 2)
        b_akk_masked.init(64)
        tcg_names = [
            "Z_done",
            "Vn_done",
            "dv2_done",
            "dAqk_done",
            "dk_done",
            "dAs_done",
            "dvb_done",
            "X_done",
            "Y_done",
            "dq2_done",
            "dkt_done",
            "chunk_done",
            "xT_done",
        ]
        TCG = {}
        for nm in tcg_names:
            TCG[nm] = txl.TCGen05Bar(smem, 1)
            TCG[nm].init(1)

        TT = smem.alloc((27, 64, 64), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_beta1 = smem.alloc((2, CHUNK), "float32", align=16)
        s_bbeta = smem.alloc((2, CHUNK), "float32", align=16)

        s_beta = smem.alloc((2, 64), "float32", align=16)
        s_dgk = smem.alloc((2, 128), "float32", align=16)

        s_seq = smem.alloc((MAXSEQ, 4), "int32", align=16)

        s_work = smem.alloc((ITEM_RING,), "int32", align=16)
        b_work = txl.MBarrier(smem, ITEM_RING)
        b_work.init(1)
        # Repair (records/kda_backward_packed/plan.md, Defects): the MMA warp and warps 10-11 free a slot after reading its word; the loader
        # waits before the next word overwrites it.
        b_work_free = txl.MBarrier(smem, ITEM_RING)
        b_work_free.init(3)
        # Repair (records/kda_backward_packed/plan.md, Defects): a dO slot's own release (the dh MMA's commit), which the loader waits two
        # rounds later; dh_done alone could pass a generation before the loader's wait returned (M-gen).
        b_do_free = txl.TCGen05Bar(smem, 2)
        b_do_free.init(1)
        s_ident = smem.alloc((256,), "bfloat16", align=128)

        # ---- MK: links on the source's barriers and flags (records/kda_backward_packed/plan.md, native megakernel) ----------------------------
        launcher = mk.link()

        def link(bar):
            return mk.link(mk.contracts.Mbarrier, bar)

        # Stream phase: the forward recurrence's rings.
        l_kv_full, l_kv_empty = link(p_kv.full), link(p_kv.empty)
        l_akk1_full, l_akk1_empty = link(p_akk1.full), link(p_akk1.empty)
        l_tiles_full, l_tiles_empty = link(p_tiles.full), link(p_tiles.empty)
        l_hs_full, l_hs_empty = link(p_hs.full), link(p_hs.empty)
        l_w_full, l_w_empty = link(p_w.full), link(p_w.empty)
        l_vn_full, l_vn_empty = link(p_vn.full), link(p_vn.empty)
        l_g_full, l_g_empty = link(p_g.full), link(p_g.empty)
        l_kvT_done, l_kv_read = link(b_kvT_done), link(b_kv_read)
        # Stream phase: the backward recurrence's rings.
        l_qk_full, l_qk_empty = link(p_qk.full), link(p_qk.empty)
        l_qkT_done, l_qk_read = link(b_qkT_done), link(b_qk_read)
        l_bg_full, l_bg_free = link(b_g_full), link(b_g_free)
        l_bdo_full = link(b_bdo_full)
        l_baqk_full, l_baqk_masked, l_baqk_empty = link(b_baqk_full), link(b_baqk_masked), link(b_baqk_empty)
        l_bakk_full, l_bakk_empty = link(b_bakk_full), link(b_bakk_empty)
        l_dhb_stored = link(b_dhb_stored)
        LMBS = {nm: link(MB[nm]) for nm in MB}
        LTCS = {nm: link(TC[nm]) for nm in TC}
        l_do_free = link(b_do_free)
        # Item phase.
        l_in_full, l_eg_full, l_mid_free = link(b_in_full), link(b_eg_full), link(b_mid_free)
        l_do_full, l_do_empty = link(b_do_full), link(b_do_empty)
        l_h_full, l_h_free, l_dhb_full = link(b_h_full), link(b_h_free), link(b_dhb_full)
        l_aqk_full, l_aqk_masked, l_aqk_empty = link(b_aqk_full), link(b_aqk_masked), link(b_aqk_empty)
        l_akk_full, l_akk_masked, l_akk_empty = link(b_akk_full), link(b_akk_masked), link(b_akk_empty)
        l_dg0 = link(b_dg0_ready)
        LMB = {nm: link(MBG[nm]) for nm in mbg_names}
        LTC = {nm: link(TCG[nm]) for nm in tcg_names}
        # The 384-thread barrier after every stream: what a stream leaves goes to the next unit through it.
        l_bar5 = mk.link(mk.contracts.NamedBarrier, count=384, rendezvous=True)
        BAR5 = (5,)
        # The single-writer progress flags: (epoch << 32) + chunks published, one storer per stream.
        l_flags = mk.link(mk.contracts.Counter, flags, publication="ge")
        l_ident = mk.link(mk.contracts.NamedBarrier, count=384, rendezvous=True)
        l_bar6 = mk.link(mk.contracts.NamedBarrier, count=256, rendezvous=True)

        # Views of the flat tensors the permissions name (no instruction).
        n_tok = q.shape[0] // HQK
        q_v = txl.decl_tensor((n_tok, HQ, D), "bfloat16", data=q.data)
        k_v = txl.decl_tensor((n_tok, HQ, D), "bfloat16", data=k.data)
        v_v = txl.decl_tensor((n_tok, HV, D), "bfloat16", data=v.data)
        do_v = txl.decl_tensor((n_tok, HV, D), "bfloat16", data=do.data)
        g_v = txl.decl_tensor((n_tok, HV, D), "float32", data=g.data)
        eg_v = txl.decl_tensor((n_tok, HV, D), "bfloat16", data=egcache.data)
        beta_v = txl.decl_tensor((n_tok, HV), "bfloat16", data=beta.data)
        aqk_v = txl.decl_tensor((n_tok, HV, CHUNK), "bfloat16", data=aqk.data)
        akk_v = txl.decl_tensor((n_tok, HV, CHUNK), "bfloat16", data=akk.data)
        hsnap_v = txl.decl_tensor((hsnap.shape[0] // (HV * D * D), HV, D, D), "bfloat16", data=hsnap.data)
        dhsnap_v = txl.decl_tensor((dhsnap.shape[0] // (HV * D * D), HV, D, D), "bfloat16", data=dhsnap.data)
        h0_v = txl.decl_tensor((num_chains, D, D), "float32", data=h0.data)
        dht_v = txl.decl_tensor((num_chains, D, D), "float32", data=dht.data)
        dh0_v = txl.decl_tensor((num_chains, D, D), "float32", data=dh0.data)
        dq_v = txl.decl_tensor((n_tok, HQ, D), "float32", data=dq.data)
        dk_v = txl.decl_tensor((n_tok, HQ, D), "float32", data=dk.data)
        dv_v = txl.decl_tensor((n_tok, HV, D), "bfloat16", data=dv.data)
        db_v = txl.decl_tensor((n_tok, HV), "float32", data=db.data)
        dg_v = txl.decl_tensor((n_tok, HV, D), "float32", data=dg.data)

        def keep_hi(keep, lo, hi):
            return hi if keep is True else txl.if_then_else(keep, hi, lo)

        def tt(lo, hi, access=W, keep=True):
            """TT stages [lo, hi); empty where `keep` is false (marker-only)."""
            return access(TT.buf[lo : keep_hi(keep, lo, hi)])

        def tmem(lo, hi, access=W, keep=True):
            """Tensor Memory columns [lo, hi) of all 128 lanes; empty where `keep` is false."""
            return access((s_tmem, 0, 128, lo, keep_hi(keep, lo, hi)))

        def tok_rows(view, t0, nrows, head, keep=True):
            """Rows [t0, t0 + nrows) of one head of a token-major view, clipped to the tensor (marker-only)."""
            lo = txl.cast(t0, "int64")
            hi = txl.min(lo + txl.cast(nrows, "int64"), txl.cast(n_tok, "int64"))
            return view[lo : keep_hi(keep, lo, hi), head]

        def warp_tmem(lo, width):
            """This compute warp's lanes and its warpgroup's `width` columns from `lo` (each warp's own part)."""
            jw = txl.warp_id_in_role()
            c0 = lo + (jw >> 2) * width
            return W((s_tmem, (jw & 3) * 32, (jw & 3) * 32 + 32, c0, c0 + width))

        def warp_rows(stage0):
            """This compute warp's 32 rows of the [128][64] tile at stage0/stage0+1 of its warpgroup (thread x
            writes row x & 63 of stage stage0 + 2 * wg + (x >> 6))."""
            jw = txl.warp_id_in_role()
            st = stage0 + (jw >> 2) * 2 + ((jw & 3) >> 1)
            r0 = ((jw & 3) & 1) * 32
            return TT.buf[st, r0 : r0 + 32]

        def lid(a, b):
            """A launcher round id from a pair."""
            return a * txl.int32(65536) + b

        # The rings whose first wait passes on the initial phase: their memory comes from the launch (each unit's
        # first round takes it there), so the initial phase hands over nothing.
        for l_first in (l_kv_empty, l_g_empty, l_hs_empty, l_kv_read, l_qk_empty, l_qk_read, l_bg_free,
                        LTC["chunk_done"], l_h_free):
            mk.give(l_first, 0, at=(0,), completion="init", owns=())
        for s in range(2):
            mk.give(l_akk1_empty, s, at=(s,), completion="init", owns=())

        with txl.if_(txl.thread_id() == 0), txl.then_():
            txl.ptx.st.shared.s32(txl.address_of(s_tmem[1]), txl.int32(0))
            txl.ptx.fence.mbarrier_init.release.cluster()
        with txl.if_(txl.thread_id() < txl.int32(256)), txl.then_():
            tid_i = txl.thread_id()
            n_i = tid_i >> 4
            k_i = tid_i & txl.int32(15)
            ident_i = (
                (n_i >> 3) * txl.int32(128)
                + (k_i >> 3) * txl.int32(64)
                + (n_i & txl.int32(7)) * txl.int32(8)
                + (k_i & txl.int32(7))
            )
            with mk.task("identity", tid_i):
                mk.take(launcher, tid_i, owns=W(s_ident[ident_i : ident_i + 1]))
                txl.ptx.st.shared.u16(
                    s_ident.ptr_to(
                        [
                            (n_i >> 3) * txl.int32(128)
                            + (k_i >> 3) * txl.int32(64)
                            + (n_i & txl.int32(7)) * txl.int32(8)
                            + (k_i & txl.int32(7))
                        ]
                    ),
                    txl.cast(txl.Select(n_i == k_i, txl.int32(0x3F80), txl.int32(0)), "uint16"),
                )
                txl.ptx[FENCE_ASYNC]()
                mk.give(l_ident, 0, at=(0,), owns=W(s_ident[ident_i : ident_i + 1]))
        # The source's CTA barrier publishes the identity operand to every thread (a rendezvous link).
        # Warps 8-11 arrive in an occurrence of their own (a give and its take belong to different Tile occurrences).
        with txl.if_(txl.thread_id() >= txl.int32(256)), txl.then_():
            with mk.task("identity_join_arrive", 0):
                mk.give(l_ident, 0, at=(0,), owns=())
        with mk.task("identity_join", 0):
            mk.take(l_ident, 0, at=(0,), owns=R(s_ident[0:256]))
            mk.give(launcher, 0, owns=R(s_ident[0:256]))
        with txl.if_(txl.warp_id() == 8), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                txl.address_of(s_tmem[0]), txl.uint32(TMEM_COLS)
            )
        with txl.if_((txl.warp_id() == 0) & (num_seqs <= txl.int32(MAXSEQ))), txl.then_():
            lane0 = txl.lane_id()
            with txl.serial((num_seqs + txl.int32(31)) >> 5) as blk:
                i = blk * txl.int32(32) + lane0
                with txl.if_(i < num_seqs), txl.then_():
                    st4 = txl.alloc_local([4], "int32")
                    txl.ptx["ld.global.nc.v4.s32"](
                        st4[0], st4[1], st4[2], st4[3], seq_tab.ptr_to([i * txl.int32(4)])
                    )
                    for j in range(4):
                        txl.ptx.st.shared.s32(txl.address_of(s_seq[i, j]), st4[j])
        with txl.if_(txl.thread_id() == 0), txl.then_():
            txl.ptx.st.shared.s32(txl.address_of(s_work[0]), cta)
            b_work.arrive(0)
        txl.cuda.cta_sync()

        def elected():
            return txl.cuda.elect_sync() != txl.uint32(0)

        def tmem_preamble():
            tmv = txl.alloc_local([1], "int32")
            txl.ptx.ld.volatile.shared.s32(tmv[0], txl.address_of(s_tmem[0]))
            return tmv

        def pack_bf16x2(dst, lo, hi):
            txl.ptx.cvt.rn.bf16x2.f32(dst, hi, lo)

        def make_phaser():
            """Sequential IKET ranges for one role: phase(name) ends the current range and starts the next."""
            tok = txl.alloc_local([1], "uint32")
            txl.assign(tok[0], txl.cuda.iket.sentinel_token("idle"))

            def phase(name):
                txl.cuda.iket.range_end(tok[0])
                txl.assign(tok[0], txl.cuda.iket.range_start(name))

            def phase_end():
                txl.cuda.iket.range_end(tok[0])
                txl.assign(tok[0], txl.cuda.iket.sentinel_token("idle"))

            return phase, phase_end

        def bf16_bits_to_f32(u16val):
            return txl.reinterpret(txl.cast(u16val, "uint32") << txl.uint32(16), ty="float32")

        def lo(w):
            return txl.reinterpret(w << txl.uint32(16), ty="float32")

        def hi(w):
            return txl.reinterpret(w & txl.uint32(0xFFFF0000), ty="float32")

        def seq_info(seq):
            """(bos, seq_len, nch) of a sequence from the SMEM table, or from cu_seqlens when it does not fit."""
            bos = txl.local_scalar("int64", init=txl.int64(0))
            seq_len = txl.local_scalar("int32", init=txl.int32(0))
            with txl.if_(num_seqs <= txl.int32(MAXSEQ)):
                with txl.then_():
                    b32 = txl.local_scalar("int32")
                    txl.ptx.ld.shared.s32(b32, txl.address_of(s_seq[seq, 0]))
                    txl.assign(bos, txl.cast(b32, "int64"))
                    txl.ptx.ld.shared.s32(seq_len, txl.address_of(s_seq[seq, 1]))
                with txl.else_():
                    cs = txl.alloc_local([2], "int64")
                    txl.ptx.ld.global_.s64(cs[0], cu_seqlens.ptr_to([seq]))
                    txl.ptx.ld.global_.s64(cs[1], cu_seqlens.ptr_to([seq + txl.int32(1)]))
                    txl.assign(bos, cs[0])
                    txl.assign(seq_len, txl.cast(cs[1] - cs[0], "int32"))
            nch = txl.local_scalar("int32", init=(seq_len + txl.int32(CHUNK - 1)) >> 6)
            return bos, seq_len, nch

        def stream_coords(s):
            """Stream rank s -> (is_fwd, seq, hv, hq, bos, seq_len, nch) from the host-built stream table."""
            sv = txl.local_scalar("int32")
            txl.ptx.ld.global_.nc.s32(sv, stream_tab.ptr_to([s]))
            is_fwd = txl.local_scalar("int32", init=sv >> txl.int32(30))
            seq = txl.local_scalar("int32", init=(sv >> txl.int32(15)) & txl.int32(0x7FFF))
            hv = txl.local_scalar("int32", init=sv & txl.int32(0x7FFF))
            hq = txl.local_scalar("int32", init=hv // txl.int32(G))
            bos, seq_len, nch = seq_info(seq)
            return is_fwd, seq, hv, hq, bos, seq_len, nch

        def chunk_base(seq):
            cb = txl.local_scalar("int32", init=txl.int32(0))
            with txl.if_(num_seqs <= txl.int32(MAXSEQ)):
                with txl.then_():
                    txl.ptx.ld.shared.s32(cb, txl.address_of(s_seq[seq, 3]))
                with txl.else_():
                    with txl.serial(seq) as i:
                        cs = txl.alloc_local([2], "int64")
                        txl.ptx.ld.global_.s64(cs[0], cu_seqlens.ptr_to([i]))
                        txl.ptx.ld.global_.s64(cs[1], cu_seqlens.ptr_to([i + 1]))
                        txl.assign(
                            cb,
                            cb + ((txl.cast(cs[1] - cs[0], "int32") + txl.int32(CHUNK - 1)) >> 6),
                        )
            return cb

        def chunk_rows(seq_len, n):
            return txl.min(txl.int32(CHUNK), seq_len - n * txl.int32(CHUNK))

        def load_beta_lanes(dst_ptr_fn, bos, hv, n, rows):
            """Loader warp: every lane fetches beta for tokens lane and lane+32 of the chunk."""
            lane = txl.lane_id()
            for j in range(2):
                t = lane + txl.int32(32 * j)
                tokc = bos + txl.cast(
                    n * txl.int32(CHUNK) + txl.min(t, rows - txl.int32(1)), "int64"
                )
                u = txl.local_scalar("uint16")
                txl.ptx.ld.global_.nc.u16(
                    u, beta.ptr_to([tokc * txl.int64(HV) + txl.cast(hv, "int64")])
                )
                val = txl.Select(t < rows, bf16_bits_to_f32(u), txl.float32(0.0))
                txl.ptx.st.shared.f32(dst_ptr_fn(t), val)

        def seq_len_of(sq):
            cs = txl.alloc_local([2], "int64")
            txl.ptx.ld.global_.s64(cs[0], cu_seqlens.ptr_to([sq]))
            txl.ptx.ld.global_.s64(cs[1], cu_seqlens.ptr_to([sq + 1]))
            return cs[0], txl.cast(cs[1] - cs[0], "int32")

        def item_coords(item):
            """Item index -> (c, hq, seq, n, bos, rows, nch).

            (seq, n) comes from the host-built table, which orders chunks by their predicted
            recurrence readiness (both streams of the sequence have published the chunk); the
            qk-head index is the fastest-varying component.
            """
            pos = txl.local_scalar("int32", init=item // txl.int32(HQ))
            hq = txl.local_scalar("int32", init=item - pos * txl.int32(HQ))
            iv = txl.local_scalar("int32")
            txl.ptx.ld.global_.nc.s32(iv, item_tab.ptr_to([pos]))
            seq = txl.local_scalar("int32", init=iv >> txl.int32(16))
            n = txl.local_scalar("int32", init=iv & txl.int32(0xFFFF))
            bos, seq_len, nch = seq_info(seq)
            cb = chunk_base(seq)
            c = txl.local_scalar("int32", init=cb + n)
            rows = txl.local_scalar(
                "int32", init=txl.min(txl.int32(CHUNK), seq_len - n * txl.int32(CHUNK))
            )
            return c, hq, seq, n, bos, rows, nch

        def load_beta_lanes_g(bos, hv, n, rows, slot):
            lane = txl.lane_id()
            for j in range(2):
                t = lane + txl.int32(32 * j)
                tokc = bos + txl.cast(
                    n * txl.int32(CHUNK) + txl.min(t, rows - txl.int32(1)), "int64"
                )
                u = txl.local_scalar("uint16")
                txl.ptx.ld.global_.nc.u16(
                    u, beta.ptr_to([tokc * txl.int64(HV) + txl.cast(hv, "int64")])
                )
                val = txl.Select(
                    t < rows,
                    txl.reinterpret(txl.cast(u, "uint32") << txl.uint32(16), ty="float32"),
                    txl.float32(0.0),
                )
                txl.ptx.st.shared.f32(txl.address_of(s_beta[slot, t]), val)

        def work_free(slot):
            """Repair (records/kda_backward_packed/plan.md): the warp's reads of the slot's word, then lane 0 frees the slot."""
            txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))
            with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                b_work_free.arrive(slot)

        def work_free_wait(j):
            """Repair (records/kda_backward_packed/plan.md): the loader waits until the slot's previous word was read."""
            b_work_free.wait(j % txl.int32(ITEM_RING), ((j // txl.int32(ITEM_RING)) & txl.int32(1)) ^ txl.int32(1))

        def work_wait(j, free=False):
            """The j-th work unit of this CTA (published by the loader); >= total_work means done. ``free``: the
            warp frees the slot (the MMA warp, warps 10-11)."""
            slot = j % txl.int32(ITEM_RING)
            b_work.wait(slot, (j // txl.int32(ITEM_RING)) & txl.int32(1))
            v_ = txl.local_scalar("int32")
            txl.ptx.ld.shared.s32(v_, txl.address_of(s_work[slot]))
            if free is True:
                work_free(slot)
            elif free is not False:
                with txl.if_(free), txl.then_():
                    work_free(slot)
            return v_

        def claim_publish(j):
            """Loader: claim work unit j for the CTA and publish it in the ring."""
            slot = j % txl.int32(ITEM_RING)
            with txl.if_(elected()), txl.then_():
                nxt = txl.local_scalar("int32")
                txl.ptx["atom.acq_rel.gpu.global.add.s32"](
                    nxt, stream_counter.ptr_to([0]), txl.int32(1)
                )
                work_free_wait(j)
                txl.ptx.st.shared.s32(txl.address_of(s_work[slot]), nxt + num_ctas)
                b_work.arrive(slot)

        kk_ = txl.local_scalar("int32", init=txl.int32(0))
        cur = txl.local_scalar("int32", init=work_wait(kk_, free=txl.warp_id() >= txl.int32(9)))

        def g_masker(MROW, name):
            cyc = txl.local_scalar("int32", init=txl.int32(0))
            lane = txl.lane_id()
            rowc = txl.local_scalar("int32", init=MROW * txl.int32(32) + lane)
            item = txl.local_scalar("int32", init=cur - num_streams)
            with txl.while_(cur < total_work):
                txl.assign(item, cur - num_streams)
                c, hq, seq, n, bos, rows, nch_i = item_coords(item)
                # This warp's half of the rows of the Aqk / Akk stages (rows 32 * MROW + lane).
                mrows = lambda st: W(TT.buf[st, MROW * txl.int32(32) : MROW * txl.int32(32) + txl.int32(32)])
                with mk.task(name, item):
                    with txl.serial(G) as gi:
                        par = cyc & txl.int32(1)
                        mk.take(l_aqk_full, 0, at=(0, par), owns=mrows(S_AQK))
                        diag = txl.alloc_local([4], "uint32")
                        dmat = lane >> txl.int32(3)
                        dblk = MROW * txl.int32(4) + dmat
                        dptr = TT[S_AQK].ptr_to(
                            dblk * txl.int32(8) + (lane & txl.int32(7)), dblk * txl.int32(8)
                        )
                        txl.ptx["ldmatrix.sync.aligned.m8n8.x4.shared.b16"](
                            diag[0], diag[1], diag[2], diag[3], dptr
                        )
                        drow = lane >> txl.int32(2)
                        dcol = (lane & txl.int32(3)) * txl.int32(2)
                        dmask = txl.Select(
                            dcol > drow,
                            txl.uint32(0),
                            txl.Select(dcol == drow, txl.uint32(0x0000FFFF), txl.uint32(0xFFFFFFFF)),
                        )
                        for e in range(4):
                            blk_row = (MROW * txl.int32(4) + txl.int32(e)) * txl.int32(8) + drow
                            txl.assign(
                                diag[e], txl.Select(blk_row < rows, diag[e] & dmask, txl.uint32(0))
                            )
                        txl.ptx["stmatrix.sync.aligned.m8n8.x4.shared.b16"](
                            dptr, diag[0], diag[1], diag[2], diag[3]
                        )
                        for u in range(1, 8):
                            with txl.if_(txl.int32(8 * u) > rowc), txl.then_():
                                txl.ptx["st.shared.v4.b32"](
                                    TT[S_AQK].ptr_to(rowc, 8 * u),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                )
                        with txl.if_(rowc >= rows), txl.then_():
                            for u in range(8):
                                txl.ptx["st.shared.v4.b32"](
                                    TT[S_AQK].ptr_to(rowc, 8 * u),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                )
                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_aqk_masked, 0, at=(0,), owns=mrows(S_AQK))

                        mk.take(l_akk_full, par, at=(par, (cyc >> 1) & txl.int32(1)), owns=mrows(S_AKK + par))
                        with txl.if_(rowc >= rows), txl.then_():
                            for u in range(8):
                                txl.ptx["st.shared.v4.b32"](
                                    TT[S_AKK + par].ptr_to(rowc, 8 * u),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                )
                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_akk_masked, par, at=(par,), owns=mrows(S_AKK + par))
                        txl.assign(cyc, cyc + txl.int32(1))
                txl.assign(kk_, kk_ + txl.int32(1))
                txl.assign(cur, work_wait(kk_, free=True))

        with cg:
            tm = tmem_preamble()
            wr = txl.warp_id_in_role()
            lane = txl.lane_id()
            wg = txl.local_scalar("int32", init=wr >> 2)
            quad = txl.local_scalar("int32", init=wr & 3)
            x = txl.local_scalar("int32", init=quad * 32 + lane)
            row0 = txl.local_scalar("int32", init=wg * 32)
            x64 = txl.cast(x, "int64")
            xs = txl.local_scalar("int32", init=x >> 6)
            xr = txl.local_scalar("int32", init=x & 63)
            xg = txl.local_scalar("int32", init=x >> 5)
            xgc = txl.local_scalar("int32", init=(x & 31) * 2)

            def tmem_at(col):
                return txl.cast(tm[0] + col + (quad << 21), "uint32")

            def bar_all():
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(256))

            st_te = txl.PipelineState(2, phase=0)
            st_hs = txl.PipelineState(1, phase=1)
            st_g = txl.PipelineState(1, phase=0)
            st_w = txl.PipelineState(2, phase=0)
            st_vn = txl.PipelineState(1, phase=0)
            fkv = txl.local_scalar("int32", init=txl.int32(0))
            bqk = txl.local_scalar("int32", init=txl.int32(0))
            st_bg = txl.PipelineState(1, phase=0)
            bcyc = txl.local_scalar("int32", init=txl.int32(0))

            gv = txl.alloc_local([32], "float32")
            kk = txl.alloc_local([32], "float32")
            vv = txl.alloc_local([32], "float32")
            bb = txl.alloc_local([32], "float32")
            acc = txl.alloc_local([64], "float32")
            wds = txl.alloc_local([32], "uint32")
            gn = txl.local_scalar("float32")
            egn = txl.local_scalar("float32")
            eg = txl.local_scalar("float32")
            egng = txl.local_scalar("float32")
            bu = txl.local_scalar("uint16")
            ku = txl.local_scalar("uint16")
            vu = txl.local_scalar("uint16")
            qu = txl.local_scalar("uint16")
            phase, phase_end = make_phaser()

            def fwd_body(seq, hv, hq, bos, seq_len, nch):
                """Forward state recurrence, software-pipelined: while the tensor core runs chunk n's
                Vn / state-update MMAs, the compute warps prepare chunk n+1's tiles (from K/V transposed
                into TMEM by the MMA warp) and read chunk n+2's gate."""
                hv64 = txl.cast(hv, "int64")
                gcol = txl.local_scalar("int64", init=hv64 * txl.int64(D) + x64)
                gn_c = txl.local_scalar("float32", init=txl.float32(0.0))
                gn_1 = txl.local_scalar("float32", init=txl.float32(0.0))
                gn_2 = txl.local_scalar("float32", init=txl.float32(0.0))
                bpair = txl.alloc_local([2], "float32")
                chain = seq * txl.int32(HV) + hv

                def egc_rows(m):
                    """The decay-cache rows chunk m writes (marker-only)."""
                    return W(tok_rows(eg_v, bos + txl.cast(m * txl.int32(CHUNK), "int64"), chunk_rows(seq_len, m), hv))

                def f_g(m, gn_dst):
                    """g of chunk m (32 rows of this channel) into gv; its last valid row into gn_dst."""
                    rows = chunk_rows(seq_len, m)
                    phase("fw-g")
                    # The first round also brings the stages the stream's compute warps write first.
                    mk.take(l_g_full, 0, at=(0, st_g.phase),
                            owns=(tt(F_G, F_G + 4), W(s_beta1[m & txl.int32(1), 0:CHUNK]),
                                  tt(F_HS, F_HS + 4, keep=m == txl.int32(0)), tt(F_KG, F_VB + 4, keep=m == txl.int32(0))))
                    phase("f-g")
                    gst = txl.local_scalar("int32", init=F_G + xg)
                    for i in range(32):
                        txl.ptx.ld.shared.f32(gv[i], TT[gst].ptr_to(row0 + i, xgc))
                    txl.ptx.ld.shared.f32(gn_dst, TT[gst].ptr_to(rows - txl.int32(1), xgc))
                    txl.ptx[FENCE_ASYNC]()
                    # The gate stage, and chunk m - 1's beta slot (read by its tiles), go to the loader's next chunk;
                    # the stream's last gate round leaves them at the stream barrier.
                    more = m + txl.int32(1) < nch
                    prev = m >= txl.int32(1)
                    pslot = (m + txl.int32(1)) & txl.int32(1)
                    mk.give(l_g_empty, 0, at=(0,),
                            owns=(tt(F_G, F_G + 4, keep=more), W(s_beta1[pslot, 0 : keep_hi(more & prev, 0, CHUNK)])))
                    mk.give(l_bar5, kk_, at=BAR5,
                            owns=(tt(F_G, F_G + 4, keep=txl.Not(more)),
                                  W(s_beta1[pslot, 0 : keep_hi(txl.Not(more) & prev, 0, CHUNK)])))
                    st_g.advance()

                def tiles_set(p):
                    return (tt(F_KG + 2 * p, F_KG + 2 * p + 2), tt(F_KBG + 2 * p, F_KBG + 2 * p + 2),
                            tt(F_VB + 2 * p, F_VB + 2 * p + 2))

                def f_tiles(m, gn_m, u_lo, u_hi):
                    """K/V of chunk m from their TMEM transposes (first half only), then token blocks
                    [u_lo, u_hi) of its kg / kbg / vb tiles into set m & 1 (the last half publishes)."""
                    rows = txl.local_scalar("int32", init=chunk_rows(seq_len, m))
                    tok0 = txl.local_scalar(
                        "int64", init=bos + txl.cast(m * txl.int32(CHUNK), "int64")
                    )
                    sset = txl.local_scalar("int32", init=m & txl.int32(1))
                    if u_lo == 0:
                        # The decay-cache rows this chunk writes, from the launch.
                        mk.take(launcher, kk_, owns=egc_rows(m))
                        phase("fw-kv")
                        kv_last = m == nch - txl.int32(1)
                        mk.take(l_kvT_done, 0, at=(0, fkv & txl.int32(1)),
                                owns=(tmem(TM_KT, TM_VT + 64), tt(F_KV, F_KV + 4, keep=kv_last)))
                        txl.ptx[TC_FENCE_AFTER]()
                        phase("f-kv")
                        txl.ptx[TC_LD32](*(kk[i] for i in range(32)), tmem_at(TM_KT + wg * 32))
                        txl.ptx[TC_LD32](*(vv[i] for i in range(32)), tmem_at(TM_VT + wg * 32))
                        txl.ptx[WAIT_LD]()
                        txl.ptx[TC_FENCE_BEFORE]()
                        # The stream's last transposes: the K/V stage (its reader's completion came with the
                        # commit) and the transpose columns go to the stream barrier.
                        mk.give(l_kv_read, 0, at=(0,), owns=tmem(TM_KT, TM_VT + 64, keep=txl.Not(kv_last)))
                        mk.give(l_bar5, kk_, at=BAR5,
                                owns=(tmem(TM_KT, TM_VT + 64, keep=kv_last), tt(F_KV, F_KV + 4, keep=kv_last)))
                        txl.assign(fkv, fkv + txl.int32(1))
                    phase("f-tiles")
                    kg_t = txl.local_scalar("int32", init=F_KG + sset * txl.int32(2) + xs)
                    kbg_t = txl.local_scalar("int32", init=F_KBG + sset * txl.int32(2) + xs)
                    vb_t = txl.local_scalar("int32", init=F_VB + sset * txl.int32(2) + xs)
                    for u in range(u_lo, u_hi):
                        wkg = txl.alloc_local([4], "uint32")
                        wkbg = txl.alloc_local([4], "uint32")
                        wvb = txl.alloc_local([4], "uint32")
                        for p in range(4):
                            i = 8 * u + 2 * p
                            valid0 = row0 + txl.int32(i) < rows
                            valid1 = row0 + txl.int32(i + 1) < rows
                            m0 = txl.Select(valid0, txl.float32(1.0), txl.float32(0.0))
                            m1 = txl.Select(valid1, txl.float32(1.0), txl.float32(0.0))
                            eg0 = txl.local_scalar("float32")
                            eg1 = txl.local_scalar("float32")
                            en0 = txl.local_scalar("float32")
                            en1 = txl.local_scalar("float32")
                            txl.ptx.ex2.approx.ftz.f32(eg0, gv[i])
                            txl.ptx.ex2.approx.ftz.f32(eg1, gv[i + 1])
                            txl.ptx.ex2.approx.ftz.f32(en0, gn_m - gv[i])
                            txl.ptx.ex2.approx.ftz.f32(en1, gn_m - gv[i + 1])
                            bu0 = txl.local_scalar("uint16")
                            bu1 = txl.local_scalar("uint16")
                            txl.ptx.cvt.rn.bf16.f32(bu0, eg0)
                            txl.ptx.cvt.rn.bf16.f32(bu1, eg1)
                            egidx0 = (tok0 + txl.cast(row0 + txl.int32(i), "int64")) * HVK64 + gcol
                            egidx1 = (
                                tok0 + txl.cast(row0 + txl.int32(i + 1), "int64")
                            ) * HVK64 + gcol
                            with txl.if_(valid0), txl.then_():
                                txl.ptx["st.global.L1::no_allocate.b16"](
                                    egcache.ptr_to([egidx0]), bu0
                                )
                            with txl.if_(valid1), txl.then_():
                                txl.ptx["st.global.L1::no_allocate.b16"](
                                    egcache.ptr_to([egidx1]), bu1
                                )
                            txl.ptx["ld.shared.v2.f32"](
                                bpair[0], bpair[1], txl.address_of(s_beta1[sset, row0 + i])
                            )
                            pair0 = txl.local_scalar("uint64")
                            pair1 = txl.local_scalar("uint64")
                            pair2 = txl.local_scalar("uint64")
                            txl.ptx["mul.rn.f32x2"](
                                pair0,
                                txl.cuda.make_float2(kk[i], kk[i + 1]),
                                txl.cuda.make_float2(en0, en1),
                            )
                            txl.ptx["mul.rn.f32x2"](pair0, pair0, txl.cuda.make_float2(m0, m1))
                            txl.ptx["mul.rn.f32x2"](
                                pair1,
                                txl.cuda.make_float2(kk[i], kk[i + 1]),
                                txl.cuda.make_float2(bpair[0], bpair[1]),
                            )
                            txl.ptx["mul.rn.f32x2"](pair1, pair1, txl.cuda.make_float2(eg0, eg1))
                            txl.ptx["mul.rn.f32x2"](
                                pair2,
                                txl.cuda.make_float2(vv[i], vv[i + 1]),
                                txl.cuda.make_float2(bpair[0], bpair[1]),
                            )
                            pack_bf16x2(wkg[p], txl.cuda.float2_x(pair0), txl.cuda.float2_y(pair0))
                            pack_bf16x2(wkbg[p], txl.cuda.float2_x(pair1), txl.cuda.float2_y(pair1))
                            pack_bf16x2(wvb[p], txl.cuda.float2_x(pair2), txl.cuda.float2_y(pair2))
                        col = row0 + 8 * u
                        txl.ptx["st.shared.v4.b32"](
                            TT[kg_t].ptr_to(xr, col), wkg[0], wkg[1], wkg[2], wkg[3]
                        )
                        txl.ptx["st.shared.v4.b32"](
                            TT[kbg_t].ptr_to(xr, col), wkbg[0], wkbg[1], wkbg[2], wkbg[3]
                        )
                        txl.ptx["st.shared.v4.b32"](
                            TT[vb_t].ptr_to(xr, col), wvb[0], wvb[1], wvb[2], wvb[3]
                        )
                    if u_hi == 4:
                        txl.ptx[FENCE_ASYNC]()

                        txl.ptx["fence.proxy.async.global"]()
                        # Repair (defect of the original): arrive on the stage the MMA warp waits on, the CTA's
                        # running forward chunk count (st_te is that count up to chunk m - 1 here), not on m & 1:
                        # after a stream with an odd chunk count the next stream's waits and arrivals disagree.
                        full_stage = st_te.stage ^ txl.min(m, txl.int32(1))
                        mk.give(l_tiles_full, full_stage, at=(full_stage,), owns=tiles_set(sset))

                # The stream's Task is entered around each chunk's parts, so that the compute warps' arrival on
                # p_hs.empty runs in a Task of its own (c_hs_arrive); the stream keeps its holds across.
                with mk.task("c_fwd", kk_):
                    # The stream's entry permissions: this warp's state columns, the chain's h0.
                    mk.take(launcher, kk_, owns=(warp_tmem(TM_H, 64), R(h0_v[chain])))
                    f_g(txl.int32(0), gn_c)
                    f_tiles(txl.int32(0), gn_c, 0, 4)
                    with txl.if_(nch > txl.int32(1)), txl.then_():
                        f_g(txl.int32(1), gn_1)
                with txl.serial(nch) as n:
                    with mk.task("c_fwd", kk_):
                        sn = txl.local_scalar("int32", init=n & txl.int32(1))
                        txl.ptx.ex2.approx.ftz.f32(egn, gn_c)
                        phase("fw-hupd")

                        with txl.if_(n > txl.int32(0)), txl.then_():
                            # Chunk n - 1's update: its tile set and the state; one of the stream's last two Akk
                            # stages, whose reader that commit completed, goes to the stream barrier.
                            akk_tail = n + txl.int32(1) >= nch
                            mk.take(l_tiles_empty, st_te.stage, at=(st_te.stage, st_te.phase),
                                    owns=tiles_set((n - txl.int32(1)) & txl.int32(1)) + (tmem(TM_H, TM_H + 128),
                                          tt(F_AKK + st_te.stage, F_AKK + st_te.stage + 1, keep=akk_tail)))
                            mk.give(l_bar5, kk_, at=BAR5,
                                    owns=tt(F_AKK + st_te.stage, F_AKK + st_te.stage + 1, keep=akk_tail))
                            st_te.advance()
                        txl.ptx[TC_FENCE_AFTER]()
                        txl.ptx[FENCE_ASYNC]()
                        phase("fw-hs")
                        mk.take(l_hs_empty, st_hs.stage, at=(st_hs.stage, st_hs.phase),
                                owns=tt(F_HS, F_HS + 4, keep=n > txl.int32(0)))
                        txl.ptx[TC_FENCE_AFTER]()
                        phase("f-hdecay")
                        hc0 = wg * 64
                        hsst = txl.local_scalar("int32", init=F_HS + wg * txl.int32(2) + xs)
                        with txl.if_(n == txl.int32(0)):
                            with txl.then_():
                                h0base = (
                                    (txl.cast(seq, "int64") * txl.int64(HV) + hv64) * txl.int64(D) + x64
                                ) * txl.int64(D) + txl.cast(hc0, "int64")
                                for m8 in range(8):
                                    txl.ptx[
                                        "ld.global.nc.L1::no_allocate.L2::evict_normal.L2::256B.v8.f32"
                                    ](
                                        *(acc[8 * m8 + i] for i in range(8)),
                                        h0.ptr_to([h0base + txl.int64(8 * m8)]),
                                    )
                            with txl.else_():
                                txl.ptx[TC_LD32](*(acc[i] for i in range(32)), tmem_at(TM_H + hc0))
                                txl.ptx[TC_LD32](
                                    *(acc[32 + i] for i in range(32)), tmem_at(TM_H + hc0 + 32)
                                )
                                txl.ptx[WAIT_LD]()
                        for p in range(32):
                            pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])
                        for u in range(8):
                            txl.ptx["st.shared.v4.b32"](
                                TT[hsst].ptr_to(xr, 8 * u),
                                wds[4 * u],
                                wds[4 * u + 1],
                                wds[4 * u + 2],
                                wds[4 * u + 3],
                            )
                        for p in range(32):
                            dpair = txl.local_scalar("uint64")
                            txl.ptx["mul.rn.f32x2"](
                                dpair,
                                txl.cuda.make_float2(acc[2 * p], acc[2 * p + 1]),
                                txl.cuda.make_float2(egn, egn),
                            )
                            txl.assign(acc[2 * p], txl.cuda.float2_x(dpair))
                            txl.assign(acc[2 * p + 1], txl.cuda.float2_y(dpair))
                        txl.ptx[TC_ST32](tmem_at(TM_H + hc0), *(acc[i] for i in range(32)))
                        txl.ptx[TC_ST32](tmem_at(TM_H + hc0 + 32), *(acc[32 + i] for i in range(32)))
                        txl.ptx[WAIT_ST]()
                        txl.ptx[TC_FENCE_BEFORE]()
                        txl.ptx[FENCE_ASYNC]()
                        # Each warp gives its own state columns (its launch return is per warp).
                        mk.give(l_hs_full, st_hs.stage, at=(st_hs.stage,),
                                owns=(warp_tmem(TM_H, 64), tt(F_HS, F_HS + 4), egc_rows(n)))
                        phase("fw-W")
                        w_set = (tmem(TM_W0 + sn * 64, TM_W0 + sn * 64 + 64), tt(F_KBG + 2 * sn, F_KBG + 2 * sn + 2))
                        mk.take(l_w_full, st_w.stage, at=(st_w.stage, st_w.phase), owns=w_set)
                        txl.ptx[TC_FENCE_AFTER]()
                        txl.ptx[FENCE_ASYNC]()
                        phase("f-wT")
                        txl.ptx[TC_LD32](
                            *(acc[i] for i in range(32)), tmem_at(TM_W0 + sn * 64 + wg * 32)
                        )
                        txl.ptx[WAIT_LD]()
                        for p in range(16):
                            pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])
                        wt_t = txl.local_scalar("int32", init=F_KBG + sn * txl.int32(2) + xs)
                        for u in range(4):
                            txl.ptx["st.shared.v4.b32"](
                                TT[wt_t].ptr_to(xr, row0 + 8 * u),
                                wds[4 * u],
                                wds[4 * u + 1],
                                wds[4 * u + 2],
                                wds[4 * u + 3],
                            )
                        txl.ptx[TC_FENCE_BEFORE]()
                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_w_empty, st_w.stage, at=(st_w.stage,), owns=w_set)
                        st_w.advance()
                        with txl.if_(n + txl.int32(1) < nch), txl.then_():
                            f_tiles(n + txl.int32(1), gn_1, 0, 2)
                        phase("fw-Vn")
                        u_set = (tmem(TM_U0 + sn * 64, TM_U0 + sn * 64 + 64), tt(F_VB + 2 * sn, F_VB + 2 * sn + 2))
                        mk.take(l_vn_full, 0, at=(0, st_vn.phase), owns=u_set + (tt(F_HS, F_HS + 4, R),))
                        st_vn.advance()
                        txl.ptx[TC_FENCE_AFTER]()
                        txl.ptx[FENCE_ASYNC]()
                        phase("f-vnT")
                        txl.ptx[TC_LD32](
                            *(acc[i] for i in range(32)), tmem_at(TM_U0 + sn * 64 + wg * 32)
                        )
                        txl.ptx[WAIT_LD]()
                        for p in range(16):
                            pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])
                        vn_t = txl.local_scalar("int32", init=F_VB + sn * txl.int32(2) + xs)
                        for u in range(4):
                            txl.ptx["st.shared.v4.b32"](
                                TT[vn_t].ptr_to(xr, row0 + 8 * u),
                                wds[4 * u],
                                wds[4 * u + 1],
                                wds[4 * u + 2],
                                wds[4 * u + 3],
                            )
                        txl.ptx[TC_FENCE_BEFORE]()
                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_vn_empty, 0, at=(0,), owns=u_set)
                    with txl.if_(elected()), txl.then_():
                        # The arrive for the MMA, whose Vn completion came with p_vn.full, in a Task of its own (the
                        # compute warps take this round). The compute warps keep its read share of the snapshot: the
                        # next chunk's W take collects it with the store warp's.
                        with mk.task("c_hs_arrive", kk_):
                            mk.give(l_hs_empty, st_hs.stage, at=(st_hs.stage,), owns=())
                        with mk.task("c_fwd", kk_):
                            hs_more = n + txl.int32(1) < nch
                            mk.give(l_bar5, kk_, at=BAR5, owns=tt(F_HS, F_HS + 4, R, keep=txl.Not(hs_more)))
                    with mk.task("c_fwd", kk_):
                        st_hs.advance()
                        with txl.if_(n + txl.int32(1) < nch), txl.then_():
                            f_tiles(n + txl.int32(1), gn_1, 2, 4)
                        with txl.if_(n + txl.int32(2) < nch), txl.then_():
                            f_g(n + txl.int32(2), gn_2)
                        txl.assign(gn_c, gn_1)
                        txl.assign(gn_1, gn_2)
                        phase_end()

                with mk.task("c_fwd", kk_):
                    mk.take(l_tiles_empty, st_te.stage, at=(st_te.stage, st_te.phase),
                            owns=tiles_set((nch - txl.int32(1)) & txl.int32(1)) + (tmem(TM_H, TM_H + 128),
                                  tt(F_AKK + st_te.stage, F_AKK + st_te.stage + 1)))
                    mk.give(l_bar5, kk_, at=BAR5,
                            owns=(tt(F_KG, F_VB + 4), tmem(TM_H, TM_H + 128), tt(F_AKK + st_te.stage, F_AKK + st_te.stage + 1),
                                  W(s_beta1[(nch - txl.int32(1)) & txl.int32(1), 0:CHUNK])))
                    st_te.advance()
                    txl.ptx[TC_FENCE_AFTER]()

            def bwd_body(seq, hv, hq, bos, seq_len, nch):
                """Backward state-gradient recurrence, software-pipelined: chunk n-1's operand
                preparation (q^T/k^T from TMEM transposes, T1/kbg into TMEM, T2 into shared memory)
                overlaps chunk n's dv2 and dh MMAs."""
                hv64 = txl.cast(hv, "int64")
                gn_c = txl.local_scalar("float32", init=txl.float32(0.0))
                gn_1 = txl.local_scalar("float32", init=txl.float32(0.0))
                bpair = txl.alloc_local([2], "float32")
                chain = seq * txl.int32(HV) + hv
                # The stream's entry permissions: this warp's state-gradient columns, dht and dh0 of the chain.
                mk.take(launcher, kk_, owns=(warp_tmem(TM_DH, 64), R(dht_v[chain]), W(dh0_v[chain])))

                def tmem_t1(s_):
                    return tmem(TM_T1 + s_ * 32, TM_T1 + s_ * 32 + 32)

                def tmem_kb(s_):
                    return tmem(TM_KB + s_ * 32, TM_KB + s_ * 32 + 32)

                def b_prep(m, gn_dst, slot):
                    """g of chunk m into gv (its last valid row into gn_dst), then q^T / k^T from TMEM."""
                    rows = chunk_rows(seq_len, m)
                    r = nch - txl.int32(1) - m
                    first = m == nch - txl.int32(1)
                    phase("bw-in")
                    # The first round also brings the stages the stream's compute warps write first.
                    mk.take(l_bg_full, 0, at=(0, st_bg.phase),
                            owns=(tt(B_G, B_G + 4), W(s_bbeta[slot, 0:CHUNK]), tt(B_T2, B_DV2 + 2, keep=first)))
                    phase("b-prep")
                    gst = txl.local_scalar("int32", init=B_G + xg)
                    for i in range(32):
                        txl.ptx.ld.shared.f32(gv[i], TT[gst].ptr_to(row0 + i, xgc))
                    txl.ptx.ld.shared.f32(gn_dst, TT[gst].ptr_to(rows - txl.int32(1), xgc))
                    txl.ptx[FENCE_ASYNC]()
                    # The gate stage, and the previous round's beta slot (it came back with W_done), go to the
                    # loader's next round; the stream's last gate round leaves them at the stream barrier.
                    more = r + txl.int32(1) < nch
                    prev = r >= txl.int32(1)
                    pslot = slot ^ txl.int32(1)
                    mk.give(l_bg_free, 0, at=(0,),
                            owns=(tt(B_G, B_G + 4, keep=more), W(s_bbeta[pslot, 0 : keep_hi(more & prev, 0, CHUNK)])))
                    mk.give(l_bar5, kk_, at=BAR5,
                            owns=(tt(B_G, B_G + 4, keep=txl.Not(more)),
                                  W(s_bbeta[pslot, 0 : keep_hi(txl.Not(more) & prev, 0, CHUNK)])))
                    st_bg.advance()
                    phase("bw-qk")
                    qk_last = m == txl.int32(0)
                    # The stream's first transposes bring the T1 / kbg columns; its last, the q/k stage.
                    mk.take(l_qkT_done, 0, at=(0, bqk & txl.int32(1)),
                            owns=(tmem(TM_QT, TM_KTB + 64), tmem(TM_T1, TM_KB + 64, keep=first),
                                  tt(B_QK, B_QK + 4, keep=qk_last)))
                    txl.ptx[TC_FENCE_AFTER]()
                    phase("b-qk")
                    txl.ptx[TC_LD32](*(vv[i] for i in range(32)), tmem_at(TM_QT + wg * 32))
                    txl.ptx[TC_LD32](*(kk[i] for i in range(32)), tmem_at(TM_KTB + wg * 32))
                    txl.ptx[WAIT_LD]()
                    txl.ptx[TC_FENCE_BEFORE]()
                    mk.give(l_qk_read, 0, at=(0,), owns=tmem(TM_QT, TM_KTB + 64, keep=txl.Not(qk_last)))
                    mk.give(l_bar5, kk_, at=BAR5,
                            owns=(tmem(TM_QT, TM_KTB + 64, keep=qk_last), tt(B_QK, B_QK + 4, keep=qk_last)))
                    txl.assign(bqk, bqk + txl.int32(1))

                def b_prep2(m, sset, bslot):
                    """T1 (TMEM set sset), T2 (shared) and kbg (TMEM set sset) of chunk m."""
                    rows = txl.local_scalar("int32", init=chunk_rows(seq_len, m))
                    phase("b-prep2")
                    w1 = txl.alloc_local([16], "uint32")
                    w3 = txl.alloc_local([16], "uint32")
                    for u in range(4):
                        w2 = txl.alloc_local([4], "uint32")
                        for p in range(4):
                            i = 8 * u + 2 * p
                            m0 = txl.Select(
                                row0 + txl.int32(i) < rows, txl.float32(1.0), txl.float32(0.0)
                            )
                            m1 = txl.Select(
                                row0 + txl.int32(i + 1) < rows, txl.float32(1.0), txl.float32(0.0)
                            )
                            eg0 = txl.local_scalar("float32")
                            eg1 = txl.local_scalar("float32")
                            en0 = txl.local_scalar("float32")
                            en1 = txl.local_scalar("float32")
                            txl.ptx.ex2.approx.ftz.f32(eg0, gv[i])
                            txl.ptx.ex2.approx.ftz.f32(eg1, gv[i + 1])
                            txl.ptx.ex2.approx.ftz.f32(en0, txl.float32(0.0) - gv[i])
                            txl.ptx.ex2.approx.ftz.f32(en1, txl.float32(0.0) - gv[i + 1])
                            txl.ptx["ld.shared.v2.f32"](
                                bpair[0], bpair[1], txl.address_of(s_bbeta[bslot, row0 + i])
                            )
                            pair0 = txl.local_scalar("uint64")
                            pair1 = txl.local_scalar("uint64")
                            pair2 = txl.local_scalar("uint64")
                            txl.ptx["mul.rn.f32x2"](
                                pair0,
                                txl.cuda.make_float2(vv[i], vv[i + 1]),
                                txl.cuda.make_float2(eg0, eg1),
                            )
                            txl.ptx["mul.rn.f32x2"](
                                pair0, pair0, txl.cuda.make_float2(scale, scale)
                            )
                            txl.ptx["mul.rn.f32x2"](pair0, pair0, txl.cuda.make_float2(m0, m1))
                            txl.ptx["mul.rn.f32x2"](
                                pair1,
                                txl.cuda.make_float2(kk[i], kk[i + 1]),
                                txl.cuda.make_float2(en0, en1),
                            )
                            txl.ptx["mul.rn.f32x2"](pair1, pair1, txl.cuda.make_float2(m0, m1))
                            txl.ptx["mul.rn.f32x2"](
                                pair2,
                                txl.cuda.make_float2(kk[i], kk[i + 1]),
                                txl.cuda.make_float2(bpair[0], bpair[1]),
                            )
                            txl.ptx["mul.rn.f32x2"](pair2, pair2, txl.cuda.make_float2(eg0, eg1))
                            pack_bf16x2(
                                w1[4 * u + p], txl.cuda.float2_x(pair0), txl.cuda.float2_y(pair0)
                            )
                            pack_bf16x2(w2[p], txl.cuda.float2_x(pair1), txl.cuda.float2_y(pair1))
                            pack_bf16x2(
                                w3[4 * u + p], txl.cuda.float2_x(pair2), txl.cuda.float2_y(pair2)
                            )
                        txl.ptx["st.shared.v4.b32"](
                            TT[B_T2 + xs].ptr_to(xr, row0 + 8 * u), w2[0], w2[1], w2[2], w2[3]
                        )
                    txl.ptx[TC_ST16](
                        tmem_at(TM_T1 + sset * 32 + wg * 16), *(w1[j] for j in range(16))
                    )
                    txl.ptx[TC_ST16](
                        tmem_at(TM_KB + sset * 32 + wg * 16), *(w3[j] for j in range(16))
                    )
                    txl.ptx[WAIT_ST]()
                    txl.ptx[TC_FENCE_BEFORE]()
                    txl.ptx[FENCE_ASYNC]()
                    # The beta slot rides to the MMA and back with W_done, for the next gate round's release.
                    mk.give(LMBS["prep_ready"], 0, at=(0,),
                            owns=(tt(B_T2, B_T2 + 2), tmem_t1(sset), tmem_kb(sset), W(s_bbeta[bslot, 0:CHUNK])))

                b_prep(nch - txl.int32(1), gn_c, bcyc & txl.int32(1))
                b_prep2(nch - txl.int32(1), bcyc & txl.int32(1), bcyc & txl.int32(1))
                with txl.serial(nch) as rn:
                    n = nch - txl.int32(1) - rn
                    par = txl.local_scalar("int32", init=bcyc & txl.int32(1))
                    rows = txl.local_scalar("int32", init=chunk_rows(seq_len, n))
                    txl.ptx.ex2.approx.ftz.f32(egn, gn_c)
                    phase("bw-dh")
                    with txl.if_(rn > txl.int32(0)), txl.then_():
                        # The previous round's state update: the state gradient, its T1 / kbg columns, the DV2
                        # stage, and (in the stream's last two rounds) its dO slot, which the loader no longer takes.
                        do_tail = rn + txl.int32(1) >= nch
                        pdo = B_DO + (par ^ txl.int32(1)) * txl.int32(2)
                        mk.take(LTCS["dh_done"], 0, at=(0, par ^ txl.int32(1)),
                                owns=(tmem(TM_DH, TM_DH + 128), tmem_t1(par ^ txl.int32(1)), tmem_kb(par ^ txl.int32(1)),
                                      tt(B_DV2, B_DV2 + 2)))
                        with txl.if_(do_tail), txl.then_():
                            mk.take(l_do_free, par ^ txl.int32(1),
                                    at=(par ^ txl.int32(1), ((bcyc - txl.int32(1)) >> 1) & txl.int32(1)),
                                    owns=tt(pdo, pdo + 2))
                        mk.give(l_bar5, kk_, at=BAR5, owns=tt(pdo, pdo + 2, keep=do_tail))
                    txl.ptx[TC_FENCE_AFTER]()
                    txl.ptx[FENCE_ASYNC]()
                    phase("b-dhb")
                    with txl.if_(rn == txl.int32(0)):
                        with txl.then_():
                            dbase = (
                                (txl.cast(seq, "int64") * txl.int64(HV) + hv64) * txl.int64(D) + x64
                            ) * txl.int64(D) + txl.cast(wg * 64, "int64")
                            for m8 in range(8):
                                txl.ptx[
                                    "ld.global.nc.L1::no_allocate.L2::evict_normal.L2::256B.v8.f32"
                                ](
                                    *(acc[8 * m8 + i] for i in range(8)),
                                    dht.ptr_to([dbase + txl.int64(8 * m8)]),
                                )
                        with txl.else_():
                            txl.ptx[TC_LD32](*(acc[i] for i in range(32)), tmem_at(TM_DH + wg * 64))
                            txl.ptx[TC_LD32](
                                *(acc[32 + i] for i in range(32)), tmem_at(TM_DH + wg * 64 + 32)
                            )
                            txl.ptx[WAIT_LD]()
                    for p in range(32):
                        dpair = txl.local_scalar("uint64")
                        txl.ptx["mul.rn.f32x2"](
                            dpair,
                            txl.cuda.make_float2(acc[2 * p], acc[2 * p + 1]),
                            txl.cuda.make_float2(egn, egn),
                        )
                        txl.assign(acc[2 * p], txl.cuda.float2_x(dpair))
                        txl.assign(acc[2 * p + 1], txl.cuda.float2_y(dpair))
                    txl.ptx[TC_ST32](tmem_at(TM_DH + wg * 64), *(acc[i] for i in range(32)))
                    txl.ptx[TC_ST32](
                        tmem_at(TM_DH + wg * 64 + 32), *(acc[32 + i] for i in range(32))
                    )
                    phase("bw-stored")
                    with txl.if_(rn > txl.int32(0)), txl.then_():
                        # The storer's read share of the previous DHB; the MMA's came with dv2_done. Each warp
                        # rejoins its own rows (the rows it writes) for the new DHB.
                        mk.take(l_dhb_stored, 0, at=(0, par ^ txl.int32(1)), owns=tt(B_DHB, B_DHB + 4, R))
                        mk.give(launcher, kk_, owns=R(warp_rows(B_DHB)))
                        mk.take(launcher, kk_, owns=W(warp_rows(B_DHB)))
                    phase("b-dhb2")
                    for p in range(32):
                        pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])
                    dhst = txl.local_scalar("int32", init=B_DHB + wg * txl.int32(2) + xs)
                    for u in range(8):
                        txl.ptx["st.shared.v4.b32"](
                            TT[dhst].ptr_to(xr, 8 * u),
                            wds[4 * u],
                            wds[4 * u + 1],
                            wds[4 * u + 2],
                            wds[4 * u + 3],
                        )
                    txl.ptx[WAIT_ST]()
                    txl.ptx[TC_FENCE_BEFORE]()
                    txl.ptx[FENCE_ASYNC]()
                    # Each warp gives its own DHB rows and state-gradient columns (their launch returns are per warp).
                    mk.give(LMBS["dhb_ready"], 0, at=(0,), owns=(W(warp_rows(B_DHB)), warp_tmem(TM_DH, 64)))
                    phase("bw-W")
                    last_round = rn + txl.int32(1) >= nch
                    mk.take(LTCS["W_done"], 0, at=(0, par),
                            owns=(tmem(TM_BW, TM_BW + 64), tmem_kb(par), W(s_bbeta[par, 0:CHUNK]),
                                  tt(B_AKK, B_AKK + 1, keep=last_round)))
                    mk.give(l_bar5, kk_, at=BAR5, owns=tt(B_AKK, B_AKK + 1, keep=last_round))
                    txl.ptx[TC_FENCE_AFTER]()
                    phase("b-wT")
                    txl.ptx[TC_LD32](*(acc[i] for i in range(32)), tmem_at(TM_BW + wg * 32))
                    txl.ptx[WAIT_LD]()
                    for p in range(16):
                        pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])

                    txl.ptx[TC_ST16](
                        tmem_at(TM_KB + par * 32 + wg * 16), *(wds[j] for j in range(16))
                    )
                    txl.ptx[WAIT_ST]()
                    txl.ptx[TC_FENCE_BEFORE]()
                    mk.give(LMBS["wT_ready"], 0, at=(0,), owns=(tmem(TM_BW, TM_BW + 64), tmem_kb(par)))
                    with txl.if_(rn + txl.int32(1) < nch), txl.then_():
                        b_prep(n - txl.int32(1), gn_1, par ^ txl.int32(1))
                    # This round's beta slot when no later gate round releases it.
                    mk.give(l_bar5, kk_, at=BAR5, owns=W(s_bbeta[par, 0 : keep_hi(last_round, 0, CHUNK)]))
                    phase("bw-dv2")
                    mk.take(LTCS["dv2_done"], 0, at=(0, par),
                            owns=(tmem(TM_DV2, TM_DV2 + 64), tt(B_T2, B_T2 + 2), tt(B_DHB, B_DHB + 4, R),
                                  tt(B_AQK, B_AQK + 1, keep=last_round)))
                    mk.give(l_bar5, kk_, at=BAR5, owns=tt(B_AQK, B_AQK + 1, keep=last_round))
                    # The MMA's read share of DHB goes back per warp, for the next round's rejoin.
                    mk.give(launcher, kk_, owns=R(warp_rows(B_DHB)))
                    txl.ptx[TC_FENCE_AFTER]()
                    txl.ptx[FENCE_ASYNC]()
                    phase("b-dv2T")
                    txl.ptx[TC_LD32](*(acc[i] for i in range(32)), tmem_at(TM_DV2 + wg * 32))
                    txl.ptx[WAIT_LD]()
                    for p in range(16):
                        i = 2 * p
                        m0 = txl.Select(row0 + txl.int32(i) < rows, acc[i], txl.float32(0.0))
                        m1 = txl.Select(
                            row0 + txl.int32(i + 1) < rows, acc[i + 1], txl.float32(0.0)
                        )
                        pack_bf16x2(wds[p], m0, m1)
                    for u in range(4):
                        txl.ptx["st.shared.v4.b32"](
                            TT[B_DV2 + xs].ptr_to(xr, row0 + 8 * u),
                            wds[4 * u],
                            wds[4 * u + 1],
                            wds[4 * u + 2],
                            wds[4 * u + 3],
                        )
                    txl.ptx[TC_FENCE_BEFORE]()
                    txl.ptx[FENCE_ASYNC]()
                    mk.give(LMBS["dv2T_ready"], 0, at=(0,), owns=(tmem(TM_DV2, TM_DV2 + 64), tt(B_DV2, B_DV2 + 2)))
                    with txl.if_(rn + txl.int32(1) < nch), txl.then_():
                        b_prep2(n - txl.int32(1), par ^ txl.int32(1), par ^ txl.int32(1))
                    txl.assign(gn_c, gn_1)
                    phase_end()
                    txl.assign(bcyc, bcyc + txl.int32(1))
                lpar = (bcyc & txl.int32(1)) ^ txl.int32(1)
                ldo = B_DO + lpar * txl.int32(2)
                mk.take(LTCS["dh_done"], 0, at=(0, (bcyc & txl.int32(1)) ^ txl.int32(1)),
                        owns=(tmem(TM_DH, TM_DH + 128), tmem_t1(lpar), tmem_kb(lpar), tt(B_DV2, B_DV2 + 2)))
                mk.take(l_do_free, lpar, at=(lpar, ((bcyc - txl.int32(1)) >> 1) & txl.int32(1)), owns=tt(ldo, ldo + 2))
                txl.ptx[TC_FENCE_AFTER]()
                txl.ptx[TC_LD32](*(acc[i] for i in range(32)), tmem_at(TM_DH + wg * 64))
                txl.ptx[TC_LD32](*(acc[32 + i] for i in range(32)), tmem_at(TM_DH + wg * 64 + 32))
                txl.ptx[WAIT_LD]()
                obase = (
                    (txl.cast(seq, "int64") * txl.int64(HV) + hv64) * txl.int64(D) + x64
                ) * txl.int64(D) + txl.cast(wg * 64, "int64")
                for m8 in range(8):
                    txl.ptx["st.global.L1::no_allocate.v8.f32"](
                        dh0.ptr_to([obase + txl.int64(8 * m8)]),
                        *(acc[8 * m8 + i] for i in range(8)),
                    )
                mk.take(l_dhb_stored, 0, at=(0, (bcyc & txl.int32(1)) ^ txl.int32(1)), owns=tt(B_DHB, B_DHB + 4, R))
                # What the stream leaves: the state gradient, both T1 / kbg sets, T2, DV2, the last dO slot, and
                # DHB's two read shares (this warp's rows of the MMA's share came back through the launch).
                mk.take(launcher, kk_, owns=R(warp_rows(B_DHB)))
                mk.give(l_bar5, kk_, at=BAR5,
                        owns=(tmem(TM_DH, TM_DH + 128), tmem(TM_T1, TM_KB + 64), tt(B_T2, B_T2 + 2),
                              tt(B_DV2, B_DV2 + 2), tt(ldo, ldo + 2)))
                mk.give(l_bar5, kk_, at=BAR5, owns=tt(B_DHB, B_DHB + 4, R))
                mk.give(l_bar5, kk_, at=BAR5, owns=R(warp_rows(B_DHB)))

            with txl.while_(cur < num_streams):
                is_fwd, seq, hv, hq, bos, seq_len, nch = stream_coords(cur)
                with txl.if_(is_fwd == txl.int32(1)):
                    with txl.then_():
                        fwd_body(seq, hv, hq, bos, seq_len, nch)
                    with txl.else_():
                        with mk.task("c_bwd", kk_):
                            bwd_body(seq, hv, hq, bos, seq_len, nch)

                # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                # belong to different Tile occurrences).
                with mk.task("c_join_arrive", kk_):
                    mk.give(l_bar5, kk_, at=BAR5, owns=())
                with mk.task("c_join", kk_):
                    mk.take(l_bar5, kk_, at=BAR5, owns=tmem(TM_DH, TM_DH + 128))
                    mk.give(launcher, kk_, owns=warp_tmem(TM_DH, 64))
                txl.assign(kk_, kk_ + txl.int32(1))
                txl.assign(cur, work_wait(kk_))

            # Converge even when this CTA starts with an item and skips streams.
            # The 256-thread barrier also repartitions the compute warps' Tensor Memory columns 0:128: per warp,
            # 64 state columns in the streams, 32 dq and 32 dk accumulator columns in the items.
            with mk.task("c_phase", 0):
                mk.take(launcher, 0, owns=warp_tmem(TM_DH, 64))
                mk.give(l_bar6, 0, at=(6,), owns=warp_tmem(TM_DH, 64))
            # The repartition's take in a Task of its own (the rendezvous's give and take in different occurrences).
            with mk.task("c_phase_split", 0):
                mk.take(l_bar6, 0, at=(6,), owns=tmem(TM_DH, TM_DH + 128))
                mk.give(launcher, 0, owns=(warp_tmem(TM_ADQ, 32), warp_tmem(TM_ADK, 32)))

        with cg:
            tm = tmem_preamble()
            wr = txl.warp_id_in_role()
            lane = txl.lane_id()
            wg = txl.local_scalar("int32", init=wr >> 2)
            quad = txl.local_scalar("int32", init=wr & 3)
            x = txl.local_scalar("int32", init=quad * 32 + lane)
            row0 = txl.local_scalar("int32", init=wg * 32)
            x64 = txl.cast(x, "int64")
            xs = txl.local_scalar("int32", init=x >> 6)
            xr = txl.local_scalar("int32", init=x & 63)
            phalf = txl.local_scalar("int32", init=x & 1)
            pcol = txl.local_scalar("int32", init=x & ~1)
            prow0 = txl.local_scalar("int32", init=row0 + phalf * 16)
            ps = txl.local_scalar("int32", init=pcol >> 6)
            pr = txl.local_scalar("int32", init=pcol & 63)
            cyc = txl.local_scalar("int32", init=txl.int32(0))

            def tmem_at(col):
                return txl.cast(tm[0] + col + (quad << 21), "uint32")

            def ld32(regs, col, base=0):
                txl.ptx[TC_LD32](*(regs[base + i] for i in range(32)), tmem_at(col))

            def ld8(regs, col, base=0):
                txl.ptx[TC_LD8](*(regs[base + i] for i in range(8)), tmem_at(col))

            def ld4(regs, col, base=0):
                txl.ptx[TC_LD4](*(regs[base + i] for i in range(4)), tmem_at(col))

            def st8(col, regs, base=0):
                txl.ptx[TC_ST8](tmem_at(col), *(regs[base + i] for i in range(8)))

            def st_row(stage0, col0, words, wbase=0, nunits=4):
                for u in range(nunits):
                    txl.ptx["st.shared.v4.b32"](
                        TT[stage0 + xs].ptr_to(xr, col0 + 8 * u),
                        words[wbase + 4 * u],
                        words[wbase + 4 * u + 1],
                        words[wbase + 4 * u + 2],
                        words[wbase + 4 * u + 3],
                    )

            def bar_all():
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(256))

            def bar_wg():
                txl.ptx.bar.sync(txl.uint32(2) + txl.cast(wg, "uint32"), txl.uint32(128))

            def twait(nm, owns):
                mk.take(LTC[nm], 0, at=(0, cyc & txl.int32(1)), owns=owns)
                txl.ptx[TC_FENCE_AFTER]()

                txl.ptx[FENCE_ASYNC]()
                txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))

            def marrive(nm, owns):
                txl.ptx[TC_FENCE_BEFORE]()
                mk.give(LMB[nm], 0, at=(0,), owns=owns)

            def s4_half(off):
                """One 16-lane half of each warp quarter of the M=64 accumulator at S4 (lane offset 0 or 16)."""
                return tuple(W((s_tmem, 32 * q + off, 32 * q + off + 16, S4, S4 + 64)) for q in range(4))

            def e_ptr(c, col):
                return TT[ST_G + (col >> 6)].ptr_to(c, col & 63)

            def load_transpose_frag(base, frag):
                col0 = (quad & txl.int32(1)) * txl.int32(32)
                tile = TT[base + xs]
                for rb in range(2):
                    for cb_ in range(2):
                        o = 4 * (2 * rb + cb_)
                        txl.ptx["ldmatrix.sync.aligned.m8n8.x4.shared.b16"](
                            frag[o],
                            frag[o + 1],
                            frag[o + 2],
                            frag[o + 3],
                            tile.m8n8x4(
                                row0 + txl.int32(16 * rb), col0 + txl.int32(16 * cb_), lane
                            ),
                        )

            def store_transpose_frag(base, frag):
                col0 = (quad & txl.int32(1)) * txl.int32(32)
                tile = TT[base + xs]
                mm = lane >> txl.int32(3)
                jj = lane & txl.int32(7)
                for rb in range(2):
                    for cb_ in range(2):
                        o = 4 * (2 * rb + cb_)
                        ptr = tile.ptr_to(
                            col0 + txl.int32(16 * cb_) + (mm >> txl.int32(1)) * txl.int32(8) + jj,
                            row0 + txl.int32(16 * rb) + (mm & txl.int32(1)) * txl.int32(8),
                        )
                        txl.ptx["stmatrix.sync.aligned.m8n8.x4.trans.shared.b16"](
                            ptr, frag[o], frag[o + 1], frag[o + 2], frag[o + 3]
                        )

            egA = txl.alloc_local([16], "float32")
            egB = txl.alloc_local([16], "float32")
            enA = txl.alloc_local([16], "float32")
            enB = txl.alloc_local([16], "float32")
            egcw = txl.alloc_local([16], "uint32")
            t4 = txl.alloc_local([4], "float32")
            acc = txl.alloc_local([64], "float32")
            wds = txl.alloc_local([32], "uint32")
            dgv = txl.alloc_local([32], "float32")
            oq = txl.alloc_local([8], "float32")
            ok8 = txl.alloc_local([8], "float32")
            egn = txl.local_scalar("float32")
            dgk = txl.local_scalar("float32")
            dgk_k = txl.local_scalar("float32")
            t0 = txl.local_scalar("float32")
            t1 = txl.local_scalar("float32")
            u16 = txl.local_scalar("uint16")

            def rcp(dst, val):
                txl.ptx.rcp.approx.ftz.f32(dst, val)

            def s_beta_row(c):
                b = txl.local_scalar("float32")
                txl.ptx.ld.shared.f32(b, txl.address_of(s_beta[cyc & txl.int32(1), c]))
                return b

            phase, phase_end = make_phaser()
            item = txl.local_scalar("int32", init=cur - num_streams)
            with txl.while_(cur < total_work):
                txl.assign(item, cur - num_streams)
                c, hq, seq, n, bos, rows, nch_i = item_coords(item)
                hq64 = txl.cast(hq, "int64")
                tok0 = txl.local_scalar("int64", init=bos + txl.cast(n * txl.int32(CHUNK), "int64"))
                last = txl.local_scalar("int32", init=rows - txl.int32(1))
                xq_base = txl.local_scalar(
                    "int64",
                    init=(tok0 + txl.cast(row0, "int64")) * HQK64 + hq64 * txl.int64(D) + x64,
                )
                # The item's entry permissions: this warp's dq / dk accumulator columns; each cycle this lane's gate-gradient
                # partial (the one it read last, which c_gate_gradient returns to the launch).
                own_dgk = W(s_dgk[txl.int32(1) - wg, x : x + 1])
                with mk.task("c_item", item):
                    mk.take(launcher, item, owns=(warp_tmem(TM_ADQ, 32), warp_tmem(TM_ADK, 32)))
                with txl.serial(G) as gi:
                    with mk.task("c_item", item):
                        hv = txl.local_scalar("int32", init=hq * txl.int32(G) + gi)
                        hv64 = txl.cast(hv, "int64")
                        par = cyc & txl.int32(1)
                        x_base = txl.local_scalar(
                            "int64",
                            init=(tok0 + txl.cast(row0, "int64")) * HVK64 + hv64 * txl.int64(D) + x64,
                        )
                        c_first = cyc == txl.int32(0)
                        c_later = txl.Not(c_first)
                        out_rows = lambda view, hd, keep=True: W(tok_rows(view, tok0, rows, hd, keep=keep))
                        mk.take(launcher, cyc, owns=(out_rows(dv_v, hv), out_rows(db_v, hv), own_dgk,
                                                     out_rows(dq_v, hq, keep=gi == txl.int32(G - 1)),
                                                     out_rows(dk_v, hq, keep=gi == txl.int32(G - 1))))

                        phase("w-in")
                        # The CTA's first cycle also brings the stages the compute warps write first.
                        mk.take(l_in_full, 0, at=(0, par),
                                owns=(R(s_beta[par, 0:CHUNK]), tt(T1, DV2 + 2, keep=c_first), tt(T6, T6 + 2, keep=c_first)))
                        phase("w-xT")
                        twait("xT_done", (tt(ST_G, ST_G + 2), tt(ST_V, ST_V + 2), tmem(S1, S4 + 64), tt(T1, T3, keep=c_later)))
                        phase("c0")

                        xf = txl.alloc_local([32], "float32")
                        egf = txl.alloc_local([32], "float32")
                        qw = txl.alloc_local([16], "uint32")
                        kw = txl.alloc_local([16], "uint32")
                        t3w = txl.alloc_local([16], "uint32")
                        qc = txl.alloc_local([16], "uint32")
                        kc = txl.alloc_local([16], "uint32")
                        vc = txl.alloc_local([16], "uint32")
                        prep0 = txl.local_scalar("uint64")
                        prep1 = txl.local_scalar("uint64")
                        scale_pair = txl.local_scalar("uint64", init=txl.cuda.make_float2(scale, scale))
                        bpair = txl.alloc_local([2], "float32")

                        txl.ptx[TC_LD4](t4[0], t4[1], t4[2], t4[3], tmem_at(S1 + ((last >> 2) << 2)))
                        ld32(xf, S2 + wg * 32)
                        txl.ptx[WAIT_LD]()
                        lq = last & txl.int32(3)
                        txl.assign(
                            egn,
                            txl.Select(
                                lq == txl.int32(0),
                                t4[0],
                                txl.Select(
                                    lq == txl.int32(1),
                                    t4[1],
                                    txl.Select(lq == txl.int32(2), t4[2], t4[3]),
                                ),
                            ),
                        )
                        for half in range(2):
                            vb32 = txl.alloc_local([16], "float32")
                            for p in range(8):
                                i = 16 * half + 2 * p
                                txl.ptx["ld.shared.v2.f32"](
                                    bpair[0], bpair[1], txl.address_of(s_beta[par, row0 + i])
                                )
                                txl.assign(vb32[2 * p], xf[i] * bpair[0])
                                txl.assign(vb32[2 * p + 1], xf[i + 1] * bpair[1])
                                pack_bf16x2(vc[i >> 1], xf[i], xf[i + 1])
                            txl.ptx[TC_ST16](
                                tmem_at(S2 + wg * 32 + 16 * half), *(vb32[j] for j in range(16))
                            )
                        txl.ptx[WAIT_ST]()
                        st_row(ST_V, row0, vc, 0, 4)
                        ld32(egf, S1 + wg * 32)
                        ld32(xf, S3 + wg * 32)
                        txl.ptx[WAIT_LD]()

                        for i in range(32):
                            txl.assign(
                                egf[i],
                                txl.Select(
                                    (row0 + txl.int32(i) < rows) & (egf[i] != txl.float32(0.0)),
                                    egf[i],
                                    txl.float32(1.0),
                                ),
                            )
                        for i in range(16):
                            m0 = txl.Select(
                                row0 + txl.int32(2 * i) < rows, txl.float32(1.0), txl.float32(0.0)
                            )
                            m1 = txl.Select(
                                row0 + txl.int32(2 * i + 1) < rows, txl.float32(1.0), txl.float32(0.0)
                            )
                            txl.ptx["mul.rn.f32x2"](
                                prep0,
                                txl.cuda.make_float2(xf[2 * i], xf[2 * i + 1]),
                                txl.cuda.make_float2(egf[2 * i], egf[2 * i + 1]),
                            )
                            txl.ptx["mul.rn.f32x2"](prep0, prep0, scale_pair)
                            txl.ptx["mul.rn.f32x2"](prep0, prep0, txl.cuda.make_float2(m0, m1))
                            pack_bf16x2(qw[i], txl.cuda.float2_x(prep0), txl.cuda.float2_y(prep0))
                            pack_bf16x2(qc[i], xf[2 * i], xf[2 * i + 1])
                            pack_bf16x2(egcw[i], egf[2 * i], egf[2 * i + 1])
                        for half in range(2):
                            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x16.b32"](
                                *(xf[16 * half + j] for j in range(16)),
                                tmem_at(S4 + wg * 32 + 16 * half),
                            )
                            txl.ptx[WAIT_LD]()
                            for pp in range(8):
                                i = 8 * half + pp
                                m0 = txl.Select(
                                    row0 + txl.int32(2 * i) < rows, txl.float32(1.0), txl.float32(0.0)
                                )
                                m1 = txl.Select(
                                    row0 + txl.int32(2 * i + 1) < rows,
                                    txl.float32(1.0),
                                    txl.float32(0.0),
                                )
                                txl.ptx["ld.shared.v2.f32"](
                                    bpair[0], bpair[1], txl.address_of(s_beta[par, row0 + 2 * i])
                                )
                                rcp(t0, egf[2 * i])
                                rcp(t1, egf[2 * i + 1])
                                txl.ptx["mul.rn.f32x2"](
                                    prep0,
                                    txl.cuda.make_float2(xf[2 * i], xf[2 * i + 1]),
                                    txl.cuda.make_float2(t0, t1),
                                )
                                txl.ptx["mul.rn.f32x2"](prep0, prep0, txl.cuda.make_float2(m0, m1))
                                pack_bf16x2(kw[i], txl.cuda.float2_x(prep0), txl.cuda.float2_y(prep0))
                                txl.ptx["mul.rn.f32x2"](
                                    prep1,
                                    txl.cuda.make_float2(xf[2 * i], xf[2 * i + 1]),
                                    txl.cuda.make_float2(egf[2 * i], egf[2 * i + 1]),
                                )
                                txl.ptx["mul.rn.f32x2"](
                                    prep1, prep1, txl.cuda.make_float2(bpair[0], bpair[1])
                                )
                                txl.ptx["mul.rn.f32x2"](prep1, prep1, txl.cuda.make_float2(m0, m1))
                                pack_bf16x2(t3w[i], txl.cuda.float2_x(prep1), txl.cuda.float2_y(prep1))
                                pack_bf16x2(kc[i], xf[2 * i], xf[2 * i + 1])

                        phase("w-chunk")
                        mk.take(LTC["chunk_done"], 0, at=(0, par ^ txl.int32(1)),
                                owns=(tt(T3, DVB + 2, keep=c_later), tt(T6, T6 + 2, keep=c_later)))
                        txl.ptx[TC_FENCE_AFTER]()
                        txl.ptx[FENCE_ASYNC]()
                        phase("c1")
                        st_row(T1, row0, qw, 0, 4)
                        st_row(T2, row0, kw, 0, 4)
                        st_row(T3, row0, t3w, 0, 4)
                        txl.ptx[FENCE_ASYNC]()
                        # The gate-gradient partials ride to the MMA and back with Z_done before this cycle rewrites
                        # them (their last readers are other threads of the previous cycle).
                        marrive("t_early", (tt(T1, T3 + 2), tmem(S1, S4 + 64), own_dgk))

                        phase("w-h")
                        mk.take(l_h_full, 0, at=(0, par), owns=tt(S_H, S_H + 4, R))
                        mk.take(l_dhb_full, 0, at=(0, par), owns=tt(DHB, DHB + 4, R))
                        phase("c2")
                        dgk2 = txl.local_scalar(
                            "uint64", init=txl.cuda.make_float2(txl.float32(0.0), txl.float32(0.0))
                        )
                        hst = txl.local_scalar("int32", init=wg * 2 + xs)
                        for u in range(8):
                            hw = txl.alloc_local([4], "uint32")
                            dw = txl.alloc_local([4], "uint32")
                            txl.ptx["ld.shared.v4.b32"](
                                hw[0], hw[1], hw[2], hw[3], TT[S_H + hst].ptr_to(xr, 8 * u)
                            )
                            txl.ptx["ld.shared.v4.b32"](
                                dw[0], dw[1], dw[2], dw[3], TT[DHB + hst].ptr_to(xr, 8 * u)
                            )
                            for p in range(4):
                                txl.ptx["fma.rn.f32x2"](
                                    dgk2,
                                    txl.cuda.make_float2(lo(hw[p]), hi(hw[p])),
                                    txl.cuda.make_float2(lo(dw[p]), hi(dw[p])),
                                    dgk2,
                                )
                        txl.assign(dgk, txl.cuda.float2_x(dgk2) + txl.cuda.float2_y(dgk2))

                        def readout_to_tile(slot, stage0):
                            ld32(acc, slot + wg * 32)
                            txl.ptx[WAIT_LD]()
                            for p in range(16):
                                pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])
                            st_row(stage0, row0, wds, 0, 4)
                            txl.ptx[FENCE_ASYNC]()

                        phase("w-Z")
                        twait("Z_done", (tmem(S2, S2 + 64), W(s_dgk[0:2, 0:128])))
                        phase("c3")
                        readout_to_tile(S2, ZT)
                        # This thread's DHB reads are done: the read share joins the MMA's, which returns both with dk_done.
                        marrive("zT_ready", (tt(ZT, ZT + 2), tmem(S2, S2 + 64), tt(DHB, DHB + 4, R)))
                        phase("w-dv2")
                        twait("dv2_done", tmem(S3, S3 + 64))
                        phase("c5")
                        readout_to_tile(S3, DV2)
                        marrive("dv2T_ready", (tt(DV2, DV2 + 2), tmem(S3, S3 + 64)))
                        phase("w-Vn")
                        twait("Vn_done", tmem(S2, S2 + 64))
                        phase("c4")
                        readout_to_tile(S2, T6)
                        marrive("vnT_ready", (tt(T6, T6 + 2), tmem(S2, S2 + 64)))

                        def readout64(slot, stage, mask, negate=False):
                            ld32(acc, slot + wg * 32)
                            txl.ptx[WAIT_LD]()
                            cc = quad * 16 + lane
                            with txl.if_(lane < txl.int32(16)), txl.then_():
                                for p in range(16):
                                    vv2 = []
                                    for e in range(2):
                                        jj = row0 + 2 * p + e
                                        val = acc[2 * p + e]
                                        if negate:
                                            val = txl.float32(0.0) - val
                                        vv2.append(txl.Select(mask(cc, jj), val, txl.float32(0.0)))
                                    pack_bf16x2(wds[p], vv2[0], vv2[1])
                                for u in range(4):
                                    txl.ptx["st.shared.v4.b32"](
                                        TT[stage].ptr_to(cc, row0 + 8 * u),
                                        wds[4 * u],
                                        wds[4 * u + 1],
                                        wds[4 * u + 2],
                                        wds[4 * u + 3],
                                    )
                            txl.ptx[FENCE_ASYNC]()

                        def readout64_half(slot, stage, mask, negate=False):
                            """Read one live 16-lane half of an M=64 accumulator.

                            `.16x256b.x4` maps each thread to two rows and eight
                            adjacent columns per row.  Pairwise bf16 conversion then
                            matches two non-transposed stmatrix.x4 stores exactly.
                            """
                            txl.ptx[TC_LD_HALF32](*(acc[i] for i in range(16)), tmem_at(slot + wg * 32))
                            txl.ptx[WAIT_LD]()
                            cc0 = quad * 16 + (lane >> txl.int32(2))
                            cc1 = cc0 + txl.int32(8)
                            for rep in range(4):
                                jj0 = row0 + txl.int32(8 * rep) + (lane & txl.int32(3)) * txl.int32(2)
                                jj1 = jj0 + txl.int32(1)
                                v00 = acc[4 * rep]
                                v01 = acc[4 * rep + 1]
                                v10 = acc[4 * rep + 2]
                                v11 = acc[4 * rep + 3]
                                if negate:
                                    v00 = txl.float32(0.0) - v00
                                    v01 = txl.float32(0.0) - v01
                                    v10 = txl.float32(0.0) - v10
                                    v11 = txl.float32(0.0) - v11
                                pack_bf16x2(
                                    wds[2 * rep],
                                    txl.Select(mask(cc0, jj0), v00, txl.float32(0.0)),
                                    txl.Select(mask(cc0, jj1), v01, txl.float32(0.0)),
                                )
                                pack_bf16x2(
                                    wds[2 * rep + 1],
                                    txl.Select(mask(cc1, jj0), v10, txl.float32(0.0)),
                                    txl.Select(mask(cc1, jj1), v11, txl.float32(0.0)),
                                )
                            tile = TT[stage]
                            for half in range(2):
                                txl.ptx["stmatrix.sync.aligned.m8n8.x4.shared.b16"](
                                    tile.m8n8x4(
                                        quad * txl.int32(16), row0 + txl.int32(16 * half), lane
                                    ),
                                    wds[4 * half],
                                    wds[4 * half + 1],
                                    wds[4 * half + 2],
                                    wds[4 * half + 3],
                                )
                            txl.ptx[FENCE_ASYNC]()

                        phase("w-dAs")
                        if HALF_DA_READOUT:
                            da_s, da_q = s4_half(0), s4_half(16)
                        else:
                            da_s, da_q = (tmem(S4, S4 + 64),), (tmem(S1, S1 + 64),)
                        twait("dAs_done", da_s + (tt(ZT, ZT + 2),))
                        phase("c8")
                        if HALF_DA_READOUT:
                            readout64_half(S4, DAM, lambda cc, jj: (jj < cc) & (cc < rows))
                        else:
                            readout64(S4, DAM, lambda cc, jj: (jj < cc) & (cc < rows))
                        marrive("dAm_ready", da_s + (tt(DAM, DAM + 1),))
                        phase("w-dAqk")
                        twait("dAqk_done", da_q)
                        phase("c7")
                        if HALF_DA_READOUT:
                            readout64_half(S4 + (16 << 16), T5, lambda cc, jj: (jj <= cc) & (cc < rows))
                        else:
                            readout64(S1, T5, lambda cc, jj: (jj <= cc) & (cc < rows))
                        marrive("dAqk_tile_ready", da_q + (tt(T5, T5 + 1),))
                        phase("w-dk")
                        # Both read shares of DHB (the MMA's and this warp group's) come back as the partials' stages.
                        twait("dk_done", (tmem(S5, S5 + 64), tt(DHB, DHB + 4), tt(T6, T6 + 2)))
                        twait("dvb_done", (tmem(S3, S3 + 64), tt(DVB, DVB + 2)))
                        phase("passA")

                        pbx = txl.local_scalar("int32", init=txl.int32(PB0) + wg * txl.int32(PB1 - PB0))

                        def pass_a():
                            pa_acc = txl.local_scalar("uint64")
                            pa_v = txl.local_scalar("uint64")
                            pa_db = txl.local_scalar("uint64")
                            pa_dv = txl.local_scalar("uint64")
                            pa_word = txl.local_scalar("uint32")
                            ld8(acc, S3 + wg * 32, 0)
                            txl.ptx[WAIT_LD]()
                            for b in range(4):
                                ab = 8 * (b % 2)
                                if b < 3:
                                    ld8(acc, S3 + wg * 32 + 8 * (b + 1), 8 * ((b + 1) % 2))
                                vq = txl.alloc_local([4], "uint32")
                                txl.ptx["ld.shared.v4.b32"](
                                    vq[0], vq[1], vq[2], vq[3], TT[ST_V + xs].ptr_to(xr, row0 + 8 * b)
                                )
                                dbp = txl.alloc_local([8], "float32")
                                for p in range(4):
                                    i = 8 * b + 2 * p
                                    txl.assign(
                                        pa_acc,
                                        txl.cuda.make_float2(acc[ab + 2 * p], acc[ab + 2 * p + 1]),
                                    )
                                    txl.assign(pa_v, txl.cuda.make_float2(lo(vq[p]), hi(vq[p])))
                                    txl.ptx["mul.rn.f32x2"](pa_db, pa_acc, pa_v)
                                    txl.assign(dbp[2 * p], txl.cuda.float2_x(pa_db))
                                    txl.assign(dbp[2 * p + 1], txl.cuda.float2_y(pa_db))
                                    txl.ptx["ld.shared.v2.f32"](
                                        t4[0], t4[1], txl.address_of(s_beta[par, row0 + i])
                                    )
                                    txl.ptx["mul.rn.f32x2"](
                                        pa_dv, pa_acc, txl.cuda.make_float2(t4[0], t4[1])
                                    )
                                    pack_bf16x2(
                                        pa_word, txl.cuda.float2_x(pa_dv), txl.cuda.float2_y(pa_dv)
                                    )
                                    with txl.if_(row0 + txl.int32(i) < rows), txl.then_():
                                        txl.ptx["st.global.L1::no_allocate.b16"](
                                            dv.ptr_to([x_base + txl.int64(i * HVK)]),
                                            txl.cast(pa_word, "uint16"),
                                        )
                                    with txl.if_(row0 + txl.int32(i + 1) < rows), txl.then_():
                                        txl.ptx["st.global.L1::no_allocate.b16"](
                                            dv.ptr_to([x_base + txl.int64((i + 1) * HVK)]),
                                            txl.cast(pa_word >> txl.uint32(16), "uint16"),
                                        )
                                for e in range(8):
                                    i = 8 * b + e
                                    txl.ptx.st.shared.f32(
                                        TT[pbx + (i >> 4)].ptr_to(4 * (i & 15) + quad, 2 * lane), dbp[e]
                                    )
                                dvw = txl.alloc_local([4], "uint32")
                                for p in range(4):
                                    pack_bf16x2(dvw[p], acc[ab + 2 * p], acc[ab + 2 * p + 1])
                                txl.ptx["st.shared.v4.b32"](
                                    TT[DVB + xs].ptr_to(xr, row0 + 8 * b),
                                    dvw[0],
                                    dvw[1],
                                    dvw[2],
                                    dvw[3],
                                )
                                if b < 3:
                                    txl.ptx[WAIT_LD]()

                        pass_a()
                        txl.ptx[FENCE_ASYNC]()
                        marrive("dv_epi_done", (tt(DVB, DVB + 2), tmem(S3, S3 + 64)))
                        phase("w-X")
                        twait("X_done", tmem(S1, S1 + 64))
                        phase("c9")
                        if HALF_XY_READOUT:
                            readout64_half(S1, T6, lambda cc, jj: cc < rows)
                        else:
                            readout64(S1, T6, lambda cc, jj: cc < rows)
                        marrive("X_ready", (tt(T6, T6 + 2), tmem(S1, S1 + 64)))
                        phase("dbv")
                        bar_wg()
                        tq = lane & txl.int32(3)
                        ti = quad * 8 + (lane >> 2)
                        srow = (quad & txl.int32(1)) * 32 + lane
                        dsum_v2 = txl.local_scalar(
                            "uint64", init=txl.cuda.make_float2(txl.float32(0.0), txl.float32(0.0))
                        )
                        dsum2 = txl.local_scalar("uint64")
                        sum_pair0 = txl.local_scalar("uint64")
                        sum_pair1 = txl.local_scalar("uint64")
                        for u in range(8):
                            txl.ptx["ld.shared.v4.f32"](
                                t4[0], t4[1], t4[2], t4[3], TT[pbx + (quad >> 1)].ptr_to(srow, 8 * u)
                            )
                            txl.assign(sum_pair0, txl.cuda.make_float2(t4[0], t4[1]))
                            txl.assign(sum_pair1, txl.cuda.make_float2(t4[2], t4[3]))
                            txl.ptx["add.rn.f32x2"](sum_pair0, sum_pair0, sum_pair1)
                            txl.ptx["add.rn.f32x2"](dsum_v2, dsum_v2, sum_pair0)
                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_mid_free, 0, at=(0,), owns=tt(ST_Q, ST_V + 2))
                        phase("w-Y")
                        twait("Y_done", (tmem(S2, S2 + 64), tt(T5 + 1, T5 + 2)))
                        phase("c10")
                        if HALF_XY_READOUT:
                            readout64_half(
                                S2, T5 + 1, lambda cc, jj: (jj < cc) & (cc < rows), negate=True
                            )
                        else:
                            readout64(S2, T5 + 1, lambda cc, jj: (jj < cc) & (cc < rows), negate=True)
                        marrive("intra_ready", (tt(T5 + 1, T5 + 2), tmem(S2, S2 + 64)))
                        phase("w-epi")
                        twait("dq2_done", tmem(S4, S4 + 64))
                        phase("epi-q")
                        dgk_k2 = txl.local_scalar(
                            "uint64", init=txl.cuda.make_float2(txl.float32(0.0), txl.float32(0.0))
                        )

                        def q_loads(b, base):
                            ld8(acc, S4 + wg * 32 + 8 * b, base)

                        def k_loads(b, base):
                            ld4(acc, S5 + wg * 32 + 4 * b, base + 0)
                            ld4(acc, S6 + wg * 32 + 4 * b, base + 4)
                            ld4(acc, S3 + wg * 32 + 4 * b, base + 8)

                        def emit_group_output(b, vals, tm_col, out, obase):
                            """dq/dk for 8 tokens of this channel: accumulate over the head group in TMEM."""
                            if G > 1:
                                with txl.if_(gi > txl.int32(0)), txl.then_():
                                    ld8(oq, tm_col + wg * 32 + 8 * b)
                                    txl.ptx[WAIT_LD]()
                                    for e in range(8):
                                        txl.assign(vals[e], vals[e] + oq[e])
                            with txl.if_(gi == txl.int32(G - 1)):
                                with txl.then_():
                                    for e in range(8):
                                        i = 8 * b + e
                                        with txl.if_(row0 + txl.int32(i) < rows), txl.then_():
                                            txl.ptx["st.global.L1::no_allocate.f32"](
                                                out.ptr_to([obase + txl.int64(i * HQK)]), vals[e]
                                            )
                                if G > 1:
                                    with txl.else_():
                                        st8(tm_col + wg * 32 + 8 * b, vals)
                                        txl.ptx[WAIT_ST]()

                        def epilogue():
                            pair0 = txl.local_scalar("uint64")
                            pair1 = txl.local_scalar("uint64")
                            pair2 = txl.local_scalar("uint64")
                            pair3 = txl.local_scalar("uint64")
                            pair4 = txl.local_scalar("uint64")
                            pair5 = txl.local_scalar("uint64")
                            q_loads(0, 0)
                            txl.ptx[WAIT_LD]()
                            for b in range(4):
                                ab = 8 * (b % 2)
                                if b < 3:
                                    q_loads(b + 1, 8 * ((b + 1) % 2))
                                for p in range(4):
                                    i = 8 * b + 2 * p
                                    rcp(enA[i >> 1], lo(egcw[i >> 1]))
                                    rcp(enB[i >> 1], hi(egcw[i >> 1]))
                                    txl.ptx["mul.rn.f32x2"](
                                        pair1,
                                        txl.cuda.make_float2(lo(egcw[i >> 1]), hi(egcw[i >> 1])),
                                        txl.cuda.make_float2(scale, scale),
                                    )
                                    txl.ptx["mul.rn.f32x2"](
                                        pair0,
                                        txl.cuda.make_float2(acc[ab + 2 * p], acc[ab + 2 * p + 1]),
                                        pair1,
                                    )
                                    txl.assign(ok8[2 * p], txl.cuda.float2_x(pair0))
                                    txl.assign(ok8[2 * p + 1], txl.cuda.float2_y(pair0))
                                    txl.ptx["mul.rn.f32x2"](
                                        pair1,
                                        txl.cuda.make_float2(lo(qc[i >> 1]), hi(qc[i >> 1])),
                                        pair0,
                                    )
                                    txl.assign(dgv[i], txl.cuda.float2_x(pair1))
                                    txl.assign(dgv[i + 1], txl.cuda.float2_y(pair1))
                                emit_group_output(b, ok8, TM_ADQ, dq, xq_base)
                                if b < 3:
                                    txl.ptx[WAIT_LD]()
                            phase("w-dkt")
                            twait("dkt_done", (tmem(S3, S3 + 64), tmem(S6, S6 + 64), tt(T1, T3)))
                            phase("epi-k")
                            dbx = 2 * wg
                            k_loads(0, 0)
                            txl.ptx[WAIT_LD]()
                            for b in range(8):
                                ab = 12 * (b % 2)
                                if b < 7:
                                    k_loads(b + 1, 12 * ((b + 1) % 2))
                                for p in range(2):
                                    i = 4 * b + 2 * p
                                    txl.assign(pair0, txl.cuda.make_float2(enA[i >> 1], enB[i >> 1]))
                                    txl.assign(
                                        pair1, txl.cuda.make_float2(lo(kc[i >> 1]), hi(kc[i >> 1]))
                                    )
                                    txl.ptx["add.rn.f32x2"](
                                        pair2,
                                        txl.cuda.make_float2(acc[ab + 2 * p], acc[ab + 2 * p + 1]),
                                        txl.cuda.make_float2(
                                            acc[ab + 8 + 2 * p], acc[ab + 8 + 2 * p + 1]
                                        ),
                                    )
                                    txl.ptx["mul.rn.f32x2"](pair2, pair2, pair0)
                                    txl.ptx["mul.rn.f32x2"](
                                        pair3,
                                        txl.cuda.make_float2(
                                            acc[ab + 4 + 2 * p], acc[ab + 4 + 2 * p + 1]
                                        ),
                                        txl.cuda.make_float2(lo(egcw[i >> 1]), hi(egcw[i >> 1])),
                                    )
                                    txl.ptx["mul.rn.f32x2"](pair4, pair1, pair3)
                                    txl.ptx.st.shared.f32(
                                        TT[dbx + (i >> 4)].ptr_to(4 * (i & 15) + quad, 2 * lane),
                                        txl.cuda.float2_x(pair4),
                                    )
                                    txl.ptx.st.shared.f32(
                                        TT[dbx + ((i + 1) >> 4)].ptr_to(
                                            4 * ((i + 1) & 15) + quad, 2 * lane
                                        ),
                                        txl.cuda.float2_y(pair4),
                                    )
                                    txl.ptx["mul.rn.f32x2"](
                                        pair4,
                                        txl.cuda.make_float2(acc[ab + 2 * p], acc[ab + 2 * p + 1]),
                                        pair0,
                                    )
                                    txl.ptx["mul.rn.f32x2"](pair5, pair1, pair4)
                                    txl.ptx["add.rn.f32x2"](dgk_k2, dgk_k2, pair5)
                                    txl.ptx["mul.rn.f32x2"](
                                        pair3,
                                        pair3,
                                        txl.cuda.make_float2(
                                            s_beta_row(row0 + i), s_beta_row(row0 + i + 1)
                                        ),
                                    )
                                    txl.ptx["add.rn.f32x2"](pair5, pair2, pair3)
                                    txl.assign(ok8[4 * (b % 2) + 2 * p], txl.cuda.float2_x(pair5))
                                    txl.assign(ok8[4 * (b % 2) + 2 * p + 1], txl.cuda.float2_y(pair5))
                                    txl.ptx["sub.rn.f32x2"](pair3, pair3, pair2)
                                    txl.ptx["fma.rn.f32x2"](
                                        pair5, pair1, pair3, txl.cuda.make_float2(dgv[i], dgv[i + 1])
                                    )
                                    txl.assign(dgv[i], txl.cuda.float2_x(pair5))
                                    txl.assign(dgv[i + 1], txl.cuda.float2_y(pair5))
                                if b % 2 == 1:
                                    emit_group_output(b // 2, ok8, TM_ADK, dk, xq_base)
                                if b < 7:
                                    txl.ptx[WAIT_LD]()
                            bar_wg()
                            txl.assign(dsum2, dsum_v2)
                            for u in range(8):
                                txl.ptx["ld.shared.v4.f32"](
                                    t4[0],
                                    t4[1],
                                    t4[2],
                                    t4[3],
                                    TT[dbx + (quad >> 1)].ptr_to(srow, 8 * u),
                                )
                                txl.assign(sum_pair0, txl.cuda.make_float2(t4[0], t4[1]))
                                txl.assign(sum_pair1, txl.cuda.make_float2(t4[2], t4[3]))
                                txl.ptx["add.rn.f32x2"](sum_pair0, sum_pair0, sum_pair1)
                                txl.ptx["add.rn.f32x2"](dsum2, dsum2, sum_pair0)
                            dsum = txl.local_scalar(
                                "float32", init=txl.cuda.float2_x(dsum2) + txl.cuda.float2_y(dsum2)
                            )
                            txl.ptx[FENCE_ASYNC]()
                            # Repair (defect of the original): the epilogue's tcgen05.ld of S3-S6 must be fenced
                            # before the arrive that lets the MMA warp overwrite those columns.
                            txl.ptx[TC_FENCE_BEFORE]()
                            mk.give(l_h_free, 0, at=(0,),
                                    owns=(tt(S_H, S_H + 4, R), tmem(S3, TMEM_COLS), tt(T1, T3), R(s_beta[par, 0:CHUNK])))
                            for s in (1, 2):
                                r = txl.local_scalar("uint32")
                                txl.ptx.shfl_sync.bfly.b32(
                                    r,
                                    txl.reinterpret(dsum, ty="uint32"),
                                    txl.uint32(s),
                                    txl.uint32(0x1F),
                                    txl.uint32(0xFFFFFFFF),
                                )
                                txl.assign(dsum, dsum + txl.reinterpret(r, ty="float32"))
                            with txl.if_((tq == txl.int32(0)) & (row0 + ti < rows)), txl.then_():
                                txl.ptx["st.global.L1::no_allocate.f32"](
                                    db.ptr_to(
                                        [(tok0 + txl.cast(row0 + ti, "int64")) * txl.int64(HV) + hv64]
                                    ),
                                    dsum,
                                )

                        epilogue()
                        txl.assign(dgk_k, txl.cuda.float2_x(dgk_k2) + txl.cuda.float2_y(dgk_k2))
                        phase("cumsum")
                        for i in range(32):
                            txl.assign(
                                dgv[i], txl.Select(row0 + txl.int32(i) < rows, dgv[i], txl.float32(0.0))
                            )

                        tot = txl.alloc_local([16], "float32")
                        for i in range(16):
                            txl.assign(tot[i], dgv[2 * i] + dgv[2 * i + 1])
                        for w in (8, 4, 2, 1):
                            for i in range(w):
                                txl.assign(tot[i], tot[i] + tot[i + w])
                        txl.ptx.st.shared.f32(
                            txl.address_of(s_dgk[wg, x]),
                            dgk + dgk_k + txl.Select(wg == txl.int32(0), txl.float32(0.0), tot[0]),
                        )
                        # The partials to the gate gradient, which reads the other warpgroup's (records/kda_backward_packed/plan.md).
                        mk.give(l_dg0, 0, at=(0,), owns=W(s_dgk[0:2, 0:128]))
                        for i in range(30, -1, -1):
                            txl.assign(dgv[i], dgv[i] + dgv[i + 1])
                    with mk.task("c_gate_gradient", cyc):
                        mk.take(l_dg0, 0, at=(0, cyc & txl.int32(1)), owns=W(s_dgk[0:2, 0:128]))
                        mk.take(launcher, cyc, owns=out_rows(dg_v, hv))
                        txl.ptx.ld.shared.f32(t0, txl.address_of(s_dgk[txl.int32(1) - wg, x]))
                        txl.assign(t1, t0 + dgk + dgk_k)
                        for i in range(32):
                            with txl.if_(row0 + txl.int32(i) < rows), txl.then_():
                                txl.ptx["st.global.L1::no_allocate.f32"](
                                    dg.ptr_to([x_base + txl.int64(i * HVK)]), dgv[i] + t1
                                )
                        mk.give(launcher, cyc, owns=own_dgk)
                        phase_end()
                        txl.assign(cyc, cyc + txl.int32(1))
                with mk.task("c_item", item):
                    mk.give(launcher, item, owns=(warp_tmem(TM_ADQ, 32), warp_tmem(TM_ADK, 32)))
                txl.assign(kk_, kk_ + txl.int32(1))
                txl.assign(cur, work_wait(kk_))
            # Repair (defect of the original): order this warp's last tcgen05.ld before the CTA barrier that
            # precedes the deallocation (PTX tcgen05 memory consistency: wait::ld, then fence::before_thread_sync).
            txl.ptx[TC_FENCE_BEFORE]()

        with auxg:
            with mma:
                tm = tmem_preamble()
                bd1 = txl.alloc_local([1], "uint64")
                zq1 = txl.alloc_local([1], "int32")

                op_kbg_k = Op(bd1, F_KBG, 128, 64, "k")
                op_vb_k = Op(bd1, F_VB, 128, 64, "k")
                op_kg_k = Op(bd1, F_KG, 128, 64, "k")
                op_akk1_k = Op(bd1, F_AKK, 64, 64, "k")
                op_hs_mn = Op(bd1, F_HS, 128, 128, "mn")
                op_w_mn = Op(bd1, F_KBG, 128, 128, "mn")
                op_kraw = Op(bd1, F_KV, 128, 64, "mn")
                op_vraw = Op(bd1, F_KV + 1, 128, 64, "mn")
                ID_T1 = idesc(128, 16, ta=1)
                bdI1 = txl.alloc_local([1], "uint64")
                txl.cuda.tcgen05.encode_matrix_descriptor(
                    txl.address_of(bdI1[0]), s_ident.ptr_to([0]), ldo=8, sdo=16, swizzle=0
                )
                st_kv1 = txl.PipelineState(1, phase=0)
                p1m = txl.local_scalar("int32", init=txl.int32(0))
                SET_UNITS = 2 * UNITS_PER_STAGE

                op_bakk_k = Op(bd1, B_AKK, 64, 64, "k")
                op_bdo_mn = Op(bd1, B_DO, 64, 64, "mn")
                DO2_UNITS = 2 * UNITS_PER_STAGE
                op_baqk_mn = Op(bd1, B_AQK, 64, 64, "mn")
                op_dhb_mn = Op(bd1, B_DHB, 128, 128, "mn")
                op_t2_mn = Op(bd1, B_T2, 128, 128, "mn")
                op_dv2_k = Op(bd1, B_DV2, 128, 64, "k")
                op_qraw = Op(bd1, B_QK, 128, 64, "mn")
                op_kraw_b = Op(bd1, B_QK + 1, 128, 64, "mn")
                st_qk1 = txl.PipelineState(1, phase=0)
                bqm = txl.local_scalar("int32", init=txl.int32(0))
                ID_M128N64 = idesc(128, 64)
                ID_VN = idesc(128, 64, ta=1, tb=1, nb=1)
                ID_HUPD = idesc(128, 128)
                ID_128x64_TATB = idesc(128, 64, ta=1, tb=1)
                ID_128x128_TB = idesc(128, 128, tb=1)
                ID_128x128_NB = idesc(128, 128, nb=1)
                st_tiles = txl.PipelineState(2, phase=0)
                st_akk = txl.PipelineState(2, phase=0)
                st_hs = txl.PipelineState(1, phase=0)
                st_w = txl.PipelineState(2, phase=0)
                st_vn = txl.PipelineState(1, phase=0)
                bcyc = txl.local_scalar("int32", init=txl.int32(0))
                mphase, mphase_end = make_phaser()

                def encode_base():
                    txl.ptx.ld.volatile.shared.s32(zq1[0], txl.address_of(s_tmem[1]))
                    txl.cuda.tcgen05.encode_matrix_descriptor(
                        txl.address_of(bd1[0]),
                        TT[zq1[0]].ptr_to(0, 0),
                        ldo=Op.LBO_BASE,
                        sdo=SBO_UNITS,
                        swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM.value,
                    )

                def kv_transpose(m, nch):
                    """Raw K and V chunk tiles -> channel-major fp32 K^T / V^T in TMEM (eight identity MMAs)."""
                    mphase("fmw-kv")
                    mk.take(l_kv_full, 0, at=(0, st_kv1.phase), owns=tt(F_KV, F_KV + 4))
                    mk.take(l_kv_read, 0, at=(0, (p1m & txl.int32(1)) ^ txl.int32(1)),
                            owns=tmem(TM_KT, TM_VT + 64, keep=m > txl.int32(0)))
                    txl.ptx[TC_FENCE_AFTER]()
                    mphase("fm-kvT")
                    with txl.if_(elected()), txl.then_():
                        for src, dst in ((op_kraw, TM_KT), (op_vraw, TM_VT)):
                            for j in range(4):
                                txl.ptx[MMA_SS](
                                    txl.cast(tm[0] + dst + 16 * j, "uint32"),
                                    src.desc(j),
                                    bdI1[0],
                                    txl.uint32(ID_T1),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.ptx.pred(0),
                                )
                        # The stream's last transposes hand their K/V stage to the compute warps with the
                        # columns (they observe its completion); the others back to the loader.
                        kv_last = m == nch - txl.int32(1)
                        mk.give(l_kvT_done, 0, at=(0,), completion="tcgen05",
                                owns=(tmem(TM_KT, TM_VT + 64), tt(F_KV, F_KV + 4, keep=kv_last)))
                        mk.give(l_kv_empty, 0, at=(0,), completion="tcgen05",
                                owns=tt(F_KV, F_KV + 4, keep=txl.Not(kv_last)))
                    st_kv1.advance()
                    txl.assign(p1m, p1m + txl.int32(1))

                def qk_transpose(m, nch):
                    """Raw q and k chunk tiles -> channel-major fp32 q^T / k^T in TMEM (eight identity MMAs)."""
                    mphase("bmw-qk")
                    qk_first = m == nch - txl.int32(1)
                    mk.take(l_qk_full, 0, at=(0, st_qk1.phase), owns=tt(B_QK, B_QK + 4))
                    mk.take(l_qk_read, 0, at=(0, (bqm & txl.int32(1)) ^ txl.int32(1)),
                            owns=tmem(TM_QT, TM_KTB + 64, keep=txl.Not(qk_first)))
                    txl.ptx[TC_FENCE_AFTER]()
                    mphase("bm-qkT")
                    with txl.if_(elected()), txl.then_():
                        for src, dst in ((op_qraw, TM_QT), (op_kraw_b, TM_KTB)):
                            for j in range(4):
                                txl.ptx[MMA_SS](
                                    txl.cast(tm[0] + dst + 16 * j, "uint32"),
                                    src.desc(j),
                                    bdI1[0],
                                    txl.uint32(ID_T1),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.ptx.pred(0),
                                )
                        # The stream's first transposes also hand over the T1 / kbg columns the compute warps
                        # write; its last, the q/k stage (they observe its completion).
                        qk_last = m == txl.int32(0)
                        mk.give(l_qkT_done, 0, at=(0,), completion="tcgen05",
                                owns=(tmem(TM_QT, TM_KTB + 64), tmem(TM_T1, TM_KB + 64, keep=qk_first),
                                      tt(B_QK, B_QK + 4, keep=qk_last)))
                        mk.give(l_qk_empty, 0, at=(0,), completion="tcgen05",
                                owns=tt(B_QK, B_QK + 4, keep=txl.Not(qk_last)))
                    st_qk1.advance()
                    txl.assign(bqm, bqm + txl.int32(1))

                with txl.while_(cur < num_streams):
                    is_fwd, seq, hv, hq, bos, seq_len, nch = stream_coords(cur)
                    with txl.if_(is_fwd == txl.int32(1)):
                        with txl.then_():
                            encode_base()
                            with mk.task("m_fwd", kk_):
                                mk.take(launcher, kk_, owns=(tmem(TM_W0, TM_KT), tmem(TM_KT, TM_VT + 64), R(s_ident[0:256])))
                                kv_transpose(txl.int32(0), nch)
                                with txl.if_(nch > txl.int32(1)), txl.then_():
                                    kv_transpose(txl.int32(1), nch)
                                with txl.serial(nch) as n:
                                    set_u = txl.local_scalar(
                                        "uint64",
                                        init=txl.cast(n & txl.int32(1), "uint64")
                                        * txl.uint64(SET_UNITS),
                                    )
                                    akk_u = txl.local_scalar(
                                        "uint64",
                                        init=txl.cast(st_akk.stage, "uint64")
                                        * txl.uint64(UNITS_PER_STAGE),
                                    )
                                    dW = (n & txl.int32(1)) * 64
                                    mphase("fmw-tiles")
                                    n1 = n & txl.int32(1)
                                    f_tiles_set = (tt(F_KG + 2 * n1, F_KG + 2 * n1 + 2), tt(F_KBG + 2 * n1, F_KBG + 2 * n1 + 2),
                                                   tt(F_VB + 2 * n1, F_VB + 2 * n1 + 2))
                                    akk_s = txl.cast(akk_u // txl.uint64(UNITS_PER_STAGE), "int32")
                                    akk_stage = tt(F_AKK + akk_s, F_AKK + akk_s + 1)
                                    akk_tail = n + txl.int32(2) >= nch
                                    w_set = (tmem(TM_W0 + dW, TM_W0 + dW + 64), tt(F_KBG + 2 * n1, F_KBG + 2 * n1 + 2))
                                    u_set = (tmem(TM_U0 + dW, TM_U0 + dW + 64), tt(F_VB + 2 * n1, F_VB + 2 * n1 + 2))
                                    mk.take(l_tiles_full, st_tiles.stage, at=(st_tiles.stage, st_tiles.phase), owns=f_tiles_set)
                                    mk.take(l_akk1_full, st_akk.stage, at=(st_akk.stage, st_akk.phase), owns=akk_stage)
                                    txl.ptx[TC_FENCE_AFTER]()
                                    mphase("fm-WU")
                                    with txl.if_(elected()), txl.then_():
                                        mma_chain(
                                            tm,
                                            TM_W0 + dW,
                                            op_kbg_k,
                                            op_akk1_k,
                                            ID_M128N64,
                                            False,
                                            a_units=set_u,
                                            b_units=akk_u,
                                        )
                                        mk.give(l_w_full, st_w.stage, at=(st_w.stage,), completion="tcgen05", owns=w_set)
                                        mma_chain(
                                            tm,
                                            TM_U0 + dW,
                                            op_vb_k,
                                            op_akk1_k,
                                            ID_M128N64,
                                            False,
                                            a_units=set_u,
                                            b_units=akk_u,
                                        )
                                        # The stream's last two Akk stages stay until the state update's commit, which
                                        # the compute warps observe.
                                        mk.give(l_akk1_empty, st_akk.stage, at=(st_akk.stage,), completion="tcgen05",
                                                owns=tt(F_AKK + akk_s, F_AKK + akk_s + 1, keep=txl.Not(akk_tail)))
                                    st_akk.advance()
                                    mphase("fmw-wT")
                                    mk.take(l_w_empty, st_w.stage, at=(st_w.stage, st_w.phase), owns=w_set)
                                    st_w.advance()
                                    mphase("fmw-hs")
                                    mk.take(l_hs_full, st_hs.stage, at=(st_hs.stage, st_hs.phase),
                                            owns=(tmem(TM_H, TM_H + 128), tt(F_HS, F_HS + 4, R)))
                                    txl.ptx[TC_FENCE_AFTER]()
                                    mphase("fm-Vn")
                                    with txl.if_(elected()), txl.then_():
                                        mma_chain(
                                            tm,
                                            TM_U0 + dW,
                                            op_hs_mn,
                                            op_w_mn,
                                            ID_VN,
                                            True,
                                            b_units=set_u,
                                        )
                                        mk.give(l_vn_full, 0, at=(0,), completion="tcgen05",
                                                owns=u_set + (tt(F_HS, F_HS + 4, R),))
                                    st_hs.advance()
                                    mphase("fmw-vnT")
                                    mk.take(l_vn_empty, 0, at=(0, st_vn.phase), owns=u_set)
                                    st_vn.advance()
                                    txl.ptx[TC_FENCE_AFTER]()
                                    mphase("fm-hupd")
                                    with txl.if_(elected()), txl.then_():
                                        mma_chain(
                                            tm,
                                            TM_H,
                                            op_kg_k,
                                            op_vb_k,
                                            ID_HUPD,
                                            True,
                                            a_units=set_u,
                                            b_units=set_u,
                                        )
                                        mk.give(l_tiles_empty, st_tiles.stage, at=(st_tiles.stage,), completion="tcgen05",
                                                owns=f_tiles_set + (tmem(TM_H, TM_H + 128),
                                                                    tt(F_AKK + akk_s, F_AKK + akk_s + 1, keep=akk_tail)))
                                    st_tiles.advance()
                                    with txl.if_(n + txl.int32(2) < nch), txl.then_():
                                        kv_transpose(n + txl.int32(2), nch)
                                    mphase_end()
                                mk.give(launcher, kk_, owns=tmem(TM_W0, TM_KT))
                        with txl.else_():
                            encode_base()
                            with mk.task("m_bwd", kk_):
                                mk.take(launcher, kk_, owns=(tmem(TM_BW, TM_QT), tmem(TM_QT, TM_KB + 64), R(s_ident[0:256])))
                                qk_transpose(nch - txl.int32(1), nch)
                                with txl.serial(nch) as rn:
                                    par = txl.local_scalar("int32", init=bcyc & txl.int32(1))
                                    t1_col = TM_T1 + par * 32
                                    kb_col = TM_KB + par * 32
                                    do_u = txl.local_scalar(
                                        "uint64", init=txl.cast(par, "uint64") * txl.uint64(DO2_UNITS)
                                    )
                                    mphase("bmw-prep")
                                    last_round = rn + txl.int32(1) >= nch
                                    t1_set = tmem(TM_T1 + par * 32, TM_T1 + par * 32 + 32)
                                    kb_set = tmem(TM_KB + par * 32, TM_KB + par * 32 + 32)
                                    do_slot = tt(B_DO + par * 2, B_DO + par * 2 + 2)
                                    mk.take(LMBS["prep_ready"], 0, at=(0, par),
                                            owns=(tt(B_T2, B_T2 + 2), t1_set, kb_set, W(s_bbeta[par, 0:CHUNK])))
                                    mk.take(l_bakk_full, 0, at=(0, par), owns=tt(B_AKK, B_AKK + 1))
                                    txl.ptx[TC_FENCE_AFTER]()
                                    mphase("bm-W")
                                    with txl.if_(elected()), txl.then_():
                                        mma_chain_ta(tm, TM_BW, kb_col, op_bakk_k, ID_M128N64, False)
                                        # The beta slot rides back to the compute warps; the stream's last Akk stage
                                        # too (they observe this commit).
                                        mk.give(LTCS["W_done"], 0, at=(0,), completion="tcgen05",
                                                owns=(tmem(TM_BW, TM_BW + 64), kb_set, W(s_bbeta[par, 0:CHUNK]),
                                                      tt(B_AKK, B_AKK + 1, keep=last_round)))
                                        mk.give(l_bakk_empty, 0, at=(0,), completion="tcgen05",
                                                owns=tt(B_AKK, B_AKK + 1, keep=txl.Not(last_round)))
                                    with txl.if_(rn + txl.int32(1) < nch), txl.then_():
                                        qk_transpose(nch - txl.int32(2) - rn, nch)
                                    mphase("bmw-dhb")
                                    mk.take(LMBS["dhb_ready"], 0, at=(0, par), owns=(tmem(TM_DH, TM_DH + 128), tt(B_DHB, B_DHB + 4, R)))
                                    mk.take(l_baqk_masked, 0, at=(0, par), owns=tt(B_AQK, B_AQK + 1))
                                    mk.take(l_bdo_full, par, at=(par, (bcyc >> 1) & txl.int32(1)), owns=do_slot)
                                    txl.ptx[TC_FENCE_AFTER]()
                                    mphase("bm-dv2")
                                    with txl.if_(elected()), txl.then_():
                                        mma_chain(
                                            tm,
                                            TM_DV2,
                                            op_bdo_mn,
                                            op_baqk_mn,
                                            ID_128x64_TATB,
                                            False,
                                            a_units=do_u,
                                        )
                                        mk.give(l_baqk_empty, 0, at=(0,), completion="tcgen05",
                                                owns=tt(B_AQK, B_AQK + 1, keep=txl.Not(last_round)))
                                        mma_chain(tm, TM_DV2, op_dhb_mn, op_t2_mn, ID_128x64_TATB, True)
                                        mk.give(LTCS["dv2_done"], 0, at=(0,), completion="tcgen05",
                                                owns=(tmem(TM_DV2, TM_DV2 + 64), tt(B_T2, B_T2 + 2), tt(B_DHB, B_DHB + 4, R),
                                                      tt(B_AQK, B_AQK + 1, keep=last_round)))
                                    mphase("bmw-rd")
                                    mk.take(LMBS["wT_ready"], 0, at=(0, par), owns=(tmem(TM_BW, TM_BW + 64), kb_set))
                                    mk.take(LMBS["dv2T_ready"], 0, at=(0, par), owns=(tmem(TM_DV2, TM_DV2 + 64), tt(B_DV2, B_DV2 + 2)))
                                    txl.ptx[TC_FENCE_AFTER]()
                                    mphase("bm-dh")
                                    with txl.if_(elected()), txl.then_():
                                        mma_chain_ta(
                                            tm,
                                            TM_DH,
                                            t1_col,
                                            op_bdo_mn,
                                            ID_128x128_TB,
                                            True,
                                            b_units=do_u,
                                        )
                                        mma_chain_ta(tm, TM_DH, kb_col, op_dv2_k, ID_128x128_NB, True)
                                        mk.give(LTCS["dh_done"], 0, at=(0,), completion="tcgen05",
                                                owns=(tmem(TM_DH, TM_DH + 128), t1_set, kb_set, tt(B_DV2, B_DV2 + 2)))
                                        mk.give(l_do_free, par, at=(par,), completion="tcgen05", owns=do_slot)
                                    mphase_end()
                                    txl.assign(bcyc, bcyc + txl.int32(1))
                                mk.give(launcher, kk_, owns=tmem(TM_BW, TM_QT))
                    # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                    # belong to different Tile occurrences).
                    with mk.task("m_join_arrive", kk_):
                        mk.give(l_bar5, kk_, at=BAR5, owns=())
                    with mk.task("m_join", kk_):
                        m_lo = txl.if_then_else(is_fwd == txl.int32(1), TM_KT, TM_QT)
                        mk.take(l_bar5, kk_, at=BAR5, owns=W((s_tmem, 0, 128, m_lo, TMEM_COLS)))
                        mk.give(launcher, kk_, owns=W((s_tmem, 0, 128, m_lo, TMEM_COLS)))
                    txl.assign(kk_, kk_ + txl.int32(1))
                    txl.assign(cur, work_wait(kk_, free=True))

            with loader:
                with txl.if_(elected()), txl.then_():
                    for m in (q_map, k_map, v_map, g_map, do_map, aqk_map, akk_map, h_map, dh_map):
                        txl.ptx.prefetch.tensormap(txl.address_of(m))
                st_kv = txl.PipelineState(1, phase=1)
                st_akk = txl.PipelineState(2, phase=1)
                st_g = txl.PipelineState(1, phase=1)
                st_qk = txl.PipelineState(1, phase=1)
                st_bg = txl.PipelineState(1, phase=1)
                bcyc = txl.local_scalar("int32", init=txl.int32(0))
                lphase, lphase_end = make_phaser()
                with txl.while_(cur < num_streams):
                    is_fwd, seq, hv, hq, bos, seq_len, nch = stream_coords(cur)
                    bos32 = txl.local_scalar("int32", init=txl.cast(bos, "int32"))
                    two = nch >= txl.int32(2)
                    with txl.if_(is_fwd == txl.int32(1)):
                        with txl.then_():
                            with mk.task("l_fwd", kk_):
                                # Each ring's first round in the stream takes its stage from the launch; so do the
                                # stages the compute warps write first (handed over with the first gate round).
                                akk_lo = txl.if_then_else(two, F_AKK, F_AKK + st_akk.stage)
                                akk_hi = txl.if_then_else(two, F_AKK + 2, F_AKK + st_akk.stage + 1)
                                mk.take(launcher, kk_, owns=(tt(F_KV, F_KV + 4), W(TT.buf[akk_lo:akk_hi]), tt(F_HS, F_VB + 4),
                                                            W(s_beta1[0 : txl.min(nch, txl.int32(2)), 0:CHUNK])))
                                with txl.serial(nch) as n:
                                    tok0 = bos32 + n * txl.int32(CHUNK)
                                    rows = txl.local_scalar("int32", init=chunk_rows(seq_len, n))
                                    later = n > txl.int32(0)
                                    mk.take(l_kv_empty, 0, at=(0, st_kv.phase), owns=tt(F_KV, F_KV + 4, keep=later))
                                    with txl.if_(elected()), txl.then_():
                                        mk.take(launcher, lid(kk_, n), owns=(R(tok_rows(k_v, tok0, CHUNK, hq)),
                                                                             R(tok_rows(v_v, tok0, CHUNK, hv))))
                                        mk.give(l_kv_full, 0, at=(0,), completion="target", tx=KV_BYTES, owns=())
                                        mb = txl.cuda.cvta_generic_to_shared(p_kv.full.ptr_to([0]))
                                        for d0 in (0, 64):
                                            txl.ptx[TMA_LD](
                                                TT[F_KV + txl.int32((d0 // 64) * 2)].ptr_to(0, 0),
                                                txl.address_of(k_map),
                                                txl.int32(d0),
                                                tok0,
                                                hq,
                                                mb,
                                            )
                                            txl.ptx[TMA_LD](
                                                TT[F_KV + txl.int32((d0 // 64) * 2 + 1)].ptr_to(0, 0),
                                                txl.address_of(v_map),
                                                txl.int32(d0),
                                                tok0,
                                                hv,
                                                mb,
                                            )
                                        with txl.if_(n + txl.int32(1) < nch), txl.then_():
                                            for d0 in (0, 64):
                                                txl.ptx[TMA_PREFETCH](
                                                    txl.address_of(k_map),
                                                    txl.int32(d0),
                                                    tok0 + txl.int32(CHUNK),
                                                    hq,
                                                )
                                                txl.ptx[TMA_PREFETCH](
                                                    txl.address_of(v_map),
                                                    txl.int32(d0),
                                                    tok0 + txl.int32(CHUNK),
                                                    hv,
                                                )
                                            for d0 in (0, 32, 64, 96):
                                                txl.ptx[TMA_PREFETCH](
                                                    txl.address_of(g_map),
                                                    txl.int32(d0),
                                                    tok0 + txl.int32(CHUNK),
                                                    hv,
                                                )
                                            txl.ptx[TMA_PREFETCH](
                                                txl.address_of(akk_map),
                                                txl.int32(0),
                                                tok0 + txl.int32(CHUNK),
                                                hv,
                                            )
                                        mk.give(l_kv_full, 0, at=(0,), completion="target", owns=tt(F_KV, F_KV + 4))
                                    st_kv.advance()
                                    mk.take(l_g_empty, 0, at=(0, st_g.phase),
                                            owns=(tt(F_G, F_G + 4, keep=later),
                                                  W(s_beta1[n & txl.int32(1), 0 : keep_hi(n >= txl.int32(2), 0, CHUNK)])))
                                    mk.take(launcher, lid(kk_, n), owns=R(tok_rows(beta_v, tok0, rows, hv)))
                                    with txl.if_(elected()), txl.then_():
                                        mk.take(launcher, lid(kk_, n), owns=R(tok_rows(g_v, tok0, CHUNK, hv)))
                                        mk.give(l_g_full, 0, at=(0,), completion="target", tx=G_BYTES, owns=())
                                        mbg = txl.cuda.cvta_generic_to_shared(p_g.full.ptr_to([0]))
                                        for j in range(4):
                                            txl.ptx[TMA_LD](
                                                TT[F_G + txl.int32(j)].ptr_to(0, 0),
                                                txl.address_of(g_map),
                                                txl.int32(32 * j),
                                                tok0,
                                                hv,
                                                mbg,
                                            )
                                        mk.give(l_g_full, 0, at=(0,), completion="target", owns=tt(F_G, F_G + 4))

                                    bslot = txl.local_scalar("int32", init=n & txl.int32(1))
                                    load_beta_lanes(
                                        lambda t: txl.address_of(s_beta1[bslot, t]), bos, hv, n, rows
                                    )
                                    bl = txl.lane_id()
                                    mk.give(l_g_full, 0, at=(0,),
                                            owns=(W(s_beta1[bslot, bl : bl + 1]), W(s_beta1[bslot, bl + 32 : bl + 33]),
                                                  tt(F_HS, F_HS + 4, keep=n == txl.int32(0)), tt(F_KG, F_VB + 4, keep=n == txl.int32(0))))
                                    st_g.advance()
                                    mk.take(l_akk1_empty, st_akk.stage, at=(st_akk.stage, st_akk.phase),
                                            owns=tt(F_AKK + st_akk.stage, F_AKK + st_akk.stage + 1, keep=n >= txl.int32(2)))
                                    with txl.if_(elected()), txl.then_():
                                        mk.take(launcher, lid(kk_, n), owns=R(tok_rows(akk_v, tok0, CHUNK, hv)))
                                        mk.give(l_akk1_full, st_akk.stage, at=(st_akk.stage,), completion="target", tx=A_BYTES, owns=())
                                        mb2 = txl.cuda.cvta_generic_to_shared(
                                            p_akk1.full.ptr_to([st_akk.stage])
                                        )
                                        txl.ptx[TMA_LD](
                                            TT[F_AKK + st_akk.stage].ptr_to(0, 0),
                                            txl.address_of(akk_map),
                                            txl.int32(0),
                                            tok0,
                                            hv,
                                            mb2,
                                        )
                                        mk.give(l_akk1_full, st_akk.stage, at=(st_akk.stage,), completion="target",
                                                owns=tt(F_AKK + st_akk.stage, F_AKK + st_akk.stage + 1))
                                    st_akk.advance()
                        with txl.else_():
                            with mk.task("l_bwd", kk_):
                                do_lo = txl.if_then_else(two, B_DO, B_DO + (bcyc & txl.int32(1)) * txl.int32(2))
                                do_hi = txl.if_then_else(two, B_DO + 4, B_DO + (bcyc & txl.int32(1)) * txl.int32(2) + 2)
                                sb_lo = txl.if_then_else(two, txl.int32(0), bcyc & txl.int32(1))
                                sb_hi = txl.if_then_else(two, txl.int32(2), (bcyc & txl.int32(1)) + txl.int32(1))
                                mk.take(launcher, kk_, owns=(tt(B_QK, B_QK + 4), W(TT.buf[do_lo:do_hi]), tt(B_G, B_DV2 + 2),
                                                            W(s_bbeta[sb_lo:sb_hi, 0:CHUNK])))
                                with txl.serial(nch) as rn:
                                    n = nch - txl.int32(1) - rn
                                    par = txl.local_scalar("int32", init=bcyc & txl.int32(1))
                                    tok0 = bos32 + n * txl.int32(CHUNK)
                                    rows = txl.local_scalar("int32", init=chunk_rows(seq_len, n))
                                    later = rn > txl.int32(0)

                                    lphase("blw-qk")
                                    mk.take(l_qk_empty, 0, at=(0, st_qk.phase), owns=tt(B_QK, B_QK + 4, keep=later))
                                    lphase("bl-qk")
                                    with txl.if_(elected()), txl.then_():
                                        mk.take(launcher, lid(kk_, rn), owns=(R(tok_rows(q_v, tok0, CHUNK, hq)),
                                                                              R(tok_rows(k_v, tok0, CHUNK, hq))))
                                        mk.give(l_qk_full, 0, at=(0,), completion="target", tx=KV_BYTES, owns=())
                                        mb = txl.cuda.cvta_generic_to_shared(p_qk.full.ptr_to([0]))
                                        for d0 in (0, 64):
                                            txl.ptx[TMA_LD](
                                                TT[B_QK + txl.int32((d0 // 64) * 2)].ptr_to(0, 0),
                                                txl.address_of(q_map),
                                                txl.int32(d0),
                                                tok0,
                                                hq,
                                                mb,
                                            )
                                            txl.ptx[TMA_LD](
                                                TT[B_QK + txl.int32((d0 // 64) * 2 + 1)].ptr_to(0, 0),
                                                txl.address_of(k_map),
                                                txl.int32(d0),
                                                tok0,
                                                hq,
                                                mb,
                                            )
                                        with txl.if_(n > txl.int32(0)), txl.then_():
                                            tokp = tok0 - txl.int32(CHUNK)
                                            for d0 in (0, 64):
                                                txl.ptx[TMA_PREFETCH](
                                                    txl.address_of(q_map), txl.int32(d0), tokp, hq
                                                )
                                                txl.ptx[TMA_PREFETCH](
                                                    txl.address_of(k_map), txl.int32(d0), tokp, hq
                                                )
                                                txl.ptx[TMA_PREFETCH](
                                                    txl.address_of(do_map), txl.int32(d0), tokp, hv
                                                )
                                            for d0 in (0, 32, 64, 96):
                                                txl.ptx[TMA_PREFETCH](
                                                    txl.address_of(g_map), txl.int32(d0), tokp, hv
                                                )
                                            txl.ptx[TMA_PREFETCH](
                                                txl.address_of(aqk_map), txl.int32(0), tokp, hv
                                            )
                                            txl.ptx[TMA_PREFETCH](
                                                txl.address_of(akk_map), txl.int32(0), tokp, hv
                                            )
                                        mk.give(l_qk_full, 0, at=(0,), completion="target", owns=tt(B_QK, B_QK + 4))
                                    st_qk.advance()

                                    lphase("blw-g")
                                    mk.take(l_bg_free, 0, at=(0, st_bg.phase),
                                            owns=(tt(B_G, B_G + 4, keep=later),
                                                  W(s_bbeta[par, 0 : keep_hi(rn >= txl.int32(2), 0, CHUNK)])))
                                    mk.take(launcher, lid(kk_, rn), owns=R(tok_rows(beta_v, tok0, rows, hv)))
                                    lphase("bl-g")
                                    with txl.if_(elected()), txl.then_():
                                        mk.take(launcher, lid(kk_, rn), owns=R(tok_rows(g_v, tok0, CHUNK, hv)))
                                        mk.give(l_bg_full, 0, at=(0,), completion="target", tx=G_BYTES, owns=())
                                        mbg = txl.cuda.cvta_generic_to_shared(b_g_full.ptr_to([0]))
                                        for j in range(4):
                                            txl.ptx[TMA_LD](
                                                TT[B_G + j].ptr_to(0, 0),
                                                txl.address_of(g_map),
                                                txl.int32(32 * j),
                                                tok0,
                                                hv,
                                                mbg,
                                            )
                                        mk.give(l_bg_full, 0, at=(0,), completion="target", owns=tt(B_G, B_G + 4))
                                    load_beta_lanes(
                                        lambda t: txl.address_of(s_bbeta[par, t]), bos, hv, n, rows
                                    )
                                    bl = txl.lane_id()
                                    mk.give(l_bg_full, 0, at=(0,),
                                            owns=(W(s_bbeta[par, bl : bl + 1]), W(s_bbeta[par, bl + 32 : bl + 33]),
                                                  tt(B_T2, B_DV2 + 2, keep=rn == txl.int32(0))))
                                    st_bg.advance()

                                    lphase("blw-do")
                                    do_slot = tt(B_DO + par * 2, B_DO + par * 2 + 2)
                                    with txl.if_(rn > txl.int32(1)), txl.then_():
                                        mk.take(l_do_free, par, at=(par, ((bcyc >> 1) & txl.int32(1)) ^ txl.int32(1)),
                                                owns=do_slot)
                                    lphase("bl-do")
                                    with txl.if_(elected()), txl.then_():
                                        mk.take(launcher, lid(kk_, rn), owns=R(tok_rows(do_v, tok0, CHUNK, hv)))
                                        mk.give(l_bdo_full, par, at=(par,), completion="target", tx=DO_BYTES, owns=())
                                        mbd = txl.cuda.cvta_generic_to_shared(b_bdo_full.ptr_to([par]))
                                        for d0 in (0, 64):
                                            txl.ptx[TMA_LD](
                                                TT[
                                                    B_DO + par * txl.int32(2) + txl.int32(d0 // 64)
                                                ].ptr_to(0, 0),
                                                txl.address_of(do_map),
                                                txl.int32(d0),
                                                tok0,
                                                hv,
                                                mbd,
                                            )
                                        mk.give(l_bdo_full, par, at=(par,), completion="target", owns=do_slot)
                                    lphase("blw-a")
                                    # These depth-one tiles persist across backward streams.
                                    # ``rn`` resets per stream; ``bcyc`` tracks every reuse.
                                    with txl.if_(bcyc > txl.int32(0)), txl.then_():
                                        mk.take(l_baqk_empty, 0, at=(0, par ^ txl.int32(1)), owns=tt(B_AQK, B_AQK + 1, keep=later))
                                    with txl.if_(elected()), txl.then_():
                                        mk.take(launcher, lid(kk_, rn), owns=(R(tok_rows(aqk_v, tok0, CHUNK, hv)),
                                                                              R(tok_rows(akk_v, tok0, CHUNK, hv))))
                                        mk.give(l_baqk_full, 0, at=(0,), completion="target", tx=A_BYTES, owns=())
                                        mb = txl.cuda.cvta_generic_to_shared(b_baqk_full.ptr_to([0]))
                                        txl.ptx[TMA_LD](
                                            TT[B_AQK].ptr_to(0, 0),
                                            txl.address_of(aqk_map),
                                            txl.int32(0),
                                            tok0,
                                            hv,
                                            mb,
                                        )
                                        mk.give(l_baqk_full, 0, at=(0,), completion="target", owns=tt(B_AQK, B_AQK + 1))
                                    with txl.if_(bcyc > txl.int32(0)), txl.then_():
                                        mk.take(l_bakk_empty, 0, at=(0, par ^ txl.int32(1)), owns=tt(B_AKK, B_AKK + 1, keep=later))
                                    with txl.if_(elected()), txl.then_():
                                        mk.give(l_bakk_full, 0, at=(0,), completion="target", tx=A_BYTES, owns=())
                                        mb = txl.cuda.cvta_generic_to_shared(b_bakk_full.ptr_to([0]))
                                        txl.ptx[TMA_LD](
                                            TT[B_AKK].ptr_to(0, 0),
                                            txl.address_of(akk_map),
                                            txl.int32(0),
                                            tok0,
                                            hv,
                                            mb,
                                        )
                                        mk.give(l_bakk_full, 0, at=(0,), completion="target", owns=tt(B_AKK, B_AKK + 1))
                                    lphase_end()
                                    txl.assign(bcyc, bcyc + txl.int32(1))
                    claim_publish(kk_ + txl.int32(1))
                    # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                    # belong to different Tile occurrences).
                    with mk.task("l_join_arrive", kk_):
                        mk.give(l_bar5, kk_, at=BAR5, owns=())
                    with mk.task("l_join", kk_):
                        # What the stream used, back to the loader (and the launch) for the next unit.
                        fw = is_fwd == txl.int32(1)
                        bw = txl.Not(fw)
                        j_akk_lo = txl.if_then_else(two, F_AKK, F_AKK + (st_akk.stage ^ txl.int32(1)))
                        j_akk_hi = txl.if_then_else(fw, txl.if_then_else(two, F_AKK + 2, j_akk_lo + 1), j_akk_lo)
                        j_do_lo = txl.if_then_else(two, B_DO, B_DO + ((bcyc & txl.int32(1)) ^ txl.int32(1)) * txl.int32(2))
                        j_do_hi = txl.if_then_else(bw, txl.if_then_else(two, B_DO + 4, j_do_lo + 2), j_do_lo)
                        j_s1_hi = txl.if_then_else(fw, txl.min(nch, txl.int32(2)), txl.int32(0))
                        j_sb_lo = txl.if_then_else(two, txl.int32(0), (bcyc & txl.int32(1)) ^ txl.int32(1))
                        j_sb_hi = txl.if_then_else(bw, txl.if_then_else(two, txl.int32(2), j_sb_lo + 1), j_sb_lo)
                        l_left = (tt(F_KV, F_KV + 4), W(TT.buf[j_akk_lo:j_akk_hi]), tt(F_HS, F_VB + 4, keep=fw),
                                  W(s_beta1[0:j_s1_hi, 0:CHUNK]), W(TT.buf[j_do_lo:j_do_hi]), tt(B_G, B_DV2 + 2, keep=bw),
                                  W(s_bbeta[j_sb_lo:j_sb_hi, 0:CHUNK]))
                        mk.take(l_bar5, kk_, at=BAR5, owns=l_left)
                        mk.give(launcher, kk_, owns=l_left)
                    txl.assign(kk_, kk_ + txl.int32(1))
                    txl.assign(cur, work_wait(kk_))

            with w10:
                st_hs = txl.PipelineState(1, phase=0)
                bcyc = txl.local_scalar("int32", init=txl.int32(0))
                with txl.while_(cur < num_streams):
                    is_fwd, seq, hv, hq, bos, seq_len, nch = stream_coords(cur)
                    cb = chunk_base(seq)

                    fidx_s = txl.local_scalar("int32", init=seq * txl.int32(HV) + hv)
                    with txl.if_(is_fwd == txl.int32(1)):
                        with txl.then_():
                            with mk.task("s_fwd", kk_):
                                with txl.serial(nch) as n:
                                    egc_n = W(tok_rows(eg_v, bos + txl.cast(n * txl.int32(CHUNK), "int64"),
                                                       chunk_rows(seq_len, n), hv))
                                    mk.take(l_hs_full, st_hs.stage, at=(st_hs.stage, st_hs.phase),
                                            owns=(tt(F_HS, F_HS + 4, R), egc_n))
                                    hs_more = n + txl.int32(1) < nch
                                    with txl.if_(elected()), txl.then_():
                                        txl.ptx[FENCE_ASYNC]()
                                        mk.take(launcher, lid(kk_, n), owns=W(hsnap_v[cb + n, hv]))
                                        idx = (cb + n) * txl.int32(HV) + hv
                                        for d0 in (0, 64):
                                            txl.ptx[TMA_ST](
                                                txl.address_of(h_map),
                                                txl.int32(d0),
                                                txl.int32(0),
                                                idx,
                                                TT[
                                                    F_HS
                                                    + st_hs.stage * txl.int32(4)
                                                    + txl.int32((d0 // 64) * 2)
                                                ].ptr_to(0, 0),
                                            )
                                        txl.ptx[BULK_COMMIT]()
                                        txl.ptx[BULK_WAIT_READ](0)
                                        mk.give(l_hs_empty, st_hs.stage, at=(st_hs.stage,),
                                                owns=tt(F_HS, F_HS + 4, R, keep=hs_more))
                                        mk.give(l_bar5, kk_, at=BAR5, owns=tt(F_HS, F_HS + 4, R, keep=txl.Not(hs_more)))

                                        txl.ptx[BULK_WAIT](0)
                                        txl.ptx["fence.proxy.async.global"]()
                                        # The chunk's snapshot and decay-cache rows, published by the progress flag.
                                        mk.give(l_flags, fidx_s * txl.int32(65536) + n + txl.int32(1),
                                                at=(fidx_s, ep64 + txl.cast(n + txl.int32(1), "int64")),
                                                owns=(W(hsnap_v[cb + n, hv]), egc_n))
                                    st_hs.advance()
                        with txl.else_():
                            with mk.task("s_bwd", kk_):
                                with txl.serial(nch) as rn:
                                    n = nch - txl.int32(1) - rn
                                    par = bcyc & txl.int32(1)
                                    mk.take(LMBS["dhb_ready"], 0, at=(0, par), owns=tt(B_DHB, B_DHB + 4, R))
                                    with txl.if_(elected()), txl.then_():
                                        txl.ptx[FENCE_ASYNC]()
                                        mk.take(launcher, lid(kk_, rn), owns=W(dhsnap_v[cb + n, hv]))
                                        idx = (cb + n) * txl.int32(HV) + hv
                                        for d0 in (0, 64):
                                            txl.ptx[TMA_ST](
                                                txl.address_of(dh_map),
                                                txl.int32(d0),
                                                txl.int32(0),
                                                idx,
                                                TT[B_DHB + txl.int32((d0 // 64) * 2)].ptr_to(0, 0),
                                            )
                                        txl.ptx[BULK_COMMIT]()
                                        txl.ptx[BULK_WAIT_READ](0)
                                        mk.give(l_dhb_stored, 0, at=(0,), owns=tt(B_DHB, B_DHB + 4, R))
                                        txl.ptx[BULK_WAIT](0)
                                        txl.ptx["fence.proxy.async.global"]()
                                        mk.give(l_flags, (num_chains + fidx_s) * txl.int32(65536) + rn + txl.int32(1),
                                                at=(num_chains + fidx_s, ep64 + txl.cast(rn + txl.int32(1), "int64")),
                                                owns=W(dhsnap_v[cb + n, hv]))
                                    txl.assign(bcyc, bcyc + txl.int32(1))
                    with txl.if_(elected()), txl.then_():
                        txl.ptx[BULK_WAIT](0)
                        txl.ptx["fence.proxy.async.global"]()

                    # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                    # belong to different Tile occurrences).
                    with mk.task("s_join_arrive", kk_):
                        mk.give(l_bar5, kk_, at=BAR5, owns=())
                    with mk.task("s_join", kk_):
                        mk.take(l_bar5, kk_, at=BAR5, owns=())
                    txl.assign(kk_, kk_ + txl.int32(1))
                    txl.assign(cur, work_wait(kk_, free=True))

            with w11:
                bcyc = txl.local_scalar("int32", init=txl.int32(0))
                lane = txl.lane_id()
                with txl.while_(cur < num_streams):
                    is_fwd, seq, hv, hq, bos, seq_len, nch = stream_coords(cur)
                    with txl.if_(is_fwd == txl.int32(0)), txl.then_():
                        with mk.task("x_bwd", kk_):
                            with txl.serial(nch) as rn:
                                n = nch - txl.int32(1) - rn
                                par = bcyc & txl.int32(1)
                                rows = txl.local_scalar("int32", init=chunk_rows(seq_len, n))
                                mk.take(l_baqk_full, 0, at=(0, par), owns=tt(B_AQK, B_AQK + 1))

                                for half in range(2):
                                    diag = txl.alloc_local([4], "uint32")
                                    dmat = lane >> txl.int32(3)
                                    dblk = txl.int32(4 * half) + dmat
                                    dptr = TT[B_AQK].ptr_to(
                                        dblk * txl.int32(8) + (lane & txl.int32(7)), dblk * txl.int32(8)
                                    )
                                    txl.ptx["ldmatrix.sync.aligned.m8n8.x4.shared.b16"](
                                        diag[0], diag[1], diag[2], diag[3], dptr
                                    )
                                    drow = lane >> txl.int32(2)
                                    dcol = (lane & txl.int32(3)) * txl.int32(2)
                                    dmask = txl.Select(
                                        dcol > drow,
                                        txl.uint32(0),
                                        txl.Select(
                                            dcol == drow, txl.uint32(0x0000FFFF), txl.uint32(0xFFFFFFFF)
                                        ),
                                    )
                                    for e in range(4):
                                        blk_row = txl.int32(8 * (4 * half + e)) + drow
                                        txl.assign(
                                            diag[e],
                                            txl.Select(blk_row < rows, diag[e] & dmask, txl.uint32(0)),
                                        )
                                    txl.ptx["stmatrix.sync.aligned.m8n8.x4.shared.b16"](
                                        dptr, diag[0], diag[1], diag[2], diag[3]
                                    )
                                for r in range(2):
                                    rowc = lane + txl.int32(32 * r)
                                    for u in range(1, 8):
                                        with txl.if_(txl.int32(8 * u) > rowc), txl.then_():
                                            txl.ptx["st.shared.v4.b32"](
                                                TT[B_AQK].ptr_to(rowc, 8 * u),
                                                txl.uint32(0),
                                                txl.uint32(0),
                                                txl.uint32(0),
                                                txl.uint32(0),
                                            )
                                    with txl.if_(rowc >= rows), txl.then_():
                                        for u in range(0, 8):
                                            txl.ptx["st.shared.v4.b32"](
                                                TT[B_AQK].ptr_to(rowc, 8 * u),
                                                txl.uint32(0),
                                                txl.uint32(0),
                                                txl.uint32(0),
                                                txl.uint32(0),
                                            )
                                txl.ptx[FENCE_ASYNC]()
                                mk.give(l_baqk_masked, 0, at=(0,), owns=tt(B_AQK, B_AQK + 1))
                                txl.assign(bcyc, bcyc + txl.int32(1))
                    # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                    # belong to different Tile occurrences).
                    with mk.task("x_join_arrive", kk_):
                        mk.give(l_bar5, kk_, at=BAR5, owns=())
                    with mk.task("x_join", kk_):
                        mk.take(l_bar5, kk_, at=BAR5, owns=())
                    txl.assign(kk_, kk_ + txl.int32(1))
                    txl.assign(cur, work_wait(kk_, free=True))

            # All four auxiliary warps must synchronize before reallocating.
            txl.ptx.bar.sync(txl.uint32(7), txl.uint32(128))

        with auxg:
            with mma:
                tm = tmem_preamble()
                cyc = txl.local_scalar("int32", init=txl.int32(0))

                def mwait(nm, owns):
                    mk.take(LMB[nm], 0, at=(0, cyc & txl.int32(1)), owns=owns)
                    txl.ptx[TC_FENCE_AFTER]()

                def s4_half(off):
                    """One 16-lane half of each warp quarter of the M=64 accumulator at S4 (lane offset 0 or 16)."""
                    return tuple(W((s_tmem, 32 * q + off, 32 * q + off + 16, S4, S4 + 64)) for q in range(4))

                if HALF_DA_READOUT:
                    da_s, da_q = s4_half(0), s4_half(16)
                else:
                    da_s, da_q = (tmem(S4, S4 + 64),), (tmem(S1, S1 + 64),)

                mphase, mphase_end = make_phaser()
                bd = txl.alloc_local([1], "uint64")
                zq = txl.alloc_local([1], "int32")
                op_T1k = Op(bd, T1, 128, 64, "k")
                op_T2k = Op(bd, T2, 128, 64, "k")
                op_T3k = Op(bd, T3, 128, 64, "k")
                op_T3mn = Op(bd, T3, 128, 128, "mn")
                op_ZTk = Op(bd, ZT, 128, 64, "k")
                op_ZTmn = Op(bd, ZT, 128, 128, "mn")
                op_dAqk_k = Op(bd, T5, 64, 64, "k")
                op_dAkk_k = Op(bd, T5 + 1, 64, 64, "k")
                op_T6mn = Op(bd, T6, 128, 128, "mn")
                op_dAqk_mn = Op(bd, T5, 64, 64, "mn")
                op_dAm_k = Op(bd, DAM, 64, 64, "k")
                op_X_mn = Op(bd, T6, 64, 64, "mn")
                op_dAkk_mn = Op(bd, T5 + 1, 64, 64, "mn")
                op_DHBk = Op(bd, DHB, 128, 128, "k")
                op_DHBmn = Op(bd, DHB, 128, 128, "mn")
                op_DV2k = Op(bd, DV2, 128, 64, "k")
                op_DV2mn = Op(bd, DV2, 128, 128, "mn")
                op_DVBmn = Op(bd, DVB, 128, 128, "mn")
                op_do_k128 = Op(bd, S_DO, 64, 128, "k")
                op_do_mn64 = Op(bd, S_DO, 64, 64, "mn")
                op_h_k = Op(bd, S_H, 128, 128, "k")
                op_h_mn = Op(bd, S_H, 128, 128, "mn")
                op_aqk_mn = Op(bd, S_AQK, 64, 64, "mn")
                op_akk_k = Op(bd, S_AKK, 64, 64, "k")
                op_akk_mn = Op(bd, S_AKK, 64, 64, "mn")
                ID_128x64 = idesc(128, 64)
                ID_128x64_TATB_NB = idesc(128, 64, ta=1, tb=1, nb=1)
                ID_128x64_TATB = idesc(128, 64, ta=1, tb=1)
                ID_128x64_TB = idesc(128, 64, tb=1)
                ID_128x64_TB_NA = idesc(128, 64, tb=1, na=1)
                ID_64x64_TB = idesc(64, 64, tb=1)
                ID_64x64_TATB = idesc(64, 64, ta=1, tb=1)
                ID_64x64 = idesc(64, 64)

                op_egT = Op(bd, ST_G, 64, 64, "mn")
                op_vT = Op(bd, ST_V, 64, 64, "mn")
                op_qT = Op(bd, ST_Q, 64, 64, "mn")
                op_kT = Op(bd, ST_K, 64, 64, "mn")
                ID_T = idesc(128, 16, ta=1)
                bdI = txl.alloc_local([1], "uint64")
                txl.cuda.tcgen05.encode_matrix_descriptor(
                    txl.address_of(bdI[0]), s_ident.ptr_to([0]), ldo=8, sdo=16, swizzle=0
                )

                item = txl.local_scalar("int32", init=cur - num_streams)
                with txl.while_(cur < total_work):
                    txl.assign(item, cur - num_streams)
                    retry_item = txl.local_scalar("bool", init=False)
                    with txl.serial(G) as gi:
                        par = cyc & txl.int32(1)
                        txl.ptx.ld.volatile.shared.s32(zq[0], txl.address_of(s_tmem[1]))
                        txl.cuda.tcgen05.encode_matrix_descriptor(
                            txl.address_of(bd[0]),
                            TT[zq[0]].ptr_to(0, 0),
                            ldo=Op.LBO_BASE,
                            sdo=SBO_UNITS,
                            swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM.value,
                        )
                        akk_u = txl.local_scalar(
                            "uint64", init=txl.cast(par, "uint64") * txl.uint64(UNITS_PER_STAGE)
                        )
                        mphase("mw-xT")
                        m_first = cyc == txl.int32(0)
                        m_later = txl.Not(m_first)
                        akk_st = tt(S_AKK + par, S_AKK + par + 1)
                        with mk.task("m_cycle", cyc):
                            mk.take(l_in_full, 0, at=(0, par), owns=tt(ST_Q, ST_V + 2))
                            mk.take(l_eg_full, 0, at=(0, par), owns=tt(ST_G, ST_G + 2))

                            mk.take(l_h_free, 0, at=(0, par ^ txl.int32(1)),
                                    owns=(tmem(S3, TMEM_COLS, keep=m_later), tt(T1, T3, keep=m_later)))
                            mk.take(launcher, cyc, owns=(tmem(S1, S2 + 64), tmem(S3, TMEM_COLS, keep=m_first),
                                                         R(s_ident[0:256])))
                            txl.ptx[TC_FENCE_AFTER]()
                            mphase("m-xT")
                            with txl.if_(elected()), txl.then_():
                                for src, dst in ((op_egT, S1), (op_vT, S2), (op_qT, S3), (op_kT, S4)):
                                    for j in range(4):
                                        txl.ptx[MMA_SS](
                                            txl.cast(tm[0] + dst + 16 * j, "uint32"),
                                            src.desc(j),
                                            bdI[0],
                                            txl.uint32(ID_T),
                                            txl.uint32(0),
                                            txl.uint32(0),
                                            txl.uint32(0),
                                            txl.uint32(0),
                                            txl.ptx.pred(0),
                                        )
                                # The q/k stage goes to the loader (its dH load), the rest to the compute warps.
                                mk.give(LTC["xT_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tt(ST_G, ST_G + 2), tt(ST_Q, ST_V + 2), tmem(S1, S4 + 64),
                                              tt(T1, T3, keep=m_later)))
                            mphase("mw-early")
                            mwait("t_early", (tt(T1, T3 + 2), tmem(S1, S4 + 64), W(s_dgk[0:2, 0:128])))
                            mk.take(l_akk_full, par, at=(par, (cyc >> 1) & txl.int32(1)), owns=())
                            mk.take(l_akk_masked, par, at=(par, (cyc >> 1) & txl.int32(1)), owns=akk_st)
                            mk.take(l_h_full, 0, at=(0, par), owns=tt(S_H, S_H + 4, R))
                            txl.ptx[TC_FENCE_AFTER]()
                            mphase("m-Z")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S2, op_h_mn, op_T3mn, ID_128x64_TATB_NB, True)
                                mk.give(LTC["Z_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S2, S2 + 64), W(s_dgk[0:2, 0:128])))
                            mphase("mw-aqk")
                            mk.take(l_aqk_masked, 0, at=(0, par), owns=tt(S_AQK, S_AQK + 1))
                            mk.take(l_do_full, 0, at=(0, par), owns=tt(S_DO, S_DO + 2))
                            txl.ptx[TC_FENCE_AFTER]()
                            mphase("m-dvp")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S3, op_do_mn64, op_aqk_mn, ID_128x64_TATB, False)
                                mk.give(l_aqk_empty, 0, at=(0,), completion="tcgen05", owns=tt(S_AQK, S_AQK + 1))
                            mphase("mw-dhb")
                            mk.take(l_dhb_full, 0, at=(0, par), owns=tt(DHB, DHB + 4, R))
                            txl.ptx[TC_FENCE_AFTER]()
                            mphase("m-dv2")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(
                                    tm,
                                    S3,
                                    op_DHBmn,
                                    op_T2k if False else Op(bd, T2, 128, 128, "mn"),
                                    ID_128x64_TATB,
                                    True,
                                )
                                mk.give(LTC["dv2_done"], 0, at=(0,), completion="tcgen05", owns=tmem(S3, S3 + 64))
                            mphase("mw-zT")
                            # The compute warps' read share of DHB comes with zT_ready; both return with dk_done.
                            mwait("zT_ready", (tt(ZT, ZT + 2), tmem(S2, S2 + 64), tt(DHB, DHB + 4, R)))
                            mphase("m-Vn")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S2, op_ZTk, op_akk_k, ID_128x64, False, b_units=akk_u)
                                mk.give(LTC["Vn_done"], 0, at=(0,), completion="tcgen05", owns=tmem(S2, S2 + 64))
                            mphase("mw-dv2T")
                            mwait("dv2T_ready", (tt(DV2, DV2 + 2), tmem(S3, S3 + 64)))
                            mphase("m-dAs")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S4, op_DV2mn, op_ZTmn, ID_64x64_TATB, False)
                                mk.give(LTC["dAs_done"], 0, at=(0,), completion="tcgen05", owns=da_s + (tt(ZT, ZT + 2),))
                                mma_chain(
                                    tm, S3, op_DV2k, op_akk_mn, ID_128x64_TB, False, b_units=akk_u
                                )
                                mk.give(LTC["dvb_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S3, S3 + 64), tt(DVB, DVB + 2)))
                            mphase("mw-vnT")
                            mwait("vnT_ready", (tt(T6, T6 + 2), tmem(S2, S2 + 64)))
                            mphase("m-dAqk")
                            with txl.if_(elected()), txl.then_():
                                if HALF_DA_READOUT:
                                    mma_chain(
                                        tm, S4 + (16 << 16), op_do_k128, op_T6mn, ID_64x64_TB, False
                                    )
                                else:
                                    mma_chain(tm, S1, op_do_k128, op_T6mn, ID_64x64_TB, False)
                                mk.give(LTC["dAqk_done"], 0, at=(0,), completion="tcgen05", owns=da_q)
                                mma_chain(tm, S5, op_DHBk, op_T6mn, ID_128x64_TB, False)
                                mk.give(LTC["dk_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S5, S5 + 64), tt(DHB, DHB + 4, R), tt(DHB, DHB + 4, R), tt(T6, T6 + 2)))
                            mphase("mw-dAm")
                            mwait("dAm_ready", da_s + (tt(DAM, DAM + 1),))
                            mwait("dAqk_tile_ready", da_q + (tt(T5, T5 + 1),))
                            mphase("m-X")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S1, op_dAm_k, op_akk_k, ID_64x64, False, b_units=akk_u)
                                mk.give(LTC["X_done"], 0, at=(0,), completion="tcgen05", owns=tmem(S1, S1 + 64))
                                mma_chain(tm, S4, op_h_k, op_do_k128, ID_128x64, False)
                                mk.give(l_do_empty, 0, at=(0,), completion="tcgen05", owns=tt(S_DO, S_DO + 2))
                                mma_chain(tm, S4, op_T2k, op_dAqk_k, ID_128x64, True)
                            retry_bits = txl.local_scalar("uint16")
                            retry_lane = txl.lane_id()
                            retry_risk = txl.local_scalar("bool", init=False)
                            for retry_half in range(2):
                                retry_i = retry_lane + txl.int32(32 * retry_half)
                                txl.ptx.ld.shared.u16(retry_bits, TT[T5].ptr_to(retry_i, retry_i))
                                txl.assign(
                                    retry_risk,
                                    retry_risk
                                    | ((retry_bits & txl.uint16(0x7FFF)) >= txl.uint16(0x4100)),
                                )
                            # Repair (defect of the original): every lane's generic read of the diagonal must precede
                            # the elected lane's commit that releases the stage, and the TMA that overwrites it next.
                            txl.ptx[FENCE_ASYNC]()
                            txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))
                            retry_mask = txl.local_scalar("uint32")
                            txl.ptx.vote_sync.ballot.b32(
                                retry_mask, txl.ptx.pred(retry_risk), txl.uint32(0xFFFFFFFF)
                            )
                            txl.assign(retry_item, retry_item | (retry_mask != txl.uint32(0)))
                            with txl.if_(elected()), txl.then_():
                                mk.give(LTC["dq2_done"], 0, at=(0,), completion="tcgen05", owns=tmem(S4, S4 + 64))
                            mphase("mw-dvepi")
                            mwait("dv_epi_done", (tt(DVB, DVB + 2), tmem(S3, S3 + 64)))
                            mphase("m-dwb")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S6, op_h_k, op_DVBmn, ID_128x64_TB_NA, False)
                            mphase("mw-X")
                            mwait("X_ready", (tt(T6, T6 + 2), tmem(S1, S1 + 64)))
                            mphase("m-Y")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(
                                    tm, S2, op_akk_mn, op_X_mn, ID_64x64_TATB, False, a_units=akk_u
                                )
                                mk.give(LTC["Y_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S2, S2 + 64), tt(T5 + 1, T5 + 2)))
                                mk.give(l_akk_empty, par, at=(par,), completion="tcgen05", owns=akk_st)
                            mphase("mw-intra")
                            mwait("intra_ready", (tt(T5 + 1, T5 + 2), tmem(S2, S2 + 64)))
                            mphase("m-dkt")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S6, op_T2k, op_dAkk_k, ID_128x64, True)
                                mma_chain(tm, S3, op_T1k, op_dAqk_mn, ID_128x64_TB, False)
                                mma_chain(tm, S3, op_T3k, op_dAkk_mn, ID_128x64_TB, True)
                                mk.give(LTC["dkt_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S3, S3 + 64), tmem(S6, S6 + 64), tt(T1, T3)))
                                # The decay-cache stage (and dAqk / dAkk) and the MMA's read share of H to the
                                # loader; T3, DVB and T6 to the compute warps.
                                mk.give(LTC["chunk_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tt(ST_G, ST_G + 2), tt(S_H, S_H + 4, R), tt(T3, DVB + 2), tt(T6, T6 + 2)))
                            mk.give(launcher, cyc, owns=tmem(S1, S2 + 64))
                        mphase_end()
                        txl.assign(cyc, cyc + txl.int32(1))
                    with txl.if_((retry_lane == txl.int32(0)) & retry_item), txl.then_():
                        retry_slot = txl.local_scalar("int32")
                        txl.ptx["atom.global.add.s32"](
                            retry_slot, range_flags.ptr_to([range_entries]), txl.int32(1)
                        )
                        txl.ptx.st.global_.s32(
                            range_flags.ptr_to([range_entries + txl.int32(1) + retry_slot]), item
                        )
                        retry_old = txl.local_scalar("uint32")
                        txl.ptx["atom.global.or.b32"](
                            retry_old, range_flags.ptr_to([0]), txl.uint32(4)
                        )
                    txl.assign(kk_, kk_ + txl.int32(1))
                    txl.assign(cur, work_wait(kk_, free=True))

            with loader:
                with txl.if_(elected()), txl.then_():
                    for m in (q_map, k_map, v_map, eg_map, do_map, aqk_map, akk_map, h_map, dh_map):
                        txl.ptx.prefetch.tensormap(txl.address_of(m))
                cyc = txl.local_scalar("int32", init=txl.int32(0))
                lphase, lphase_end = make_phaser()
                item = txl.local_scalar("int32", init=cur - num_streams)
                with txl.while_(cur < total_work):
                    txl.assign(item, cur - num_streams)
                    c, hq, seq, n, bos, rows, nch_i = item_coords(item)
                    bos32 = txl.local_scalar("int32", init=txl.cast(bos, "int32"))
                    tok0 = txl.local_scalar("int32", init=bos32 + n * txl.int32(CHUNK))

                    lphase("lw-flags")
                    with mk.task("l_item", item):
                        with txl.if_(elected()), txl.then_():
                            tgt_f = txl.local_scalar(
                                "int64", init=ep64 + txl.cast(n + txl.int32(1), "int64")
                            )
                            tgt_b = txl.local_scalar("int64", init=ep64 + txl.cast(nch_i - n, "int64"))
                            mk.take(launcher, item, owns=R(cu_seqlens[0 : num_seqs + 1]))
                            for gi_ in range(G):
                                fidx = seq * txl.int32(HV) + hq * txl.int32(G) + txl.int32(gi_)
                                hv_g = hq * txl.int32(G) + txl.int32(gi_)
                                # The chunk's forward snapshot and decay-cache rows, then its state-gradient snapshot.
                                mk.take(l_flags, fidx * txl.int32(65536) + n + txl.int32(1), at=(fidx, tgt_f),
                                        owns=(R(hsnap_v[c, hv_g]), R(tok_rows(eg_v, tok0, rows, hv_g))))
                                mk.take(l_flags, (num_chains + fidx) * txl.int32(65536) + nch_i - n,
                                        at=(num_chains + fidx, tgt_b), owns=R(dhsnap_v[c, hv_g]))

                            with txl.if_(rows < txl.int32(CHUNK)), txl.then_():
                                tgt_1 = txl.local_scalar("int64", init=ep64 + txl.int64(1))
                                s2 = txl.local_scalar("int32", init=seq + txl.int32(1))
                                b2 = txl.local_scalar("int32", init=tok0 + rows)
                                with txl.while_((s2 < num_seqs) & (b2 < tok0 + txl.int32(CHUNK))):
                                    for gi_ in range(G):
                                        # The next sequence's first decay-cache rows inside this chunk's 64-row box.
                                        w2 = s2 * txl.int32(HV) + hq * txl.int32(G) + txl.int32(gi_)
                                        b2_64 = txl.cast(b2, "int64")
                                        e2 = txl.min(txl.cast(tok0 + txl.int32(CHUNK), "int64"), cu_seqlens[s2 + 1])
                                        mk.take(l_flags, w2 * txl.int32(65536) + txl.int32(1), at=(w2, tgt_1),
                                                owns=R(eg_v[b2_64:e2, hq * txl.int32(G) + txl.int32(gi_)]))
                                    _, l2 = seq_len_of(s2)
                                    txl.assign(b2, b2 + l2)
                                    txl.assign(s2, s2 + txl.int32(1))
                        txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))
                        txl.ptx["fence.proxy.async.global"]()
                        lphase_end()
                        with txl.serial(G) as gi:
                            hv = txl.local_scalar("int32", init=hq * txl.int32(G) + gi)
                            par = cyc & txl.int32(1)
                            npar = par ^ txl.int32(1)
                            hidx = c * txl.int32(HV) + hv
                            lphase("lw-mid")
                            l_first = cyc == txl.int32(0)
                            # The CTA's first cycle takes the stages from the launch (the compute warps' first ones go
                            # on with b_in_full); each cycle's beta slot makes a round trip through the launch.
                            mk.take(launcher, cyc, owns=(W(s_beta[par, 0:CHUNK]), tt(ST_G, ST_G + 2, keep=l_first),
                                                         tt(ST_Q, S_AQK + 1, keep=l_first),
                                                         tt(S_AKK + par, S_AKK + par + 1, keep=cyc < txl.int32(2)),
                                                         tt(T1, DV2 + 2, keep=l_first), tt(T6, T6 + 2, keep=l_first)))
                            with txl.if_(cyc > txl.int32(0)), txl.then_():
                                mk.take(l_mid_free, 0, at=(0, npar), owns=tt(ST_Q, ST_V + 2))
                            lphase("l-issue")
                            mk.take(launcher, cyc, owns=R(tok_rows(beta_v, tok0, rows, hv)))
                            with txl.if_(elected()), txl.then_():
                                mk.take(launcher, cyc, owns=(R(tok_rows(q_v, tok0, CHUNK, hq)), R(tok_rows(k_v, tok0, CHUNK, hq)),
                                                             R(tok_rows(v_v, tok0, CHUNK, hv)), R(tok_rows(do_v, tok0, CHUNK, hv)),
                                                             R(tok_rows(aqk_v, tok0, CHUNK, hv)),
                                                             R(tok_rows(akk_v, tok0, CHUNK, hv))))
                                mk.give(l_in_full, 0, at=(0,), completion="target", tx=IN_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_in_full.ptr_to([0]))
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[ST_Q + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(q_map),
                                        txl.int32(d0),
                                        tok0,
                                        hq,
                                        mb,
                                    )
                                    txl.ptx[TMA_LD](
                                        TT[ST_K + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(k_map),
                                        txl.int32(d0),
                                        tok0,
                                        hq,
                                        mb,
                                    )
                                    txl.ptx[TMA_LD](
                                        TT[ST_V + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(v_map),
                                        txl.int32(d0),
                                        tok0,
                                        hv,
                                        mb,
                                    )
                                mk.give(l_in_full, 0, at=(0,), completion="target", owns=tt(ST_Q, ST_V + 2))
                            load_beta_lanes_g(bos, hv, n, rows, par)
                            bl = txl.lane_id()
                            mk.give(l_in_full, 0, at=(0,),
                                    owns=(W(s_beta[par, bl : bl + 1]), W(s_beta[par, bl + 32 : bl + 33]),
                                          tt(T1, DV2 + 2, keep=l_first), tt(T6, T6 + 2, keep=l_first)))
                            lphase("lw-chunk")
                            with txl.if_(cyc > txl.int32(0)), txl.then_():
                                mk.take(LTC["chunk_done"], 0, at=(0, npar), owns=(tt(ST_G, ST_G + 2), tt(S_H, S_H + 4, R)))
                            lphase("l-issue2")
                            with txl.if_(elected()), txl.then_():
                                mk.give(l_eg_full, 0, at=(0,), completion="target", tx=EG_BYTES, owns=())
                                mbe = txl.cuda.cvta_generic_to_shared(b_eg_full.ptr_to([0]))
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[ST_G + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(eg_map),
                                        txl.int32(d0),
                                        tok0,
                                        hv,
                                        mbe,
                                    )
                                mk.give(l_eg_full, 0, at=(0,), completion="target", owns=tt(ST_G, ST_G + 2))
                            with txl.if_(cyc > txl.int32(0)), txl.then_():
                                mk.take(l_do_empty, 0, at=(0, npar), owns=tt(S_DO, S_DO + 2))
                            with txl.if_(elected()), txl.then_():
                                mk.give(l_do_full, 0, at=(0,), completion="target", tx=DO_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_do_full.ptr_to([0]))
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[S_DO + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(do_map),
                                        txl.int32(d0),
                                        tok0,
                                        hv,
                                        mb,
                                    )
                                mk.give(l_do_full, 0, at=(0,), completion="target", owns=tt(S_DO, S_DO + 2))
                            with txl.if_(cyc > txl.int32(0)), txl.then_():
                                mk.take(l_h_free, 0, at=(0, npar), owns=(tt(S_H, S_H + 4, R), W(s_beta[npar, 0:CHUNK])))
                                mk.give(launcher, cyc, owns=W(s_beta[npar, 0:CHUNK]))
                                # Both read shares of H, the MMA's (chunk_done) and the compute warps' (h_free), become
                                # the W of the next H load.
                                mk.give(launcher, cyc, owns=tt(S_H, S_H + 4, R))
                                mk.give(launcher, cyc, owns=tt(S_H, S_H + 4, R))
                                mk.take(launcher, cyc, owns=tt(S_H, S_H + 4))
                            with txl.if_(elected()), txl.then_():
                                mk.give(l_h_full, 0, at=(0,), completion="target", tx=H_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_h_full.ptr_to([0]))
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[S_H + (d0 // 64) * 2].ptr_to(0, 0),
                                        txl.address_of(h_map),
                                        txl.int32(d0),
                                        txl.int32(0),
                                        hidx,
                                        mb,
                                    )
                                mk.give(l_h_full, 0, at=(0,), completion="target", owns=tt(S_H, S_H + 4))
                            with txl.if_(cyc > txl.int32(0)), txl.then_():
                                mk.take(l_aqk_empty, 0, at=(0, npar), owns=tt(S_AQK, S_AQK + 1))
                            with txl.if_(elected()), txl.then_():
                                mk.give(l_aqk_full, 0, at=(0,), completion="target", tx=A_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_aqk_full.ptr_to([0]))
                                txl.ptx[TMA_LD](
                                    TT[S_AQK].ptr_to(0, 0),
                                    txl.address_of(aqk_map),
                                    txl.int32(0),
                                    tok0,
                                    hv,
                                    mb,
                                )
                                mk.give(l_aqk_full, 0, at=(0,), completion="target", owns=tt(S_AQK, S_AQK + 1))
                            with txl.if_(cyc > txl.int32(1)), txl.then_():
                                mk.take(l_akk_empty, par, at=(par, ((cyc >> 1) & txl.int32(1)) ^ txl.int32(1)),
                                        owns=tt(S_AKK + par, S_AKK + par + 1))
                            with txl.if_(elected()), txl.then_():
                                mk.give(l_akk_full, par, at=(par,), completion="target", tx=A_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_akk_full.ptr_to([par]))
                                txl.ptx[TMA_LD](
                                    TT[S_AKK + par].ptr_to(0, 0),
                                    txl.address_of(akk_map),
                                    txl.int32(0),
                                    tok0,
                                    hv,
                                    mb,
                                )
                                mk.give(l_akk_full, par, at=(par,), completion="target", owns=tt(S_AKK + par, S_AKK + par + 1))

                            lphase("lw-qkfree")
                            mk.take(LTC["xT_done"], 0, at=(0, par), owns=tt(ST_Q, ST_K + 2))
                            with txl.if_(cyc > txl.int32(0)), txl.then_():
                                mk.take(LTC["dk_done"], 0, at=(0, npar), owns=())
                            lphase("l-dhb")
                            with txl.if_(elected()), txl.then_():
                                mk.give(l_dhb_full, 0, at=(0,), completion="target", tx=H_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_dhb_full.ptr_to([0]))
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[DHB + (d0 // 64) * 2].ptr_to(0, 0),
                                        txl.address_of(dh_map),
                                        txl.int32(d0),
                                        txl.int32(0),
                                        hidx,
                                        mb,
                                    )
                                mk.give(l_dhb_full, 0, at=(0,), completion="target", owns=tt(DHB, DHB + 4))

                                with txl.if_(gi + txl.int32(1) < txl.int32(G)):
                                    with txl.then_():
                                        hvn = hv + txl.int32(1)
                                        for tmap in (v_map, do_map, eg_map):
                                            for d0 in (0, 64):
                                                txl.ptx[TMA_PREFETCH](
                                                    txl.address_of(tmap), txl.int32(d0), tok0, hvn
                                                )
                                        txl.ptx[TMA_PREFETCH](
                                            txl.address_of(aqk_map), txl.int32(0), tok0, hvn
                                        )
                                        txl.ptx[TMA_PREFETCH](
                                            txl.address_of(akk_map), txl.int32(0), tok0, hvn
                                        )
                                        for d0 in (0, 64):
                                            txl.ptx[TMA_PREFETCH](
                                                txl.address_of(h_map),
                                                txl.int32(d0),
                                                txl.int32(0),
                                                hidx + txl.int32(1),
                                            )
                                            txl.ptx[TMA_PREFETCH](
                                                txl.address_of(dh_map),
                                                txl.int32(d0),
                                                txl.int32(0),
                                                hidx + txl.int32(1),
                                            )
                            lphase_end()
                            txl.assign(cyc, cyc + txl.int32(1))
                    claim_publish(kk_ + txl.int32(1))
                    txl.assign(kk_, kk_ + txl.int32(1))
                    txl.assign(cur, work_wait(kk_))

            with w10:
                g_masker(txl.int32(0), "mask0_item")
            with w11:
                g_masker(txl.int32(1), "mask1_item")
        txl.cuda.cta_sync()
        with txl.if_(txl.warp_id() == 8), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(txl.local_scalar("int32", init=tmem_preamble()[0]), "uint32"),
                txl.uint32(TMEM_COLS),
            )

        with txl.if_(txl.thread_id() == txl.int32(0)), txl.then_():
            done = txl.local_scalar("int32")
            txl.ptx["atom.acq_rel.gpu.global.add.s32"](
                done, stream_counter.ptr_to([1]), txl.int32(1)
            )
            with txl.if_(done == num_ctas - txl.int32(1)), txl.then_():
                txl.ptx["st.release.gpu.global.s32"](stream_counter.ptr_to([0]), txl.int32(0))
                txl.ptx["st.release.gpu.global.s32"](stream_counter.ptr_to([1]), txl.int32(0))

    txl.MBarrier._wait = _CUDA_MBAR_WAIT
    return kda_bwd_native_mega


def make_mega_kernel(HQ: int, HV: int, static_grid=None, item_only=False, *, backend_config=None):
    import contextlib

    txl.MBarrier._wait = _ptx_mbarrier_wait
    G = HV // HQ
    HALF_DA_READOUT = HQ < 96
    HALF_XY_READOUT = HQ < 96
    HQK64 = txl.int64(HQ * D)
    G = HV // HQ
    HQK = HQ * D
    HVK = HV * D
    HVK64 = txl.int64(HVK)

    F_KV, F_AKK, F_HS, F_G, F_KG, F_KBG, F_VB = 0, 4, 6, 10, 14, 18, 22

    B_QK, B_DO, B_G, B_AQK, B_AKK, B_T2, B_DHB, B_DV2 = 0, 4, 8, 12, 13, 14, 16, 20

    MAXSEQ = 64
    TM_H, TM_W0, TM_U0, TM_KT, TM_VT = 0, 128, 256, 384, 448
    TM_DH, TM_BW, TM_DV2, TM_QT, TM_KTB, TM_T1, TM_KB = 0, 128, 192, 256, 320, 384, 448

    T1, T2, T3, T5, T6, DHB = 0, 2, 4, 8, 10, 12
    DV2, ZT, DVB, DAM = 6, 8, 6, 9
    PB0, PB1 = 12, 14
    ST_Q, ST_K, ST_V, ST_G = 12, 14, 16, 8
    S_DO, S_H, S_AQK, S_AKK = 18, 20, 24, 25
    IN_BYTES = 3 * CHUNK * D * 2
    EG_BYTES = CHUNK * D * 2
    DO_BYTES = CHUNK * D * 2
    H_BYTES = D * D * 2

    TM_ADQ, TM_ADK = 0, 64
    S1, S2, S3, S4, S6, S5 = 128, 192, 256, 320, 384, 448
    TMEM_COLS = 512

    @txl.kernel()
    def kda_bwd_mega(
        q: txl.Tensor((txl.int64(),), "bfloat16"),
        k: txl.Tensor((txl.int64(),), "bfloat16"),
        v: txl.Tensor((txl.int64(),), "bfloat16"),
        beta: txl.Tensor((txl.int64(),), "bfloat16"),
        aqk: txl.Tensor((txl.int64(),), "bfloat16"),
        akk: txl.Tensor((txl.int64(),), "bfloat16"),
        g: txl.Tensor((txl.int64(),), "float32"),
        egcache: txl.Tensor((txl.int64(),), "bfloat16"),
        do: txl.Tensor((txl.int64(),), "bfloat16"),
        dht: txl.Tensor((txl.int64(),), "float32"),
        h0: txl.Tensor((txl.int64(),), "float32"),
        hsnap: txl.Tensor((txl.int64(),), "bfloat16"),
        dhsnap: txl.Tensor((txl.int64(),), "bfloat16"),
        cu_seqlens: txl.Tensor((txl.int64(),), "int64"),
        dq: txl.Tensor((txl.int64(),), "float32"),
        dk: txl.Tensor((txl.int64(),), "float32"),
        dv: txl.Tensor((txl.int64(),), "bfloat16"),
        db: txl.Tensor((txl.int64(),), "float32"),
        dg: txl.Tensor((txl.int64(),), "float32"),
        dh0: txl.Tensor((txl.int64(),), "float32"),
        stream_counter: txl.Tensor((txl.int64(),), "int32"),
        flags: txl.Tensor((txl.int64(),), "int64"),
        stream_tab: txl.Tensor((txl.int64(),), "int32"),
        item_tab: txl.Tensor((txl.int64(),), "int32"),
        seq_tab: txl.Tensor((txl.int64(),), "int32"),
        q_map: txl.Ptr(txl.TensorMap),
        k_map: txl.Ptr(txl.TensorMap),
        v_map: txl.Ptr(txl.TensorMap),
        g_map: txl.Ptr(txl.TensorMap),
        eg_map: txl.Ptr(txl.TensorMap),
        do_map: txl.Ptr(txl.TensorMap),
        aqk_map: txl.Ptr(txl.TensorMap),
        akk_map: txl.Ptr(txl.TensorMap),
        h_map: txl.Ptr(txl.TensorMap),
        dh_map: txl.Ptr(txl.TensorMap),
        scale: "float32",
        num_seqs: "int32",
        num_items: "int32",
        num_ctas: "int32",
        epoch: "int32",
        range_flags: txl.Tensor((txl.int64(),), "int32"),
        range_allowed: "int32",
        range_entries: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=num_ctas if static_grid is None else static_grid, block=12 * 32
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        range_bad = txl.local_scalar("uint32", init=txl.uint32(0))
        range_idx = txl.local_scalar("int32", init=txl.thread_id())
        with txl.while_(range_idx < range_entries):
            range_part = txl.local_scalar("uint32")
            txl.ptx.ld.global_.u32(range_part, range_flags.ptr_to([range_idx]))
            txl.assign(range_bad, range_bad | range_part)
            txl.assign(range_idx, range_idx + txl.int32(384))
        range_count = txl.local_scalar("uint32")
        range_bad_pred = txl.local_scalar("bool", init=(range_bad & txl.uint32(2)) != txl.uint32(0))
        txl.ptx.bar.red.popc.u32(
            range_count, txl.uint32(0), txl.uint32(384), txl.ptx.pred(range_bad_pred)
        )
        range_safe = txl.local_scalar(
            "bool", init=(range_count == txl.uint32(0)) & (range_allowed != txl.int32(0))
        )
        diagonal_bit = 4 if item_only else 1
        diagonal_pred = txl.local_scalar(
            "bool", init=(range_bad & txl.uint32(diagonal_bit)) != txl.uint32(0)
        )
        diagonal_count = txl.local_scalar("uint32")
        txl.ptx.bar.red.popc.u32(
            diagonal_count, txl.uint32(0), txl.uint32(384), txl.ptx.pred(diagonal_pred)
        )
        diagonal_needed = txl.local_scalar("bool", init=diagonal_count != txl.uint32(0))
        with txl.if_(txl.Not(diagonal_needed)), txl.then_():
            txl.return_(txl.int32(0))
        for buf in (q, k, v, aqk, akk, g, egcache, do, hsnap, dhsnap):
            txl.keep_alive(buf.data)
        num_chains = num_seqs * txl.int32(HV)
        retry_count = txl.local_scalar("int32", init=num_items)
        launcher = mk.link()
        l_ident = mk.link(mk.contracts.NamedBarrier, count=384, rendezvous=True)
        if item_only:
            # The retry count word: every thread reads it here; the CTA's read share travels with the CTA barriers
            # (rendezvous links) to the end, where the done counter's last arriver resets the word.
            retry_word = range_flags[range_entries : range_entries + 1]
            l_prologue = mk.link(mk.contracts.NamedBarrier, count=384, rendezvous=True)
            l_exit = mk.link(mk.contracts.NamedBarrier, count=384, rendezvous=True)
            l_done = mk.link(mk.contracts.Counter, stream_counter)
            # The host zeroes the done counter before the launch.
            mk.give(l_done, -1, at=(1, 0), completion="init", owns=())
            with mk.task("retry_count", 0):
                mk.take(launcher, 0, owns=R(retry_word))
                txl.ptx.ld.global_.s32(retry_count, range_flags.ptr_to([range_entries]))
                mk.give(l_ident, 0, at=(0,), owns=R(retry_word))
        num_streams = txl.int32(0) if item_only else num_chains * txl.int32(2)
        total_work = retry_count if item_only else num_streams + num_items
        cta = txl.local_scalar("int32", init=txl.cast(txl.cta_id(), "int32"))
        ITEM_RING = 4

        ep64 = txl.local_scalar("int64", init=txl.cast(epoch, "int64") * txl.int64(1 << 32))

        sp = txl.specialize()
        cg = sp.role("cg", warps=list(range(8)), regs=232)
        auxg = sp.warpgroup("aux", warps=[8, 9, 10, 11], regs=40)
        loader = sp.role("loader", warps=[8], group=auxg)
        mma = sp.role("mma", warps=[9], group=auxg)
        w10 = sp.role("w10", warps=[10], group=auxg)
        w11 = sp.role("w11", warps=[11], group=auxg)

        smem = txl.smem_pool()
        s_tmem = smem.alloc((4,), "int32", align=16)

        p_kv = txl.Pipeline(smem, 1, full="tma", empty="tcgen05")
        p_akk1 = txl.Pipeline(smem, 2, full="tma", empty="tcgen05")
        p_tiles = txl.Pipeline(smem, 2, full="mbar", empty="tcgen05", init_full=256)
        p_hs = txl.Pipeline(smem, 1, full="mbar", empty="mbar", init_full=256, init_empty=9)
        p_w = txl.Pipeline(smem, 2, full="tcgen05", empty="mbar", init_empty=256)
        p_vn = txl.Pipeline(smem, 1, full="tcgen05", empty="mbar", init_empty=256)
        p_g = txl.Pipeline(smem, 1, full="tma", empty="mbar", init_full=33, init_empty=256)
        b_kvT_done = txl.TCGen05Bar(smem, 1)
        b_kvT_done.init(1)
        b_kv_read = txl.MBarrier(smem, 1)
        b_kv_read.init(256)

        p_qk = txl.Pipeline(smem, 1, full="tma", empty="tcgen05")
        b_qkT_done = txl.TCGen05Bar(smem, 1)
        b_qkT_done.init(1)
        b_qk_read = txl.MBarrier(smem, 1)
        b_qk_read.init(256)
        b_g_full = txl.TMABar(smem, 1)
        b_g_full.init(33)
        b_g_free = txl.MBarrier(smem, 1)
        b_g_free.init(256)
        b_bdo_full = txl.TMABar(smem, 2)
        b_bdo_full.init(1)
        b_baqk_full = txl.TMABar(smem, 1)
        b_baqk_full.init(1)
        b_baqk_masked = txl.MBarrier(smem, 1)
        b_baqk_masked.init(32)
        b_baqk_empty = txl.TCGen05Bar(smem, 1)
        b_baqk_empty.init(1)
        b_bakk_full = txl.TMABar(smem, 1)
        b_bakk_full.init(1)
        b_bakk_empty = txl.TCGen05Bar(smem, 1)
        b_bakk_empty.init(1)
        b_dhb_stored = txl.MBarrier(smem, 1)
        b_dhb_stored.init(1)
        MB = {}
        for nm in ("prep_ready", "wT_ready", "dhb_ready", "dv2T_ready"):
            MB[nm] = txl.MBarrier(smem, 1)
            MB[nm].init(256)
        TC = {}
        for nm in ("W_done", "dv2_done", "dh_done"):
            TC[nm] = txl.TCGen05Bar(smem, 1)
            TC[nm].init(1)

        b_in_full = txl.TMABar(smem, 1)
        b_in_full.init(33)
        b_eg_full = txl.TMABar(smem, 1)
        b_eg_full.init(1)
        b_mid_free = txl.MBarrier(smem, 1)
        b_mid_free.init(256)
        b_qk_free = txl.MBarrier(smem, 1)
        b_qk_free.init(256)
        b_do_full = txl.TMABar(smem, 1)
        b_do_full.init(1)
        b_h_full = txl.TMABar(smem, 1)
        b_h_full.init(1)
        b_dhb_full = txl.TMABar(smem, 1)
        b_dhb_full.init(1)
        b_aqk_full = txl.TMABar(smem, 1)
        b_aqk_full.init(1)
        b_akk_full = txl.TMABar(smem, 2)
        b_akk_full.init(1)
        b_do_empty = txl.TCGen05Bar(smem, 1)
        b_do_empty.init(1)
        b_h_free = txl.MBarrier(smem, 1)
        b_h_free.init(256)
        b_intra_free = txl.MBarrier(smem, 1)
        b_intra_free.init(256)
        b_stable_full = txl.MBarrier(smem, 1)
        b_stable_full.init(256)
        b_aqk_empty = txl.TCGen05Bar(smem, 1)
        b_aqk_empty.init(1)
        b_akk_empty = txl.TCGen05Bar(smem, 2)
        b_akk_empty.init(1)
        mbg_names = [
            "t_early",
            "zT_ready",
            "vnT_ready",
            "dv2T_ready",
            "dAqk_tile_ready",
            "dAm_ready",
            "X_ready",
            "intra_ready",
            "dv_epi_done",
        ]
        MBG = {}
        for nm in mbg_names:
            MBG[nm] = txl.MBarrier(smem, 1)
            MBG[nm].init(256)
        b_dg0_ready = txl.MBarrier(smem, 1)
        b_dg0_ready.init(256)
        b_aqk_masked = txl.MBarrier(smem, 1)
        b_aqk_masked.init(64)
        b_akk_masked = txl.MBarrier(smem, 2)
        b_akk_masked.init(64)
        tcg_names = [
            "Z_done",
            "Vn_done",
            "dv2_done",
            "dAqk_done",
            "dk_done",
            "dAs_done",
            "dvb_done",
            "X_done",
            "Y_done",
            "dq2_done",
            "dkt_done",
            "chunk_done",
            "xT_done",
        ]
        TCG = {}
        for nm in tcg_names:
            TCG[nm] = txl.TCGen05Bar(smem, 1)
            TCG[nm].init(1)

        TT = smem.alloc((27, 64, 64), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_beta1 = smem.alloc((2, CHUNK), "float32", align=16)
        s_bbeta = smem.alloc((2, CHUNK), "float32", align=16)

        s_beta = smem.alloc((2, 64), "float32", align=16)
        s_dgk = smem.alloc((2, 128), "float32", align=16)

        s_seq = smem.alloc((MAXSEQ, 4), "int32", align=16)

        s_work = smem.alloc((ITEM_RING,), "int32", align=16)
        b_work = txl.MBarrier(smem, ITEM_RING)
        b_work.init(1)
        # Repair (records/kda_backward_packed/plan.md, Defects): the MMA warp and warps 10-11 free a slot after reading its word; the loader
        # waits before the next word overwrites it.
        b_work_free = txl.MBarrier(smem, ITEM_RING)
        b_work_free.init(3)
        # Repair (records/kda_backward_packed/plan.md, Defects): a dO slot's own release (the dh MMA's commit), which the loader waits two
        # rounds later; dh_done alone could pass a generation before the loader's wait returned (M-gen).
        b_do_free = txl.TCGen05Bar(smem, 2)
        b_do_free.init(1)
        s_ident = smem.alloc((256,), "bfloat16", align=128)

        # ---- MK: links on the source's barriers and flags (records/kda_backward_packed/plan.md, native megakernel) ----------------------------

        def link(bar):
            return mk.link(mk.contracts.Mbarrier, bar)

        # Stream phase: the forward recurrence's rings.
        l_kv_full, l_kv_empty = link(p_kv.full), link(p_kv.empty)
        l_akk1_full, l_akk1_empty = link(p_akk1.full), link(p_akk1.empty)
        l_tiles_full, l_tiles_empty = link(p_tiles.full), link(p_tiles.empty)
        l_hs_full, l_hs_empty = link(p_hs.full), link(p_hs.empty)
        l_w_full, l_w_empty = link(p_w.full), link(p_w.empty)
        l_vn_full, l_vn_empty = link(p_vn.full), link(p_vn.empty)
        l_g_full, l_g_empty = link(p_g.full), link(p_g.empty)
        l_kvT_done, l_kv_read = link(b_kvT_done), link(b_kv_read)
        # Stream phase: the backward recurrence's rings.
        l_qk_full, l_qk_empty = link(p_qk.full), link(p_qk.empty)
        l_qkT_done, l_qk_read = link(b_qkT_done), link(b_qk_read)
        l_bg_full, l_bg_free = link(b_g_full), link(b_g_free)
        l_bdo_full = link(b_bdo_full)
        l_baqk_full, l_baqk_masked, l_baqk_empty = link(b_baqk_full), link(b_baqk_masked), link(b_baqk_empty)
        l_bakk_full, l_bakk_empty = link(b_bakk_full), link(b_bakk_empty)
        l_dhb_stored = link(b_dhb_stored)
        LMBS = {nm: link(MB[nm]) for nm in MB}
        LTCS = {nm: link(TC[nm]) for nm in TC}
        l_do_free = link(b_do_free)
        # Item phase.
        l_in_full, l_eg_full, l_mid_free = link(b_in_full), link(b_eg_full), link(b_mid_free)
        l_do_full, l_do_empty = link(b_do_full), link(b_do_empty)
        l_h_full, l_h_free, l_dhb_full = link(b_h_full), link(b_h_free), link(b_dhb_full)
        l_aqk_full, l_aqk_masked, l_aqk_empty = link(b_aqk_full), link(b_aqk_masked), link(b_aqk_empty)
        l_akk_full, l_akk_masked, l_akk_empty = link(b_akk_full), link(b_akk_masked), link(b_akk_empty)
        l_dg0 = link(b_dg0_ready)
        LMB = {nm: link(MBG[nm]) for nm in mbg_names}
        LTC = {nm: link(TCG[nm]) for nm in tcg_names}
        # The 384-thread barrier after every stream: what a stream leaves goes to the next unit through it.
        l_bar5 = mk.link(mk.contracts.NamedBarrier, count=384, rendezvous=True)
        BAR5 = (5,)
        # The single-writer progress flags: (epoch << 32) + chunks published, one storer per stream.
        l_flags = mk.link(mk.contracts.Counter, flags, publication="ge")
        l_bar6 = mk.link(mk.contracts.NamedBarrier, count=256, rendezvous=True)
        # The extended item: the stable-cache barrier and the intra-free barrier (mbarriers), and the compute warps'
        # barrier 1 where the residual corrections join the H stage's read shares.
        l_intra_free, l_stable = link(b_intra_free), link(b_stable_full)
        # The residual corrections run (the source's uniform predicate).
        rsd = range_safe & diagonal_needed

        # Views of the flat tensors the permissions name (no instruction).
        n_tok = q.shape[0] // HQK
        q_v = txl.decl_tensor((n_tok, HQ, D), "bfloat16", data=q.data)
        k_v = txl.decl_tensor((n_tok, HQ, D), "bfloat16", data=k.data)
        v_v = txl.decl_tensor((n_tok, HV, D), "bfloat16", data=v.data)
        do_v = txl.decl_tensor((n_tok, HV, D), "bfloat16", data=do.data)
        g_v = txl.decl_tensor((n_tok, HV, D), "float32", data=g.data)
        eg_v = txl.decl_tensor((n_tok, HV, D), "bfloat16", data=egcache.data)
        beta_v = txl.decl_tensor((n_tok, HV), "bfloat16", data=beta.data)
        aqk_v = txl.decl_tensor((n_tok, HV, CHUNK), "bfloat16", data=aqk.data)
        akk_v = txl.decl_tensor((n_tok, HV, CHUNK), "bfloat16", data=akk.data)
        hsnap_v = txl.decl_tensor((hsnap.shape[0] // (HV * D * D), HV, D, D), "bfloat16", data=hsnap.data)
        dhsnap_v = txl.decl_tensor((dhsnap.shape[0] // (HV * D * D), HV, D, D), "bfloat16", data=dhsnap.data)
        h0_v = txl.decl_tensor((num_chains, D, D), "float32", data=h0.data)
        dht_v = txl.decl_tensor((num_chains, D, D), "float32", data=dht.data)
        dh0_v = txl.decl_tensor((num_chains, D, D), "float32", data=dh0.data)
        dq_v = txl.decl_tensor((n_tok, HQ, D), "float32", data=dq.data)
        dk_v = txl.decl_tensor((n_tok, HQ, D), "float32", data=dk.data)
        dv_v = txl.decl_tensor((n_tok, HV, D), "bfloat16", data=dv.data)
        db_v = txl.decl_tensor((n_tok, HV), "float32", data=db.data)
        dg_v = txl.decl_tensor((n_tok, HV, D), "float32", data=dg.data)

        def keep_hi(keep, lo, hi):
            return hi if keep is True else txl.if_then_else(keep, hi, lo)

        def tt(lo, hi, access=W, keep=True):
            """TT stages [lo, hi); empty where `keep` is false (marker-only)."""
            return access(TT.buf[lo : keep_hi(keep, lo, hi)])

        def tmem(lo, hi, access=W, keep=True):
            """Tensor Memory columns [lo, hi) of all 128 lanes; empty where `keep` is false."""
            return access((s_tmem, 0, 128, lo, keep_hi(keep, lo, hi)))

        def tok_rows(view, t0, nrows, head, keep=True):
            """Rows [t0, t0 + nrows) of one head of a token-major view, clipped to the tensor (marker-only)."""
            lo = txl.cast(t0, "int64")
            hi = txl.min(lo + txl.cast(nrows, "int64"), txl.cast(n_tok, "int64"))
            return view[lo : keep_hi(keep, lo, hi), head]

        def warp_tmem(lo, width):
            """This compute warp's lanes and its warpgroup's `width` columns from `lo` (each warp's own part)."""
            jw = txl.warp_id_in_role()
            c0 = lo + (jw >> 2) * width
            return W((s_tmem, (jw & 3) * 32, (jw & 3) * 32 + 32, c0, c0 + width))

        def warp_rows(stage0):
            """This compute warp's 32 rows of the [128][64] tile at stage0/stage0+1 of its warpgroup (thread x
            writes row x & 63 of stage stage0 + 2 * wg + (x >> 6))."""
            jw = txl.warp_id_in_role()
            st = stage0 + (jw >> 2) * 2 + ((jw & 3) >> 1)
            r0 = ((jw & 3) & 1) * 32
            return TT.buf[st, r0 : r0 + 32]

        # The stable pass keeps f32 per-channel scratch in retired bf16 stages: channel quad*32+lane owns, in each
        # stage, rows 4r+quad and the column pair 2*lane, which the 128-byte swizzle moves to (2*lane) ^ 8*(row & 7).
        # In a [stage, row >> 3, row & 7, column] view of TT those cells are one rectangle per row parity.
        TTv = txl.decl_tensor((27, 8, 8, 64), "bfloat16", data=TT.buf.data, scope="shared")

        def cells(quad_, lane_, lo, hi, access=W, keep=True):
            """Channel quad_*32+lane_'s f32 cells of TT stages [lo, hi); empty where `keep` is false."""
            out = ()
            for parity in (0, 1):
                row = 4 * parity + quad_
                col = (2 * lane_) ^ (row << 3)
                out += (access(TTv[lo:hi, :, row : row + 1, col : keep_hi(keep, col, col + 2)]),)
            return out

        def lid(a, b):
            """A launcher round id from a pair."""
            return a * txl.int32(65536) + b

        # The rings whose first wait passes on the initial phase: their memory comes from the launch (each unit's
        # first round takes it there), so the initial phase hands over nothing.
        for l_first in (l_kv_empty, l_g_empty, l_hs_empty, l_kv_read, l_qk_empty, l_qk_read, l_bg_free,
                        LTC["chunk_done"], l_h_free):
            mk.give(l_first, 0, at=(0,), completion="init", owns=())
        for s in range(2):
            mk.give(l_akk1_empty, s, at=(s,), completion="init", owns=())

        with txl.if_(txl.thread_id() == 0), txl.then_():
            txl.ptx.st.shared.s32(txl.address_of(s_tmem[1]), txl.int32(0))
            txl.ptx.fence.mbarrier_init.release.cluster()
        with txl.if_(txl.thread_id() < txl.int32(256)), txl.then_():
            tid_i = txl.thread_id()
            n_i = tid_i >> 4
            k_i = tid_i & txl.int32(15)
            ident_i = (
                (n_i >> 3) * txl.int32(128)
                + (k_i >> 3) * txl.int32(64)
                + (n_i & txl.int32(7)) * txl.int32(8)
                + (k_i & txl.int32(7))
            )
            with mk.task("identity", tid_i):
                mk.take(launcher, tid_i, owns=W(s_ident[ident_i : ident_i + 1]))
                txl.ptx.st.shared.u16(
                    s_ident.ptr_to(
                        [
                            (n_i >> 3) * txl.int32(128)
                            + (k_i >> 3) * txl.int32(64)
                            + (n_i & txl.int32(7)) * txl.int32(8)
                            + (k_i & txl.int32(7))
                        ]
                    ),
                    txl.cast(txl.Select(n_i == k_i, txl.int32(0x3F80), txl.int32(0)), "uint16"),
                )
                txl.ptx[FENCE_ASYNC]()
                mk.give(l_ident, 0, at=(0,), owns=W(s_ident[ident_i : ident_i + 1]))
        # The source's CTA barrier publishes the identity operand to every thread (a rendezvous link).
        # Warps 8-11 arrive in an occurrence of their own (a give and its take belong to different Tile occurrences).
        with txl.if_(txl.thread_id() >= txl.int32(256)), txl.then_():
            with mk.task("identity_join_arrive", 0):
                mk.give(l_ident, 0, at=(0,), owns=())
        with mk.task("identity_join", 0):
            mk.take(l_ident, 0, at=(0,), owns=(R(s_ident[0:256]),) + ((R(retry_word),) if item_only else ()))
            mk.give(launcher, 0, owns=R(s_ident[0:256]))
            if item_only:
                mk.give(l_prologue, 0, at=(0,), owns=R(retry_word))
        with txl.if_(txl.warp_id() == 8), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                txl.address_of(s_tmem[0]), txl.uint32(TMEM_COLS)
            )
        with txl.if_((txl.warp_id() == 0) & (num_seqs <= txl.int32(MAXSEQ))), txl.then_():
            lane0 = txl.lane_id()
            with txl.serial((num_seqs + txl.int32(31)) >> 5) as blk:
                i = blk * txl.int32(32) + lane0
                with txl.if_(i < num_seqs), txl.then_():
                    st4 = txl.alloc_local([4], "int32")
                    txl.ptx["ld.global.nc.v4.s32"](
                        st4[0], st4[1], st4[2], st4[3], seq_tab.ptr_to([i * txl.int32(4)])
                    )
                    for j in range(4):
                        txl.ptx.st.shared.s32(txl.address_of(s_seq[i, j]), st4[j])
        with txl.if_(txl.thread_id() == 0), txl.then_():
            txl.ptx.st.shared.s32(txl.address_of(s_work[0]), cta)
            b_work.arrive(0)
        if item_only:
            with mk.task("prologue_join", 0):
                mk.take(l_prologue, 0, at=(0,), owns=R(retry_word))
                mk.give(l_exit, 0, at=(0,), owns=R(retry_word))
        else:
            txl.cuda.cta_sync()

        def elected():
            return txl.cuda.elect_sync() != txl.uint32(0)

        def tmem_preamble():
            tmv = txl.alloc_local([1], "int32")
            txl.ptx.ld.volatile.shared.s32(tmv[0], txl.address_of(s_tmem[0]))
            return tmv

        def pack_bf16x2(dst, lo, hi):
            txl.ptx.cvt.rn.bf16x2.f32(dst, hi, lo)

        def make_phaser():
            """Sequential IKET ranges for one role: phase(name) ends the current range and starts the next."""
            tok = txl.alloc_local([1], "uint32")
            txl.assign(tok[0], txl.cuda.iket.sentinel_token("idle"))

            def phase(name):
                txl.cuda.iket.range_end(tok[0])
                txl.assign(tok[0], txl.cuda.iket.range_start(name))

            def phase_end():
                txl.cuda.iket.range_end(tok[0])
                txl.assign(tok[0], txl.cuda.iket.sentinel_token("idle"))

            return phase, phase_end

        def bf16_bits_to_f32(u16val):
            return txl.reinterpret(txl.cast(u16val, "uint32") << txl.uint32(16), ty="float32")

        def lo(w):
            return txl.reinterpret(w << txl.uint32(16), ty="float32")

        def hi(w):
            return txl.reinterpret(w & txl.uint32(0xFFFF0000), ty="float32")

        def seq_info(seq):
            """(bos, seq_len, nch) of a sequence from the SMEM table, or from cu_seqlens when it does not fit."""
            bos = txl.local_scalar("int64", init=txl.int64(0))
            seq_len = txl.local_scalar("int32", init=txl.int32(0))
            with txl.if_(num_seqs <= txl.int32(MAXSEQ)):
                with txl.then_():
                    b32 = txl.local_scalar("int32")
                    txl.ptx.ld.shared.s32(b32, txl.address_of(s_seq[seq, 0]))
                    txl.assign(bos, txl.cast(b32, "int64"))
                    txl.ptx.ld.shared.s32(seq_len, txl.address_of(s_seq[seq, 1]))
                with txl.else_():
                    cs = txl.alloc_local([2], "int64")
                    txl.ptx.ld.global_.s64(cs[0], cu_seqlens.ptr_to([seq]))
                    txl.ptx.ld.global_.s64(cs[1], cu_seqlens.ptr_to([seq + txl.int32(1)]))
                    txl.assign(bos, cs[0])
                    txl.assign(seq_len, txl.cast(cs[1] - cs[0], "int32"))
            nch = txl.local_scalar("int32", init=(seq_len + txl.int32(CHUNK - 1)) >> 6)
            return bos, seq_len, nch

        def stream_coords(s):
            """Stream rank s -> (is_fwd, seq, hv, hq, bos, seq_len, nch) from the host-built stream table."""
            sv = txl.local_scalar("int32")
            txl.ptx.ld.global_.nc.s32(sv, stream_tab.ptr_to([s]))
            is_fwd = txl.local_scalar("int32", init=sv >> txl.int32(30))
            seq = txl.local_scalar("int32", init=(sv >> txl.int32(15)) & txl.int32(0x7FFF))
            hv = txl.local_scalar("int32", init=sv & txl.int32(0x7FFF))
            hq = txl.local_scalar("int32", init=hv // txl.int32(G))
            bos, seq_len, nch = seq_info(seq)
            return is_fwd, seq, hv, hq, bos, seq_len, nch

        def chunk_base(seq):
            cb = txl.local_scalar("int32", init=txl.int32(0))
            with txl.if_(num_seqs <= txl.int32(MAXSEQ)):
                with txl.then_():
                    txl.ptx.ld.shared.s32(cb, txl.address_of(s_seq[seq, 3]))
                with txl.else_():
                    with txl.serial(seq) as i:
                        cs = txl.alloc_local([2], "int64")
                        txl.ptx.ld.global_.s64(cs[0], cu_seqlens.ptr_to([i]))
                        txl.ptx.ld.global_.s64(cs[1], cu_seqlens.ptr_to([i + 1]))
                        txl.assign(
                            cb,
                            cb + ((txl.cast(cs[1] - cs[0], "int32") + txl.int32(CHUNK - 1)) >> 6),
                        )
            return cb

        def chunk_rows(seq_len, n):
            return txl.min(txl.int32(CHUNK), seq_len - n * txl.int32(CHUNK))

        def load_beta_lanes(dst_ptr_fn, bos, hv, n, rows):
            """Loader warp: every lane fetches beta for tokens lane and lane+32 of the chunk."""
            lane = txl.lane_id()
            for j in range(2):
                t = lane + txl.int32(32 * j)
                tokc = bos + txl.cast(
                    n * txl.int32(CHUNK) + txl.min(t, rows - txl.int32(1)), "int64"
                )
                u = txl.local_scalar("uint16")
                txl.ptx.ld.global_.nc.u16(
                    u, beta.ptr_to([tokc * txl.int64(HV) + txl.cast(hv, "int64")])
                )
                val = txl.Select(t < rows, bf16_bits_to_f32(u), txl.float32(0.0))
                txl.ptx.st.shared.f32(dst_ptr_fn(t), val)

        def seq_len_of(sq):
            cs = txl.alloc_local([2], "int64")
            txl.ptx.ld.global_.s64(cs[0], cu_seqlens.ptr_to([sq]))
            txl.ptx.ld.global_.s64(cs[1], cu_seqlens.ptr_to([sq + 1]))
            return cs[0], txl.cast(cs[1] - cs[0], "int32")

        def item_coords(item):
            """Item index -> (c, hq, seq, n, bos, rows, nch).

            (seq, n) comes from the host-built table, which orders chunks by their predicted
            recurrence readiness (both streams of the sequence have published the chunk); the
            qk-head index is the fastest-varying component.  An item-only retry first maps its
            compact queue rank back to the native launch's global item index.
            """
            item_index = txl.local_scalar("int32", init=item)
            if item_only:
                txl.ptx.ld.global_.s32(
                    item_index, range_flags.ptr_to([range_entries + txl.int32(1) + item])
                )
            pos = txl.local_scalar("int32", init=item_index // txl.int32(HQ))
            hq = txl.local_scalar("int32", init=item_index - pos * txl.int32(HQ))
            iv = txl.local_scalar("int32")
            txl.ptx.ld.global_.nc.s32(iv, item_tab.ptr_to([pos]))
            seq = txl.local_scalar("int32", init=iv >> txl.int32(16))
            n = txl.local_scalar("int32", init=iv & txl.int32(0xFFFF))
            bos, seq_len, nch = seq_info(seq)
            cb = chunk_base(seq)
            c = txl.local_scalar("int32", init=cb + n)
            rows = txl.local_scalar(
                "int32", init=txl.min(txl.int32(CHUNK), seq_len - n * txl.int32(CHUNK))
            )
            return c, hq, seq, n, bos, rows, nch

        def load_beta_lanes_g(bos, hv, n, rows, slot):
            lane = txl.lane_id()
            for j in range(2):
                t = lane + txl.int32(32 * j)
                tokc = bos + txl.cast(
                    n * txl.int32(CHUNK) + txl.min(t, rows - txl.int32(1)), "int64"
                )
                u = txl.local_scalar("uint16")
                txl.ptx.ld.global_.nc.u16(
                    u, beta.ptr_to([tokc * txl.int64(HV) + txl.cast(hv, "int64")])
                )
                val = txl.Select(
                    t < rows,
                    txl.reinterpret(txl.cast(u, "uint32") << txl.uint32(16), ty="float32"),
                    txl.float32(0.0),
                )
                txl.ptx.st.shared.f32(txl.address_of(s_beta[slot, t]), val)

        def work_free(slot):
            """Repair (records/kda_backward_packed/plan.md): the warp's reads of the slot's word, then lane 0 frees the slot."""
            txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))
            with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                b_work_free.arrive(slot)

        def work_free_wait(j):
            """Repair (records/kda_backward_packed/plan.md): the loader waits until the slot's previous word was read."""
            b_work_free.wait(j % txl.int32(ITEM_RING), ((j // txl.int32(ITEM_RING)) & txl.int32(1)) ^ txl.int32(1))

        def work_wait(j, free=False):
            """The j-th work unit of this CTA (published by the loader); >= total_work means done. ``free``: the
            warp frees the slot (the MMA warp, warps 10-11)."""
            slot = j % txl.int32(ITEM_RING)
            b_work.wait(slot, (j // txl.int32(ITEM_RING)) & txl.int32(1))
            v_ = txl.local_scalar("int32")
            txl.ptx.ld.shared.s32(v_, txl.address_of(s_work[slot]))
            if free is True:
                work_free(slot)
            elif free is not False:
                with txl.if_(free), txl.then_():
                    work_free(slot)
            return v_

        def claim_publish(j):
            """Loader: claim work unit j for the CTA and publish it in the ring."""
            slot = j % txl.int32(ITEM_RING)
            with txl.if_(elected()), txl.then_():
                nxt = txl.local_scalar("int32")
                txl.ptx["atom.acq_rel.gpu.global.add.s32"](
                    nxt, stream_counter.ptr_to([0]), txl.int32(1)
                )
                work_free_wait(j)
                txl.ptx.st.shared.s32(txl.address_of(s_work[slot]), nxt + num_ctas)
                b_work.arrive(slot)

        kk_ = txl.local_scalar("int32", init=txl.int32(0))
        cur = txl.local_scalar("int32", init=work_wait(kk_, free=txl.warp_id() >= txl.int32(9)))

        def g_masker(MROW, name):
            cyc = txl.local_scalar("int32", init=txl.int32(0))
            lane = txl.lane_id()
            rowc = txl.local_scalar("int32", init=MROW * txl.int32(32) + lane)
            item = txl.local_scalar("int32", init=cur - num_streams)
            with txl.while_(cur < total_work):
                txl.assign(item, cur - num_streams)
                c, hq, seq, n, bos, rows, nch_i = item_coords(item)
                # This warp's half of the rows of the Aqk / Akk stages (rows 32 * MROW + lane).
                mrows = lambda st: W(TT.buf[st, MROW * txl.int32(32) : MROW * txl.int32(32) + txl.int32(32)])
                with mk.task(name, item):
                    with txl.serial(G) as gi:
                        par = cyc & txl.int32(1)
                        mk.take(l_aqk_full, 0, at=(0, par), owns=mrows(S_AQK))
                        diag = txl.alloc_local([4], "uint32")
                        dmat = lane >> txl.int32(3)
                        dblk = MROW * txl.int32(4) + dmat
                        dptr = TT[S_AQK].ptr_to(
                            dblk * txl.int32(8) + (lane & txl.int32(7)), dblk * txl.int32(8)
                        )
                        txl.ptx["ldmatrix.sync.aligned.m8n8.x4.shared.b16"](
                            diag[0], diag[1], diag[2], diag[3], dptr
                        )
                        drow = lane >> txl.int32(2)
                        dcol = (lane & txl.int32(3)) * txl.int32(2)
                        dmask = txl.Select(
                            dcol > drow,
                            txl.uint32(0),
                            txl.Select(dcol == drow, txl.uint32(0x0000FFFF), txl.uint32(0xFFFFFFFF)),
                        )
                        for e in range(4):
                            blk_row = (MROW * txl.int32(4) + txl.int32(e)) * txl.int32(8) + drow
                            txl.assign(
                                diag[e], txl.Select(blk_row < rows, diag[e] & dmask, txl.uint32(0))
                            )
                        txl.ptx["stmatrix.sync.aligned.m8n8.x4.shared.b16"](
                            dptr, diag[0], diag[1], diag[2], diag[3]
                        )
                        for u in range(1, 8):
                            with txl.if_(txl.int32(8 * u) > rowc), txl.then_():
                                txl.ptx["st.shared.v4.b32"](
                                    TT[S_AQK].ptr_to(rowc, 8 * u),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                )
                        with txl.if_(rowc >= rows), txl.then_():
                            for u in range(8):
                                txl.ptx["st.shared.v4.b32"](
                                    TT[S_AQK].ptr_to(rowc, 8 * u),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                )
                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_aqk_masked, 0, at=(0,), owns=mrows(S_AQK))

                        mk.take(l_akk_full, par, at=(par, (cyc >> 1) & txl.int32(1)), owns=mrows(S_AKK + par))
                        with txl.if_(rowc >= rows), txl.then_():
                            for u in range(8):
                                txl.ptx["st.shared.v4.b32"](
                                    TT[S_AKK + par].ptr_to(rowc, 8 * u),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                )
                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_akk_masked, par, at=(par,), owns=mrows(S_AKK + par))
                        txl.assign(cyc, cyc + txl.int32(1))
                txl.assign(kk_, kk_ + txl.int32(1))
                txl.assign(cur, work_wait(kk_, free=True))

        with cg:
            tm = tmem_preamble()
            wr = txl.warp_id_in_role()
            lane = txl.lane_id()
            wg = txl.local_scalar("int32", init=wr >> 2)
            quad = txl.local_scalar("int32", init=wr & 3)
            x = txl.local_scalar("int32", init=quad * 32 + lane)
            row0 = txl.local_scalar("int32", init=wg * 32)
            x64 = txl.cast(x, "int64")
            xs = txl.local_scalar("int32", init=x >> 6)
            xr = txl.local_scalar("int32", init=x & 63)
            xg = txl.local_scalar("int32", init=x >> 5)
            xgc = txl.local_scalar("int32", init=(x & 31) * 2)

            def tmem_at(col):
                return txl.cast(tm[0] + col + (quad << 21), "uint32")

            def bar_all():
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(256))

            st_te = txl.PipelineState(2, phase=0)
            st_hs = txl.PipelineState(1, phase=1)
            st_g = txl.PipelineState(1, phase=0)
            st_w = txl.PipelineState(2, phase=0)
            st_vn = txl.PipelineState(1, phase=0)
            fkv = txl.local_scalar("int32", init=txl.int32(0))
            bqk = txl.local_scalar("int32", init=txl.int32(0))
            st_bg = txl.PipelineState(1, phase=0)
            bcyc = txl.local_scalar("int32", init=txl.int32(0))

            gv = txl.alloc_local([32], "float32")
            kk = txl.alloc_local([32], "float32")
            vv = txl.alloc_local([32], "float32")
            bb = txl.alloc_local([32], "float32")
            acc = txl.alloc_local([64], "float32")
            wds = txl.alloc_local([32], "uint32")
            gn = txl.local_scalar("float32")
            egn = txl.local_scalar("float32")
            eg = txl.local_scalar("float32")
            egng = txl.local_scalar("float32")
            bu = txl.local_scalar("uint16")
            ku = txl.local_scalar("uint16")
            vu = txl.local_scalar("uint16")
            qu = txl.local_scalar("uint16")
            phase, phase_end = make_phaser()

            def fwd_body(seq, hv, hq, bos, seq_len, nch):
                """Forward state recurrence, software-pipelined: while the tensor core runs chunk n's
                Vn / state-update MMAs, the compute warps prepare chunk n+1's tiles (from K/V transposed
                into TMEM by the MMA warp) and read chunk n+2's gate."""
                hv64 = txl.cast(hv, "int64")
                gcol = txl.local_scalar("int64", init=hv64 * txl.int64(D) + x64)
                gn_c = txl.local_scalar("float32", init=txl.float32(0.0))
                gn_1 = txl.local_scalar("float32", init=txl.float32(0.0))
                gn_2 = txl.local_scalar("float32", init=txl.float32(0.0))
                bpair = txl.alloc_local([2], "float32")
                chain = seq * txl.int32(HV) + hv

                def egc_rows(m):
                    """The decay-cache rows chunk m writes (marker-only)."""
                    return W(tok_rows(eg_v, bos + txl.cast(m * txl.int32(CHUNK), "int64"), chunk_rows(seq_len, m), hv))

                def f_g(m, gn_dst):
                    """g of chunk m (32 rows of this channel) into gv; its last valid row into gn_dst."""
                    rows = chunk_rows(seq_len, m)
                    phase("fw-g")
                    # The first round also brings the stages the stream's compute warps write first.
                    mk.take(l_g_full, 0, at=(0, st_g.phase),
                            owns=(tt(F_G, F_G + 4), W(s_beta1[m & txl.int32(1), 0:CHUNK]),
                                  tt(F_HS, F_HS + 4, keep=m == txl.int32(0)), tt(F_KG, F_VB + 4, keep=m == txl.int32(0))))
                    phase("f-g")
                    gst = txl.local_scalar("int32", init=F_G + xg)
                    for i in range(32):
                        txl.ptx.ld.shared.f32(gv[i], TT[gst].ptr_to(row0 + i, xgc))
                    txl.ptx.ld.shared.f32(gn_dst, TT[gst].ptr_to(rows - txl.int32(1), xgc))
                    txl.ptx[FENCE_ASYNC]()
                    # The gate stage, and chunk m - 1's beta slot (read by its tiles), go to the loader's next chunk;
                    # the stream's last gate round leaves them at the stream barrier.
                    more = m + txl.int32(1) < nch
                    prev = m >= txl.int32(1)
                    pslot = (m + txl.int32(1)) & txl.int32(1)
                    mk.give(l_g_empty, 0, at=(0,),
                            owns=(tt(F_G, F_G + 4, keep=more), W(s_beta1[pslot, 0 : keep_hi(more & prev, 0, CHUNK)])))
                    mk.give(l_bar5, kk_, at=BAR5,
                            owns=(tt(F_G, F_G + 4, keep=txl.Not(more)),
                                  W(s_beta1[pslot, 0 : keep_hi(txl.Not(more) & prev, 0, CHUNK)])))
                    st_g.advance()

                def tiles_set(p):
                    return (tt(F_KG + 2 * p, F_KG + 2 * p + 2), tt(F_KBG + 2 * p, F_KBG + 2 * p + 2),
                            tt(F_VB + 2 * p, F_VB + 2 * p + 2))

                def f_tiles(m, gn_m, u_lo, u_hi):
                    """K/V of chunk m from their TMEM transposes (first half only), then token blocks
                    [u_lo, u_hi) of its kg / kbg / vb tiles into set m & 1 (the last half publishes)."""
                    rows = txl.local_scalar("int32", init=chunk_rows(seq_len, m))
                    tok0 = txl.local_scalar(
                        "int64", init=bos + txl.cast(m * txl.int32(CHUNK), "int64")
                    )
                    sset = txl.local_scalar("int32", init=m & txl.int32(1))
                    if u_lo == 0:
                        # The decay-cache rows this chunk writes, from the launch.
                        mk.take(launcher, kk_, owns=egc_rows(m))
                        phase("fw-kv")
                        kv_last = m == nch - txl.int32(1)
                        mk.take(l_kvT_done, 0, at=(0, fkv & txl.int32(1)),
                                owns=(tmem(TM_KT, TM_VT + 64), tt(F_KV, F_KV + 4, keep=kv_last)))
                        txl.ptx[TC_FENCE_AFTER]()
                        phase("f-kv")
                        txl.ptx[TC_LD32](*(kk[i] for i in range(32)), tmem_at(TM_KT + wg * 32))
                        txl.ptx[TC_LD32](*(vv[i] for i in range(32)), tmem_at(TM_VT + wg * 32))
                        txl.ptx[WAIT_LD]()
                        txl.ptx[TC_FENCE_BEFORE]()
                        # The stream's last transposes: the K/V stage (its reader's completion came with the
                        # commit) and the transpose columns go to the stream barrier.
                        mk.give(l_kv_read, 0, at=(0,), owns=tmem(TM_KT, TM_VT + 64, keep=txl.Not(kv_last)))
                        mk.give(l_bar5, kk_, at=BAR5,
                                owns=(tmem(TM_KT, TM_VT + 64, keep=kv_last), tt(F_KV, F_KV + 4, keep=kv_last)))
                        txl.assign(fkv, fkv + txl.int32(1))
                    phase("f-tiles")
                    kg_t = txl.local_scalar("int32", init=F_KG + sset * txl.int32(2) + xs)
                    kbg_t = txl.local_scalar("int32", init=F_KBG + sset * txl.int32(2) + xs)
                    vb_t = txl.local_scalar("int32", init=F_VB + sset * txl.int32(2) + xs)
                    for u in range(u_lo, u_hi):
                        wkg = txl.alloc_local([4], "uint32")
                        wkbg = txl.alloc_local([4], "uint32")
                        wvb = txl.alloc_local([4], "uint32")
                        for p in range(4):
                            i = 8 * u + 2 * p
                            valid0 = row0 + txl.int32(i) < rows
                            valid1 = row0 + txl.int32(i + 1) < rows
                            m0 = txl.Select(valid0, txl.float32(1.0), txl.float32(0.0))
                            m1 = txl.Select(valid1, txl.float32(1.0), txl.float32(0.0))
                            eg0 = txl.local_scalar("float32")
                            eg1 = txl.local_scalar("float32")
                            en0 = txl.local_scalar("float32")
                            en1 = txl.local_scalar("float32")
                            txl.ptx.ex2.approx.ftz.f32(eg0, gv[i])
                            txl.ptx.ex2.approx.ftz.f32(eg1, gv[i + 1])
                            txl.ptx.ex2.approx.ftz.f32(en0, gn_m - gv[i])
                            txl.ptx.ex2.approx.ftz.f32(en1, gn_m - gv[i + 1])
                            bu0 = txl.local_scalar("uint16")
                            bu1 = txl.local_scalar("uint16")
                            txl.ptx.cvt.rn.bf16.f32(bu0, eg0)
                            txl.ptx.cvt.rn.bf16.f32(bu1, eg1)
                            egidx0 = (tok0 + txl.cast(row0 + txl.int32(i), "int64")) * HVK64 + gcol
                            egidx1 = (
                                tok0 + txl.cast(row0 + txl.int32(i + 1), "int64")
                            ) * HVK64 + gcol
                            with txl.if_(valid0), txl.then_():
                                txl.ptx["st.global.L1::no_allocate.b16"](
                                    egcache.ptr_to([egidx0]), bu0
                                )
                            with txl.if_(valid1), txl.then_():
                                txl.ptx["st.global.L1::no_allocate.b16"](
                                    egcache.ptr_to([egidx1]), bu1
                                )
                            txl.ptx["ld.shared.v2.f32"](
                                bpair[0], bpair[1], txl.address_of(s_beta1[sset, row0 + i])
                            )
                            pair0 = txl.local_scalar("uint64")
                            pair1 = txl.local_scalar("uint64")
                            pair2 = txl.local_scalar("uint64")
                            txl.ptx["mul.rn.f32x2"](
                                pair0,
                                txl.cuda.make_float2(kk[i], kk[i + 1]),
                                txl.cuda.make_float2(en0, en1),
                            )
                            txl.ptx["mul.rn.f32x2"](pair0, pair0, txl.cuda.make_float2(m0, m1))
                            txl.ptx["mul.rn.f32x2"](
                                pair1,
                                txl.cuda.make_float2(kk[i], kk[i + 1]),
                                txl.cuda.make_float2(bpair[0], bpair[1]),
                            )
                            txl.ptx["mul.rn.f32x2"](pair1, pair1, txl.cuda.make_float2(eg0, eg1))
                            txl.ptx["mul.rn.f32x2"](
                                pair2,
                                txl.cuda.make_float2(vv[i], vv[i + 1]),
                                txl.cuda.make_float2(bpair[0], bpair[1]),
                            )
                            pack_bf16x2(wkg[p], txl.cuda.float2_x(pair0), txl.cuda.float2_y(pair0))
                            pack_bf16x2(wkbg[p], txl.cuda.float2_x(pair1), txl.cuda.float2_y(pair1))
                            pack_bf16x2(wvb[p], txl.cuda.float2_x(pair2), txl.cuda.float2_y(pair2))
                        col = row0 + 8 * u
                        txl.ptx["st.shared.v4.b32"](
                            TT[kg_t].ptr_to(xr, col), wkg[0], wkg[1], wkg[2], wkg[3]
                        )
                        txl.ptx["st.shared.v4.b32"](
                            TT[kbg_t].ptr_to(xr, col), wkbg[0], wkbg[1], wkbg[2], wkbg[3]
                        )
                        txl.ptx["st.shared.v4.b32"](
                            TT[vb_t].ptr_to(xr, col), wvb[0], wvb[1], wvb[2], wvb[3]
                        )
                    if u_hi == 4:
                        txl.ptx[FENCE_ASYNC]()

                        txl.ptx["fence.proxy.async.global"]()
                        # Repair (defect of the original): arrive on the stage the MMA warp waits on, the CTA's
                        # running forward chunk count (st_te is that count up to chunk m - 1 here), not on m & 1:
                        # after a stream with an odd chunk count the next stream's waits and arrivals disagree.
                        full_stage = st_te.stage ^ txl.min(m, txl.int32(1))
                        mk.give(l_tiles_full, full_stage, at=(full_stage,), owns=tiles_set(sset))

                # The stream's Task is entered around each chunk's parts, so that the compute warps' arrival on
                # p_hs.empty runs in a Task of its own (c_hs_arrive); the stream keeps its holds across.
                with mk.task("c_fwd", kk_):
                    # The stream's entry permissions: this warp's state columns, the chain's h0.
                    mk.take(launcher, kk_, owns=(warp_tmem(TM_H, 64), R(h0_v[chain])))
                    f_g(txl.int32(0), gn_c)
                    f_tiles(txl.int32(0), gn_c, 0, 4)
                    with txl.if_(nch > txl.int32(1)), txl.then_():
                        f_g(txl.int32(1), gn_1)
                with txl.serial(nch) as n:
                    with mk.task("c_fwd", kk_):
                        sn = txl.local_scalar("int32", init=n & txl.int32(1))
                        txl.ptx.ex2.approx.ftz.f32(egn, gn_c)
                        phase("fw-hupd")

                        with txl.if_(n > txl.int32(0)), txl.then_():
                            # Chunk n - 1's update: its tile set and the state; one of the stream's last two Akk
                            # stages, whose reader that commit completed, goes to the stream barrier.
                            akk_tail = n + txl.int32(1) >= nch
                            mk.take(l_tiles_empty, st_te.stage, at=(st_te.stage, st_te.phase),
                                    owns=tiles_set((n - txl.int32(1)) & txl.int32(1)) + (tmem(TM_H, TM_H + 128),
                                          tt(F_AKK + st_te.stage, F_AKK + st_te.stage + 1, keep=akk_tail)))
                            mk.give(l_bar5, kk_, at=BAR5,
                                    owns=tt(F_AKK + st_te.stage, F_AKK + st_te.stage + 1, keep=akk_tail))
                            st_te.advance()
                        txl.ptx[TC_FENCE_AFTER]()
                        txl.ptx[FENCE_ASYNC]()
                        phase("fw-hs")
                        mk.take(l_hs_empty, st_hs.stage, at=(st_hs.stage, st_hs.phase),
                                owns=tt(F_HS, F_HS + 4, keep=n > txl.int32(0)))
                        txl.ptx[TC_FENCE_AFTER]()
                        phase("f-hdecay")
                        hc0 = wg * 64
                        hsst = txl.local_scalar("int32", init=F_HS + wg * txl.int32(2) + xs)
                        with txl.if_(n == txl.int32(0)):
                            with txl.then_():
                                h0base = (
                                    (txl.cast(seq, "int64") * txl.int64(HV) + hv64) * txl.int64(D) + x64
                                ) * txl.int64(D) + txl.cast(hc0, "int64")
                                for m8 in range(8):
                                    txl.ptx[
                                        "ld.global.nc.L1::no_allocate.L2::evict_normal.L2::256B.v8.f32"
                                    ](
                                        *(acc[8 * m8 + i] for i in range(8)),
                                        h0.ptr_to([h0base + txl.int64(8 * m8)]),
                                    )
                            with txl.else_():
                                txl.ptx[TC_LD32](*(acc[i] for i in range(32)), tmem_at(TM_H + hc0))
                                txl.ptx[TC_LD32](
                                    *(acc[32 + i] for i in range(32)), tmem_at(TM_H + hc0 + 32)
                                )
                                txl.ptx[WAIT_LD]()
                        for p in range(32):
                            pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])
                        for u in range(8):
                            txl.ptx["st.shared.v4.b32"](
                                TT[hsst].ptr_to(xr, 8 * u),
                                wds[4 * u],
                                wds[4 * u + 1],
                                wds[4 * u + 2],
                                wds[4 * u + 3],
                            )
                        for p in range(32):
                            dpair = txl.local_scalar("uint64")
                            txl.ptx["mul.rn.f32x2"](
                                dpair,
                                txl.cuda.make_float2(acc[2 * p], acc[2 * p + 1]),
                                txl.cuda.make_float2(egn, egn),
                            )
                            txl.assign(acc[2 * p], txl.cuda.float2_x(dpair))
                            txl.assign(acc[2 * p + 1], txl.cuda.float2_y(dpair))
                        txl.ptx[TC_ST32](tmem_at(TM_H + hc0), *(acc[i] for i in range(32)))
                        txl.ptx[TC_ST32](tmem_at(TM_H + hc0 + 32), *(acc[32 + i] for i in range(32)))
                        txl.ptx[WAIT_ST]()
                        txl.ptx[TC_FENCE_BEFORE]()
                        txl.ptx[FENCE_ASYNC]()
                        # Each warp gives its own state columns (its launch return is per warp).
                        mk.give(l_hs_full, st_hs.stage, at=(st_hs.stage,),
                                owns=(warp_tmem(TM_H, 64), tt(F_HS, F_HS + 4), egc_rows(n)))
                        phase("fw-W")
                        w_set = (tmem(TM_W0 + sn * 64, TM_W0 + sn * 64 + 64), tt(F_KBG + 2 * sn, F_KBG + 2 * sn + 2))
                        mk.take(l_w_full, st_w.stage, at=(st_w.stage, st_w.phase), owns=w_set)
                        txl.ptx[TC_FENCE_AFTER]()
                        txl.ptx[FENCE_ASYNC]()
                        phase("f-wT")
                        txl.ptx[TC_LD32](
                            *(acc[i] for i in range(32)), tmem_at(TM_W0 + sn * 64 + wg * 32)
                        )
                        txl.ptx[WAIT_LD]()
                        for p in range(16):
                            pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])
                        wt_t = txl.local_scalar("int32", init=F_KBG + sn * txl.int32(2) + xs)
                        for u in range(4):
                            txl.ptx["st.shared.v4.b32"](
                                TT[wt_t].ptr_to(xr, row0 + 8 * u),
                                wds[4 * u],
                                wds[4 * u + 1],
                                wds[4 * u + 2],
                                wds[4 * u + 3],
                            )
                        txl.ptx[TC_FENCE_BEFORE]()
                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_w_empty, st_w.stage, at=(st_w.stage,), owns=w_set)
                        st_w.advance()
                        with txl.if_(n + txl.int32(1) < nch), txl.then_():
                            f_tiles(n + txl.int32(1), gn_1, 0, 2)
                        phase("fw-Vn")
                        u_set = (tmem(TM_U0 + sn * 64, TM_U0 + sn * 64 + 64), tt(F_VB + 2 * sn, F_VB + 2 * sn + 2))
                        mk.take(l_vn_full, 0, at=(0, st_vn.phase), owns=u_set + (tt(F_HS, F_HS + 4, R),))
                        st_vn.advance()
                        txl.ptx[TC_FENCE_AFTER]()
                        txl.ptx[FENCE_ASYNC]()
                        phase("f-vnT")
                        txl.ptx[TC_LD32](
                            *(acc[i] for i in range(32)), tmem_at(TM_U0 + sn * 64 + wg * 32)
                        )
                        txl.ptx[WAIT_LD]()
                        for p in range(16):
                            pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])
                        vn_t = txl.local_scalar("int32", init=F_VB + sn * txl.int32(2) + xs)
                        for u in range(4):
                            txl.ptx["st.shared.v4.b32"](
                                TT[vn_t].ptr_to(xr, row0 + 8 * u),
                                wds[4 * u],
                                wds[4 * u + 1],
                                wds[4 * u + 2],
                                wds[4 * u + 3],
                            )
                        txl.ptx[TC_FENCE_BEFORE]()
                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_vn_empty, 0, at=(0,), owns=u_set)
                    with txl.if_(elected()), txl.then_():
                        # The arrive for the MMA, whose Vn completion came with p_vn.full, in a Task of its own (the
                        # compute warps take this round). The compute warps keep its read share of the snapshot: the
                        # next chunk's W take collects it with the store warp's.
                        with mk.task("c_hs_arrive", kk_):
                            mk.give(l_hs_empty, st_hs.stage, at=(st_hs.stage,), owns=())
                        with mk.task("c_fwd", kk_):
                            hs_more = n + txl.int32(1) < nch
                            mk.give(l_bar5, kk_, at=BAR5, owns=tt(F_HS, F_HS + 4, R, keep=txl.Not(hs_more)))
                    with mk.task("c_fwd", kk_):
                        st_hs.advance()
                        with txl.if_(n + txl.int32(1) < nch), txl.then_():
                            f_tiles(n + txl.int32(1), gn_1, 2, 4)
                        with txl.if_(n + txl.int32(2) < nch), txl.then_():
                            f_g(n + txl.int32(2), gn_2)
                        txl.assign(gn_c, gn_1)
                        txl.assign(gn_1, gn_2)
                        phase_end()

                with mk.task("c_fwd", kk_):
                    mk.take(l_tiles_empty, st_te.stage, at=(st_te.stage, st_te.phase),
                            owns=tiles_set((nch - txl.int32(1)) & txl.int32(1)) + (tmem(TM_H, TM_H + 128),
                                  tt(F_AKK + st_te.stage, F_AKK + st_te.stage + 1)))
                    mk.give(l_bar5, kk_, at=BAR5,
                            owns=(tt(F_KG, F_VB + 4), tmem(TM_H, TM_H + 128), tt(F_AKK + st_te.stage, F_AKK + st_te.stage + 1),
                                  W(s_beta1[(nch - txl.int32(1)) & txl.int32(1), 0:CHUNK])))
                    st_te.advance()
                    txl.ptx[TC_FENCE_AFTER]()

            def bwd_body(seq, hv, hq, bos, seq_len, nch):
                """Backward state-gradient recurrence, software-pipelined: chunk n-1's operand
                preparation (q^T/k^T from TMEM transposes, T1/kbg into TMEM, T2 into shared memory)
                overlaps chunk n's dv2 and dh MMAs."""
                hv64 = txl.cast(hv, "int64")
                gn_c = txl.local_scalar("float32", init=txl.float32(0.0))
                gn_1 = txl.local_scalar("float32", init=txl.float32(0.0))
                bpair = txl.alloc_local([2], "float32")
                chain = seq * txl.int32(HV) + hv
                # The stream's entry permissions: this warp's state-gradient columns, dht and dh0 of the chain.
                mk.take(launcher, kk_, owns=(warp_tmem(TM_DH, 64), R(dht_v[chain]), W(dh0_v[chain])))

                def tmem_t1(s_):
                    return tmem(TM_T1 + s_ * 32, TM_T1 + s_ * 32 + 32)

                def tmem_kb(s_):
                    return tmem(TM_KB + s_ * 32, TM_KB + s_ * 32 + 32)

                def b_prep(m, gn_dst, slot):
                    """g of chunk m into gv (its last valid row into gn_dst), then q^T / k^T from TMEM."""
                    rows = chunk_rows(seq_len, m)
                    r = nch - txl.int32(1) - m
                    first = m == nch - txl.int32(1)
                    phase("bw-in")
                    # The first round also brings the stages the stream's compute warps write first.
                    mk.take(l_bg_full, 0, at=(0, st_bg.phase),
                            owns=(tt(B_G, B_G + 4), W(s_bbeta[slot, 0:CHUNK]), tt(B_T2, B_DV2 + 2, keep=first)))
                    phase("b-prep")
                    gst = txl.local_scalar("int32", init=B_G + xg)
                    for i in range(32):
                        txl.ptx.ld.shared.f32(gv[i], TT[gst].ptr_to(row0 + i, xgc))
                    txl.ptx.ld.shared.f32(gn_dst, TT[gst].ptr_to(rows - txl.int32(1), xgc))
                    txl.ptx[FENCE_ASYNC]()
                    # The gate stage, and the previous round's beta slot (it came back with W_done), go to the
                    # loader's next round; the stream's last gate round leaves them at the stream barrier.
                    more = r + txl.int32(1) < nch
                    prev = r >= txl.int32(1)
                    pslot = slot ^ txl.int32(1)
                    mk.give(l_bg_free, 0, at=(0,),
                            owns=(tt(B_G, B_G + 4, keep=more), W(s_bbeta[pslot, 0 : keep_hi(more & prev, 0, CHUNK)])))
                    mk.give(l_bar5, kk_, at=BAR5,
                            owns=(tt(B_G, B_G + 4, keep=txl.Not(more)),
                                  W(s_bbeta[pslot, 0 : keep_hi(txl.Not(more) & prev, 0, CHUNK)])))
                    st_bg.advance()
                    phase("bw-qk")
                    qk_last = m == txl.int32(0)
                    # The stream's first transposes bring the T1 / kbg columns; its last, the q/k stage.
                    mk.take(l_qkT_done, 0, at=(0, bqk & txl.int32(1)),
                            owns=(tmem(TM_QT, TM_KTB + 64), tmem(TM_T1, TM_KB + 64, keep=first),
                                  tt(B_QK, B_QK + 4, keep=qk_last)))
                    txl.ptx[TC_FENCE_AFTER]()
                    phase("b-qk")
                    txl.ptx[TC_LD32](*(vv[i] for i in range(32)), tmem_at(TM_QT + wg * 32))
                    txl.ptx[TC_LD32](*(kk[i] for i in range(32)), tmem_at(TM_KTB + wg * 32))
                    txl.ptx[WAIT_LD]()
                    txl.ptx[TC_FENCE_BEFORE]()
                    mk.give(l_qk_read, 0, at=(0,), owns=tmem(TM_QT, TM_KTB + 64, keep=txl.Not(qk_last)))
                    mk.give(l_bar5, kk_, at=BAR5,
                            owns=(tmem(TM_QT, TM_KTB + 64, keep=qk_last), tt(B_QK, B_QK + 4, keep=qk_last)))
                    txl.assign(bqk, bqk + txl.int32(1))

                def b_prep2(m, sset, bslot, gn):
                    """T1 (TMEM set sset), T2 (shared) and kbg (TMEM set sset) of chunk m."""
                    rows = txl.local_scalar("int32", init=chunk_rows(seq_len, m))
                    phase("b-prep2")
                    offset = txl.local_scalar(
                        "float32", init=txl.Select(_state_needs_stable(gn), gn, txl.float32(0.0))
                    )
                    w1 = txl.alloc_local([16], "uint32")
                    w3 = txl.alloc_local([16], "uint32")
                    for u in range(4):
                        w2 = txl.alloc_local([4], "uint32")
                        for p in range(4):
                            i = 8 * u + 2 * p
                            m0 = txl.Select(
                                row0 + txl.int32(i) < rows, txl.float32(1.0), txl.float32(0.0)
                            )
                            m1 = txl.Select(
                                row0 + txl.int32(i + 1) < rows, txl.float32(1.0), txl.float32(0.0)
                            )
                            eg0 = txl.local_scalar("float32")
                            eg1 = txl.local_scalar("float32")
                            en0 = txl.local_scalar("float32")
                            en1 = txl.local_scalar("float32")
                            txl.ptx.ex2.approx.ftz.f32(eg0, gv[i])
                            txl.ptx.ex2.approx.ftz.f32(eg1, gv[i + 1])
                            txl.ptx.ex2.approx.ftz.f32(en0, offset - gv[i])
                            txl.ptx.ex2.approx.ftz.f32(en1, offset - gv[i + 1])
                            txl.ptx["ld.shared.v2.f32"](
                                bpair[0], bpair[1], txl.address_of(s_bbeta[bslot, row0 + i])
                            )
                            pair0 = txl.local_scalar("uint64")
                            pair1 = txl.local_scalar("uint64")
                            pair2 = txl.local_scalar("uint64")
                            txl.ptx["mul.rn.f32x2"](
                                pair0,
                                txl.cuda.make_float2(vv[i], vv[i + 1]),
                                txl.cuda.make_float2(eg0, eg1),
                            )
                            txl.ptx["mul.rn.f32x2"](
                                pair0, pair0, txl.cuda.make_float2(scale, scale)
                            )
                            txl.ptx["mul.rn.f32x2"](pair0, pair0, txl.cuda.make_float2(m0, m1))
                            txl.ptx["mul.rn.f32x2"](
                                pair1,
                                txl.cuda.make_float2(kk[i], kk[i + 1]),
                                txl.cuda.make_float2(en0, en1),
                            )
                            txl.ptx["mul.rn.f32x2"](pair1, pair1, txl.cuda.make_float2(m0, m1))
                            txl.ptx["mul.rn.f32x2"](
                                pair2,
                                txl.cuda.make_float2(kk[i], kk[i + 1]),
                                txl.cuda.make_float2(bpair[0], bpair[1]),
                            )
                            txl.ptx["mul.rn.f32x2"](pair2, pair2, txl.cuda.make_float2(eg0, eg1))
                            pack_bf16x2(
                                w1[4 * u + p], txl.cuda.float2_x(pair0), txl.cuda.float2_y(pair0)
                            )
                            pack_bf16x2(w2[p], txl.cuda.float2_x(pair1), txl.cuda.float2_y(pair1))
                            pack_bf16x2(
                                w3[4 * u + p], txl.cuda.float2_x(pair2), txl.cuda.float2_y(pair2)
                            )
                        txl.ptx["st.shared.v4.b32"](
                            TT[B_T2 + xs].ptr_to(xr, row0 + 8 * u), w2[0], w2[1], w2[2], w2[3]
                        )
                    txl.ptx[TC_ST16](
                        tmem_at(TM_T1 + sset * 32 + wg * 16), *(w1[j] for j in range(16))
                    )
                    txl.ptx[TC_ST16](
                        tmem_at(TM_KB + sset * 32 + wg * 16), *(w3[j] for j in range(16))
                    )
                    txl.ptx[WAIT_ST]()
                    txl.ptx[TC_FENCE_BEFORE]()
                    txl.ptx[FENCE_ASYNC]()
                    # The beta slot rides to the MMA and back with W_done, for the next gate round's release.
                    mk.give(LMBS["prep_ready"], 0, at=(0,),
                            owns=(tt(B_T2, B_T2 + 2), tmem_t1(sset), tmem_kb(sset), W(s_bbeta[bslot, 0:CHUNK])))

                b_prep(nch - txl.int32(1), gn_c, bcyc & txl.int32(1))
                b_prep2(nch - txl.int32(1), bcyc & txl.int32(1), bcyc & txl.int32(1), gn_c)
                with txl.serial(nch) as rn:
                    n = nch - txl.int32(1) - rn
                    par = txl.local_scalar("int32", init=bcyc & txl.int32(1))
                    rows = txl.local_scalar("int32", init=chunk_rows(seq_len, n))
                    txl.ptx.ex2.approx.ftz.f32(egn, gn_c)
                    phase("bw-dh")
                    with txl.if_(rn > txl.int32(0)), txl.then_():
                        # The previous round's state update: the state gradient, its T1 / kbg columns, the DV2
                        # stage, and (in the stream's last two rounds) its dO slot, which the loader no longer takes.
                        do_tail = rn + txl.int32(1) >= nch
                        pdo = B_DO + (par ^ txl.int32(1)) * txl.int32(2)
                        mk.take(LTCS["dh_done"], 0, at=(0, par ^ txl.int32(1)),
                                owns=(tmem(TM_DH, TM_DH + 128), tmem_t1(par ^ txl.int32(1)), tmem_kb(par ^ txl.int32(1)),
                                      tt(B_DV2, B_DV2 + 2)))
                        with txl.if_(do_tail), txl.then_():
                            mk.take(l_do_free, par ^ txl.int32(1),
                                    at=(par ^ txl.int32(1), ((bcyc - txl.int32(1)) >> 1) & txl.int32(1)),
                                    owns=tt(pdo, pdo + 2))
                        mk.give(l_bar5, kk_, at=BAR5, owns=tt(pdo, pdo + 2, keep=do_tail))
                    txl.ptx[TC_FENCE_AFTER]()
                    txl.ptx[FENCE_ASYNC]()
                    phase("b-dhb")
                    with txl.if_(rn == txl.int32(0)):
                        with txl.then_():
                            dbase = (
                                (txl.cast(seq, "int64") * txl.int64(HV) + hv64) * txl.int64(D) + x64
                            ) * txl.int64(D) + txl.cast(wg * 64, "int64")
                            for m8 in range(8):
                                txl.ptx[
                                    "ld.global.nc.L1::no_allocate.L2::evict_normal.L2::256B.v8.f32"
                                ](
                                    *(acc[8 * m8 + i] for i in range(8)),
                                    dht.ptr_to([dbase + txl.int64(8 * m8)]),
                                )
                        with txl.else_():
                            txl.ptx[TC_LD32](*(acc[i] for i in range(32)), tmem_at(TM_DH + wg * 64))
                            txl.ptx[TC_LD32](
                                *(acc[32 + i] for i in range(32)), tmem_at(TM_DH + wg * 64 + 32)
                            )
                            txl.ptx[WAIT_LD]()
                    # Strong channels publish unscaled DH for the bounded
                    # K * exp2(g_end - g_i) contraction; mild channels retain
                    # the scaled snapshot shared with the reciprocal fast path.
                    snapshot_raw = txl.local_scalar("bool", init=_state_needs_stable(gn_c))
                    for p in range(32):
                        raw0 = txl.local_scalar("float32", init=acc[2 * p])
                        raw1 = txl.local_scalar("float32", init=acc[2 * p + 1])
                        dpair = txl.local_scalar("uint64")
                        txl.ptx["mul.rn.f32x2"](
                            dpair, txl.cuda.make_float2(raw0, raw1), txl.cuda.make_float2(egn, egn)
                        )
                        txl.assign(acc[2 * p], txl.cuda.float2_x(dpair))
                        txl.assign(acc[2 * p + 1], txl.cuda.float2_y(dpair))
                        pack_bf16x2(
                            wds[p],
                            txl.Select(snapshot_raw, raw0, acc[2 * p]),
                            txl.Select(snapshot_raw, raw1, acc[2 * p + 1]),
                        )
                    txl.ptx[TC_ST32](tmem_at(TM_DH + wg * 64), *(acc[i] for i in range(32)))
                    txl.ptx[TC_ST32](
                        tmem_at(TM_DH + wg * 64 + 32), *(acc[32 + i] for i in range(32))
                    )
                    phase("bw-stored")
                    with txl.if_(rn > txl.int32(0)), txl.then_():
                        # The storer's read share of the previous DHB; the MMA's came with dv2_done. Each warp
                        # rejoins its own rows (the rows it writes) for the new DHB.
                        mk.take(l_dhb_stored, 0, at=(0, par ^ txl.int32(1)), owns=tt(B_DHB, B_DHB + 4, R))
                        mk.give(launcher, kk_, owns=R(warp_rows(B_DHB)))
                        mk.take(launcher, kk_, owns=W(warp_rows(B_DHB)))
                    phase("b-dhb2")
                    dhst = txl.local_scalar("int32", init=B_DHB + wg * txl.int32(2) + xs)
                    for u in range(8):
                        txl.ptx["st.shared.v4.b32"](
                            TT[dhst].ptr_to(xr, 8 * u),
                            wds[4 * u],
                            wds[4 * u + 1],
                            wds[4 * u + 2],
                            wds[4 * u + 3],
                        )
                    txl.ptx[WAIT_ST]()
                    txl.ptx[TC_FENCE_BEFORE]()
                    txl.ptx[FENCE_ASYNC]()
                    # Each warp gives its own DHB rows and state-gradient columns (their launch returns are per warp).
                    mk.give(LMBS["dhb_ready"], 0, at=(0,), owns=(W(warp_rows(B_DHB)), warp_tmem(TM_DH, 64)))
                    phase("bw-W")
                    last_round = rn + txl.int32(1) >= nch
                    mk.take(LTCS["W_done"], 0, at=(0, par),
                            owns=(tmem(TM_BW, TM_BW + 64), tmem_kb(par), W(s_bbeta[par, 0:CHUNK]),
                                  tt(B_AKK, B_AKK + 1, keep=last_round)))
                    mk.give(l_bar5, kk_, at=BAR5, owns=tt(B_AKK, B_AKK + 1, keep=last_round))
                    txl.ptx[TC_FENCE_AFTER]()
                    phase("b-wT")
                    txl.ptx[TC_LD32](*(acc[i] for i in range(32)), tmem_at(TM_BW + wg * 32))
                    txl.ptx[WAIT_LD]()
                    for p in range(16):
                        pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])

                    txl.ptx[TC_ST16](
                        tmem_at(TM_KB + par * 32 + wg * 16), *(wds[j] for j in range(16))
                    )
                    txl.ptx[WAIT_ST]()
                    txl.ptx[TC_FENCE_BEFORE]()
                    mk.give(LMBS["wT_ready"], 0, at=(0,), owns=(tmem(TM_BW, TM_BW + 64), tmem_kb(par)))
                    with txl.if_(rn + txl.int32(1) < nch), txl.then_():
                        b_prep(n - txl.int32(1), gn_1, par ^ txl.int32(1))
                    # This round's beta slot when no later gate round releases it.
                    mk.give(l_bar5, kk_, at=BAR5, owns=W(s_bbeta[par, 0 : keep_hi(last_round, 0, CHUNK)]))
                    phase("bw-dv2")
                    mk.take(LTCS["dv2_done"], 0, at=(0, par),
                            owns=(tmem(TM_DV2, TM_DV2 + 64), tt(B_T2, B_T2 + 2), tt(B_DHB, B_DHB + 4, R),
                                  tt(B_AQK, B_AQK + 1, keep=last_round)))
                    mk.give(l_bar5, kk_, at=BAR5, owns=tt(B_AQK, B_AQK + 1, keep=last_round))
                    # The MMA's read share of DHB goes back per warp, for the next round's rejoin.
                    mk.give(launcher, kk_, owns=R(warp_rows(B_DHB)))
                    txl.ptx[TC_FENCE_AFTER]()
                    txl.ptx[FENCE_ASYNC]()
                    phase("b-dv2T")
                    txl.ptx[TC_LD32](*(acc[i] for i in range(32)), tmem_at(TM_DV2 + wg * 32))
                    txl.ptx[WAIT_LD]()
                    for p in range(16):
                        i = 2 * p
                        m0 = txl.Select(row0 + txl.int32(i) < rows, acc[i], txl.float32(0.0))
                        m1 = txl.Select(
                            row0 + txl.int32(i + 1) < rows, acc[i + 1], txl.float32(0.0)
                        )
                        pack_bf16x2(wds[p], m0, m1)
                    for u in range(4):
                        txl.ptx["st.shared.v4.b32"](
                            TT[B_DV2 + xs].ptr_to(xr, row0 + 8 * u),
                            wds[4 * u],
                            wds[4 * u + 1],
                            wds[4 * u + 2],
                            wds[4 * u + 3],
                        )
                    txl.ptx[TC_FENCE_BEFORE]()
                    txl.ptx[FENCE_ASYNC]()
                    mk.give(LMBS["dv2T_ready"], 0, at=(0,), owns=(tmem(TM_DV2, TM_DV2 + 64), tt(B_DV2, B_DV2 + 2)))
                    with txl.if_(rn + txl.int32(1) < nch), txl.then_():
                        b_prep2(n - txl.int32(1), par ^ txl.int32(1), par ^ txl.int32(1), gn_1)
                    txl.assign(gn_c, gn_1)
                    phase_end()
                    txl.assign(bcyc, bcyc + txl.int32(1))
                lpar = (bcyc & txl.int32(1)) ^ txl.int32(1)
                ldo = B_DO + lpar * txl.int32(2)
                mk.take(LTCS["dh_done"], 0, at=(0, (bcyc & txl.int32(1)) ^ txl.int32(1)),
                        owns=(tmem(TM_DH, TM_DH + 128), tmem_t1(lpar), tmem_kb(lpar), tt(B_DV2, B_DV2 + 2)))
                mk.take(l_do_free, lpar, at=(lpar, ((bcyc - txl.int32(1)) >> 1) & txl.int32(1)), owns=tt(ldo, ldo + 2))
                txl.ptx[TC_FENCE_AFTER]()
                txl.ptx[TC_LD32](*(acc[i] for i in range(32)), tmem_at(TM_DH + wg * 64))
                txl.ptx[TC_LD32](*(acc[32 + i] for i in range(32)), tmem_at(TM_DH + wg * 64 + 32))
                txl.ptx[WAIT_LD]()
                obase = (
                    (txl.cast(seq, "int64") * txl.int64(HV) + hv64) * txl.int64(D) + x64
                ) * txl.int64(D) + txl.cast(wg * 64, "int64")
                for m8 in range(8):
                    txl.ptx["st.global.L1::no_allocate.v8.f32"](
                        dh0.ptr_to([obase + txl.int64(8 * m8)]),
                        *(acc[8 * m8 + i] for i in range(8)),
                    )
                mk.take(l_dhb_stored, 0, at=(0, (bcyc & txl.int32(1)) ^ txl.int32(1)), owns=tt(B_DHB, B_DHB + 4, R))
                # What the stream leaves: the state gradient, both T1 / kbg sets, T2, DV2, the last dO slot, and
                # DHB's two read shares (this warp's rows of the MMA's share came back through the launch).
                mk.take(launcher, kk_, owns=R(warp_rows(B_DHB)))
                mk.give(l_bar5, kk_, at=BAR5,
                        owns=(tmem(TM_DH, TM_DH + 128), tmem(TM_T1, TM_KB + 64), tt(B_T2, B_T2 + 2),
                              tt(B_DV2, B_DV2 + 2), tt(ldo, ldo + 2)))
                mk.give(l_bar5, kk_, at=BAR5, owns=tt(B_DHB, B_DHB + 4, R))
                mk.give(l_bar5, kk_, at=BAR5, owns=R(warp_rows(B_DHB)))

            with txl.while_(cur < num_streams):
                is_fwd, seq, hv, hq, bos, seq_len, nch = stream_coords(cur)
                with txl.if_(is_fwd == txl.int32(1)):
                    with txl.then_():
                        fwd_body(seq, hv, hq, bos, seq_len, nch)
                    with txl.else_():
                        with mk.task("c_bwd", kk_):
                            bwd_body(seq, hv, hq, bos, seq_len, nch)

                # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                # belong to different Tile occurrences).
                with mk.task("c_join_arrive", kk_):
                    mk.give(l_bar5, kk_, at=BAR5, owns=())
                with mk.task("c_join", kk_):
                    mk.take(l_bar5, kk_, at=BAR5, owns=tmem(TM_DH, TM_DH + 128))
                    mk.give(launcher, kk_, owns=warp_tmem(TM_DH, 64))
                txl.assign(kk_, kk_ + txl.int32(1))
                txl.assign(cur, work_wait(kk_))

            # Converge even when this CTA starts with an item and skips streams.
            # The 256-thread barrier also repartitions the compute warps' Tensor Memory columns 0:128: per warp,
            # 64 state columns in the streams, 32 dq and 32 dk accumulator columns in the items.
            with mk.task("c_phase", 0):
                mk.take(launcher, 0, owns=warp_tmem(TM_DH, 64))
                mk.give(l_bar6, 0, at=(6,), owns=warp_tmem(TM_DH, 64))
            # The repartition's take in a Task of its own (the rendezvous's give and take in different occurrences).
            with mk.task("c_phase_split", 0):
                mk.take(l_bar6, 0, at=(6,), owns=tmem(TM_DH, TM_DH + 128))
                mk.give(launcher, 0, owns=(warp_tmem(TM_ADQ, 32), warp_tmem(TM_ADK, 32)))

        with cg:
            tm = tmem_preamble()
            wr = txl.warp_id_in_role()
            lane = txl.lane_id()
            wg = txl.local_scalar("int32", init=wr >> 2)
            quad = txl.local_scalar("int32", init=wr & 3)
            x = txl.local_scalar("int32", init=quad * 32 + lane)
            row0 = txl.local_scalar("int32", init=wg * 32)
            x64 = txl.cast(x, "int64")
            xs = txl.local_scalar("int32", init=x >> 6)
            xr = txl.local_scalar("int32", init=x & 63)
            phalf = txl.local_scalar("int32", init=x & 1)
            pcol = txl.local_scalar("int32", init=x & ~1)
            prow0 = txl.local_scalar("int32", init=row0 + phalf * 16)
            ps = txl.local_scalar("int32", init=pcol >> 6)
            pr = txl.local_scalar("int32", init=pcol & 63)
            cyc = txl.local_scalar("int32", init=txl.int32(0))

            def tmem_at(col):
                return txl.cast(tm[0] + col + (quad << 21), "uint32")

            def ld32(regs, col, base=0):
                txl.ptx[TC_LD32](*(regs[base + i] for i in range(32)), tmem_at(col))

            def ld8(regs, col, base=0):
                txl.ptx[TC_LD8](*(regs[base + i] for i in range(8)), tmem_at(col))

            def ld4(regs, col, base=0):
                txl.ptx[TC_LD4](*(regs[base + i] for i in range(4)), tmem_at(col))

            def st8(col, regs, base=0):
                txl.ptx[TC_ST8](tmem_at(col), *(regs[base + i] for i in range(8)))

            def st_row(stage0, col0, words, wbase=0, nunits=4):
                for u in range(nunits):
                    txl.ptx["st.shared.v4.b32"](
                        TT[stage0 + xs].ptr_to(xr, col0 + 8 * u),
                        words[wbase + 4 * u],
                        words[wbase + 4 * u + 1],
                        words[wbase + 4 * u + 2],
                        words[wbase + 4 * u + 3],
                    )

            def bar_all():
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(256))

            def bar_wg():
                txl.ptx.bar.sync(txl.uint32(2) + txl.cast(wg, "uint32"), txl.uint32(128))

            def twait(nm, owns):
                mk.take(LTC[nm], 0, at=(0, cyc & txl.int32(1)), owns=owns)
                txl.ptx[TC_FENCE_AFTER]()

                txl.ptx[FENCE_ASYNC]()
                txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))

            def marrive(nm, owns):
                txl.ptx[TC_FENCE_BEFORE]()
                mk.give(LMB[nm], 0, at=(0,), owns=owns)

            def s4_half(off):
                """One 16-lane half of each warp quarter of the M=64 accumulator at S4 (lane offset 0 or 16)."""
                return tuple(W((s_tmem, 32 * q + off, 32 * q + off + 16, S4, S4 + 64)) for q in range(4))

            def own_mid():
                """This lane's part of the input stages TT[12:18] (mid_free): its channel's cells of its warp group's
                two partial / alpha-cache stages and (warp group 0) of the word-cache stages 16-17."""
                return cells(quad, lane, 12 + 2 * wg, 14 + 2 * wg) + cells(quad, lane, 16, 18, keep=wg == txl.int32(0))

            def e_ptr(c, col):
                return TT[ST_G + (col >> 6)].ptr_to(c, col & 63)

            def load_transpose_frag(base, frag):
                col0 = (quad & txl.int32(1)) * txl.int32(32)
                tile = TT[base + xs]
                for rb in range(2):
                    for cb_ in range(2):
                        o = 4 * (2 * rb + cb_)
                        txl.ptx["ldmatrix.sync.aligned.m8n8.x4.shared.b16"](
                            frag[o],
                            frag[o + 1],
                            frag[o + 2],
                            frag[o + 3],
                            tile.m8n8x4(
                                row0 + txl.int32(16 * rb), col0 + txl.int32(16 * cb_), lane
                            ),
                        )

            def store_transpose_frag(base, frag):
                col0 = (quad & txl.int32(1)) * txl.int32(32)
                tile = TT[base + xs]
                mm = lane >> txl.int32(3)
                jj = lane & txl.int32(7)
                for rb in range(2):
                    for cb_ in range(2):
                        o = 4 * (2 * rb + cb_)
                        ptr = tile.ptr_to(
                            col0 + txl.int32(16 * cb_) + (mm >> txl.int32(1)) * txl.int32(8) + jj,
                            row0 + txl.int32(16 * rb) + (mm & txl.int32(1)) * txl.int32(8),
                        )
                        txl.ptx["stmatrix.sync.aligned.m8n8.x4.trans.shared.b16"](
                            ptr, frag[o], frag[o + 1], frag[o + 2], frag[o + 3]
                        )

            egA = txl.alloc_local([16], "float32")
            egB = txl.alloc_local([16], "float32")
            egcw = txl.alloc_local([16], "uint64")
            t4 = txl.alloc_local([4], "float32")
            acc = txl.alloc_local([64], "float32")
            wds = txl.alloc_local([32], "uint32")
            dgv = txl.alloc_local([32], "float32")
            oq = txl.alloc_local([8], "float32")
            ok8 = txl.alloc_local([8], "float32")
            gn = txl.local_scalar("float32")
            egn = txl.local_scalar("float32")
            dgk = txl.local_scalar("float32")
            dgk_k = txl.local_scalar("float32")
            t0 = txl.local_scalar("float32")
            t1 = txl.local_scalar("float32")
            u16 = txl.local_scalar("uint16")

            def rcp(dst, val):
                txl.ptx.rcp.approx.ftz.f32(dst, txl.Select(strong, txl.float32(1.0), val))
                txl.assign(dst, txl.Select(strong, txl.float32(0.0), dst))

            def s_beta_row(c):
                b = txl.local_scalar("float32")
                txl.ptx.ld.shared.f32(b, txl.address_of(s_beta[cyc & txl.int32(1), c]))
                return b

            phase, phase_end = make_phaser()
            item = txl.local_scalar("int32", init=cur - num_streams)
            with txl.while_(cur < total_work):
                txl.assign(item, cur - num_streams)
                c, hq, seq, n, bos, rows, nch_i = item_coords(item)
                hq64 = txl.cast(hq, "int64")
                tok0 = txl.local_scalar("int64", init=bos + txl.cast(n * txl.int32(CHUNK), "int64"))
                last = txl.local_scalar("int32", init=rows - txl.int32(1))
                xq_base = txl.local_scalar(
                    "int64",
                    init=(tok0 + txl.cast(row0, "int64")) * HQK64 + hq64 * txl.int64(D) + x64,
                )
                # A cycle's entry permissions, which c_gate_gradient returns to the launch: this warp's dq / dk
                # accumulator columns and this lane's gate-gradient partial (the one it read last).
                own_dgk = W(s_dgk[txl.int32(1) - wg, x : x + 1])
                # The diagonal copy s_beta1[0]: written by compute warps 0 and 1 (32 rows each), read by every warp.
                # It comes with the CTA's first cycle (b_in_full) and makes a round trip through the launch per cycle
                # (each part by its writing warp).
                own_diag = lambda keep: W(s_beta1[0, wr * 32 : keep_hi(
                    (wr < txl.int32(2)) if keep is True else keep & (wr < txl.int32(2)), wr * 32, wr * 32 + 32)])
                gate_handoff = lambda: (W(s_dgk[0:2, 0:128]), warp_tmem(TM_ADQ, 32), warp_tmem(TM_ADK, 32), W(s_beta1[0, 0:CHUNK]))
                with txl.serial(G) as gi:
                    with mk.task("c_item", item):
                        hv = txl.local_scalar("int32", init=hq * txl.int32(G) + gi)
                        hv64 = txl.cast(hv, "int64")
                        par = cyc & txl.int32(1)
                        x_base = txl.local_scalar(
                            "int64",
                            init=(tok0 + txl.cast(row0, "int64")) * HVK64 + hv64 * txl.int64(D) + x64,
                        )

                        gn = txl.local_scalar("float32", init=txl.float32(0.0))
                        state_strong = txl.local_scalar("bool")

                        def state_decay(dst, i, cached_gate):
                            with txl.if_(state_strong):
                                with txl.then_():
                                    gi_value = txl.local_scalar("float32")
                                    ti = txl.min(row0 + txl.int32(i), last)
                                    txl.ptx.ld.global_.nc.f32(
                                        gi_value,
                                        g.ptr_to(
                                            [
                                                (tok0 + txl.cast(ti, "int64")) * HVK64
                                                + hv64 * txl.int64(D)
                                                + x64
                                            ]
                                        ),
                                    )
                                    txl.ptx.ex2.approx.ftz.f32(dst, gn - gi_value)
                                with txl.else_():
                                    state_cached = txl.local_scalar("uint32")
                                    pack_bf16x2(state_cached, cached_gate, cached_gate)
                                    txl.ptx.rcp.approx.ftz.f32(dst, lo(state_cached))
                        c_first = cyc == txl.int32(0)
                        c_later = txl.Not(c_first)
                        out_rows = lambda view, hd, keep=True: W(tok_rows(view, tok0, rows, hd, keep=keep))
                        mk.take(launcher, cyc, owns=(out_rows(dv_v, hv), out_rows(db_v, hv), own_dgk,
                                                     out_rows(dq_v, hq, keep=gi == txl.int32(G - 1)),
                                                     out_rows(dk_v, hq, keep=gi == txl.int32(G - 1)),
                                                     warp_tmem(TM_ADQ, 32), warp_tmem(TM_ADK, 32),
                                                     own_diag(cyc != txl.int32(0))))
                        # The stable pass's and the state decay's global reads: g of the head, q and k of the qk head.
                        mk.take(launcher, cyc, owns=(R(tok_rows(g_v, tok0, rows, hv)), R(tok_rows(q_v, tok0, rows, hq)),
                                                     R(tok_rows(k_v, tok0, rows, hq))))

                        phase("w-in")
                        # The CTA's first cycle also brings the stages the compute warps write first.
                        mk.take(l_in_full, 0, at=(0, par),
                                owns=(R(s_beta[par, 0:CHUNK]), tt(T1, DV2 + 2, keep=c_first), tt(T6, T6 + 2, keep=c_first),
                                      W(s_beta1[0, 0 : keep_hi(c_first, 0, CHUNK)])))
                        phase("w-xT")
                        twait("xT_done", (tt(ST_G, ST_G + 2), tt(ST_V, ST_V + 2), tmem(S1, S4 + 64), tt(T1, DVB + 2, keep=c_later)))
                        phase("c0")

                        xf = txl.alloc_local([32], "float32")
                        egf = txl.alloc_local([32], "float32")
                        qw = txl.alloc_local([16], "uint32")
                        kw = txl.alloc_local([16], "uint32")
                        t3w = txl.alloc_local([16], "uint32")
                        qc = txl.alloc_local([16], "uint32")
                        kc = txl.alloc_local([16], "uint32")
                        vc = txl.alloc_local([16], "uint32")
                        prep0 = txl.local_scalar("uint64")
                        prep1 = txl.local_scalar("uint64")
                        scale_pair = txl.local_scalar("uint64", init=txl.cuda.make_float2(scale, scale))
                        bpair = txl.alloc_local([2], "float32")

                        txl.ptx[TC_LD4](t4[0], t4[1], t4[2], t4[3], tmem_at(S1 + ((last >> 2) << 2)))
                        ld32(xf, S2 + wg * 32)
                        txl.ptx[WAIT_LD]()
                        lq = last & txl.int32(3)
                        txl.assign(
                            egn,
                            txl.Select(
                                lq == txl.int32(0),
                                t4[0],
                                txl.Select(
                                    lq == txl.int32(1),
                                    t4[1],
                                    txl.Select(lq == txl.int32(2), t4[2], t4[3]),
                                ),
                            ),
                        )
                        txl.assign(state_strong, egn < txl.float32(0.0625))
                        with txl.if_(state_strong), txl.then_():
                            txl.ptx.ld.global_.nc.f32(
                                gn,
                                g.ptr_to(
                                    [
                                        (tok0 + txl.cast(last, "int64")) * HVK64
                                        + hv64 * txl.int64(D)
                                        + x64
                                    ]
                                ),
                            )
                        for half in range(2):
                            vb32 = txl.alloc_local([16], "float32")
                            for p in range(8):
                                i = 16 * half + 2 * p
                                txl.ptx["ld.shared.v2.f32"](
                                    bpair[0], bpair[1], txl.address_of(s_beta[par, row0 + i])
                                )
                                txl.assign(vb32[2 * p], xf[i] * bpair[0])
                                txl.assign(vb32[2 * p + 1], xf[i + 1] * bpair[1])
                                pack_bf16x2(vc[i >> 1], xf[i], xf[i + 1])
                            txl.ptx[TC_ST16](
                                tmem_at(S2 + wg * 32 + 16 * half), *(vb32[j] for j in range(16))
                            )
                        txl.ptx[WAIT_ST]()
                        st_row(ST_V, row0, vc, 0, 4)
                        ld32(egf, S1 + wg * 32)
                        ld32(xf, S3 + wg * 32)
                        txl.ptx[WAIT_LD]()

                        for i in range(32):
                            txl.assign(
                                egf[i], txl.Select(row0 + txl.int32(i) < rows, egf[i], txl.float32(1.0))
                            )
                        for i in range(16):
                            m0 = txl.Select(
                                row0 + txl.int32(2 * i) < rows, txl.float32(1.0), txl.float32(0.0)
                            )
                            m1 = txl.Select(
                                row0 + txl.int32(2 * i + 1) < rows, txl.float32(1.0), txl.float32(0.0)
                            )
                            txl.ptx["mul.rn.f32x2"](
                                prep0,
                                txl.cuda.make_float2(xf[2 * i], xf[2 * i + 1]),
                                txl.cuda.make_float2(egf[2 * i], egf[2 * i + 1]),
                            )
                            txl.ptx["mul.rn.f32x2"](prep0, prep0, scale_pair)
                            txl.ptx["mul.rn.f32x2"](prep0, prep0, txl.cuda.make_float2(m0, m1))
                            pack_bf16x2(qw[i], txl.cuda.float2_x(prep0), txl.cuda.float2_y(prep0))
                            pack_bf16x2(qc[i], xf[2 * i], xf[2 * i + 1])
                            txl.assign(egcw[i], txl.cuda.make_float2(egf[2 * i], egf[2 * i + 1]))
                        for half in range(2):
                            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x16.b32"](
                                *(xf[16 * half + j] for j in range(16)),
                                tmem_at(S4 + wg * 32 + 16 * half),
                            )
                            txl.ptx[WAIT_LD]()
                            for pp in range(8):
                                i = 8 * half + pp
                                m0 = txl.Select(
                                    row0 + txl.int32(2 * i) < rows, txl.float32(1.0), txl.float32(0.0)
                                )
                                m1 = txl.Select(
                                    row0 + txl.int32(2 * i + 1) < rows,
                                    txl.float32(1.0),
                                    txl.float32(0.0),
                                )
                                txl.ptx["ld.shared.v2.f32"](
                                    bpair[0], bpair[1], txl.address_of(s_beta[par, row0 + 2 * i])
                                )
                                txl.ptx.rcp.approx.ftz.f32(
                                    t0, txl.Select(state_strong, txl.float32(1.0), egf[2 * i])
                                )
                                txl.ptx.rcp.approx.ftz.f32(
                                    t1, txl.Select(state_strong, txl.float32(1.0), egf[2 * i + 1])
                                )
                                txl.ptx["mul.rn.f32x2"](
                                    prep0,
                                    txl.cuda.make_float2(xf[2 * i], xf[2 * i + 1]),
                                    txl.cuda.make_float2(t0, t1),
                                )
                                txl.ptx["mul.rn.f32x2"](prep0, prep0, txl.cuda.make_float2(m0, m1))
                                pack_bf16x2(kw[i], txl.cuda.float2_x(prep0), txl.cuda.float2_y(prep0))
                                txl.ptx["mul.rn.f32x2"](
                                    prep1,
                                    txl.cuda.make_float2(xf[2 * i], xf[2 * i + 1]),
                                    txl.cuda.make_float2(egf[2 * i], egf[2 * i + 1]),
                                )
                                txl.ptx["mul.rn.f32x2"](
                                    prep1, prep1, txl.cuda.make_float2(bpair[0], bpair[1])
                                )
                                txl.ptx["mul.rn.f32x2"](prep1, prep1, txl.cuda.make_float2(m0, m1))
                                pack_bf16x2(t3w[i], txl.cuda.float2_x(prep1), txl.cuda.float2_y(prep1))
                                pack_bf16x2(kc[i], xf[2 * i], xf[2 * i + 1])

                        phase("w-chunk")
                        mk.take(LTC["chunk_done"], 0, at=(0, par ^ txl.int32(1)), owns=tt(T6, T6 + 2, keep=c_later))
                        txl.ptx[TC_FENCE_AFTER]()
                        txl.ptx[FENCE_ASYNC]()
                        phase("c1")
                        st_row(T1, row0, qw, 0, 4)
                        st_row(T2, row0, kw, 0, 4)
                        st_row(T3, row0, t3w, 0, 4)
                        with txl.if_(state_strong), txl.then_():
                            with txl.serial(16) as pi:
                                values = txl.alloc_local([2], "float32")
                                for e in range(2):
                                    ti0 = row0 + 2 * pi + e
                                    token = tok0 + txl.cast(txl.min(ti0, last), "int64")
                                    gate = _load_gate(g, token, hv, x, HV * D)
                                    kval = _load_bf16_f32(
                                        k.ptr_to(
                                            [token * txl.int64(HQ * D) + txl.cast(hq * D + x, "int64")]
                                        )
                                    )
                                    decay = txl.local_scalar("float32")
                                    txl.ptx.ex2.approx.ftz.f32(decay, gn - gate)
                                    txl.assign(
                                        values[e],
                                        txl.Select(ti0 < rows, kval * decay, txl.float32(0.0)),
                                    )
                                word = txl.local_scalar("uint32")
                                pack_bf16x2(word, values[0], values[1])
                                txl.ptx.st.shared.b32(TT[T2 + xs].ptr_to(xr, row0 + 2 * pi), word)
                        txl.ptx[FENCE_ASYNC]()
                        # The gate-gradient partials ride to the MMA and back with Z_done before this cycle rewrites
                        # them (their last readers are other threads of the previous cycle).
                        marrive("t_early", (tt(T1, T3 + 2), tmem(S1, S4 + 64), own_dgk))

                        phase("w-h")
                        mk.take(l_h_full, 0, at=(0, par), owns=tt(S_H, S_H + 4, R))
                        mk.take(l_dhb_full, 0, at=(0, par), owns=tt(DHB, DHB + 4, R))
                        phase("c2")
                        dgk2 = txl.local_scalar(
                            "uint64", init=txl.cuda.make_float2(txl.float32(0.0), txl.float32(0.0))
                        )
                        hst = txl.local_scalar("int32", init=wg * 2 + xs)
                        for u in range(8):
                            hw = txl.alloc_local([4], "uint32")
                            dw = txl.alloc_local([4], "uint32")
                            txl.ptx["ld.shared.v4.b32"](
                                hw[0], hw[1], hw[2], hw[3], TT[S_H + hst].ptr_to(xr, 8 * u)
                            )
                            txl.ptx["ld.shared.v4.b32"](
                                dw[0], dw[1], dw[2], dw[3], TT[DHB + hst].ptr_to(xr, 8 * u)
                            )
                            for p in range(4):
                                txl.ptx["fma.rn.f32x2"](
                                    dgk2,
                                    txl.cuda.make_float2(lo(hw[p]), hi(hw[p])),
                                    txl.cuda.make_float2(lo(dw[p]), hi(dw[p])),
                                    dgk2,
                                )
                        with txl.if_(state_strong), txl.then_():
                            txl.ptx.ex2.approx.ftz.f32(egn, gn)
                        txl.assign(
                            dgk,
                            (txl.cuda.float2_x(dgk2) + txl.cuda.float2_y(dgk2))
                            * txl.Select(state_strong, egn, txl.float32(1.0)),
                        )

                        def readout_to_tile(slot, stage0):
                            ld32(acc, slot + wg * 32)
                            txl.ptx[WAIT_LD]()
                            for p in range(16):
                                pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])
                            st_row(stage0, row0, wds, 0, 4)
                            txl.ptx[FENCE_ASYNC]()

                        phase("w-Z")
                        twait("Z_done", (tmem(S2, S2 + 64), W(s_dgk[0:2, 0:128])))
                        phase("c3")
                        readout_to_tile(S2, ZT)
                        # This thread's DHB reads are done: the read share joins the MMA's, which returns both with dk_done.
                        marrive("zT_ready", (tt(ZT, ZT + 2), tmem(S2, S2 + 64), tt(DHB, DHB + 4, R)))
                        phase("w-dv2")
                        twait("dv2_done", (tmem(S3, S3 + 64), tt(T2, T2 + 2)))
                        phase("c5")
                        readout_to_tile(S3, DV2)
                        with txl.if_(state_strong), txl.then_():
                            for i in range(16):
                                txl.assign(kw[i], txl.uint32(0))
                            st_row(T2, row0, kw, 0, 4)
                        txl.ptx[FENCE_ASYNC]()
                        marrive("dv2T_ready", (tt(DV2, DV2 + 2), tmem(S3, S3 + 64), tt(T2, T2 + 2)))
                        phase("w-Vn")
                        twait("Vn_done", tmem(S2, S2 + 64))
                        phase("c4")
                        readout_to_tile(S2, T6)
                        marrive("vnT_ready", (tt(T6, T6 + 2), tmem(S2, S2 + 64)))

                        def readout64(slot, stage, mask, negate=False):
                            ld32(acc, slot + wg * 32)
                            txl.ptx[WAIT_LD]()
                            cc = quad * 16 + lane
                            with txl.if_(lane < txl.int32(16)), txl.then_():
                                for p in range(16):
                                    vv2 = []
                                    for e in range(2):
                                        jj = row0 + 2 * p + e
                                        val = acc[2 * p + e]
                                        if negate:
                                            val = txl.float32(0.0) - val
                                        vv2.append(txl.Select(mask(cc, jj), val, txl.float32(0.0)))
                                    pack_bf16x2(wds[p], vv2[0], vv2[1])
                                for u in range(4):
                                    txl.ptx["st.shared.v4.b32"](
                                        TT[stage].ptr_to(cc, row0 + 8 * u),
                                        wds[4 * u],
                                        wds[4 * u + 1],
                                        wds[4 * u + 2],
                                        wds[4 * u + 3],
                                    )
                            txl.ptx[FENCE_ASYNC]()

                        def readout64_half(slot, stage, mask, negate=False):
                            """Read one live 16-lane half of an M=64 accumulator.

                            `.16x256b.x4` maps each thread to two rows and eight
                            adjacent columns per row.  Pairwise bf16 conversion then
                            matches two non-transposed stmatrix.x4 stores exactly.
                            """
                            txl.ptx[TC_LD_HALF32](*(acc[i] for i in range(16)), tmem_at(slot + wg * 32))
                            txl.ptx[WAIT_LD]()
                            cc0 = quad * 16 + (lane >> txl.int32(2))
                            cc1 = cc0 + txl.int32(8)
                            for rep in range(4):
                                jj0 = row0 + txl.int32(8 * rep) + (lane & txl.int32(3)) * txl.int32(2)
                                jj1 = jj0 + txl.int32(1)
                                v00 = acc[4 * rep]
                                v01 = acc[4 * rep + 1]
                                v10 = acc[4 * rep + 2]
                                v11 = acc[4 * rep + 3]
                                if negate:
                                    v00 = txl.float32(0.0) - v00
                                    v01 = txl.float32(0.0) - v01
                                    v10 = txl.float32(0.0) - v10
                                    v11 = txl.float32(0.0) - v11
                                pack_bf16x2(
                                    wds[2 * rep],
                                    txl.Select(mask(cc0, jj0), v00, txl.float32(0.0)),
                                    txl.Select(mask(cc0, jj1), v01, txl.float32(0.0)),
                                )
                                pack_bf16x2(
                                    wds[2 * rep + 1],
                                    txl.Select(mask(cc1, jj0), v10, txl.float32(0.0)),
                                    txl.Select(mask(cc1, jj1), v11, txl.float32(0.0)),
                                )
                            tile = TT[stage]
                            for half in range(2):
                                txl.ptx["stmatrix.sync.aligned.m8n8.x4.shared.b16"](
                                    tile.m8n8x4(
                                        quad * txl.int32(16), row0 + txl.int32(16 * half), lane
                                    ),
                                    wds[4 * half],
                                    wds[4 * half + 1],
                                    wds[4 * half + 2],
                                    wds[4 * half + 3],
                                )
                            txl.ptx[FENCE_ASYNC]()

                        phase("w-dAs")
                        if HALF_DA_READOUT:
                            da_s, da_q = s4_half(0), s4_half(16)
                        else:
                            da_s, da_q = (tmem(S4, S4 + 64),), (tmem(S1, S1 + 64),)
                        twait("dAs_done", da_s + (tt(ZT, ZT + 2),))
                        phase("c8")
                        if HALF_DA_READOUT:
                            readout64_half(S4, DAM, lambda cc, jj: (jj < cc) & (cc < rows))
                        else:
                            readout64(S4, DAM, lambda cc, jj: (jj < cc) & (cc < rows))
                        marrive("dAm_ready", da_s + (tt(DAM, DAM + 1),))
                        phase("w-dAqk")
                        twait("dAqk_done", da_q)
                        phase("c7")
                        if HALF_DA_READOUT:
                            readout64_half(S4 + (16 << 16), T5, lambda cc, jj: (jj <= cc) & (cc < rows))
                        else:
                            readout64(S1, T5, lambda cc, jj: (jj <= cc) & (cc < rows))
                        with txl.if_(diagonal_needed), txl.then_():
                            bar_all()
                            with txl.if_((wg == txl.int32(0)) & (x < txl.int32(64))), txl.then_():
                                diag_bits = txl.local_scalar("uint16")
                                txl.ptx.ld.shared.u16(diag_bits, TT[T5].ptr_to(x, x))
                                txl.ptx.st.shared.f32(
                                    s_beta1.ptr_to([0, x]), bf16_bits_to_f32(diag_bits) * scale
                                )
                                txl.ptx.st.shared.b16(TT[T5].ptr_to(x, x), txl.uint16(0))
                            txl.ptx[FENCE_ASYNC]()
                        marrive("dAqk_tile_ready", da_q + (tt(T5, T5 + 1),))
                        phase("w-dk")
                        # Both read shares of DHB (the MMA's and this warp group's) come back as the partials' stages.
                        twait("dk_done", (tmem(S5, S5 + 64), tt(DHB, DHB + 4), tt(T6, T6 + 2)))
                        twait("dvb_done", (tmem(S3, S3 + 64), tt(DVB, DVB + 2)))
                        phase("passA")

                        pbx = txl.local_scalar("int32", init=txl.int32(PB0) + wg * txl.int32(PB1 - PB0))

                        def pass_a():
                            pa_acc = txl.local_scalar("uint64")
                            pa_v = txl.local_scalar("uint64")
                            pa_db = txl.local_scalar("uint64")
                            pa_dv = txl.local_scalar("uint64")
                            pa_word = txl.local_scalar("uint32")
                            ld8(acc, S3 + wg * 32, 0)
                            txl.ptx[WAIT_LD]()
                            for b in range(4):
                                ab = 8 * (b % 2)
                                if b < 3:
                                    ld8(acc, S3 + wg * 32 + 8 * (b + 1), 8 * ((b + 1) % 2))
                                vq = txl.alloc_local([4], "uint32")
                                txl.ptx["ld.shared.v4.b32"](
                                    vq[0], vq[1], vq[2], vq[3], TT[ST_V + xs].ptr_to(xr, row0 + 8 * b)
                                )
                                dbp = txl.alloc_local([8], "float32")
                                for p in range(4):
                                    i = 8 * b + 2 * p
                                    txl.assign(
                                        pa_acc,
                                        txl.cuda.make_float2(acc[ab + 2 * p], acc[ab + 2 * p + 1]),
                                    )
                                    txl.assign(pa_v, txl.cuda.make_float2(lo(vq[p]), hi(vq[p])))
                                    txl.ptx["mul.rn.f32x2"](pa_db, pa_acc, pa_v)
                                    txl.assign(dbp[2 * p], txl.cuda.float2_x(pa_db))
                                    txl.assign(dbp[2 * p + 1], txl.cuda.float2_y(pa_db))
                                    txl.ptx["ld.shared.v2.f32"](
                                        t4[0], t4[1], txl.address_of(s_beta[par, row0 + i])
                                    )
                                    txl.ptx["mul.rn.f32x2"](
                                        pa_dv, pa_acc, txl.cuda.make_float2(t4[0], t4[1])
                                    )
                                    pack_bf16x2(
                                        pa_word, txl.cuda.float2_x(pa_dv), txl.cuda.float2_y(pa_dv)
                                    )
                                    if not item_only:
                                        with txl.if_(row0 + txl.int32(i) < rows), txl.then_():
                                            txl.ptx["st.global.L1::no_allocate.b16"](
                                                dv.ptr_to([x_base + txl.int64(i * HVK)]),
                                                txl.cast(pa_word, "uint16"),
                                            )
                                        with txl.if_(row0 + txl.int32(i + 1) < rows), txl.then_():
                                            txl.ptx["st.global.L1::no_allocate.b16"](
                                                dv.ptr_to([x_base + txl.int64((i + 1) * HVK)]),
                                                txl.cast(pa_word >> txl.uint32(16), "uint16"),
                                            )
                                for e in range(8):
                                    i = 8 * b + e
                                    txl.ptx.st.shared.f32(
                                        TT[pbx + (i >> 4)].ptr_to(4 * (i & 15) + quad, 2 * lane), dbp[e]
                                    )
                                dvw = txl.alloc_local([4], "uint32")
                                for p in range(4):
                                    pack_bf16x2(dvw[p], acc[ab + 2 * p], acc[ab + 2 * p + 1])
                                txl.ptx["st.shared.v4.b32"](
                                    TT[DVB + xs].ptr_to(xr, row0 + 8 * b),
                                    dvw[0],
                                    dvw[1],
                                    dvw[2],
                                    dvw[3],
                                )
                                if b < 3:
                                    txl.ptx[WAIT_LD]()

                        pass_a()
                        txl.ptx[FENCE_ASYNC]()
                        marrive("dv_epi_done", (tt(DVB, DVB + 2), tmem(S3, S3 + 64)))
                        phase("w-X")
                        twait("X_done", tmem(S1, S1 + 64))
                        phase("c9")
                        if HALF_XY_READOUT:
                            readout64_half(S1, T6, lambda cc, jj: cc < rows)
                        else:
                            readout64(S1, T6, lambda cc, jj: cc < rows)
                        marrive("X_ready", (tt(T6, T6 + 2), tmem(S1, S1 + 64)))
                        phase("dbv")
                        bar_wg()
                        tq = lane & txl.int32(3)
                        ti = quad * 8 + (lane >> 2)
                        srow = (quad & txl.int32(1)) * 32 + lane
                        dsum_v2 = txl.local_scalar(
                            "uint64", init=txl.cuda.make_float2(txl.float32(0.0), txl.float32(0.0))
                        )
                        dsum2 = txl.local_scalar("uint64")
                        sum_pair0 = txl.local_scalar("uint64")
                        sum_pair1 = txl.local_scalar("uint64")
                        for u in range(8):
                            txl.ptx["ld.shared.v4.f32"](
                                t4[0], t4[1], t4[2], t4[3], TT[pbx + (quad >> 1)].ptr_to(srow, 8 * u)
                            )
                            txl.assign(sum_pair0, txl.cuda.make_float2(t4[0], t4[1]))
                            txl.assign(sum_pair1, txl.cuda.make_float2(t4[2], t4[3]))
                            txl.ptx["add.rn.f32x2"](sum_pair0, sum_pair0, sum_pair1)
                            txl.ptx["add.rn.f32x2"](dsum_v2, dsum_v2, sum_pair0)
                        txl.ptx[FENCE_ASYNC]()
                        # The q/k/v and partial stages, each lane its channel's cells: a lane without a strong state
                        # gives them here, a strong-state lane after the stable pass (which reads only strong cells).
                        with txl.if_(txl.Not(state_strong)), txl.then_():
                            mk.give(l_mid_free, 0, at=(0,), owns=own_mid())
                        phase("w-Y")
                        # The H stage: the MMA's read share, collected with the compute warps' own (from p_h.full)
                        # into W; with the residual corrections T1-T3, T6, S4 and S6.
                        twait("Y_done", (tmem(S2, S2 + 64), tt(T5 + 1, T5 + 2), tt(S_H, S_H + 4),
                                         tt(T1, T3 + 2, keep=rsd), tt(T6, T6 + 2, keep=rsd),
                                         tmem(S4, S4 + 64, keep=rsd), tmem(S6, S6 + 64, keep=rsd)))
                        phase("c10")
                        strong = txl.local_scalar("bool", init=_needs_stable(gn, range_safe))
                        if HALF_XY_READOUT:
                            readout64_half(
                                S2, T5 + 1, lambda cc, jj: (jj < cc) & (cc < rows), negate=True
                            )
                        else:
                            readout64(S2, T5 + 1, lambda cc, jj: (jj < cc) & (cc < rows), negate=True)
                        # Y_done proves the prior X/Vn readers of T6 have finished.
                        # Include earlier gate-cache rounding in the derivative
                        # residual, without changing the state-update operands.
                        with txl.if_(range_safe & diagonal_needed & txl.Not(strong)), txl.then_():
                            precise_end = txl.local_scalar("float32")
                            txl.ptx.ld.global_.nc.f32(
                                precise_end,
                                g.ptr_to(
                                    [
                                        (tok0 + txl.cast(last, "int64")) * HVK64
                                        + hv64 * txl.int64(D)
                                        + x64
                                    ]
                                ),
                            )
                            for precise_pair in range(16):
                                precise_values = txl.alloc_local([2], "float32")
                                for precise_half in range(2):
                                    precise_log = txl.local_scalar("float32")
                                    precise_token = txl.min(
                                        row0 + txl.int32(2 * precise_pair + precise_half), last
                                    )
                                    txl.ptx.ld.global_.nc.f32(
                                        precise_log,
                                        g.ptr_to(
                                            [
                                                (tok0 + txl.cast(precise_token, "int64")) * HVK64
                                                + hv64 * txl.int64(D)
                                                + x64
                                            ]
                                        ),
                                    )
                                    txl.ptx.ex2.approx.ftz.f32(
                                        precise_values[precise_half],
                                        precise_log + _gate_offset(precise_end, range_safe),
                                    )
                                txl.assign(
                                    egcw[precise_pair],
                                    txl.cuda.make_float2(precise_values[0], precise_values[1]),
                                )
                        with txl.if_(range_safe & diagonal_needed & txl.Not(strong)), txl.then_():
                            for rebuild_pair in range(16):
                                rebuild_i = 2 * rebuild_pair
                                rebuild_beta = txl.alloc_local([2], "float32")
                                txl.ptx["ld.shared.v2.f32"](
                                    rebuild_beta[0],
                                    rebuild_beta[1],
                                    txl.address_of(s_beta[par, row0 + rebuild_i]),
                                )
                                rebuild_gate = egcw[rebuild_pair]
                                rebuild_k = txl.cuda.make_float2(
                                    lo(kc[rebuild_pair]), hi(kc[rebuild_pair])
                                )
                                rebuild_q = txl.cuda.make_float2(
                                    lo(qc[rebuild_pair]), hi(qc[rebuild_pair])
                                )
                                rebuild_full = txl.local_scalar("uint64")
                                rebuild_word = txl.local_scalar("uint32")
                                rebuild_inv = txl.alloc_local([2], "float32")
                                txl.ptx.rcp.approx.ftz.f32(
                                    rebuild_inv[0], txl.cuda.float2_x(rebuild_gate)
                                )
                                txl.ptx.rcp.approx.ftz.f32(
                                    rebuild_inv[1], txl.cuda.float2_y(rebuild_gate)
                                )
                                for rebuild_tile in range(3):
                                    if rebuild_tile == 0:
                                        txl.ptx["mul.rn.f32x2"](rebuild_full, rebuild_q, rebuild_gate)
                                        txl.ptx["mul.rn.f32x2"](rebuild_full, rebuild_full, scale_pair)
                                    elif rebuild_tile == 1:
                                        txl.ptx["mul.rn.f32x2"](
                                            rebuild_full,
                                            rebuild_k,
                                            txl.cuda.make_float2(rebuild_inv[0], rebuild_inv[1]),
                                        )
                                    else:
                                        txl.ptx["mul.rn.f32x2"](rebuild_full, rebuild_k, rebuild_gate)
                                        txl.ptx["mul.rn.f32x2"](
                                            rebuild_full,
                                            rebuild_full,
                                            txl.cuda.make_float2(rebuild_beta[0], rebuild_beta[1]),
                                        )
                                    pack_bf16x2(
                                        rebuild_word,
                                        txl.Select(
                                            row0 + txl.int32(rebuild_i) < rows,
                                            txl.cuda.float2_x(rebuild_full),
                                            txl.float32(0.0),
                                        ),
                                        txl.Select(
                                            row0 + txl.int32(rebuild_i + 1) < rows,
                                            txl.cuda.float2_y(rebuild_full),
                                            txl.float32(0.0),
                                        ),
                                    )
                                    txl.ptx.st.shared.b32(
                                        TT[(T1, T2, T3)[rebuild_tile] + xs].ptr_to(
                                            xr, row0 + rebuild_i
                                        ),
                                        rebuild_word,
                                    )
                        # S4 and S6 contain state contractions before the intra sums.
                        # Balance those FP32 accumulators, after their tensor producers
                        # finish at Y_done, to compensate the common intra gate shift.
                        # Execute TMEM operations with all lanes; only the factor varies.
                        with txl.if_(range_safe & diagonal_needed), txl.then_():
                            shift_scale = txl.local_scalar("float32")
                            txl.ptx.ex2.approx.ftz.f32(shift_scale, -_gate_offset(gn, range_safe))
                            for shift_slot in (S4, S6):
                                for shift_group in range(4):
                                    shift_regs = txl.alloc_local([8], "float32")
                                    ld8(shift_regs, shift_slot + wg * 32 + 8 * shift_group)
                                    txl.ptx[WAIT_LD]()
                                    for shift_i in range(8):
                                        txl.assign(
                                            shift_regs[shift_i], shift_regs[shift_i] * shift_scale
                                        )
                                    txl.ptx[TC_ST8](
                                        tmem_at(shift_slot + wg * 32 + 8 * shift_group),
                                        *(shift_regs[z] for z in range(8)),
                                    )
                                    txl.ptx[WAIT_ST]()
                        # Recover the bf16 rounding residual of beta*k*cached_gate.
                        with txl.if_(range_safe & diagonal_needed), txl.then_():
                            # Y_done joins prior H tensor reads; join all scalar H readers too.
                            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(256))
                            for residual_group in range(4):
                                residual_words = txl.alloc_local([4], "uint32")
                                residual_query_words = txl.alloc_local([4], "uint32")
                                residual_inverse_words = txl.alloc_local([4], "uint32")
                                with txl.if_(txl.Not(strong)):
                                    with txl.then_():
                                        for residual_pair in range(4):
                                            residual_i = 8 * residual_group + 2 * residual_pair
                                            residual_beta = txl.alloc_local([2], "float32")
                                            residual_high = txl.local_scalar("uint32")
                                            residual_full = txl.local_scalar("uint64")
                                            txl.ptx["ld.shared.v2.f32"](
                                                residual_beta[0],
                                                residual_beta[1],
                                                txl.address_of(s_beta[par, row0 + residual_i]),
                                            )
                                            txl.ptx.ld.shared.b32(
                                                residual_high, TT[T3 + xs].ptr_to(xr, row0 + residual_i)
                                            )
                                            txl.ptx["mul.rn.f32x2"](
                                                residual_full,
                                                txl.cuda.make_float2(
                                                    lo(kc[residual_i >> 1]), hi(kc[residual_i >> 1])
                                                ),
                                                txl.cuda.make_float2(
                                                    txl.cuda.float2_x(egcw[residual_i >> 1]),
                                                    txl.cuda.float2_y(egcw[residual_i >> 1]),
                                                ),
                                            )
                                            txl.ptx["mul.rn.f32x2"](
                                                residual_full,
                                                residual_full,
                                                txl.cuda.make_float2(
                                                    residual_beta[0], residual_beta[1]
                                                ),
                                            )
                                            txl.ptx["sub.rn.f32x2"](
                                                residual_full,
                                                residual_full,
                                                txl.cuda.make_float2(
                                                    lo(residual_high), hi(residual_high)
                                                ),
                                            )
                                            pack_bf16x2(
                                                residual_words[residual_pair],
                                                txl.Select(
                                                    txl.Not(strong)
                                                    & (row0 + txl.int32(residual_i) < rows),
                                                    txl.cuda.float2_x(residual_full),
                                                    txl.float32(0.0),
                                                ),
                                                txl.Select(
                                                    txl.Not(strong)
                                                    & (row0 + txl.int32(residual_i + 1) < rows),
                                                    txl.cuda.float2_y(residual_full),
                                                    txl.float32(0.0),
                                                ),
                                            )
                                            # H readers are complete and the loader waits on b_h_free.
                                            # Stable corrections reuse this tile only after chunk_done.
                                            txl.ptx.ld.shared.b32(
                                                residual_high, TT[T1 + xs].ptr_to(xr, row0 + residual_i)
                                            )
                                            txl.ptx["mul.rn.f32x2"](
                                                residual_full,
                                                txl.cuda.make_float2(
                                                    lo(qc[residual_i >> 1]), hi(qc[residual_i >> 1])
                                                ),
                                                txl.cuda.make_float2(
                                                    txl.cuda.float2_x(egcw[residual_i >> 1]),
                                                    txl.cuda.float2_y(egcw[residual_i >> 1]),
                                                ),
                                            )
                                            txl.ptx["mul.rn.f32x2"](
                                                residual_full, residual_full, scale_pair
                                            )
                                            txl.ptx["sub.rn.f32x2"](
                                                residual_full,
                                                residual_full,
                                                txl.cuda.make_float2(
                                                    lo(residual_high), hi(residual_high)
                                                ),
                                            )
                                            pack_bf16x2(
                                                residual_query_words[residual_pair],
                                                txl.Select(
                                                    txl.Not(strong)
                                                    & (row0 + txl.int32(residual_i) < rows),
                                                    txl.cuda.float2_x(residual_full),
                                                    txl.float32(0.0),
                                                ),
                                                txl.Select(
                                                    txl.Not(strong)
                                                    & (row0 + txl.int32(residual_i + 1) < rows),
                                                    txl.cuda.float2_y(residual_full),
                                                    txl.float32(0.0),
                                                ),
                                            )
                                            residual_inv_lo = txl.local_scalar("float32")
                                            residual_inv_hi = txl.local_scalar("float32")
                                            txl.ptx.rcp.approx.ftz.f32(
                                                residual_inv_lo,
                                                txl.Select(
                                                    strong,
                                                    txl.float32(1.0),
                                                    txl.cuda.float2_x(egcw[residual_i >> 1]),
                                                ),
                                            )
                                            txl.ptx.rcp.approx.ftz.f32(
                                                residual_inv_hi,
                                                txl.Select(
                                                    strong,
                                                    txl.float32(1.0),
                                                    txl.cuda.float2_y(egcw[residual_i >> 1]),
                                                ),
                                            )
                                            txl.ptx.ld.shared.b32(
                                                residual_high, TT[T2 + xs].ptr_to(xr, row0 + residual_i)
                                            )
                                            txl.ptx["mul.rn.f32x2"](
                                                residual_full,
                                                txl.cuda.make_float2(
                                                    lo(kc[residual_i >> 1]), hi(kc[residual_i >> 1])
                                                ),
                                                txl.cuda.make_float2(residual_inv_lo, residual_inv_hi),
                                            )
                                            txl.ptx["sub.rn.f32x2"](
                                                residual_full,
                                                residual_full,
                                                txl.cuda.make_float2(
                                                    lo(residual_high), hi(residual_high)
                                                ),
                                            )
                                            pack_bf16x2(
                                                residual_inverse_words[residual_pair],
                                                txl.Select(
                                                    txl.Not(strong)
                                                    & (row0 + txl.int32(residual_i) < rows),
                                                    txl.cuda.float2_x(residual_full),
                                                    txl.float32(0.0),
                                                ),
                                                txl.Select(
                                                    txl.Not(strong)
                                                    & (row0 + txl.int32(residual_i + 1) < rows),
                                                    txl.cuda.float2_y(residual_full),
                                                    txl.float32(0.0),
                                                ),
                                            )
                                    with txl.else_():
                                        for residual_pair in range(4):
                                            txl.assign(residual_words[residual_pair], txl.uint32(0))
                                            txl.assign(
                                                residual_query_words[residual_pair], txl.uint32(0)
                                            )
                                            txl.assign(
                                                residual_inverse_words[residual_pair], txl.uint32(0)
                                            )
                                txl.ptx["st.shared.v4.b32"](
                                    TT[T6 + xs].ptr_to(xr, row0 + 8 * residual_group),
                                    *(residual_words[z] for z in range(4)),
                                )
                                txl.ptx["st.shared.v4.b32"](
                                    TT[S_H + xs].ptr_to(xr, row0 + 8 * residual_group),
                                    *(residual_query_words[z] for z in range(4)),
                                )
                                txl.ptx["st.shared.v4.b32"](
                                    TT[S_H + 2 + xs].ptr_to(xr, row0 + 8 * residual_group),
                                    *(residual_inverse_words[z] for z in range(4)),
                                )
                            txl.ptx[FENCE_ASYNC]()
                        marrive("intra_ready", (tt(T5 + 1, T5 + 2), tmem(S2, S2 + 64), tt(T1, T3 + 2, keep=rsd),
                                                tt(T6, T6 + 2, keep=rsd), tmem(S4, S4 + 64, keep=rsd),
                                                tmem(S6, S6 + 64, keep=rsd), tt(S_H, S_H + 4, keep=rsd)))
                        phase("w-epi")
                        twait("dq2_done", (tmem(S4, S4 + 64), tt(S_DO, S_DO + 2), tt(T1, DVB + 2, keep=rsd),
                                           tt(ST_G, ST_G + 2, keep=rsd), tt(S_H, S_H + 4, keep=rsd),
                                           tmem(S3, S3 + 64, keep=rsd), tmem(S6, S6 + 64, keep=rsd)))
                        phase("epi-q")

                        def extra_ptr(base, i):
                            return TT[base + 2 * wg + (i >> 4)].ptr_to(4 * (i & 15) + quad, 2 * lane)

                        strong_mask = txl.local_scalar("uint32")
                        txl.ptx.vote_sync.ballot.b32(
                            strong_mask, txl.ptx.pred(strong), txl.uint32(0xFFFFFFFF)
                        )

                        def cached_ptr(base, ti):
                            return TT[base + (ti >> 4)].ptr_to(4 * (ti & 15) + quad, 2 * lane)

                        def carried(keep_mid):
                            """What c_item hands the rest of the cycle at the stable barrier (c_epilogue): the dq/dk accumulator
                            columns, the diagonal copy and the gate-gradient partials (back to c_item through c_gate_gradient), the
                            outputs and inputs of the cycle, the columns and stages the epilogue returns on h_free and intra_free, and
                            the input stages' cells of the state-strong channels (mid_free)."""
                            return ((warp_tmem(TM_ADQ, 32), warp_tmem(TM_ADK, 32), W(s_beta1[0, 0:CHUNK]), W(s_dgk[0:2, 0:128]),
                                    R(s_beta[par, 0:CHUNK]), out_rows(dv_v, hv), out_rows(db_v, hv),
                                    out_rows(dq_v, hq, keep=gi == txl.int32(G - 1)), out_rows(dk_v, hq, keep=gi == txl.int32(G - 1)),
                                    R(tok_rows(g_v, tok0, rows, hv)), R(tok_rows(q_v, tok0, rows, hq)), R(tok_rows(k_v, tok0, rows, hq)),
                                    tmem(S4, S4 + 64), tmem(S5, S5 + 64), tmem(S3, S3 + 64, keep=rsd), tmem(S6, S6 + 64, keep=rsd),
                                    tt(S_DO, S_DO + 2), tt(T1, DVB + 2, keep=rsd), tt(ST_G, ST_G + 2, keep=rsd), tt(S_H, S_H + 4))
                                    + cells(quad, lane, 12 + 2 * wg, 14 + 2 * wg, keep=keep_mid)
                                    + cells(quad, lane, 16, 18, keep=keep_mid & (wg == txl.int32(0))))

                        def read_caches():
                            """The input stages' cells (TT[12:18]) of every strong channel of this warp's quarter, both warp groups'
                            (their alpha and V-stage word caches): the cooperative readers read other channels', the serial path its own."""
                            return tuple(piece for c_ in range(32) for piece in cells(
                                quad, c_, 12, 18, keep=(strong_mask & txl.uint32(1 << c_)) != txl.uint32(0)))

                        with txl.if_(strong_mask != txl.uint32(0)), txl.then_():
                            # With the residuals dq2_done already followed every MMA of the cycle.
                            twait("chunk_done", ())
                            with txl.if_(strong), txl.then_():
                                with txl.serial(32) as i:
                                    token = tok0 + txl.cast(txl.min(row0 + i, last), "int64")
                                    gate = _load_gate(g, token, hv, x, HV * D)
                                    previous_gate = _load_gate(
                                        g, txl.max(tok0, token - txl.int64(1)), hv, x, HV * D
                                    )
                                    txl.ptx.ex2.approx.ftz.f32(gate, gate - previous_gate)
                                    q_value = _load_bf16_f32(
                                        q.ptr_to(
                                            [token * txl.int64(HQ * D) + txl.cast(hq * D + x, "int64")]
                                        )
                                    )
                                    k_value = _load_bf16_f32(
                                        k.ptr_to(
                                            [token * txl.int64(HQ * D) + txl.cast(hq * D + x, "int64")]
                                        )
                                    )
                                    word = txl.local_scalar("uint32")
                                    pack_bf16x2(word, q_value, k_value)
                                    txl.ptx.st.shared.f32(cached_ptr(12, row0 + i), gate)
                                    txl.ptx.st.shared.b32(cached_ptr(16, row0 + i), word)
                        txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))
                        # Every cache writer publishes its stores before other
                        # warps scan the full chunk, including the other token half.
                        # Without the residuals this barrier also orders the H stage's reads before the stable pass's
                        # write of it.
                        mk.give(l_stable, 0, at=(0,), owns=carried(state_strong))
                    with mk.task("c_epilogue", cyc):
                        mk.take(l_stable, 0, at=(0, par), owns=carried(state_strong & txl.Not(strong)) + read_caches())
                        with txl.if_(strong_mask != txl.uint32(0)), txl.then_():
                            cooperative_count = txl.local_scalar("uint32")
                            txl.ptx.popc.b32(cooperative_count, strong_mask)
                            with txl.if_(cooperative_count <= txl.uint32(12)):
                                with txl.then_():
                                    cooperative_left = txl.local_scalar("uint32", init=strong_mask)
                                    with txl.while_(cooperative_left != txl.uint32(0)):
                                        cooperative_channel = txl.local_scalar(
                                            "int32", init=txl.int32(0)
                                        )
                                        cooperative_valid = txl.local_scalar("bool", init=False)
                                        for group in range(4):
                                            cooperative_bit = txl.local_scalar("uint32")
                                            txl.ptx.bfind.u32(cooperative_bit, cooperative_left)
                                            txl.assign(
                                                cooperative_channel,
                                                txl.Select(
                                                    (lane // 8) == group,
                                                    txl.cast(cooperative_bit & txl.uint32(31), "int32"),
                                                    cooperative_channel,
                                                ),
                                            )
                                            txl.assign(
                                                cooperative_valid,
                                                cooperative_valid
                                                | (
                                                    ((lane // 8) == group)
                                                    & (cooperative_left != txl.uint32(0))
                                                ),
                                            )
                                            txl.assign(
                                                cooperative_left,
                                                cooperative_left
                                                & ~(
                                                    txl.uint32(1) << (cooperative_bit & txl.uint32(31))
                                                ),
                                            )
                                        cooperative_row = row0 + (lane % 8) * 4
                                        cooperative_x = quad * 32 + cooperative_channel

                                        def cooperative_ptr(base, token_row):
                                            return TT[base + (token_row >> 4)].ptr_to(
                                                4 * (token_row & 15) + quad, 2 * cooperative_channel
                                            )

                                        with txl.if_(cooperative_valid), txl.then_():
                                            cooperative_qe = txl.alloc_local([4], "float32")
                                            cooperative_kp = txl.alloc_local([4], "float32")
                                            cooperative_kf = txl.alloc_local([4], "float32")
                                            cooperative_decay = txl.alloc_local([4], "float32")
                                            for e in range(4):
                                                txl.assign(cooperative_qe[e], txl.float32(0.0))
                                                txl.assign(cooperative_kp[e], txl.float32(0.0))
                                                txl.assign(cooperative_kf[e], txl.float32(0.0))
                                                txl.assign(cooperative_decay[e], txl.float32(1.0))
                                            cooperative_j = txl.local_scalar(
                                                "int32",
                                                init=txl.min(cooperative_row + txl.int32(4 - 1), last),
                                            )
                                            with txl.while_(
                                                (cooperative_j >= txl.int32(0))
                                                & (cooperative_decay[0] != txl.float32(0.0))
                                                & (cooperative_j >= cooperative_row)
                                            ):
                                                cooperative_alpha = txl.local_scalar("float32")
                                                cooperative_word = txl.local_scalar("uint32")
                                                txl.ptx.ld.shared.f32(
                                                    cooperative_alpha,
                                                    cooperative_ptr(12, cooperative_j),
                                                )
                                                txl.ptx.ld.shared.b32(
                                                    cooperative_word, cooperative_ptr(16, cooperative_j)
                                                )
                                                for e in range(4):
                                                    cooperative_aq = _load_bf16_f32(
                                                        TT[T5].ptr_to(
                                                            cooperative_row + e, cooperative_j
                                                        ),
                                                        shared=True,
                                                    )
                                                    cooperative_ak = _load_bf16_f32(
                                                        TT[T5 + 1].ptr_to(
                                                            cooperative_row + e, cooperative_j
                                                        ),
                                                        shared=True,
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        cooperative_qe[e],
                                                        hi(cooperative_word) * cooperative_decay[e],
                                                        txl.Select(
                                                            cooperative_j == cooperative_row + e,
                                                            txl.float32(0.0),
                                                            cooperative_aq,
                                                        ),
                                                        cooperative_qe[e],
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        cooperative_kp[e],
                                                        hi(cooperative_word) * cooperative_decay[e],
                                                        cooperative_ak,
                                                        cooperative_kp[e],
                                                    )
                                                    txl.assign(
                                                        cooperative_decay[e],
                                                        cooperative_decay[e]
                                                        * txl.Select(
                                                            cooperative_j <= cooperative_row + e,
                                                            cooperative_alpha,
                                                            txl.float32(1.0),
                                                        ),
                                                    )
                                                txl.assign(cooperative_j, cooperative_j - txl.int32(1))
                                            with txl.while_(
                                                (cooperative_j >= txl.int32(0))
                                                & (cooperative_decay[0] != txl.float32(0.0))
                                            ):
                                                cooperative_alpha = txl.local_scalar("float32")
                                                cooperative_word = txl.local_scalar("uint32")
                                                txl.ptx.ld.shared.f32(
                                                    cooperative_alpha,
                                                    cooperative_ptr(12, cooperative_j),
                                                )
                                                txl.ptx.ld.shared.b32(
                                                    cooperative_word, cooperative_ptr(16, cooperative_j)
                                                )
                                                for e in range(4):
                                                    cooperative_aq = _load_bf16_f32(
                                                        TT[T5].ptr_to(
                                                            cooperative_row + e, cooperative_j
                                                        ),
                                                        shared=True,
                                                    )
                                                    cooperative_ak = _load_bf16_f32(
                                                        TT[T5 + 1].ptr_to(
                                                            cooperative_row + e, cooperative_j
                                                        ),
                                                        shared=True,
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        cooperative_qe[e],
                                                        hi(cooperative_word) * cooperative_decay[e],
                                                        cooperative_aq,
                                                        cooperative_qe[e],
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        cooperative_kp[e],
                                                        hi(cooperative_word) * cooperative_decay[e],
                                                        cooperative_ak,
                                                        cooperative_kp[e],
                                                    )
                                                    txl.assign(
                                                        cooperative_decay[e],
                                                        cooperative_decay[e] * cooperative_alpha,
                                                    )
                                                txl.assign(cooperative_j, cooperative_j - txl.int32(1))
                                            for e in range(4):
                                                txl.assign(cooperative_decay[e], txl.float32(1.0))
                                            txl.assign(cooperative_j, cooperative_row)
                                            with txl.while_(
                                                (cooperative_j < rows)
                                                & (cooperative_decay[4 - 1] != txl.float32(0.0))
                                                & (cooperative_j < cooperative_row + txl.int32(4))
                                            ):
                                                cooperative_alpha = txl.local_scalar("float32")
                                                cooperative_word = txl.local_scalar("uint32")
                                                txl.ptx.ld.shared.f32(
                                                    cooperative_alpha,
                                                    cooperative_ptr(12, cooperative_j),
                                                )
                                                txl.ptx.ld.shared.b32(
                                                    cooperative_word, cooperative_ptr(16, cooperative_j)
                                                )
                                                for e in range(4):
                                                    txl.assign(
                                                        cooperative_decay[e],
                                                        cooperative_decay[e]
                                                        * txl.Select(
                                                            cooperative_j > cooperative_row + e,
                                                            cooperative_alpha,
                                                            txl.float32(1.0),
                                                        ),
                                                    )
                                                    cooperative_aq = _load_bf16_f32(
                                                        TT[T5].ptr_to(
                                                            cooperative_j, cooperative_row + e
                                                        ),
                                                        shared=True,
                                                    )
                                                    cooperative_ak = _load_bf16_f32(
                                                        TT[T5 + 1].ptr_to(
                                                            cooperative_j, cooperative_row + e
                                                        ),
                                                        shared=True,
                                                    )
                                                    cooperative_term = txl.local_scalar("float32")
                                                    txl.ptx.fma.rn.f32(
                                                        cooperative_term,
                                                        lo(cooperative_word) * scale,
                                                        txl.Select(
                                                            cooperative_j == cooperative_row + e,
                                                            txl.float32(0.0),
                                                            cooperative_aq,
                                                        ),
                                                        hi(cooperative_word)
                                                        * s_beta_row(cooperative_j)
                                                        * cooperative_ak,
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        cooperative_kf[e],
                                                        cooperative_term,
                                                        cooperative_decay[e],
                                                        cooperative_kf[e],
                                                    )
                                                txl.assign(cooperative_j, cooperative_j + txl.int32(1))
                                            with txl.while_(
                                                (cooperative_j < rows)
                                                & (cooperative_decay[4 - 1] != txl.float32(0.0))
                                            ):
                                                cooperative_alpha = txl.local_scalar("float32")
                                                cooperative_word = txl.local_scalar("uint32")
                                                txl.ptx.ld.shared.f32(
                                                    cooperative_alpha,
                                                    cooperative_ptr(12, cooperative_j),
                                                )
                                                txl.ptx.ld.shared.b32(
                                                    cooperative_word, cooperative_ptr(16, cooperative_j)
                                                )
                                                for e in range(4):
                                                    txl.assign(
                                                        cooperative_decay[e],
                                                        cooperative_decay[e] * cooperative_alpha,
                                                    )
                                                    cooperative_aq = _load_bf16_f32(
                                                        TT[T5].ptr_to(
                                                            cooperative_j, cooperative_row + e
                                                        ),
                                                        shared=True,
                                                    )
                                                    cooperative_ak = _load_bf16_f32(
                                                        TT[T5 + 1].ptr_to(
                                                            cooperative_j, cooperative_row + e
                                                        ),
                                                        shared=True,
                                                    )
                                                    cooperative_term = txl.local_scalar("float32")
                                                    txl.ptx.fma.rn.f32(
                                                        cooperative_term,
                                                        lo(cooperative_word) * scale,
                                                        cooperative_aq,
                                                        hi(cooperative_word)
                                                        * s_beta_row(cooperative_j)
                                                        * cooperative_ak,
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        cooperative_kf[e],
                                                        cooperative_term,
                                                        cooperative_decay[e],
                                                        cooperative_kf[e],
                                                    )
                                                txl.assign(cooperative_j, cooperative_j + txl.int32(1))
                                            for e in range(4):
                                                txl.ptx.st.shared.f32(
                                                    cooperative_ptr(0, cooperative_row + e),
                                                    cooperative_qe[e] * scale,
                                                )
                                                txl.ptx.st.shared.f32(
                                                    cooperative_ptr(4, cooperative_row + e),
                                                    cooperative_kp[e],
                                                )
                                                txl.ptx.st.shared.f32(
                                                    cooperative_ptr(20, cooperative_row + e),
                                                    cooperative_kf[e],
                                                )
                                with txl.else_():
                                    with txl.if_(strong), txl.then_():
                                        with txl.serial(8) as block:
                                            i0 = 4 * block
                                            ti0 = row0 + i0
                                            qe = txl.alloc_local([4], "float32")
                                            kp = txl.alloc_local([4], "float32")
                                            kf = txl.alloc_local([4], "float32")
                                            decay = txl.alloc_local([4], "float32")
                                            for e in range(4):
                                                txl.assign(qe[e], txl.float32(0.0))
                                                txl.assign(kp[e], txl.float32(0.0))
                                                txl.assign(kf[e], txl.float32(0.0))
                                                txl.assign(decay[e], txl.float32(1.0))
                                            j = txl.local_scalar(
                                                "int32", init=txl.min(ti0 + txl.int32(3), last)
                                            )
                                            # With alpha in [0, 1], the earliest row is last to
                                            # underflow in this direction. Only skip exact zeros.
                                            with txl.while_(
                                                (j >= txl.int32(0))
                                                & (decay[0] != txl.float32(0.0))
                                                & (j >= ti0)
                                            ):
                                                alpha = txl.local_scalar("float32")
                                                word = txl.local_scalar("uint32")
                                                txl.ptx.ld.shared.f32(alpha, cached_ptr(12, j))
                                                txl.ptx.ld.shared.b32(word, cached_ptr(16, j))
                                                for e in range(4):
                                                    aq = _load_bf16_f32(
                                                        TT[T5].ptr_to(ti0 + e, j), shared=True
                                                    )
                                                    ak = _load_bf16_f32(
                                                        TT[T5 + 1].ptr_to(ti0 + e, j), shared=True
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        qe[e],
                                                        hi(word) * decay[e],
                                                        txl.Select(j == ti0 + e, txl.float32(0.0), aq),
                                                        qe[e],
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        kp[e], hi(word) * decay[e], ak, kp[e]
                                                    )
                                                    txl.assign(
                                                        decay[e],
                                                        decay[e]
                                                        * txl.Select(
                                                            j <= ti0 + e, alpha, txl.float32(1.0)
                                                        ),
                                                    )
                                                txl.assign(j, j - txl.int32(1))
                                            with txl.while_(
                                                (j >= txl.int32(0)) & (decay[0] != txl.float32(0.0))
                                            ):
                                                alpha = txl.local_scalar("float32")
                                                word = txl.local_scalar("uint32")
                                                txl.ptx.ld.shared.f32(alpha, cached_ptr(12, j))
                                                txl.ptx.ld.shared.b32(word, cached_ptr(16, j))
                                                for e in range(4):
                                                    aq = _load_bf16_f32(
                                                        TT[T5].ptr_to(ti0 + e, j), shared=True
                                                    )
                                                    ak = _load_bf16_f32(
                                                        TT[T5 + 1].ptr_to(ti0 + e, j), shared=True
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        qe[e], hi(word) * decay[e], aq, qe[e]
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        kp[e], hi(word) * decay[e], ak, kp[e]
                                                    )
                                                    txl.assign(decay[e], decay[e] * alpha)
                                                txl.assign(j, j - txl.int32(1))
                                            for e in range(4):
                                                txl.assign(decay[e], txl.float32(1.0))
                                            txl.assign(j, ti0)
                                            # In the forward direction the latest row is last.
                                            with txl.while_(
                                                (j < rows)
                                                & (decay[3] != txl.float32(0.0))
                                                & (j < ti0 + txl.int32(4))
                                            ):
                                                alpha = txl.local_scalar("float32")
                                                word = txl.local_scalar("uint32")
                                                txl.ptx.ld.shared.f32(alpha, cached_ptr(12, j))
                                                txl.ptx.ld.shared.b32(word, cached_ptr(16, j))
                                                for e in range(4):
                                                    txl.assign(
                                                        decay[e],
                                                        decay[e]
                                                        * txl.Select(
                                                            j > ti0 + e, alpha, txl.float32(1.0)
                                                        ),
                                                    )
                                                    aq = _load_bf16_f32(
                                                        TT[T5].ptr_to(j, ti0 + e), shared=True
                                                    )
                                                    ak = _load_bf16_f32(
                                                        TT[T5 + 1].ptr_to(j, ti0 + e), shared=True
                                                    )
                                                    term = txl.local_scalar("float32")
                                                    txl.ptx.fma.rn.f32(
                                                        term,
                                                        lo(word) * scale,
                                                        txl.Select(j == ti0 + e, txl.float32(0.0), aq),
                                                        hi(word) * s_beta_row(j) * ak,
                                                    )
                                                    txl.ptx.fma.rn.f32(kf[e], term, decay[e], kf[e])
                                                txl.assign(j, j + txl.int32(1))
                                            with txl.while_((j < rows) & (decay[3] != txl.float32(0.0))):
                                                alpha = txl.local_scalar("float32")
                                                word = txl.local_scalar("uint32")
                                                txl.ptx.ld.shared.f32(alpha, cached_ptr(12, j))
                                                txl.ptx.ld.shared.b32(word, cached_ptr(16, j))
                                                for e in range(4):
                                                    txl.assign(decay[e], decay[e] * alpha)
                                                    aq = _load_bf16_f32(
                                                        TT[T5].ptr_to(j, ti0 + e), shared=True
                                                    )
                                                    ak = _load_bf16_f32(
                                                        TT[T5 + 1].ptr_to(j, ti0 + e), shared=True
                                                    )
                                                    term = txl.local_scalar("float32")
                                                    txl.ptx.fma.rn.f32(
                                                        term,
                                                        lo(word) * scale,
                                                        aq,
                                                        hi(word) * s_beta_row(j) * ak,
                                                    )
                                                    txl.ptx.fma.rn.f32(kf[e], term, decay[e], kf[e])
                                                txl.assign(j, j + txl.int32(1))
                                            for e in range(4):
                                                txl.ptx.st.shared.f32(
                                                    extra_ptr(0, i0 + e), qe[e] * scale
                                                )
                                                txl.ptx.st.shared.f32(extra_ptr(4, i0 + e), kp[e])
                                                txl.ptx.st.shared.f32(extra_ptr(20, i0 + e), kf[e])
                            txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))
                            txl.ptx[FENCE_ASYNC]()
                            with txl.if_(strong), txl.then_():
                                mk.give(l_mid_free, 0, at=(0,), owns=own_mid())

                        with txl.if_(state_strong & txl.Not(strong)), txl.then_():
                            mk.give(l_mid_free, 0, at=(0,), owns=own_mid())

                        txl.ptx[FENCE_ASYNC]()
                        txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))
                        with txl.if_(lane == txl.int32(0)), txl.then_():
                            # The dO stage, and with the residuals dAqk/dAkk, to the loader's next cycle.
                            mk.give(l_intra_free, 0, at=(0,), arrival_count=32,
                                    owns=(tt(S_DO, S_DO + 2), tt(ST_G, ST_G + 2, keep=rsd)))
                        dgk_k2 = txl.local_scalar(
                            "uint64", init=txl.cuda.make_float2(txl.float32(0.0), txl.float32(0.0))
                        )

                        def q_loads(b, base):
                            ld8(acc, S4 + wg * 32 + 8 * b, base)

                        def k_loads(b, base):
                            ld4(acc, S5 + wg * 32 + 4 * b, base + 0)
                            ld4(acc, S6 + wg * 32 + 4 * b, base + 4)
                            ld4(acc, S3 + wg * 32 + 4 * b, base + 8)

                        def emit_group_output(b, vals, tm_col, out, obase):
                            """dq/dk for 8 tokens of this channel: accumulate over the head group in TMEM."""
                            if G > 1:
                                with txl.if_(gi > txl.int32(0)), txl.then_():
                                    ld8(oq, tm_col + wg * 32 + 8 * b)
                                    txl.ptx[WAIT_LD]()
                                    for e in range(8):
                                        txl.assign(vals[e], vals[e] + oq[e])
                            with txl.if_(gi == txl.int32(G - 1)):
                                with txl.then_():
                                    for e in range(8):
                                        i = 8 * b + e
                                        with txl.if_(row0 + txl.int32(i) < rows), txl.then_():
                                            txl.ptx["st.global.L1::no_allocate.f32"](
                                                out.ptr_to([obase + txl.int64(i * HQK)]), vals[e]
                                            )
                                if G > 1:
                                    with txl.else_():
                                        st8(tm_col + wg * 32 + 8 * b, vals)
                                        txl.ptx[WAIT_ST]()

                        def add_diagonal(dst, i, inputs):
                            with txl.if_(diagonal_needed), txl.then_():
                                diagonal = txl.alloc_local([2], "float32")
                                txl.ptx["ld.shared.v2.f32"](
                                    diagonal[0], diagonal[1], s_beta1.ptr_to([0, row0 + i])
                                )
                                txl.ptx["fma.rn.f32x2"](
                                    dst,
                                    txl.cuda.make_float2(lo(inputs), hi(inputs)),
                                    txl.cuda.make_float2(diagonal[0], diagonal[1]),
                                    dst,
                                )

                        def epilogue(stable):
                            pair0 = txl.local_scalar("uint64")
                            pair1 = txl.local_scalar("uint64")
                            pair2 = txl.local_scalar("uint64")
                            pair3 = txl.local_scalar("uint64")
                            pair4 = txl.local_scalar("uint64")
                            pair5 = txl.local_scalar("uint64")
                            q_loads(0, 0)
                            txl.ptx[WAIT_LD]()
                            for b in range(4):
                                ab = 8 * (b % 2)
                                if b < 3:
                                    q_loads(b + 1, 8 * ((b + 1) % 2))
                                for p in range(4):
                                    i = 8 * b + 2 * p
                                    txl.ptx["mul.rn.f32x2"](
                                        pair1,
                                        txl.cuda.make_float2(
                                            txl.cuda.float2_x(egcw[i >> 1]),
                                            txl.cuda.float2_y(egcw[i >> 1]),
                                        ),
                                        txl.cuda.make_float2(scale, scale),
                                    )
                                    txl.ptx["mul.rn.f32x2"](
                                        pair0,
                                        txl.cuda.make_float2(acc[ab + 2 * p], acc[ab + 2 * p + 1]),
                                        pair1,
                                    )
                                    if stable:
                                        with txl.if_(strong), txl.then_():
                                            txl.ptx.ld.shared.f32(t0, extra_ptr(0, i))
                                            txl.ptx.ld.shared.f32(t1, extra_ptr(0, i + 1))
                                            txl.ptx["add.rn.f32x2"](
                                                pair0, pair0, txl.cuda.make_float2(t0, t1)
                                            )
                                    txl.ptx["mul.rn.f32x2"](
                                        pair1,
                                        txl.cuda.make_float2(lo(qc[i >> 1]), hi(qc[i >> 1])),
                                        pair0,
                                    )
                                    txl.assign(dgv[i], txl.cuda.float2_x(pair1))
                                    txl.assign(dgv[i + 1], txl.cuda.float2_y(pair1))
                                    add_diagonal(pair0, i, kc[i >> 1])
                                    txl.assign(ok8[2 * p], txl.cuda.float2_x(pair0))
                                    txl.assign(ok8[2 * p + 1], txl.cuda.float2_y(pair0))
                                emit_group_output(b, ok8, TM_ADQ, dq, xq_base)
                                if b < 3:
                                    txl.ptx[WAIT_LD]()
                            phase("w-dkt")
                            # Without the residuals S3, S6 and T1-DVB; with them they came with dq2_done.
                            twait("dkt_done", (tmem(S3, S3 + 64, keep=txl.Not(rsd)), tmem(S6, S6 + 64, keep=txl.Not(rsd)),
                                               tt(T1, DVB + 2, keep=txl.Not(rsd))))
                            phase("epi-k")
                            dbx = 2 * wg
                            k_loads(0, 0)
                            txl.ptx[WAIT_LD]()
                            for b in range(8):
                                ab = 12 * (b % 2)
                                if b < 7:
                                    k_loads(b + 1, 12 * ((b + 1) % 2))
                                for p in range(2):
                                    i = 4 * b + 2 * p
                                    # Keep each reciprocal at its key-gradient use;
                                    # retaining 32 across dq output adds local traffic.
                                    intra_inverse_a = txl.local_scalar("float32")
                                    intra_inverse_b = txl.local_scalar("float32")
                                    if stable:
                                        rcp(intra_inverse_a, txl.cuda.float2_x(egcw[i >> 1]))
                                        rcp(intra_inverse_b, txl.cuda.float2_y(egcw[i >> 1]))
                                    else:
                                        txl.ptx.rcp.approx.ftz.f32(
                                            intra_inverse_a, txl.cuda.float2_x(egcw[i >> 1])
                                        )
                                        txl.ptx.rcp.approx.ftz.f32(
                                            intra_inverse_b, txl.cuda.float2_y(egcw[i >> 1])
                                        )
                                    txl.assign(
                                        pair0, txl.cuda.make_float2(intra_inverse_a, intra_inverse_b)
                                    )
                                    txl.assign(
                                        pair1, txl.cuda.make_float2(lo(kc[i >> 1]), hi(kc[i >> 1]))
                                    )
                                    state_decay(t0, i, txl.cuda.float2_x(egcw[i >> 1]))
                                    state_decay(t1, i + 1, txl.cuda.float2_y(egcw[i >> 1]))
                                    state_pair = txl.local_scalar("uint64")
                                    txl.ptx["mul.rn.f32x2"](
                                        state_pair,
                                        txl.cuda.make_float2(acc[ab + 2 * p], acc[ab + 2 * p + 1]),
                                        txl.cuda.make_float2(t0, t1),
                                    )
                                    txl.ptx["fma.rn.f32x2"](
                                        pair2,
                                        txl.cuda.make_float2(
                                            acc[ab + 8 + 2 * p], acc[ab + 8 + 2 * p + 1]
                                        ),
                                        pair0,
                                        state_pair,
                                    )
                                    txl.ptx["mul.rn.f32x2"](
                                        pair3,
                                        txl.cuda.make_float2(
                                            acc[ab + 4 + 2 * p], acc[ab + 4 + 2 * p + 1]
                                        ),
                                        txl.cuda.make_float2(
                                            txl.cuda.float2_x(egcw[i >> 1]),
                                            txl.cuda.float2_y(egcw[i >> 1]),
                                        ),
                                    )
                                    if stable:
                                        with txl.if_(strong), txl.then_():
                                            txl.ptx.ld.shared.f32(t0, extra_ptr(20, i))
                                            txl.ptx.ld.shared.f32(t1, extra_ptr(20, i + 1))
                                            txl.ptx["add.rn.f32x2"](
                                                pair2, pair2, txl.cuda.make_float2(t0, t1)
                                            )
                                            txl.ptx.ld.shared.f32(t0, extra_ptr(4, i))
                                            txl.ptx.ld.shared.f32(t1, extra_ptr(4, i + 1))
                                            txl.ptx["add.rn.f32x2"](
                                                pair3, pair3, txl.cuda.make_float2(t0, t1)
                                            )
                                    txl.ptx["mul.rn.f32x2"](pair4, pair1, pair3)
                                    txl.ptx.st.shared.f32(
                                        TT[dbx + (i >> 4)].ptr_to(4 * (i & 15) + quad, 2 * lane),
                                        txl.cuda.float2_x(pair4),
                                    )
                                    txl.ptx.st.shared.f32(
                                        TT[dbx + ((i + 1) >> 4)].ptr_to(
                                            4 * ((i + 1) & 15) + quad, 2 * lane
                                        ),
                                        txl.cuda.float2_y(pair4),
                                    )
                                    txl.ptx["mul.rn.f32x2"](pair5, pair1, state_pair)
                                    txl.ptx["add.rn.f32x2"](dgk_k2, dgk_k2, pair5)
                                    txl.ptx["mul.rn.f32x2"](
                                        pair3,
                                        pair3,
                                        txl.cuda.make_float2(
                                            s_beta_row(row0 + i), s_beta_row(row0 + i + 1)
                                        ),
                                    )
                                    txl.ptx["add.rn.f32x2"](pair5, pair2, pair3)
                                    add_diagonal(pair5, i, qc[i >> 1])
                                    txl.assign(ok8[4 * (b % 2) + 2 * p], txl.cuda.float2_x(pair5))
                                    txl.assign(ok8[4 * (b % 2) + 2 * p + 1], txl.cuda.float2_y(pair5))
                                    txl.ptx["sub.rn.f32x2"](pair3, pair3, pair2)
                                    txl.ptx["fma.rn.f32x2"](
                                        pair5, pair1, pair3, txl.cuda.make_float2(dgv[i], dgv[i + 1])
                                    )
                                    txl.assign(dgv[i], txl.cuda.float2_x(pair5))
                                    txl.assign(dgv[i + 1], txl.cuda.float2_y(pair5))
                                if b % 2 == 1:
                                    emit_group_output(b // 2, ok8, TM_ADK, dk, xq_base)
                                if b < 7:
                                    txl.ptx[WAIT_LD]()

                        with txl.if_(strong_mask != txl.uint32(0)):
                            with txl.then_():
                                epilogue(True)
                            with txl.else_():
                                epilogue(False)
                        dbx = 2 * wg
                        bar_wg()
                        txl.assign(dsum2, dsum_v2)
                        for u in range(8):
                            txl.ptx["ld.shared.v4.f32"](
                                t4[0], t4[1], t4[2], t4[3], TT[dbx + (quad >> 1)].ptr_to(srow, 8 * u)
                            )
                            txl.assign(sum_pair0, txl.cuda.make_float2(t4[0], t4[1]))
                            txl.assign(sum_pair1, txl.cuda.make_float2(t4[2], t4[3]))
                            txl.ptx["add.rn.f32x2"](sum_pair0, sum_pair0, sum_pair1)
                            txl.ptx["add.rn.f32x2"](dsum2, dsum2, sum_pair0)
                        dsum = txl.local_scalar(
                            "float32", init=txl.cuda.float2_x(dsum2) + txl.cuda.float2_y(dsum2)
                        )
                        txl.ptx[FENCE_ASYNC]()
                        # Repair (defect of the original): the epilogue's tcgen05.ld of S3-S6 must be fenced
                        # before the arrive that lets the MMA warp overwrite those columns.
                        txl.ptx[TC_FENCE_BEFORE]()
                        # The H stage (written by the residual or stable pass: W), the S3-S6 columns, T1-DVB.
                        mk.give(l_h_free, 0, at=(0,),
                                owns=(tt(S_H, S_H + 4), tmem(S3, TMEM_COLS), tt(T1, DVB + 2), R(s_beta[par, 0:CHUNK])))
                        for s in (1, 2):
                            r = txl.local_scalar("uint32")
                            txl.ptx.shfl_sync.bfly.b32(
                                r,
                                txl.reinterpret(dsum, ty="uint32"),
                                txl.uint32(s),
                                txl.uint32(0x1F),
                                txl.uint32(0xFFFFFFFF),
                            )
                            txl.assign(dsum, dsum + txl.reinterpret(r, ty="float32"))
                        if not item_only:
                            with txl.if_((tq == txl.int32(0)) & (row0 + ti < rows)), txl.then_():
                                txl.ptx["st.global.L1::no_allocate.f32"](
                                    db.ptr_to(
                                        [(tok0 + txl.cast(row0 + ti, "int64")) * txl.int64(HV) + hv64]
                                    ),
                                    dsum,
                                )

                        txl.assign(dgk_k, txl.cuda.float2_x(dgk_k2) + txl.cuda.float2_y(dgk_k2))
                        phase("cumsum")
                        for i in range(32):
                            txl.assign(
                                dgv[i], txl.Select(row0 + txl.int32(i) < rows, dgv[i], txl.float32(0.0))
                            )

                        tot = txl.alloc_local([16], "float32")
                        for i in range(16):
                            txl.assign(tot[i], dgv[2 * i] + dgv[2 * i + 1])
                        for w in (8, 4, 2, 1):
                            for i in range(w):
                                txl.assign(tot[i], tot[i] + tot[i + w])
                        txl.ptx.st.shared.f32(
                            txl.address_of(s_dgk[wg, x]),
                            dgk + dgk_k + txl.Select(wg == txl.int32(0), txl.float32(0.0), tot[0]),
                        )
                        # The partials to the gate gradient, which reads the other warpgroup's, with what the next cycle
                        # takes back from the launch (records/kda_backward_packed/plan.md).
                        mk.give(l_dg0, 0, at=(0,), owns=gate_handoff())
                        for i in range(30, -1, -1):
                            txl.assign(dgv[i], dgv[i] + dgv[i + 1])
                    with mk.task("c_gate_gradient", cyc):
                        mk.take(l_dg0, 0, at=(0, cyc & txl.int32(1)), owns=gate_handoff())
                        mk.take(launcher, cyc, owns=out_rows(dg_v, hv))
                        txl.ptx.ld.shared.f32(t0, txl.address_of(s_dgk[txl.int32(1) - wg, x]))
                        txl.assign(t1, t0 + dgk + dgk_k)
                        for i in range(32):
                            with txl.if_(row0 + txl.int32(i) < rows), txl.then_():
                                txl.ptx["st.global.L1::no_allocate.f32"](
                                    dg.ptr_to([x_base + txl.int64(i * HVK)]), dgv[i] + t1
                                )
                        mk.give(launcher, cyc, owns=(own_dgk, warp_tmem(TM_ADQ, 32), warp_tmem(TM_ADK, 32), own_diag(True)))
                        phase_end()
                        txl.assign(cyc, cyc + txl.int32(1))
                txl.assign(kk_, kk_ + txl.int32(1))
                txl.assign(cur, work_wait(kk_))
            # Repair (defect of the original): order this warp's last tcgen05.ld before the CTA barrier that
            # precedes the deallocation (PTX tcgen05 memory consistency: wait::ld, then fence::before_thread_sync).
            txl.ptx[TC_FENCE_BEFORE]()

        with auxg:
            with mma:
                tm = tmem_preamble()
                bd1 = txl.alloc_local([1], "uint64")
                zq1 = txl.alloc_local([1], "int32")

                op_kbg_k = Op(bd1, F_KBG, 128, 64, "k")
                op_vb_k = Op(bd1, F_VB, 128, 64, "k")
                op_kg_k = Op(bd1, F_KG, 128, 64, "k")
                op_akk1_k = Op(bd1, F_AKK, 64, 64, "k")
                op_hs_mn = Op(bd1, F_HS, 128, 128, "mn")
                op_w_mn = Op(bd1, F_KBG, 128, 128, "mn")
                op_kraw = Op(bd1, F_KV, 128, 64, "mn")
                op_vraw = Op(bd1, F_KV + 1, 128, 64, "mn")
                ID_T1 = idesc(128, 16, ta=1)
                bdI1 = txl.alloc_local([1], "uint64")
                txl.cuda.tcgen05.encode_matrix_descriptor(
                    txl.address_of(bdI1[0]), s_ident.ptr_to([0]), ldo=8, sdo=16, swizzle=0
                )
                st_kv1 = txl.PipelineState(1, phase=0)
                p1m = txl.local_scalar("int32", init=txl.int32(0))
                SET_UNITS = 2 * UNITS_PER_STAGE

                op_bakk_k = Op(bd1, B_AKK, 64, 64, "k")
                op_bdo_mn = Op(bd1, B_DO, 64, 64, "mn")
                DO2_UNITS = 2 * UNITS_PER_STAGE
                op_baqk_mn = Op(bd1, B_AQK, 64, 64, "mn")
                op_dhb_mn = Op(bd1, B_DHB, 128, 128, "mn")
                op_t2_mn = Op(bd1, B_T2, 128, 128, "mn")
                op_dv2_k = Op(bd1, B_DV2, 128, 64, "k")
                op_qraw = Op(bd1, B_QK, 128, 64, "mn")
                op_kraw_b = Op(bd1, B_QK + 1, 128, 64, "mn")
                st_qk1 = txl.PipelineState(1, phase=0)
                bqm = txl.local_scalar("int32", init=txl.int32(0))
                ID_M128N64 = idesc(128, 64)
                ID_VN = idesc(128, 64, ta=1, tb=1, nb=1)
                ID_HUPD = idesc(128, 128)
                ID_128x64_TATB = idesc(128, 64, ta=1, tb=1)
                ID_128x128_TB = idesc(128, 128, tb=1)
                ID_128x128_NB = idesc(128, 128, nb=1)
                st_tiles = txl.PipelineState(2, phase=0)
                st_akk = txl.PipelineState(2, phase=0)
                st_hs = txl.PipelineState(1, phase=0)
                st_w = txl.PipelineState(2, phase=0)
                st_vn = txl.PipelineState(1, phase=0)
                bcyc = txl.local_scalar("int32", init=txl.int32(0))
                mphase, mphase_end = make_phaser()

                def encode_base():
                    txl.ptx.ld.volatile.shared.s32(zq1[0], txl.address_of(s_tmem[1]))
                    txl.cuda.tcgen05.encode_matrix_descriptor(
                        txl.address_of(bd1[0]),
                        TT[zq1[0]].ptr_to(0, 0),
                        ldo=Op.LBO_BASE,
                        sdo=SBO_UNITS,
                        swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM.value,
                    )

                def kv_transpose(m, nch):
                    """Raw K and V chunk tiles -> channel-major fp32 K^T / V^T in TMEM (eight identity MMAs)."""
                    mphase("fmw-kv")
                    mk.take(l_kv_full, 0, at=(0, st_kv1.phase), owns=tt(F_KV, F_KV + 4))
                    mk.take(l_kv_read, 0, at=(0, (p1m & txl.int32(1)) ^ txl.int32(1)),
                            owns=tmem(TM_KT, TM_VT + 64, keep=m > txl.int32(0)))
                    txl.ptx[TC_FENCE_AFTER]()
                    mphase("fm-kvT")
                    with txl.if_(elected()), txl.then_():
                        for src, dst in ((op_kraw, TM_KT), (op_vraw, TM_VT)):
                            for j in range(4):
                                txl.ptx[MMA_SS](
                                    txl.cast(tm[0] + dst + 16 * j, "uint32"),
                                    src.desc(j),
                                    bdI1[0],
                                    txl.uint32(ID_T1),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.ptx.pred(0),
                                )
                        # The stream's last transposes hand their K/V stage to the compute warps with the
                        # columns (they observe its completion); the others back to the loader.
                        kv_last = m == nch - txl.int32(1)
                        mk.give(l_kvT_done, 0, at=(0,), completion="tcgen05",
                                owns=(tmem(TM_KT, TM_VT + 64), tt(F_KV, F_KV + 4, keep=kv_last)))
                        mk.give(l_kv_empty, 0, at=(0,), completion="tcgen05",
                                owns=tt(F_KV, F_KV + 4, keep=txl.Not(kv_last)))
                    st_kv1.advance()
                    txl.assign(p1m, p1m + txl.int32(1))

                def qk_transpose(m, nch):
                    """Raw q and k chunk tiles -> channel-major fp32 q^T / k^T in TMEM (eight identity MMAs)."""
                    mphase("bmw-qk")
                    qk_first = m == nch - txl.int32(1)
                    mk.take(l_qk_full, 0, at=(0, st_qk1.phase), owns=tt(B_QK, B_QK + 4))
                    mk.take(l_qk_read, 0, at=(0, (bqm & txl.int32(1)) ^ txl.int32(1)),
                            owns=tmem(TM_QT, TM_KTB + 64, keep=txl.Not(qk_first)))
                    txl.ptx[TC_FENCE_AFTER]()
                    mphase("bm-qkT")
                    with txl.if_(elected()), txl.then_():
                        for src, dst in ((op_qraw, TM_QT), (op_kraw_b, TM_KTB)):
                            for j in range(4):
                                txl.ptx[MMA_SS](
                                    txl.cast(tm[0] + dst + 16 * j, "uint32"),
                                    src.desc(j),
                                    bdI1[0],
                                    txl.uint32(ID_T1),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.ptx.pred(0),
                                )
                        # The stream's first transposes also hand over the T1 / kbg columns the compute warps
                        # write; its last, the q/k stage (they observe its completion).
                        qk_last = m == txl.int32(0)
                        mk.give(l_qkT_done, 0, at=(0,), completion="tcgen05",
                                owns=(tmem(TM_QT, TM_KTB + 64), tmem(TM_T1, TM_KB + 64, keep=qk_first),
                                      tt(B_QK, B_QK + 4, keep=qk_last)))
                        mk.give(l_qk_empty, 0, at=(0,), completion="tcgen05",
                                owns=tt(B_QK, B_QK + 4, keep=txl.Not(qk_last)))
                    st_qk1.advance()
                    txl.assign(bqm, bqm + txl.int32(1))

                with txl.while_(cur < num_streams):
                    is_fwd, seq, hv, hq, bos, seq_len, nch = stream_coords(cur)
                    with txl.if_(is_fwd == txl.int32(1)):
                        with txl.then_():
                            encode_base()
                            with mk.task("m_fwd", kk_):
                                mk.take(launcher, kk_, owns=(tmem(TM_W0, TM_KT), tmem(TM_KT, TM_VT + 64), R(s_ident[0:256])))
                                kv_transpose(txl.int32(0), nch)
                                with txl.if_(nch > txl.int32(1)), txl.then_():
                                    kv_transpose(txl.int32(1), nch)
                                with txl.serial(nch) as n:
                                    set_u = txl.local_scalar(
                                        "uint64",
                                        init=txl.cast(n & txl.int32(1), "uint64")
                                        * txl.uint64(SET_UNITS),
                                    )
                                    akk_u = txl.local_scalar(
                                        "uint64",
                                        init=txl.cast(st_akk.stage, "uint64")
                                        * txl.uint64(UNITS_PER_STAGE),
                                    )
                                    dW = (n & txl.int32(1)) * 64
                                    mphase("fmw-tiles")
                                    n1 = n & txl.int32(1)
                                    f_tiles_set = (tt(F_KG + 2 * n1, F_KG + 2 * n1 + 2), tt(F_KBG + 2 * n1, F_KBG + 2 * n1 + 2),
                                                   tt(F_VB + 2 * n1, F_VB + 2 * n1 + 2))
                                    akk_s = txl.cast(akk_u // txl.uint64(UNITS_PER_STAGE), "int32")
                                    akk_stage = tt(F_AKK + akk_s, F_AKK + akk_s + 1)
                                    akk_tail = n + txl.int32(2) >= nch
                                    w_set = (tmem(TM_W0 + dW, TM_W0 + dW + 64), tt(F_KBG + 2 * n1, F_KBG + 2 * n1 + 2))
                                    u_set = (tmem(TM_U0 + dW, TM_U0 + dW + 64), tt(F_VB + 2 * n1, F_VB + 2 * n1 + 2))
                                    mk.take(l_tiles_full, st_tiles.stage, at=(st_tiles.stage, st_tiles.phase), owns=f_tiles_set)
                                    mk.take(l_akk1_full, st_akk.stage, at=(st_akk.stage, st_akk.phase), owns=akk_stage)
                                    txl.ptx[TC_FENCE_AFTER]()
                                    mphase("fm-WU")
                                    with txl.if_(elected()), txl.then_():
                                        mma_chain(
                                            tm,
                                            TM_W0 + dW,
                                            op_kbg_k,
                                            op_akk1_k,
                                            ID_M128N64,
                                            False,
                                            a_units=set_u,
                                            b_units=akk_u,
                                        )
                                        mk.give(l_w_full, st_w.stage, at=(st_w.stage,), completion="tcgen05", owns=w_set)
                                        mma_chain(
                                            tm,
                                            TM_U0 + dW,
                                            op_vb_k,
                                            op_akk1_k,
                                            ID_M128N64,
                                            False,
                                            a_units=set_u,
                                            b_units=akk_u,
                                        )
                                        # The stream's last two Akk stages stay until the state update's commit, which
                                        # the compute warps observe.
                                        mk.give(l_akk1_empty, st_akk.stage, at=(st_akk.stage,), completion="tcgen05",
                                                owns=tt(F_AKK + akk_s, F_AKK + akk_s + 1, keep=txl.Not(akk_tail)))
                                    st_akk.advance()
                                    mphase("fmw-wT")
                                    mk.take(l_w_empty, st_w.stage, at=(st_w.stage, st_w.phase), owns=w_set)
                                    st_w.advance()
                                    mphase("fmw-hs")
                                    mk.take(l_hs_full, st_hs.stage, at=(st_hs.stage, st_hs.phase),
                                            owns=(tmem(TM_H, TM_H + 128), tt(F_HS, F_HS + 4, R)))
                                    txl.ptx[TC_FENCE_AFTER]()
                                    mphase("fm-Vn")
                                    with txl.if_(elected()), txl.then_():
                                        mma_chain(
                                            tm,
                                            TM_U0 + dW,
                                            op_hs_mn,
                                            op_w_mn,
                                            ID_VN,
                                            True,
                                            b_units=set_u,
                                        )
                                        mk.give(l_vn_full, 0, at=(0,), completion="tcgen05",
                                                owns=u_set + (tt(F_HS, F_HS + 4, R),))
                                    st_hs.advance()
                                    mphase("fmw-vnT")
                                    mk.take(l_vn_empty, 0, at=(0, st_vn.phase), owns=u_set)
                                    st_vn.advance()
                                    txl.ptx[TC_FENCE_AFTER]()
                                    mphase("fm-hupd")
                                    with txl.if_(elected()), txl.then_():
                                        mma_chain(
                                            tm,
                                            TM_H,
                                            op_kg_k,
                                            op_vb_k,
                                            ID_HUPD,
                                            True,
                                            a_units=set_u,
                                            b_units=set_u,
                                        )
                                        mk.give(l_tiles_empty, st_tiles.stage, at=(st_tiles.stage,), completion="tcgen05",
                                                owns=f_tiles_set + (tmem(TM_H, TM_H + 128),
                                                                    tt(F_AKK + akk_s, F_AKK + akk_s + 1, keep=akk_tail)))
                                    st_tiles.advance()
                                    with txl.if_(n + txl.int32(2) < nch), txl.then_():
                                        kv_transpose(n + txl.int32(2), nch)
                                    mphase_end()
                                mk.give(launcher, kk_, owns=tmem(TM_W0, TM_KT))
                        with txl.else_():
                            encode_base()
                            with mk.task("m_bwd", kk_):
                                mk.take(launcher, kk_, owns=(tmem(TM_BW, TM_QT), tmem(TM_QT, TM_KB + 64), R(s_ident[0:256])))
                                qk_transpose(nch - txl.int32(1), nch)
                                with txl.serial(nch) as rn:
                                    par = txl.local_scalar("int32", init=bcyc & txl.int32(1))
                                    t1_col = TM_T1 + par * 32
                                    kb_col = TM_KB + par * 32
                                    do_u = txl.local_scalar(
                                        "uint64", init=txl.cast(par, "uint64") * txl.uint64(DO2_UNITS)
                                    )
                                    mphase("bmw-prep")
                                    last_round = rn + txl.int32(1) >= nch
                                    t1_set = tmem(TM_T1 + par * 32, TM_T1 + par * 32 + 32)
                                    kb_set = tmem(TM_KB + par * 32, TM_KB + par * 32 + 32)
                                    do_slot = tt(B_DO + par * 2, B_DO + par * 2 + 2)
                                    mk.take(LMBS["prep_ready"], 0, at=(0, par),
                                            owns=(tt(B_T2, B_T2 + 2), t1_set, kb_set, W(s_bbeta[par, 0:CHUNK])))
                                    mk.take(l_bakk_full, 0, at=(0, par), owns=tt(B_AKK, B_AKK + 1))
                                    txl.ptx[TC_FENCE_AFTER]()
                                    mphase("bm-W")
                                    with txl.if_(elected()), txl.then_():
                                        mma_chain_ta(tm, TM_BW, kb_col, op_bakk_k, ID_M128N64, False)
                                        # The beta slot rides back to the compute warps; the stream's last Akk stage
                                        # too (they observe this commit).
                                        mk.give(LTCS["W_done"], 0, at=(0,), completion="tcgen05",
                                                owns=(tmem(TM_BW, TM_BW + 64), kb_set, W(s_bbeta[par, 0:CHUNK]),
                                                      tt(B_AKK, B_AKK + 1, keep=last_round)))
                                        mk.give(l_bakk_empty, 0, at=(0,), completion="tcgen05",
                                                owns=tt(B_AKK, B_AKK + 1, keep=txl.Not(last_round)))
                                    with txl.if_(rn + txl.int32(1) < nch), txl.then_():
                                        qk_transpose(nch - txl.int32(2) - rn, nch)
                                    mphase("bmw-dhb")
                                    mk.take(LMBS["dhb_ready"], 0, at=(0, par), owns=(tmem(TM_DH, TM_DH + 128), tt(B_DHB, B_DHB + 4, R)))
                                    mk.take(l_baqk_masked, 0, at=(0, par), owns=tt(B_AQK, B_AQK + 1))
                                    mk.take(l_bdo_full, par, at=(par, (bcyc >> 1) & txl.int32(1)), owns=do_slot)
                                    txl.ptx[TC_FENCE_AFTER]()
                                    mphase("bm-dv2")
                                    with txl.if_(elected()), txl.then_():
                                        mma_chain(
                                            tm,
                                            TM_DV2,
                                            op_bdo_mn,
                                            op_baqk_mn,
                                            ID_128x64_TATB,
                                            False,
                                            a_units=do_u,
                                        )
                                        mk.give(l_baqk_empty, 0, at=(0,), completion="tcgen05",
                                                owns=tt(B_AQK, B_AQK + 1, keep=txl.Not(last_round)))
                                        mma_chain(tm, TM_DV2, op_dhb_mn, op_t2_mn, ID_128x64_TATB, True)
                                        mk.give(LTCS["dv2_done"], 0, at=(0,), completion="tcgen05",
                                                owns=(tmem(TM_DV2, TM_DV2 + 64), tt(B_T2, B_T2 + 2), tt(B_DHB, B_DHB + 4, R),
                                                      tt(B_AQK, B_AQK + 1, keep=last_round)))
                                    mphase("bmw-rd")
                                    mk.take(LMBS["wT_ready"], 0, at=(0, par), owns=(tmem(TM_BW, TM_BW + 64), kb_set))
                                    mk.take(LMBS["dv2T_ready"], 0, at=(0, par), owns=(tmem(TM_DV2, TM_DV2 + 64), tt(B_DV2, B_DV2 + 2)))
                                    txl.ptx[TC_FENCE_AFTER]()
                                    mphase("bm-dh")
                                    with txl.if_(elected()), txl.then_():
                                        mma_chain_ta(
                                            tm,
                                            TM_DH,
                                            t1_col,
                                            op_bdo_mn,
                                            ID_128x128_TB,
                                            True,
                                            b_units=do_u,
                                        )
                                        mma_chain_ta(tm, TM_DH, kb_col, op_dv2_k, ID_128x128_NB, True)
                                        mk.give(LTCS["dh_done"], 0, at=(0,), completion="tcgen05",
                                                owns=(tmem(TM_DH, TM_DH + 128), t1_set, kb_set, tt(B_DV2, B_DV2 + 2)))
                                        mk.give(l_do_free, par, at=(par,), completion="tcgen05", owns=do_slot)
                                    mphase_end()
                                    txl.assign(bcyc, bcyc + txl.int32(1))
                                mk.give(launcher, kk_, owns=tmem(TM_BW, TM_QT))
                    # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                    # belong to different Tile occurrences).
                    with mk.task("m_join_arrive", kk_):
                        mk.give(l_bar5, kk_, at=BAR5, owns=())
                    with mk.task("m_join", kk_):
                        m_lo = txl.if_then_else(is_fwd == txl.int32(1), TM_KT, TM_QT)
                        mk.take(l_bar5, kk_, at=BAR5, owns=W((s_tmem, 0, 128, m_lo, TMEM_COLS)))
                        mk.give(launcher, kk_, owns=W((s_tmem, 0, 128, m_lo, TMEM_COLS)))
                    txl.assign(kk_, kk_ + txl.int32(1))
                    txl.assign(cur, work_wait(kk_, free=True))

            with loader:
                with txl.if_(elected()), txl.then_():
                    for m in (q_map, k_map, v_map, g_map, do_map, aqk_map, akk_map, h_map, dh_map):
                        txl.ptx.prefetch.tensormap(txl.address_of(m))
                st_kv = txl.PipelineState(1, phase=1)
                st_akk = txl.PipelineState(2, phase=1)
                st_g = txl.PipelineState(1, phase=1)
                st_qk = txl.PipelineState(1, phase=1)
                st_bg = txl.PipelineState(1, phase=1)
                bcyc = txl.local_scalar("int32", init=txl.int32(0))
                lphase, lphase_end = make_phaser()
                with txl.while_(cur < num_streams):
                    is_fwd, seq, hv, hq, bos, seq_len, nch = stream_coords(cur)
                    bos32 = txl.local_scalar("int32", init=txl.cast(bos, "int32"))
                    two = nch >= txl.int32(2)
                    with txl.if_(is_fwd == txl.int32(1)):
                        with txl.then_():
                            with mk.task("l_fwd", kk_):
                                # Each ring's first round in the stream takes its stage from the launch; so do the
                                # stages the compute warps write first (handed over with the first gate round).
                                akk_lo = txl.if_then_else(two, F_AKK, F_AKK + st_akk.stage)
                                akk_hi = txl.if_then_else(two, F_AKK + 2, F_AKK + st_akk.stage + 1)
                                mk.take(launcher, kk_, owns=(tt(F_KV, F_KV + 4), W(TT.buf[akk_lo:akk_hi]), tt(F_HS, F_VB + 4),
                                                            W(s_beta1[0 : txl.min(nch, txl.int32(2)), 0:CHUNK])))
                                with txl.serial(nch) as n:
                                    tok0 = bos32 + n * txl.int32(CHUNK)
                                    rows = txl.local_scalar("int32", init=chunk_rows(seq_len, n))
                                    later = n > txl.int32(0)
                                    mk.take(l_kv_empty, 0, at=(0, st_kv.phase), owns=tt(F_KV, F_KV + 4, keep=later))
                                    with txl.if_(elected()), txl.then_():
                                        mk.take(launcher, lid(kk_, n), owns=(R(tok_rows(k_v, tok0, CHUNK, hq)),
                                                                             R(tok_rows(v_v, tok0, CHUNK, hv))))
                                        mk.give(l_kv_full, 0, at=(0,), completion="target", tx=KV_BYTES, owns=())
                                        mb = txl.cuda.cvta_generic_to_shared(p_kv.full.ptr_to([0]))
                                        for d0 in (0, 64):
                                            txl.ptx[TMA_LD](
                                                TT[F_KV + txl.int32((d0 // 64) * 2)].ptr_to(0, 0),
                                                txl.address_of(k_map),
                                                txl.int32(d0),
                                                tok0,
                                                hq,
                                                mb,
                                            )
                                            txl.ptx[TMA_LD](
                                                TT[F_KV + txl.int32((d0 // 64) * 2 + 1)].ptr_to(0, 0),
                                                txl.address_of(v_map),
                                                txl.int32(d0),
                                                tok0,
                                                hv,
                                                mb,
                                            )
                                        with txl.if_(n + txl.int32(1) < nch), txl.then_():
                                            for d0 in (0, 64):
                                                txl.ptx[TMA_PREFETCH](
                                                    txl.address_of(k_map),
                                                    txl.int32(d0),
                                                    tok0 + txl.int32(CHUNK),
                                                    hq,
                                                )
                                                txl.ptx[TMA_PREFETCH](
                                                    txl.address_of(v_map),
                                                    txl.int32(d0),
                                                    tok0 + txl.int32(CHUNK),
                                                    hv,
                                                )
                                            for d0 in (0, 32, 64, 96):
                                                txl.ptx[TMA_PREFETCH](
                                                    txl.address_of(g_map),
                                                    txl.int32(d0),
                                                    tok0 + txl.int32(CHUNK),
                                                    hv,
                                                )
                                            txl.ptx[TMA_PREFETCH](
                                                txl.address_of(akk_map),
                                                txl.int32(0),
                                                tok0 + txl.int32(CHUNK),
                                                hv,
                                            )
                                        mk.give(l_kv_full, 0, at=(0,), completion="target", owns=tt(F_KV, F_KV + 4))
                                    st_kv.advance()
                                    mk.take(l_g_empty, 0, at=(0, st_g.phase),
                                            owns=(tt(F_G, F_G + 4, keep=later),
                                                  W(s_beta1[n & txl.int32(1), 0 : keep_hi(n >= txl.int32(2), 0, CHUNK)])))
                                    mk.take(launcher, lid(kk_, n), owns=R(tok_rows(beta_v, tok0, rows, hv)))
                                    with txl.if_(elected()), txl.then_():
                                        mk.take(launcher, lid(kk_, n), owns=R(tok_rows(g_v, tok0, CHUNK, hv)))
                                        mk.give(l_g_full, 0, at=(0,), completion="target", tx=G_BYTES, owns=())
                                        mbg = txl.cuda.cvta_generic_to_shared(p_g.full.ptr_to([0]))
                                        for j in range(4):
                                            txl.ptx[TMA_LD](
                                                TT[F_G + txl.int32(j)].ptr_to(0, 0),
                                                txl.address_of(g_map),
                                                txl.int32(32 * j),
                                                tok0,
                                                hv,
                                                mbg,
                                            )
                                        mk.give(l_g_full, 0, at=(0,), completion="target", owns=tt(F_G, F_G + 4))

                                    bslot = txl.local_scalar("int32", init=n & txl.int32(1))
                                    load_beta_lanes(
                                        lambda t: txl.address_of(s_beta1[bslot, t]), bos, hv, n, rows
                                    )
                                    bl = txl.lane_id()
                                    mk.give(l_g_full, 0, at=(0,),
                                            owns=(W(s_beta1[bslot, bl : bl + 1]), W(s_beta1[bslot, bl + 32 : bl + 33]),
                                                  tt(F_HS, F_HS + 4, keep=n == txl.int32(0)), tt(F_KG, F_VB + 4, keep=n == txl.int32(0))))
                                    st_g.advance()
                                    mk.take(l_akk1_empty, st_akk.stage, at=(st_akk.stage, st_akk.phase),
                                            owns=tt(F_AKK + st_akk.stage, F_AKK + st_akk.stage + 1, keep=n >= txl.int32(2)))
                                    with txl.if_(elected()), txl.then_():
                                        mk.take(launcher, lid(kk_, n), owns=R(tok_rows(akk_v, tok0, CHUNK, hv)))
                                        mk.give(l_akk1_full, st_akk.stage, at=(st_akk.stage,), completion="target", tx=A_BYTES, owns=())
                                        mb2 = txl.cuda.cvta_generic_to_shared(
                                            p_akk1.full.ptr_to([st_akk.stage])
                                        )
                                        txl.ptx[TMA_LD](
                                            TT[F_AKK + st_akk.stage].ptr_to(0, 0),
                                            txl.address_of(akk_map),
                                            txl.int32(0),
                                            tok0,
                                            hv,
                                            mb2,
                                        )
                                        mk.give(l_akk1_full, st_akk.stage, at=(st_akk.stage,), completion="target",
                                                owns=tt(F_AKK + st_akk.stage, F_AKK + st_akk.stage + 1))
                                    st_akk.advance()
                        with txl.else_():
                            with mk.task("l_bwd", kk_):
                                do_lo = txl.if_then_else(two, B_DO, B_DO + (bcyc & txl.int32(1)) * txl.int32(2))
                                do_hi = txl.if_then_else(two, B_DO + 4, B_DO + (bcyc & txl.int32(1)) * txl.int32(2) + 2)
                                sb_lo = txl.if_then_else(two, txl.int32(0), bcyc & txl.int32(1))
                                sb_hi = txl.if_then_else(two, txl.int32(2), (bcyc & txl.int32(1)) + txl.int32(1))
                                mk.take(launcher, kk_, owns=(tt(B_QK, B_QK + 4), W(TT.buf[do_lo:do_hi]), tt(B_G, B_DV2 + 2),
                                                            W(s_bbeta[sb_lo:sb_hi, 0:CHUNK])))
                                with txl.serial(nch) as rn:
                                    n = nch - txl.int32(1) - rn
                                    par = txl.local_scalar("int32", init=bcyc & txl.int32(1))
                                    tok0 = bos32 + n * txl.int32(CHUNK)
                                    rows = txl.local_scalar("int32", init=chunk_rows(seq_len, n))
                                    later = rn > txl.int32(0)

                                    lphase("blw-qk")
                                    mk.take(l_qk_empty, 0, at=(0, st_qk.phase), owns=tt(B_QK, B_QK + 4, keep=later))
                                    lphase("bl-qk")
                                    with txl.if_(elected()), txl.then_():
                                        mk.take(launcher, lid(kk_, rn), owns=(R(tok_rows(q_v, tok0, CHUNK, hq)),
                                                                              R(tok_rows(k_v, tok0, CHUNK, hq))))
                                        mk.give(l_qk_full, 0, at=(0,), completion="target", tx=KV_BYTES, owns=())
                                        mb = txl.cuda.cvta_generic_to_shared(p_qk.full.ptr_to([0]))
                                        for d0 in (0, 64):
                                            txl.ptx[TMA_LD](
                                                TT[B_QK + txl.int32((d0 // 64) * 2)].ptr_to(0, 0),
                                                txl.address_of(q_map),
                                                txl.int32(d0),
                                                tok0,
                                                hq,
                                                mb,
                                            )
                                            txl.ptx[TMA_LD](
                                                TT[B_QK + txl.int32((d0 // 64) * 2 + 1)].ptr_to(0, 0),
                                                txl.address_of(k_map),
                                                txl.int32(d0),
                                                tok0,
                                                hq,
                                                mb,
                                            )
                                        with txl.if_(n > txl.int32(0)), txl.then_():
                                            tokp = tok0 - txl.int32(CHUNK)
                                            for d0 in (0, 64):
                                                txl.ptx[TMA_PREFETCH](
                                                    txl.address_of(q_map), txl.int32(d0), tokp, hq
                                                )
                                                txl.ptx[TMA_PREFETCH](
                                                    txl.address_of(k_map), txl.int32(d0), tokp, hq
                                                )
                                                txl.ptx[TMA_PREFETCH](
                                                    txl.address_of(do_map), txl.int32(d0), tokp, hv
                                                )
                                            for d0 in (0, 32, 64, 96):
                                                txl.ptx[TMA_PREFETCH](
                                                    txl.address_of(g_map), txl.int32(d0), tokp, hv
                                                )
                                            txl.ptx[TMA_PREFETCH](
                                                txl.address_of(aqk_map), txl.int32(0), tokp, hv
                                            )
                                            txl.ptx[TMA_PREFETCH](
                                                txl.address_of(akk_map), txl.int32(0), tokp, hv
                                            )
                                        mk.give(l_qk_full, 0, at=(0,), completion="target", owns=tt(B_QK, B_QK + 4))
                                    st_qk.advance()

                                    lphase("blw-g")
                                    mk.take(l_bg_free, 0, at=(0, st_bg.phase),
                                            owns=(tt(B_G, B_G + 4, keep=later),
                                                  W(s_bbeta[par, 0 : keep_hi(rn >= txl.int32(2), 0, CHUNK)])))
                                    mk.take(launcher, lid(kk_, rn), owns=R(tok_rows(beta_v, tok0, rows, hv)))
                                    lphase("bl-g")
                                    with txl.if_(elected()), txl.then_():
                                        mk.take(launcher, lid(kk_, rn), owns=R(tok_rows(g_v, tok0, CHUNK, hv)))
                                        mk.give(l_bg_full, 0, at=(0,), completion="target", tx=G_BYTES, owns=())
                                        mbg = txl.cuda.cvta_generic_to_shared(b_g_full.ptr_to([0]))
                                        for j in range(4):
                                            txl.ptx[TMA_LD](
                                                TT[B_G + j].ptr_to(0, 0),
                                                txl.address_of(g_map),
                                                txl.int32(32 * j),
                                                tok0,
                                                hv,
                                                mbg,
                                            )
                                        mk.give(l_bg_full, 0, at=(0,), completion="target", owns=tt(B_G, B_G + 4))
                                    load_beta_lanes(
                                        lambda t: txl.address_of(s_bbeta[par, t]), bos, hv, n, rows
                                    )
                                    bl = txl.lane_id()
                                    mk.give(l_bg_full, 0, at=(0,),
                                            owns=(W(s_bbeta[par, bl : bl + 1]), W(s_bbeta[par, bl + 32 : bl + 33]),
                                                  tt(B_T2, B_DV2 + 2, keep=rn == txl.int32(0))))
                                    st_bg.advance()

                                    lphase("blw-do")
                                    do_slot = tt(B_DO + par * 2, B_DO + par * 2 + 2)
                                    with txl.if_(rn > txl.int32(1)), txl.then_():
                                        mk.take(l_do_free, par, at=(par, ((bcyc >> 1) & txl.int32(1)) ^ txl.int32(1)),
                                                owns=do_slot)
                                    lphase("bl-do")
                                    with txl.if_(elected()), txl.then_():
                                        mk.take(launcher, lid(kk_, rn), owns=R(tok_rows(do_v, tok0, CHUNK, hv)))
                                        mk.give(l_bdo_full, par, at=(par,), completion="target", tx=DO_BYTES, owns=())
                                        mbd = txl.cuda.cvta_generic_to_shared(b_bdo_full.ptr_to([par]))
                                        for d0 in (0, 64):
                                            txl.ptx[TMA_LD](
                                                TT[
                                                    B_DO + par * txl.int32(2) + txl.int32(d0 // 64)
                                                ].ptr_to(0, 0),
                                                txl.address_of(do_map),
                                                txl.int32(d0),
                                                tok0,
                                                hv,
                                                mbd,
                                            )
                                        mk.give(l_bdo_full, par, at=(par,), completion="target", owns=do_slot)
                                    lphase("blw-a")
                                    # These depth-one tiles persist across backward streams.
                                    # ``rn`` resets per stream; ``bcyc`` tracks every reuse.
                                    with txl.if_(bcyc > txl.int32(0)), txl.then_():
                                        mk.take(l_baqk_empty, 0, at=(0, par ^ txl.int32(1)), owns=tt(B_AQK, B_AQK + 1, keep=later))
                                    with txl.if_(elected()), txl.then_():
                                        mk.take(launcher, lid(kk_, rn), owns=(R(tok_rows(aqk_v, tok0, CHUNK, hv)),
                                                                              R(tok_rows(akk_v, tok0, CHUNK, hv))))
                                        mk.give(l_baqk_full, 0, at=(0,), completion="target", tx=A_BYTES, owns=())
                                        mb = txl.cuda.cvta_generic_to_shared(b_baqk_full.ptr_to([0]))
                                        txl.ptx[TMA_LD](
                                            TT[B_AQK].ptr_to(0, 0),
                                            txl.address_of(aqk_map),
                                            txl.int32(0),
                                            tok0,
                                            hv,
                                            mb,
                                        )
                                        mk.give(l_baqk_full, 0, at=(0,), completion="target", owns=tt(B_AQK, B_AQK + 1))
                                    with txl.if_(bcyc > txl.int32(0)), txl.then_():
                                        mk.take(l_bakk_empty, 0, at=(0, par ^ txl.int32(1)), owns=tt(B_AKK, B_AKK + 1, keep=later))
                                    with txl.if_(elected()), txl.then_():
                                        mk.give(l_bakk_full, 0, at=(0,), completion="target", tx=A_BYTES, owns=())
                                        mb = txl.cuda.cvta_generic_to_shared(b_bakk_full.ptr_to([0]))
                                        txl.ptx[TMA_LD](
                                            TT[B_AKK].ptr_to(0, 0),
                                            txl.address_of(akk_map),
                                            txl.int32(0),
                                            tok0,
                                            hv,
                                            mb,
                                        )
                                        mk.give(l_bakk_full, 0, at=(0,), completion="target", owns=tt(B_AKK, B_AKK + 1))
                                    lphase_end()
                                    txl.assign(bcyc, bcyc + txl.int32(1))
                    claim_publish(kk_ + txl.int32(1))
                    # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                    # belong to different Tile occurrences).
                    with mk.task("l_join_arrive", kk_):
                        mk.give(l_bar5, kk_, at=BAR5, owns=())
                    with mk.task("l_join", kk_):
                        # What the stream used, back to the loader (and the launch) for the next unit.
                        fw = is_fwd == txl.int32(1)
                        bw = txl.Not(fw)
                        j_akk_lo = txl.if_then_else(two, F_AKK, F_AKK + (st_akk.stage ^ txl.int32(1)))
                        j_akk_hi = txl.if_then_else(fw, txl.if_then_else(two, F_AKK + 2, j_akk_lo + 1), j_akk_lo)
                        j_do_lo = txl.if_then_else(two, B_DO, B_DO + ((bcyc & txl.int32(1)) ^ txl.int32(1)) * txl.int32(2))
                        j_do_hi = txl.if_then_else(bw, txl.if_then_else(two, B_DO + 4, j_do_lo + 2), j_do_lo)
                        j_s1_hi = txl.if_then_else(fw, txl.min(nch, txl.int32(2)), txl.int32(0))
                        j_sb_lo = txl.if_then_else(two, txl.int32(0), (bcyc & txl.int32(1)) ^ txl.int32(1))
                        j_sb_hi = txl.if_then_else(bw, txl.if_then_else(two, txl.int32(2), j_sb_lo + 1), j_sb_lo)
                        l_left = (tt(F_KV, F_KV + 4), W(TT.buf[j_akk_lo:j_akk_hi]), tt(F_HS, F_VB + 4, keep=fw),
                                  W(s_beta1[0:j_s1_hi, 0:CHUNK]), W(TT.buf[j_do_lo:j_do_hi]), tt(B_G, B_DV2 + 2, keep=bw),
                                  W(s_bbeta[j_sb_lo:j_sb_hi, 0:CHUNK]))
                        mk.take(l_bar5, kk_, at=BAR5, owns=l_left)
                        mk.give(launcher, kk_, owns=l_left)
                    txl.assign(kk_, kk_ + txl.int32(1))
                    txl.assign(cur, work_wait(kk_))

            with w10:
                st_hs = txl.PipelineState(1, phase=0)
                bcyc = txl.local_scalar("int32", init=txl.int32(0))
                with txl.while_(cur < num_streams):
                    is_fwd, seq, hv, hq, bos, seq_len, nch = stream_coords(cur)
                    cb = chunk_base(seq)

                    fidx_s = txl.local_scalar("int32", init=seq * txl.int32(HV) + hv)
                    with txl.if_(is_fwd == txl.int32(1)):
                        with txl.then_():
                            with mk.task("s_fwd", kk_):
                                with txl.serial(nch) as n:
                                    egc_n = W(tok_rows(eg_v, bos + txl.cast(n * txl.int32(CHUNK), "int64"),
                                                       chunk_rows(seq_len, n), hv))
                                    mk.take(l_hs_full, st_hs.stage, at=(st_hs.stage, st_hs.phase),
                                            owns=(tt(F_HS, F_HS + 4, R), egc_n))
                                    hs_more = n + txl.int32(1) < nch
                                    with txl.if_(elected()), txl.then_():
                                        txl.ptx[FENCE_ASYNC]()
                                        mk.take(launcher, lid(kk_, n), owns=W(hsnap_v[cb + n, hv]))
                                        idx = (cb + n) * txl.int32(HV) + hv
                                        for d0 in (0, 64):
                                            txl.ptx[TMA_ST](
                                                txl.address_of(h_map),
                                                txl.int32(d0),
                                                txl.int32(0),
                                                idx,
                                                TT[
                                                    F_HS
                                                    + st_hs.stage * txl.int32(4)
                                                    + txl.int32((d0 // 64) * 2)
                                                ].ptr_to(0, 0),
                                            )
                                        txl.ptx[BULK_COMMIT]()
                                        txl.ptx[BULK_WAIT_READ](0)
                                        mk.give(l_hs_empty, st_hs.stage, at=(st_hs.stage,),
                                                owns=tt(F_HS, F_HS + 4, R, keep=hs_more))
                                        mk.give(l_bar5, kk_, at=BAR5, owns=tt(F_HS, F_HS + 4, R, keep=txl.Not(hs_more)))

                                        txl.ptx[BULK_WAIT](0)
                                        txl.ptx["fence.proxy.async.global"]()
                                        # The chunk's snapshot and decay-cache rows, published by the progress flag.
                                        mk.give(l_flags, fidx_s * txl.int32(65536) + n + txl.int32(1),
                                                at=(fidx_s, ep64 + txl.cast(n + txl.int32(1), "int64")),
                                                owns=(W(hsnap_v[cb + n, hv]), egc_n))
                                    st_hs.advance()
                        with txl.else_():
                            with mk.task("s_bwd", kk_):
                                with txl.serial(nch) as rn:
                                    n = nch - txl.int32(1) - rn
                                    par = bcyc & txl.int32(1)
                                    mk.take(LMBS["dhb_ready"], 0, at=(0, par), owns=tt(B_DHB, B_DHB + 4, R))
                                    with txl.if_(elected()), txl.then_():
                                        txl.ptx[FENCE_ASYNC]()
                                        mk.take(launcher, lid(kk_, rn), owns=W(dhsnap_v[cb + n, hv]))
                                        idx = (cb + n) * txl.int32(HV) + hv
                                        for d0 in (0, 64):
                                            txl.ptx[TMA_ST](
                                                txl.address_of(dh_map),
                                                txl.int32(d0),
                                                txl.int32(0),
                                                idx,
                                                TT[B_DHB + txl.int32((d0 // 64) * 2)].ptr_to(0, 0),
                                            )
                                        txl.ptx[BULK_COMMIT]()
                                        txl.ptx[BULK_WAIT_READ](0)
                                        mk.give(l_dhb_stored, 0, at=(0,), owns=tt(B_DHB, B_DHB + 4, R))
                                        txl.ptx[BULK_WAIT](0)
                                        txl.ptx["fence.proxy.async.global"]()
                                        mk.give(l_flags, (num_chains + fidx_s) * txl.int32(65536) + rn + txl.int32(1),
                                                at=(num_chains + fidx_s, ep64 + txl.cast(rn + txl.int32(1), "int64")),
                                                owns=W(dhsnap_v[cb + n, hv]))
                                    txl.assign(bcyc, bcyc + txl.int32(1))
                    with txl.if_(elected()), txl.then_():
                        txl.ptx[BULK_WAIT](0)
                        txl.ptx["fence.proxy.async.global"]()

                    # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                    # belong to different Tile occurrences).
                    with mk.task("s_join_arrive", kk_):
                        mk.give(l_bar5, kk_, at=BAR5, owns=())
                    with mk.task("s_join", kk_):
                        mk.take(l_bar5, kk_, at=BAR5, owns=())
                    txl.assign(kk_, kk_ + txl.int32(1))
                    txl.assign(cur, work_wait(kk_, free=True))

            with w11:
                bcyc = txl.local_scalar("int32", init=txl.int32(0))
                lane = txl.lane_id()
                with txl.while_(cur < num_streams):
                    is_fwd, seq, hv, hq, bos, seq_len, nch = stream_coords(cur)
                    with txl.if_(is_fwd == txl.int32(0)), txl.then_():
                        with mk.task("x_bwd", kk_):
                            with txl.serial(nch) as rn:
                                n = nch - txl.int32(1) - rn
                                par = bcyc & txl.int32(1)
                                rows = txl.local_scalar("int32", init=chunk_rows(seq_len, n))
                                mk.take(l_baqk_full, 0, at=(0, par), owns=tt(B_AQK, B_AQK + 1))

                                for half in range(2):
                                    diag = txl.alloc_local([4], "uint32")
                                    dmat = lane >> txl.int32(3)
                                    dblk = txl.int32(4 * half) + dmat
                                    dptr = TT[B_AQK].ptr_to(
                                        dblk * txl.int32(8) + (lane & txl.int32(7)), dblk * txl.int32(8)
                                    )
                                    txl.ptx["ldmatrix.sync.aligned.m8n8.x4.shared.b16"](
                                        diag[0], diag[1], diag[2], diag[3], dptr
                                    )
                                    drow = lane >> txl.int32(2)
                                    dcol = (lane & txl.int32(3)) * txl.int32(2)
                                    dmask = txl.Select(
                                        dcol > drow,
                                        txl.uint32(0),
                                        txl.Select(
                                            dcol == drow, txl.uint32(0x0000FFFF), txl.uint32(0xFFFFFFFF)
                                        ),
                                    )
                                    for e in range(4):
                                        blk_row = txl.int32(8 * (4 * half + e)) + drow
                                        txl.assign(
                                            diag[e],
                                            txl.Select(blk_row < rows, diag[e] & dmask, txl.uint32(0)),
                                        )
                                    txl.ptx["stmatrix.sync.aligned.m8n8.x4.shared.b16"](
                                        dptr, diag[0], diag[1], diag[2], diag[3]
                                    )
                                for r in range(2):
                                    rowc = lane + txl.int32(32 * r)
                                    for u in range(1, 8):
                                        with txl.if_(txl.int32(8 * u) > rowc), txl.then_():
                                            txl.ptx["st.shared.v4.b32"](
                                                TT[B_AQK].ptr_to(rowc, 8 * u),
                                                txl.uint32(0),
                                                txl.uint32(0),
                                                txl.uint32(0),
                                                txl.uint32(0),
                                            )
                                    with txl.if_(rowc >= rows), txl.then_():
                                        for u in range(0, 8):
                                            txl.ptx["st.shared.v4.b32"](
                                                TT[B_AQK].ptr_to(rowc, 8 * u),
                                                txl.uint32(0),
                                                txl.uint32(0),
                                                txl.uint32(0),
                                                txl.uint32(0),
                                            )
                                txl.ptx[FENCE_ASYNC]()
                                mk.give(l_baqk_masked, 0, at=(0,), owns=tt(B_AQK, B_AQK + 1))
                                txl.assign(bcyc, bcyc + txl.int32(1))
                    # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                    # belong to different Tile occurrences).
                    with mk.task("x_join_arrive", kk_):
                        mk.give(l_bar5, kk_, at=BAR5, owns=())
                    with mk.task("x_join", kk_):
                        mk.take(l_bar5, kk_, at=BAR5, owns=())
                    txl.assign(kk_, kk_ + txl.int32(1))
                    txl.assign(cur, work_wait(kk_, free=True))

            # All four auxiliary warps must synchronize before reallocating.
            txl.ptx.bar.sync(txl.uint32(7), txl.uint32(128))

        with auxg:
            with mma:
                tm = tmem_preamble()
                cyc = txl.local_scalar("int32", init=txl.int32(0))

                def mwait(nm, owns):
                    mk.take(LMB[nm], 0, at=(0, cyc & txl.int32(1)), owns=owns)
                    txl.ptx[TC_FENCE_AFTER]()

                def s4_half(off):
                    """One 16-lane half of each warp quarter of the M=64 accumulator at S4 (lane offset 0 or 16)."""
                    return tuple(W((s_tmem, 32 * q + off, 32 * q + off + 16, S4, S4 + 64)) for q in range(4))

                if HALF_DA_READOUT:
                    da_s, da_q = s4_half(0), s4_half(16)
                else:
                    da_s, da_q = (tmem(S4, S4 + 64),), (tmem(S1, S1 + 64),)

                mphase, mphase_end = make_phaser()
                bd = txl.alloc_local([1], "uint64")
                zq = txl.alloc_local([1], "int32")
                op_T1k = Op(bd, T1, 128, 64, "k")
                op_T2k = Op(bd, T2, 128, 64, "k")
                op_T3k = Op(bd, T3, 128, 64, "k")
                op_residual_k = Op(bd, T6, 128, 64, "k")
                op_residual_q = Op(bd, S_H, 128, 64, "k")
                op_residual_inverse = Op(bd, S_H + 2, 128, 64, "k")
                op_T3mn = Op(bd, T3, 128, 128, "mn")
                op_ZTk = Op(bd, ZT, 128, 64, "k")
                op_ZTmn = Op(bd, ZT, 128, 128, "mn")
                op_dAqk_k = Op(bd, T5, 64, 64, "k")
                op_dAkk_k = Op(bd, T5 + 1, 64, 64, "k")
                op_T6mn = Op(bd, T6, 128, 128, "mn")
                op_dAqk_mn = Op(bd, T5, 64, 64, "mn")
                op_dAm_k = Op(bd, DAM, 64, 64, "k")
                op_X_mn = Op(bd, T6, 64, 64, "mn")
                op_dAkk_mn = Op(bd, T5 + 1, 64, 64, "mn")
                op_DHBk = Op(bd, DHB, 128, 128, "k")
                op_DHBmn = Op(bd, DHB, 128, 128, "mn")
                op_DV2k = Op(bd, DV2, 128, 64, "k")
                op_DV2mn = Op(bd, DV2, 128, 128, "mn")
                op_DVBmn = Op(bd, DVB, 128, 128, "mn")
                op_do_k128 = Op(bd, S_DO, 64, 128, "k")
                op_do_mn64 = Op(bd, S_DO, 64, 64, "mn")
                op_h_k = Op(bd, S_H, 128, 128, "k")
                op_h_mn = Op(bd, S_H, 128, 128, "mn")
                op_aqk_mn = Op(bd, S_AQK, 64, 64, "mn")
                op_akk_k = Op(bd, S_AKK, 64, 64, "k")
                op_akk_mn = Op(bd, S_AKK, 64, 64, "mn")
                ID_128x64 = idesc(128, 64)
                ID_128x64_TATB_NB = idesc(128, 64, ta=1, tb=1, nb=1)
                ID_128x64_TATB = idesc(128, 64, ta=1, tb=1)
                ID_128x64_TB = idesc(128, 64, tb=1)
                ID_128x64_TB_NA = idesc(128, 64, tb=1, na=1)
                ID_64x64_TB = idesc(64, 64, tb=1)
                ID_64x64_TATB = idesc(64, 64, ta=1, tb=1)
                ID_64x64 = idesc(64, 64)

                op_egT = Op(bd, ST_G, 64, 64, "mn")
                op_vT = Op(bd, ST_V, 64, 64, "mn")
                op_qT = Op(bd, ST_Q, 64, 64, "mn")
                op_kT = Op(bd, ST_K, 64, 64, "mn")
                ID_T = idesc(128, 16, ta=1)
                bdI = txl.alloc_local([1], "uint64")
                txl.cuda.tcgen05.encode_matrix_descriptor(
                    txl.address_of(bdI[0]), s_ident.ptr_to([0]), ldo=8, sdo=16, swizzle=0
                )

                item = txl.local_scalar("int32", init=cur - num_streams)
                with txl.while_(cur < total_work):
                    txl.assign(item, cur - num_streams)
                    with txl.serial(G) as gi:
                        par = cyc & txl.int32(1)
                        txl.ptx.ld.volatile.shared.s32(zq[0], txl.address_of(s_tmem[1]))
                        txl.cuda.tcgen05.encode_matrix_descriptor(
                            txl.address_of(bd[0]),
                            TT[zq[0]].ptr_to(0, 0),
                            ldo=Op.LBO_BASE,
                            sdo=SBO_UNITS,
                            swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM.value,
                        )
                        akk_u = txl.local_scalar(
                            "uint64", init=txl.cast(par, "uint64") * txl.uint64(UNITS_PER_STAGE)
                        )
                        mphase("mw-xT")
                        m_first = cyc == txl.int32(0)
                        m_later = txl.Not(m_first)
                        akk_st = tt(S_AKK + par, S_AKK + par + 1)
                        with mk.task("m_cycle", cyc):
                            mk.take(l_in_full, 0, at=(0, par), owns=tt(ST_Q, ST_V + 2))
                            mk.take(l_eg_full, 0, at=(0, par), owns=tt(ST_G, ST_G + 2))

                            mk.take(l_h_free, 0, at=(0, par ^ txl.int32(1)),
                                    owns=(tmem(S3, TMEM_COLS, keep=m_later), tt(T1, DVB + 2, keep=m_later)))
                            mk.take(launcher, cyc, owns=(tmem(S1, S2 + 64), tmem(S3, TMEM_COLS, keep=m_first),
                                                         R(s_ident[0:256])))
                            txl.ptx[TC_FENCE_AFTER]()
                            mphase("m-xT")
                            with txl.if_(elected()), txl.then_():
                                for src, dst in ((op_egT, S1), (op_vT, S2), (op_qT, S3), (op_kT, S4)):
                                    for j in range(4):
                                        txl.ptx[MMA_SS](
                                            txl.cast(tm[0] + dst + 16 * j, "uint32"),
                                            src.desc(j),
                                            bdI[0],
                                            txl.uint32(ID_T),
                                            txl.uint32(0),
                                            txl.uint32(0),
                                            txl.uint32(0),
                                            txl.uint32(0),
                                            txl.ptx.pred(0),
                                        )
                                # The q/k stage goes to the loader (its dH load), the rest to the compute warps.
                                mk.give(LTC["xT_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tt(ST_G, ST_G + 2), tt(ST_Q, ST_V + 2), tmem(S1, S4 + 64),
                                              tt(T1, DVB + 2, keep=m_later)))
                            mphase("mw-early")
                            mwait("t_early", (tt(T1, T3 + 2), tmem(S1, S4 + 64), W(s_dgk[0:2, 0:128])))
                            mk.take(l_akk_full, par, at=(par, (cyc >> 1) & txl.int32(1)), owns=())
                            mk.take(l_akk_masked, par, at=(par, (cyc >> 1) & txl.int32(1)), owns=akk_st)
                            mk.take(l_h_full, 0, at=(0, par), owns=tt(S_H, S_H + 4, R))
                            txl.ptx[TC_FENCE_AFTER]()
                            mphase("m-Z")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S2, op_h_mn, op_T3mn, ID_128x64_TATB_NB, True)
                                mk.give(LTC["Z_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S2, S2 + 64), W(s_dgk[0:2, 0:128])))
                            mphase("mw-aqk")
                            mk.take(l_aqk_masked, 0, at=(0, par), owns=tt(S_AQK, S_AQK + 1))
                            mk.take(l_do_full, 0, at=(0, par), owns=tt(S_DO, S_DO + 2))
                            txl.ptx[TC_FENCE_AFTER]()
                            mphase("m-dvp")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S3, op_do_mn64, op_aqk_mn, ID_128x64_TATB, False)
                                mk.give(l_aqk_empty, 0, at=(0,), completion="tcgen05", owns=tt(S_AQK, S_AQK + 1))
                            mphase("mw-dhb")
                            mk.take(l_dhb_full, 0, at=(0, par), owns=tt(DHB, DHB + 4, R))
                            txl.ptx[TC_FENCE_AFTER]()
                            mphase("m-dv2")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(
                                    tm,
                                    S3,
                                    op_DHBmn,
                                    op_T2k if False else Op(bd, T2, 128, 128, "mn"),
                                    ID_128x64_TATB,
                                    True,
                                )
                                # T2 too: a strong-state channel zeroes its T2 row before dv2T_ready.
                                mk.give(LTC["dv2_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S3, S3 + 64), tt(T2, T2 + 2)))
                            mphase("mw-zT")
                            # The compute warps' read share of DHB comes with zT_ready; both return with dk_done.
                            mwait("zT_ready", (tt(ZT, ZT + 2), tmem(S2, S2 + 64), tt(DHB, DHB + 4, R)))
                            mphase("m-Vn")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S2, op_ZTk, op_akk_k, ID_128x64, False, b_units=akk_u)
                                mk.give(LTC["Vn_done"], 0, at=(0,), completion="tcgen05", owns=tmem(S2, S2 + 64))
                            mphase("mw-dv2T")
                            mwait("dv2T_ready", (tt(DV2, DV2 + 2), tmem(S3, S3 + 64), tt(T2, T2 + 2)))
                            mphase("m-dAs")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S4, op_DV2mn, op_ZTmn, ID_64x64_TATB, False)
                                mk.give(LTC["dAs_done"], 0, at=(0,), completion="tcgen05", owns=da_s + (tt(ZT, ZT + 2),))
                                mma_chain(
                                    tm, S3, op_DV2k, op_akk_mn, ID_128x64_TB, False, b_units=akk_u
                                )
                                mk.give(LTC["dvb_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S3, S3 + 64), tt(DVB, DVB + 2)))
                            mphase("mw-vnT")
                            mwait("vnT_ready", (tt(T6, T6 + 2), tmem(S2, S2 + 64)))
                            mphase("m-dAqk")
                            with txl.if_(elected()), txl.then_():
                                if HALF_DA_READOUT:
                                    mma_chain(
                                        tm, S4 + (16 << 16), op_do_k128, op_T6mn, ID_64x64_TB, False
                                    )
                                else:
                                    mma_chain(tm, S1, op_do_k128, op_T6mn, ID_64x64_TB, False)
                                mk.give(LTC["dAqk_done"], 0, at=(0,), completion="tcgen05", owns=da_q)
                                mma_chain(tm, S5, op_DHBk, op_T6mn, ID_128x64_TB, False)
                                mk.give(LTC["dk_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S5, S5 + 64), tt(DHB, DHB + 4, R), tt(DHB, DHB + 4, R), tt(T6, T6 + 2)))
                            mphase("mw-dAm")
                            mwait("dAm_ready", da_s + (tt(DAM, DAM + 1),))
                            mwait("dAqk_tile_ready", da_q + (tt(T5, T5 + 1),))
                            mphase("m-X")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S1, op_dAm_k, op_akk_k, ID_64x64, False, b_units=akk_u)
                                mk.give(LTC["X_done"], 0, at=(0,), completion="tcgen05", owns=tmem(S1, S1 + 64))
                                mma_chain(tm, S4, op_h_k, op_do_k128, ID_128x64, False)
                                # The dO stage goes on to the compute warps with dq2_done (the stable cache may
                                # overwrite it before the loader's next dO load); this commit hands over nothing.
                                mk.give(l_do_empty, 0, at=(0,), completion="tcgen05", owns=())
                                with txl.if_(txl.Not(range_safe & diagonal_needed)), txl.then_():
                                    mma_chain(tm, S4, op_T2k, op_dAqk_k, ID_128x64, True)
                                with txl.if_(txl.Not(range_safe & diagonal_needed)), txl.then_():
                                    mk.give(LTC["dq2_done"], 0, at=(0,), completion="tcgen05",
                                            owns=(tmem(S4, S4 + 64), tt(S_DO, S_DO + 2)))
                            mphase("mw-dvepi")
                            mwait("dv_epi_done", (tt(DVB, DVB + 2), tmem(S3, S3 + 64)))
                            mphase("m-dwb")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S6, op_h_k, op_DVBmn, ID_128x64_TB_NA, False)
                            mphase("mw-X")
                            mwait("X_ready", (tt(T6, T6 + 2), tmem(S1, S1 + 64)))
                            mphase("m-Y")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(
                                    tm, S2, op_akk_mn, op_X_mn, ID_64x64_TATB, False, a_units=akk_u
                                )
                                # The MMA's last read of the H stage is before here: its read share goes to the compute
                                # warps; with the residual corrections, so do T1-T3, T6, S4 and S6.
                                mk.give(LTC["Y_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S2, S2 + 64), tt(T5 + 1, T5 + 2), tt(S_H, S_H + 4, R),
                                              tt(T1, T3 + 2, keep=rsd), tt(T6, T6 + 2, keep=rsd),
                                              tmem(S4, S4 + 64, keep=rsd), tmem(S6, S6 + 64, keep=rsd)))
                                mk.give(l_akk_empty, par, at=(par,), completion="tcgen05", owns=akk_st)
                            mphase("mw-intra")
                            mwait("intra_ready", (tt(T5 + 1, T5 + 2), tmem(S2, S2 + 64), tt(T1, T3 + 2, keep=rsd),
                                                  tt(T6, T6 + 2, keep=rsd), tmem(S4, S4 + 64, keep=rsd),
                                                  tmem(S6, S6 + 64, keep=rsd), tt(S_H, S_H + 4, keep=rsd)))
                            mphase("m-dkt")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S6, op_T2k, op_dAkk_k, ID_128x64, True)
                                mma_chain(tm, S3, op_T1k, op_dAqk_mn, ID_128x64_TB, False)
                                mma_chain(tm, S3, op_T3k, op_dAkk_mn, ID_128x64_TB, True)
                                with txl.if_(range_safe & diagonal_needed), txl.then_():
                                    mma_chain(tm, S3, op_residual_k, op_dAkk_mn, ID_128x64_TB, True)
                                    mma_chain(tm, S3, op_residual_q, op_dAqk_mn, ID_128x64_TB, True)
                                with txl.if_(range_safe & diagonal_needed), txl.then_():
                                    mma_chain(tm, S4, op_T2k, op_dAqk_k, ID_128x64, True)
                                    mma_chain(tm, S4, op_residual_inverse, op_dAqk_k, ID_128x64, True)
                                    mma_chain(tm, S6, op_residual_inverse, op_dAkk_k, ID_128x64, True)
                                    # With the residuals this commit follows every MMA of the cycle: T1-DVB, dAqk/dAkk
                                    # (TT[8:10]), the dO stage and the H stage go to the compute warps here.
                                    mk.give(LTC["dq2_done"], 0, at=(0,), completion="tcgen05",
                                            owns=(tmem(S4, S4 + 64), tt(S_DO, S_DO + 2), tt(T1, DVB + 2),
                                                  tt(ST_G, ST_G + 2), tt(S_H, S_H + 4), tmem(S3, S3 + 64),
                                                  tmem(S6, S6 + 64)))
                                # Without the residuals S3, S6 and T1-DVB go to the compute warps here, dAqk/dAkk to the
                                # loader with chunk_done; T6 goes to the compute warps' next cycle.
                                nrsd = txl.Not(rsd)
                                mk.give(LTC["dkt_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S3, S3 + 64, keep=nrsd), tmem(S6, S6 + 64, keep=nrsd),
                                              tt(T1, DVB + 2, keep=nrsd)))
                                mk.give(LTC["chunk_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tt(ST_G, ST_G + 2, keep=txl.Not(rsd)), tt(T6, T6 + 2)))
                            mk.give(launcher, cyc, owns=tmem(S1, S2 + 64))
                        mphase_end()
                        txl.assign(cyc, cyc + txl.int32(1))
                    txl.assign(kk_, kk_ + txl.int32(1))
                    txl.assign(cur, work_wait(kk_, free=True))

            with loader:
                with txl.if_(elected()), txl.then_():
                    for m in (q_map, k_map, v_map, eg_map, do_map, aqk_map, akk_map, h_map, dh_map):
                        txl.ptx.prefetch.tensormap(txl.address_of(m))
                cyc = txl.local_scalar("int32", init=txl.int32(0))
                lphase, lphase_end = make_phaser()
                item = txl.local_scalar("int32", init=cur - num_streams)
                with txl.while_(cur < total_work):
                    txl.assign(item, cur - num_streams)
                    c, hq, seq, n, bos, rows, nch_i = item_coords(item)
                    bos32 = txl.local_scalar("int32", init=txl.cast(bos, "int32"))
                    tok0 = txl.local_scalar("int32", init=bos32 + n * txl.int32(CHUNK))

                    lphase("lw-flags")
                    # The retry launch (item_only) has no streams: the native launch published every snapshot and
                    # decay-cache row before it, so its readiness polls are Residual and the chunk's snapshots and
                    # decay-cache rows are launch inputs (taken from the launch below).
                    with contextlib.ExitStack() as l_scope:
                        if not item_only:
                            l_scope.enter_context(mk.task("l_item", item))
                        with txl.if_(elected()), txl.then_():
                            tgt_f = txl.local_scalar(
                                "int64", init=ep64 + txl.cast(n + txl.int32(1), "int64")
                            )
                            tgt_b = txl.local_scalar("int64", init=ep64 + txl.cast(nch_i - n, "int64"))
                            if not item_only:
                                mk.take(launcher, item, owns=R(cu_seqlens[0 : num_seqs + 1]))
                            for gi_ in range(G):
                                fidx = seq * txl.int32(HV) + hq * txl.int32(G) + txl.int32(gi_)
                                hv_g = hq * txl.int32(G) + txl.int32(gi_)
                                if item_only:
                                    flf = txl.local_scalar("int64", init=txl.int64(0))
                                    txl.cuda.wait_until(
                                        flf, flags.ptr_to([fidx]), flf >= tgt_f, scope="gpu"
                                    )
                                    flb = txl.local_scalar("int64", init=txl.int64(0))
                                    txl.cuda.wait_until(
                                        flb, flags.ptr_to([num_chains + fidx]), flb >= tgt_b, scope="gpu"
                                    )
                                else:
                                    # The chunk's forward snapshot and decay-cache rows, then its state-gradient
                                    # snapshot.
                                    mk.take(l_flags, fidx * txl.int32(65536) + n + txl.int32(1), at=(fidx, tgt_f),
                                            owns=(R(hsnap_v[c, hv_g]), R(tok_rows(eg_v, tok0, rows, hv_g))))
                                    mk.take(l_flags, (num_chains + fidx) * txl.int32(65536) + nch_i - n,
                                            at=(num_chains + fidx, tgt_b), owns=R(dhsnap_v[c, hv_g]))

                            with txl.if_(rows < txl.int32(CHUNK)), txl.then_():
                                tgt_1 = txl.local_scalar("int64", init=ep64 + txl.int64(1))
                                s2 = txl.local_scalar("int32", init=seq + txl.int32(1))
                                b2 = txl.local_scalar("int32", init=tok0 + rows)
                                with txl.while_((s2 < num_seqs) & (b2 < tok0 + txl.int32(CHUNK))):
                                    for gi_ in range(G):
                                        if item_only:
                                            fl2 = txl.local_scalar("int64", init=txl.int64(0))
                                            txl.cuda.wait_until(
                                                fl2,
                                                flags.ptr_to(
                                                    [
                                                        s2 * txl.int32(HV)
                                                        + hq * txl.int32(G)
                                                        + txl.int32(gi_)
                                                    ]
                                                ),
                                                fl2 >= tgt_1,
                                                scope="gpu",
                                            )
                                        else:
                                            # The next sequence's first decay-cache rows inside this chunk's 64-row box.
                                            w2 = s2 * txl.int32(HV) + hq * txl.int32(G) + txl.int32(gi_)
                                            b2_64 = txl.cast(b2, "int64")
                                            e2 = txl.min(txl.cast(tok0 + txl.int32(CHUNK), "int64"), cu_seqlens[s2 + 1])
                                            mk.take(l_flags, w2 * txl.int32(65536) + txl.int32(1), at=(w2, tgt_1),
                                                    owns=R(eg_v[b2_64:e2, hq * txl.int32(G) + txl.int32(gi_)]))
                                    _, l2 = seq_len_of(s2)
                                    txl.assign(b2, b2 + l2)
                                    txl.assign(s2, s2 + txl.int32(1))
                        txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))
                        txl.ptx["fence.proxy.async.global"]()
                        lphase_end()
                        if item_only:
                            l_scope.enter_context(mk.task("l_item", item))
                            for gi_ in range(G):
                                hv_g = hq * txl.int32(G) + txl.int32(gi_)
                                mk.take(launcher, item, owns=(R(hsnap_v[c, hv_g]), R(dhsnap_v[c, hv_g]),
                                                              R(tok_rows(eg_v, tok0, CHUNK, hv_g))))
                        with txl.serial(G) as gi:
                            hv = txl.local_scalar("int32", init=hq * txl.int32(G) + gi)
                            par = cyc & txl.int32(1)
                            npar = par ^ txl.int32(1)
                            hidx = c * txl.int32(HV) + hv
                            lphase("lw-mid")
                            l_first = cyc == txl.int32(0)
                            # The CTA's first cycle takes the stages from the launch (the compute warps' first ones go
                            # on with b_in_full); each cycle's beta slot makes a round trip through the launch.
                            mk.take(launcher, cyc, owns=(W(s_beta[par, 0:CHUNK]), tt(ST_G, ST_G + 2, keep=l_first),
                                                         tt(ST_Q, S_AQK + 1, keep=l_first),
                                                         tt(S_AKK + par, S_AKK + par + 1, keep=cyc < txl.int32(2)),
                                                         tt(T1, DV2 + 2, keep=l_first), tt(T6, T6 + 2, keep=l_first),
                                                         W(s_beta1[0, 0 : keep_hi(l_first, 0, CHUNK)])))
                            with txl.if_(cyc > txl.int32(0)), txl.then_():
                                mk.take(l_mid_free, 0, at=(0, npar), owns=tt(ST_Q, ST_V + 2))
                            lphase("l-issue")
                            mk.take(launcher, cyc, owns=R(tok_rows(beta_v, tok0, rows, hv)))
                            with txl.if_(elected()), txl.then_():
                                mk.take(launcher, cyc, owns=(R(tok_rows(q_v, tok0, CHUNK, hq)), R(tok_rows(k_v, tok0, CHUNK, hq)),
                                                             R(tok_rows(v_v, tok0, CHUNK, hv)), R(tok_rows(do_v, tok0, CHUNK, hv)),
                                                             R(tok_rows(aqk_v, tok0, CHUNK, hv)),
                                                             R(tok_rows(akk_v, tok0, CHUNK, hv))))
                                mk.give(l_in_full, 0, at=(0,), completion="target", tx=IN_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_in_full.ptr_to([0]))
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[ST_Q + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(q_map),
                                        txl.int32(d0),
                                        tok0,
                                        hq,
                                        mb,
                                    )
                                    txl.ptx[TMA_LD](
                                        TT[ST_K + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(k_map),
                                        txl.int32(d0),
                                        tok0,
                                        hq,
                                        mb,
                                    )
                                    txl.ptx[TMA_LD](
                                        TT[ST_V + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(v_map),
                                        txl.int32(d0),
                                        tok0,
                                        hv,
                                        mb,
                                    )
                                mk.give(l_in_full, 0, at=(0,), completion="target", owns=tt(ST_Q, ST_V + 2))
                            load_beta_lanes_g(bos, hv, n, rows, par)
                            bl = txl.lane_id()
                            mk.give(l_in_full, 0, at=(0,),
                                    owns=(W(s_beta[par, bl : bl + 1]), W(s_beta[par, bl + 32 : bl + 33]),
                                          tt(T1, DV2 + 2, keep=l_first), tt(T6, T6 + 2, keep=l_first),
                                          W(s_beta1[0, 0 : keep_hi(l_first, 0, CHUNK)])))
                            lphase("lw-chunk")
                            with txl.if_(cyc > txl.int32(0)), txl.then_():
                                # Without the residuals dAqk/dAkk (the next decay-cache stage) come from the MMA here;
                                # with them, and always the dO stage, from the compute warps' stable pass below.
                                mk.take(LTC["chunk_done"], 0, at=(0, npar), owns=tt(ST_G, ST_G + 2, keep=txl.Not(rsd)))
                                # dAqk/dAkk stay live through the stable intra pass.
                                mk.take(l_intra_free, 0, at=(0, npar), owns=(tt(S_DO, S_DO + 2), tt(ST_G, ST_G + 2, keep=rsd)))
                            lphase("l-issue2")
                            with txl.if_(elected()), txl.then_():
                                mk.give(l_eg_full, 0, at=(0,), completion="target", tx=EG_BYTES, owns=())
                                mbe = txl.cuda.cvta_generic_to_shared(b_eg_full.ptr_to([0]))
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[ST_G + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(eg_map),
                                        txl.int32(d0),
                                        tok0,
                                        hv,
                                        mbe,
                                    )
                                mk.give(l_eg_full, 0, at=(0,), completion="target", owns=tt(ST_G, ST_G + 2))
                            with txl.if_(cyc > txl.int32(0)), txl.then_():
                                mk.take(l_do_empty, 0, at=(0, npar), owns=())
                            with txl.if_(elected()), txl.then_():
                                mk.give(l_do_full, 0, at=(0,), completion="target", tx=DO_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_do_full.ptr_to([0]))
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[S_DO + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(do_map),
                                        txl.int32(d0),
                                        tok0,
                                        hv,
                                        mb,
                                    )
                                mk.give(l_do_full, 0, at=(0,), completion="target", owns=tt(S_DO, S_DO + 2))
                            with txl.if_(cyc > txl.int32(0)), txl.then_():
                                # The H stage, both read shares joined by the compute warps (they write it).
                                mk.take(l_h_free, 0, at=(0, npar), owns=(tt(S_H, S_H + 4), W(s_beta[npar, 0:CHUNK])))
                                mk.give(launcher, cyc, owns=W(s_beta[npar, 0:CHUNK]))
                            with txl.if_(elected()), txl.then_():
                                mk.give(l_h_full, 0, at=(0,), completion="target", tx=H_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_h_full.ptr_to([0]))
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[S_H + (d0 // 64) * 2].ptr_to(0, 0),
                                        txl.address_of(h_map),
                                        txl.int32(d0),
                                        txl.int32(0),
                                        hidx,
                                        mb,
                                    )
                                mk.give(l_h_full, 0, at=(0,), completion="target", owns=tt(S_H, S_H + 4))
                            with txl.if_(cyc > txl.int32(0)), txl.then_():
                                mk.take(l_aqk_empty, 0, at=(0, npar), owns=tt(S_AQK, S_AQK + 1))
                            with txl.if_(elected()), txl.then_():
                                mk.give(l_aqk_full, 0, at=(0,), completion="target", tx=A_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_aqk_full.ptr_to([0]))
                                txl.ptx[TMA_LD](
                                    TT[S_AQK].ptr_to(0, 0),
                                    txl.address_of(aqk_map),
                                    txl.int32(0),
                                    tok0,
                                    hv,
                                    mb,
                                )
                                mk.give(l_aqk_full, 0, at=(0,), completion="target", owns=tt(S_AQK, S_AQK + 1))
                            with txl.if_(cyc > txl.int32(1)), txl.then_():
                                mk.take(l_akk_empty, par, at=(par, ((cyc >> 1) & txl.int32(1)) ^ txl.int32(1)),
                                        owns=tt(S_AKK + par, S_AKK + par + 1))
                            with txl.if_(elected()), txl.then_():
                                mk.give(l_akk_full, par, at=(par,), completion="target", tx=A_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_akk_full.ptr_to([par]))
                                txl.ptx[TMA_LD](
                                    TT[S_AKK + par].ptr_to(0, 0),
                                    txl.address_of(akk_map),
                                    txl.int32(0),
                                    tok0,
                                    hv,
                                    mb,
                                )
                                mk.give(l_akk_full, par, at=(par,), completion="target", owns=tt(S_AKK + par, S_AKK + par + 1))

                            lphase("lw-qkfree")
                            mk.take(LTC["xT_done"], 0, at=(0, par), owns=tt(ST_Q, ST_K + 2))
                            with txl.if_(cyc > txl.int32(0)), txl.then_():
                                mk.take(LTC["dk_done"], 0, at=(0, npar), owns=())
                            lphase("l-dhb")
                            with txl.if_(elected()), txl.then_():
                                mk.give(l_dhb_full, 0, at=(0,), completion="target", tx=H_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_dhb_full.ptr_to([0]))
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[DHB + (d0 // 64) * 2].ptr_to(0, 0),
                                        txl.address_of(dh_map),
                                        txl.int32(d0),
                                        txl.int32(0),
                                        hidx,
                                        mb,
                                    )
                                mk.give(l_dhb_full, 0, at=(0,), completion="target", owns=tt(DHB, DHB + 4))

                                with txl.if_(gi + txl.int32(1) < txl.int32(G)):
                                    with txl.then_():
                                        hvn = hv + txl.int32(1)
                                        for tmap in (v_map, do_map, eg_map):
                                            for d0 in (0, 64):
                                                txl.ptx[TMA_PREFETCH](
                                                    txl.address_of(tmap), txl.int32(d0), tok0, hvn
                                                )
                                        txl.ptx[TMA_PREFETCH](
                                            txl.address_of(aqk_map), txl.int32(0), tok0, hvn
                                        )
                                        txl.ptx[TMA_PREFETCH](
                                            txl.address_of(akk_map), txl.int32(0), tok0, hvn
                                        )
                                        for d0 in (0, 64):
                                            txl.ptx[TMA_PREFETCH](
                                                txl.address_of(h_map),
                                                txl.int32(d0),
                                                txl.int32(0),
                                                hidx + txl.int32(1),
                                            )
                                            txl.ptx[TMA_PREFETCH](
                                                txl.address_of(dh_map),
                                                txl.int32(d0),
                                                txl.int32(0),
                                                hidx + txl.int32(1),
                                            )
                            lphase_end()
                            txl.assign(cyc, cyc + txl.int32(1))
                    claim_publish(kk_ + txl.int32(1))
                    txl.assign(kk_, kk_ + txl.int32(1))
                    txl.assign(cur, work_wait(kk_))

            with w10:
                g_masker(txl.int32(0), "mask0_item")
            with w11:
                g_masker(txl.int32(1), "mask1_item")
        if item_only:
            with mk.task("exit_join", 0):
                mk.take(l_exit, 0, at=(0,), owns=R(retry_word))
                with txl.if_(txl.thread_id() == txl.int32(0)), txl.then_():
                    mk.give(launcher, 0, owns=R(retry_word))
        else:
            txl.cuda.cta_sync()
        with txl.if_(txl.warp_id() == 8), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(txl.local_scalar("int32", init=tmem_preamble()[0]), "uint32"),
                txl.uint32(TMEM_COLS),
            )

        if item_only:
            # Each CTA's done arrival gives its read share of the retry count; the last arriver takes every share
            # and resets the words (the done counter through its contract's reset).
            last = txl.local_scalar("bool", init=False)
            with txl.if_(txl.thread_id() == txl.int32(0)), txl.then_():
                with mk.task("retire", 0):
                    mk.take(launcher, 0, owns=R(retry_word))
                    txl.assign(last, mk.give(l_done, 0, at=(1, num_ctas), owns=R(retry_word)))
            with txl.if_(last), txl.then_():
                txl.ptx["st.release.gpu.global.s32"](stream_counter.ptr_to([0]), txl.int32(0))
                with mk.task("retry_reset", 0):
                    mk.take(l_done, 0, at=(1, num_ctas), owns=W(retry_word))
                    mk.init(l_done, at=1)
                    txl.ptx["st.release.gpu.global.s32"](
                        range_flags.ptr_to([range_entries]), txl.int32(0)
                    )
                    mk.give(launcher, 0, owns=W(retry_word))
        else:
            with txl.if_(txl.thread_id() == txl.int32(0)), txl.then_():
                done = txl.local_scalar("int32")
                txl.ptx["atom.acq_rel.gpu.global.add.s32"](
                    done, stream_counter.ptr_to([1]), txl.int32(1)
                )
                with txl.if_(done == num_ctas - txl.int32(1)), txl.then_():
                    txl.ptx["st.release.gpu.global.s32"](stream_counter.ptr_to([0]), txl.int32(0))
                    txl.ptx["st.release.gpu.global.s32"](stream_counter.ptr_to([1]), txl.int32(0))

    txl.MBarrier._wait = _CUDA_MBAR_WAIT
    return kda_bwd_mega


def make_retry_mega_kernel(HQ: int, HV: int, static_grid=None, *, backend_config=None):
    return make_mega_kernel(
        HQ, HV, static_grid=static_grid, item_only=True, backend_config=backend_config
    )




def make_native_fused_kernel(
    H: int, sched_maxp2: int, sched_maxp1: int, static_grid=None, *, backend_config=None
):
    txl.MBarrier._wait = _CUDA_MBAR_WAIT
    TM_DH = 0
    S1, S2, S3, S4, S6, S5 = 128, 192, 256, 320, 384, 448
    DO_BYTES = CHUNK * D * 2
    H_BYTES = D * D * 2
    SCHED_MAXP2, SCHED_MAXP1 = sched_maxp2, sched_maxp1
    SCHED_STRIDE = 2 + SCHED_MAXP2 + SCHED_MAXP1
    HK = H * D
    HK64 = txl.int64(HK)
    QKVE_BYTES = 4 * CHUNK * D * 2

    T1, T2, T3, T5, T6, DHB = 0, 2, 4, 8, 10, 12
    DV2, ZT, DVB, DAM = 6, 8, 6, 9
    PB0, PB1 = 12, 14
    ST_Q, ST_K, ST_V, ST_G = 12, 14, 16, 8

    S_DO, S_H, S_AQK, S_AKK = 18, 20, 24, 25
    IN_BYTES = 3 * CHUNK * D * 2 + CHUNK * 8 * 2
    EG_BYTES = CHUNK * D * 2

    @txl.kernel()
    def kda_bwd_native_fused(
        q: txl.Tensor((txl.int64(),), "bfloat16"),
        k: txl.Tensor((txl.int64(),), "bfloat16"),
        v: txl.Tensor((txl.int64(),), "bfloat16"),
        beta: txl.Tensor((txl.int64(),), "bfloat16"),
        aqk: txl.Tensor((txl.int64(),), "bfloat16"),
        akk: txl.Tensor((txl.int64(),), "bfloat16"),
        g: txl.Tensor((txl.int64(),), "float32"),
        egcache: txl.Tensor((txl.int64(),), "bfloat16"),
        do: txl.Tensor((txl.int64(),), "bfloat16"),
        dht: txl.Tensor((txl.int64(),), "float32"),
        h0: txl.Tensor((txl.int64(),), "float32"),
        hsnap: txl.Tensor((txl.int64(),), "bfloat16"),
        cu_seqlens: txl.Tensor((txl.int64(),), "int64"),
        flags: txl.Tensor((txl.int64(),), "int32"),
        sched: txl.Tensor((txl.int64(),), "int32"),
        dq: txl.Tensor((txl.int64(),), "float32"),
        dk: txl.Tensor((txl.int64(),), "float32"),
        dv: txl.Tensor((txl.int64(),), "bfloat16"),
        db: txl.Tensor((txl.int64(),), "float32"),
        dg: txl.Tensor((txl.int64(),), "float32"),
        dh0: txl.Tensor((txl.int64(),), "float32"),
        q_map: txl.Ptr(txl.TensorMap),
        k_map: txl.Ptr(txl.TensorMap),
        v_map: txl.Ptr(txl.TensorMap),
        g_map: txl.Ptr(txl.TensorMap),
        eg_map: txl.Ptr(txl.TensorMap),
        beta_map: txl.Ptr(txl.TensorMap),
        do_map: txl.Ptr(txl.TensorMap),
        aqk_map: txl.Ptr(txl.TensorMap),
        akk_map: txl.Ptr(txl.TensorMap),
        h_map: txl.Ptr(txl.TensorMap),
        scale: "float32",
        num_seqs: "int32",
        num_ctas: "int32",
        epoch: "int32",
        range_flags: txl.Tensor((txl.int64(),), "int32"),
        range_entries: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=num_ctas if static_grid is None else static_grid, block=12 * 32
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        native_modes = txl.local_scalar("uint32", init=txl.uint32(0))
        native_idx = txl.local_scalar("int32", init=txl.thread_id())
        with txl.while_(native_idx < range_entries):
            native_part = txl.local_scalar("uint32")
            txl.ptx.ld.global_.u32(native_part, range_flags.ptr_to([native_idx]))
            txl.assign(native_modes, native_modes | native_part)
            txl.assign(native_idx, native_idx + txl.int32(384))
        native_pred = txl.local_scalar("bool", init=(native_modes & txl.uint32(1)) != txl.uint32(0))
        native_count = txl.local_scalar("uint32")
        txl.ptx.bar.red.popc.u32(
            native_count, txl.uint32(0), txl.uint32(384), txl.ptx.pred(native_pred)
        )
        with txl.if_(native_count != txl.uint32(0)), txl.then_():
            txl.return_(txl.int32(0))
        for buf in (q, k, v, beta, aqk, akk, g, do, hsnap, egcache):
            txl.keep_alive(buf.data)
        num_work = num_seqs * txl.int32(H)

        cta = txl.local_scalar("int32", init=txl.cast(txl.cta_id(), "int32"))
        sbase = txl.local_scalar("int32", init=cta * txl.int32(SCHED_STRIDE))
        n_p2 = txl.local_scalar("int32")
        txl.ptx.ld.global_.s32(n_p2, sched.ptr_to([sbase]))
        n_p1 = txl.local_scalar("int32")
        txl.ptx.ld.global_.s32(n_p1, sched.ptr_to([sbase + txl.int32(1)]))

        def p2_chain(i):
            c = txl.local_scalar("int32")
            txl.ptx.ld.global_.s32(c, sched.ptr_to([sbase + txl.int32(2) + i]))
            return c

        def p1_chain(i):
            c = txl.local_scalar("int32")
            txl.ptx.ld.global_.s32(c, sched.ptr_to([sbase + txl.int32(2 + SCHED_MAXP2) + i]))
            return c

        sp = txl.specialize()
        cg = sp.role("cg", warps=list(range(8)), regs=208)
        auxg = sp.warpgroup("aux", warps=[8, 9, 10, 11], regs=88)
        loader = sp.role("loader", warps=[8], group=auxg)
        mma = sp.role("mma", warps=[9], group=auxg)
        idle = sp.role("idle", warps=[10, 11], group=auxg)

        smem = txl.smem_pool()
        s_tmem = smem.alloc((4,), "int32", align=16)
        b_in_full = txl.TMABar(smem, 1)
        b_in_full.init(1)
        b_eg_full = txl.TMABar(smem, 1)
        b_eg_full.init(1)
        b_mid_free = txl.MBarrier(smem, 1)
        b_mid_free.init(256)
        b_do_full = txl.TMABar(smem, 1)
        b_do_full.init(1)
        b_h_full = txl.TMABar(smem, 1)
        b_h_full.init(1)
        b_aqk_full = txl.TMABar(smem, 1)
        b_aqk_full.init(1)
        b_akk_full = txl.TMABar(smem, 2)
        b_akk_full.init(1)
        b_do_empty = txl.TCGen05Bar(smem, 1)
        b_do_empty.init(1)
        b_h_free = txl.MBarrier(smem, 1)
        b_h_free.init(256)
        b_aqk_empty = txl.TCGen05Bar(smem, 1)
        b_aqk_empty.init(1)
        b_akk_empty = txl.TCGen05Bar(smem, 2)
        b_akk_empty.init(1)
        mb_names = [
            "t_early",
            "dhb_ready",
            "zT_ready",
            "vnT_ready",
            "dv2T_ready",
            "dAqk_tile_ready",
            "dAm_ready",
            "X_ready",
            "intra_ready",
            "dv_epi_done",
        ]
        MB = {}
        for nm in mb_names:
            MB[nm] = txl.MBarrier(smem, 1)
            MB[nm].init(256)
        b_dg0_ready = txl.MBarrier(smem, 1)
        b_dg0_ready.init(256)
        b_aqk_masked = txl.MBarrier(smem, 1)
        b_aqk_masked.init(64)

        p_kv = txl.Pipeline(smem, 2, full="tma", empty="mbar", init_empty=256)
        b_kvT_done = txl.TCGen05Bar(smem, 1)
        b_kvT_done.init(1)
        b_kv_read = txl.MBarrier(smem, 1)
        b_kv_read.init(256)
        p_akk1 = txl.Pipeline(smem, 1, full="tma", empty="tcgen05")
        p_tiles = txl.Pipeline(smem, 1, full="mbar", empty="tcgen05", init_full=256)
        p_hs = txl.Pipeline(smem, 1, full="mbar", empty="mbar", init_full=256, init_empty=9)
        p_w = txl.Pipeline(smem, 1, full="tcgen05", empty="mbar", init_empty=256)
        p_vn = txl.Pipeline(smem, 1, full="tcgen05", empty="mbar", init_empty=256)
        p_g = txl.Pipeline(smem, 2, full="tma", empty="mbar", init_empty=256)
        tc_names = [
            "Z_done",
            "Vn_done",
            "dv2_done",
            "dAqk_done",
            "dk_done",
            "dAs_done",
            "dvb_done",
            "X_done",
            "Y_done",
            "dq2_done",
            "dkt_done",
            "chunk_done",
            "xT_done",
        ]
        TC = {}
        for nm in tc_names:
            TC[nm] = txl.TCGen05Bar(smem, 1)
            TC[nm].init(1)

        TT = smem.alloc((27, 64, 64), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_beta = smem.alloc((64,), "float32", align=16)
        s_beta_in = smem.alloc((CHUNK, 8), "bfloat16", align=128)
        s_dgk = smem.alloc((2, 128), "float32", align=16)
        s_cs = smem.alloc((128,), "float32", align=16)
        s_beta_g = smem.alloc((2, CHUNK, 8), "bfloat16", align=128)
        s_beta1 = smem.alloc((2, CHUNK), "float32", align=16)

        s_ident = smem.alloc((256,), "bfloat16", align=128)

        with txl.if_(txl.thread_id() == 0), txl.then_():
            txl.ptx.st.shared.s32(txl.address_of(s_tmem[1]), txl.int32(0))
            txl.ptx.fence.mbarrier_init.release.cluster()
        launcher = mk.link()
        l_ident = mk.link(mk.contracts.NamedBarrier, count=384, rendezvous=True)
        with txl.if_(txl.thread_id() < txl.int32(256)), txl.then_():
            tid_i = txl.thread_id()
            n_i = tid_i >> 4
            k_i = tid_i & txl.int32(15)
            ident_i = (
                (n_i >> 3) * txl.int32(128)
                + (k_i >> 3) * txl.int32(64)
                + (n_i & txl.int32(7)) * txl.int32(8)
                + (k_i & txl.int32(7))
            )
            with mk.task("identity", tid_i):
                mk.take(launcher, tid_i, owns=W(s_ident[ident_i : ident_i + 1]))
                txl.ptx.st.shared.u16(
                    s_ident.ptr_to(
                        [
                            (n_i >> 3) * txl.int32(128)
                            + (k_i >> 3) * txl.int32(64)
                            + (n_i & txl.int32(7)) * txl.int32(8)
                            + (k_i & txl.int32(7))
                        ]
                    ),
                    txl.cast(txl.Select(n_i == k_i, txl.int32(0x3F80), txl.int32(0)), "uint16"),
                )
                txl.ptx[FENCE_ASYNC]()
                mk.give(l_ident, 0, at=(0,), owns=W(s_ident[ident_i : ident_i + 1]))
        # The source's CTA barrier publishes the identity operand to every thread (a rendezvous link).
        # Warps 8-11 arrive in an occurrence of their own (a give and its take belong to different Tile occurrences).
        with txl.if_(txl.thread_id() >= txl.int32(256)), txl.then_():
            with mk.task("identity_join_arrive", 0):
                mk.give(l_ident, 0, at=(0,), owns=())
        with mk.task("identity_join", 0):
            mk.take(l_ident, 0, at=(0,), owns=R(s_ident[0:256]))
            mk.give(launcher, 0, owns=R(s_ident[0:256]))
        with txl.if_(txl.warp_id() == 8), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                txl.address_of(s_tmem[0]), txl.uint32(512)
            )
        txl.cuda.cta_sync()

        def elected():
            return txl.cuda.elect_sync() != txl.uint32(0)

        def make_phaser():
            """Sequential IKET ranges for one role: phase(name) ends the current range and starts the next."""
            tok = txl.alloc_local([1], "uint32")
            txl.assign(tok[0], txl.cuda.iket.sentinel_token("idle"))

            def phase(name):
                txl.cuda.iket.range_end(tok[0])
                txl.assign(tok[0], txl.cuda.iket.range_start(name))

            def phase_end():
                txl.cuda.iket.range_end(tok[0])
                txl.assign(tok[0], txl.cuda.iket.sentinel_token("idle"))

            return phase, phase_end

        def tmem_preamble():
            tmv = txl.alloc_local([1], "int32")
            txl.ptx.ld.volatile.shared.s32(tmv[0], txl.address_of(s_tmem[0]))
            return tmv

        def pack_bf16x2(dst, lo, hi):
            txl.ptx.cvt.rn.bf16x2.f32(dst, hi, lo)

        def work_coords(work):
            seq = txl.local_scalar("int32", init=work // txl.int32(H))
            head = txl.local_scalar("int32", init=work - seq * txl.int32(H))
            cs = txl.alloc_local([2], "int64")
            txl.ptx.ld.global_.s64(cs[0], cu_seqlens.ptr_to([seq]))
            txl.ptx.ld.global_.s64(cs[1], cu_seqlens.ptr_to([seq + txl.int32(1)]))
            bos = txl.local_scalar("int64", init=cs[0])
            seq_len = txl.local_scalar("int32", init=txl.cast(cs[1] - cs[0], "int32"))
            nch = txl.local_scalar("int32", init=(seq_len + txl.int32(CHUNK - 1)) >> 6)
            return seq, head, bos, seq_len, nch

        def chunk_base(seq):
            cb = txl.local_scalar("int32", init=txl.int32(0))
            with txl.serial(seq) as i:
                cs = txl.alloc_local([2], "int64")
                txl.ptx.ld.global_.s64(cs[0], cu_seqlens.ptr_to([i]))
                txl.ptx.ld.global_.s64(cs[1], cu_seqlens.ptr_to([i + 1]))
                txl.assign(
                    cb, cb + ((txl.cast(cs[1] - cs[0], "int32") + txl.int32(CHUNK - 1)) >> 6)
                )
            return cb

        P1_KV, P1_AKK, P1_HS, P1_G, P1_KG, P1_KBG, P1_VB = 0, 8, 9, 13, 21, 23, 25
        G_BYTES = CHUNK * D * 4 + CHUNK * 8 * 2
        TM_H, TM_W, TM_U = 0, 128, 192
        TM_KT, TM_VT = 256, 320

        # ---- MK: links on the source's barriers and counter (records/kda_backward_packed/plan.md, native fused) ----------------------------
        def link(bar):
            return mk.link(mk.contracts.Mbarrier, bar)

        l_g_full, l_g_empty = link(p_g.full), link(p_g.empty)
        l_kv_full, l_kv_empty = link(p_kv.full), link(p_kv.empty)
        l_akk1_full, l_akk1_empty = link(p_akk1.full), link(p_akk1.empty)
        l_tiles_full, l_tiles_empty = link(p_tiles.full), link(p_tiles.empty)
        l_hs_full, l_hs_empty = link(p_hs.full), link(p_hs.empty)
        l_w_full, l_w_empty = link(p_w.full), link(p_w.empty)
        l_vn_full, l_vn_empty = link(p_vn.full), link(p_vn.empty)
        l_kvT_done, l_kv_read = link(b_kvT_done), link(b_kv_read)
        # The 384-thread barrier between the passes: what pass 1 leaves goes to pass 2 through it.
        l_phase = mk.link(mk.contracts.NamedBarrier, count=384, rendezvous=True)
        PHASE = (5,)
        # The compute warps' 256-thread barrier: the gate-gradient partials go to the next chunk's writers.
        l_bar1 = mk.link(mk.contracts.NamedBarrier, count=256, rendezvous=True)
        l_ready = mk.link(mk.contracts.Counter, flags, publication="eq")

        # Views of the flat tensors the permissions name (no instruction).
        n_tok = q.shape[0] // HK
        q_v = txl.decl_tensor((n_tok, H, D), "bfloat16", data=q.data)
        k_v = txl.decl_tensor((n_tok, H, D), "bfloat16", data=k.data)
        v_v = txl.decl_tensor((n_tok, H, D), "bfloat16", data=v.data)
        do_v = txl.decl_tensor((n_tok, H, D), "bfloat16", data=do.data)
        g_v = txl.decl_tensor((n_tok, H, D), "float32", data=g.data)
        eg_v = txl.decl_tensor((n_tok, H, D), "bfloat16", data=egcache.data)
        beta_v = txl.decl_tensor((n_tok, H), "bfloat16", data=beta.data)
        aqk_v = txl.decl_tensor((n_tok, H, CHUNK), "bfloat16", data=aqk.data)
        akk_v = txl.decl_tensor((n_tok, H, CHUNK), "bfloat16", data=akk.data)
        hsnap_v = txl.decl_tensor((hsnap.shape[0] // (H * D * D), H, D, D), "bfloat16", data=hsnap.data)
        h0_v = txl.decl_tensor((num_work, D, D), "float32", data=h0.data)
        dht_v = txl.decl_tensor((num_work, D, D), "float32", data=dht.data)
        dh0_v = txl.decl_tensor((num_work, D, D), "float32", data=dh0.data)
        dq_v = txl.decl_tensor((n_tok, H, D), "float32", data=dq.data)
        dk_v = txl.decl_tensor((n_tok, H, D), "float32", data=dk.data)
        dv_v = txl.decl_tensor((n_tok, H, D), "bfloat16", data=dv.data)
        db_v = txl.decl_tensor((n_tok, H), "float32", data=db.data)
        dg_v = txl.decl_tensor((n_tok, H, D), "float32", data=dg.data)

        def lid(item):
            """A launcher round id from a (chain iteration, chunk) item."""
            return item[0] * txl.int32(65536) + item[1]

        def keep_hi(keep, lo, hi):
            return hi if keep is True else txl.if_then_else(keep, hi, lo)

        def tt(lo, hi, access=W, keep=True):
            """TT stages [lo, hi); empty where `keep` is false (marker-only)."""
            return access(TT.buf[lo : keep_hi(keep, lo, hi)])

        def tt_part(lo, hi, w, access=W, keep=True):
            """Compute warp w's eighth of TT stages [lo, hi): whole rows of one stage (marker-only)."""
            rows = (hi - lo) * 64 // 8
            stage = lo + (w * rows) // 64
            row = (w * rows) % 64
            return access(TT.buf[stage, row : keep_hi(keep, row, row + rows), :])

        def tmem(lo, hi, access=W, keep=True):
            """Tensor Memory columns [lo, hi) of all 128 lanes; empty where `keep` is false."""
            return access((s_tmem, 0, 128, lo, keep_hi(keep, lo, hi)))

        def chunks_of(chain):
            """The chunk count of a chain, from the immutable cu_seqlens (marker-only)."""
            sq = txl.max(chain, txl.int32(0)) // txl.int32(H)
            return txl.cast((cu_seqlens[sq + 1] - cu_seqlens[sq] + txl.int64(CHUNK - 1)) >> 6, "int32")

        def p1_entry(i):
            """The CTA's i-th pass-1 chain, from the immutable schedule (marker-only)."""
            return sched[sbase + txl.int32(2 + SCHED_MAXP2) + i]

        def p1_tail(it, m, nch, depth):
            """Pass-1 chunk m of chain it is one of the CTA's last `depth` pass-1 chunks: a ring of that depth
            hands its stage to no later pass-1 chunk (marker-only)."""
            last = (it == n_p1 - txl.int32(1)) & (m >= nch - txl.int32(depth))
            if depth == 1:
                return last
            nxt = chunks_of(p1_entry(txl.min(it + txl.int32(1), n_p1 - txl.int32(1))))
            return last | ((it == n_p1 - txl.int32(2)) & (m == nch - txl.int32(1)) & (nxt == txl.int32(1)))

        # Pass 2: the chain loader's, the MMA's, the compute warps' and the mask warps' barriers.
        l_in_full, l_eg_full, l_mid_free = link(b_in_full), link(b_eg_full), link(b_mid_free)
        l_do_full, l_do_empty = link(b_do_full), link(b_do_empty)
        l_h_full, l_h_free = link(b_h_full), link(b_h_free)
        l_aqk_full, l_aqk_masked, l_aqk_empty = link(b_aqk_full), link(b_aqk_masked), link(b_aqk_empty)
        l_akk_full, l_akk_empty = link(b_akk_full), link(b_akk_empty)
        l_dg0 = link(b_dg0_ready)
        LMB = {nm: link(MB[nm]) for nm in mb_names}
        LTC = {nm: link(TC[nm]) for nm in tc_names}
        # The pass-2 rings' first phases hand over no memory: pass 1 still uses it. The first cycle of each
        # pass-2 role takes its stages from the launch after the 384-thread join.
        for l_first in (l_mid_free, LTC["chunk_done"], l_do_empty, l_h_free, l_aqk_empty):
            mk.give(l_first, 0, at=(0,), completion="init", owns=())
        for s in range(2):
            mk.give(l_akk_empty, s, at=(s,), completion="init", owns=())

        # Pass 1 uses the second stage of a depth-2 ring when it has two chunks or more (marker-only).
        p1_two = (n_p1 >= txl.int32(2)) | (chunks_of(p1_entry(txl.int32(0))) >= txl.int32(2))

        def g_stage(s, keep=True):
            # The compute warps' converted beta (s_beta1[s]) is reused with the gate stage it came from.
            return (tt(P1_G + 4 * s, P1_G + 4 * s + 4, keep=keep),
                    W(s_beta_g[s, 0 : keep_hi(keep, 0, CHUNK), :]),
                    W(s_beta1[s, 0 : keep_hi(keep, 0, CHUNK)]))

        def kv_stage(s, keep=True):
            return tt(P1_KV + 4 * s, P1_KV + 4 * s + 4, keep=keep)

        P1_TILES = (P1_KG, P1_VB + 2)

        # The barriers' initial phases: a ring's first cycle takes its stage from the launch.
        for s in range(2):
            keep = True if s == 0 else p1_two
            mk.give(l_g_empty, s, at=(s,), completion="init", owns=g_stage(s, keep))
            mk.give(l_kv_empty, s, at=(s,), completion="init", owns=kv_stage(s, keep))
        mk.give(l_akk1_empty, 0, at=(0,), completion="init", owns=tt(P1_AKK, P1_AKK + 1))
        mk.give(l_tiles_empty, 0, at=(0,), completion="init", owns=(tt(*P1_TILES), tmem(TM_H, TM_H + 128)))
        mk.give(l_hs_empty, 0, at=(0,), completion="init", owns=tt(P1_HS, P1_HS + 4))
        mk.give(l_kv_read, 0, at=(0,), completion="init", owns=tmem(TM_KT, TM_KT + 64))

        def bf16_bits_to_f32(u16val):
            return txl.reinterpret(txl.cast(u16val, "uint32") << txl.uint32(16), ty="float32")

        def p1_compute():
            tm = tmem_preamble()
            wr = txl.warp_id_in_role()
            lane = txl.lane_id()
            wg = txl.local_scalar("int32", init=wr >> 2)
            quad = txl.local_scalar("int32", init=wr & 3)
            x = txl.local_scalar("int32", init=quad * 32 + lane)
            row0 = txl.local_scalar("int32", init=wg * 32)
            x64 = txl.cast(x, "int64")
            xs = txl.local_scalar("int32", init=x >> 6)
            xr = txl.local_scalar("int32", init=x & 63)
            xg = txl.local_scalar("int32", init=x >> 5)
            xgc = txl.local_scalar("int32", init=(x & 31) * 2)

            def tmem_at(col):
                return txl.cast(tm[0] + col + (quad << 21), "uint32")

            st_kv = txl.PipelineState(2, phase=0)
            st_te = txl.PipelineState(1, phase=1)
            st_hs = txl.PipelineState(1, phase=1)
            st_g = txl.PipelineState(2, phase=0)
            st_w = txl.PipelineState(1, phase=0)
            st_vn = txl.PipelineState(1, phase=0)
            p1c = txl.local_scalar("int32", init=txl.int32(0))
            gv = txl.alloc_local([32], "float32")
            kk = txl.alloc_local([32], "float32")
            vv = txl.alloc_local([32], "float32")
            bb = txl.alloc_local([32], "float32")
            acc = txl.alloc_local([64], "float32")
            wds = txl.alloc_local([32], "uint32")
            gn = txl.local_scalar("float32")
            egn = txl.local_scalar("float32")
            eg = txl.local_scalar("float32")
            egng = txl.local_scalar("float32")
            bu = txl.local_scalar("uint16")
            ku = txl.local_scalar("uint16")
            vu = txl.local_scalar("uint16")
            phase, phase_end = make_phaser()
            tid_all = txl.local_scalar("int32", init=wr * 32 + lane)
            with txl.serial(n_p1) as it:
                chain = txl.local_scalar("int32", init=p1_chain(it))
                seq, head, bos, seq_len, nch = work_coords(chain)
                head64 = txl.cast(head, "int64")
                gcol = txl.local_scalar("int64", init=head64 * txl.int64(D) + x64)

                def h_c0(m):
                    gate_item = (it, m)
                    with mk.task("p1_gate", gate_item):
                        rows = txl.int32(CHUNK)
                        mk.take(l_g_full, st_g.stage, at=(st_g.stage, st_g.phase), owns=g_stage(st_g.stage))
                        gst = txl.local_scalar("int32", init=P1_G + st_g.stage * txl.int32(4) + xg)
                        with txl.if_(lane < txl.int32(8)), txl.then_():
                            btok = wr * txl.int32(8) + lane
                            txl.ptx.ld.shared.u16(
                                bu, s_beta_g.ptr_to([st_g.stage, btok, head & txl.int32(7)])
                            )
                            txl.ptx.st.shared.f32(
                                txl.address_of(s_beta1[st_g.stage, btok]), bf16_bits_to_f32(bu)
                            )
                        for i in range(32):
                            txl.ptx.ld.shared.f32(gv[i], TT[gst].ptr_to(row0 + i, xgc))
                        txl.ptx.ld.shared.f32(gn, TT[gst].ptr_to(rows - txl.int32(1), xgc))
                        txl.ptx.bar.sync(txl.uint32(1), txl.uint32(256))
                        for u in range(8):
                            txl.ptx["ld.shared.v4.f32"](
                                bb[4 * u],
                                bb[4 * u + 1],
                                bb[4 * u + 2],
                                bb[4 * u + 3],
                                txl.address_of(s_beta1[st_g.stage, row0 + 4 * u]),
                            )
                        txl.ptx[FENCE_ASYNC]()
                        tail = p1_tail(it, m, nch, 2)
                        mk.give(l_g_empty, st_g.stage, at=(st_g.stage,), owns=g_stage(st_g.stage, txl.Not(tail)))
                        mk.give(l_phase, 0, at=PHASE, owns=g_stage(st_g.stage, tail))
                        st_g.advance()

                phase("h-c0")
                h_c0(txl.int32(0))
                with txl.serial(nch) as n:
                    rows = txl.int32(CHUNK)
                    tok0 = txl.local_scalar(
                        "int64", init=bos + txl.cast(n * txl.int32(CHUNK), "int64")
                    )
                    txl.ptx.ex2.approx.ftz.f32(egn, gn)
                    phase("hw-kv")
                    kv_item = (it, n)
                    kv_tail = p1_tail(it, n, nch, 2)
                    kt_tail = p1_tail(it, n, nch, 1)
                    with mk.task("p1_kv_read", kv_item):
                        mk.take(l_kvT_done, 0, at=(0, p1c & txl.int32(1)),
                                owns=(kv_stage(st_kv.stage), tmem(TM_KT, TM_KT + 64)))
                        txl.ptx[TC_FENCE_AFTER]()
                        phase("h-kv")
                        kst = txl.local_scalar(
                            "int32", init=P1_KV + st_kv.stage * txl.int32(4) + xs * txl.int32(2)
                        )
                        txl.ptx[TC_LD32](*(kk[i] for i in range(32)), tmem_at(TM_KT + wg * 32))
                        for i in range(32):
                            txl.ptx.ld.shared.u16(vu, TT[kst + txl.int32(1)].ptr_to(row0 + i, xr))
                            txl.assign(vv[i], bf16_bits_to_f32(vu))
                        txl.ptx[WAIT_LD]()
                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_kv_empty, st_kv.stage, at=(st_kv.stage,), owns=kv_stage(st_kv.stage, txl.Not(kv_tail)))
                        mk.give(l_phase, 0, at=PHASE, owns=kv_stage(st_kv.stage, kv_tail))
                        st_kv.advance()
                        txl.ptx[TC_FENCE_BEFORE]()
                        mk.give(l_kv_read, 0, at=(0,), owns=tmem(TM_KT, TM_KT + 64, keep=txl.Not(kt_tail)))
                        mk.give(l_phase, 0, at=PHASE, owns=tmem(TM_KT, TM_KT + 64, keep=kt_tail))
                        txl.assign(p1c, p1c + txl.int32(1))
                        phase("hw-tiles")
                        egc_rows = W(eg_v[tok0 : tok0 + CHUNK, head, :])
                    with mk.task("p1_state", kv_item):
                        mk.take(l_tiles_empty, 0, at=(0, st_te.phase), owns=(tt(*P1_TILES), tmem(TM_H, TM_H + 128)))
                        st_te.advance()
                        txl.ptx[TC_FENCE_AFTER]()
                        txl.ptx[FENCE_ASYNC]()
                        mk.take(launcher, lid(kv_item), owns=egc_rows)
                        phase("h-tiles")
                        for u in range(4):
                            wkg = txl.alloc_local([4], "uint32")
                            wkbg = txl.alloc_local([4], "uint32")
                            wvb = txl.alloc_local([4], "uint32")
                            vals = txl.alloc_local([24], "float32")
                            for e in range(8):
                                i = 8 * u + e
                                txl.ptx.ex2.approx.ftz.f32(eg, gv[i])
                                txl.ptx.ex2.approx.ftz.f32(egng, gn - gv[i])
                                txl.ptx.cvt.rn.bf16.f32(bu, eg)
                                egidx = (tok0 + txl.cast(row0 + txl.int32(i), "int64")) * HK64 + gcol
                                txl.ptx["st.global.L1::no_allocate.b16"](egcache.ptr_to([egidx]), bu)
                                txl.assign(vals[e], kk[i] * egng)
                                txl.assign(vals[8 + e], kk[i] * bb[i] * eg)
                                txl.assign(vals[16 + e], vv[i] * bb[i])
                            for p in range(4):
                                pack_bf16x2(wkg[p], vals[2 * p], vals[2 * p + 1])
                                pack_bf16x2(wkbg[p], vals[8 + 2 * p], vals[8 + 2 * p + 1])
                                pack_bf16x2(wvb[p], vals[16 + 2 * p], vals[16 + 2 * p + 1])
                            col = row0 + 8 * u
                            txl.ptx["st.shared.v4.b32"](
                                TT[P1_KG + xs].ptr_to(xr, col), wkg[0], wkg[1], wkg[2], wkg[3]
                            )
                            txl.ptx["st.shared.v4.b32"](
                                TT[P1_KBG + xs].ptr_to(xr, col), wkbg[0], wkbg[1], wkbg[2], wkbg[3]
                            )
                            txl.ptx["st.shared.v4.b32"](
                                TT[P1_VB + xs].ptr_to(xr, col), wvb[0], wvb[1], wvb[2], wvb[3]
                            )

                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_tiles_full, 0, at=(0,), owns=tt(*P1_TILES))
                        phase("hw-hs")
                        mk.take(l_hs_empty, st_hs.stage, at=(st_hs.stage, st_hs.phase), owns=tt(P1_HS, P1_HS + 4))
                        txl.ptx[TC_FENCE_AFTER]()
                        mk.take(launcher, lid(kv_item), owns=R(h0_v[chain]))
                        phase("h-decay")
                        hc0 = wg * 64
                        hsst = txl.local_scalar(
                            "int32", init=P1_HS + st_hs.stage * txl.int32(4) + wg * txl.int32(2) + xs
                        )
                        with txl.if_(n == txl.int32(0)):
                            with txl.then_():
                                h0base = (
                                    (txl.cast(seq, "int64") * txl.int64(H) + head64) * txl.int64(D)
                                    + x64
                                ) * txl.int64(D) + txl.cast(hc0, "int64")
                                for m in range(8):
                                    txl.ptx[
                                        "ld.global.nc.L1::no_allocate.L2::evict_normal.L2::256B.v8.f32"
                                    ](
                                        *(acc[8 * m + i] for i in range(8)),
                                        h0.ptr_to([h0base + txl.int64(8 * m)]),
                                    )
                            with txl.else_():
                                txl.ptx[TC_LD32](*(acc[i] for i in range(32)), tmem_at(TM_H + hc0))
                                txl.ptx[TC_LD32](
                                    *(acc[32 + i] for i in range(32)), tmem_at(TM_H + hc0 + 32)
                                )
                                txl.ptx[WAIT_LD]()
                        for p in range(32):
                            pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])
                        for u in range(8):
                            txl.ptx["st.shared.v4.b32"](
                                TT[hsst].ptr_to(xr, 8 * u),
                                wds[4 * u],
                                wds[4 * u + 1],
                                wds[4 * u + 2],
                                wds[4 * u + 3],
                            )
                        for p in range(32):
                            dpair = txl.local_scalar("uint64")
                            txl.ptx["mul.rn.f32x2"](
                                dpair,
                                txl.cuda.make_float2(acc[2 * p], acc[2 * p + 1]),
                                txl.cuda.make_float2(egn, egn),
                            )
                            txl.assign(acc[2 * p], txl.cuda.float2_x(dpair))
                            txl.assign(acc[2 * p + 1], txl.cuda.float2_y(dpair))
                        txl.ptx[TC_ST32](tmem_at(TM_H + hc0), *(acc[i] for i in range(32)))
                        txl.ptx[TC_ST32](tmem_at(TM_H + hc0 + 32), *(acc[32 + i] for i in range(32)))
                        txl.ptx[WAIT_ST]()
                        txl.ptx[TC_FENCE_BEFORE]()
                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_hs_full, st_hs.stage, at=(st_hs.stage,),
                                owns=(tmem(TM_H, TM_H + 128), tt(P1_HS, P1_HS + 4), egc_rows))
                        phase("hw-W")
                    with mk.task("p1_w_transpose", kv_item):
                        mk.take(l_w_full, 0, at=(0, st_w.phase), owns=(tmem(TM_W, TM_W + 64), tt(P1_KBG, P1_KBG + 2)))
                        st_w.advance()
                        txl.ptx[TC_FENCE_AFTER]()
                        txl.ptx[FENCE_ASYNC]()
                        phase("h-wT")
                        txl.ptx[TC_LD32](*(acc[i] for i in range(32)), tmem_at(TM_W + wg * 32))
                        txl.ptx[WAIT_LD]()
                        for p in range(16):
                            pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])
                        for u in range(4):
                            txl.ptx["st.shared.v4.b32"](
                                TT[P1_KBG + xs].ptr_to(xr, row0 + 8 * u),
                                wds[4 * u],
                                wds[4 * u + 1],
                                wds[4 * u + 2],
                                wds[4 * u + 3],
                            )
                        txl.ptx[TC_FENCE_BEFORE]()
                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_w_empty, 0, at=(0,), owns=(tmem(TM_W, TM_W + 64), tt(P1_KBG, P1_KBG + 2)))
                    phase("h-c0")
                    with txl.if_(n + txl.int32(1) < nch), txl.then_():
                        h_c0(n + txl.int32(1))
                    phase("hw-Vn")
                    with mk.task("p1_vn_transpose", kv_item):
                        mk.take(l_vn_full, 0, at=(0, st_vn.phase),
                                owns=(tmem(TM_U, TM_U + 64), tt(P1_VB, P1_VB + 2), tt(P1_HS, P1_HS + 4, R),
                                      tt(P1_AKK, P1_AKK + 1, keep=kt_tail)))
                        # The last pass-1 Akk stage: its reader's completion came with this commit.
                        mk.give(l_phase, 0, at=PHASE, owns=tt(P1_AKK, P1_AKK + 1, keep=kt_tail))
                        st_vn.advance()
                        txl.ptx[TC_FENCE_AFTER]()
                        txl.ptx[FENCE_ASYNC]()
                        phase("h-vnT")
                        txl.ptx[TC_LD32](*(acc[i] for i in range(32)), tmem_at(TM_U + wg * 32))
                        txl.ptx[WAIT_LD]()
                        for p in range(16):
                            pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])
                        for u in range(4):
                            txl.ptx["st.shared.v4.b32"](
                                TT[P1_VB + xs].ptr_to(xr, row0 + 8 * u),
                                wds[4 * u],
                                wds[4 * u + 1],
                                wds[4 * u + 2],
                                wds[4 * u + 3],
                            )
                        txl.ptx[TC_FENCE_BEFORE]()
                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_vn_empty, 0, at=(0,), owns=(tmem(TM_U, TM_U + 64), tt(P1_VB, P1_VB + 2)))

                        with txl.if_(elected()), txl.then_():
                            mk.give(l_hs_empty, st_hs.stage, at=(st_hs.stage,),
                                    owns=tt(P1_HS, P1_HS + 4, R, keep=txl.Not(kt_tail)))
                            mk.give(l_phase, 0, at=PHASE, owns=tt(P1_HS, P1_HS + 4, R, keep=kt_tail))
                        st_hs.advance()
                        phase_end()

            with mk.task("p1_drain", 0):
                mk.take(l_tiles_empty, 0, at=(0, st_te.phase), owns=(tt(*P1_TILES), tmem(TM_H, TM_H + 128)))
                txl.ptx[TC_FENCE_AFTER]()
                mk.give(l_phase, 0, at=PHASE, owns=(tt(*P1_TILES), tmem(TM_H, TM_H + 128)))

        def p1_mma():
            tm = tmem_preamble()

            bd1 = txl.alloc_local([1], "uint64")
            zq1 = txl.alloc_local([1], "int32")
            op_kbg_k = Op(bd1, P1_KBG, 128, 64, "k")
            op_vb_k = Op(bd1, P1_VB, 128, 64, "k")
            op_kg_k = Op(bd1, P1_KG, 128, 64, "k")
            op_akk1_k = Op(bd1, P1_AKK, 64, 64, "k")
            op_hs_mn = Op(bd1, P1_HS, 128, 128, "mn")
            op_w_mn = Op(bd1, P1_KBG, 128, 128, "mn")
            op_kraw = Op(bd1, P1_KV, 128, 64, "mn")
            ID_T1 = idesc(128, 16, ta=1)
            bdI1 = txl.alloc_local([1], "uint64")
            txl.cuda.tcgen05.encode_matrix_descriptor(
                txl.address_of(bdI1[0]), s_ident.ptr_to([0]), ldo=8, sdo=16, swizzle=0
            )
            st_kv1 = txl.PipelineState(2, phase=0)
            p1m = txl.local_scalar("int32", init=txl.int32(0))
            ID_M128N64 = idesc(128, 64)

            def kv_transpose():
                mphase("hmw-kv")
                mk.take(l_kv_full, st_kv1.stage, at=(st_kv1.stage, st_kv1.phase), owns=kv_stage(st_kv1.stage))
                mk.take(l_kv_read, 0, at=(0, (p1m & txl.int32(1)) ^ txl.int32(1)), owns=tmem(TM_KT, TM_KT + 64))
                txl.ptx[TC_FENCE_AFTER]()
                mk.take(launcher, p1m, owns=R(s_ident[0:256]))
                mphase("hm-kvT")
                kv_u = txl.local_scalar(
                    "uint64",
                    init=txl.cast(st_kv1.stage, "uint64") * txl.uint64(4 * UNITS_PER_STAGE),
                )
                with txl.if_(elected()), txl.then_():
                    for j in range(4):
                        txl.ptx[MMA_SS](
                            txl.cast(tm[0] + TM_KT + 16 * j, "uint32"),
                            op_kraw.desc(j, kv_u),
                            bdI1[0],
                            txl.uint32(ID_T1),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.ptx.pred(0),
                        )
                    mk.give(l_kvT_done, 0, at=(0,), completion="tcgen05",
                            owns=(kv_stage(st_kv1.stage), tmem(TM_KT, TM_KT + 64)))
                st_kv1.advance()
                txl.assign(p1m, p1m + txl.int32(1))

            ID_VN = idesc(128, 64, ta=1, tb=1, nb=1)
            ID_HUPD = idesc(128, 128)
            st_tiles = txl.PipelineState(1, phase=0)
            st_akk = txl.PipelineState(1, phase=0)
            st_hs = txl.PipelineState(1, phase=0)
            st_w = txl.PipelineState(1, phase=0)
            st_vn = txl.PipelineState(1, phase=0)
            mphase, mphase_end = make_phaser()
            with txl.serial(n_p1) as it:
                chain = txl.local_scalar("int32", init=p1_chain(it))
                seq, head, bos, seq_len, nch = work_coords(chain)
                txl.ptx.ld.volatile.shared.s32(zq1[0], txl.address_of(s_tmem[1]))
                txl.cuda.tcgen05.encode_matrix_descriptor(
                    txl.address_of(bd1[0]),
                    TT[zq1[0]].ptr_to(0, 0),
                    ldo=Op.LBO_BASE,
                    sdo=SBO_UNITS,
                    swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM.value,
                )
                with mk.task("p1_kv_transpose", it):
                    kv_transpose()
                with txl.serial(nch) as n:
                    txl.ptx.ld.volatile.shared.s32(zq1[0], txl.address_of(s_tmem[1]))
                    txl.cuda.tcgen05.encode_matrix_descriptor(
                        txl.address_of(bd1[0]),
                        TT[zq1[0]].ptr_to(0, 0),
                        ldo=Op.LBO_BASE,
                        sdo=SBO_UNITS,
                        swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM.value,
                    )
                    mphase("hmw-tiles")
                    mma_item = (it, n)
                    akk_tail = p1_tail(it, n, nch, 1)
                    with mk.task("p1_mma", mma_item):
                        mk.take(l_tiles_full, 0, at=(0, st_tiles.phase), owns=tt(*P1_TILES))
                        mk.take(l_akk1_full, st_akk.stage, at=(st_akk.stage, st_akk.phase), owns=tt(P1_AKK, P1_AKK + 1))
                        txl.ptx[TC_FENCE_AFTER]()
                        mk.take(launcher, lid(mma_item), owns=(tmem(TM_W, TM_W + 64), tmem(TM_U, TM_U + 64)))
                        akk_u = txl.local_scalar(
                            "uint64",
                            init=txl.cast(st_akk.stage, "uint64") * txl.uint64(UNITS_PER_STAGE),
                        )
                        mphase("hm-WU")
                        with txl.if_(elected()), txl.then_():
                            mma_chain(tm, TM_W, op_kbg_k, op_akk1_k, ID_M128N64, False, b_units=akk_u)
                            mk.give(l_w_full, 0, at=(0,), completion="tcgen05",
                                    owns=(tmem(TM_W, TM_W + 64), tt(P1_KBG, P1_KBG + 2)))

                            mma_chain(tm, TM_U, op_vb_k, op_akk1_k, ID_M128N64, False, b_units=akk_u)
                            mk.give(l_akk1_empty, st_akk.stage, at=(st_akk.stage,), completion="tcgen05",
                                    owns=tt(P1_AKK, P1_AKK + 1, keep=txl.Not(akk_tail)))
                        st_akk.advance()
                        with txl.if_(n + txl.int32(1) < nch), txl.then_():
                            kv_transpose()
                        mphase("hmw-wT")
                        mk.take(l_w_empty, 0, at=(0, st_w.phase), owns=(tmem(TM_W, TM_W + 64), tt(P1_KBG, P1_KBG + 2)))
                        st_w.advance()
                        mphase("hmw-hs")
                        mk.take(l_hs_full, st_hs.stage, at=(st_hs.stage, st_hs.phase),
                                owns=(tmem(TM_H, TM_H + 128), tt(P1_HS, P1_HS + 4, R)))
                        txl.ptx[TC_FENCE_AFTER]()
                        hs_u = txl.local_scalar(
                            "uint64",
                            init=txl.cast(st_hs.stage, "uint64") * txl.uint64(4 * UNITS_PER_STAGE),
                        )
                        mphase("hm-Vn")
                        with txl.if_(elected()), txl.then_():
                            mma_chain(tm, TM_U, op_hs_mn, op_w_mn, ID_VN, True, a_units=hs_u)
                            mk.give(l_vn_full, 0, at=(0,), completion="tcgen05",
                                    owns=(tmem(TM_U, TM_U + 64), tt(P1_VB, P1_VB + 2), tt(P1_HS, P1_HS + 4, R),
                                          tt(P1_AKK, P1_AKK + 1, keep=akk_tail)))
                        st_hs.advance()
                        mphase("hmw-vnT")
                        mk.take(l_vn_empty, 0, at=(0, st_vn.phase), owns=(tmem(TM_U, TM_U + 64), tt(P1_VB, P1_VB + 2)))
                        st_vn.advance()
                        txl.ptx[TC_FENCE_AFTER]()
                        mphase("hm-hupd")
                        with txl.if_(elected()), txl.then_():
                            mma_chain(tm, TM_H, op_kg_k, op_vb_k, ID_HUPD, True)
                            mk.give(l_tiles_empty, 0, at=(0,), completion="tcgen05",
                                    owns=(tt(*P1_TILES), tmem(TM_H, TM_H + 128)))
                        st_tiles.advance()
                        mk.give(launcher, lid(mma_item), owns=(tmem(TM_W, TM_W + 64), tmem(TM_U, TM_U + 64)))
                        mphase_end()

        def p1_loader():
            st_kv = txl.PipelineState(2, phase=1)
            st_akk = txl.PipelineState(1, phase=1)
            st_g = txl.PipelineState(2, phase=1)
            with txl.serial(n_p1) as it:
                chain = txl.local_scalar("int32", init=p1_chain(it))
                seq, head, bos, seq_len, nch = work_coords(chain)
                bos32 = txl.local_scalar("int32", init=txl.cast(bos, "int32"))
                head8 = txl.local_scalar("int32", init=head >> txl.int32(3))
                with txl.serial(nch) as n:
                    tok0 = bos32 + n * txl.int32(CHUNK)
                    load_item = (it, n)
                    with mk.task("p1_load", load_item):
                        mk.take(l_g_empty, st_g.stage, at=(st_g.stage, st_g.phase), owns=g_stage(st_g.stage))
                        with txl.if_(elected()), txl.then_():
                            mk.take(launcher, lid(load_item), owns=(R(g_v[tok0 : tok0 + CHUNK, head, :]),
                                                               R(beta_v[tok0 : tok0 + CHUNK, head8 * 8 : head8 * 8 + 8])))
                            mk.give(l_g_full, st_g.stage, at=(st_g.stage,), completion="target", tx=G_BYTES, owns=())
                            mbg = txl.cuda.cvta_generic_to_shared(p_g.full.ptr_to([st_g.stage]))
                            for j in range(4):
                                txl.ptx[TMA_LD](
                                    TT[P1_G + st_g.stage * txl.int32(4) + txl.int32(j)].ptr_to(0, 0),
                                    txl.address_of(g_map),
                                    txl.int32(32 * j),
                                    tok0,
                                    head,
                                    mbg,
                                )
                            txl.ptx[TMA_LD](
                                s_beta_g.ptr_to([st_g.stage, 0, 0]),
                                txl.address_of(beta_map),
                                txl.int32(0),
                                tok0,
                                head8,
                                mbg,
                            )
                            mk.give(l_g_full, st_g.stage, at=(st_g.stage,), completion="target", owns=g_stage(st_g.stage))
                        st_g.advance()
                        mk.take(l_kv_empty, st_kv.stage, at=(st_kv.stage, st_kv.phase), owns=kv_stage(st_kv.stage))
                        with txl.if_(elected()), txl.then_():
                            mk.take(launcher, lid(load_item), owns=(R(k_v[tok0 : tok0 + CHUNK, head, :]),
                                                               R(v_v[tok0 : tok0 + CHUNK, head, :])))
                            mk.give(l_kv_full, st_kv.stage, at=(st_kv.stage,), completion="target", tx=KV_BYTES, owns=())
                            mb = txl.cuda.cvta_generic_to_shared(p_kv.full.ptr_to([st_kv.stage]))
                            for tmap, half in ((k_map, 0), (v_map, 1)):
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[
                                            P1_KV
                                            + st_kv.stage * txl.int32(4)
                                            + txl.int32((d0 // 64) * 2 + half)
                                        ].ptr_to(0, 0),
                                        txl.address_of(tmap),
                                        txl.int32(d0),
                                        tok0,
                                        head,
                                        mb,
                                    )
                            with txl.if_(n + txl.int32(1) < nch), txl.then_():
                                for tmap in (k_map, v_map):
                                    for d0 in (0, 64):
                                        txl.ptx[TMA_PREFETCH](
                                            txl.address_of(tmap),
                                            txl.int32(d0),
                                            tok0 + txl.int32(CHUNK),
                                            head,
                                        )
                                for d0 in (0, 32, 64, 96):
                                    txl.ptx[TMA_PREFETCH](
                                        txl.address_of(g_map),
                                        txl.int32(d0),
                                        tok0 + txl.int32(CHUNK),
                                        head,
                                    )
                                txl.ptx[TMA_PREFETCH](
                                    txl.address_of(akk_map), txl.int32(0), tok0 + txl.int32(CHUNK), head
                                )
                            mk.give(l_kv_full, st_kv.stage, at=(st_kv.stage,), completion="target", owns=kv_stage(st_kv.stage))
                        st_kv.advance()
                        mk.take(l_akk1_empty, st_akk.stage, at=(st_akk.stage, st_akk.phase), owns=tt(P1_AKK, P1_AKK + 1))
                        with txl.if_(elected()), txl.then_():
                            mk.take(launcher, lid(load_item), owns=R(akk_v[tok0 : tok0 + CHUNK, head, :]))
                            mk.give(l_akk1_full, st_akk.stage, at=(st_akk.stage,), completion="target", tx=AQK_BYTES,
                                    owns=())
                            mb2 = txl.cuda.cvta_generic_to_shared(p_akk1.full.ptr_to([st_akk.stage]))
                            txl.ptx[TMA_LD](
                                TT[P1_AKK + st_akk.stage].ptr_to(0, 0),
                                txl.address_of(akk_map),
                                txl.int32(0),
                                tok0,
                                head,
                                mb2,
                            )
                            mk.give(l_akk1_full, st_akk.stage, at=(st_akk.stage,), completion="target",
                                    owns=tt(P1_AKK, P1_AKK + 1))
                        st_akk.advance()

        def p1_storer():
            st_hs = txl.PipelineState(1, phase=0)
            with txl.serial(n_p1) as it:
                chain = txl.local_scalar("int32", init=p1_chain(it))
                seq, head, bos, seq_len, nch = work_coords(chain)
                cb = chunk_base(seq)
                with mk.task("p1_store", it):
                  with txl.serial(nch) as n:
                    mk.take(l_hs_full, st_hs.stage, at=(st_hs.stage, st_hs.phase),
                            owns=(tt(P1_HS, P1_HS + 4, R),
                                  W(eg_v[bos + txl.cast(n * txl.int32(CHUNK), "int64") : bos + txl.cast((n + txl.int32(1)) * txl.int32(CHUNK), "int64"), head, :])))
                    hs_tail = p1_tail(it, n, nch, 1)
                    with txl.if_(elected()), txl.then_():
                        txl.ptx[FENCE_ASYNC]()
                        idx = (cb + n) * txl.int32(H) + head
                        mk.take(launcher, lid((it, n)), owns=W(hsnap_v[cb + n, head]))
                        for d0 in (0, 64):
                            txl.ptx[TMA_ST](
                                txl.address_of(h_map),
                                txl.int32(d0),
                                txl.int32(0),
                                idx,
                                TT[
                                    P1_HS + st_hs.stage * txl.int32(4) + txl.int32((d0 // 64) * 2)
                                ].ptr_to(0, 0),
                            )
                        txl.ptx[BULK_COMMIT]()
                        txl.ptx[BULK_WAIT_READ](0)
                        mk.give(l_hs_empty, st_hs.stage, at=(st_hs.stage,),
                                owns=tt(P1_HS, P1_HS + 4, R, keep=txl.Not(hs_tail)))
                        mk.give(l_phase, 0, at=PHASE, owns=tt(P1_HS, P1_HS + 4, R, keep=hs_tail))
                    st_hs.advance()

                  with txl.if_(elected()), txl.then_():
                    txl.ptx[BULK_WAIT](0)
                    txl.ptx["fence.proxy.async.global"]()
                    mk.give(l_ready, chain, at=(chain, epoch),
                            owns=(W(hsnap_v[cb : cb + nch, head]), W(eg_v[bos : bos + txl.cast(seq_len, "int64"), head, :])))

        with cg:
            p1_compute()
            with mk.task("phase_join_compute", 0):
                compute_first = (tt(P1_KV + 4, P1_KV + 8, keep=p1_two), tt(T6, T6 + 2))
                mk.take(l_phase, 0, at=PHASE, owns=compute_first + (tmem(TM_DH, TM_DH + 128),))
                # A launch return of W is per warp: each warp returns its eighth of the stages and its own lanes
                # of the state gradient's columns (it later reads and writes only those lanes).
                jw = txl.warp_id_in_role()
                jlo = TM_DH + (jw >> 2) * 64
                mk.give(launcher, 0, owns=(tt_part(P1_KV + 4, P1_KV + 8, jw, keep=p1_two), tt_part(T6, T6 + 2, jw),
                                           W((s_tmem, (jw & 3) * 32, (jw & 3) * 32 + 32, jlo, jlo + 64))))
            tm = tmem_preamble()
            wr = txl.warp_id_in_role()
            lane = txl.lane_id()
            wg = txl.local_scalar("int32", init=wr >> 2)
            quad = txl.local_scalar("int32", init=wr & 3)
            x = txl.local_scalar("int32", init=quad * 32 + lane)
            row0 = txl.local_scalar("int32", init=wg * 32)
            x64 = txl.cast(x, "int64")
            xs = txl.local_scalar("int32", init=x >> 6)
            xr = txl.local_scalar("int32", init=x & 63)
            tid_all = txl.local_scalar("int32", init=wr * 32 + lane)
            phalf = txl.local_scalar("int32", init=x & 1)
            pcol = txl.local_scalar("int32", init=x & ~1)
            prow0 = txl.local_scalar("int32", init=row0 + phalf * 16)
            ps = txl.local_scalar("int32", init=pcol >> 6)
            pr = txl.local_scalar("int32", init=pcol & 63)
            is_odd = phalf != txl.int32(0)
            cyc = txl.local_scalar("int32", init=txl.int32(0))

            def tmem_at(col):
                return txl.cast(tm[0] + col + (quad << 21), "uint32")

            def dh_fragment(keep=True):
                """This warp's lanes and value columns of the state gradient in Tensor Memory."""
                lo = TM_DH + wg * 64
                return W((s_tmem, quad * 32, quad * 32 + 32, lo, keep_hi(keep, lo, lo + 64)))

            def ld32(regs, col, base=0):
                txl.ptx[TC_LD32](*(regs[base + i] for i in range(32)), tmem_at(col))

            def ld8(regs, col, base=0):
                txl.ptx[TC_LD8](*(regs[base + i] for i in range(8)), tmem_at(col))

            def ld4(regs, col, base=0):
                txl.ptx[TC_LD4](*(regs[base + i] for i in range(4)), tmem_at(col))

            def st_row(stage0, col0, words, wbase=0, nunits=4):
                """Write this thread's row x, columns [col0, col0 + 8*nunits) of the [128][64] tile at stage0/stage0+1."""
                for u in range(nunits):
                    txl.ptx["st.shared.v4.b32"](
                        TT[stage0 + xs].ptr_to(xr, col0 + 8 * u),
                        words[wbase + 4 * u],
                        words[wbase + 4 * u + 1],
                        words[wbase + 4 * u + 2],
                        words[wbase + 4 * u + 3],
                    )

            def st_pair_rows(stage0, words):
                """Pair layout: rows pcol and pcol+1, columns [prow0, prow0+16): words[0:8] row pcol, words[8:16] row pcol+1."""
                for r in range(2):
                    for u in range(2):
                        txl.ptx["st.shared.v4.b32"](
                            TT[stage0 + ps].ptr_to(pr + r, prow0 + 8 * u),
                            words[8 * r + 4 * u],
                            words[8 * r + 4 * u + 1],
                            words[8 * r + 4 * u + 2],
                            words[8 * r + 4 * u + 3],
                        )

            def bar_all():
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(256))

            def bar_wg():
                txl.ptx.bar.sync(txl.uint32(2) + txl.cast(wg, "uint32"), txl.uint32(128))

            def twait(nm, owns):
                mk.take(LTC[nm], 0, at=(0, cyc & txl.int32(1)), owns=owns)
                txl.ptx[TC_FENCE_AFTER]()

                txl.ptx[FENCE_ASYNC]()
                txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))

            def marrive(nm, owns):
                txl.ptx[TC_FENCE_BEFORE]()
                mk.give(LMB[nm], 0, at=(0,), owns=owns)

            def lo(w):
                return txl.reinterpret(w << txl.uint32(16), ty="float32")

            def hi(w):
                return txl.reinterpret(w & txl.uint32(0xFFFF0000), ty="float32")

            def shfl_xor1(val):
                r = txl.local_scalar("uint32")
                txl.ptx.shfl_sync.bfly.b32(
                    r,
                    txl.reinterpret(val, ty="uint32"),
                    txl.uint32(1),
                    txl.uint32(0x1F),
                    txl.uint32(0xFFFFFFFF),
                )
                return txl.reinterpret(r, ty="float32")

            def q_ptr(c, col):
                return TT[ST_Q + (col >> 6)].ptr_to(c, col & 63)

            def k_ptr(c, col):
                return TT[ST_K + (col >> 6)].ptr_to(c, col & 63)

            def v_ptr(c, col):
                return TT[ST_V + (col >> 6)].ptr_to(c, col & 63)

            def e_ptr(c, col):
                return TT[ST_G + (col >> 6)].ptr_to(c, col & 63)

            def load_transpose_frag(base, frag):
                """Load this warp's 32x32 block as four groups of four 8x8 fragments."""
                col0 = (quad & txl.int32(1)) * txl.int32(32)
                tile = TT[base + xs]
                for rb in range(2):
                    for cb in range(2):
                        o = 4 * (2 * rb + cb)
                        txl.ptx["ldmatrix.sync.aligned.m8n8.x4.shared.b16"](
                            frag[o],
                            frag[o + 1],
                            frag[o + 2],
                            frag[o + 3],
                            tile.m8n8x4(row0 + txl.int32(16 * rb), col0 + txl.int32(16 * cb), lane),
                        )

            def store_transpose_frag(base, frag):
                """Transpose those fragments in place, turning [token,channel] into [channel,token]."""
                col0 = (quad & txl.int32(1)) * txl.int32(32)
                tile = TT[base + xs]
                mm = lane >> txl.int32(3)
                jj = lane & txl.int32(7)
                for rb in range(2):
                    for cb in range(2):
                        o = 4 * (2 * rb + cb)

                        ptr = tile.ptr_to(
                            col0 + txl.int32(16 * cb) + (mm >> txl.int32(1)) * txl.int32(8) + jj,
                            row0 + txl.int32(16 * rb) + (mm & txl.int32(1)) * txl.int32(8),
                        )
                        txl.ptx["stmatrix.sync.aligned.m8n8.x4.trans.shared.b16"](
                            ptr, frag[o], frag[o + 1], frag[o + 2], frag[o + 3]
                        )

            enA = txl.alloc_local([16], "float32")
            enB = txl.alloc_local([16], "float32")
            egcw = txl.alloc_local([16], "uint32")
            t4 = txl.alloc_local([4], "float32")
            acc = txl.alloc_local([64], "float32")
            wds = txl.alloc_local([32], "uint32")
            dgv = txl.alloc_local([32], "float32")
            gn = txl.local_scalar("float32")
            egn = txl.local_scalar("float32")
            dgk = txl.local_scalar("float32")
            dgk_k = txl.local_scalar("float32")
            t0 = txl.local_scalar("float32")
            t1 = txl.local_scalar("float32")
            u16 = txl.local_scalar("uint16")
            u16b = txl.local_scalar("uint16")

            def ex2(dst, val):
                txl.ptx.ex2.approx.ftz.f32(dst, val)

            def rcp(dst, val):
                txl.ptx.rcp.approx.ftz.f32(dst, val)

            def load_u16_pair(words, i, ptr):
                if i % 2 == 0:
                    txl.ptx.ld.global_.nc.u16(u16, ptr)
                else:
                    txl.ptx.ld.global_.nc.u16(u16b, ptr)
                    txl.ptx.mov.b32(words[i >> 1], u16, u16b)

            def load_u16_pair_sh(words, i, ptr):
                if i % 2 == 0:
                    txl.ptx.ld.shared.u16(u16, ptr)
                else:
                    txl.ptx.ld.shared.u16(u16b, ptr)
                    txl.ptx.mov.b32(words[i >> 1], u16, u16b)

            def shfl_xor1_u32(val):
                r = txl.local_scalar("uint32")
                txl.ptx.shfl_sync.bfly.b32(
                    r, val, txl.uint32(1), txl.uint32(0x1F), txl.uint32(0xFFFFFFFF)
                )
                return r

            def gcol_ptr(tensor, i):
                """Global pointer to row (row0+i) of this thread's column (clamped to the last valid row)."""
                tokc = tok0 + txl.cast(txl.min(row0 + txl.int32(i), rows - txl.int32(1)), "int64")
                return tensor.ptr_to([tokc * HK64 + gcol])

            def s_beta_row(c):
                b = txl.local_scalar("float32")
                txl.ptx.ld.shared.f32(b, txl.address_of(s_beta[c]))
                return b

            def wsel(cond, a, b):
                return txl.Select(cond, a, b)

            phase, phase_end = make_phaser()

            with txl.serial(n_p2) as i2:
                work = txl.local_scalar("int32", init=p2_chain(i2))
                seq, head, bos, seq_len, nch = work_coords(work)
                head64 = txl.cast(head, "int64")
                gcol = txl.local_scalar("int64", init=head64 * txl.int64(D) + x64)
                with txl.serial(nch) as rn:
                    n = nch - txl.int32(1) - rn
                    par = cyc & txl.int32(1)

                    rows = txl.int32(CHUNK)
                    last = txl.int32(CHUNK - 1)
                    tok0 = txl.local_scalar(
                        "int64", init=bos + txl.cast(n * txl.int32(CHUNK), "int64")
                    )
                    x_base = txl.local_scalar(
                        "int64", init=(tok0 + txl.cast(row0, "int64")) * HK64 + gcol
                    )

                    phase("w-in")
                    first = cyc == txl.int32(0)
                    later = txl.Not(first)
                    chain_start = rn == txl.int32(0)
                    rows_of = lambda view: W(view[tok0 : tok0 + CHUNK, head, :])
                    # The first cycle's own arrival on barrier 1, in an occurrence of its own (a give and its take
                    # belong to different Tile occurrences).
                    with txl.if_(first), txl.then_():
                        with mk.task("p2_compute_arrive", cyc):
                            mk.give(l_bar1, 0, at=(1,), owns=())
                    with mk.task("p2_compute", cyc):
                        mk.take(l_in_full, 0, at=(0, par), owns=W(s_beta_in[0:CHUNK, 0:8]))
                        mk.take(l_eg_full, 0, at=(0, par), owns=())
                        # What the launch holds for this cycle, each warp its part, before the 256-thread barrier
                        # that orders every later access after all of them: pass 1's stages on the first cycle (as
                        # returned at barrier 5), this warp's state-gradient lanes at a chain's first chunk.
                        mk.take(launcher, cyc, owns=(tt_part(T3, DVB + 2, wr, keep=first), tt_part(T6, T6 + 2, wr, keep=first),
                                                     dh_fragment(keep=chain_start)))
                        mk.take(launcher, cyc, owns=(W(s_dgk[0 : keep_hi(first, 0, 2), 0:128]),
                                                     rows_of(dq_v), rows_of(dk_v), rows_of(dv_v),
                                                     W(db_v[tok0 : tok0 + CHUNK, head : head + 1]), R(dht_v[work])))
                        phase("w-xT")
                        twait("xT_done", (tt(ST_G, ST_G + 2), tt(ST_Q, ST_V + 2), tmem(S1, S4 + 64), tt(T1, T3),
                                          W(s_beta[0:CHUNK])))
                        phase("c0")
                        with txl.if_(lane < txl.int32(8)), txl.then_():
                            btok = wr * txl.int32(8) + lane
                            txl.ptx.ld.shared.u16(u16, s_beta_in.ptr_to([btok, head & txl.int32(7)]))
                            txl.ptx.st.shared.f32(
                                txl.address_of(s_beta[btok]), lo(txl.cast(u16, "uint32"))
                            )

                        egf = txl.alloc_local([32], "float32")
                        xf = txl.alloc_local([32], "float32")
                        qw = txl.alloc_local([16], "uint32")
                        kw = txl.alloc_local([16], "uint32")
                        t3w = txl.alloc_local([16], "uint32")
                        qc = txl.alloc_local([16], "uint32")
                        kc = txl.alloc_local([16], "uint32")
                        vc = txl.alloc_local([16], "uint32")
                        prep0 = txl.local_scalar("uint64")
                        prep1 = txl.local_scalar("uint64")
                        scale_pair = txl.local_scalar("uint64", init=txl.cuda.make_float2(scale, scale))
                        bpair = txl.alloc_local([2], "float32")

                        ld32(xf, S2 + wg * 32)
                        txl.ptx[WAIT_LD]()
                        mk.take(l_bar1, 0, at=(1,), owns=W(s_dgk[0 : keep_hi(later, 0, 2), 0:128]))
                        for half in range(2):
                            vb32 = txl.alloc_local([16], "float32")
                            for p in range(8):
                                i = 16 * half + 2 * p
                                txl.ptx["ld.shared.v2.f32"](
                                    bpair[0], bpair[1], txl.address_of(s_beta[row0 + i])
                                )
                                txl.assign(vb32[2 * p], xf[i] * bpair[0])
                                txl.assign(vb32[2 * p + 1], xf[i + 1] * bpair[1])
                                pack_bf16x2(vc[i >> 1], xf[i], xf[i + 1])
                            txl.ptx[TC_ST16](
                                tmem_at(S2 + wg * 32 + 16 * half), *(vb32[j] for j in range(16))
                            )
                        txl.ptx[WAIT_ST]()
                        st_row(ST_V, row0, vc, 0, 4)

                        ld4(t4, S1 + 60)
                        ld32(egf, S1 + wg * 32)
                        ld32(xf, S3 + wg * 32)
                        txl.ptx[WAIT_LD]()
                        txl.assign(egn, t4[3])
                        for i in range(16):
                            txl.ptx["mul.rn.f32x2"](
                                prep0,
                                txl.cuda.make_float2(xf[2 * i], xf[2 * i + 1]),
                                txl.cuda.make_float2(egf[2 * i], egf[2 * i + 1]),
                            )
                            txl.ptx["mul.rn.f32x2"](prep0, prep0, scale_pair)
                            pack_bf16x2(qw[i], txl.cuda.float2_x(prep0), txl.cuda.float2_y(prep0))
                            pack_bf16x2(qc[i], xf[2 * i], xf[2 * i + 1])
                            pack_bf16x2(egcw[i], egf[2 * i], egf[2 * i + 1])

                        for half in range(2):
                            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x16.b32"](
                                *(xf[16 * half + j] for j in range(16)),
                                tmem_at(S4 + wg * 32 + 16 * half),
                            )
                            txl.ptx[WAIT_LD]()
                            for pp in range(8):
                                i = 8 * half + pp
                                txl.ptx["ld.shared.v2.f32"](
                                    bpair[0], bpair[1], txl.address_of(s_beta[row0 + 2 * i])
                                )
                                rcp(t0, egf[2 * i])
                                rcp(t1, egf[2 * i + 1])
                                txl.ptx["mul.rn.f32x2"](
                                    prep0,
                                    txl.cuda.make_float2(xf[2 * i], xf[2 * i + 1]),
                                    txl.cuda.make_float2(t0, t1),
                                )
                                pack_bf16x2(kw[i], txl.cuda.float2_x(prep0), txl.cuda.float2_y(prep0))
                                txl.ptx["mul.rn.f32x2"](
                                    prep1,
                                    txl.cuda.make_float2(xf[2 * i], xf[2 * i + 1]),
                                    txl.cuda.make_float2(egf[2 * i], egf[2 * i + 1]),
                                )
                                txl.ptx["mul.rn.f32x2"](
                                    prep1, prep1, txl.cuda.make_float2(bpair[0], bpair[1])
                                )
                                pack_bf16x2(t3w[i], txl.cuda.float2_x(prep1), txl.cuda.float2_y(prep1))
                                pack_bf16x2(kc[i], xf[2 * i], xf[2 * i + 1])

                        phase("w-chunk")
                        mk.take(LTC["chunk_done"], 0, at=(0, par ^ txl.int32(1)),
                                owns=(tt(T3, DVB + 2, keep=later), tt(T6, T6 + 2, keep=later),
                                      tmem(TM_DH, TM_DH + 128, keep=later & txl.Not(chain_start))))
                        txl.ptx[TC_FENCE_AFTER]()
                        txl.ptx[FENCE_ASYNC]()
                        phase("c1")
                        st_row(T1, row0, qw, 0, 4)
                        st_row(T2, row0, kw, 0, 4)
                        st_row(T3, row0, t3w, 0, 4)
                        txl.ptx[FENCE_ASYNC]()
                        marrive("t_early", (tt(T1, T3 + 2), tmem(S1, S4 + 64)))
                        phase("c1c")

                        phase("w-h")
                        mk.take(l_h_full, 0, at=(0, par), owns=tt(S_H, S_H + 4, R))
                        txl.ptx[TC_FENCE_AFTER]()
                        phase("c2")
                        dgk2 = txl.local_scalar(
                            "uint64", init=txl.cuda.make_float2(txl.float32(0.0), txl.float32(0.0))
                        )
                        hst = txl.local_scalar("int32", init=wg * 2 + xs)
                        dbase = (
                            (txl.cast(seq, "int64") * txl.int64(H) + head64) * txl.int64(D) + x64
                        ) * txl.int64(D) + txl.cast(wg * 64, "int64")
                        with txl.if_(rn == txl.int32(0)):
                            with txl.then_():
                                for m in range(8):
                                    txl.ptx[
                                        "ld.global.nc.L1::no_allocate.L2::evict_normal.L2::256B.v8.f32"
                                    ](
                                        *(acc[8 * m + i] for i in range(8)),
                                        dht.ptr_to([dbase + txl.int64(8 * m)]),
                                    )
                            with txl.else_():
                                ld32(acc, TM_DH + wg * 64)
                                ld32(acc, TM_DH + wg * 64 + 32, 32)
                                txl.ptx[WAIT_LD]()
                        for half in range(2):
                            hc = wg * 64 + 32 * half
                            a0 = 32 * half

                            for p in range(16):
                                dpair = txl.local_scalar("uint64")
                                txl.ptx["mul.rn.f32x2"](
                                    dpair,
                                    txl.cuda.make_float2(acc[a0 + 2 * p], acc[a0 + 2 * p + 1]),
                                    txl.cuda.make_float2(egn, egn),
                                )
                                txl.assign(acc[a0 + 2 * p], txl.cuda.float2_x(dpair))
                                txl.assign(acc[a0 + 2 * p + 1], txl.cuda.float2_y(dpair))
                            for u in range(4):
                                txl.ptx["ld.shared.v4.b32"](
                                    wds[0],
                                    wds[1],
                                    wds[2],
                                    wds[3],
                                    TT[S_H + hst].ptr_to(xr, 32 * half + 8 * u),
                                )
                                for p in range(4):
                                    txl.ptx["fma.rn.f32x2"](
                                        dgk2,
                                        txl.cuda.make_float2(lo(wds[p]), hi(wds[p])),
                                        txl.cuda.make_float2(
                                            acc[a0 + 8 * u + 2 * p], acc[a0 + 8 * u + 2 * p + 1]
                                        ),
                                        dgk2,
                                    )
                            for p in range(16):
                                pack_bf16x2(wds[p], acc[a0 + 2 * p], acc[a0 + 2 * p + 1])
                            for u in range(4):
                                txl.ptx["st.shared.v4.b32"](
                                    TT[DHB + hst].ptr_to(xr, 32 * half + 8 * u),
                                    wds[4 * u],
                                    wds[4 * u + 1],
                                    wds[4 * u + 2],
                                    wds[4 * u + 3],
                                )
                            txl.ptx[TC_ST32](tmem_at(TM_DH + hc), *(acc[a0 + i] for i in range(32)))
                        txl.assign(dgk, txl.cuda.float2_x(dgk2) + txl.cuda.float2_y(dgk2))
                        txl.ptx[WAIT_ST]()
                        txl.ptx[FENCE_ASYNC]()
                        marrive("dhb_ready", (tt(DHB, DHB + 4), tmem(TM_DH, TM_DH + 128)))

                        def readout_to_tile(slot, stage0):
                            ld32(acc, slot + wg * 32)
                            txl.ptx[WAIT_LD]()
                            for p in range(16):
                                pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])
                            st_row(stage0, row0, wds, 0, 4)
                            txl.ptx[FENCE_ASYNC]()

                        phase("w-Z")
                        twait("Z_done", tmem(S2, S2 + 64))
                        phase("c3")
                        readout_to_tile(S2, ZT)
                        marrive("zT_ready", (tt(ZT, ZT + 2), tmem(S2, S2 + 64)))
                        phase("w-dv2")
                        twait("dv2_done", tmem(S3, S3 + 64))
                        phase("c5")
                        readout_to_tile(S3, DV2)
                        marrive("dv2T_ready", (tt(DV2, DV2 + 2), tmem(S3, S3 + 64)))
                        phase("w-Vn")
                        twait("Vn_done", tmem(S2, S2 + 64))
                        phase("c4")
                        readout_to_tile(S2, T6)
                        marrive("vnT_ready", (tt(T6, T6 + 2), tmem(S2, S2 + 64)))

                        def readout64(slot, stage, mask, scale_by=None, negate=False):
                            ld32(acc, slot + wg * 32)
                            txl.ptx[WAIT_LD]()
                            cc = quad * 16 + lane
                            with txl.if_(lane < txl.int32(16)), txl.then_():
                                for p in range(16):
                                    vv2 = []
                                    for e in range(2):
                                        jj = row0 + 2 * p + e
                                        val = acc[2 * p + e]
                                        if scale_by is not None:
                                            val = val * scale_by
                                        if negate:
                                            val = txl.float32(0.0) - val
                                        vv2.append(
                                            val
                                            if mask is None
                                            else txl.Select(mask(cc, jj), val, txl.float32(0.0))
                                        )
                                    pack_bf16x2(wds[p], vv2[0], vv2[1])
                                for u in range(4):
                                    txl.ptx["st.shared.v4.b32"](
                                        TT[stage].ptr_to(cc, row0 + 8 * u),
                                        wds[4 * u],
                                        wds[4 * u + 1],
                                        wds[4 * u + 2],
                                        wds[4 * u + 3],
                                    )
                            txl.ptx[FENCE_ASYNC]()

                        def readout64_half(slot, stage, mask, negate=False):
                            txl.ptx[TC_LD_HALF32](*(acc[i] for i in range(16)), tmem_at(slot + wg * 32))
                            txl.ptx[WAIT_LD]()
                            cc0 = quad * 16 + (lane >> txl.int32(2))
                            cc1 = cc0 + txl.int32(8)
                            for rep in range(4):
                                jj0 = row0 + txl.int32(8 * rep) + (lane & txl.int32(3)) * txl.int32(2)
                                jj1 = jj0 + txl.int32(1)
                                v00 = acc[4 * rep]
                                v01 = acc[4 * rep + 1]
                                v10 = acc[4 * rep + 2]
                                v11 = acc[4 * rep + 3]
                                if negate:
                                    v00 = txl.float32(0.0) - v00
                                    v01 = txl.float32(0.0) - v01
                                    v10 = txl.float32(0.0) - v10
                                    v11 = txl.float32(0.0) - v11
                                if mask is not None:
                                    v00 = txl.Select(mask(cc0, jj0), v00, txl.float32(0.0))
                                    v01 = txl.Select(mask(cc0, jj1), v01, txl.float32(0.0))
                                    v10 = txl.Select(mask(cc1, jj0), v10, txl.float32(0.0))
                                    v11 = txl.Select(mask(cc1, jj1), v11, txl.float32(0.0))
                                pack_bf16x2(wds[2 * rep], v00, v01)
                                pack_bf16x2(wds[2 * rep + 1], v10, v11)
                            tile = TT[stage]
                            for half in range(2):
                                txl.ptx["stmatrix.sync.aligned.m8n8.x4.shared.b16"](
                                    tile.m8n8x4(
                                        quad * txl.int32(16), row0 + txl.int32(16 * half), lane
                                    ),
                                    wds[4 * half],
                                    wds[4 * half + 1],
                                    wds[4 * half + 2],
                                    wds[4 * half + 3],
                                )
                            txl.ptx[FENCE_ASYNC]()

                        phase("w-dAs")
                        twait("dAs_done", (tmem(S4, S4 + 64), tt(ZT, ZT + 2)))
                        phase("c8")

                        readout64_half(S4, DAM, lambda cc, jj: jj < cc)
                        marrive("dAm_ready", (tt(DAM, DAM + 1), tmem(S4, S4 + 64)))
                        phase("w-dAqk")
                        twait("dAqk_done", tmem(S1, S1 + 64))
                        phase("c7")

                        readout64_half(S1, T5, lambda cc, jj: jj <= cc)
                        marrive("dAqk_tile_ready", (tt(T5, T5 + 1), tmem(S1, S1 + 64)))
                        twait("dk_done", (tmem(S5, S5 + 64), tt(DHB, DHB + 4), tt(T6, T6 + 2)))
                        phase("w-dvb")
                        twait("dvb_done", (tmem(S3, S3 + 64), tt(DVB, DVB + 2)))
                        phase("passA")

                        pbx = txl.local_scalar("int32", init=txl.int32(PB0) + wg * txl.int32(PB1 - PB0))

                        def pass_a(full):
                            assert full
                            pa_acc = txl.local_scalar("uint64")
                            pa_v = txl.local_scalar("uint64")
                            pa_db = txl.local_scalar("uint64")
                            pa_dv = txl.local_scalar("uint64")
                            pa_word = txl.local_scalar("uint32")
                            ld8(acc, S3 + wg * 32, 0)
                            txl.ptx[WAIT_LD]()
                            for b in range(4):
                                ab = 8 * (b % 2)
                                if b < 3:
                                    ld8(acc, S3 + wg * 32 + 8 * (b + 1), 8 * ((b + 1) % 2))
                                vq = txl.alloc_local([4], "uint32")
                                txl.ptx["ld.shared.v4.b32"](
                                    vq[0], vq[1], vq[2], vq[3], TT[ST_V + xs].ptr_to(xr, row0 + 8 * b)
                                )
                                dbp = txl.alloc_local([8], "float32")
                                for p in range(4):
                                    i = 8 * b + 2 * p
                                    txl.assign(
                                        pa_acc,
                                        txl.cuda.make_float2(acc[ab + 2 * p], acc[ab + 2 * p + 1]),
                                    )
                                    txl.assign(pa_v, txl.cuda.make_float2(lo(vq[p]), hi(vq[p])))
                                    txl.ptx["mul.rn.f32x2"](pa_db, pa_acc, pa_v)
                                    txl.assign(dbp[2 * p], txl.cuda.float2_x(pa_db))
                                    txl.assign(dbp[2 * p + 1], txl.cuda.float2_y(pa_db))
                                    txl.ptx["ld.shared.v2.f32"](
                                        t4[0], t4[1], txl.address_of(s_beta[row0 + i])
                                    )
                                    txl.ptx["mul.rn.f32x2"](
                                        pa_dv, pa_acc, txl.cuda.make_float2(t4[0], t4[1])
                                    )
                                    pack_bf16x2(
                                        pa_word, txl.cuda.float2_x(pa_dv), txl.cuda.float2_y(pa_dv)
                                    )
                                    txl.ptx["st.global.L1::no_allocate.b16"](
                                        dv.ptr_to([x_base + txl.int64(i * HK)]),
                                        txl.cast(pa_word, "uint16"),
                                    )
                                    txl.ptx["st.global.L1::no_allocate.b16"](
                                        dv.ptr_to([x_base + txl.int64((i + 1) * HK)]),
                                        txl.cast(pa_word >> txl.uint32(16), "uint16"),
                                    )

                                for e in range(8):
                                    i = 8 * b + e
                                    txl.ptx.st.shared.f32(
                                        TT[pbx + (i >> 4)].ptr_to(4 * (i & 15) + quad, 2 * lane), dbp[e]
                                    )

                                dvw = txl.alloc_local([4], "uint32")
                                for p in range(4):
                                    pack_bf16x2(dvw[p], acc[ab + 2 * p], acc[ab + 2 * p + 1])
                                txl.ptx["st.shared.v4.b32"](
                                    TT[DVB + xs].ptr_to(xr, row0 + 8 * b),
                                    dvw[0],
                                    dvw[1],
                                    dvw[2],
                                    dvw[3],
                                )
                                if b < 3:
                                    txl.ptx[WAIT_LD]()

                        pass_a(True)
                        txl.ptx[FENCE_ASYNC]()
                        marrive("dv_epi_done", (tt(DVB, DVB + 2), tmem(S3, S3 + 64)))
                        phase("w-X")
                        twait("X_done", tmem(S1, S1 + 64))
                        phase("c9")
                        readout64_half(S1, T6, None)
                        marrive("X_ready", (tt(T6, T6 + 2), tmem(S1, S1 + 64)))
                        phase("dbv")
                        bar_wg()
                        tq = lane & txl.int32(3)
                        ti = quad * 8 + (lane >> 2)
                        srow = (quad & txl.int32(1)) * 32 + lane
                        dsum_v = txl.local_scalar("float32", init=txl.float32(0.0))
                        for u in range(8):
                            txl.ptx["ld.shared.v4.f32"](
                                t4[0], t4[1], t4[2], t4[3], TT[pbx + (quad >> 1)].ptr_to(srow, 8 * u)
                            )
                            txl.assign(dsum_v, dsum_v + ((t4[0] + t4[1]) + (t4[2] + t4[3])))

                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_mid_free, 0, at=(0,), owns=(tt(ST_Q, ST_V + 2), W(s_beta_in[0:CHUNK, 0:8])))
                        phase("w-Y")
                        twait("Y_done", (tmem(S2, S2 + 64), tt(T5 + 1, T5 + 2)))
                        phase("c10")
                        readout64_half(S2, T5 + 1, lambda cc, jj: jj < cc, negate=True)
                        marrive("intra_ready", (tt(T5 + 1, T5 + 2), tmem(S2, S2 + 64)))

                        phase("w-epi")
                        twait("dq2_done", (tmem(S4, S4 + 64), W(s_beta1[0, 0:CHUNK])))
                        phase("epi")
                        dgk_k2 = txl.local_scalar(
                            "uint64", init=txl.cuda.make_float2(txl.float32(0.0), txl.float32(0.0))
                        )

                        def q_loads(b, base):
                            ld8(acc, S4 + wg * 32 + 8 * b, base)

                        def k_loads(b, base):
                            ld4(acc, S5 + wg * 32 + 4 * b, base + 0)
                            ld4(acc, S6 + wg * 32 + 4 * b, base + 4)
                            ld4(acc, S3 + wg * 32 + 4 * b, base + 8)

                        def epilogue(full):
                            assert full
                            pair0 = txl.local_scalar("uint64")
                            pair1 = txl.local_scalar("uint64")
                            pair2 = txl.local_scalar("uint64")
                            pair3 = txl.local_scalar("uint64")
                            pair4 = txl.local_scalar("uint64")
                            pair5 = txl.local_scalar("uint64")

                            q_loads(0, 0)
                            txl.ptx[WAIT_LD]()
                            for b in range(4):
                                ab = 8 * (b % 2)
                                if b < 3:
                                    q_loads(b + 1, 8 * ((b + 1) % 2))
                                for p in range(4):
                                    i = 8 * b + 2 * p

                                    # Consume raw bf16 diagonal bits from the helper copy.
                                    txl.ptx.ld.shared.u16(u16, s_beta1.ptr_to([0, row0 + i]))
                                    txl.assign(enA[i >> 1], bf16_bits_to_f32(u16))
                                    txl.ptx.ld.shared.u16(u16, s_beta1.ptr_to([0, row0 + i + 1]))
                                    txl.assign(enB[i >> 1], bf16_bits_to_f32(u16))
                                    txl.ptx["mul.rn.f32x2"](
                                        pair1,
                                        txl.cuda.make_float2(lo(egcw[i >> 1]), hi(egcw[i >> 1])),
                                        txl.cuda.make_float2(scale, scale),
                                    )
                                    txl.ptx["mul.rn.f32x2"](
                                        pair0,
                                        txl.cuda.make_float2(acc[ab + 2 * p], acc[ab + 2 * p + 1]),
                                        pair1,
                                    )
                                    txl.ptx["st.global.L1::no_allocate.f32"](
                                        dq.ptr_to([x_base + txl.int64(i * HK)]),
                                        txl.cuda.float2_x(pair0),
                                    )
                                    txl.ptx["st.global.L1::no_allocate.f32"](
                                        dq.ptr_to([x_base + txl.int64((i + 1) * HK)]),
                                        txl.cuda.float2_y(pair0),
                                    )
                                    # Match the q MMA's bf16-diagonal * bf16-(k/eg)
                                    # factorization, then remove it before multiplying by q.
                                    txl.ptx["mul.rn.f32x2"](
                                        pair4,
                                        txl.cuda.make_float2(enA[i >> 1], enB[i >> 1]),
                                        txl.cuda.make_float2(lo(kw[i >> 1]), hi(kw[i >> 1])),
                                    )
                                    txl.ptx["mul.rn.f32x2"](pair4, pair4, pair1)
                                    txl.ptx["sub.rn.f32x2"](pair5, pair0, pair4)
                                    txl.ptx["mul.rn.f32x2"](
                                        pair1,
                                        txl.cuda.make_float2(lo(qc[i >> 1]), hi(qc[i >> 1])),
                                        pair5,
                                    )
                                    txl.assign(dgv[i], txl.cuda.float2_x(pair1))
                                    txl.assign(dgv[i + 1], txl.cuda.float2_y(pair1))
                                if b < 3:
                                    txl.ptx[WAIT_LD]()
                            twait("dkt_done", (tmem(S3, S3 + 64), tmem(S6, S6 + 64), tt(T1, T3)))

                            dbx = 2 * wg
                            k_loads(0, 0)
                            txl.ptx[WAIT_LD]()
                            for b in range(8):
                                ab = 12 * (b % 2)
                                if b < 7:
                                    k_loads(b + 1, 12 * ((b + 1) % 2))
                                for p in range(2):
                                    i = 4 * b + 2 * p
                                    rcp(t0, lo(egcw[i >> 1]))
                                    rcp(t1, hi(egcw[i >> 1]))
                                    txl.assign(pair0, txl.cuda.make_float2(t0, t1))
                                    txl.assign(
                                        pair1, txl.cuda.make_float2(lo(kc[i >> 1]), hi(kc[i >> 1]))
                                    )
                                    txl.ptx["add.rn.f32x2"](
                                        pair2,
                                        txl.cuda.make_float2(acc[ab + 2 * p], acc[ab + 2 * p + 1]),
                                        txl.cuda.make_float2(
                                            acc[ab + 8 + 2 * p], acc[ab + 8 + 2 * p + 1]
                                        ),
                                    )
                                    txl.ptx["mul.rn.f32x2"](pair2, pair2, pair0)
                                    txl.ptx["mul.rn.f32x2"](
                                        pair3,
                                        txl.cuda.make_float2(
                                            acc[ab + 4 + 2 * p], acc[ab + 4 + 2 * p + 1]
                                        ),
                                        txl.cuda.make_float2(lo(egcw[i >> 1]), hi(egcw[i >> 1])),
                                    )
                                    txl.ptx["mul.rn.f32x2"](pair4, pair1, pair3)
                                    txl.ptx.st.shared.f32(
                                        TT[dbx + (i >> 4)].ptr_to(4 * (i & 15) + quad, 2 * lane),
                                        txl.cuda.float2_x(pair4),
                                    )
                                    txl.ptx.st.shared.f32(
                                        TT[dbx + ((i + 1) >> 4)].ptr_to(
                                            4 * ((i + 1) & 15) + quad, 2 * lane
                                        ),
                                        txl.cuda.float2_y(pair4),
                                    )
                                    txl.ptx["mul.rn.f32x2"](
                                        pair4,
                                        txl.cuda.make_float2(acc[ab + 2 * p], acc[ab + 2 * p + 1]),
                                        pair0,
                                    )
                                    txl.ptx["mul.rn.f32x2"](pair5, pair1, pair4)
                                    txl.ptx["add.rn.f32x2"](dgk_k2, dgk_k2, pair5)
                                    beta_pair = txl.cuda.make_float2(
                                        s_beta_row(row0 + i), s_beta_row(row0 + i + 1)
                                    )
                                    txl.ptx["fma.rn.f32x2"](pair5, pair3, beta_pair, pair2)
                                    txl.ptx["st.global.L1::no_allocate.f32"](
                                        dk.ptr_to([x_base + txl.int64(i * HK)]),
                                        txl.cuda.float2_x(pair5),
                                    )
                                    txl.ptx["st.global.L1::no_allocate.f32"](
                                        dk.ptr_to([x_base + txl.int64((i + 1) * HK)]),
                                        txl.cuda.float2_y(pair5),
                                    )
                                    txl.ptx["fma.rn.f32x2"](
                                        pair3,
                                        pair2,
                                        txl.cuda.make_float2(txl.float32(-2.0), txl.float32(-2.0)),
                                        pair5,
                                    )
                                    # Match and remove the k MMA's bf16-diagonal *
                                    # bf16-(q*eg*scale), including its reciprocal factor.
                                    txl.ptx["mul.rn.f32x2"](
                                        pair4,
                                        txl.cuda.make_float2(enA[i >> 1], enB[i >> 1]),
                                        txl.cuda.make_float2(lo(qw[i >> 1]), hi(qw[i >> 1])),
                                    )
                                    txl.ptx["mul.rn.f32x2"](pair4, pair4, pair0)
                                    txl.ptx["add.rn.f32x2"](pair3, pair3, pair4)
                                    txl.ptx["fma.rn.f32x2"](
                                        pair5, pair1, pair3, txl.cuda.make_float2(dgv[i], dgv[i + 1])
                                    )
                                    txl.assign(dgv[i], txl.cuda.float2_x(pair5))
                                    txl.assign(dgv[i + 1], txl.cuda.float2_y(pair5))
                                if b < 7:
                                    txl.ptx[WAIT_LD]()

                            txl.assign(dgk_k, txl.cuda.float2_x(dgk_k2) + txl.cuda.float2_y(dgk_k2))
                            bar_wg()
                            dsum = txl.local_scalar("float32", init=dsum_v)
                            for u in range(8):
                                txl.ptx["ld.shared.v4.f32"](
                                    t4[0],
                                    t4[1],
                                    t4[2],
                                    t4[3],
                                    TT[dbx + (quad >> 1)].ptr_to(srow, 8 * u),
                                )
                                txl.assign(dsum, dsum + ((t4[0] + t4[1]) + (t4[2] + t4[3])))
                            txl.ptx[FENCE_ASYNC]()
                            # Repair: the epilogue's tcgen05.ld of S3-S6 (waited) is ordered before this arrive,
                            # after which the MMA rewrites the columns, only by this fence (PTX 9.3 §9.7.17.6.4.4).
                            txl.ptx[TC_FENCE_BEFORE]()
                            mk.give(l_h_free, 0, at=(0,),
                                    owns=(tt(S_H, S_H + 4, R), tmem(S3, 512), W(s_beta1[0, 0:CHUNK]), tt(T1, T3),
                                          W(s_beta[0:CHUNK])))
                            for s in (1, 2):
                                r = txl.local_scalar("uint32")
                                txl.ptx.shfl_sync.bfly.b32(
                                    r,
                                    txl.reinterpret(dsum, ty="uint32"),
                                    txl.uint32(s),
                                    txl.uint32(0x1F),
                                    txl.uint32(0xFFFFFFFF),
                                )
                                txl.assign(dsum, dsum + txl.reinterpret(r, ty="float32"))
                            with txl.if_(tq == txl.int32(0)), txl.then_():
                                txl.ptx["st.global.L1::no_allocate.f32"](
                                    db.ptr_to(
                                        [(tok0 + txl.cast(row0 + ti, "int64")) * txl.int64(H) + head64]
                                    ),
                                    dsum,
                                )

                        epilogue(True)
                        phase("cumsum")

                        for i in range(30, -1, -1):
                            txl.assign(dgv[i], dgv[i] + dgv[i + 1])
                        txl.ptx.st.shared.f32(
                            txl.address_of(s_dgk[wg, x]),
                            dgk + dgk_k + txl.Select(wg == txl.int32(0), txl.float32(0.0), dgv[0]),
                        )
                        mk.give(l_dg0, 0, at=(0,), owns=W(s_dgk[0:2, 0:128]))
                    with mk.task("p2_gate_gradient", cyc):
                        mk.take(l_dg0, 0, at=(0, cyc & txl.int32(1)), owns=W(s_dgk[0:2, 0:128]))
                        mk.take(launcher, cyc, owns=rows_of(dg_v))
                        txl.ptx.ld.shared.f32(t0, txl.address_of(s_dgk[txl.int32(1) - wg, x]))
                        txl.assign(t1, t0 + dgk + dgk_k)
                        for i in range(32):
                            txl.assign(dgv[i], dgv[i] + t1)
                        for i in range(32):
                            txl.ptx["st.global.L1::no_allocate.f32"](
                                dg.ptr_to([x_base + txl.int64(i * HK)]), dgv[i]
                            )
                        with txl.if_((i2 < n_p2 - txl.int32(1)) | (rn < nch - txl.int32(1))), txl.then_():
                            mk.give(l_bar1, 0, at=(1,), owns=W(s_dgk[0:2, 0:128]))
                        phase_end()
                        txl.assign(cyc, cyc + txl.int32(1))

                phase("dh0")
                with mk.task("p2_final_state", i2):
                    mk.take(LTC["chunk_done"], 0, at=(0, (cyc & txl.int32(1)) ^ txl.int32(1)),
                            owns=tmem(TM_DH, TM_DH + 128))
                    mk.take(launcher, i2, owns=W(dh0_v[work]))
                    txl.ptx[TC_FENCE_AFTER]()
                    ld32(acc, TM_DH + wg * 64)
                    ld32(acc, TM_DH + wg * 64 + 32, 32)
                    txl.ptx[WAIT_LD]()
                    # Repair: the last tcgen05.ld before the CTA barrier and the deallocation (PTX 9.3
                    # §9.7.17.6.4.4: wait, then fence::before_thread_sync, then the synchronization).
                    txl.ptx[TC_FENCE_BEFORE]()
                    obase = (
                        (txl.cast(seq, "int64") * txl.int64(H) + head64) * txl.int64(D) + x64
                    ) * txl.int64(D) + txl.cast(wg * 64, "int64")
                    for m in range(8):
                        txl.ptx["st.global.L1::no_allocate.v8.f32"](
                            dh0.ptr_to([obase + txl.int64(8 * m)]), *(acc[8 * m + i] for i in range(8))
                        )
                    mk.give(launcher, i2, owns=dh_fragment())
                    phase_end()

        with auxg:
            with mma:
                p1_mma()
                with mk.task("phase_join_mma", 0):
                    mma_last = (tmem(TM_W, TM_W + 64), tmem(TM_U, TM_U + 64))
                    mk.take(launcher, 0, owns=mma_last)
                    mk.give(l_phase, 0, at=PHASE, owns=mma_last)
                # The join's take in a Task of its own (the rendezvous's give and take in different occurrences).
                with mk.task("phase_join_mma_take", 0):
                    mma_first = (tmem(S1, TM_KT + 64), tt(T1, T3), W(s_beta1[0, 0:CHUNK]))
                    mk.take(l_phase, 0, at=PHASE, owns=mma_first)
                    mk.give(launcher, 0, owns=mma_first)
                tm = tmem_preamble()
                cyc = txl.local_scalar("int32", init=txl.int32(0))

                def mwait(nm, owns):
                    mk.take(LMB[nm], 0, at=(0, cyc & txl.int32(1)), owns=owns)
                    txl.ptx[TC_FENCE_AFTER]()

                mphase, mphase_end = make_phaser()

                bd = txl.alloc_local([1], "uint64")
                zq = txl.alloc_local([1], "int32")
                op_T1k = Op(bd, T1, 128, 64, "k")
                op_T1mn = Op(bd, T1, 128, 128, "mn")
                op_T2k = Op(bd, T2, 128, 64, "k")
                op_T2mn = Op(bd, T2, 128, 128, "mn")
                op_T3k = Op(bd, T3, 128, 64, "k")
                op_T3mn = Op(bd, T3, 128, 128, "mn")
                op_T5k = Op(bd, T5, 128, 64, "k")
                op_ZTk = Op(bd, ZT, 128, 64, "k")
                op_ZTmn = Op(bd, ZT, 128, 128, "mn")
                op_dAqk_k = Op(bd, T5, 64, 64, "k")
                op_dAkk_k = Op(bd, T5 + 1, 64, 64, "k")
                op_T6mn = Op(bd, T6, 128, 128, "mn")
                op_dAqk_mn = Op(bd, T5, 64, 64, "mn")
                op_dAm_k = Op(bd, DAM, 64, 64, "k")
                op_X_mn = Op(bd, T6, 64, 64, "mn")
                op_dAkk_mn = Op(bd, T5 + 1, 64, 64, "mn")
                op_DHBk = Op(bd, DHB, 128, 128, "k")
                op_DHBmn = Op(bd, DHB, 128, 128, "mn")
                op_DV2k = Op(bd, DV2, 128, 64, "k")
                op_DV2mn = Op(bd, DV2, 128, 128, "mn")
                op_DVBk = Op(bd, DVB, 128, 64, "k")
                op_DVBmn = Op(bd, DVB, 128, 128, "mn")
                op_do_k128 = Op(bd, S_DO, 64, 128, "k")
                op_do_mn64 = Op(bd, S_DO, 64, 64, "mn")
                op_h_k = Op(bd, S_H, 128, 128, "k")
                op_h_mn = Op(bd, S_H, 128, 128, "mn")
                op_aqk_mn = Op(bd, S_AQK, 64, 64, "mn")
                op_akk_k = Op(bd, S_AKK, 64, 64, "k")
                op_akk_mn = Op(bd, S_AKK, 64, 64, "mn")
                ID_128x64 = idesc(128, 64)
                ID_128x64_TATB_NB = idesc(128, 64, ta=1, tb=1, nb=1)
                ID_128x64_TATB = idesc(128, 64, ta=1, tb=1)
                ID_128x64_TB = idesc(128, 64, tb=1)
                ID_128x64_TB_NA = idesc(128, 64, tb=1, na=1)
                ID_128x128_TB = idesc(128, 128, tb=1)
                ID_128x128_NB = idesc(128, 128, nb=1)
                ID_128x128 = idesc(128, 128)
                ID_64x64_TB = idesc(64, 64, tb=1)
                ID_64x64_TATB = idesc(64, 64, ta=1, tb=1)
                ID_64x64 = idesc(64, 64)

                op_egT = Op(bd, ST_G, 64, 64, "mn")
                op_vT = Op(bd, ST_V, 64, 64, "mn")
                op_qT = Op(bd, ST_Q, 64, 64, "mn")
                op_kT = Op(bd, ST_K, 64, 64, "mn")
                ID_T = idesc(128, 16, ta=1)
                bdI = txl.alloc_local([1], "uint64")
                txl.cuda.tcgen05.encode_matrix_descriptor(
                    txl.address_of(bdI[0]), s_ident.ptr_to([0]), ldo=8, sdo=16, swizzle=0
                )

                with txl.serial(n_p2) as i2:
                    work = txl.local_scalar("int32", init=p2_chain(i2))
                    seq, head, bos, seq_len, nch = work_coords(work)
                    with txl.serial(nch) as rn:
                        par = cyc & txl.int32(1)
                        txl.ptx.ld.volatile.shared.s32(zq[0], txl.address_of(s_tmem[1]))
                        txl.cuda.tcgen05.encode_matrix_descriptor(
                            txl.address_of(bd[0]),
                            TT[zq[0]].ptr_to(0, 0),
                            ldo=Op.LBO_BASE,
                            sdo=SBO_UNITS,
                            swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM.value,
                        )
                        akk_u = txl.local_scalar(
                            "uint64", init=txl.cast(par, "uint64") * txl.uint64(UNITS_PER_STAGE)
                        )
                        mphase("mw-xT")
                        mfirst = cyc == txl.int32(0)
                        with mk.task("p2_mma", cyc):
                            mk.take(l_in_full, 0, at=(0, par), owns=tt(ST_Q, ST_V + 2))
                            mk.take(l_eg_full, 0, at=(0, par), owns=tt(ST_G, ST_G + 2))

                            mlater = txl.Not(mfirst)
                            mk.take(l_h_free, 0, at=(0, par ^ txl.int32(1)),
                                    owns=(tmem(S3, 512, keep=mlater), W(s_beta1[0, 0 : keep_hi(mlater, 0, CHUNK)]),
                                          tt(T1, T3, keep=mlater), W(s_beta[0 : keep_hi(mlater, 0, CHUNK)])))
                            mk.take(launcher, cyc, owns=(tmem(S1, S2 + 64), tmem(S3, 512, keep=mfirst),
                                                         W(s_beta1[0, 0 : keep_hi(mfirst, 0, CHUNK)]),
                                                         tt(T1, T3, keep=mfirst), W(s_beta[0 : keep_hi(mfirst, 0, CHUNK)]),
                                                         R(s_ident[0:256])))
                            txl.ptx[TC_FENCE_AFTER]()
                            mphase("m-xT")
                            with txl.if_(elected()), txl.then_():
                                for src, dst in ((op_egT, S1), (op_vT, S2), (op_qT, S3), (op_kT, S4)):
                                    for j in range(4):
                                        txl.ptx[MMA_SS](
                                            txl.cast(tm[0] + dst + 16 * j, "uint32"),
                                            src.desc(j),
                                            bdI[0],
                                            txl.uint32(ID_T),
                                            txl.uint32(0),
                                            txl.uint32(0),
                                            txl.uint32(0),
                                            txl.uint32(0),
                                            txl.ptx.pred(0),
                                        )
                                mk.give(LTC["xT_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tt(ST_G, ST_G + 2), tt(ST_Q, ST_V + 2), tmem(S1, S4 + 64), tt(T1, T3),
                                              W(s_beta[0:CHUNK])))
                            mphase("mw-early")
                            mwait("t_early", (tt(T1, T3 + 2), tmem(S1, S4 + 64)))
                            mk.take(l_akk_full, par, at=(par, (cyc >> 1) & txl.int32(1)), owns=tt(S_AKK + par, S_AKK + par + 1))
                            mk.take(l_h_full, 0, at=(0, par), owns=tt(S_H, S_H + 4, R))
                            txl.ptx[TC_FENCE_AFTER]()
                            mphase("m-Z")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S2, op_h_mn, op_T3mn, ID_128x64_TATB_NB, True)
                                mk.give(LTC["Z_done"], 0, at=(0,), completion="tcgen05", owns=tmem(S2, S2 + 64))
                            mphase("mw-aqk")
                            mk.take(l_aqk_masked, 0, at=(0, par), owns=tt(S_AQK, S_AQK + 1))
                            mk.take(l_do_full, 0, at=(0, par), owns=tt(S_DO, S_DO + 2))
                            txl.ptx[TC_FENCE_AFTER]()
                            mphase("m-dvp")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S3, op_do_mn64, op_aqk_mn, ID_128x64_TATB, False)
                                mk.give(l_aqk_empty, 0, at=(0,), completion="tcgen05", owns=tt(S_AQK, S_AQK + 1))
                            mphase("mw-dhb")
                            mwait("dhb_ready", (tt(DHB, DHB + 4), tmem(TM_DH, TM_DH + 128)))
                            mphase("m-dv2")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S3, op_DHBmn, op_T2mn, ID_128x64_TATB, True)
                                mk.give(LTC["dv2_done"], 0, at=(0,), completion="tcgen05", owns=tmem(S3, S3 + 64))
                            mphase("mw-zT")
                            mwait("zT_ready", (tt(ZT, ZT + 2), tmem(S2, S2 + 64)))
                            mphase("m-Vn")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S2, op_ZTk, op_akk_k, ID_128x64, False, b_units=akk_u)
                                mk.give(LTC["Vn_done"], 0, at=(0,), completion="tcgen05", owns=tmem(S2, S2 + 64))
                            mphase("mw-dv2T")
                            mwait("dv2T_ready", (tt(DV2, DV2 + 2), tmem(S3, S3 + 64)))
                            mphase("m-dAs")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S4, op_DV2mn, op_ZTmn, ID_64x64_TATB, False)
                                mk.give(LTC["dAs_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S4, S4 + 64), tt(ZT, ZT + 2)))
                                mma_chain(
                                    tm, S3, op_DV2k, op_akk_mn, ID_128x64_TB, False, b_units=akk_u
                                )
                                mk.give(LTC["dvb_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S3, S3 + 64), tt(DVB, DVB + 2)))
                            mphase("mw-vnT")
                            mwait("vnT_ready", (tt(T6, T6 + 2), tmem(S2, S2 + 64)))
                            mphase("m-dAqk")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S1, op_do_k128, op_T6mn, ID_64x64_TB, False)
                                mk.give(LTC["dAqk_done"], 0, at=(0,), completion="tcgen05", owns=tmem(S1, S1 + 64))
                                mma_chain(tm, S5, op_DHBk, op_T6mn, ID_128x64_TB, False)
                                mk.give(LTC["dk_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S5, S5 + 64), tt(DHB, DHB + 4), tt(T6, T6 + 2)))
                            mphase("mw-dAm")
                            mwait("dAm_ready", (tt(DAM, DAM + 1), tmem(S4, S4 + 64)))
                            mwait("dAqk_tile_ready", (tt(T5, T5 + 1), tmem(S1, S1 + 64)))
                            # T5 is valid here and this helper warp has a separate
                            # register budget.  Capture two diagonal entries per lane
                            # before the aliased shared tile is released for reuse.
                            diag_bits = txl.local_scalar("uint16")
                            diag_lane = txl.lane_id()
                            for diag_half in range(2):
                                diag_i = diag_lane + txl.int32(32 * diag_half)
                                txl.ptx.ld.shared.u16(diag_bits, TT[T5].ptr_to(diag_i, diag_i))
                                txl.ptx.st.shared.b16(s_beta1.ptr_to([0, diag_i]), diag_bits)
                            txl.ptx[FENCE_ASYNC]()
                            # Repair: every lane stored its diagonal copy, but only the elected lane's commit
                            # (dq2_done) publishes it; bar.warp.sync orders the other lanes' stores before it
                            # (PTX 9.3 §9.7.14.2; elect.sync orders no memory).
                            txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))
                            mphase("m-X")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S1, op_dAm_k, op_akk_k, ID_64x64, False, b_units=akk_u)
                                mk.give(LTC["X_done"], 0, at=(0,), completion="tcgen05", owns=tmem(S1, S1 + 64))

                                mma_chain(tm, S4, op_h_k, op_do_k128, ID_128x64, False)
                                mma_chain(tm, S4, op_T2k, op_dAqk_k, ID_128x64, True)
                                mk.give(LTC["dq2_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S4, S4 + 64), W(s_beta1[0, 0:CHUNK])))
                                mma_chain(tm, TM_DH, op_T1k, op_do_mn64, ID_128x128_TB, True)
                                mk.give(l_do_empty, 0, at=(0,), completion="tcgen05", owns=tt(S_DO, S_DO + 2))
                            mphase("mw-dvepi")
                            mwait("dv_epi_done", (tt(DVB, DVB + 2), tmem(S3, S3 + 64)))
                            mphase("m-dwb")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S6, op_h_k, op_DVBmn, ID_128x64_TB_NA, False)
                            mphase("mw-X")
                            mwait("X_ready", (tt(T6, T6 + 2), tmem(S1, S1 + 64)))
                            mphase("m-Y")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(
                                    tm, S2, op_akk_mn, op_X_mn, ID_64x64_TATB, False, a_units=akk_u
                                )
                                mk.give(LTC["Y_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S2, S2 + 64), tt(T5 + 1, T5 + 2)))
                                mk.give(l_akk_empty, par, at=(par,), completion="tcgen05",
                                        owns=tt(S_AKK + par, S_AKK + par + 1))
                            mphase("mw-intra")
                            mwait("intra_ready", (tt(T5 + 1, T5 + 2), tmem(S2, S2 + 64)))
                            mphase("m-dk2")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S6, op_T2k, op_dAkk_k, ID_128x64, True)
                            mphase("m-dkt")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S3, op_T1k, op_dAqk_mn, ID_128x64_TB, False)
                                mma_chain(tm, S3, op_T3k, op_dAkk_mn, ID_128x64_TB, True)
                                mk.give(LTC["dkt_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S3, S3 + 64), tmem(S6, S6 + 64), tt(T1, T3)))

                                mma_chain(tm, TM_DH, op_T3k, op_DVBk, ID_128x128_NB, True)
                                mk.give(LTC["chunk_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tt(ST_G, ST_G + 2), tt(T3, DVB + 2), tt(T6, T6 + 2),
                                              tmem(TM_DH, TM_DH + 128), tt(S_H, S_H + 4, R)))
                            mk.give(launcher, cyc, owns=tmem(S1, S2 + 64))
                            mphase_end()
                            txl.assign(cyc, cyc + txl.int32(1))

            with loader:
                with txl.if_(elected()), txl.then_():
                    for m in (
                        q_map,
                        k_map,
                        v_map,
                        g_map,
                        eg_map,
                        beta_map,
                        do_map,
                        aqk_map,
                        akk_map,
                        h_map,
                    ):
                        txl.ptx.prefetch.tensormap(txl.address_of(m))
                p1_loader()
                # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                # belong to different Tile occurrences).
                with mk.task("phase_join_loader_arrive", 0):
                    mk.give(l_phase, 0, at=PHASE, owns=())
                with mk.task("phase_join_loader", 0):
                    loader_first = (tt(ST_G, ST_G + 2), tt(ST_Q, P1_G + 4), tt(P1_G + 4, P1_G + 8, keep=p1_two), tt(P1_KG, S_AKK + 2))
                    mk.take(l_phase, 0, at=PHASE, owns=loader_first)
                    mk.give(launcher, 0, owns=loader_first)
                cyc = txl.local_scalar("int32", init=txl.int32(0))
                lphase, lphase_end = make_phaser()
                with txl.serial(n_p2) as i2:
                    work = txl.local_scalar("int32", init=p2_chain(i2))
                    seq, head, bos, seq_len, nch = work_coords(work)
                    bos32 = txl.local_scalar("int32", init=txl.cast(bos, "int32"))
                    cb = chunk_base(seq)
                    head8 = txl.local_scalar("int32", init=head >> txl.int32(3))

                    lphase("lw-flag")
                    chain_inputs = (R(hsnap_v[cb : cb + nch, head]), R(eg_v[bos : bos + txl.cast(seq_len, "int64"), head, :]))
                    with mk.task("p2_chain_ready", i2):
                        with txl.if_(elected()), txl.then_():
                            # The epoch flag is a declared synchronization word.
                            mk.take(l_ready, work, at=(work, epoch), owns=chain_inputs)
                            # The acquired chain inputs go on through the launch to this lane's cycle tasks (its
                            # proxy fence below still follows the acquire in program order).
                            mk.give(launcher, i2, owns=chain_inputs)
                        txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))
                        txl.ptx["fence.proxy.async.global"]()
                    lphase_end()
                    with txl.serial(nch) as rn:
                        n = nch - txl.int32(1) - rn
                        par = cyc & txl.int32(1)
                        npar = par ^ txl.int32(1)
                        tok0 = bos32 + n * txl.int32(CHUNK)
                        hidx = (cb + n) * txl.int32(H) + head

                        lphase("lw-mid")
                        lfirst = cyc == txl.int32(0)
                        llater = txl.Not(lfirst)
                        in_stage = (tt(ST_Q, ST_V + 2), W(s_beta_in[0 : keep_hi(True, 0, CHUNK), 0:8]))
                        rows_in = lambda view, hd: R(view[tok0 : tok0 + CHUNK, hd, :])
                        with mk.task("p2_load", cyc):
                            mk.take(l_mid_free, 0, at=(0, npar),
                                    owns=(tt(ST_Q, ST_V + 2, keep=llater), W(s_beta_in[0 : keep_hi(llater, 0, CHUNK), 0:8])))
                            mk.take(launcher, cyc,
                                    owns=(tt(ST_Q, ST_V + 2, keep=lfirst), W(s_beta_in[0 : keep_hi(lfirst, 0, CHUNK), 0:8])))
                            lphase("l-issue")
                            with txl.if_(elected()), txl.then_():
                                # The schedule and sequence bounds, for the next chain's prefetch addresses.
                                mk.take(launcher, cyc, owns=(R(sched[sbase : sbase + SCHED_STRIDE]),
                                                             R(cu_seqlens[0 : num_seqs + 1])))
                                mk.take(launcher, cyc, owns=(R(beta_v[tok0 : tok0 + CHUNK, head8 * 8 : head8 * 8 + 8]),
                                                                 rows_in(q_v, head), rows_in(k_v, head), rows_in(v_v, head)))
                                mk.give(l_in_full, 0, at=(0,), completion="target", tx=IN_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_in_full.ptr_to([0]))
                                txl.ptx[TMA_LD](
                                    s_beta_in.ptr_to([0, 0]),
                                    txl.address_of(beta_map),
                                    txl.int32(0),
                                    tok0,
                                    head8,
                                    mb,
                                )
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[ST_Q + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(q_map),
                                        txl.int32(d0),
                                        tok0,
                                        head,
                                        mb,
                                    )
                                    txl.ptx[TMA_LD](
                                        TT[ST_K + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(k_map),
                                        txl.int32(d0),
                                        tok0,
                                        head,
                                        mb,
                                    )
                                    txl.ptx[TMA_LD](
                                        TT[ST_V + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(v_map),
                                        txl.int32(d0),
                                        tok0,
                                        head,
                                        mb,
                                    )
                                mk.give(l_in_full, 0, at=(0,), completion="target", owns=in_stage)
                            lphase("lw-chunk")
                            # chunk_done also brings the MMA's read share of the H stage (its last reader commits it).
                            mk.take(LTC["chunk_done"], 0, at=(0, npar),
                                    owns=(tt(ST_G, ST_G + 2, keep=llater), tt(S_H, S_H + 4, R, keep=llater)))
                            mk.take(launcher, cyc, owns=tt(ST_G, ST_G + 2, keep=lfirst))
                            lphase("l-issue-eg")
                            with txl.if_(elected()), txl.then_():
                                mk.take(launcher, cyc, owns=rows_in(eg_v, head))
                                mk.give(l_eg_full, 0, at=(0,), completion="target", tx=EG_BYTES, owns=())
                                mbe = txl.cuda.cvta_generic_to_shared(b_eg_full.ptr_to([0]))
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[ST_G + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(eg_map),
                                        txl.int32(d0),
                                        tok0,
                                        head,
                                        mbe,
                                    )
                                mk.give(l_eg_full, 0, at=(0,), completion="target", owns=tt(ST_G, ST_G + 2))
                            mk.take(l_do_empty, 0, at=(0, npar), owns=tt(S_DO, S_DO + 2, keep=llater))
                            mk.take(launcher, cyc, owns=tt(S_DO, S_DO + 2, keep=lfirst))
                            with txl.if_(elected()), txl.then_():
                                mk.take(launcher, cyc, owns=rows_in(do_v, head))
                                mk.give(l_do_full, 0, at=(0,), completion="target", tx=DO_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_do_full.ptr_to([0]))
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[S_DO + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(do_map),
                                        txl.int32(d0),
                                        tok0,
                                        head,
                                        mb,
                                    )
                                mk.give(l_do_full, 0, at=(0,), completion="target", owns=tt(S_DO, S_DO + 2))
                            mk.take(l_h_free, 0, at=(0, npar), owns=tt(S_H, S_H + 4, R, keep=llater))
                            # Both read shares, from the MMA (chunk_done) and the compute warps (h_free), become the
                            # W of the next H load.
                            mk.give(launcher, cyc, owns=tt(S_H, S_H + 4, R, keep=llater))
                            mk.give(launcher, cyc, owns=tt(S_H, S_H + 4, R, keep=llater))
                            mk.take(launcher, cyc, owns=tt(S_H, S_H + 4))
                            with txl.if_(elected()), txl.then_():
                                mk.take(launcher, cyc, owns=R(hsnap_v[cb + n, head]))
                                mk.give(l_h_full, 0, at=(0,), completion="target", tx=H_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_h_full.ptr_to([0]))
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[S_H + (d0 // 64) * 2].ptr_to(0, 0),
                                        txl.address_of(h_map),
                                        txl.int32(d0),
                                        txl.int32(0),
                                        hidx,
                                        mb,
                                    )
                                mk.give(l_h_full, 0, at=(0,), completion="target", owns=tt(S_H, S_H + 4))
                            mk.take(l_aqk_empty, 0, at=(0, npar), owns=tt(S_AQK, S_AQK + 1, keep=llater))
                            mk.take(launcher, cyc, owns=tt(S_AQK, S_AQK + 1, keep=lfirst))
                            with txl.if_(elected()), txl.then_():
                                mk.take(launcher, cyc, owns=R(aqk_v[tok0 : tok0 + CHUNK, head, :]))
                                mk.give(l_aqk_full, 0, at=(0,), completion="target", tx=AQK_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_aqk_full.ptr_to([0]))
                                txl.ptx[TMA_LD](
                                    TT[S_AQK].ptr_to(0, 0),
                                    txl.address_of(aqk_map),
                                    txl.int32(0),
                                    tok0,
                                    head,
                                    mb,
                                )
                                mk.give(l_aqk_full, 0, at=(0,), completion="target", owns=tt(S_AQK, S_AQK + 1))
                            akk_first = cyc < txl.int32(2)
                            mk.take(l_akk_empty, par, at=(par, ((cyc >> 1) & txl.int32(1)) ^ txl.int32(1)),
                                    owns=tt(S_AKK + par, S_AKK + par + 1, keep=txl.Not(akk_first)))
                            mk.take(launcher, cyc, owns=tt(S_AKK + par, S_AKK + par + 1, keep=akk_first))
                            with txl.if_(elected()), txl.then_():
                                mk.take(launcher, cyc, owns=R(akk_v[tok0 : tok0 + CHUNK, head, :]))
                                mk.give(l_akk_full, par, at=(par,), completion="target", tx=AQK_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_akk_full.ptr_to([par]))
                                txl.ptx[TMA_LD](
                                    TT[S_AKK + par].ptr_to(0, 0),
                                    txl.address_of(akk_map),
                                    txl.int32(0),
                                    tok0,
                                    head,
                                    mb,
                                )
                                mk.give(l_akk_full, par, at=(par,), completion="target",
                                        owns=tt(S_AKK + par, S_AKK + par + 1))
                                with txl.if_(n == txl.int32(0)), txl.then_():
                                    with txl.if_(i2 + txl.int32(1) < n_p2), txl.then_():
                                        nxt = p2_chain(i2 + txl.int32(1))
                                        seq2, head2, bos2, seq_len2, nch2 = work_coords(nxt)
                                        tokn = txl.cast(bos2, "int32") + (
                                            nch2 - txl.int32(1)
                                        ) * txl.int32(CHUNK)
                                        hidn = (chunk_base(seq2) + nch2 - txl.int32(1)) * txl.int32(
                                            H
                                        ) + head2
                                        for tmap in (q_map, k_map, v_map, do_map, eg_map):
                                            for d0 in (0, 64):
                                                txl.ptx[TMA_PREFETCH](
                                                    txl.address_of(tmap), txl.int32(d0), tokn, head2
                                                )
                                        txl.ptx[TMA_PREFETCH](
                                            txl.address_of(aqk_map), txl.int32(0), tokn, head2
                                        )
                                        txl.ptx[TMA_PREFETCH](
                                            txl.address_of(akk_map), txl.int32(0), tokn, head2
                                        )
                                        for d0 in (0, 64):
                                            txl.ptx[TMA_PREFETCH](
                                                txl.address_of(h_map), txl.int32(d0), txl.int32(0), hidn
                                            )
                                with txl.if_(n > txl.int32(0)), txl.then_():
                                    tokp = tok0 - txl.int32(CHUNK)
                                    for tmap in (q_map, k_map, v_map, do_map):
                                        for d0 in (0, 64):
                                            txl.ptx[TMA_PREFETCH](
                                                txl.address_of(tmap), txl.int32(d0), tokp, head
                                            )
                                    for d0 in (0, 64):
                                        txl.ptx[TMA_PREFETCH](
                                            txl.address_of(eg_map), txl.int32(d0), tokp, head
                                        )
                                    txl.ptx[TMA_PREFETCH](
                                        txl.address_of(aqk_map), txl.int32(0), tokp, head
                                    )
                                    txl.ptx[TMA_PREFETCH](
                                        txl.address_of(akk_map), txl.int32(0), tokp, head
                                    )
                                    for d0 in (0, 64):
                                        txl.ptx[TMA_PREFETCH](
                                            txl.address_of(h_map),
                                            txl.int32(d0),
                                            txl.int32(0),
                                            hidx - txl.int32(H),
                                        )
                            lphase_end()
                            txl.assign(cyc, cyc + txl.int32(1))

            with idle:
                with txl.if_(txl.warp_id_in_role() == txl.int32(0)), txl.then_():
                    p1_storer()
                # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                # belong to different Tile occurrences).
                with mk.task("phase_join_store_arrive", 0):
                    mk.give(l_phase, 0, at=PHASE, owns=())
                with mk.task("phase_join_store", 0):
                    mk.take(l_phase, 0, at=PHASE, owns=())
                cyc = txl.local_scalar("int32", init=txl.int32(0))
                rowc = txl.local_scalar(
                    "int32", init=txl.warp_id_in_role() * txl.int32(32) + txl.lane_id()
                )
                with txl.serial(n_p2) as i2:
                    work = txl.local_scalar("int32", init=p2_chain(i2))
                    seq, head, bos, seq_len, nch = work_coords(work)
                    with txl.serial(nch) as rn:
                        par = cyc & txl.int32(1)
                        with mk.task("p2_mask", cyc):
                            mk.take(l_aqk_full, 0, at=(0, par), owns=tt(S_AQK, S_AQK + 1))

                            diag = txl.alloc_local([4], "uint32")
                            dmat = txl.lane_id() >> txl.int32(3)
                            dblk = txl.warp_id_in_role() * txl.int32(4) + dmat
                            dptr = TT[S_AQK].ptr_to(
                                dblk * txl.int32(8) + (txl.lane_id() & txl.int32(7)),
                                dblk * txl.int32(8),
                            )
                            txl.ptx["ldmatrix.sync.aligned.m8n8.x4.shared.b16"](
                                diag[0], diag[1], diag[2], diag[3], dptr
                            )
                            drow = txl.lane_id() >> txl.int32(2)
                            dcol = (txl.lane_id() & txl.int32(3)) * txl.int32(2)
                            dmask = txl.Select(
                                dcol > drow,
                                txl.uint32(0),
                                txl.Select(
                                    dcol == drow, txl.uint32(0x0000FFFF), txl.uint32(0xFFFFFFFF)
                                ),
                            )
                            for e in range(4):
                                txl.assign(diag[e], diag[e] & dmask)
                            txl.ptx["stmatrix.sync.aligned.m8n8.x4.shared.b16"](
                                dptr, diag[0], diag[1], diag[2], diag[3]
                            )
                            for u in range(1, 8):
                                with txl.if_(txl.int32(8 * u) > rowc), txl.then_():
                                    txl.ptx["st.shared.v4.b32"](
                                        TT[S_AQK].ptr_to(rowc, 8 * u),
                                        txl.uint32(0),
                                        txl.uint32(0),
                                        txl.uint32(0),
                                        txl.uint32(0),
                                    )
                            txl.ptx[FENCE_ASYNC]()
                            mk.give(l_aqk_masked, 0, at=(0,), owns=tt(S_AQK, S_AQK + 1))
                            txl.assign(cyc, cyc + txl.int32(1))

        txl.cuda.cta_sync()
        with txl.if_(txl.warp_id() == 8), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(txl.local_scalar("int32", init=tmem_preamble()[0]), "uint32"),
                txl.uint32(512),
            )

    return kda_bwd_native_fused


def make_fused_kernel(
    H: int, sched_maxp2: int, sched_maxp1: int, static_grid=None, *, backend_config=None
):
    txl.MBarrier._wait = _CUDA_MBAR_WAIT
    TM_DH = 0
    S1, S2, S3, S4, S6, S5 = 128, 192, 256, 320, 384, 448
    DO_BYTES = CHUNK * D * 2
    H_BYTES = D * D * 2
    SCHED_MAXP2, SCHED_MAXP1 = sched_maxp2, sched_maxp1
    SCHED_STRIDE = 2 + SCHED_MAXP2 + SCHED_MAXP1
    HK = H * D
    HK64 = txl.int64(HK)
    QKVE_BYTES = 4 * CHUNK * D * 2

    T1, T2, T3, T5, T6, DHB = 0, 2, 4, 8, 10, 12
    DV2, ZT, DVB, DAM = 6, 8, 6, 9
    PB0, PB1 = 12, 14
    ST_Q, ST_K, ST_V, ST_G = 12, 14, 16, 8

    S_DO, S_H, S_AQK, S_AKK = 18, 20, 24, 25
    IN_BYTES = 3 * CHUNK * D * 2 + CHUNK * 8 * 2
    EG_BYTES = CHUNK * D * 2

    @txl.kernel()
    def kda_bwd_fused(
        q: txl.Tensor((txl.int64(),), "bfloat16"),
        k: txl.Tensor((txl.int64(),), "bfloat16"),
        v: txl.Tensor((txl.int64(),), "bfloat16"),
        beta: txl.Tensor((txl.int64(),), "bfloat16"),
        aqk: txl.Tensor((txl.int64(),), "bfloat16"),
        akk: txl.Tensor((txl.int64(),), "bfloat16"),
        g: txl.Tensor((txl.int64(),), "float32"),
        egcache: txl.Tensor((txl.int64(),), "bfloat16"),
        do: txl.Tensor((txl.int64(),), "bfloat16"),
        dht: txl.Tensor((txl.int64(),), "float32"),
        h0: txl.Tensor((txl.int64(),), "float32"),
        hsnap: txl.Tensor((txl.int64(),), "bfloat16"),
        cu_seqlens: txl.Tensor((txl.int64(),), "int64"),
        flags: txl.Tensor((txl.int64(),), "int32"),
        sched: txl.Tensor((txl.int64(),), "int32"),
        dq: txl.Tensor((txl.int64(),), "float32"),
        dk: txl.Tensor((txl.int64(),), "float32"),
        dv: txl.Tensor((txl.int64(),), "bfloat16"),
        db: txl.Tensor((txl.int64(),), "float32"),
        dg: txl.Tensor((txl.int64(),), "float32"),
        dh0: txl.Tensor((txl.int64(),), "float32"),
        q_map: txl.Ptr(txl.TensorMap),
        k_map: txl.Ptr(txl.TensorMap),
        v_map: txl.Ptr(txl.TensorMap),
        g_map: txl.Ptr(txl.TensorMap),
        eg_map: txl.Ptr(txl.TensorMap),
        beta_map: txl.Ptr(txl.TensorMap),
        do_map: txl.Ptr(txl.TensorMap),
        aqk_map: txl.Ptr(txl.TensorMap),
        akk_map: txl.Ptr(txl.TensorMap),
        h_map: txl.Ptr(txl.TensorMap),
        scale: "float32",
        num_seqs: "int32",
        num_ctas: "int32",
        epoch: "int32",
        range_flags: txl.Tensor((txl.int64(),), "int32"),
        range_allowed: "int32",
        range_entries: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=num_ctas if static_grid is None else static_grid, block=12 * 32
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        range_bad = txl.local_scalar("uint32", init=txl.uint32(0))
        range_idx = txl.local_scalar("int32", init=txl.thread_id())
        with txl.while_(range_idx < range_entries):
            range_part = txl.local_scalar("uint32")
            txl.ptx.ld.global_.u32(range_part, range_flags.ptr_to([range_idx]))
            txl.assign(range_bad, range_bad | range_part)
            txl.assign(range_idx, range_idx + txl.int32(384))
        range_count = txl.local_scalar("uint32")
        range_bad_pred = txl.local_scalar("bool", init=(range_bad & txl.uint32(2)) != txl.uint32(0))
        txl.ptx.bar.red.popc.u32(
            range_count, txl.uint32(0), txl.uint32(384), txl.ptx.pred(range_bad_pred)
        )
        range_safe = txl.local_scalar(
            "bool", init=(range_count == txl.uint32(0)) & (range_allowed != txl.int32(0))
        )
        diagonal_pred = txl.local_scalar("bool", init=(range_bad & txl.uint32(1)) != txl.uint32(0))
        diagonal_count = txl.local_scalar("uint32")
        txl.ptx.bar.red.popc.u32(
            diagonal_count, txl.uint32(0), txl.uint32(384), txl.ptx.pred(diagonal_pred)
        )
        diagonal_needed = txl.local_scalar("bool", init=diagonal_count != txl.uint32(0))
        with txl.if_(txl.Not(diagonal_needed)), txl.then_():
            txl.return_(txl.int32(0))
        for buf in (q, k, v, beta, aqk, akk, g, do, hsnap, egcache):
            txl.keep_alive(buf.data)
        num_work = num_seqs * txl.int32(H)

        cta = txl.local_scalar("int32", init=txl.cast(txl.cta_id(), "int32"))
        sbase = txl.local_scalar("int32", init=cta * txl.int32(SCHED_STRIDE))
        n_p2 = txl.local_scalar("int32")
        txl.ptx.ld.global_.s32(n_p2, sched.ptr_to([sbase]))
        n_p1 = txl.local_scalar("int32")
        txl.ptx.ld.global_.s32(n_p1, sched.ptr_to([sbase + txl.int32(1)]))

        def p2_chain(i):
            c = txl.local_scalar("int32")
            txl.ptx.ld.global_.s32(c, sched.ptr_to([sbase + txl.int32(2) + i]))
            return c

        def p1_chain(i):
            c = txl.local_scalar("int32")
            txl.ptx.ld.global_.s32(c, sched.ptr_to([sbase + txl.int32(2 + SCHED_MAXP2) + i]))
            return c

        sp = txl.specialize()
        cg = sp.role("cg", warps=list(range(8)), regs=240)
        auxg = sp.warpgroup("aux", warps=[8, 9, 10, 11], regs=24)
        loader = sp.role("loader", warps=[8], group=auxg)
        mma = sp.role("mma", warps=[9], group=auxg)
        idle = sp.role("idle", warps=[10, 11], group=auxg)

        smem = txl.smem_pool()
        s_tmem = smem.alloc((4,), "int32", align=16)
        b_in_full = txl.TMABar(smem, 1)
        b_in_full.init(1)
        b_eg_full = txl.TMABar(smem, 1)
        b_eg_full.init(1)
        b_mid_free = txl.MBarrier(smem, 1)
        b_mid_free.init(256)
        b_do_full = txl.TMABar(smem, 1)
        b_do_full.init(1)
        b_h_full = txl.TMABar(smem, 1)
        b_h_full.init(1)
        b_aqk_full = txl.TMABar(smem, 1)
        b_aqk_full.init(1)
        b_akk_full = txl.TMABar(smem, 2)
        b_akk_full.init(1)
        b_do_empty = txl.TCGen05Bar(smem, 1)
        b_do_empty.init(1)
        b_h_free = txl.MBarrier(smem, 1)
        b_h_free.init(256)
        b_intra_free = txl.MBarrier(smem, 1)
        b_intra_free.init(256)
        b_stable_full = txl.MBarrier(smem, 1)
        b_stable_full.init(256)
        b_aqk_empty = txl.TCGen05Bar(smem, 1)
        b_aqk_empty.init(1)
        b_akk_empty = txl.TCGen05Bar(smem, 2)
        b_akk_empty.init(1)
        mb_names = [
            "t_early",
            "dhb_ready",
            "zT_ready",
            "vnT_ready",
            "dv2T_ready",
            "dAqk_tile_ready",
            "dAm_ready",
            "X_ready",
            "intra_ready",
            "dv_epi_done",
        ]
        MB = {}
        for nm in mb_names:
            MB[nm] = txl.MBarrier(smem, 1)
            MB[nm].init(256)
        b_dg0_ready = txl.MBarrier(smem, 1)
        b_dg0_ready.init(256)
        b_aqk_masked = txl.MBarrier(smem, 1)
        b_aqk_masked.init(64)

        p_kv = txl.Pipeline(smem, 2, full="tma", empty="mbar", init_empty=256)
        b_kvT_done = txl.TCGen05Bar(smem, 1)
        b_kvT_done.init(1)
        b_kv_read = txl.MBarrier(smem, 1)
        b_kv_read.init(256)
        p_akk1 = txl.Pipeline(smem, 1, full="tma", empty="tcgen05")
        p_tiles = txl.Pipeline(smem, 1, full="mbar", empty="tcgen05", init_full=256)
        p_hs = txl.Pipeline(smem, 1, full="mbar", empty="mbar", init_full=256, init_empty=9)
        p_w = txl.Pipeline(smem, 1, full="tcgen05", empty="mbar", init_empty=256)
        p_vn = txl.Pipeline(smem, 1, full="tcgen05", empty="mbar", init_empty=256)
        p_g = txl.Pipeline(smem, 2, full="tma", empty="mbar", init_empty=256)
        tc_names = [
            "Z_done",
            "Vn_done",
            "dv2_done",
            "dAqk_done",
            "dk_done",
            "dAs_done",
            "dvb_done",
            "X_done",
            "Y_done",
            "dq2_done",
            "dkt_done",
            "chunk_done",
            "xT_done",
        ]
        TC = {}
        for nm in tc_names:
            TC[nm] = txl.TCGen05Bar(smem, 1)
            TC[nm].init(1)

        TT = smem.alloc((27, 64, 64), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_beta = smem.alloc((64,), "float32", align=16)
        s_beta_in = smem.alloc((CHUNK, 8), "bfloat16", align=128)
        s_dgk = smem.alloc((2, 128), "float32", align=16)
        s_cs = smem.alloc((128,), "float32", align=16)
        s_beta_g = smem.alloc((2, CHUNK, 8), "bfloat16", align=128)
        s_beta1 = smem.alloc((2, CHUNK), "float32", align=16)

        s_ident = smem.alloc((256,), "bfloat16", align=128)

        with txl.if_(txl.thread_id() == 0), txl.then_():
            txl.ptx.st.shared.s32(txl.address_of(s_tmem[1]), txl.int32(0))
            txl.ptx.fence.mbarrier_init.release.cluster()
        launcher = mk.link()
        l_ident = mk.link(mk.contracts.NamedBarrier, count=384, rendezvous=True)
        with txl.if_(txl.thread_id() < txl.int32(256)), txl.then_():
            tid_i = txl.thread_id()
            n_i = tid_i >> 4
            k_i = tid_i & txl.int32(15)
            ident_i = (
                (n_i >> 3) * txl.int32(128)
                + (k_i >> 3) * txl.int32(64)
                + (n_i & txl.int32(7)) * txl.int32(8)
                + (k_i & txl.int32(7))
            )
            with mk.task("identity", tid_i):
                mk.take(launcher, tid_i, owns=W(s_ident[ident_i : ident_i + 1]))
                txl.ptx.st.shared.u16(
                    s_ident.ptr_to(
                        [
                            (n_i >> 3) * txl.int32(128)
                            + (k_i >> 3) * txl.int32(64)
                            + (n_i & txl.int32(7)) * txl.int32(8)
                            + (k_i & txl.int32(7))
                        ]
                    ),
                    txl.cast(txl.Select(n_i == k_i, txl.int32(0x3F80), txl.int32(0)), "uint16"),
                )
                txl.ptx[FENCE_ASYNC]()
                mk.give(l_ident, 0, at=(0,), owns=W(s_ident[ident_i : ident_i + 1]))
        # The source's CTA barrier publishes the identity operand to every thread (a rendezvous link).
        # Warps 8-11 arrive in an occurrence of their own (a give and its take belong to different Tile occurrences).
        with txl.if_(txl.thread_id() >= txl.int32(256)), txl.then_():
            with mk.task("identity_join_arrive", 0):
                mk.give(l_ident, 0, at=(0,), owns=())
        with mk.task("identity_join", 0):
            mk.take(l_ident, 0, at=(0,), owns=R(s_ident[0:256]))
            mk.give(launcher, 0, owns=R(s_ident[0:256]))
        with txl.if_(txl.warp_id() == 8), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                txl.address_of(s_tmem[0]), txl.uint32(512)
            )
        txl.cuda.cta_sync()

        def elected():
            return txl.cuda.elect_sync() != txl.uint32(0)

        def make_phaser():
            """Sequential IKET ranges for one role: phase(name) ends the current range and starts the next."""
            tok = txl.alloc_local([1], "uint32")
            txl.assign(tok[0], txl.cuda.iket.sentinel_token("idle"))

            def phase(name):
                txl.cuda.iket.range_end(tok[0])
                txl.assign(tok[0], txl.cuda.iket.range_start(name))

            def phase_end():
                txl.cuda.iket.range_end(tok[0])
                txl.assign(tok[0], txl.cuda.iket.sentinel_token("idle"))

            return phase, phase_end

        def tmem_preamble():
            tmv = txl.alloc_local([1], "int32")
            txl.ptx.ld.volatile.shared.s32(tmv[0], txl.address_of(s_tmem[0]))
            return tmv

        def pack_bf16x2(dst, lo, hi):
            txl.ptx.cvt.rn.bf16x2.f32(dst, hi, lo)

        def work_coords(work):
            seq = txl.local_scalar("int32", init=work // txl.int32(H))
            head = txl.local_scalar("int32", init=work - seq * txl.int32(H))
            cs = txl.alloc_local([2], "int64")
            txl.ptx.ld.global_.s64(cs[0], cu_seqlens.ptr_to([seq]))
            txl.ptx.ld.global_.s64(cs[1], cu_seqlens.ptr_to([seq + txl.int32(1)]))
            bos = txl.local_scalar("int64", init=cs[0])
            seq_len = txl.local_scalar("int32", init=txl.cast(cs[1] - cs[0], "int32"))
            nch = txl.local_scalar("int32", init=(seq_len + txl.int32(CHUNK - 1)) >> 6)
            return seq, head, bos, seq_len, nch

        def chunk_base(seq):
            cb = txl.local_scalar("int32", init=txl.int32(0))
            with txl.serial(seq) as i:
                cs = txl.alloc_local([2], "int64")
                txl.ptx.ld.global_.s64(cs[0], cu_seqlens.ptr_to([i]))
                txl.ptx.ld.global_.s64(cs[1], cu_seqlens.ptr_to([i + 1]))
                txl.assign(
                    cb, cb + ((txl.cast(cs[1] - cs[0], "int32") + txl.int32(CHUNK - 1)) >> 6)
                )
            return cb

        P1_KV, P1_AKK, P1_HS, P1_G, P1_KG, P1_KBG, P1_VB = 0, 8, 9, 13, 21, 23, 25
        G_BYTES = CHUNK * D * 4 + CHUNK * 8 * 2
        TM_H, TM_W, TM_U = 0, 128, 192
        TM_KT, TM_VT = 256, 320

        # ---- MK: links on the source's barriers and counter (records/kda_backward_packed/plan.md, native fused) ----------------------------
        def link(bar):
            return mk.link(mk.contracts.Mbarrier, bar)

        l_g_full, l_g_empty = link(p_g.full), link(p_g.empty)
        l_kv_full, l_kv_empty = link(p_kv.full), link(p_kv.empty)
        l_akk1_full, l_akk1_empty = link(p_akk1.full), link(p_akk1.empty)
        l_tiles_full, l_tiles_empty = link(p_tiles.full), link(p_tiles.empty)
        l_hs_full, l_hs_empty = link(p_hs.full), link(p_hs.empty)
        l_w_full, l_w_empty = link(p_w.full), link(p_w.empty)
        l_vn_full, l_vn_empty = link(p_vn.full), link(p_vn.empty)
        l_kvT_done, l_kv_read = link(b_kvT_done), link(b_kv_read)
        # The 384-thread barrier between the passes: what pass 1 leaves goes to pass 2 through it.
        l_phase = mk.link(mk.contracts.NamedBarrier, count=384, rendezvous=True)
        PHASE = (5,)
        # The compute warps' 256-thread barrier: the gate-gradient partials go to the next chunk's writers.
        l_bar1 = mk.link(mk.contracts.NamedBarrier, count=256, rendezvous=True)
        l_ready = mk.link(mk.contracts.Counter, flags, publication="eq")

        # Views of the flat tensors the permissions name (no instruction).
        n_tok = q.shape[0] // HK
        q_v = txl.decl_tensor((n_tok, H, D), "bfloat16", data=q.data)
        k_v = txl.decl_tensor((n_tok, H, D), "bfloat16", data=k.data)
        v_v = txl.decl_tensor((n_tok, H, D), "bfloat16", data=v.data)
        do_v = txl.decl_tensor((n_tok, H, D), "bfloat16", data=do.data)
        g_v = txl.decl_tensor((n_tok, H, D), "float32", data=g.data)
        eg_v = txl.decl_tensor((n_tok, H, D), "bfloat16", data=egcache.data)
        beta_v = txl.decl_tensor((n_tok, H), "bfloat16", data=beta.data)
        aqk_v = txl.decl_tensor((n_tok, H, CHUNK), "bfloat16", data=aqk.data)
        akk_v = txl.decl_tensor((n_tok, H, CHUNK), "bfloat16", data=akk.data)
        hsnap_v = txl.decl_tensor((hsnap.shape[0] // (H * D * D), H, D, D), "bfloat16", data=hsnap.data)
        h0_v = txl.decl_tensor((num_work, D, D), "float32", data=h0.data)
        dht_v = txl.decl_tensor((num_work, D, D), "float32", data=dht.data)
        dh0_v = txl.decl_tensor((num_work, D, D), "float32", data=dh0.data)
        dq_v = txl.decl_tensor((n_tok, H, D), "float32", data=dq.data)
        dk_v = txl.decl_tensor((n_tok, H, D), "float32", data=dk.data)
        dv_v = txl.decl_tensor((n_tok, H, D), "bfloat16", data=dv.data)
        db_v = txl.decl_tensor((n_tok, H), "float32", data=db.data)
        dg_v = txl.decl_tensor((n_tok, H, D), "float32", data=dg.data)

        def lid(item):
            """A launcher round id from a (chain iteration, chunk) item."""
            return item[0] * txl.int32(65536) + item[1]

        def keep_hi(keep, lo, hi):
            return hi if keep is True else txl.if_then_else(keep, hi, lo)

        def tt(lo, hi, access=W, keep=True):
            """TT stages [lo, hi); empty where `keep` is false (marker-only)."""
            return access(TT.buf[lo : keep_hi(keep, lo, hi)])

        def tt_part(lo, hi, w, access=W, keep=True):
            """Compute warp w's eighth of TT stages [lo, hi): whole rows of one stage (marker-only)."""
            rows = (hi - lo) * 64 // 8
            stage = lo + (w * rows) // 64
            row = (w * rows) % 64
            return access(TT.buf[stage, row : keep_hi(keep, row, row + rows), :])

        def tmem(lo, hi, access=W, keep=True):
            """Tensor Memory columns [lo, hi) of all 128 lanes; empty where `keep` is false."""
            return access((s_tmem, 0, 128, lo, keep_hi(keep, lo, hi)))

        def chunks_of(chain):
            """The chunk count of a chain, from the immutable cu_seqlens (marker-only)."""
            sq = txl.max(chain, txl.int32(0)) // txl.int32(H)
            return txl.cast((cu_seqlens[sq + 1] - cu_seqlens[sq] + txl.int64(CHUNK - 1)) >> 6, "int32")

        # ---- Strong channels (marker-only) ----------------------------------------------------------------------
        # The stable path keeps f32 per-channel scratch in retired bf16 stages: channel quad*32+lane owns, in each
        # stage, rows 4r+quad and the column pair 2*lane, which the 128-byte swizzle moves to (2*lane) ^ 8*(row & 7).
        # In a [stage, row >> 3, row & 7, column] view of TT those cells are one rectangle per row parity.
        TTv = txl.decl_tensor((27, 8, 8, 64), "bfloat16", data=TT.buf.data, scope="shared")

        def cells(quad, lane, lo, hi, access=W, keep=True):
            """Channel quad*32+lane's f32 cells of TT stages [lo, hi); empty where `keep` is false."""
            out = ()
            for parity in (0, 1):
                row = 4 * parity + quad
                col = (2 * lane) ^ (row << 3)
                out += (access(TTv[lo:hi, :, row : row + 1, col : keep_hi(keep, col, col + 2)]),)
            return out

        def all_cells(lo, hi, keep_of, access=W):
            """Every channel's cells of TT stages [lo, hi), each kept where keep_of(channel) holds."""
            return (mk.permission.each(D, lambda ch: cells(ch >> 5, ch & 31, lo, hi, access, keep_of(ch))),)

        def needs_stable(g_last, safe=None):
            """The source's predicate on a chunk's last log gate: _needs_stable(g_last, safe), or with safe=None
            _state_needs_stable(g_last); the same ex2.approx.ftz, bf16 rounding and threshold."""
            shift = txl.float32(0.0)
            floor = txl.float32(0.0625)
            if safe is not None:
                shift = txl.Select(safe & (g_last < txl.float32(-80.0)) & (g_last >= txl.float32(-160.0)),
                                   txl.float32(80.0), txl.float32(0.0))
                floor = txl.Select(safe, txl.float32(8.271806125530277e-25), txl.float32(0.0625))
            decay = txl.call_pure_extern("ex2.approx.ftz.f32", g_last + shift, ty="float32")
            return txl.cast(txl.cast(decay, "bfloat16"), "float32") < floor

        def g_last(bos_, n_, head_, ch):
            """The immutable log gate of channel ch at the last token of chunk n_ of the chain at bos_, head_."""
            tok = bos_ + txl.cast(n_ * txl.int32(CHUNK) + txl.int32(CHUNK - 1), "int64")
            return g[tok * HK64 + txl.cast(head_ * txl.int32(D) + ch, "int64")]

        def g_last_prev(bos_, n_, head_, rn_, i2_, ch):
            """g_last of the role's previous cycle: chunk n_ + 1 of this chain, or chunk 0 of the CTA's previous
            chain (from the immutable schedule and cu_seqlens)."""
            pw = sched[sbase + txl.int32(2) + txl.max(i2_ - txl.int32(1), txl.int32(0))]
            pseq = pw // txl.int32(H)
            same = g_last(bos_, n_ + txl.int32(1), head_, ch)
            other = g_last(cu_seqlens[pseq], txl.int32(0), pw - pseq * txl.int32(H), ch)
            return txl.Select(rn_ > txl.int32(0), same, other)

        def p1_entry(i):
            """The CTA's i-th pass-1 chain, from the immutable schedule (marker-only)."""
            return sched[sbase + txl.int32(2 + SCHED_MAXP2) + i]

        def p1_tail(it, m, nch, depth):
            """Pass-1 chunk m of chain it is one of the CTA's last `depth` pass-1 chunks: a ring of that depth
            hands its stage to no later pass-1 chunk (marker-only)."""
            last = (it == n_p1 - txl.int32(1)) & (m >= nch - txl.int32(depth))
            if depth == 1:
                return last
            nxt = chunks_of(p1_entry(txl.min(it + txl.int32(1), n_p1 - txl.int32(1))))
            return last | ((it == n_p1 - txl.int32(2)) & (m == nch - txl.int32(1)) & (nxt == txl.int32(1)))

        # Pass 2: the chain loader's, the MMA's, the compute warps' and the mask warps' barriers.
        l_in_full, l_eg_full, l_mid_free = link(b_in_full), link(b_eg_full), link(b_mid_free)
        l_do_full, l_do_empty = link(b_do_full), link(b_do_empty)
        l_h_full, l_h_free = link(b_h_full), link(b_h_free)
        l_aqk_full, l_aqk_masked, l_aqk_empty = link(b_aqk_full), link(b_aqk_masked), link(b_aqk_empty)
        l_akk_full, l_akk_empty = link(b_akk_full), link(b_akk_empty)
        l_dg0 = link(b_dg0_ready)
        l_intra_free, l_stable_full = link(b_intra_free), link(b_stable_full)
        LMB = {nm: link(MB[nm]) for nm in mb_names}
        LTC = {nm: link(TC[nm]) for nm in tc_names}
        # The pass-2 rings' first phases hand over no memory: pass 1 still uses it. The first cycle of each
        # pass-2 role takes its stages from the launch after the 384-thread join.
        for l_first in (l_mid_free, LTC["chunk_done"], l_do_empty, l_h_free, l_aqk_empty, l_intra_free):
            mk.give(l_first, 0, at=(0,), completion="init", owns=())
        for s in range(2):
            mk.give(l_akk_empty, s, at=(s,), completion="init", owns=())

        # Pass 1 uses the second stage of a depth-2 ring when it has two chunks or more (marker-only).
        p1_two = (n_p1 >= txl.int32(2)) | (chunks_of(p1_entry(txl.int32(0))) >= txl.int32(2))

        def g_stage(s, keep=True):
            # The compute warps' converted beta (s_beta1[s]) is reused with the gate stage it came from.
            return (tt(P1_G + 4 * s, P1_G + 4 * s + 4, keep=keep),
                    W(s_beta_g[s, 0 : keep_hi(keep, 0, CHUNK), :]),
                    W(s_beta1[s, 0 : keep_hi(keep, 0, CHUNK)]))

        def kv_stage(s, keep=True):
            return tt(P1_KV + 4 * s, P1_KV + 4 * s + 4, keep=keep)

        P1_TILES = (P1_KG, P1_VB + 2)

        # The barriers' initial phases: a ring's first cycle takes its stage from the launch.
        for s in range(2):
            keep = True if s == 0 else p1_two
            mk.give(l_g_empty, s, at=(s,), completion="init", owns=g_stage(s, keep))
            mk.give(l_kv_empty, s, at=(s,), completion="init", owns=kv_stage(s, keep))
        mk.give(l_akk1_empty, 0, at=(0,), completion="init", owns=tt(P1_AKK, P1_AKK + 1))
        mk.give(l_tiles_empty, 0, at=(0,), completion="init", owns=(tt(*P1_TILES), tmem(TM_H, TM_H + 128)))
        mk.give(l_hs_empty, 0, at=(0,), completion="init", owns=tt(P1_HS, P1_HS + 4))
        mk.give(l_kv_read, 0, at=(0,), completion="init", owns=tmem(TM_KT, TM_KT + 64))

        def bf16_bits_to_f32(u16val):
            return txl.reinterpret(txl.cast(u16val, "uint32") << txl.uint32(16), ty="float32")

        def p1_compute():
            tm = tmem_preamble()
            wr = txl.warp_id_in_role()
            lane = txl.lane_id()
            wg = txl.local_scalar("int32", init=wr >> 2)
            quad = txl.local_scalar("int32", init=wr & 3)
            x = txl.local_scalar("int32", init=quad * 32 + lane)
            row0 = txl.local_scalar("int32", init=wg * 32)
            x64 = txl.cast(x, "int64")
            xs = txl.local_scalar("int32", init=x >> 6)
            xr = txl.local_scalar("int32", init=x & 63)
            xg = txl.local_scalar("int32", init=x >> 5)
            xgc = txl.local_scalar("int32", init=(x & 31) * 2)

            def tmem_at(col):
                return txl.cast(tm[0] + col + (quad << 21), "uint32")

            st_kv = txl.PipelineState(2, phase=0)
            st_te = txl.PipelineState(1, phase=1)
            st_hs = txl.PipelineState(1, phase=1)
            st_g = txl.PipelineState(2, phase=0)
            st_w = txl.PipelineState(1, phase=0)
            st_vn = txl.PipelineState(1, phase=0)
            p1c = txl.local_scalar("int32", init=txl.int32(0))
            gv = txl.alloc_local([32], "float32")
            kk = txl.alloc_local([32], "float32")
            vv = txl.alloc_local([32], "float32")
            bb = txl.alloc_local([32], "float32")
            acc = txl.alloc_local([64], "float32")
            wds = txl.alloc_local([32], "uint32")
            gn = txl.local_scalar("float32")
            egn = txl.local_scalar("float32")
            eg = txl.local_scalar("float32")
            egng = txl.local_scalar("float32")
            bu = txl.local_scalar("uint16")
            ku = txl.local_scalar("uint16")
            vu = txl.local_scalar("uint16")
            phase, phase_end = make_phaser()
            tid_all = txl.local_scalar("int32", init=wr * 32 + lane)
            with txl.serial(n_p1) as it:
                chain = txl.local_scalar("int32", init=p1_chain(it))
                seq, head, bos, seq_len, nch = work_coords(chain)
                head64 = txl.cast(head, "int64")
                gcol = txl.local_scalar("int64", init=head64 * txl.int64(D) + x64)

                def h_c0(m):
                    gate_item = (it, m)
                    with mk.task("p1_gate", gate_item):
                        rows = txl.int32(CHUNK)
                        mk.take(l_g_full, st_g.stage, at=(st_g.stage, st_g.phase), owns=g_stage(st_g.stage))
                        gst = txl.local_scalar("int32", init=P1_G + st_g.stage * txl.int32(4) + xg)
                        with txl.if_(lane < txl.int32(8)), txl.then_():
                            btok = wr * txl.int32(8) + lane
                            txl.ptx.ld.shared.u16(
                                bu, s_beta_g.ptr_to([st_g.stage, btok, head & txl.int32(7)])
                            )
                            txl.ptx.st.shared.f32(
                                txl.address_of(s_beta1[st_g.stage, btok]), bf16_bits_to_f32(bu)
                            )
                        for i in range(32):
                            txl.ptx.ld.shared.f32(gv[i], TT[gst].ptr_to(row0 + i, xgc))
                        txl.ptx.ld.shared.f32(gn, TT[gst].ptr_to(rows - txl.int32(1), xgc))
                        txl.ptx.bar.sync(txl.uint32(1), txl.uint32(256))
                        for u in range(8):
                            txl.ptx["ld.shared.v4.f32"](
                                bb[4 * u],
                                bb[4 * u + 1],
                                bb[4 * u + 2],
                                bb[4 * u + 3],
                                txl.address_of(s_beta1[st_g.stage, row0 + 4 * u]),
                            )
                        txl.ptx[FENCE_ASYNC]()
                        tail = p1_tail(it, m, nch, 2)
                        mk.give(l_g_empty, st_g.stage, at=(st_g.stage,), owns=g_stage(st_g.stage, txl.Not(tail)))
                        mk.give(l_phase, 0, at=PHASE, owns=g_stage(st_g.stage, tail))
                        st_g.advance()

                phase("h-c0")
                h_c0(txl.int32(0))
                with txl.serial(nch) as n:
                    rows = txl.int32(CHUNK)
                    tok0 = txl.local_scalar(
                        "int64", init=bos + txl.cast(n * txl.int32(CHUNK), "int64")
                    )
                    txl.ptx.ex2.approx.ftz.f32(egn, gn)
                    phase("hw-kv")
                    kv_item = (it, n)
                    kv_tail = p1_tail(it, n, nch, 2)
                    kt_tail = p1_tail(it, n, nch, 1)
                    with mk.task("p1_kv_read", kv_item):
                        mk.take(l_kvT_done, 0, at=(0, p1c & txl.int32(1)),
                                owns=(kv_stage(st_kv.stage), tmem(TM_KT, TM_KT + 64)))
                        txl.ptx[TC_FENCE_AFTER]()
                        phase("h-kv")
                        kst = txl.local_scalar(
                            "int32", init=P1_KV + st_kv.stage * txl.int32(4) + xs * txl.int32(2)
                        )
                        txl.ptx[TC_LD32](*(kk[i] for i in range(32)), tmem_at(TM_KT + wg * 32))
                        for i in range(32):
                            txl.ptx.ld.shared.u16(vu, TT[kst + txl.int32(1)].ptr_to(row0 + i, xr))
                            txl.assign(vv[i], bf16_bits_to_f32(vu))
                        txl.ptx[WAIT_LD]()
                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_kv_empty, st_kv.stage, at=(st_kv.stage,), owns=kv_stage(st_kv.stage, txl.Not(kv_tail)))
                        mk.give(l_phase, 0, at=PHASE, owns=kv_stage(st_kv.stage, kv_tail))
                        st_kv.advance()
                        txl.ptx[TC_FENCE_BEFORE]()
                        mk.give(l_kv_read, 0, at=(0,), owns=tmem(TM_KT, TM_KT + 64, keep=txl.Not(kt_tail)))
                        mk.give(l_phase, 0, at=PHASE, owns=tmem(TM_KT, TM_KT + 64, keep=kt_tail))
                        txl.assign(p1c, p1c + txl.int32(1))
                        phase("hw-tiles")
                        egc_rows = W(eg_v[tok0 : tok0 + CHUNK, head, :])
                    with mk.task("p1_state", kv_item):
                        mk.take(l_tiles_empty, 0, at=(0, st_te.phase), owns=(tt(*P1_TILES), tmem(TM_H, TM_H + 128)))
                        st_te.advance()
                        txl.ptx[TC_FENCE_AFTER]()
                        txl.ptx[FENCE_ASYNC]()
                        mk.take(launcher, lid(kv_item), owns=egc_rows)
                        phase("h-tiles")
                        for u in range(4):
                            wkg = txl.alloc_local([4], "uint32")
                            wkbg = txl.alloc_local([4], "uint32")
                            wvb = txl.alloc_local([4], "uint32")
                            vals = txl.alloc_local([24], "float32")
                            for e in range(8):
                                i = 8 * u + e
                                txl.ptx.ex2.approx.ftz.f32(eg, gv[i])
                                txl.ptx.ex2.approx.ftz.f32(egng, gn - gv[i])
                                txl.ptx.cvt.rn.bf16.f32(bu, eg)
                                egidx = (tok0 + txl.cast(row0 + txl.int32(i), "int64")) * HK64 + gcol
                                txl.ptx["st.global.L1::no_allocate.b16"](egcache.ptr_to([egidx]), bu)
                                txl.assign(vals[e], kk[i] * egng)
                                txl.assign(vals[8 + e], kk[i] * bb[i] * eg)
                                txl.assign(vals[16 + e], vv[i] * bb[i])
                            for p in range(4):
                                pack_bf16x2(wkg[p], vals[2 * p], vals[2 * p + 1])
                                pack_bf16x2(wkbg[p], vals[8 + 2 * p], vals[8 + 2 * p + 1])
                                pack_bf16x2(wvb[p], vals[16 + 2 * p], vals[16 + 2 * p + 1])
                            col = row0 + 8 * u
                            txl.ptx["st.shared.v4.b32"](
                                TT[P1_KG + xs].ptr_to(xr, col), wkg[0], wkg[1], wkg[2], wkg[3]
                            )
                            txl.ptx["st.shared.v4.b32"](
                                TT[P1_KBG + xs].ptr_to(xr, col), wkbg[0], wkbg[1], wkbg[2], wkbg[3]
                            )
                            txl.ptx["st.shared.v4.b32"](
                                TT[P1_VB + xs].ptr_to(xr, col), wvb[0], wvb[1], wvb[2], wvb[3]
                            )

                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_tiles_full, 0, at=(0,), owns=tt(*P1_TILES))
                        phase("hw-hs")
                        mk.take(l_hs_empty, st_hs.stage, at=(st_hs.stage, st_hs.phase), owns=tt(P1_HS, P1_HS + 4))
                        txl.ptx[TC_FENCE_AFTER]()
                        mk.take(launcher, lid(kv_item), owns=R(h0_v[chain]))
                        phase("h-decay")
                        hc0 = wg * 64
                        hsst = txl.local_scalar(
                            "int32", init=P1_HS + st_hs.stage * txl.int32(4) + wg * txl.int32(2) + xs
                        )
                        with txl.if_(n == txl.int32(0)):
                            with txl.then_():
                                h0base = (
                                    (txl.cast(seq, "int64") * txl.int64(H) + head64) * txl.int64(D)
                                    + x64
                                ) * txl.int64(D) + txl.cast(hc0, "int64")
                                for m in range(8):
                                    txl.ptx[
                                        "ld.global.nc.L1::no_allocate.L2::evict_normal.L2::256B.v8.f32"
                                    ](
                                        *(acc[8 * m + i] for i in range(8)),
                                        h0.ptr_to([h0base + txl.int64(8 * m)]),
                                    )
                            with txl.else_():
                                txl.ptx[TC_LD32](*(acc[i] for i in range(32)), tmem_at(TM_H + hc0))
                                txl.ptx[TC_LD32](
                                    *(acc[32 + i] for i in range(32)), tmem_at(TM_H + hc0 + 32)
                                )
                                txl.ptx[WAIT_LD]()
                        for p in range(32):
                            pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])
                        for u in range(8):
                            txl.ptx["st.shared.v4.b32"](
                                TT[hsst].ptr_to(xr, 8 * u),
                                wds[4 * u],
                                wds[4 * u + 1],
                                wds[4 * u + 2],
                                wds[4 * u + 3],
                            )
                        for p in range(32):
                            dpair = txl.local_scalar("uint64")
                            txl.ptx["mul.rn.f32x2"](
                                dpair,
                                txl.cuda.make_float2(acc[2 * p], acc[2 * p + 1]),
                                txl.cuda.make_float2(egn, egn),
                            )
                            txl.assign(acc[2 * p], txl.cuda.float2_x(dpair))
                            txl.assign(acc[2 * p + 1], txl.cuda.float2_y(dpair))
                        txl.ptx[TC_ST32](tmem_at(TM_H + hc0), *(acc[i] for i in range(32)))
                        txl.ptx[TC_ST32](tmem_at(TM_H + hc0 + 32), *(acc[32 + i] for i in range(32)))
                        txl.ptx[WAIT_ST]()
                        txl.ptx[TC_FENCE_BEFORE]()
                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_hs_full, st_hs.stage, at=(st_hs.stage,),
                                owns=(tmem(TM_H, TM_H + 128), tt(P1_HS, P1_HS + 4), egc_rows))
                        phase("hw-W")
                    with mk.task("p1_w_transpose", kv_item):
                        mk.take(l_w_full, 0, at=(0, st_w.phase), owns=(tmem(TM_W, TM_W + 64), tt(P1_KBG, P1_KBG + 2)))
                        st_w.advance()
                        txl.ptx[TC_FENCE_AFTER]()
                        txl.ptx[FENCE_ASYNC]()
                        phase("h-wT")
                        txl.ptx[TC_LD32](*(acc[i] for i in range(32)), tmem_at(TM_W + wg * 32))
                        txl.ptx[WAIT_LD]()
                        for p in range(16):
                            pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])
                        for u in range(4):
                            txl.ptx["st.shared.v4.b32"](
                                TT[P1_KBG + xs].ptr_to(xr, row0 + 8 * u),
                                wds[4 * u],
                                wds[4 * u + 1],
                                wds[4 * u + 2],
                                wds[4 * u + 3],
                            )
                        txl.ptx[TC_FENCE_BEFORE]()
                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_w_empty, 0, at=(0,), owns=(tmem(TM_W, TM_W + 64), tt(P1_KBG, P1_KBG + 2)))
                    phase("h-c0")
                    with txl.if_(n + txl.int32(1) < nch), txl.then_():
                        h_c0(n + txl.int32(1))
                    phase("hw-Vn")
                    with mk.task("p1_vn_transpose", kv_item):
                        mk.take(l_vn_full, 0, at=(0, st_vn.phase),
                                owns=(tmem(TM_U, TM_U + 64), tt(P1_VB, P1_VB + 2), tt(P1_HS, P1_HS + 4, R),
                                      tt(P1_AKK, P1_AKK + 1, keep=kt_tail)))
                        # The last pass-1 Akk stage: its reader's completion came with this commit.
                        mk.give(l_phase, 0, at=PHASE, owns=tt(P1_AKK, P1_AKK + 1, keep=kt_tail))
                        st_vn.advance()
                        txl.ptx[TC_FENCE_AFTER]()
                        txl.ptx[FENCE_ASYNC]()
                        phase("h-vnT")
                        txl.ptx[TC_LD32](*(acc[i] for i in range(32)), tmem_at(TM_U + wg * 32))
                        txl.ptx[WAIT_LD]()
                        for p in range(16):
                            pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])
                        for u in range(4):
                            txl.ptx["st.shared.v4.b32"](
                                TT[P1_VB + xs].ptr_to(xr, row0 + 8 * u),
                                wds[4 * u],
                                wds[4 * u + 1],
                                wds[4 * u + 2],
                                wds[4 * u + 3],
                            )
                        txl.ptx[TC_FENCE_BEFORE]()
                        txl.ptx[FENCE_ASYNC]()
                        mk.give(l_vn_empty, 0, at=(0,), owns=(tmem(TM_U, TM_U + 64), tt(P1_VB, P1_VB + 2)))

                        with txl.if_(elected()), txl.then_():
                            mk.give(l_hs_empty, st_hs.stage, at=(st_hs.stage,),
                                    owns=tt(P1_HS, P1_HS + 4, R, keep=txl.Not(kt_tail)))
                            mk.give(l_phase, 0, at=PHASE, owns=tt(P1_HS, P1_HS + 4, R, keep=kt_tail))
                        st_hs.advance()
                        phase_end()

            with mk.task("p1_drain", 0):
                mk.take(l_tiles_empty, 0, at=(0, st_te.phase), owns=(tt(*P1_TILES), tmem(TM_H, TM_H + 128)))
                txl.ptx[TC_FENCE_AFTER]()
                mk.give(l_phase, 0, at=PHASE, owns=(tt(*P1_TILES), tmem(TM_H, TM_H + 128)))

        def p1_mma():
            tm = tmem_preamble()

            bd1 = txl.alloc_local([1], "uint64")
            zq1 = txl.alloc_local([1], "int32")
            op_kbg_k = Op(bd1, P1_KBG, 128, 64, "k")
            op_vb_k = Op(bd1, P1_VB, 128, 64, "k")
            op_kg_k = Op(bd1, P1_KG, 128, 64, "k")
            op_akk1_k = Op(bd1, P1_AKK, 64, 64, "k")
            op_hs_mn = Op(bd1, P1_HS, 128, 128, "mn")
            op_w_mn = Op(bd1, P1_KBG, 128, 128, "mn")
            op_kraw = Op(bd1, P1_KV, 128, 64, "mn")
            ID_T1 = idesc(128, 16, ta=1)
            bdI1 = txl.alloc_local([1], "uint64")
            txl.cuda.tcgen05.encode_matrix_descriptor(
                txl.address_of(bdI1[0]), s_ident.ptr_to([0]), ldo=8, sdo=16, swizzle=0
            )
            st_kv1 = txl.PipelineState(2, phase=0)
            p1m = txl.local_scalar("int32", init=txl.int32(0))
            ID_M128N64 = idesc(128, 64)

            def kv_transpose():
                mphase("hmw-kv")
                mk.take(l_kv_full, st_kv1.stage, at=(st_kv1.stage, st_kv1.phase), owns=kv_stage(st_kv1.stage))
                mk.take(l_kv_read, 0, at=(0, (p1m & txl.int32(1)) ^ txl.int32(1)), owns=tmem(TM_KT, TM_KT + 64))
                txl.ptx[TC_FENCE_AFTER]()
                mk.take(launcher, p1m, owns=R(s_ident[0:256]))
                mphase("hm-kvT")
                kv_u = txl.local_scalar(
                    "uint64",
                    init=txl.cast(st_kv1.stage, "uint64") * txl.uint64(4 * UNITS_PER_STAGE),
                )
                with txl.if_(elected()), txl.then_():
                    for j in range(4):
                        txl.ptx[MMA_SS](
                            txl.cast(tm[0] + TM_KT + 16 * j, "uint32"),
                            op_kraw.desc(j, kv_u),
                            bdI1[0],
                            txl.uint32(ID_T1),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.ptx.pred(0),
                        )
                    mk.give(l_kvT_done, 0, at=(0,), completion="tcgen05",
                            owns=(kv_stage(st_kv1.stage), tmem(TM_KT, TM_KT + 64)))
                st_kv1.advance()
                txl.assign(p1m, p1m + txl.int32(1))

            ID_VN = idesc(128, 64, ta=1, tb=1, nb=1)
            ID_HUPD = idesc(128, 128)
            st_tiles = txl.PipelineState(1, phase=0)
            st_akk = txl.PipelineState(1, phase=0)
            st_hs = txl.PipelineState(1, phase=0)
            st_w = txl.PipelineState(1, phase=0)
            st_vn = txl.PipelineState(1, phase=0)
            mphase, mphase_end = make_phaser()
            with txl.serial(n_p1) as it:
                chain = txl.local_scalar("int32", init=p1_chain(it))
                seq, head, bos, seq_len, nch = work_coords(chain)
                txl.ptx.ld.volatile.shared.s32(zq1[0], txl.address_of(s_tmem[1]))
                txl.cuda.tcgen05.encode_matrix_descriptor(
                    txl.address_of(bd1[0]),
                    TT[zq1[0]].ptr_to(0, 0),
                    ldo=Op.LBO_BASE,
                    sdo=SBO_UNITS,
                    swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM.value,
                )
                with mk.task("p1_kv_transpose", it):
                    kv_transpose()
                with txl.serial(nch) as n:
                    txl.ptx.ld.volatile.shared.s32(zq1[0], txl.address_of(s_tmem[1]))
                    txl.cuda.tcgen05.encode_matrix_descriptor(
                        txl.address_of(bd1[0]),
                        TT[zq1[0]].ptr_to(0, 0),
                        ldo=Op.LBO_BASE,
                        sdo=SBO_UNITS,
                        swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM.value,
                    )
                    mphase("hmw-tiles")
                    mma_item = (it, n)
                    akk_tail = p1_tail(it, n, nch, 1)
                    with mk.task("p1_mma", mma_item):
                        mk.take(l_tiles_full, 0, at=(0, st_tiles.phase), owns=tt(*P1_TILES))
                        mk.take(l_akk1_full, st_akk.stage, at=(st_akk.stage, st_akk.phase), owns=tt(P1_AKK, P1_AKK + 1))
                        txl.ptx[TC_FENCE_AFTER]()
                        mk.take(launcher, lid(mma_item), owns=(tmem(TM_W, TM_W + 64), tmem(TM_U, TM_U + 64)))
                        akk_u = txl.local_scalar(
                            "uint64",
                            init=txl.cast(st_akk.stage, "uint64") * txl.uint64(UNITS_PER_STAGE),
                        )
                        mphase("hm-WU")
                        with txl.if_(elected()), txl.then_():
                            mma_chain(tm, TM_W, op_kbg_k, op_akk1_k, ID_M128N64, False, b_units=akk_u)
                            mk.give(l_w_full, 0, at=(0,), completion="tcgen05",
                                    owns=(tmem(TM_W, TM_W + 64), tt(P1_KBG, P1_KBG + 2)))

                            mma_chain(tm, TM_U, op_vb_k, op_akk1_k, ID_M128N64, False, b_units=akk_u)
                            mk.give(l_akk1_empty, st_akk.stage, at=(st_akk.stage,), completion="tcgen05",
                                    owns=tt(P1_AKK, P1_AKK + 1, keep=txl.Not(akk_tail)))
                        st_akk.advance()
                        with txl.if_(n + txl.int32(1) < nch), txl.then_():
                            kv_transpose()
                        mphase("hmw-wT")
                        mk.take(l_w_empty, 0, at=(0, st_w.phase), owns=(tmem(TM_W, TM_W + 64), tt(P1_KBG, P1_KBG + 2)))
                        st_w.advance()
                        mphase("hmw-hs")
                        mk.take(l_hs_full, st_hs.stage, at=(st_hs.stage, st_hs.phase),
                                owns=(tmem(TM_H, TM_H + 128), tt(P1_HS, P1_HS + 4, R)))
                        txl.ptx[TC_FENCE_AFTER]()
                        hs_u = txl.local_scalar(
                            "uint64",
                            init=txl.cast(st_hs.stage, "uint64") * txl.uint64(4 * UNITS_PER_STAGE),
                        )
                        mphase("hm-Vn")
                        with txl.if_(elected()), txl.then_():
                            mma_chain(tm, TM_U, op_hs_mn, op_w_mn, ID_VN, True, a_units=hs_u)
                            mk.give(l_vn_full, 0, at=(0,), completion="tcgen05",
                                    owns=(tmem(TM_U, TM_U + 64), tt(P1_VB, P1_VB + 2), tt(P1_HS, P1_HS + 4, R),
                                          tt(P1_AKK, P1_AKK + 1, keep=akk_tail)))
                        st_hs.advance()
                        mphase("hmw-vnT")
                        mk.take(l_vn_empty, 0, at=(0, st_vn.phase), owns=(tmem(TM_U, TM_U + 64), tt(P1_VB, P1_VB + 2)))
                        st_vn.advance()
                        txl.ptx[TC_FENCE_AFTER]()
                        mphase("hm-hupd")
                        with txl.if_(elected()), txl.then_():
                            mma_chain(tm, TM_H, op_kg_k, op_vb_k, ID_HUPD, True)
                            mk.give(l_tiles_empty, 0, at=(0,), completion="tcgen05",
                                    owns=(tt(*P1_TILES), tmem(TM_H, TM_H + 128)))
                        st_tiles.advance()
                        mk.give(launcher, lid(mma_item), owns=(tmem(TM_W, TM_W + 64), tmem(TM_U, TM_U + 64)))
                        mphase_end()

        def p1_loader():
            st_kv = txl.PipelineState(2, phase=1)
            st_akk = txl.PipelineState(1, phase=1)
            st_g = txl.PipelineState(2, phase=1)
            with txl.serial(n_p1) as it:
                chain = txl.local_scalar("int32", init=p1_chain(it))
                seq, head, bos, seq_len, nch = work_coords(chain)
                bos32 = txl.local_scalar("int32", init=txl.cast(bos, "int32"))
                head8 = txl.local_scalar("int32", init=head >> txl.int32(3))
                with txl.serial(nch) as n:
                    tok0 = bos32 + n * txl.int32(CHUNK)
                    load_item = (it, n)
                    with mk.task("p1_load", load_item):
                        mk.take(l_g_empty, st_g.stage, at=(st_g.stage, st_g.phase), owns=g_stage(st_g.stage))
                        with txl.if_(elected()), txl.then_():
                            mk.take(launcher, lid(load_item), owns=(R(g_v[tok0 : tok0 + CHUNK, head, :]),
                                                               R(beta_v[tok0 : tok0 + CHUNK, head8 * 8 : head8 * 8 + 8])))
                            mk.give(l_g_full, st_g.stage, at=(st_g.stage,), completion="target", tx=G_BYTES, owns=())
                            mbg = txl.cuda.cvta_generic_to_shared(p_g.full.ptr_to([st_g.stage]))
                            for j in range(4):
                                txl.ptx[TMA_LD](
                                    TT[P1_G + st_g.stage * txl.int32(4) + txl.int32(j)].ptr_to(0, 0),
                                    txl.address_of(g_map),
                                    txl.int32(32 * j),
                                    tok0,
                                    head,
                                    mbg,
                                )
                            txl.ptx[TMA_LD](
                                s_beta_g.ptr_to([st_g.stage, 0, 0]),
                                txl.address_of(beta_map),
                                txl.int32(0),
                                tok0,
                                head8,
                                mbg,
                            )
                            mk.give(l_g_full, st_g.stage, at=(st_g.stage,), completion="target", owns=g_stage(st_g.stage))
                        st_g.advance()
                        mk.take(l_kv_empty, st_kv.stage, at=(st_kv.stage, st_kv.phase), owns=kv_stage(st_kv.stage))
                        with txl.if_(elected()), txl.then_():
                            mk.take(launcher, lid(load_item), owns=(R(k_v[tok0 : tok0 + CHUNK, head, :]),
                                                               R(v_v[tok0 : tok0 + CHUNK, head, :])))
                            mk.give(l_kv_full, st_kv.stage, at=(st_kv.stage,), completion="target", tx=KV_BYTES, owns=())
                            mb = txl.cuda.cvta_generic_to_shared(p_kv.full.ptr_to([st_kv.stage]))
                            for tmap, half in ((k_map, 0), (v_map, 1)):
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[
                                            P1_KV
                                            + st_kv.stage * txl.int32(4)
                                            + txl.int32((d0 // 64) * 2 + half)
                                        ].ptr_to(0, 0),
                                        txl.address_of(tmap),
                                        txl.int32(d0),
                                        tok0,
                                        head,
                                        mb,
                                    )
                            with txl.if_(n + txl.int32(1) < nch), txl.then_():
                                for tmap in (k_map, v_map):
                                    for d0 in (0, 64):
                                        txl.ptx[TMA_PREFETCH](
                                            txl.address_of(tmap),
                                            txl.int32(d0),
                                            tok0 + txl.int32(CHUNK),
                                            head,
                                        )
                                for d0 in (0, 32, 64, 96):
                                    txl.ptx[TMA_PREFETCH](
                                        txl.address_of(g_map),
                                        txl.int32(d0),
                                        tok0 + txl.int32(CHUNK),
                                        head,
                                    )
                                txl.ptx[TMA_PREFETCH](
                                    txl.address_of(akk_map), txl.int32(0), tok0 + txl.int32(CHUNK), head
                                )
                            mk.give(l_kv_full, st_kv.stage, at=(st_kv.stage,), completion="target", owns=kv_stage(st_kv.stage))
                        st_kv.advance()
                        mk.take(l_akk1_empty, st_akk.stage, at=(st_akk.stage, st_akk.phase), owns=tt(P1_AKK, P1_AKK + 1))
                        with txl.if_(elected()), txl.then_():
                            mk.take(launcher, lid(load_item), owns=R(akk_v[tok0 : tok0 + CHUNK, head, :]))
                            mk.give(l_akk1_full, st_akk.stage, at=(st_akk.stage,), completion="target", tx=AQK_BYTES,
                                    owns=())
                            mb2 = txl.cuda.cvta_generic_to_shared(p_akk1.full.ptr_to([st_akk.stage]))
                            txl.ptx[TMA_LD](
                                TT[P1_AKK + st_akk.stage].ptr_to(0, 0),
                                txl.address_of(akk_map),
                                txl.int32(0),
                                tok0,
                                head,
                                mb2,
                            )
                            mk.give(l_akk1_full, st_akk.stage, at=(st_akk.stage,), completion="target",
                                    owns=tt(P1_AKK, P1_AKK + 1))
                        st_akk.advance()

        def p1_storer():
            st_hs = txl.PipelineState(1, phase=0)
            with txl.serial(n_p1) as it:
                chain = txl.local_scalar("int32", init=p1_chain(it))
                seq, head, bos, seq_len, nch = work_coords(chain)
                cb = chunk_base(seq)
                with mk.task("p1_store", it):
                  with txl.serial(nch) as n:
                    mk.take(l_hs_full, st_hs.stage, at=(st_hs.stage, st_hs.phase),
                            owns=(tt(P1_HS, P1_HS + 4, R),
                                  W(eg_v[bos + txl.cast(n * txl.int32(CHUNK), "int64") : bos + txl.cast((n + txl.int32(1)) * txl.int32(CHUNK), "int64"), head, :])))
                    hs_tail = p1_tail(it, n, nch, 1)
                    with txl.if_(elected()), txl.then_():
                        txl.ptx[FENCE_ASYNC]()
                        idx = (cb + n) * txl.int32(H) + head
                        mk.take(launcher, lid((it, n)), owns=W(hsnap_v[cb + n, head]))
                        for d0 in (0, 64):
                            txl.ptx[TMA_ST](
                                txl.address_of(h_map),
                                txl.int32(d0),
                                txl.int32(0),
                                idx,
                                TT[
                                    P1_HS + st_hs.stage * txl.int32(4) + txl.int32((d0 // 64) * 2)
                                ].ptr_to(0, 0),
                            )
                        txl.ptx[BULK_COMMIT]()
                        txl.ptx[BULK_WAIT_READ](0)
                        mk.give(l_hs_empty, st_hs.stage, at=(st_hs.stage,),
                                owns=tt(P1_HS, P1_HS + 4, R, keep=txl.Not(hs_tail)))
                        mk.give(l_phase, 0, at=PHASE, owns=tt(P1_HS, P1_HS + 4, R, keep=hs_tail))
                    st_hs.advance()

                  with txl.if_(elected()), txl.then_():
                    txl.ptx[BULK_WAIT](0)
                    txl.ptx["fence.proxy.async.global"]()
                    mk.give(l_ready, chain, at=(chain, epoch),
                            owns=(W(hsnap_v[cb : cb + nch, head]), W(eg_v[bos : bos + txl.cast(seq_len, "int64"), head, :])))

        with cg:
            p1_compute()
            with mk.task("phase_join_compute", 0):
                compute_first = (tt(P1_KV + 4, P1_KV + 8, keep=p1_two), tt(T6, T6 + 2))
                mk.take(l_phase, 0, at=PHASE, owns=compute_first + (tmem(TM_DH, TM_DH + 128),))
                # A launch return of W is per warp: each warp returns its eighth of the stages and its own lanes
                # of the state gradient's columns (it later reads and writes only those lanes).
                jw = txl.warp_id_in_role()
                jlo = TM_DH + (jw >> 2) * 64
                mk.give(launcher, 0, owns=(tt_part(P1_KV + 4, P1_KV + 8, jw, keep=p1_two), tt_part(T6, T6 + 2, jw),
                                           W((s_tmem, (jw & 3) * 32, (jw & 3) * 32 + 32, jlo, jlo + 64))))
            tm = tmem_preamble()
            wr = txl.warp_id_in_role()
            lane = txl.lane_id()
            wg = txl.local_scalar("int32", init=wr >> 2)
            quad = txl.local_scalar("int32", init=wr & 3)
            x = txl.local_scalar("int32", init=quad * 32 + lane)
            row0 = txl.local_scalar("int32", init=wg * 32)
            x64 = txl.cast(x, "int64")
            xs = txl.local_scalar("int32", init=x >> 6)
            xr = txl.local_scalar("int32", init=x & 63)
            tid_all = txl.local_scalar("int32", init=wr * 32 + lane)
            phalf = txl.local_scalar("int32", init=x & 1)
            pcol = txl.local_scalar("int32", init=x & ~1)
            prow0 = txl.local_scalar("int32", init=row0 + phalf * 16)
            ps = txl.local_scalar("int32", init=pcol >> 6)
            pr = txl.local_scalar("int32", init=pcol & 63)
            is_odd = phalf != txl.int32(0)
            cyc = txl.local_scalar("int32", init=txl.int32(0))

            def tmem_at(col):
                return txl.cast(tm[0] + col + (quad << 21), "uint32")

            def dh_fragment(keep=True):
                """This warp's lanes and value columns of the state gradient in Tensor Memory."""
                lo = TM_DH + wg * 64
                return W((s_tmem, quad * 32, quad * 32 + 32, lo, keep_hi(keep, lo, lo + 64)))

            def ld32(regs, col, base=0):
                txl.ptx[TC_LD32](*(regs[base + i] for i in range(32)), tmem_at(col))

            def ld8(regs, col, base=0):
                txl.ptx[TC_LD8](*(regs[base + i] for i in range(8)), tmem_at(col))

            def ld4(regs, col, base=0):
                txl.ptx[TC_LD4](*(regs[base + i] for i in range(4)), tmem_at(col))

            def st_row(stage0, col0, words, wbase=0, nunits=4):
                """Write this thread's row x, columns [col0, col0 + 8*nunits) of the [128][64] tile at stage0/stage0+1."""
                for u in range(nunits):
                    txl.ptx["st.shared.v4.b32"](
                        TT[stage0 + xs].ptr_to(xr, col0 + 8 * u),
                        words[wbase + 4 * u],
                        words[wbase + 4 * u + 1],
                        words[wbase + 4 * u + 2],
                        words[wbase + 4 * u + 3],
                    )

            def st_pair_rows(stage0, words):
                """Pair layout: rows pcol and pcol+1, columns [prow0, prow0+16): words[0:8] row pcol, words[8:16] row pcol+1."""
                for r in range(2):
                    for u in range(2):
                        txl.ptx["st.shared.v4.b32"](
                            TT[stage0 + ps].ptr_to(pr + r, prow0 + 8 * u),
                            words[8 * r + 4 * u],
                            words[8 * r + 4 * u + 1],
                            words[8 * r + 4 * u + 2],
                            words[8 * r + 4 * u + 3],
                        )

            def bar_all():
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(256))

            def bar_wg():
                txl.ptx.bar.sync(txl.uint32(2) + txl.cast(wg, "uint32"), txl.uint32(128))

            def twait(nm, owns):
                mk.take(LTC[nm], 0, at=(0, cyc & txl.int32(1)), owns=owns)
                txl.ptx[TC_FENCE_AFTER]()

                txl.ptx[FENCE_ASYNC]()
                txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))

            def marrive(nm, owns):
                txl.ptx[TC_FENCE_BEFORE]()
                mk.give(LMB[nm], 0, at=(0,), owns=owns)

            def lo(w):
                return txl.reinterpret(w << txl.uint32(16), ty="float32")

            def hi(w):
                return txl.reinterpret(w & txl.uint32(0xFFFF0000), ty="float32")

            def shfl_xor1(val):
                r = txl.local_scalar("uint32")
                txl.ptx.shfl_sync.bfly.b32(
                    r,
                    txl.reinterpret(val, ty="uint32"),
                    txl.uint32(1),
                    txl.uint32(0x1F),
                    txl.uint32(0xFFFFFFFF),
                )
                return txl.reinterpret(r, ty="float32")

            def q_ptr(c, col):
                return TT[ST_Q + (col >> 6)].ptr_to(c, col & 63)

            def k_ptr(c, col):
                return TT[ST_K + (col >> 6)].ptr_to(c, col & 63)

            def v_ptr(c, col):
                return TT[ST_V + (col >> 6)].ptr_to(c, col & 63)

            def e_ptr(c, col):
                return TT[ST_G + (col >> 6)].ptr_to(c, col & 63)

            def load_transpose_frag(base, frag):
                """Load this warp's 32x32 block as four groups of four 8x8 fragments."""
                col0 = (quad & txl.int32(1)) * txl.int32(32)
                tile = TT[base + xs]
                for rb in range(2):
                    for cb in range(2):
                        o = 4 * (2 * rb + cb)
                        txl.ptx["ldmatrix.sync.aligned.m8n8.x4.shared.b16"](
                            frag[o],
                            frag[o + 1],
                            frag[o + 2],
                            frag[o + 3],
                            tile.m8n8x4(row0 + txl.int32(16 * rb), col0 + txl.int32(16 * cb), lane),
                        )

            def store_transpose_frag(base, frag):
                """Transpose those fragments in place, turning [token,channel] into [channel,token]."""
                col0 = (quad & txl.int32(1)) * txl.int32(32)
                tile = TT[base + xs]
                mm = lane >> txl.int32(3)
                jj = lane & txl.int32(7)
                for rb in range(2):
                    for cb in range(2):
                        o = 4 * (2 * rb + cb)

                        ptr = tile.ptr_to(
                            col0 + txl.int32(16 * cb) + (mm >> txl.int32(1)) * txl.int32(8) + jj,
                            row0 + txl.int32(16 * rb) + (mm & txl.int32(1)) * txl.int32(8),
                        )
                        txl.ptx["stmatrix.sync.aligned.m8n8.x4.trans.shared.b16"](
                            ptr, frag[o], frag[o + 1], frag[o + 2], frag[o + 3]
                        )

            enA = txl.alloc_local([16], "float32")
            enB = txl.alloc_local([16], "float32")
            egcw = txl.alloc_local([16], "uint64")
            t4 = txl.alloc_local([4], "float32")
            acc = txl.alloc_local([64], "float32")
            wds = txl.alloc_local([32], "uint32")
            dgv = txl.alloc_local([32], "float32")
            gn = txl.local_scalar("float32")
            egn = txl.local_scalar("float32")
            dgk = txl.local_scalar("float32")
            dgk_k = txl.local_scalar("float32")
            t0 = txl.local_scalar("float32")
            t1 = txl.local_scalar("float32")
            u16 = txl.local_scalar("uint16")
            u16b = txl.local_scalar("uint16")

            def ex2(dst, val):
                txl.ptx.ex2.approx.ftz.f32(dst, val)

            def rcp(dst, val):
                txl.ptx.rcp.approx.ftz.f32(dst, txl.Select(state_strong, txl.float32(1.0), val))
                txl.assign(dst, txl.Select(state_strong, txl.float32(0.0), dst))

            def load_u16_pair(words, i, ptr):
                if i % 2 == 0:
                    txl.ptx.ld.global_.nc.u16(u16, ptr)
                else:
                    txl.ptx.ld.global_.nc.u16(u16b, ptr)
                    txl.ptx.mov.b32(words[i >> 1], u16, u16b)

            def load_u16_pair_sh(words, i, ptr):
                if i % 2 == 0:
                    txl.ptx.ld.shared.u16(u16, ptr)
                else:
                    txl.ptx.ld.shared.u16(u16b, ptr)
                    txl.ptx.mov.b32(words[i >> 1], u16, u16b)

            def shfl_xor1_u32(val):
                r = txl.local_scalar("uint32")
                txl.ptx.shfl_sync.bfly.b32(
                    r, val, txl.uint32(1), txl.uint32(0x1F), txl.uint32(0xFFFFFFFF)
                )
                return r

            def gcol_ptr(tensor, i):
                """Global pointer to row (row0+i) of this thread's column (clamped to the last valid row)."""
                tokc = tok0 + txl.cast(txl.min(row0 + txl.int32(i), rows - txl.int32(1)), "int64")
                return tensor.ptr_to([tokc * HK64 + gcol])

            def s_beta_row(c):
                b = txl.local_scalar("float32")
                txl.ptx.ld.shared.f32(b, txl.address_of(s_beta[c]))
                return b

            def wsel(cond, a, b):
                return txl.Select(cond, a, b)

            phase, phase_end = make_phaser()

            with txl.serial(n_p2) as i2:
                work = txl.local_scalar("int32", init=p2_chain(i2))
                seq, head, bos, seq_len, nch = work_coords(work)
                head64 = txl.cast(head, "int64")
                gcol = txl.local_scalar("int64", init=head64 * txl.int64(D) + x64)
                with txl.serial(nch) as rn:
                    n = nch - txl.int32(1) - rn
                    par = cyc & txl.int32(1)

                    rows = txl.int32(CHUNK)
                    last = txl.int32(CHUNK - 1)
                    tok0 = txl.local_scalar(
                        "int64", init=bos + txl.cast(n * txl.int32(CHUNK), "int64")
                    )
                    x_base = txl.local_scalar(
                        "int64", init=(tok0 + txl.cast(row0, "int64")) * HK64 + gcol
                    )

                    gn = txl.local_scalar("float32", init=txl.float32(0.0))
                    state_strong = txl.local_scalar("bool")

                    def state_decay(dst, i, cached_gate):
                        with txl.if_(state_strong):
                            with txl.then_():
                                gi_value = txl.local_scalar("float32")
                                ti = txl.min(row0 + txl.int32(i), last)
                                txl.ptx.ld.global_.nc.f32(
                                    gi_value,
                                    g.ptr_to([(tok0 + txl.cast(ti, "int64")) * HK64 + gcol]),
                                )
                                txl.ptx.ex2.approx.ftz.f32(dst, gn - gi_value)
                            with txl.else_():
                                state_cached = txl.local_scalar("uint32")
                                pack_bf16x2(state_cached, cached_gate, cached_gate)
                                txl.ptx.rcp.approx.ftz.f32(dst, lo(state_cached))

                    phase("w-in")
                    first = cyc == txl.int32(0)
                    later = txl.Not(first)
                    chain_start = rn == txl.int32(0)
                    rows_of = lambda view: W(view[tok0 : tok0 + CHUNK, head, :])
                    rows_r = lambda view: R(view[tok0 : tok0 + CHUNK, head, :])

                    def both(a, b):
                        return b if a is True else a & b

                    def own(base, keep=True):
                        """This lane's channel cells of stages base + 2*wg and +1 (its warpgroup's token half)."""
                        return cells(quad, lane, base + 2 * wg, base + 2 * wg + 2, keep=keep)

                    def own_mid(keep):
                        """This lane's part of the input stages TT[12:18] (mid_free): its channel's cells of the
                        alpha cache stages, and (warpgroup 0) of the word cache stages 16-17."""
                        return own(12, keep) + cells(quad, lane, 16, 18, keep=both(keep, wg == txl.int32(0)))

                    def beta_in_piece(keep):
                        """This thread's 4-byte piece of s_beta_in (mid_free)."""
                        c0 = 2 * (tid_all & 3)
                        return W(s_beta_in[tid_all >> 2 : (tid_all >> 2) + 1, c0 : keep_hi(keep, c0, c0 + 2)])

                    # This channel's strong predicate in the previous cycle's chunk (marker-only).
                    prev_strong = needs_stable(g_last_prev(bos, n, head, rn, i2, x), range_safe)

                    def prev_strong_of(ch):
                        """Channel ch's strong predicate in the previous cycle's chunk (marker-only)."""
                        return needs_stable(g_last_prev(bos, n, head, rn, i2, ch), range_safe)

                    def t3_cells(keep_of):
                        """Every channel's cells of both warpgroups' T3 stages, each kept where keep_of(channel) holds:
                        the row writers of the next cycle write across channels (st_row), so every lane names them all."""
                        return all_cells(T3, T3 + 2, keep_of) + all_cells(T3 + 2, T3 + 4, keep_of)
                    rs_dn = range_safe & diagonal_needed

                    def t2_row(keep):
                        """This channel's row of the T2 tile (zeroed by a state-strong channel)."""
                        return W(TT.buf[T2 + xs, xr : keep_hi(keep, xr, xr + 1), :])

                    def word_cells_dO(keep):
                        """A warpgroup-1 lane's channel cells of the dO stage (its word cache)."""
                        return cells(quad, lane, 18, 20, keep=keep & (wg == txl.int32(1)))

                    def carried(strong, strong_mask):
                        """What the cache writers hand the cache readers at the stable barrier."""
                        return ((tmem(S4, S4 + 64), tmem(S5, S5 + 64), W(s_beta[0:CHUNK]), W(s_beta1[0, 0:CHUNK]),
                                 W(s_dgk[0:2, 0:128]), beta_in_piece(state_strong),
                                 tt(ST_G, ST_G + 2, R, keep=strong_mask != txl.uint32(0)),
                                 tt(S_H, S_H + 4, keep=txl.Not(rs_dn)))
                                + own_mid(state_strong) + cells(quad, lane, 18, 20, keep=strong & (wg == txl.int32(1)))
                                + own(T1, strong) + own(T3, strong) + own(S_H, strong & rs_dn))

                    def carried_to_readers(strong, strong_mask):
                        """`carried` as the cache readers take it: each of a channel's two lanes (one per warpgroup)
                        reads the whole chunk's alpha and word caches, so both name the channel's cells of both
                        warpgroups' cache stages (TT[12:18] state-strong, TT[18:20] strong)."""
                        return ((tmem(S4, S4 + 64), tmem(S5, S5 + 64), W(s_beta[0:CHUNK]), W(s_beta1[0, 0:CHUNK]),
                                 W(s_dgk[0:2, 0:128]), beta_in_piece(state_strong),
                                 tt(ST_G, ST_G + 2, R, keep=strong_mask != txl.uint32(0)),
                                 tt(S_H, S_H + 4, keep=txl.Not(rs_dn)))
                                + cells(quad, lane, 12, 18, keep=state_strong) + cells(quad, lane, 18, 20, keep=strong)
                                + own(T1, strong) + own(T3, strong) + own(S_H, strong & rs_dn))
                    # The first cycle's own arrival on barrier 1, in an occurrence of its own (a give and its take
                    # belong to different Tile occurrences).
                    with txl.if_(first), txl.then_():
                        with mk.task("p2_compute_arrive", cyc):
                            mk.give(l_bar1, 0, at=(1,), owns=())
                    with mk.task("p2_compute", cyc):
                        mk.take(l_in_full, 0, at=(0, par), owns=W(s_beta_in[0:CHUNK, 0:8]))
                        mk.take(l_eg_full, 0, at=(0, par), owns=())
                        # What the launch holds for this cycle, each warp its part, before the 256-thread barrier
                        # that orders every later access after all of them: pass 1's stages on the first cycle (as
                        # returned at barrier 5), this warp's state-gradient lanes at a chain's first chunk.
                        mk.take(launcher, cyc, owns=(tt_part(T3, DVB + 2, wr, keep=first), tt_part(T6, T6 + 2, wr, keep=first),
                                                     dh_fragment(keep=chain_start)))
                        mk.take(launcher, cyc, owns=(W(s_dgk[0 : keep_hi(first, 0, 2), 0:128]), rows_of(dv_v),
                                                     R(dht_v[work]), rows_r(g_v), rows_r(q_v), rows_r(k_v)))
                        phase("w-xT")
                        twait("xT_done", (tt(ST_G, ST_G + 2), tt(ST_Q, ST_V + 2), tmem(S1, S4 + 64), tt(T1, T3),
                                          W(s_beta[0:CHUNK]), W(s_beta1[0, 0:CHUNK])))
                        phase("c0")
                        with txl.if_(lane < txl.int32(8)), txl.then_():
                            btok = wr * txl.int32(8) + lane
                            txl.ptx.ld.shared.u16(u16, s_beta_in.ptr_to([btok, head & txl.int32(7)]))
                            txl.ptx.st.shared.f32(
                                txl.address_of(s_beta[btok]), lo(txl.cast(u16, "uint32"))
                            )

                        egf = txl.alloc_local([32], "float32")
                        xf = txl.alloc_local([32], "float32")
                        qw = txl.alloc_local([16], "uint32")
                        kw = txl.alloc_local([16], "uint32")
                        t3w = txl.alloc_local([16], "uint32")
                        qc = txl.alloc_local([16], "uint32")
                        kc = txl.alloc_local([16], "uint32")
                        vc = txl.alloc_local([16], "uint32")
                        prep0 = txl.local_scalar("uint64")
                        prep1 = txl.local_scalar("uint64")
                        scale_pair = txl.local_scalar("uint64", init=txl.cuda.make_float2(scale, scale))
                        bpair = txl.alloc_local([2], "float32")

                        ld32(xf, S2 + wg * 32)
                        txl.ptx[WAIT_LD]()
                        # The previous cycle's strong channels' T3/DV cells come back with the partials (dg0, bar 1).
                        mk.take(l_bar1, 0, at=(1,), owns=(W(s_dgk[0 : keep_hi(later, 0, 2), 0:128]),)
                                + t3_cells(lambda ch: both(later, prev_strong_of(ch))))
                        for half in range(2):
                            vb32 = txl.alloc_local([16], "float32")
                            for p in range(8):
                                i = 16 * half + 2 * p
                                txl.ptx["ld.shared.v2.f32"](
                                    bpair[0], bpair[1], txl.address_of(s_beta[row0 + i])
                                )
                                txl.assign(vb32[2 * p], xf[i] * bpair[0])
                                txl.assign(vb32[2 * p + 1], xf[i + 1] * bpair[1])
                                pack_bf16x2(vc[i >> 1], xf[i], xf[i + 1])
                            txl.ptx[TC_ST16](
                                tmem_at(S2 + wg * 32 + 16 * half), *(vb32[j] for j in range(16))
                            )
                        txl.ptx[WAIT_ST]()
                        st_row(ST_V, row0, vc, 0, 4)

                        ld4(t4, S1 + 60)
                        ld32(egf, S1 + wg * 32)
                        ld32(xf, S3 + wg * 32)
                        txl.ptx[WAIT_LD]()
                        txl.assign(egn, t4[3])
                        txl.assign(state_strong, egn < txl.float32(0.0625))
                        txl.ptx.ld.global_.nc.f32(
                            gn, g.ptr_to([(tok0 + txl.cast(last, "int64")) * HK64 + gcol])
                        )
                        with txl.if_(state_strong), txl.then_():
                            txl.ptx.ex2.approx.ftz.f32(egn, gn)
                        for i in range(16):
                            txl.ptx["mul.rn.f32x2"](
                                prep0,
                                txl.cuda.make_float2(xf[2 * i], xf[2 * i + 1]),
                                txl.cuda.make_float2(egf[2 * i], egf[2 * i + 1]),
                            )
                            txl.ptx["mul.rn.f32x2"](prep0, prep0, scale_pair)
                            pack_bf16x2(qw[i], txl.cuda.float2_x(prep0), txl.cuda.float2_y(prep0))
                            pack_bf16x2(qc[i], xf[2 * i], xf[2 * i + 1])
                            txl.assign(egcw[i], txl.cuda.make_float2(egf[2 * i], egf[2 * i + 1]))

                        for half in range(2):
                            txl.ptx["tcgen05.ld.sync.aligned.32x32b.x16.b32"](
                                *(xf[16 * half + j] for j in range(16)),
                                tmem_at(S4 + wg * 32 + 16 * half),
                            )
                            txl.ptx[WAIT_LD]()
                            for pp in range(8):
                                i = 8 * half + pp
                                txl.ptx["ld.shared.v2.f32"](
                                    bpair[0], bpair[1], txl.address_of(s_beta[row0 + 2 * i])
                                )
                                txl.ptx.rcp.approx.ftz.f32(
                                    t0, txl.Select(state_strong, txl.float32(1.0), egf[2 * i])
                                )
                                txl.ptx.rcp.approx.ftz.f32(
                                    t1, txl.Select(state_strong, txl.float32(1.0), egf[2 * i + 1])
                                )
                                txl.ptx["mul.rn.f32x2"](
                                    prep0,
                                    txl.cuda.make_float2(xf[2 * i], xf[2 * i + 1]),
                                    txl.cuda.make_float2(t0, t1),
                                )
                                pack_bf16x2(kw[i], txl.cuda.float2_x(prep0), txl.cuda.float2_y(prep0))
                                txl.ptx["mul.rn.f32x2"](
                                    prep1,
                                    txl.cuda.make_float2(xf[2 * i], xf[2 * i + 1]),
                                    txl.cuda.make_float2(egf[2 * i], egf[2 * i + 1]),
                                )
                                txl.ptx["mul.rn.f32x2"](
                                    prep1, prep1, txl.cuda.make_float2(bpair[0], bpair[1])
                                )
                                pack_bf16x2(t3w[i], txl.cuda.float2_x(prep1), txl.cuda.float2_y(prep1))
                                pack_bf16x2(kc[i], xf[2 * i], xf[2 * i + 1])

                        phase("w-chunk")
                        # The previous chunk's T3/DV stages: a strong channel's cells came back through bar 1.
                        mk.take(LTC["chunk_done"], 0, at=(0, par ^ txl.int32(1)),
                                owns=(tt(T6, T6 + 2, keep=later),
                                      tmem(TM_DH, TM_DH + 128, keep=later & txl.Not(chain_start)))
                                + t3_cells(lambda ch: both(later, txl.Not(prev_strong_of(ch)))))
                        txl.ptx[TC_FENCE_AFTER]()
                        txl.ptx[FENCE_ASYNC]()
                        phase("c1")
                        st_row(T1, row0, qw, 0, 4)
                        st_row(T2, row0, kw, 0, 4)
                        st_row(T3, row0, t3w, 0, 4)
                        with txl.if_(state_strong), txl.then_():
                            for pi in range(16):
                                values = txl.alloc_local([2], "float32")
                                for e in range(2):
                                    ti0 = row0 + 2 * pi + e
                                    token = tok0 + txl.cast(txl.min(ti0, last), "int64")
                                    gate = _load_gate(g, token, head, x, H * D)
                                    # Identity-transposed K is already live in kc for output math.
                                    # Static indices avoid reloading these same token/channel pairs.
                                    kval = lo(kc[pi]) if e == 0 else hi(kc[pi])
                                    decay = txl.local_scalar("float32")
                                    txl.ptx.ex2.approx.ftz.f32(decay, gn - gate)
                                    txl.assign(
                                        values[e],
                                        txl.Select(ti0 < rows, kval * decay, txl.float32(0.0)),
                                    )
                                word = txl.local_scalar("uint32")
                                pack_bf16x2(word, values[0], values[1])
                                txl.ptx.st.shared.b32(TT[T2 + xs].ptr_to(xr, row0 + 2 * pi), word)
                        txl.ptx[FENCE_ASYNC]()
                        marrive("t_early", (tt(T1, T3 + 2), tmem(S1, S4 + 64)))
                        phase("c1c")

                        phase("w-h")
                        mk.take(l_h_full, 0, at=(0, par), owns=tt(S_H, S_H + 4, R))
                        txl.ptx[TC_FENCE_AFTER]()
                        phase("c2")
                        dgk2 = txl.local_scalar(
                            "uint64", init=txl.cuda.make_float2(txl.float32(0.0), txl.float32(0.0))
                        )
                        hst = txl.local_scalar("int32", init=wg * 2 + xs)
                        dbase = (
                            (txl.cast(seq, "int64") * txl.int64(H) + head64) * txl.int64(D) + x64
                        ) * txl.int64(D) + txl.cast(wg * 64, "int64")
                        with txl.if_(rn == txl.int32(0)):
                            with txl.then_():
                                for m in range(8):
                                    txl.ptx[
                                        "ld.global.nc.L1::no_allocate.L2::evict_normal.L2::256B.v8.f32"
                                    ](
                                        *(acc[8 * m + i] for i in range(8)),
                                        dht.ptr_to([dbase + txl.int64(8 * m)]),
                                    )
                            with txl.else_():
                                ld32(acc, TM_DH + wg * 64)
                                ld32(acc, TM_DH + wg * 64 + 32, 32)
                                txl.ptx[WAIT_LD]()
                        for half in range(2):
                            hc = wg * 64 + 32 * half
                            a0 = 32 * half

                            raw_dh = txl.alloc_local([16], "uint32")
                            for p in range(16):
                                raw0 = txl.local_scalar("float32", init=acc[a0 + 2 * p])
                                raw1 = txl.local_scalar("float32", init=acc[a0 + 2 * p + 1])
                                dpair = txl.local_scalar("uint64")
                                txl.ptx["mul.rn.f32x2"](
                                    dpair,
                                    txl.cuda.make_float2(raw0, raw1),
                                    txl.cuda.make_float2(egn, egn),
                                )
                                txl.assign(acc[a0 + 2 * p], txl.cuda.float2_x(dpair))
                                txl.assign(acc[a0 + 2 * p + 1], txl.cuda.float2_y(dpair))
                                pack_bf16x2(
                                    raw_dh[p],
                                    txl.Select(state_strong, raw0, acc[a0 + 2 * p]),
                                    txl.Select(state_strong, raw1, acc[a0 + 2 * p + 1]),
                                )
                            for u in range(4):
                                txl.ptx["ld.shared.v4.b32"](
                                    wds[0],
                                    wds[1],
                                    wds[2],
                                    wds[3],
                                    TT[S_H + hst].ptr_to(xr, 32 * half + 8 * u),
                                )
                                for p in range(4):
                                    txl.ptx["fma.rn.f32x2"](
                                        dgk2,
                                        txl.cuda.make_float2(lo(wds[p]), hi(wds[p])),
                                        txl.cuda.make_float2(
                                            acc[a0 + 8 * u + 2 * p], acc[a0 + 8 * u + 2 * p + 1]
                                        ),
                                        dgk2,
                                    )
                            for u in range(4):
                                txl.ptx["st.shared.v4.b32"](
                                    TT[DHB + hst].ptr_to(xr, 32 * half + 8 * u),
                                    raw_dh[4 * u],
                                    raw_dh[4 * u + 1],
                                    raw_dh[4 * u + 2],
                                    raw_dh[4 * u + 3],
                                )
                            txl.ptx[TC_ST32](tmem_at(TM_DH + hc), *(acc[a0 + i] for i in range(32)))
                        txl.assign(dgk, txl.cuda.float2_x(dgk2) + txl.cuda.float2_y(dgk2))
                        txl.ptx[WAIT_ST]()
                        txl.ptx[FENCE_ASYNC]()
                        marrive("dhb_ready", (tt(DHB, DHB + 4), tmem(TM_DH, TM_DH + 128)))

                        def readout_to_tile(slot, stage0):
                            ld32(acc, slot + wg * 32)
                            txl.ptx[WAIT_LD]()
                            for p in range(16):
                                pack_bf16x2(wds[p], acc[2 * p], acc[2 * p + 1])
                            st_row(stage0, row0, wds, 0, 4)
                            txl.ptx[FENCE_ASYNC]()

                        phase("w-Z")
                        twait("Z_done", tmem(S2, S2 + 64))
                        phase("c3")
                        readout_to_tile(S2, ZT)
                        marrive("zT_ready", (tt(ZT, ZT + 2), tmem(S2, S2 + 64)))
                        phase("w-dv2")
                        twait("dv2_done", (tmem(S3, S3 + 64), t2_row(state_strong)))
                        phase("c5")
                        readout_to_tile(S3, DV2)
                        with txl.if_(state_strong), txl.then_():
                            for i in range(16):
                                txl.assign(kw[i], txl.uint32(0))
                            st_row(T2, row0, kw, 0, 4)
                        txl.ptx[FENCE_ASYNC]()
                        marrive("dv2T_ready", (tt(DV2, DV2 + 2), tmem(S3, S3 + 64), t2_row(state_strong)))
                        phase("w-Vn")
                        twait("Vn_done", tmem(S2, S2 + 64))
                        phase("c4")
                        readout_to_tile(S2, T6)
                        marrive("vnT_ready", (tt(T6, T6 + 2), tmem(S2, S2 + 64)))

                        def readout64(slot, stage, mask, scale_by=None, negate=False):
                            ld32(acc, slot + wg * 32)
                            txl.ptx[WAIT_LD]()
                            cc = quad * 16 + lane
                            with txl.if_(lane < txl.int32(16)), txl.then_():
                                for p in range(16):
                                    vv2 = []
                                    for e in range(2):
                                        jj = row0 + 2 * p + e
                                        val = acc[2 * p + e]
                                        if scale_by is not None:
                                            val = val * scale_by
                                        if negate:
                                            val = txl.float32(0.0) - val
                                        vv2.append(
                                            val
                                            if mask is None
                                            else txl.Select(mask(cc, jj), val, txl.float32(0.0))
                                        )
                                    pack_bf16x2(wds[p], vv2[0], vv2[1])
                                for u in range(4):
                                    txl.ptx["st.shared.v4.b32"](
                                        TT[stage].ptr_to(cc, row0 + 8 * u),
                                        wds[4 * u],
                                        wds[4 * u + 1],
                                        wds[4 * u + 2],
                                        wds[4 * u + 3],
                                    )
                            txl.ptx[FENCE_ASYNC]()

                        def readout64_half(slot, stage, mask, negate=False):
                            txl.ptx[TC_LD_HALF32](*(acc[i] for i in range(16)), tmem_at(slot + wg * 32))
                            txl.ptx[WAIT_LD]()
                            cc0 = quad * 16 + (lane >> txl.int32(2))
                            cc1 = cc0 + txl.int32(8)
                            for rep in range(4):
                                jj0 = row0 + txl.int32(8 * rep) + (lane & txl.int32(3)) * txl.int32(2)
                                jj1 = jj0 + txl.int32(1)
                                v00 = acc[4 * rep]
                                v01 = acc[4 * rep + 1]
                                v10 = acc[4 * rep + 2]
                                v11 = acc[4 * rep + 3]
                                if negate:
                                    v00 = txl.float32(0.0) - v00
                                    v01 = txl.float32(0.0) - v01
                                    v10 = txl.float32(0.0) - v10
                                    v11 = txl.float32(0.0) - v11
                                if mask is not None:
                                    v00 = txl.Select(mask(cc0, jj0), v00, txl.float32(0.0))
                                    v01 = txl.Select(mask(cc0, jj1), v01, txl.float32(0.0))
                                    v10 = txl.Select(mask(cc1, jj0), v10, txl.float32(0.0))
                                    v11 = txl.Select(mask(cc1, jj1), v11, txl.float32(0.0))
                                pack_bf16x2(wds[2 * rep], v00, v01)
                                pack_bf16x2(wds[2 * rep + 1], v10, v11)
                            tile = TT[stage]
                            for half in range(2):
                                txl.ptx["stmatrix.sync.aligned.m8n8.x4.shared.b16"](
                                    tile.m8n8x4(
                                        quad * txl.int32(16), row0 + txl.int32(16 * half), lane
                                    ),
                                    wds[4 * half],
                                    wds[4 * half + 1],
                                    wds[4 * half + 2],
                                    wds[4 * half + 3],
                                )
                            txl.ptx[FENCE_ASYNC]()

                        phase("w-dAs")
                        twait("dAs_done", (tmem(S4, S4 + 64), tt(ZT, ZT + 2)))
                        phase("c8")

                        readout64_half(S4, DAM, lambda cc, jj: jj < cc)
                        marrive("dAm_ready", (tt(DAM, DAM + 1), tmem(S4, S4 + 64)))
                        phase("w-dAqk")
                        twait("dAqk_done", tmem(S1, S1 + 64))
                        phase("c7")

                        readout64_half(S1, T5, lambda cc, jj: jj <= cc)
                        with txl.if_(diagonal_needed), txl.then_():
                            bar_all()
                            with txl.if_((wg == txl.int32(0)) & (x < txl.int32(64))), txl.then_():
                                diag_bits = txl.local_scalar("uint16")
                                txl.ptx.ld.shared.u16(diag_bits, TT[T5].ptr_to(x, x))
                                txl.ptx.st.shared.f32(
                                    s_beta1.ptr_to([0, x]), bf16_bits_to_f32(diag_bits) * scale
                                )
                                txl.ptx.st.shared.b16(TT[T5].ptr_to(x, x), txl.uint16(0))
                            txl.ptx[FENCE_ASYNC]()
                        marrive("dAqk_tile_ready", (tt(T5, T5 + 1), tmem(S1, S1 + 64)))
                        twait("dk_done", (tmem(S5, S5 + 64), tt(DHB, DHB + 4), tt(T6, T6 + 2)))
                        phase("w-dvb")
                        twait("dvb_done", (tmem(S3, S3 + 64), tt(DVB, DVB + 2)))
                        phase("passA")

                        pbx = txl.local_scalar("int32", init=txl.int32(PB0) + wg * txl.int32(PB1 - PB0))

                        def pass_a(full):
                            assert full
                            pa_acc = txl.local_scalar("uint64")
                            pa_v = txl.local_scalar("uint64")
                            pa_db = txl.local_scalar("uint64")
                            pa_dv = txl.local_scalar("uint64")
                            pa_word = txl.local_scalar("uint32")
                            ld8(acc, S3 + wg * 32, 0)
                            txl.ptx[WAIT_LD]()
                            for b in range(4):
                                ab = 8 * (b % 2)
                                if b < 3:
                                    ld8(acc, S3 + wg * 32 + 8 * (b + 1), 8 * ((b + 1) % 2))
                                vq = txl.alloc_local([4], "uint32")
                                txl.ptx["ld.shared.v4.b32"](
                                    vq[0], vq[1], vq[2], vq[3], TT[ST_V + xs].ptr_to(xr, row0 + 8 * b)
                                )
                                dbp = txl.alloc_local([8], "float32")
                                for p in range(4):
                                    i = 8 * b + 2 * p
                                    txl.assign(
                                        pa_acc,
                                        txl.cuda.make_float2(acc[ab + 2 * p], acc[ab + 2 * p + 1]),
                                    )
                                    txl.assign(pa_v, txl.cuda.make_float2(lo(vq[p]), hi(vq[p])))
                                    txl.ptx["mul.rn.f32x2"](pa_db, pa_acc, pa_v)
                                    txl.assign(dbp[2 * p], txl.cuda.float2_x(pa_db))
                                    txl.assign(dbp[2 * p + 1], txl.cuda.float2_y(pa_db))
                                    txl.ptx["ld.shared.v2.f32"](
                                        t4[0], t4[1], txl.address_of(s_beta[row0 + i])
                                    )
                                    txl.ptx["mul.rn.f32x2"](
                                        pa_dv, pa_acc, txl.cuda.make_float2(t4[0], t4[1])
                                    )
                                    pack_bf16x2(
                                        pa_word, txl.cuda.float2_x(pa_dv), txl.cuda.float2_y(pa_dv)
                                    )
                                    txl.ptx["st.global.L1::no_allocate.b16"](
                                        dv.ptr_to([x_base + txl.int64(i * HK)]),
                                        txl.cast(pa_word, "uint16"),
                                    )
                                    txl.ptx["st.global.L1::no_allocate.b16"](
                                        dv.ptr_to([x_base + txl.int64((i + 1) * HK)]),
                                        txl.cast(pa_word >> txl.uint32(16), "uint16"),
                                    )

                                for e in range(8):
                                    i = 8 * b + e
                                    txl.ptx.st.shared.f32(
                                        TT[pbx + (i >> 4)].ptr_to(4 * (i & 15) + quad, 2 * lane), dbp[e]
                                    )

                                dvw = txl.alloc_local([4], "uint32")
                                for p in range(4):
                                    pack_bf16x2(dvw[p], acc[ab + 2 * p], acc[ab + 2 * p + 1])
                                txl.ptx["st.shared.v4.b32"](
                                    TT[DVB + xs].ptr_to(xr, row0 + 8 * b),
                                    dvw[0],
                                    dvw[1],
                                    dvw[2],
                                    dvw[3],
                                )
                                if b < 3:
                                    txl.ptx[WAIT_LD]()

                        pass_a(True)
                        txl.ptx[FENCE_ASYNC]()
                        marrive("dv_epi_done", (tt(DVB, DVB + 2), tmem(S3, S3 + 64)))
                        phase("w-X")
                        twait("X_done", tmem(S1, S1 + 64))
                        phase("c9")
                        readout64_half(S1, T6, None)
                        marrive("X_ready", (tt(T6, T6 + 2), tmem(S1, S1 + 64)))
                        phase("dbv")
                        bar_wg()
                        tq = lane & txl.int32(3)
                        ti = quad * 8 + (lane >> 2)
                        srow = (quad & txl.int32(1)) * 32 + lane
                        dsum_v = txl.local_scalar("float32", init=txl.float32(0.0))
                        for u in range(8):
                            txl.ptx["ld.shared.v4.f32"](
                                t4[0], t4[1], t4[2], t4[3], TT[pbx + (quad >> 1)].ptr_to(srow, 8 * u)
                            )
                            txl.assign(dsum_v, dsum_v + ((t4[0] + t4[1]) + (t4[2] + t4[3])))

                        txl.ptx[FENCE_ASYNC]()
                        # A channel without the stable path returns its part of the input stages here.
                        with txl.if_(txl.Not(state_strong)), txl.then_():
                            mk.give(l_mid_free, 0, at=(0,), owns=own_mid(True) + (beta_in_piece(True),))
                        phase("w-Y")
                        # Y_done also brings the MMA's read share of the H stage (its last reader before the
                        # residuals), and where the residuals run, T1-T3, S4, S6 and T6.
                        twait("Y_done", (tmem(S2, S2 + 64), tt(T5 + 1, T5 + 2), tt(S_H, S_H + 4, R),
                                         tt(T1, T3 + 2, keep=rs_dn), tmem(S4, S4 + 64, keep=rs_dn),
                                         tmem(S6, S6 + 64, keep=rs_dn), tt(T6, T6 + 2, keep=rs_dn)))
                        # Both read shares of the H stage (state-dot, MMA) become W, per warp: every reader is ordered
                        # before here through the MMA's commits.
                        mk.give(launcher, cyc, owns=tt_part(S_H, S_H + 4, wr, R))
                        mk.give(launcher, cyc, owns=tt_part(S_H, S_H + 4, wr, R))
                        mk.take(launcher, cyc, owns=tt_part(S_H, S_H + 4, wr))
                        phase("c10")
                        strong = txl.local_scalar("bool", init=_needs_stable(gn, range_safe))
                        readout64_half(S2, T5 + 1, lambda cc, jj: jj < cc, negate=True)
                        # Y_done proves the prior X/Vn readers of T6 have finished.
                        # Include earlier gate-cache rounding in the derivative
                        # residual, without changing the state-update operands.
                        with txl.if_(range_safe & diagonal_needed & txl.Not(strong)), txl.then_():
                            precise_end = txl.local_scalar("float32")
                            txl.ptx.ld.global_.nc.f32(
                                precise_end, g.ptr_to([(tok0 + txl.cast(last, "int64")) * HK64 + gcol])
                            )
                            for precise_pair in range(16):
                                precise_values = txl.alloc_local([2], "float32")
                                for precise_half in range(2):
                                    precise_log = txl.local_scalar("float32")
                                    precise_token = txl.min(
                                        row0 + txl.int32(2 * precise_pair + precise_half), last
                                    )
                                    txl.ptx.ld.global_.nc.f32(
                                        precise_log,
                                        g.ptr_to(
                                            [(tok0 + txl.cast(precise_token, "int64")) * HK64 + gcol]
                                        ),
                                    )
                                    txl.ptx.ex2.approx.ftz.f32(
                                        precise_values[precise_half],
                                        precise_log + _gate_offset(precise_end, range_safe),
                                    )
                                txl.assign(
                                    egcw[precise_pair],
                                    txl.cuda.make_float2(precise_values[0], precise_values[1]),
                                )
                        with txl.if_(range_safe & diagonal_needed & txl.Not(strong)), txl.then_():
                            for rebuild_pair in range(16):
                                rebuild_i = 2 * rebuild_pair
                                rebuild_beta = txl.alloc_local([2], "float32")
                                txl.ptx["ld.shared.v2.f32"](
                                    rebuild_beta[0],
                                    rebuild_beta[1],
                                    txl.address_of(s_beta[row0 + rebuild_i]),
                                )
                                rebuild_gate = egcw[rebuild_pair]
                                rebuild_k = txl.cuda.make_float2(
                                    lo(kc[rebuild_pair]), hi(kc[rebuild_pair])
                                )
                                rebuild_q = txl.cuda.make_float2(
                                    lo(qc[rebuild_pair]), hi(qc[rebuild_pair])
                                )
                                rebuild_full = txl.local_scalar("uint64")
                                rebuild_word = txl.local_scalar("uint32")
                                rebuild_inv = txl.alloc_local([2], "float32")
                                txl.ptx.rcp.approx.ftz.f32(
                                    rebuild_inv[0], txl.cuda.float2_x(rebuild_gate)
                                )
                                txl.ptx.rcp.approx.ftz.f32(
                                    rebuild_inv[1], txl.cuda.float2_y(rebuild_gate)
                                )
                                for rebuild_tile in range(3):
                                    if rebuild_tile == 0:
                                        txl.ptx["mul.rn.f32x2"](rebuild_full, rebuild_q, rebuild_gate)
                                        txl.ptx["mul.rn.f32x2"](rebuild_full, rebuild_full, scale_pair)
                                    elif rebuild_tile == 1:
                                        txl.ptx["mul.rn.f32x2"](
                                            rebuild_full,
                                            rebuild_k,
                                            txl.cuda.make_float2(rebuild_inv[0], rebuild_inv[1]),
                                        )
                                    else:
                                        txl.ptx["mul.rn.f32x2"](rebuild_full, rebuild_k, rebuild_gate)
                                        txl.ptx["mul.rn.f32x2"](
                                            rebuild_full,
                                            rebuild_full,
                                            txl.cuda.make_float2(rebuild_beta[0], rebuild_beta[1]),
                                        )
                                    pack_bf16x2(
                                        rebuild_word,
                                        txl.Select(
                                            row0 + txl.int32(rebuild_i) < rows,
                                            txl.cuda.float2_x(rebuild_full),
                                            txl.float32(0.0),
                                        ),
                                        txl.Select(
                                            row0 + txl.int32(rebuild_i + 1) < rows,
                                            txl.cuda.float2_y(rebuild_full),
                                            txl.float32(0.0),
                                        ),
                                    )
                                    txl.ptx.st.shared.b32(
                                        TT[(T1, T2, T3)[rebuild_tile] + xs].ptr_to(
                                            xr, row0 + rebuild_i
                                        ),
                                        rebuild_word,
                                    )
                        # S4 and S6 contain state contractions before the intra sums.
                        # Balance those FP32 accumulators, after their tensor producers
                        # finish at Y_done, to compensate the common intra gate shift.
                        # Execute TMEM operations with all lanes; only the factor varies.
                        with txl.if_(range_safe & diagonal_needed), txl.then_():
                            shift_scale = txl.local_scalar("float32")
                            txl.ptx.ex2.approx.ftz.f32(shift_scale, -_gate_offset(gn, range_safe))
                            for shift_slot in (S4, S6):
                                for shift_group in range(4):
                                    shift_regs = txl.alloc_local([8], "float32")
                                    ld8(shift_regs, shift_slot + wg * 32 + 8 * shift_group)
                                    txl.ptx[WAIT_LD]()
                                    for shift_i in range(8):
                                        txl.assign(
                                            shift_regs[shift_i], shift_regs[shift_i] * shift_scale
                                        )
                                    txl.ptx[TC_ST8](
                                        tmem_at(shift_slot + wg * 32 + 8 * shift_group),
                                        *(shift_regs[z] for z in range(8)),
                                    )
                                    txl.ptx[WAIT_ST]()
                        # Recover the bf16 rounding residual of beta*k*cached_gate.
                        with txl.if_(range_safe & diagonal_needed), txl.then_():
                            # Y_done joins prior H tensor reads; join all scalar H readers too.
                            bar_all()
                            for residual_group in range(4):
                                residual_words = txl.alloc_local([4], "uint32")
                                residual_query_words = txl.alloc_local([4], "uint32")
                                residual_inverse_words = txl.alloc_local([4], "uint32")
                                with txl.if_(txl.Not(strong)):
                                    with txl.then_():
                                        for residual_pair in range(4):
                                            residual_i = 8 * residual_group + 2 * residual_pair
                                            residual_beta = txl.alloc_local([2], "float32")
                                            residual_high = txl.local_scalar("uint32")
                                            residual_full = txl.local_scalar("uint64")
                                            txl.ptx["ld.shared.v2.f32"](
                                                residual_beta[0],
                                                residual_beta[1],
                                                txl.address_of(s_beta[row0 + residual_i]),
                                            )
                                            txl.ptx.ld.shared.b32(
                                                residual_high, TT[T3 + xs].ptr_to(xr, row0 + residual_i)
                                            )
                                            txl.ptx["mul.rn.f32x2"](
                                                residual_full,
                                                txl.cuda.make_float2(
                                                    lo(kc[residual_i >> 1]), hi(kc[residual_i >> 1])
                                                ),
                                                txl.cuda.make_float2(
                                                    txl.cuda.float2_x(egcw[residual_i >> 1]),
                                                    txl.cuda.float2_y(egcw[residual_i >> 1]),
                                                ),
                                            )
                                            txl.ptx["mul.rn.f32x2"](
                                                residual_full,
                                                residual_full,
                                                txl.cuda.make_float2(
                                                    residual_beta[0], residual_beta[1]
                                                ),
                                            )
                                            txl.ptx["sub.rn.f32x2"](
                                                residual_full,
                                                residual_full,
                                                txl.cuda.make_float2(
                                                    lo(residual_high), hi(residual_high)
                                                ),
                                            )
                                            pack_bf16x2(
                                                residual_words[residual_pair],
                                                txl.Select(
                                                    txl.Not(strong)
                                                    & (row0 + txl.int32(residual_i) < rows),
                                                    txl.cuda.float2_x(residual_full),
                                                    txl.float32(0.0),
                                                ),
                                                txl.Select(
                                                    txl.Not(strong)
                                                    & (row0 + txl.int32(residual_i + 1) < rows),
                                                    txl.cuda.float2_y(residual_full),
                                                    txl.float32(0.0),
                                                ),
                                            )
                                            # H readers are complete and the loader waits on b_h_free.
                                            # Stable corrections reuse this tile only after chunk_done.
                                            txl.ptx.ld.shared.b32(
                                                residual_high, TT[T1 + xs].ptr_to(xr, row0 + residual_i)
                                            )
                                            txl.ptx["mul.rn.f32x2"](
                                                residual_full,
                                                txl.cuda.make_float2(
                                                    lo(qc[residual_i >> 1]), hi(qc[residual_i >> 1])
                                                ),
                                                txl.cuda.make_float2(
                                                    txl.cuda.float2_x(egcw[residual_i >> 1]),
                                                    txl.cuda.float2_y(egcw[residual_i >> 1]),
                                                ),
                                            )
                                            txl.ptx["mul.rn.f32x2"](
                                                residual_full, residual_full, scale_pair
                                            )
                                            txl.ptx["sub.rn.f32x2"](
                                                residual_full,
                                                residual_full,
                                                txl.cuda.make_float2(
                                                    lo(residual_high), hi(residual_high)
                                                ),
                                            )
                                            pack_bf16x2(
                                                residual_query_words[residual_pair],
                                                txl.Select(
                                                    txl.Not(strong)
                                                    & (row0 + txl.int32(residual_i) < rows),
                                                    txl.cuda.float2_x(residual_full),
                                                    txl.float32(0.0),
                                                ),
                                                txl.Select(
                                                    txl.Not(strong)
                                                    & (row0 + txl.int32(residual_i + 1) < rows),
                                                    txl.cuda.float2_y(residual_full),
                                                    txl.float32(0.0),
                                                ),
                                            )
                                            residual_inv_lo = txl.local_scalar("float32")
                                            residual_inv_hi = txl.local_scalar("float32")
                                            txl.ptx.rcp.approx.ftz.f32(
                                                residual_inv_lo,
                                                txl.Select(
                                                    strong,
                                                    txl.float32(1.0),
                                                    txl.cuda.float2_x(egcw[residual_i >> 1]),
                                                ),
                                            )
                                            txl.ptx.rcp.approx.ftz.f32(
                                                residual_inv_hi,
                                                txl.Select(
                                                    strong,
                                                    txl.float32(1.0),
                                                    txl.cuda.float2_y(egcw[residual_i >> 1]),
                                                ),
                                            )
                                            txl.ptx.ld.shared.b32(
                                                residual_high, TT[T2 + xs].ptr_to(xr, row0 + residual_i)
                                            )
                                            txl.ptx["mul.rn.f32x2"](
                                                residual_full,
                                                txl.cuda.make_float2(
                                                    lo(kc[residual_i >> 1]), hi(kc[residual_i >> 1])
                                                ),
                                                txl.cuda.make_float2(residual_inv_lo, residual_inv_hi),
                                            )
                                            txl.ptx["sub.rn.f32x2"](
                                                residual_full,
                                                residual_full,
                                                txl.cuda.make_float2(
                                                    lo(residual_high), hi(residual_high)
                                                ),
                                            )
                                            pack_bf16x2(
                                                residual_inverse_words[residual_pair],
                                                txl.Select(
                                                    txl.Not(strong)
                                                    & (row0 + txl.int32(residual_i) < rows),
                                                    txl.cuda.float2_x(residual_full),
                                                    txl.float32(0.0),
                                                ),
                                                txl.Select(
                                                    txl.Not(strong)
                                                    & (row0 + txl.int32(residual_i + 1) < rows),
                                                    txl.cuda.float2_y(residual_full),
                                                    txl.float32(0.0),
                                                ),
                                            )
                                    with txl.else_():
                                        for residual_pair in range(4):
                                            txl.assign(residual_words[residual_pair], txl.uint32(0))
                                            txl.assign(
                                                residual_query_words[residual_pair], txl.uint32(0)
                                            )
                                            txl.assign(
                                                residual_inverse_words[residual_pair], txl.uint32(0)
                                            )
                                txl.ptx["st.shared.v4.b32"](
                                    TT[T6 + xs].ptr_to(xr, row0 + 8 * residual_group),
                                    *(residual_words[z] for z in range(4)),
                                )
                                txl.ptx["st.shared.v4.b32"](
                                    TT[S_H + xs].ptr_to(xr, row0 + 8 * residual_group),
                                    *(residual_query_words[z] for z in range(4)),
                                )
                                txl.ptx["st.shared.v4.b32"](
                                    TT[S_H + 2 + xs].ptr_to(xr, row0 + 8 * residual_group),
                                    *(residual_inverse_words[z] for z in range(4)),
                                )
                            txl.ptx[FENCE_ASYNC]()
                        # A strong lane's alpha-cache cells (and warpgroup 0's word-cache cells) go to its cache writes.
                        marrive("intra_ready", (tt(T5 + 1, T5 + 2), tmem(S2, S2 + 64), tt(T1, T3 + 2, keep=rs_dn),
                                                tmem(S4, S4 + 64, keep=rs_dn), tmem(S6, S6 + 64, keep=rs_dn),
                                                tt(T6, T6 + 2, keep=rs_dn), tt(S_H, S_H + 4, keep=rs_dn)) + own_mid(strong))

                        phase("w-epi")
                        twait("dq2_done", tmem(S4, S4 + 64))
                        phase("epi")

                        def extra_ptr(base, i):
                            return TT[base + 2 * wg + (i >> 4)].ptr_to(4 * (i & 15) + quad, 2 * lane)

                        strong_mask = txl.local_scalar("uint32")
                        txl.ptx.vote_sync.ballot.b32(
                            strong_mask, txl.ptx.pred(strong), txl.uint32(0xFFFFFFFF)
                        )

                        def cached_ptr(base, ti):
                            return TT[base + (ti >> 4)].ptr_to(4 * (ti & 15) + quad, 2 * lane)

                    with txl.if_(strong_mask != txl.uint32(0)), txl.then_():
                        with mk.task("p2_compute", cyc):
                            # This chunk's MMA work is complete: the strong channels' cells of the retired operand
                            # stages (outputs) and of dO (word cache), and a read share of dAqk/dAkk.
                            twait("chunk_done", (tt(ST_G, ST_G + 2, R),) + own(T1, strong) + own(T3, strong)
                                  + cells(quad, lane, 18, 20, keep=strong & (wg == txl.int32(1)))
                                  + own(S_H, strong & rs_dn))
                            # A strong wg 1 lane's dO cells (its word cache) to its cache writes.
                            mk.give(launcher, cyc, owns=word_cells_dO(strong))
                        with mk.task("p2_stable_cache", cyc):
                            mk.take(launcher, cyc, owns=word_cells_dO(strong) + (rows_r(g_v), rows_r(q_v), rows_r(k_v)))
                            # Repair (CUTLASS's pattern: the readers arrive, the writer waits): every compute thread
                            # arrives on intra_ready after its last reads of the V stage and of the dbp partials (TT[12:18]),
                            # which the caches below overwrite; the strong warps wait for it too. The source orders them
                            # only through the MMA's commit on chunk_done, which tracks the MMA's own work only. The
                            # cache writes are a Task of their own: the readers' arrivals give the cells, this take
                            # brings them to the writer, which returns them through the launch.
                            mk.take(LMB["intra_ready"], 0, at=(0, cyc & txl.int32(1)), owns=own_mid(strong))
                            with txl.if_(strong), txl.then_():
                                with txl.serial(32) as i:
                                    token = tok0 + txl.cast(txl.min(row0 + i, last), "int64")
                                    gate = _load_gate(g, token, head, x, H * D)
                                    previous_gate = _load_gate(
                                        g, txl.max(tok0, token - txl.int64(1)), head, x, H * D
                                    )
                                    txl.ptx.ex2.approx.ftz.f32(gate, gate - previous_gate)
                                    q_value = _load_bf16_f32(
                                        q.ptr_to(
                                            [token * txl.int64(H * D) + txl.cast(head * D + x, "int64")]
                                        )
                                    )
                                    k_value = _load_bf16_f32(
                                        k.ptr_to(
                                            [token * txl.int64(H * D) + txl.cast(head * D + x, "int64")]
                                        )
                                    )
                                    word = txl.local_scalar("uint32")
                                    pack_bf16x2(word, q_value, k_value)
                                    txl.ptx.st.shared.f32(cached_ptr(12, row0 + i), gate)
                                    txl.ptx.st.shared.b32(cached_ptr(16, row0 + i), word)
                            mk.give(launcher, cyc, owns=own_mid(strong) + word_cells_dO(strong))
                        with mk.task("p2_compute", cyc):
                            mk.take(launcher, cyc, owns=own_mid(strong) + word_cells_dO(strong))
                    with mk.task("p2_compute", cyc):
                        txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))
                        # Every cache writer publishes its stores before other
                        # warps scan the full chunk, including the other token half.
                        mk.give(l_stable_full, 0, at=(0,), owns=carried(strong, strong_mask))
                    with mk.task("p2_epilogue", cyc):
                        mk.take(l_stable_full, 0, at=(0, par), owns=carried_to_readers(strong, strong_mask))
                        mk.take(launcher, cyc, owns=(rows_of(dq_v), rows_of(dk_v),
                                                     W(db_v[tok0 : tok0 + CHUNK, head : head + 1]), rows_r(g_v)))
                        with txl.if_(strong_mask != txl.uint32(0)), txl.then_():
                            cooperative_count = txl.local_scalar("uint32")
                            txl.ptx.popc.b32(cooperative_count, strong_mask)
                            with txl.if_(cooperative_count <= txl.uint32(12)):
                                with txl.then_():
                                    cooperative_left = txl.local_scalar("uint32", init=strong_mask)
                                    with txl.while_(cooperative_left != txl.uint32(0)):
                                        cooperative_channel = txl.local_scalar(
                                            "int32", init=txl.int32(0)
                                        )
                                        cooperative_valid = txl.local_scalar("bool", init=False)
                                        for group in range(4):
                                            cooperative_bit = txl.local_scalar("uint32")
                                            txl.ptx.bfind.u32(cooperative_bit, cooperative_left)
                                            txl.assign(
                                                cooperative_channel,
                                                txl.Select(
                                                    (lane // 8) == group,
                                                    txl.cast(cooperative_bit & txl.uint32(31), "int32"),
                                                    cooperative_channel,
                                                ),
                                            )
                                            txl.assign(
                                                cooperative_valid,
                                                cooperative_valid
                                                | (
                                                    ((lane // 8) == group)
                                                    & (cooperative_left != txl.uint32(0))
                                                ),
                                            )
                                            txl.assign(
                                                cooperative_left,
                                                cooperative_left
                                                & ~(
                                                    txl.uint32(1) << (cooperative_bit & txl.uint32(31))
                                                ),
                                            )
                                        cooperative_row = row0 + (lane % 8) * 4
                                        cooperative_x = quad * 32 + cooperative_channel

                                        def cooperative_ptr(base, token_row):
                                            return TT[base + (token_row >> 4)].ptr_to(
                                                4 * (token_row & 15) + quad, 2 * cooperative_channel
                                            )

                                        with txl.if_(cooperative_valid), txl.then_():
                                            cooperative_qe = txl.alloc_local([4], "float32")
                                            cooperative_kp = txl.alloc_local([4], "float32")
                                            cooperative_kf = txl.alloc_local([4], "float32")
                                            cooperative_decay = txl.alloc_local([4], "float32")
                                            for e in range(4):
                                                txl.assign(cooperative_qe[e], txl.float32(0.0))
                                                txl.assign(cooperative_kp[e], txl.float32(0.0))
                                                txl.assign(cooperative_kf[e], txl.float32(0.0))
                                                txl.assign(cooperative_decay[e], txl.float32(1.0))
                                            cooperative_j = txl.local_scalar(
                                                "int32",
                                                init=txl.min(cooperative_row + txl.int32(4 - 1), last),
                                            )
                                            with txl.while_(
                                                (cooperative_j >= txl.int32(0))
                                                & (cooperative_decay[0] != txl.float32(0.0))
                                                & (cooperative_j >= cooperative_row)
                                            ):
                                                cooperative_alpha = txl.local_scalar("float32")
                                                cooperative_word = txl.local_scalar("uint32")
                                                txl.ptx.ld.shared.f32(
                                                    cooperative_alpha,
                                                    cooperative_ptr(12, cooperative_j),
                                                )
                                                txl.ptx.ld.shared.b32(
                                                    cooperative_word, cooperative_ptr(16, cooperative_j)
                                                )
                                                for e in range(4):
                                                    cooperative_aq = _load_bf16_f32(
                                                        TT[T5].ptr_to(
                                                            cooperative_row + e, cooperative_j
                                                        ),
                                                        shared=True,
                                                    )
                                                    cooperative_ak = _load_bf16_f32(
                                                        TT[T5 + 1].ptr_to(
                                                            cooperative_row + e, cooperative_j
                                                        ),
                                                        shared=True,
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        cooperative_qe[e],
                                                        hi(cooperative_word) * cooperative_decay[e],
                                                        txl.Select(
                                                            cooperative_j == cooperative_row + e,
                                                            txl.float32(0.0),
                                                            cooperative_aq,
                                                        ),
                                                        cooperative_qe[e],
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        cooperative_kp[e],
                                                        hi(cooperative_word) * cooperative_decay[e],
                                                        cooperative_ak,
                                                        cooperative_kp[e],
                                                    )
                                                    txl.assign(
                                                        cooperative_decay[e],
                                                        cooperative_decay[e]
                                                        * txl.Select(
                                                            cooperative_j <= cooperative_row + e,
                                                            cooperative_alpha,
                                                            txl.float32(1.0),
                                                        ),
                                                    )
                                                txl.assign(cooperative_j, cooperative_j - txl.int32(1))
                                            with txl.while_(
                                                (cooperative_j >= txl.int32(0))
                                                & (cooperative_decay[0] != txl.float32(0.0))
                                            ):
                                                cooperative_alpha = txl.local_scalar("float32")
                                                cooperative_word = txl.local_scalar("uint32")
                                                txl.ptx.ld.shared.f32(
                                                    cooperative_alpha,
                                                    cooperative_ptr(12, cooperative_j),
                                                )
                                                txl.ptx.ld.shared.b32(
                                                    cooperative_word, cooperative_ptr(16, cooperative_j)
                                                )
                                                for e in range(4):
                                                    cooperative_aq = _load_bf16_f32(
                                                        TT[T5].ptr_to(
                                                            cooperative_row + e, cooperative_j
                                                        ),
                                                        shared=True,
                                                    )
                                                    cooperative_ak = _load_bf16_f32(
                                                        TT[T5 + 1].ptr_to(
                                                            cooperative_row + e, cooperative_j
                                                        ),
                                                        shared=True,
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        cooperative_qe[e],
                                                        hi(cooperative_word) * cooperative_decay[e],
                                                        cooperative_aq,
                                                        cooperative_qe[e],
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        cooperative_kp[e],
                                                        hi(cooperative_word) * cooperative_decay[e],
                                                        cooperative_ak,
                                                        cooperative_kp[e],
                                                    )
                                                    txl.assign(
                                                        cooperative_decay[e],
                                                        cooperative_decay[e] * cooperative_alpha,
                                                    )
                                                txl.assign(cooperative_j, cooperative_j - txl.int32(1))
                                            for e in range(4):
                                                txl.assign(cooperative_decay[e], txl.float32(1.0))
                                            txl.assign(cooperative_j, cooperative_row)
                                            with txl.while_(
                                                (cooperative_j < rows)
                                                & (cooperative_decay[4 - 1] != txl.float32(0.0))
                                                & (cooperative_j < cooperative_row + txl.int32(4))
                                            ):
                                                cooperative_alpha = txl.local_scalar("float32")
                                                cooperative_word = txl.local_scalar("uint32")
                                                txl.ptx.ld.shared.f32(
                                                    cooperative_alpha,
                                                    cooperative_ptr(12, cooperative_j),
                                                )
                                                txl.ptx.ld.shared.b32(
                                                    cooperative_word, cooperative_ptr(16, cooperative_j)
                                                )
                                                for e in range(4):
                                                    txl.assign(
                                                        cooperative_decay[e],
                                                        cooperative_decay[e]
                                                        * txl.Select(
                                                            cooperative_j > cooperative_row + e,
                                                            cooperative_alpha,
                                                            txl.float32(1.0),
                                                        ),
                                                    )
                                                    cooperative_aq = _load_bf16_f32(
                                                        TT[T5].ptr_to(
                                                            cooperative_j, cooperative_row + e
                                                        ),
                                                        shared=True,
                                                    )
                                                    cooperative_ak = _load_bf16_f32(
                                                        TT[T5 + 1].ptr_to(
                                                            cooperative_j, cooperative_row + e
                                                        ),
                                                        shared=True,
                                                    )
                                                    cooperative_term = txl.local_scalar("float32")
                                                    txl.ptx.fma.rn.f32(
                                                        cooperative_term,
                                                        lo(cooperative_word) * scale,
                                                        txl.Select(
                                                            cooperative_j == cooperative_row + e,
                                                            txl.float32(0.0),
                                                            cooperative_aq,
                                                        ),
                                                        hi(cooperative_word)
                                                        * s_beta_row(cooperative_j)
                                                        * cooperative_ak,
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        cooperative_kf[e],
                                                        cooperative_term,
                                                        cooperative_decay[e],
                                                        cooperative_kf[e],
                                                    )
                                                txl.assign(cooperative_j, cooperative_j + txl.int32(1))
                                            with txl.while_(
                                                (cooperative_j < rows)
                                                & (cooperative_decay[4 - 1] != txl.float32(0.0))
                                            ):
                                                cooperative_alpha = txl.local_scalar("float32")
                                                cooperative_word = txl.local_scalar("uint32")
                                                txl.ptx.ld.shared.f32(
                                                    cooperative_alpha,
                                                    cooperative_ptr(12, cooperative_j),
                                                )
                                                txl.ptx.ld.shared.b32(
                                                    cooperative_word, cooperative_ptr(16, cooperative_j)
                                                )
                                                for e in range(4):
                                                    txl.assign(
                                                        cooperative_decay[e],
                                                        cooperative_decay[e] * cooperative_alpha,
                                                    )
                                                    cooperative_aq = _load_bf16_f32(
                                                        TT[T5].ptr_to(
                                                            cooperative_j, cooperative_row + e
                                                        ),
                                                        shared=True,
                                                    )
                                                    cooperative_ak = _load_bf16_f32(
                                                        TT[T5 + 1].ptr_to(
                                                            cooperative_j, cooperative_row + e
                                                        ),
                                                        shared=True,
                                                    )
                                                    cooperative_term = txl.local_scalar("float32")
                                                    txl.ptx.fma.rn.f32(
                                                        cooperative_term,
                                                        lo(cooperative_word) * scale,
                                                        cooperative_aq,
                                                        hi(cooperative_word)
                                                        * s_beta_row(cooperative_j)
                                                        * cooperative_ak,
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        cooperative_kf[e],
                                                        cooperative_term,
                                                        cooperative_decay[e],
                                                        cooperative_kf[e],
                                                    )
                                                txl.assign(cooperative_j, cooperative_j + txl.int32(1))
                                            for e in range(4):
                                                txl.ptx.st.shared.f32(
                                                    cooperative_ptr(0, cooperative_row + e),
                                                    cooperative_qe[e] * scale,
                                                )
                                                txl.ptx.st.shared.f32(
                                                    cooperative_ptr(4, cooperative_row + e),
                                                    cooperative_kp[e],
                                                )
                                                txl.ptx.st.shared.f32(
                                                    cooperative_ptr(20, cooperative_row + e),
                                                    cooperative_kf[e],
                                                )
                                with txl.else_():
                                    with txl.if_(strong), txl.then_():
                                        with txl.serial(4) as block:
                                            i0 = 8 * block
                                            ti0 = row0 + i0
                                            qe = txl.alloc_local([8], "float32")
                                            kp = txl.alloc_local([8], "float32")
                                            kf = txl.alloc_local([8], "float32")
                                            decay = txl.alloc_local([8], "float32")
                                            for e in range(8):
                                                txl.assign(qe[e], txl.float32(0.0))
                                                txl.assign(kp[e], txl.float32(0.0))
                                                txl.assign(kf[e], txl.float32(0.0))
                                                txl.assign(decay[e], txl.float32(1.0))
                                            j = txl.local_scalar(
                                                "int32", init=txl.min(ti0 + txl.int32(7), last)
                                            )
                                            # With alpha in [0, 1], the earliest row is last to
                                            # underflow in this direction. Only skip exact zeros.
                                            with txl.while_(
                                                (j >= txl.int32(0))
                                                & (decay[0] != txl.float32(0.0))
                                                & (j >= ti0)
                                            ):
                                                alpha = txl.local_scalar("float32")
                                                word = txl.local_scalar("uint32")
                                                txl.ptx.ld.shared.f32(alpha, cached_ptr(12, j))
                                                txl.ptx.ld.shared.b32(word, cached_ptr(16, j))
                                                for e in range(8):
                                                    aq = _load_bf16_f32(
                                                        TT[T5].ptr_to(ti0 + e, j), shared=True
                                                    )
                                                    ak = _load_bf16_f32(
                                                        TT[T5 + 1].ptr_to(ti0 + e, j), shared=True
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        qe[e],
                                                        hi(word) * decay[e],
                                                        txl.Select(j == ti0 + e, txl.float32(0.0), aq),
                                                        qe[e],
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        kp[e], hi(word) * decay[e], ak, kp[e]
                                                    )
                                                    txl.assign(
                                                        decay[e],
                                                        decay[e]
                                                        * txl.Select(
                                                            j <= ti0 + e, alpha, txl.float32(1.0)
                                                        ),
                                                    )
                                                txl.assign(j, j - txl.int32(1))
                                            with txl.while_(
                                                (j >= txl.int32(0)) & (decay[0] != txl.float32(0.0))
                                            ):
                                                alpha = txl.local_scalar("float32")
                                                word = txl.local_scalar("uint32")
                                                txl.ptx.ld.shared.f32(alpha, cached_ptr(12, j))
                                                txl.ptx.ld.shared.b32(word, cached_ptr(16, j))
                                                for e in range(8):
                                                    aq = _load_bf16_f32(
                                                        TT[T5].ptr_to(ti0 + e, j), shared=True
                                                    )
                                                    ak = _load_bf16_f32(
                                                        TT[T5 + 1].ptr_to(ti0 + e, j), shared=True
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        qe[e], hi(word) * decay[e], aq, qe[e]
                                                    )
                                                    txl.ptx.fma.rn.f32(
                                                        kp[e], hi(word) * decay[e], ak, kp[e]
                                                    )
                                                    txl.assign(decay[e], decay[e] * alpha)
                                                txl.assign(j, j - txl.int32(1))
                                            for e in range(8):
                                                txl.assign(decay[e], txl.float32(1.0))
                                            txl.assign(j, ti0)
                                            # In the forward direction the latest row is last.
                                            with txl.while_(
                                                (j < rows)
                                                & (decay[7] != txl.float32(0.0))
                                                & (j < ti0 + txl.int32(8))
                                            ):
                                                alpha = txl.local_scalar("float32")
                                                word = txl.local_scalar("uint32")
                                                txl.ptx.ld.shared.f32(alpha, cached_ptr(12, j))
                                                txl.ptx.ld.shared.b32(word, cached_ptr(16, j))
                                                for e in range(8):
                                                    txl.assign(
                                                        decay[e],
                                                        decay[e]
                                                        * txl.Select(
                                                            j > ti0 + e, alpha, txl.float32(1.0)
                                                        ),
                                                    )
                                                    aq = _load_bf16_f32(
                                                        TT[T5].ptr_to(j, ti0 + e), shared=True
                                                    )
                                                    ak = _load_bf16_f32(
                                                        TT[T5 + 1].ptr_to(j, ti0 + e), shared=True
                                                    )
                                                    term = txl.local_scalar("float32")
                                                    txl.ptx.fma.rn.f32(
                                                        term,
                                                        lo(word) * scale,
                                                        txl.Select(j == ti0 + e, txl.float32(0.0), aq),
                                                        hi(word) * s_beta_row(j) * ak,
                                                    )
                                                    txl.ptx.fma.rn.f32(kf[e], term, decay[e], kf[e])
                                                txl.assign(j, j + txl.int32(1))
                                            with txl.while_((j < rows) & (decay[7] != txl.float32(0.0))):
                                                alpha = txl.local_scalar("float32")
                                                word = txl.local_scalar("uint32")
                                                txl.ptx.ld.shared.f32(alpha, cached_ptr(12, j))
                                                txl.ptx.ld.shared.b32(word, cached_ptr(16, j))
                                                for e in range(8):
                                                    txl.assign(decay[e], decay[e] * alpha)
                                                    aq = _load_bf16_f32(
                                                        TT[T5].ptr_to(j, ti0 + e), shared=True
                                                    )
                                                    ak = _load_bf16_f32(
                                                        TT[T5 + 1].ptr_to(j, ti0 + e), shared=True
                                                    )
                                                    term = txl.local_scalar("float32")
                                                    txl.ptx.fma.rn.f32(
                                                        term,
                                                        lo(word) * scale,
                                                        aq,
                                                        hi(word) * s_beta_row(j) * ak,
                                                    )
                                                    txl.ptx.fma.rn.f32(kf[e], term, decay[e], kf[e])
                                                txl.assign(j, j + txl.int32(1))
                                            for e in range(8):
                                                txl.ptx.st.shared.f32(
                                                    extra_ptr(0, i0 + e), qe[e] * scale
                                                )
                                                txl.ptx.st.shared.f32(extra_ptr(4, i0 + e), kp[e])
                                                txl.ptx.st.shared.f32(extra_ptr(20, i0 + e), kf[e])
                            txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))
                            txl.ptx[FENCE_ASYNC]()
                            with txl.if_(strong), txl.then_():
                                mk.give(l_mid_free, 0, at=(0,), owns=own_mid(True) + (beta_in_piece(True),)
                                        + cells(quad, lane, 18, 20, keep=wg == txl.int32(1)))

                        with txl.if_(state_strong & txl.Not(strong)), txl.then_():
                            mk.give(l_mid_free, 0, at=(0,), owns=own_mid(True) + (beta_in_piece(True),))

                        txl.ptx[FENCE_ASYNC]()
                        txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))
                        with txl.if_(lane == txl.int32(0)), txl.then_():
                            mk.give(l_intra_free, 0, at=(0,), arrival_count=32,
                                    owns=tt(ST_G, ST_G + 2, R, keep=strong_mask != txl.uint32(0)))
                        dgk_k2 = txl.local_scalar(
                            "uint64", init=txl.cuda.make_float2(txl.float32(0.0), txl.float32(0.0))
                        )

                        def q_loads(b, base):
                            ld8(acc, S4 + wg * 32 + 8 * b, base)

                        def k_loads(b, base):
                            ld4(acc, S5 + wg * 32 + 4 * b, base + 0)
                            ld4(acc, S6 + wg * 32 + 4 * b, base + 4)
                            ld4(acc, S3 + wg * 32 + 4 * b, base + 8)

                        def add_diagonal(dst, i, inputs):
                            with txl.if_(diagonal_needed), txl.then_():
                                diagonal = txl.alloc_local([2], "float32")
                                txl.ptx["ld.shared.v2.f32"](
                                    diagonal[0], diagonal[1], s_beta1.ptr_to([0, row0 + i])
                                )
                                txl.ptx["fma.rn.f32x2"](
                                    dst,
                                    txl.cuda.make_float2(lo(inputs), hi(inputs)),
                                    txl.cuda.make_float2(diagonal[0], diagonal[1]),
                                    dst,
                                )

                        def epilogue(stable, part, pairs):
                            """The epilogue around the dkt_done wait, which both branches share (part 0 before it,
                            part 1 after): one wait site, so the instance's warps of either branch take one handoff."""
                            pair0, pair1, pair2, pair3, pair4, pair5 = pairs
                            if part == 0:
                                q_loads(0, 0)
                                txl.ptx[WAIT_LD]()
                                for b in range(4):
                                    ab = 8 * (b % 2)
                                    if b < 3:
                                        q_loads(b + 1, 8 * ((b + 1) % 2))
                                    for p in range(4):
                                        i = 8 * b + 2 * p

                                        txl.ptx.rcp.approx.ftz.f32(
                                            enA[i >> 1],
                                            txl.Select(
                                                strong, txl.float32(1.0), txl.cuda.float2_x(egcw[i >> 1])
                                            ),
                                        )
                                        txl.ptx.rcp.approx.ftz.f32(
                                            enB[i >> 1],
                                            txl.Select(
                                                strong, txl.float32(1.0), txl.cuda.float2_y(egcw[i >> 1])
                                            ),
                                        )
                                        txl.assign(
                                            enA[i >> 1], txl.Select(strong, txl.float32(0.0), enA[i >> 1])
                                        )
                                        txl.assign(
                                            enB[i >> 1], txl.Select(strong, txl.float32(0.0), enB[i >> 1])
                                        )
                                        txl.ptx["mul.rn.f32x2"](
                                            pair1,
                                            txl.cuda.make_float2(
                                                txl.cuda.float2_x(egcw[i >> 1]),
                                                txl.cuda.float2_y(egcw[i >> 1]),
                                            ),
                                            txl.cuda.make_float2(scale, scale),
                                        )
                                        txl.ptx["mul.rn.f32x2"](
                                            pair0,
                                            txl.cuda.make_float2(acc[ab + 2 * p], acc[ab + 2 * p + 1]),
                                            pair1,
                                        )
                                        if stable:
                                            with txl.if_(strong), txl.then_():
                                                txl.ptx.ld.shared.f32(t0, extra_ptr(0, i))
                                                txl.ptx.ld.shared.f32(t1, extra_ptr(0, i + 1))
                                                txl.ptx["add.rn.f32x2"](
                                                    pair0, pair0, txl.cuda.make_float2(t0, t1)
                                                )
                                        txl.ptx["mul.rn.f32x2"](
                                            pair1,
                                            txl.cuda.make_float2(lo(qc[i >> 1]), hi(qc[i >> 1])),
                                            pair0,
                                        )
                                        txl.assign(dgv[i], txl.cuda.float2_x(pair1))
                                        txl.assign(dgv[i + 1], txl.cuda.float2_y(pair1))
                                        add_diagonal(pair0, i, kc[i >> 1])
                                        txl.ptx["st.global.L1::no_allocate.f32"](
                                            dq.ptr_to([x_base + txl.int64(i * HK)]),
                                            txl.cuda.float2_x(pair0),
                                        )
                                        txl.ptx["st.global.L1::no_allocate.f32"](
                                            dq.ptr_to([x_base + txl.int64((i + 1) * HK)]),
                                            txl.cuda.float2_y(pair0),
                                        )
                                    if b < 3:
                                        txl.ptx[WAIT_LD]()
                            else:

                                dbx = 2 * wg
                                k_loads(0, 0)
                                txl.ptx[WAIT_LD]()
                                for b in range(8):
                                    ab = 12 * (b % 2)
                                    if b < 7:
                                        k_loads(b + 1, 12 * ((b + 1) % 2))
                                    for p in range(2):
                                        i = 4 * b + 2 * p
                                        if stable:
                                            txl.assign(
                                                pair0,
                                                txl.cuda.make_float2(
                                                    txl.Select(strong, txl.float32(0.0), enA[i >> 1]),
                                                    txl.Select(strong, txl.float32(0.0), enB[i >> 1]),
                                                ),
                                            )
                                        else:
                                            txl.assign(
                                                pair0, txl.cuda.make_float2(enA[i >> 1], enB[i >> 1])
                                            )
                                        txl.assign(
                                            pair1, txl.cuda.make_float2(lo(kc[i >> 1]), hi(kc[i >> 1]))
                                        )
                                        state_decay(t0, i, txl.cuda.float2_x(egcw[i >> 1]))
                                        state_decay(t1, i + 1, txl.cuda.float2_y(egcw[i >> 1]))
                                        state_pair = txl.local_scalar("uint64")
                                        txl.ptx["mul.rn.f32x2"](
                                            state_pair,
                                            txl.cuda.make_float2(acc[ab + 2 * p], acc[ab + 2 * p + 1]),
                                            txl.cuda.make_float2(t0, t1),
                                        )
                                        txl.ptx["fma.rn.f32x2"](
                                            pair2,
                                            txl.cuda.make_float2(
                                                acc[ab + 8 + 2 * p], acc[ab + 8 + 2 * p + 1]
                                            ),
                                            pair0,
                                            state_pair,
                                        )
                                        txl.ptx["mul.rn.f32x2"](
                                            pair3,
                                            txl.cuda.make_float2(
                                                acc[ab + 4 + 2 * p], acc[ab + 4 + 2 * p + 1]
                                            ),
                                            txl.cuda.make_float2(
                                                txl.cuda.float2_x(egcw[i >> 1]),
                                                txl.cuda.float2_y(egcw[i >> 1]),
                                            ),
                                        )
                                        if stable:
                                            with txl.if_(strong), txl.then_():
                                                txl.ptx.ld.shared.f32(t0, extra_ptr(20, i))
                                                txl.ptx.ld.shared.f32(t1, extra_ptr(20, i + 1))
                                                txl.ptx["add.rn.f32x2"](
                                                    pair2, pair2, txl.cuda.make_float2(t0, t1)
                                                )
                                                txl.ptx.ld.shared.f32(t0, extra_ptr(4, i))
                                                txl.ptx.ld.shared.f32(t1, extra_ptr(4, i + 1))
                                                txl.ptx["add.rn.f32x2"](
                                                    pair3, pair3, txl.cuda.make_float2(t0, t1)
                                                )
                                        txl.ptx["mul.rn.f32x2"](pair4, pair1, pair3)
                                        txl.ptx.st.shared.f32(
                                            TT[dbx + (i >> 4)].ptr_to(4 * (i & 15) + quad, 2 * lane),
                                            txl.cuda.float2_x(pair4),
                                        )
                                        txl.ptx.st.shared.f32(
                                            TT[dbx + ((i + 1) >> 4)].ptr_to(
                                                4 * ((i + 1) & 15) + quad, 2 * lane
                                            ),
                                            txl.cuda.float2_y(pair4),
                                        )
                                        txl.ptx["mul.rn.f32x2"](pair5, pair1, state_pair)
                                        txl.ptx["add.rn.f32x2"](dgk_k2, dgk_k2, pair5)
                                        beta_pair = txl.cuda.make_float2(
                                            s_beta_row(row0 + i), s_beta_row(row0 + i + 1)
                                        )
                                        txl.ptx["fma.rn.f32x2"](pair5, pair3, beta_pair, pair2)
                                        txl.ptx["fma.rn.f32x2"](
                                            pair3,
                                            pair2,
                                            txl.cuda.make_float2(txl.float32(-2.0), txl.float32(-2.0)),
                                            pair5,
                                        )
                                        add_diagonal(pair5, i, qc[i >> 1])
                                        txl.ptx["st.global.L1::no_allocate.f32"](
                                            dk.ptr_to([x_base + txl.int64(i * HK)]),
                                            txl.cuda.float2_x(pair5),
                                        )
                                        txl.ptx["st.global.L1::no_allocate.f32"](
                                            dk.ptr_to([x_base + txl.int64((i + 1) * HK)]),
                                            txl.cuda.float2_y(pair5),
                                        )
                                        txl.ptx["fma.rn.f32x2"](
                                            pair5, pair1, pair3, txl.cuda.make_float2(dgv[i], dgv[i + 1])
                                        )
                                        txl.assign(dgv[i], txl.cuda.float2_x(pair5))
                                        txl.assign(dgv[i + 1], txl.cuda.float2_y(pair5))
                                    if b < 7:
                                        txl.ptx[WAIT_LD]()

                        pairs = [txl.local_scalar("uint64") for _ in range(6)]
                        for part in range(2):
                            if part == 1:
                                twait("dkt_done", (tmem(S3, S3 + 64), tmem(S6, S6 + 64)) + own(T1, txl.Not(strong)))
                            with txl.if_(strong_mask != txl.uint32(0)):
                                with txl.then_():
                                    epilogue(True, part, pairs)
                                with txl.else_():
                                    epilogue(False, part, pairs)
                        dbx = 2 * wg
                        txl.assign(dgk_k, txl.cuda.float2_x(dgk_k2) + txl.cuda.float2_y(dgk_k2))
                        bar_wg()
                        dsum = txl.local_scalar("float32", init=dsum_v)
                        for u in range(8):
                            txl.ptx["ld.shared.v4.f32"](
                                t4[0], t4[1], t4[2], t4[3], TT[dbx + (quad >> 1)].ptr_to(srow, 8 * u)
                            )
                            txl.assign(dsum, dsum + ((t4[0] + t4[1]) + (t4[2] + t4[3])))
                        txl.ptx[FENCE_ASYNC]()
                        # Repair: the epilogue's tcgen05.ld of S3-S6 (waited) is ordered before this arrive,
                        # after which the MMA rewrites the columns, only by this fence (PTX 9.3 §9.7.17.6.4.4).
                        txl.ptx[TC_FENCE_BEFORE]()
                        mk.give(l_h_free, 0, at=(0,),
                                owns=(tt(S_H, S_H + 4, keep=txl.Not(rs_dn)), tmem(S3, 512), W(s_beta1[0, 0:CHUNK]),
                                      tt(T1, T3), W(s_beta[0:CHUNK])) + own(S_H, strong & rs_dn))
                        for s in (1, 2):
                            r = txl.local_scalar("uint32")
                            txl.ptx.shfl_sync.bfly.b32(
                                r,
                                txl.reinterpret(dsum, ty="uint32"),
                                txl.uint32(s),
                                txl.uint32(0x1F),
                                txl.uint32(0xFFFFFFFF),
                            )
                            txl.assign(dsum, dsum + txl.reinterpret(r, ty="float32"))
                        with txl.if_(tq == txl.int32(0)), txl.then_():
                            txl.ptx["st.global.L1::no_allocate.f32"](
                                db.ptr_to(
                                    [(tok0 + txl.cast(row0 + ti, "int64")) * txl.int64(H) + head64]
                                ),
                                dsum,
                            )

                        phase("cumsum")

                        for i in range(30, -1, -1):
                            txl.assign(dgv[i], dgv[i] + dgv[i + 1])
                        txl.ptx.st.shared.f32(
                            txl.address_of(s_dgk[wg, x]),
                            dgk + dgk_k + txl.Select(wg == txl.int32(0), txl.float32(0.0), dgv[0]),
                        )
                        # A strong channel's T3/DV output cells go to the next cycle with the partials.
                        mk.give(l_dg0, 0, at=(0,), owns=(W(s_dgk[0:2, 0:128]),) + own(T3, strong))
                    with mk.task("p2_gate_gradient", cyc):
                        mk.take(l_dg0, 0, at=(0, cyc & txl.int32(1)), owns=(W(s_dgk[0:2, 0:128]),) + own(T3, strong))
                        mk.take(launcher, cyc, owns=rows_of(dg_v))
                        txl.ptx.ld.shared.f32(t0, txl.address_of(s_dgk[txl.int32(1) - wg, x]))
                        txl.assign(t1, t0 + dgk + dgk_k)
                        for i in range(32):
                            txl.assign(dgv[i], dgv[i] + t1)
                        for i in range(32):
                            txl.ptx["st.global.L1::no_allocate.f32"](
                                dg.ptr_to([x_base + txl.int64(i * HK)]), dgv[i]
                            )
                        with txl.if_((i2 < n_p2 - txl.int32(1)) | (rn < nch - txl.int32(1))), txl.then_():
                            mk.give(l_bar1, 0, at=(1,), owns=(W(s_dgk[0:2, 0:128]),) + own(T3, strong))
                        phase_end()
                        txl.assign(cyc, cyc + txl.int32(1))

                phase("dh0")
                with mk.task("p2_final_state", i2):
                    mk.take(LTC["chunk_done"], 0, at=(0, (cyc & txl.int32(1)) ^ txl.int32(1)),
                            owns=tmem(TM_DH, TM_DH + 128))
                    mk.take(launcher, i2, owns=W(dh0_v[work]))
                    txl.ptx[TC_FENCE_AFTER]()
                    ld32(acc, TM_DH + wg * 64)
                    ld32(acc, TM_DH + wg * 64 + 32, 32)
                    txl.ptx[WAIT_LD]()
                    # Repair: the last tcgen05.ld before the CTA barrier and the deallocation (PTX 9.3
                    # §9.7.17.6.4.4: wait, then fence::before_thread_sync, then the synchronization).
                    txl.ptx[TC_FENCE_BEFORE]()
                    obase = (
                        (txl.cast(seq, "int64") * txl.int64(H) + head64) * txl.int64(D) + x64
                    ) * txl.int64(D) + txl.cast(wg * 64, "int64")
                    for m in range(8):
                        txl.ptx["st.global.L1::no_allocate.v8.f32"](
                            dh0.ptr_to([obase + txl.int64(8 * m)]), *(acc[8 * m + i] for i in range(8))
                        )
                    mk.give(launcher, i2, owns=dh_fragment())
                    phase_end()

        with auxg:
            with mma:
                p1_mma()
                with mk.task("phase_join_mma", 0):
                    mma_last = (tmem(TM_W, TM_W + 64), tmem(TM_U, TM_U + 64))
                    mk.take(launcher, 0, owns=mma_last)
                    mk.give(l_phase, 0, at=PHASE, owns=mma_last)
                # The join's take in a Task of its own (the rendezvous's give and take in different occurrences).
                with mk.task("phase_join_mma_take", 0):
                    mma_first = (tmem(S1, TM_KT + 64), tt(T1, T3), W(s_beta1[0, 0:CHUNK]))
                    mk.take(l_phase, 0, at=PHASE, owns=mma_first)
                    mk.give(launcher, 0, owns=mma_first)
                tm = tmem_preamble()
                cyc = txl.local_scalar("int32", init=txl.int32(0))

                def mwait(nm, owns):
                    mk.take(LMB[nm], 0, at=(0, cyc & txl.int32(1)), owns=owns)
                    txl.ptx[TC_FENCE_AFTER]()

                mphase, mphase_end = make_phaser()

                bd = txl.alloc_local([1], "uint64")
                zq = txl.alloc_local([1], "int32")
                op_T1k = Op(bd, T1, 128, 64, "k")
                op_T1mn = Op(bd, T1, 128, 128, "mn")
                op_T2k = Op(bd, T2, 128, 64, "k")
                op_T2mn = Op(bd, T2, 128, 128, "mn")
                op_T3k = Op(bd, T3, 128, 64, "k")
                op_residual_k = Op(bd, T6, 128, 64, "k")
                op_residual_q = Op(bd, S_H, 128, 64, "k")
                op_residual_inverse = Op(bd, S_H + 2, 128, 64, "k")
                op_T3mn = Op(bd, T3, 128, 128, "mn")
                op_T5k = Op(bd, T5, 128, 64, "k")
                op_ZTk = Op(bd, ZT, 128, 64, "k")
                op_ZTmn = Op(bd, ZT, 128, 128, "mn")
                op_dAqk_k = Op(bd, T5, 64, 64, "k")
                op_dAkk_k = Op(bd, T5 + 1, 64, 64, "k")
                op_T6mn = Op(bd, T6, 128, 128, "mn")
                op_dAqk_mn = Op(bd, T5, 64, 64, "mn")
                op_dAm_k = Op(bd, DAM, 64, 64, "k")
                op_X_mn = Op(bd, T6, 64, 64, "mn")
                op_dAkk_mn = Op(bd, T5 + 1, 64, 64, "mn")
                op_DHBk = Op(bd, DHB, 128, 128, "k")
                op_DHBmn = Op(bd, DHB, 128, 128, "mn")
                op_DV2k = Op(bd, DV2, 128, 64, "k")
                op_DV2mn = Op(bd, DV2, 128, 128, "mn")
                op_DVBk = Op(bd, DVB, 128, 64, "k")
                op_DVBmn = Op(bd, DVB, 128, 128, "mn")
                op_do_k128 = Op(bd, S_DO, 64, 128, "k")
                op_do_mn64 = Op(bd, S_DO, 64, 64, "mn")
                op_h_k = Op(bd, S_H, 128, 128, "k")
                op_h_mn = Op(bd, S_H, 128, 128, "mn")
                op_aqk_mn = Op(bd, S_AQK, 64, 64, "mn")
                op_akk_k = Op(bd, S_AKK, 64, 64, "k")
                op_akk_mn = Op(bd, S_AKK, 64, 64, "mn")
                ID_128x64 = idesc(128, 64)
                ID_128x64_TATB_NB = idesc(128, 64, ta=1, tb=1, nb=1)
                ID_128x64_TATB = idesc(128, 64, ta=1, tb=1)
                ID_128x64_TB = idesc(128, 64, tb=1)
                ID_128x64_TB_NA = idesc(128, 64, tb=1, na=1)
                ID_128x128_TB = idesc(128, 128, tb=1)
                ID_128x128_NB = idesc(128, 128, nb=1)
                ID_128x128 = idesc(128, 128)
                ID_64x64_TB = idesc(64, 64, tb=1)
                ID_64x64_TATB = idesc(64, 64, ta=1, tb=1)
                ID_64x64 = idesc(64, 64)

                op_egT = Op(bd, ST_G, 64, 64, "mn")
                op_vT = Op(bd, ST_V, 64, 64, "mn")
                op_qT = Op(bd, ST_Q, 64, 64, "mn")
                op_kT = Op(bd, ST_K, 64, 64, "mn")
                ID_T = idesc(128, 16, ta=1)
                bdI = txl.alloc_local([1], "uint64")
                txl.cuda.tcgen05.encode_matrix_descriptor(
                    txl.address_of(bdI[0]), s_ident.ptr_to([0]), ldo=8, sdo=16, swizzle=0
                )

                with txl.serial(n_p2) as i2:
                    work = txl.local_scalar("int32", init=p2_chain(i2))
                    seq, head, bos, seq_len, nch = work_coords(work)
                    with txl.serial(nch) as rn:
                        par = cyc & txl.int32(1)
                        txl.ptx.ld.volatile.shared.s32(zq[0], txl.address_of(s_tmem[1]))
                        txl.cuda.tcgen05.encode_matrix_descriptor(
                            txl.address_of(bd[0]),
                            TT[zq[0]].ptr_to(0, 0),
                            ldo=Op.LBO_BASE,
                            sdo=SBO_UNITS,
                            swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM.value,
                        )
                        akk_u = txl.local_scalar(
                            "uint64", init=txl.cast(par, "uint64") * txl.uint64(UNITS_PER_STAGE)
                        )
                        mphase("mw-xT")
                        mfirst = cyc == txl.int32(0)
                        rs_dn = range_safe & diagonal_needed

                        def m_strong(ch, safe=range_safe):
                            """Channel ch's (state) strong predicate in this chunk, as the compute warps evaluate it."""
                            return needs_stable(g_last(bos, nch - txl.int32(1) - rn, head, ch), safe)

                        # The state-strong channels' T2 rows, which the compute warps zero between dv2 and dv2T.
                        t2_rows = lambda: (mk.permission.each(D, lambda ch: W(TT.buf[
                            T2 + (ch >> 6), ch & 63 : keep_hi(m_strong(ch, None), ch & 63, (ch & 63) + 1), :])),)
                        with mk.task("p2_mma", cyc):
                            mk.take(l_in_full, 0, at=(0, par), owns=tt(ST_Q, ST_V + 2))
                            mk.take(l_eg_full, 0, at=(0, par), owns=tt(ST_G, ST_G + 2))

                            mlater = txl.Not(mfirst)
                            mk.take(l_h_free, 0, at=(0, par ^ txl.int32(1)),
                                    owns=(tmem(S3, 512, keep=mlater), W(s_beta1[0, 0 : keep_hi(mlater, 0, CHUNK)]),
                                          tt(T1, T3, keep=mlater), W(s_beta[0 : keep_hi(mlater, 0, CHUNK)])))
                            mk.take(launcher, cyc, owns=(tmem(S1, S2 + 64), tmem(S3, 512, keep=mfirst),
                                                         W(s_beta1[0, 0 : keep_hi(mfirst, 0, CHUNK)]),
                                                         tt(T1, T3, keep=mfirst), W(s_beta[0 : keep_hi(mfirst, 0, CHUNK)]),
                                                         R(s_ident[0:256])))
                            txl.ptx[TC_FENCE_AFTER]()
                            mphase("m-xT")
                            with txl.if_(elected()), txl.then_():
                                for src, dst in ((op_egT, S1), (op_vT, S2), (op_qT, S3), (op_kT, S4)):
                                    for j in range(4):
                                        txl.ptx[MMA_SS](
                                            txl.cast(tm[0] + dst + 16 * j, "uint32"),
                                            src.desc(j),
                                            bdI[0],
                                            txl.uint32(ID_T),
                                            txl.uint32(0),
                                            txl.uint32(0),
                                            txl.uint32(0),
                                            txl.uint32(0),
                                            txl.ptx.pred(0),
                                        )
                                mk.give(LTC["xT_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tt(ST_G, ST_G + 2), tt(ST_Q, ST_V + 2), tmem(S1, S4 + 64), tt(T1, T3),
                                              W(s_beta[0:CHUNK]), W(s_beta1[0, 0:CHUNK])))
                            mphase("mw-early")
                            mwait("t_early", (tt(T1, T3 + 2), tmem(S1, S4 + 64)))
                            mk.take(l_akk_full, par, at=(par, (cyc >> 1) & txl.int32(1)), owns=tt(S_AKK + par, S_AKK + par + 1))
                            mk.take(l_h_full, 0, at=(0, par), owns=tt(S_H, S_H + 4, R))
                            txl.ptx[TC_FENCE_AFTER]()
                            mphase("m-Z")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S2, op_h_mn, op_T3mn, ID_128x64_TATB_NB, True)
                                mk.give(LTC["Z_done"], 0, at=(0,), completion="tcgen05", owns=tmem(S2, S2 + 64))
                            mphase("mw-aqk")
                            mk.take(l_aqk_masked, 0, at=(0, par), owns=tt(S_AQK, S_AQK + 1))
                            mk.take(l_do_full, 0, at=(0, par), owns=tt(S_DO, S_DO + 2))
                            txl.ptx[TC_FENCE_AFTER]()
                            mphase("m-dvp")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S3, op_do_mn64, op_aqk_mn, ID_128x64_TATB, False)
                                mk.give(l_aqk_empty, 0, at=(0,), completion="tcgen05", owns=tt(S_AQK, S_AQK + 1))
                            mphase("mw-dhb")
                            mwait("dhb_ready", (tt(DHB, DHB + 4), tmem(TM_DH, TM_DH + 128)))
                            mphase("m-dv2")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S3, op_DHBmn, op_T2mn, ID_128x64_TATB, True)
                                mk.give(LTC["dv2_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S3, S3 + 64),) + t2_rows())
                            mphase("mw-zT")
                            mwait("zT_ready", (tt(ZT, ZT + 2), tmem(S2, S2 + 64)))
                            mphase("m-Vn")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S2, op_ZTk, op_akk_k, ID_128x64, False, b_units=akk_u)
                                mk.give(LTC["Vn_done"], 0, at=(0,), completion="tcgen05", owns=tmem(S2, S2 + 64))
                            mphase("mw-dv2T")
                            mwait("dv2T_ready", (tt(DV2, DV2 + 2), tmem(S3, S3 + 64)) + t2_rows())
                            mphase("m-dAs")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S4, op_DV2mn, op_ZTmn, ID_64x64_TATB, False)
                                mk.give(LTC["dAs_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S4, S4 + 64), tt(ZT, ZT + 2)))
                                mma_chain(
                                    tm, S3, op_DV2k, op_akk_mn, ID_128x64_TB, False, b_units=akk_u
                                )
                                mk.give(LTC["dvb_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S3, S3 + 64), tt(DVB, DVB + 2)))
                            mphase("mw-vnT")
                            mwait("vnT_ready", (tt(T6, T6 + 2), tmem(S2, S2 + 64)))
                            mphase("m-dAqk")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S1, op_do_k128, op_T6mn, ID_64x64_TB, False)
                                mk.give(LTC["dAqk_done"], 0, at=(0,), completion="tcgen05", owns=tmem(S1, S1 + 64))
                                mma_chain(tm, S5, op_DHBk, op_T6mn, ID_128x64_TB, False)
                                mk.give(LTC["dk_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S5, S5 + 64), tt(DHB, DHB + 4), tt(T6, T6 + 2)))
                            mphase("mw-dAm")
                            mwait("dAm_ready", (tt(DAM, DAM + 1), tmem(S4, S4 + 64)))
                            mwait("dAqk_tile_ready", (tt(T5, T5 + 1), tmem(S1, S1 + 64)))
                            mphase("m-X")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S1, op_dAm_k, op_akk_k, ID_64x64, False, b_units=akk_u)
                                mk.give(LTC["X_done"], 0, at=(0,), completion="tcgen05", owns=tmem(S1, S1 + 64))

                                mma_chain(tm, S4, op_h_k, op_do_k128, ID_128x64, False)
                                with txl.if_(txl.Not(range_safe & diagonal_needed)), txl.then_():
                                    mma_chain(tm, S4, op_T2k, op_dAqk_k, ID_128x64, True)
                                with txl.if_(txl.Not(range_safe & diagonal_needed)), txl.then_():
                                    mk.give(LTC["dq2_done"], 0, at=(0,), completion="tcgen05", owns=tmem(S4, S4 + 64))
                                mma_chain(tm, TM_DH, op_T1k, op_do_mn64, ID_128x128_TB, True)
                                # dO of a strong channel holds its cache words until the readers return it (mid_free).
                                mk.give(l_do_empty, 0, at=(0,), completion="tcgen05",
                                        owns=all_cells(S_DO, S_DO + 2, lambda ch: txl.Not(m_strong(ch))))
                            mphase("mw-dvepi")
                            mwait("dv_epi_done", (tt(DVB, DVB + 2), tmem(S3, S3 + 64)))
                            mphase("m-dwb")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S6, op_h_k, op_DVBmn, ID_128x64_TB_NA, False)
                            mphase("mw-X")
                            mwait("X_ready", (tt(T6, T6 + 2), tmem(S1, S1 + 64)))
                            mphase("m-Y")
                            with txl.if_(elected()), txl.then_():
                                # Finish the state use of the original T3 before
                                # Y_done lets CG rebuild it for intra derivatives.
                                mma_chain(tm, TM_DH, op_T3k, op_DVBk, ID_128x128_NB, True)
                                mma_chain(
                                    tm, S2, op_akk_mn, op_X_mn, ID_64x64_TATB, False, a_units=akk_u
                                )
                                # The MMA's last read of the H stage is before here.
                                mk.give(LTC["Y_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S2, S2 + 64), tt(T5 + 1, T5 + 2), tt(S_H, S_H + 4, R),
                                              tt(T1, T3 + 2, keep=rs_dn), tmem(S4, S4 + 64, keep=rs_dn),
                                              tmem(S6, S6 + 64, keep=rs_dn), tt(T6, T6 + 2, keep=rs_dn)))
                                mk.give(l_akk_empty, par, at=(par,), completion="tcgen05",
                                        owns=tt(S_AKK + par, S_AKK + par + 1))
                            mphase("mw-intra")
                            mwait("intra_ready", (tt(T5 + 1, T5 + 2), tmem(S2, S2 + 64), tt(T1, T3 + 2, keep=rs_dn),
                                                  tmem(S4, S4 + 64, keep=rs_dn), tmem(S6, S6 + 64, keep=rs_dn),
                                                  tt(T6, T6 + 2, keep=rs_dn), tt(S_H, S_H + 4, keep=rs_dn)))
                            mphase("m-dk2")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S6, op_T2k, op_dAkk_k, ID_128x64, True)
                            mphase("m-dkt")
                            with txl.if_(elected()), txl.then_():
                                mma_chain(tm, S3, op_T1k, op_dAqk_mn, ID_128x64_TB, False)
                                mma_chain(tm, S3, op_T3k, op_dAkk_mn, ID_128x64_TB, True)
                                with txl.if_(range_safe & diagonal_needed), txl.then_():
                                    mma_chain(tm, S3, op_residual_k, op_dAkk_mn, ID_128x64_TB, True)
                                    mma_chain(tm, S3, op_residual_q, op_dAqk_mn, ID_128x64_TB, True)
                                with txl.if_(range_safe & diagonal_needed), txl.then_():
                                    mma_chain(tm, S4, op_T2k, op_dAqk_k, ID_128x64, True)
                                    mma_chain(tm, S4, op_residual_inverse, op_dAqk_k, ID_128x64, True)
                                    mma_chain(tm, S6, op_residual_inverse, op_dAkk_k, ID_128x64, True)
                                    mk.give(LTC["dq2_done"], 0, at=(0,), completion="tcgen05", owns=tmem(S4, S4 + 64))
                                # T1/T2: a strong channel's cells go to its stable path with chunk_done.
                                mk.give(LTC["dkt_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tmem(S3, S3 + 64), tmem(S6, S6 + 64))
                                        + all_cells(T1, T3, lambda ch: txl.Not(m_strong(ch))))

                                mk.give(LTC["chunk_done"], 0, at=(0,), completion="tcgen05",
                                        owns=(tt(ST_G, ST_G + 2), tt(T3, DVB + 2), tt(T6, T6 + 2),
                                              tmem(TM_DH, TM_DH + 128), tt(S_H, S_H + 4, keep=rs_dn))
                                        + all_cells(T1, T3, m_strong) + all_cells(S_DO, S_DO + 2, m_strong))
                            mk.give(launcher, cyc, owns=tmem(S1, S2 + 64))
                            mphase_end()
                            txl.assign(cyc, cyc + txl.int32(1))

            with loader:
                with txl.if_(elected()), txl.then_():
                    for m in (
                        q_map,
                        k_map,
                        v_map,
                        g_map,
                        eg_map,
                        beta_map,
                        do_map,
                        aqk_map,
                        akk_map,
                        h_map,
                    ):
                        txl.ptx.prefetch.tensormap(txl.address_of(m))
                p1_loader()
                # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                # belong to different Tile occurrences).
                with mk.task("phase_join_loader_arrive", 0):
                    mk.give(l_phase, 0, at=PHASE, owns=())
                with mk.task("phase_join_loader", 0):
                    loader_first = (tt(ST_G, ST_G + 2), tt(ST_Q, P1_G + 4), tt(P1_G + 4, P1_G + 8, keep=p1_two), tt(P1_KG, S_AKK + 2))
                    mk.take(l_phase, 0, at=PHASE, owns=loader_first)
                    mk.give(launcher, 0, owns=loader_first)
                cyc = txl.local_scalar("int32", init=txl.int32(0))
                lphase, lphase_end = make_phaser()
                with txl.serial(n_p2) as i2:
                    work = txl.local_scalar("int32", init=p2_chain(i2))
                    seq, head, bos, seq_len, nch = work_coords(work)
                    bos32 = txl.local_scalar("int32", init=txl.cast(bos, "int32"))
                    cb = chunk_base(seq)
                    head8 = txl.local_scalar("int32", init=head >> txl.int32(3))

                    lphase("lw-flag")
                    chain_inputs = (R(hsnap_v[cb : cb + nch, head]), R(eg_v[bos : bos + txl.cast(seq_len, "int64"), head, :]))
                    with mk.task("p2_chain_ready", i2):
                        with txl.if_(elected()), txl.then_():
                            # The epoch flag is a declared synchronization word.
                            mk.take(l_ready, work, at=(work, epoch), owns=chain_inputs)
                            # The acquired chain inputs go on through the launch to this lane's cycle tasks (its
                            # proxy fence below still follows the acquire in program order).
                            mk.give(launcher, i2, owns=chain_inputs)
                        txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))
                        txl.ptx["fence.proxy.async.global"]()
                    lphase_end()
                    with txl.serial(nch) as rn:
                        n = nch - txl.int32(1) - rn
                        par = cyc & txl.int32(1)
                        npar = par ^ txl.int32(1)
                        tok0 = bos32 + n * txl.int32(CHUNK)
                        hidx = (cb + n) * txl.int32(H) + head

                        lphase("lw-mid")
                        lfirst = cyc == txl.int32(0)
                        llater = txl.Not(lfirst)
                        in_stage = (tt(ST_Q, ST_V + 2), W(s_beta_in[0 : keep_hi(True, 0, CHUNK), 0:8]))
                        rows_in = lambda view, hd: R(view[tok0 : tok0 + CHUNK, hd, :])
                        rs_dn = range_safe & diagonal_needed

                        def p_strong(ch):
                            """Channel ch's strong predicate in the previous cycle's chunk (whose stages come back)."""
                            return needs_stable(g_last_prev(bos, n, head, rn, i2, ch), range_safe)

                        any_strong = p_strong(0)
                        for ch in range(1, D):
                            any_strong = any_strong | p_strong(ch)
                        with mk.task("p2_load", cyc):
                            # A strong channel's dO cells come back after its cache readers, with the input stages.
                            mk.take(l_mid_free, 0, at=(0, npar),
                                    owns=(tt(ST_Q, ST_V + 2, keep=llater), W(s_beta_in[0 : keep_hi(llater, 0, CHUNK), 0:8]))
                                    + all_cells(S_DO, S_DO + 2, lambda ch: llater & p_strong(ch)))
                            mk.take(launcher, cyc,
                                    owns=(tt(ST_Q, ST_V + 2, keep=lfirst), W(s_beta_in[0 : keep_hi(lfirst, 0, CHUNK), 0:8])))
                            lphase("l-issue")
                            with txl.if_(elected()), txl.then_():
                                # The schedule and sequence bounds, for the next chain's prefetch addresses.
                                mk.take(launcher, cyc, owns=(R(sched[sbase : sbase + SCHED_STRIDE]),
                                                             R(cu_seqlens[0 : num_seqs + 1])))
                                mk.take(launcher, cyc, owns=(R(beta_v[tok0 : tok0 + CHUNK, head8 * 8 : head8 * 8 + 8]),
                                                                 rows_in(q_v, head), rows_in(k_v, head), rows_in(v_v, head)))
                                mk.give(l_in_full, 0, at=(0,), completion="target", tx=IN_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_in_full.ptr_to([0]))
                                txl.ptx[TMA_LD](
                                    s_beta_in.ptr_to([0, 0]),
                                    txl.address_of(beta_map),
                                    txl.int32(0),
                                    tok0,
                                    head8,
                                    mb,
                                )
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[ST_Q + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(q_map),
                                        txl.int32(d0),
                                        tok0,
                                        head,
                                        mb,
                                    )
                                    txl.ptx[TMA_LD](
                                        TT[ST_K + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(k_map),
                                        txl.int32(d0),
                                        tok0,
                                        head,
                                        mb,
                                    )
                                    txl.ptx[TMA_LD](
                                        TT[ST_V + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(v_map),
                                        txl.int32(d0),
                                        tok0,
                                        head,
                                        mb,
                                    )
                                mk.give(l_in_full, 0, at=(0,), completion="target", owns=in_stage)
                            lphase("lw-chunk")
                            # chunk_done also brings the MMA's read share of the H stage (its last reader commits it).
                            # chunk_done: a read share of dAqk/dAkk TT[8:10], and (residuals) the H stage's mild cells.
                            mk.take(LTC["chunk_done"], 0, at=(0, npar), owns=(tt(ST_G, ST_G + 2, R, keep=llater),)
                                    + all_cells(S_H, S_H + 4, lambda ch: llater & rs_dn & txl.Not(p_strong(ch))))
                            # dAqk/dAkk stay live through the stable intra pass.
                            mk.take(l_intra_free, 0, at=(0, npar), owns=tt(ST_G, ST_G + 2, R, keep=llater & any_strong))
                            # The read shares (the MMA's; the stable readers', when a channel was strong) become W.
                            mk.give(launcher, cyc, owns=tt(ST_G, ST_G + 2, R, keep=llater))
                            mk.give(launcher, cyc, owns=tt(ST_G, ST_G + 2, R, keep=llater & any_strong))
                            mk.take(launcher, cyc, owns=tt(ST_G, ST_G + 2))
                            lphase("l-issue-eg")
                            with txl.if_(elected()), txl.then_():
                                mk.take(launcher, cyc, owns=rows_in(eg_v, head))
                                mk.give(l_eg_full, 0, at=(0,), completion="target", tx=EG_BYTES, owns=())
                                mbe = txl.cuda.cvta_generic_to_shared(b_eg_full.ptr_to([0]))
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[ST_G + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(eg_map),
                                        txl.int32(d0),
                                        tok0,
                                        head,
                                        mbe,
                                    )
                                mk.give(l_eg_full, 0, at=(0,), completion="target", owns=tt(ST_G, ST_G + 2))
                            mk.take(l_do_empty, 0, at=(0, npar),
                                    owns=all_cells(S_DO, S_DO + 2, lambda ch: llater & txl.Not(p_strong(ch))))
                            mk.take(launcher, cyc, owns=tt(S_DO, S_DO + 2, keep=lfirst))
                            with txl.if_(elected()), txl.then_():
                                mk.take(launcher, cyc, owns=rows_in(do_v, head))
                                mk.give(l_do_full, 0, at=(0,), completion="target", tx=DO_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_do_full.ptr_to([0]))
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[S_DO + d0 // 64].ptr_to(0, 0),
                                        txl.address_of(do_map),
                                        txl.int32(d0),
                                        tok0,
                                        head,
                                        mb,
                                    )
                                mk.give(l_do_full, 0, at=(0,), completion="target", owns=tt(S_DO, S_DO + 2))
                            # The H stage: all of it from the compute warps, or (residuals) a strong channel's cells.
                            mk.take(l_h_free, 0, at=(0, npar),
                                    owns=all_cells(S_H, S_H + 4, lambda ch: llater & (txl.Not(rs_dn) | p_strong(ch))))
                            mk.take(launcher, cyc, owns=tt(S_H, S_H + 4, keep=lfirst))
                            with txl.if_(elected()), txl.then_():
                                mk.take(launcher, cyc, owns=R(hsnap_v[cb + n, head]))
                                mk.give(l_h_full, 0, at=(0,), completion="target", tx=H_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_h_full.ptr_to([0]))
                                for d0 in (0, 64):
                                    txl.ptx[TMA_LD](
                                        TT[S_H + (d0 // 64) * 2].ptr_to(0, 0),
                                        txl.address_of(h_map),
                                        txl.int32(d0),
                                        txl.int32(0),
                                        hidx,
                                        mb,
                                    )
                                mk.give(l_h_full, 0, at=(0,), completion="target", owns=tt(S_H, S_H + 4))
                            mk.take(l_aqk_empty, 0, at=(0, npar), owns=tt(S_AQK, S_AQK + 1, keep=llater))
                            mk.take(launcher, cyc, owns=tt(S_AQK, S_AQK + 1, keep=lfirst))
                            with txl.if_(elected()), txl.then_():
                                mk.take(launcher, cyc, owns=R(aqk_v[tok0 : tok0 + CHUNK, head, :]))
                                mk.give(l_aqk_full, 0, at=(0,), completion="target", tx=AQK_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_aqk_full.ptr_to([0]))
                                txl.ptx[TMA_LD](
                                    TT[S_AQK].ptr_to(0, 0),
                                    txl.address_of(aqk_map),
                                    txl.int32(0),
                                    tok0,
                                    head,
                                    mb,
                                )
                                mk.give(l_aqk_full, 0, at=(0,), completion="target", owns=tt(S_AQK, S_AQK + 1))
                            akk_first = cyc < txl.int32(2)
                            mk.take(l_akk_empty, par, at=(par, ((cyc >> 1) & txl.int32(1)) ^ txl.int32(1)),
                                    owns=tt(S_AKK + par, S_AKK + par + 1, keep=txl.Not(akk_first)))
                            mk.take(launcher, cyc, owns=tt(S_AKK + par, S_AKK + par + 1, keep=akk_first))
                            with txl.if_(elected()), txl.then_():
                                mk.take(launcher, cyc, owns=R(akk_v[tok0 : tok0 + CHUNK, head, :]))
                                mk.give(l_akk_full, par, at=(par,), completion="target", tx=AQK_BYTES, owns=())
                                mb = txl.cuda.cvta_generic_to_shared(b_akk_full.ptr_to([par]))
                                txl.ptx[TMA_LD](
                                    TT[S_AKK + par].ptr_to(0, 0),
                                    txl.address_of(akk_map),
                                    txl.int32(0),
                                    tok0,
                                    head,
                                    mb,
                                )
                                mk.give(l_akk_full, par, at=(par,), completion="target",
                                        owns=tt(S_AKK + par, S_AKK + par + 1))
                                with txl.if_(n == txl.int32(0)), txl.then_():
                                    with txl.if_(i2 + txl.int32(1) < n_p2), txl.then_():
                                        nxt = p2_chain(i2 + txl.int32(1))
                                        seq2, head2, bos2, seq_len2, nch2 = work_coords(nxt)
                                        tokn = txl.cast(bos2, "int32") + (
                                            nch2 - txl.int32(1)
                                        ) * txl.int32(CHUNK)
                                        hidn = (chunk_base(seq2) + nch2 - txl.int32(1)) * txl.int32(
                                            H
                                        ) + head2
                                        for tmap in (q_map, k_map, v_map, do_map, eg_map):
                                            for d0 in (0, 64):
                                                txl.ptx[TMA_PREFETCH](
                                                    txl.address_of(tmap), txl.int32(d0), tokn, head2
                                                )
                                        txl.ptx[TMA_PREFETCH](
                                            txl.address_of(aqk_map), txl.int32(0), tokn, head2
                                        )
                                        txl.ptx[TMA_PREFETCH](
                                            txl.address_of(akk_map), txl.int32(0), tokn, head2
                                        )
                                        for d0 in (0, 64):
                                            txl.ptx[TMA_PREFETCH](
                                                txl.address_of(h_map), txl.int32(d0), txl.int32(0), hidn
                                            )
                                with txl.if_(n > txl.int32(0)), txl.then_():
                                    tokp = tok0 - txl.int32(CHUNK)
                                    for tmap in (q_map, k_map, v_map, do_map):
                                        for d0 in (0, 64):
                                            txl.ptx[TMA_PREFETCH](
                                                txl.address_of(tmap), txl.int32(d0), tokp, head
                                            )
                                    for d0 in (0, 64):
                                        txl.ptx[TMA_PREFETCH](
                                            txl.address_of(eg_map), txl.int32(d0), tokp, head
                                        )
                                    txl.ptx[TMA_PREFETCH](
                                        txl.address_of(aqk_map), txl.int32(0), tokp, head
                                    )
                                    txl.ptx[TMA_PREFETCH](
                                        txl.address_of(akk_map), txl.int32(0), tokp, head
                                    )
                                    for d0 in (0, 64):
                                        txl.ptx[TMA_PREFETCH](
                                            txl.address_of(h_map),
                                            txl.int32(d0),
                                            txl.int32(0),
                                            hidx - txl.int32(H),
                                        )
                            lphase_end()
                            txl.assign(cyc, cyc + txl.int32(1))

            with idle:
                with txl.if_(txl.warp_id_in_role() == txl.int32(0)), txl.then_():
                    p1_storer()
                # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                # belong to different Tile occurrences).
                with mk.task("phase_join_store_arrive", 0):
                    mk.give(l_phase, 0, at=PHASE, owns=())
                with mk.task("phase_join_store", 0):
                    mk.take(l_phase, 0, at=PHASE, owns=())
                cyc = txl.local_scalar("int32", init=txl.int32(0))
                rowc = txl.local_scalar(
                    "int32", init=txl.warp_id_in_role() * txl.int32(32) + txl.lane_id()
                )
                with txl.serial(n_p2) as i2:
                    work = txl.local_scalar("int32", init=p2_chain(i2))
                    seq, head, bos, seq_len, nch = work_coords(work)
                    with txl.serial(nch) as rn:
                        par = cyc & txl.int32(1)
                        with mk.task("p2_mask", cyc):
                            mk.take(l_aqk_full, 0, at=(0, par), owns=tt(S_AQK, S_AQK + 1))

                            diag = txl.alloc_local([4], "uint32")
                            dmat = txl.lane_id() >> txl.int32(3)
                            dblk = txl.warp_id_in_role() * txl.int32(4) + dmat
                            dptr = TT[S_AQK].ptr_to(
                                dblk * txl.int32(8) + (txl.lane_id() & txl.int32(7)),
                                dblk * txl.int32(8),
                            )
                            txl.ptx["ldmatrix.sync.aligned.m8n8.x4.shared.b16"](
                                diag[0], diag[1], diag[2], diag[3], dptr
                            )
                            drow = txl.lane_id() >> txl.int32(2)
                            dcol = (txl.lane_id() & txl.int32(3)) * txl.int32(2)
                            dmask = txl.Select(
                                dcol > drow,
                                txl.uint32(0),
                                txl.Select(
                                    dcol == drow, txl.uint32(0x0000FFFF), txl.uint32(0xFFFFFFFF)
                                ),
                            )
                            for e in range(4):
                                txl.assign(diag[e], diag[e] & dmask)
                            txl.ptx["stmatrix.sync.aligned.m8n8.x4.shared.b16"](
                                dptr, diag[0], diag[1], diag[2], diag[3]
                            )
                            for u in range(1, 8):
                                with txl.if_(txl.int32(8 * u) > rowc), txl.then_():
                                    txl.ptx["st.shared.v4.b32"](
                                        TT[S_AQK].ptr_to(rowc, 8 * u),
                                        txl.uint32(0),
                                        txl.uint32(0),
                                        txl.uint32(0),
                                        txl.uint32(0),
                                    )
                            txl.ptx[FENCE_ASYNC]()
                            mk.give(l_aqk_masked, 0, at=(0,), owns=tt(S_AQK, S_AQK + 1))
                            txl.assign(cyc, cyc + txl.int32(1))

        txl.cuda.cta_sync()
        with txl.if_(txl.warp_id() == 8), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.cast(txl.local_scalar("int32", init=tmem_preamble()[0]), "uint32"),
                txl.uint32(512),
            )

    return kda_bwd_fused


def get_kernel(*, backend_config=None, **kwargs):
    """Every PrimFunc of the GPU-guarded launch sequence, as the original's ``get_kernel``."""
    from tirx_kernels.kda.kda_backward_packed import _cfg, _launch_cache_keys

    builders = {
        "guard": make_range_guard,
        "native_mega": make_native_mega_kernel,
        "native_fused": make_native_fused_kernel,
        "mega": make_mega_kernel,
        "fused": make_fused_kernel,
    }
    return [builders[kind](*args).func for kind, *args in _launch_cache_keys(_cfg(**kwargs))]
