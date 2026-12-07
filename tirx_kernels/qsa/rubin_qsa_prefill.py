# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Grouped QSA prefill with index projection, selection and sparse attention."""

import torch

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import compile_kernel

KERNEL_META = {
    "name": "rubin_qsa_prefill",
    "category": "qsa",
    "runtime_cuda_archs": ["sm_107a"],
}

CFG = {"cuda": {"arch": "sm_107a", "compiler": "nvcc", "target_format": "cubin"}}
FULL = 0xFFFFFFFF
NEG_INF = float("-inf")
SW128 = txl.SwizzleMode.SWIZZLE_128B_ATOM

TMA_2D = (
    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
    ".cta_group::1.L2::cache_hint"
)
TMA_4D = (
    "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes"
    ".cta_group::1.L2::cache_hint"
)
TMA_ST4D = "cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group"
MMA_F16 = "tcgen05.mma.cta_group::1.kind::f16"
TMEM_LD32 = "tcgen05.ld.sync.aligned.32x32b.x32.b32"
TMEM_LD16 = "tcgen05.ld.sync.aligned.32x32b.x16.b32"
TMEM_ST32 = "tcgen05.st.sync.aligned.32x32b.x32.b32"
EVICT_FIRST = 0x12F0000000000000
EVICT_LAST = 0x14F0000000000000
EVICT_NORMAL = 0x1000000000000000
IDESC_QK = 0x08200490
IDESC_PV = 0x08410490
IDESC_PV_HALF = 0x08210490
SL2 = 1.4426950408889634 / 16.0

def _u32(x):
    return txl.uint32(x)

def _bf_lo(w):
    return txl.reinterpret(txl.shift_left(w, txl.uint32(16)), ty="float32")

def _bf_hi(w):
    return txl.reinterpret(txl.bitwise_and(w, txl.uint32(0xFFFF0000)), ty="float32")

def _unpack4(dst, words):
    txl.assign(dst[0], _bf_lo(words[0]))
    txl.assign(dst[1], _bf_hi(words[0]))
    txl.assign(dst[2], _bf_lo(words[1]))
    txl.assign(dst[3], _bf_hi(words[1]))

def _round_bf16_4(vals, words):
    txl.ptx["cvt.rn.bf16x2.f32"](words[0], vals[1], vals[0])
    txl.ptx["cvt.rn.bf16x2.f32"](words[1], vals[3], vals[2])
    _unpack4(vals, words)

def _fbits(x):
    return txl.reinterpret(x, ty="uint32")

def _shfl_xor_f(dst, x, off, tmpu):

    txl.ptx.shfl_sync.bfly.b32(tmpu, _fbits(x), _u32(off), _u32(31), _u32(FULL))
    txl.assign(dst, txl.reinterpret(tmpu, ty="float32"))

def _shfl_idx_f(dst, x, src, tmpu):
    txl.ptx.shfl_sync.idx.b32(tmpu, _fbits(x), src, _u32(31), _u32(FULL))
    txl.assign(dst, txl.reinterpret(tmpu, ty="float32"))

def _pool4_exact(x, wr, wd):

    vals = [txl.alloc_local((4,), "float32") for _ in range(4)]
    for kk in range(4):
        _unpack4(vals[kk], (wr[2 * kk], wr[2 * kk + 1]))
    for e in range(4):
        txl.ptx["add.rn.f32"](x[e], vals[0][e], vals[1][e])
        txl.ptx["add.rn.f32"](x[e], x[e], vals[2][e])
        txl.ptx["add.rn.f32"](x[e], x[e], vals[3][e])
        txl.ptx["mul.rn.f32"](x[e], x[e], txl.float32(0.25))
    _round_bf16_4(x, wd)

def _row_norm(sq, wd, t2, peer):

    _unpack4(t2, wd)
    txl.ptx["mul.rn.f32"](sq, t2[0], t2[0])
    for e in range(1, 4):
        txl.ptx["fma.rn.f32"](sq, t2[e], t2[e], sq)
    for off in (16, 8, 4, 2, 1):
        txl.ptx.shfl_sync.bfly.b32(peer, _fbits(sq), _u32(off), _u32(31), _u32(FULL))
        txl.ptx["add.rn.f32"](sq, sq, txl.reinterpret(peer, ty="float32"))
    txl.ptx["mul.rp.f32"](sq, sq, txl.float32(1.0 + 2.0**-10))
    txl.ptx["sqrt.rp.f32"](sq, sq)

def _pow2_ceil(dst, f):

    txl.assign(
        dst,
        txl.reinterpret(
            txl.bitwise_and(_fbits(f) + txl.uint32(0x7FFFFF), txl.uint32(0x7F800000)), ty="float32"
        ),
    )

def _split_acc(hacc, lacc, x, q, sig, t, n):

    txl.ptx["fma.rn.f32"](t, x, q, sig)
    txl.ptx["sub.rn.f32"](n, sig, t)
    txl.ptx["fma.rn.f32"](t, x, q, n)
    txl.ptx["sub.rn.f32"](hacc, hacc, n)
    txl.ptx["add.rn.f32"](lacc, lacc, t)

def _two_sum(hi, lo, a, b, z, w):

    txl.ptx["add.rn.f32"](hi, a, b)
    txl.ptx["sub.rn.f32"](z, hi, a)
    txl.ptx["sub.rn.f32"](w, hi, z)
    txl.ptx["sub.rn.f32"](w, a, w)
    txl.ptx["sub.rn.f32"](z, b, z)
    txl.ptx["add.rn.f32"](lo, w, z)

def _key_lo(lo):

    b = _fbits(lo)
    return txl.if_then_else(
        txl.shift_right(b, txl.uint32(31)) == txl.uint32(0),
        txl.bitwise_or(b, txl.uint32(0x80000000)),
        txl.bitwise_not(b),
    )

def _elected():
    return txl.cuda.elect_sync() != txl.uint32(0)

def _trigger():
    txl.ptx.griddepcontrol.launch_dependents()

def _launch(grid, block, pdl):
    if pdl:
        return txl.cuda.LaunchConfig(grid=grid, block=block, programmatic_stream_serialization=True)
    return txl.cuda.LaunchConfig(grid=grid, block=block)

G_K, G_N = 2560, 640
TMA_3D = (
    "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
    ".cta_group::1.L2::cache_hint"
)

def _make_gemm(BN, ABOX, KC, MM, pdl, late=False):

    NC = G_K // 64
    NKS = NC // KC
    NKT = 128 // BN
    NQT = 512 // BN
    A_STAGE = KC * ABOX
    B_STAGE = KC * BN
    stage_bytes = (A_STAGE + B_STAGE) * 128
    ST = min(NKS, (192 * 1024 - (MM - ABOX) * 128) // stage_bytes)
    TCOLS = max(32, BN)
    WID = min(BN, 32)
    M = txl.Var("M", txl.int32)
    MQ = txl.Var("MQ", txl.int32)

    @txl.kernel()
    def qsa_gemm(
        a: txl.Tensor((M, G_K), "bfloat16"),
        b: txl.Tensor((G_N, G_K), "bfloat16"),
        dq: txl.Tensor((MQ, 512), "bfloat16"),
        dk: txl.Tensor((M, 128), "bfloat16"),
        M: M,
        MQ: MQ,
        q_row0: "int32",
        n_kc: "int32",
        n_qc: "int32",
    ):
        a_map = txl.stack_alloca("tensormap", 1)
        b_map = txl.stack_alloca("tensormap", 1)

        txl.cu_tensor_map_encode_tiled(
            a_map, "bfloat16", 3, a.data,
            64, M, NC,
            G_K * 2, 128,
            64, ABOX, KC,
            1, 1, 1, 0, 3, 2, 0,
        )
        txl.cu_tensor_map_encode_tiled(
            b_map, "bfloat16", 3, b.data,
            64, G_N, NC,
            G_K * 2, 128,
            64, BN, KC,
            1, 1, 1, 0, 3, 2, 0,
        )
        txl.device_entry(
            launch=_launch(n_kc + n_qc, 192, pdl),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=CFG,
        )
        cta = txl.cta_id()
        warp = txl.warp_id()
        lane = txl.lane_id()
        is_q = cta >= n_kc
        c2 = txl.if_then_else(is_q, cta - n_kc, cta)
        ntl = txl.if_then_else(is_q, txl.int32(NQT), txl.int32(NKT))
        m_tile = c2 // ntl
        n_tile = c2 % ntl
        a_row0 = txl.if_then_else(is_q, q_row0, txl.int32(0)) + m_tile * MM
        b_row0 = txl.if_then_else(is_q, txl.int32(0), txl.int32(512)) + n_tile * BN
        if not late:
            _trigger()

        smem = txl.smem_pool()
        mail = smem.alloc((1,), "uint32", align=4)
        full = txl.TMABar(smem, ST)
        full.init(1)
        empty = txl.TCGen05Bar(smem, ST)
        empty.init(1)
        acc_bar = txl.TCGen05Bar(smem, 1)
        acc_bar.init(1)
        smem.pool.move_base_to(1024)

        As = smem.alloc((ST * A_STAGE + MM - ABOX, 64), "bfloat16", swizzle=SW128)
        Bs = smem.alloc((ST * B_STAGE, 64), "bfloat16", swizzle=SW128)

        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                txl.address_of(mail[0]), txl.uint32(TCOLS)
            )
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        txl.ptx.tcgen05.fence__after_thread_sync()
        tmem = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(tmem, mail.ptr_to([0]))

        sp = txl.specialize()
        r_epi = sp.role("epi", warps=[0, 1, 2, 3], regs=None)
        r_tma = sp.role("tma", warps=[4], regs=None)
        r_mma = sp.role("mma", warps=[5], regs=None)

        with r_tma:
            with txl.if_(_elected()), txl.then_():
                with txl.serial(NKS) as kt:
                    stg = kt % ST
                    with txl.if_(kt >= ST), txl.then_():
                        empty.wait(stg, ((kt // ST) - 1) & 1)
                    full.arrive(stg, tx_count=stage_bytes)
                    bar = txl.cuda.cvta_generic_to_shared(full.ptr_to([stg]))
                    txl.ptx[TMA_3D](
                        As.ptr_to(stg * A_STAGE, 0),
                        txl.address_of(a_map),
                        txl.int32(0),
                        txl.cast(a_row0, "int32"),
                        txl.cast(kt * KC, "int32"),
                        bar,
                        txl.uint64(EVICT_FIRST),
                    )
                    txl.ptx[TMA_3D](
                        Bs.ptr_to(stg * B_STAGE, 0),
                        txl.address_of(b_map),
                        txl.int32(0),
                        txl.cast(b_row0, "int32"),
                        txl.cast(kt * KC, "int32"),
                        bar,
                        txl.uint64(EVICT_LAST),
                    )

        with r_mma:
            desc_i = txl.alloc_local((1,), "uint32")
            with txl.if_(_elected()), txl.then_():
                txl.cuda.tcgen05.encode_instr_descriptor(
                    txl.address_of(desc_i[0]),
                    d_dtype="float32",
                    a_dtype="bfloat16",
                    b_dtype="bfloat16",
                    M=MM,
                    N=BN,
                    K=16,
                    trans_a=False,
                    trans_b=False,
                    n_cta_groups=1,
                )
                ad = txl.SmemDescriptor()
                ad.init(As.ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
                bd = txl.SmemDescriptor()
                bd.init(Bs.ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
                with txl.serial(NKS) as kt:
                    stg = kt % ST
                    full.wait(stg, (kt // ST) & 1)
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    for c in range(KC):
                        for ki in range(4):
                            da = ad.desc + txl.cast((stg * A_STAGE + c * ABOX) * 8 + 2 * ki, "uint64")
                            db = bd.desc + txl.cast((stg * B_STAGE + c * BN) * 8 + 2 * ki, "uint64")
                            acc = (
                                txl.ptx.pred(1)
                                if (c or ki)
                                else txl.ptx.pred(txl.cast(kt != 0, "uint32"))
                            )
                            txl.ptx[MMA_F16](
                                tmem, da, db, desc_i[0],
                                _u32(0), _u32(0), _u32(0), _u32(0), acc,
                            )
                    empty.arrive(stg)
                acc_bar.arrive(0)

        with r_epi:
            acc_bar.wait(0, 0)
            if late:

                _trigger()
            txl.ptx.tcgen05.fence__after_thread_sync()
            row = a_row0 + warp * (MM // 4) + lane
            row_ok = (row < M) & (lane < MM // 4) if MM == 64 else (row < M)
            rowbits = txl.shift_left(txl.cast(warp * 32, "uint32"), txl.uint32(16))
            for half in range(max(1, BN // 32)):
                regs = txl.alloc_local((WID,), "float32")
                packed = txl.alloc_local((WID // 2,), "uint32", align=16)
                txl.ptx[TMEM_LD32 if WID == 32 else TMEM_LD16](
                    *[regs[jj] for jj in range(WID)], tmem + rowbits + txl.uint32(half * 32)
                )
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                for jj in range(WID // 2):
                    txl.ptx["cvt.rn.bf16x2.f32"](packed[jj], regs[2 * jj + 1], regs[2 * jj])
                col = n_tile * BN + half * 32
                with txl.if_(row_ok), txl.then_():
                    with txl.if_(is_q):
                        with txl.then_():
                            for vv in range(WID // 8):
                                txl.ptx["st.global.v4.b32"](
                                    dq.ptr_to([row - q_row0, col + vv * 8]),
                                    packed[4 * vv], packed[4 * vv + 1],
                                    packed[4 * vv + 2], packed[4 * vv + 3],
                                )
                        with txl.else_():
                            for vv in range(WID // 8):
                                txl.ptx["st.global.v4.b32"](
                                    dk.ptr_to([row, col + vv * 8]),
                                    packed[4 * vv], packed[4 * vv + 1],
                                    packed[4 * vv + 2], packed[4 * vv + 3],
                                )

        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(TCOLS))
        if pdl:

            txl.ptx.griddepcontrol.wait()

    return qsa_gemm

def _gemm_t_cfg(BN, ABOX, KC):
    MM = 64
    NC = G_K // 64
    NKS = NC // KC
    NKT = 128 // BN
    NQT = 512 // BN
    A_STAGE = KC * ABOX
    B_STAGE = KC * BN
    stage_bytes = (A_STAGE + B_STAGE) * 128
    ST = min(NKS, (200 * 1024) // stage_bytes)
    ACOLS = KC * 32
    HALF = ACOLS // 2
    A0 = 128
    NA = min(NKS, (512 - A0) // ACOLS)
    WID = min(BN, 32)
    WPG = -(-ABOX // 16)
    NBAR = 32 * (WPG + 1)
    assert KC % 2 == 0 and HALF == 64 and NA <= 3
    return dict(
        MM=MM, NC=NC, NKS=NKS, NKT=NKT, NQT=NQT, A_STAGE=A_STAGE, B_STAGE=B_STAGE,
        stage_bytes=stage_bytes, ST=ST, ACOLS=ACOLS, HALF=HALF, A0=A0, NA=NA, WID=WID,
        WPG=WPG, NBAR=NBAR,
    )

def _gemm_t_maps(BN, ABOX, KC, a, b, M):

    NC = G_K // 64
    a_map = txl.stack_alloca("tensormap", 1)
    b_map = txl.stack_alloca("tensormap", 1)
    txl.cu_tensor_map_encode_tiled(
        a_map, "bfloat16", 3, a.data,
        64, M, NC,
        G_K * 2, 128,
        64, ABOX, KC,
        1, 1, 1, 0, 3, 2, 0,
    )
    txl.cu_tensor_map_encode_tiled(
        b_map, "bfloat16", 3, b.data,
        64, G_N, NC,
        G_K * 2, 128,
        64, BN, KC,
        1, 1, 1, 0, 3, 2, 0,
    )
    return a_map, b_map

def _gemm_t_body(BN, ABOX, KC, a_map, b_map, dq, dk, M, q_row0, n_kc, n_qc, cta, smem,
                 ld_last=7, tma_warp=8, mma_warp=9, n_warps=10):

    c = _gemm_t_cfg(BN, ABOX, KC)
    MM, NKS, NKT, NQT = c["MM"], c["NKS"], c["NKT"], c["NQT"]
    A_STAGE, B_STAGE, stage_bytes, ST = c["A_STAGE"], c["B_STAGE"], c["stage_bytes"], c["ST"]
    ACOLS, HALF, A0, NA, WID = c["ACOLS"], c["HALF"], c["A0"], c["NA"], c["WID"]
    WPG, NBAR = c["WPG"], c["NBAR"]
    assert ld_last >= 4 + WPG - 1 and tma_warp > ld_last and mma_warp > ld_last
    warp = txl.warp_id()
    lane = txl.lane_id()
    is_q = cta >= n_kc
    c2 = txl.if_then_else(is_q, cta - n_kc, cta)
    ntl = txl.if_then_else(is_q, txl.int32(NQT), txl.int32(NKT))
    m_tile = c2 // ntl
    n_tile = c2 % ntl
    a_row0 = txl.if_then_else(is_q, q_row0, txl.int32(0)) + m_tile * MM
    b_row0 = txl.if_then_else(is_q, txl.int32(0), txl.int32(512)) + n_tile * BN

    mail = smem.alloc((1,), "uint32", align=4)
    full = txl.TMABar(smem, ST)
    full.init(1)
    empty = txl.TCGen05Bar(smem, ST)
    empty.init(1)
    a_empty = txl.TCGen05Bar(smem, NA)
    a_empty.init(1)
    acc_bar = txl.TCGen05Bar(smem, 1)
    acc_bar.init(1)
    smem.pool.move_base_to(1024)

    As = smem.alloc((ST * A_STAGE * 64,), "bfloat16", align=1024)
    Bs = smem.alloc((ST * B_STAGE, 64), "bfloat16", swizzle=SW128)

    with txl.if_(warp == 0), txl.then_():
        txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
            txl.address_of(mail[0]), txl.uint32(512)
        )
    txl.ptx.fence.proxy.async_.shared__cta()
    txl.ptx.fence.mbarrier_init.release.cluster()
    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.cuda.cta_sync()
    txl.ptx.tcgen05.fence__after_thread_sync()
    tmem = txl.local_scalar("uint32")
    txl.ptx.ld.shared.u32(tmem, mail.ptr_to([0]))

    sp = txl.specialize()
    r_ld = sp.role("ld", warps=list(range(ld_last + 1)), regs=None)
    r_tma = sp.role("tma", warps=[tma_warp], regs=None)
    r_mma = sp.role("mma", warps=[mma_warp], regs=None)
    if n_warps > mma_warp + 1:
        sp.role("idle", warps=list(range(mma_warp + 1, n_warps)), regs=None)

    with r_tma:
        with txl.if_(_elected()), txl.then_():
            with txl.serial(NKS) as kt:
                stg = kt % ST
                with txl.if_(kt >= ST), txl.then_():
                    empty.wait(stg, ((kt // ST) - 1) & 1)
                full.arrive(stg, tx_count=stage_bytes)
                bar = txl.cuda.cvta_generic_to_shared(full.ptr_to([stg]))
                txl.ptx[TMA_3D](
                    As.ptr_to([stg * A_STAGE * 64]),
                    txl.address_of(a_map),
                    txl.int32(0),
                    txl.cast(a_row0, "int32"),
                    txl.cast(kt * KC, "int32"),
                    bar,
                    txl.uint64(EVICT_FIRST),
                )
                txl.ptx[TMA_3D](
                    Bs.ptr_to(stg * B_STAGE, 0),
                    txl.address_of(b_map),
                    txl.int32(0),
                    txl.cast(b_row0, "int32"),
                    txl.cast(kt * KC, "int32"),
                    bar,
                    txl.uint64(EVICT_LAST),
                )

    with r_mma:
        desc_i = txl.alloc_local((1,), "uint32")
        txl.cuda.tcgen05.encode_instr_descriptor(
            txl.address_of(desc_i[0]),
            d_dtype="float32",
            a_dtype="bfloat16",
            b_dtype="bfloat16",
            M=MM,
            N=BN,
            K=16,
            trans_a=False,
            trans_b=False,
            n_cta_groups=1,
        )
        bd = txl.SmemDescriptor()
        bd.init(Bs.ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
        with txl.serial(NKS) as kt:
            stg = kt % ST
            ab = kt % NA

            txl.ptx.bar.sync(txl.cast(ab + 1, "uint32"), _u32(NBAR))
            txl.ptx.tcgen05.fence__after_thread_sync()
            with txl.if_(_elected()), txl.then_():
                for c in range(KC):
                    for ki in range(4):
                        ta = (
                            tmem + txl.uint32(A0) + txl.cast(ab * ACOLS, "uint32")
                            + txl.uint32(32 * c + 8 * ki)
                        )
                        db = bd.desc + txl.cast((stg * B_STAGE + c * BN) * 8 + 2 * ki, "uint64")
                        acc = (
                            txl.ptx.pred(1)
                            if (c or ki)
                            else txl.ptx.pred(txl.cast(kt != 0, "uint32"))
                        )
                        txl.ptx[MMA_F16](
                            tmem, ta, db, desc_i[0],
                            _u32(0), _u32(0), _u32(0), _u32(0), acc,
                        )
                a_empty.arrive(ab)
                if ST < NKS:
                    empty.arrive(stg)
        with txl.if_(_elected()), txl.then_():
            acc_bar.arrive(0)

    with r_ld:

        s_ = warp % 4
        grp = warp // 4
        hr = lane % 16
        hh = lane // 16
        rr = s_ * 16 + hr
        sw = txl.bitwise_and(hr, 7)
        lanebits = txl.shift_left(txl.cast(s_ * 32, "uint32"), txl.uint32(16))
        areg = txl.alloc_local((HALF,), "uint32", align=16)
        with txl.if_(s_ < WPG), txl.then_():
            with txl.serial((NKS + 1) // 2) as k2:
                kt = 2 * k2 + grp
                with txl.if_(kt < NKS), txl.then_():
                    stg = kt % ST
                    ab = kt % NA
                    full.wait(stg, (kt // ST) & 1)
                    for c in range(2):
                        for u in range(8):
                            e0 = 32 * c + 4 * u
                            txl.ptx["ld.shared.v4.b32"](
                                areg[e0], areg[e0 + 1], areg[e0 + 2], areg[e0 + 3],
                                As.ptr_to(
                                    [
                                        ((stg * KC + 2 * hh + c) * ABOX + rr) * 64
                                        + txl.bitwise_xor(sw, txl.int32(u)) * 8
                                    ]
                                ),
                            )
                    with txl.if_(kt >= NA), txl.then_():
                        a_empty.wait(ab, ((kt // NA) - 1) & 1)
                        txl.ptx.tcgen05.fence__after_thread_sync()
                    txl.ptx["bar.warp.sync"](_u32(FULL))
                    txl.ptx[f"tcgen05.st.sync.aligned.16x32bx2.x{HALF}.b32"](
                        tmem + lanebits + txl.uint32(A0) + txl.cast(ab * ACOLS, "uint32"),
                        HALF,
                        *[areg[e] for e in range(HALF)],
                    )
                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    txl.ptx.bar.arrive(txl.cast(ab + 1, "uint32"), _u32(NBAR))

        with txl.if_(warp < 4), txl.then_():
            acc_bar.wait(0, 0)
            txl.ptx.tcgen05.fence__after_thread_sync()
            row = a_row0 + warp * 16 + lane
            row_ok = (row < M) & (lane < 16)
            rowbits = txl.shift_left(txl.cast(warp * 32, "uint32"), txl.uint32(16))
            for half in range(max(1, BN // 32)):
                regs = txl.alloc_local((WID,), "float32")
                packed = txl.alloc_local((WID // 2,), "uint32", align=16)
                txl.ptx[TMEM_LD32 if WID == 32 else TMEM_LD16](
                    *[regs[jj] for jj in range(WID)], tmem + rowbits + txl.uint32(half * 32)
                )
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                for jj in range(WID // 2):
                    txl.ptx["cvt.rn.bf16x2.f32"](packed[jj], regs[2 * jj + 1], regs[2 * jj])
                col = n_tile * BN + half * 32
                with txl.if_(row_ok), txl.then_():
                    with txl.if_(is_q):
                        with txl.then_():
                            for vv in range(WID // 8):
                                txl.ptx["st.global.v4.b32"](
                                    dq.ptr_to([row - q_row0, col + vv * 8]),
                                    packed[4 * vv], packed[4 * vv + 1],
                                    packed[4 * vv + 2], packed[4 * vv + 3],
                                )
                        with txl.else_():
                            for vv in range(WID // 8):
                                txl.ptx["st.global.v4.b32"](
                                    dk.ptr_to([row, col + vv * 8]),
                                    packed[4 * vv], packed[4 * vv + 1],
                                    packed[4 * vv + 2], packed[4 * vv + 3],
                                )

    txl.ptx.tcgen05.fence__before_thread_sync()
    txl.cuda.cta_sync()
    with txl.if_(warp == 0), txl.then_():
        txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(512))

def _make_gemm_t(BN, ABOX, KC, pdl):

    _gemm_t_cfg(BN, ABOX, KC)
    M = txl.Var("M", txl.int32)
    MQ = txl.Var("MQ", txl.int32)

    @txl.kernel()
    def qsa_gemm_t(
        a: txl.Tensor((M, G_K), "bfloat16"),
        b: txl.Tensor((G_N, G_K), "bfloat16"),
        dq: txl.Tensor((MQ, 512), "bfloat16"),
        dk: txl.Tensor((M, 128), "bfloat16"),
        M: M,
        MQ: MQ,
        q_row0: "int32",
        n_kc: "int32",
        n_qc: "int32",
    ):
        a_map, b_map = _gemm_t_maps(BN, ABOX, KC, a, b, M)
        txl.device_entry(
            launch=_launch(n_kc + n_qc, 320, pdl),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=CFG,
        )
        _trigger()
        _gemm_t_body(BN, ABOX, KC, a_map, b_map, dq, dk, M, q_row0, n_kc, n_qc, txl.cta_id(), txl.smem_pool())
        if pdl:

            txl.ptx.griddepcontrol.wait()

    return qsa_gemm_t

def _make_prep(norms=True, early=False):

    R = txl.Var("R", txl.int32)
    P = txl.Var("P", txl.int32)
    L = txl.Var("L", txl.int32)
    G = txl.Var("G", txl.int32)
    NQ = txl.Var("NQ", txl.int32)
    NN = txl.Var("NN", txl.int32)

    @txl.kernel()
    def qsa_prep(
        idxq: txl.Tensor((NQ, 512), "bfloat16"),
        newk: txl.Tensor((R, 128), "bfloat16"),
        pref: txl.Tensor((P, 128), "bfloat16"),
        qw: txl.Tensor((128,), "bfloat16"),
        kw: txl.Tensor((128,), "bfloat16"),
        cos: txl.Tensor((L, 64), "bfloat16"),
        sin: txl.Tensor((L, 64), "bfloat16"),
        iq: txl.Tensor((NQ, 4, 128), "bfloat16"),
        ik: txl.Tensor((G, 128), "bfloat16"),
        nrm: txl.Tensor((NN,), "float32"),
        R: R,
        P: P,
        L: L,
        G: G,
        NQ: NQ,
        NN: NN,
        r_sel0: "int32",
        n_iq_rows: "int32",
        n_pg: "int32",
        n_groups: "int32",
        n_ind: "int32",
    ):
        txl.device_entry(
            launch=_launch(n_ind + (n_iq_rows * 4 + n_groups - n_pg + 7) // 8, 256, True),
            backend_config=CFG,
        )
        warp = txl.warp_id()
        lane = txl.lane_id()
        cta = txl.cta_id()
        dep = cta >= n_ind
        vid = txl.if_then_else(dep, (cta - n_ind) * 8 + warp, cta * 8 + warp)
        n_iq = n_iq_rows * 4

        if early:
            _trigger()
        else:
            with txl.if_(cta < n_ind), txl.then_():
                _trigger()

        x = txl.alloc_local((4,), "float32")
        wv = txl.alloc_local((4,), "float32")
        nb = txl.alloc_local((4,), "float32")
        pr = txl.alloc_local((4,), "float32")
        cs = txl.alloc_local((4,), "float32")
        sn = txl.alloc_local((4,), "float32")
        t1 = txl.alloc_local((4,), "float32")
        t2 = txl.alloc_local((4,), "float32")
        wd = txl.alloc_local((2,), "uint32")
        wc = txl.alloc_local((2,), "uint32")
        wcs = txl.alloc_local((2,), "uint32")
        wsn = txl.alloc_local((2,), "uint32")
        ww = txl.alloc_local((2,), "uint32")
        wr = txl.alloc_local((8,), "uint32")
        wn = txl.alloc_local((8,), "uint32")
        pos = txl.local_scalar("int32")
        kind = txl.local_scalar("int32")
        ssum = txl.local_scalar("float32")
        sq = txl.local_scalar("float32")
        rs = txl.local_scalar("float32")
        onew = txl.local_scalar("float32")
        peer = txl.local_scalar("uint32")
        g = txl.if_then_else(dep, n_pg + vid - n_iq, vid)
        txl.assign(kind, 0)
        txl.assign(pos, 0)
        with txl.if_(dep & (vid < n_iq)):
            with txl.then_():
                txl.assign(pos, P + r_sel0 + vid // 4)
                txl.assign(kind, 1)
            with txl.else_():
                with txl.if_(txl.if_then_else(dep, g < n_groups, g < n_pg)), txl.then_():
                    txl.assign(pos, g * 4)
                    txl.assign(kind, 2)

        with txl.if_(kind == 1), txl.then_():
            txl.ptx["ld.global.v2.b32"](ww[0], ww[1], qw.ptr_to([lane * 4]))
        with txl.if_(kind == 2), txl.then_():
            txl.ptx["ld.global.v2.b32"](ww[0], ww[1], kw.ptr_to([lane * 4]))
            for kk in range(4):
                t = g * 4 + kk
                with txl.if_(t < P), txl.then_():
                    txl.ptx["ld.global.v2.b32"](
                        wr[2 * kk], wr[2 * kk + 1], pref.ptr_to([t, lane * 4])
                    )
        with txl.if_((kind != 0) & (lane < 16)), txl.then_():
            txl.ptx["ld.global.v2.b32"](wcs[0], wcs[1], cos.ptr_to([pos, lane * 4]))
            txl.ptx["ld.global.v2.b32"](wsn[0], wsn[1], sin.ptr_to([pos, lane * 4]))
        with txl.if_(dep), txl.then_():
            txl.ptx.griddepcontrol.wait()
            if not early:
                _trigger()

        with txl.if_(kind == 1), txl.then_():
            txl.ptx["ld.global.v2.b32"](
                wd[0], wd[1], idxq.ptr_to([vid // 4, (vid % 4) * 128 + lane * 4])
            )
            _unpack4(x, wd)
        with txl.if_(kind == 2), txl.then_():
            with txl.if_(dep), txl.then_():

                for kk in range(4):
                    t = g * 4 + kk
                    txl.ptx["ld.global.v2.b32"](
                        wn[2 * kk], wn[2 * kk + 1], newk.ptr_to([txl.max(t - P, 0), lane * 4])
                    )
                for kk in range(4):
                    t = g * 4 + kk
                    for h in range(2):
                        txl.assign(wr[2 * kk + h], txl.if_then_else(t >= P, wn[2 * kk + h], wr[2 * kk + h]))
            _pool4_exact(x, wr, wd)

        with txl.if_(kind != 0), txl.then_():
            _unpack4(wv, ww)

            txl.ptx["mul.rn.f32"](ssum, x[0], x[0])
            for e in range(1, 4):
                txl.ptx["mul.rn.f32"](sq, x[e], x[e])
                txl.ptx["add.rn.f32"](ssum, ssum, sq)
            for off in (16, 8, 4, 2, 1):
                txl.ptx.shfl_sync.bfly.b32(
                    peer, txl.reinterpret(ssum, ty="uint32"), _u32(off), _u32(31), _u32(FULL)
                )
                txl.ptx["add.rn.f32"](ssum, ssum, txl.reinterpret(peer, ty="float32"))
            txl.ptx["mul.rn.f32"](ssum, ssum, txl.float32(1.0 / 128.0))
            txl.ptx["add.rn.f32"](ssum, ssum, txl.float32(1e-6))
            txl.ptx["rsqrt.approx.f32"](rs, ssum)
            for e in range(4):
                txl.ptx["add.rn.f32"](onew, txl.float32(1.0), wv[e])
                txl.ptx["mul.rn.f32"](nb[e], x[e], rs)
                txl.ptx["mul.rn.f32"](nb[e], nb[e], onew)
            _round_bf16_4(nb, wd)
            for e in range(4):
                txl.ptx.shfl_sync.bfly.b32(
                    peer, txl.reinterpret(nb[e], ty="uint32"), _u32(8), _u32(31), _u32(FULL)
                )
                txl.assign(pr[e], txl.reinterpret(peer, ty="float32"))
            with txl.if_(lane < 16), txl.then_():
                _unpack4(cs, wcs)
                _unpack4(sn, wsn)
                with txl.if_(lane < 8), txl.then_():
                    for e in range(4):
                        txl.assign(
                            pr[e],
                            txl.reinterpret(
                                txl.bitwise_xor(
                                    txl.reinterpret(pr[e], ty="uint32"), txl.uint32(0x80000000)
                                ),
                                ty="float32",
                            ),
                        )
                for e in range(4):
                    txl.ptx["mul.rn.f32"](t1[e], nb[e], cs[e])
                    txl.ptx["mul.rn.f32"](t2[e], pr[e], sn[e])
                _round_bf16_4(t1, wc)
                _round_bf16_4(t2, wc)
                for e in range(4):
                    txl.ptx["add.rn.f32"](nb[e], t1[e], t2[e])
            txl.ptx["cvt.rn.bf16x2.f32"](wd[0], nb[1], nb[0])
            txl.ptx["cvt.rn.bf16x2.f32"](wd[1], nb[3], nb[2])
            if norms:

                _unpack4(t2, wd)
                txl.ptx["mul.rn.f32"](sq, t2[0], t2[0])
                for e in range(1, 4):
                    txl.ptx["fma.rn.f32"](sq, t2[e], t2[e], sq)
                for off in (16, 8, 4, 2, 1):
                    txl.ptx.shfl_sync.bfly.b32(
                        peer, txl.reinterpret(sq, ty="uint32"), _u32(off), _u32(31), _u32(FULL)
                    )
                    txl.ptx["add.rn.f32"](sq, sq, txl.reinterpret(peer, ty="float32"))
                txl.ptx["mul.rp.f32"](sq, sq, txl.float32(1.0 + 2.0**-10))
                txl.ptx["sqrt.rp.f32"](sq, sq)
            with txl.if_(kind == 1):
                with txl.then_():
                    txl.ptx["st.global.v2.b32"](
                        iq.ptr_to([vid // 4, vid % 4, lane * 4]), wd[0], wd[1]
                    )
                    if norms:
                        with txl.if_(lane == 0), txl.then_():
                            txl.ptx["st.global.f32"](nrm.ptr_to([vid]), sq)
                with txl.else_():
                    txl.ptx["st.global.v2.b32"](ik.ptr_to([g, lane * 4]), wd[0], wd[1])
                    if norms:
                        with txl.if_(lane == 0), txl.then_():
                            txl.ptx["st.global.f32"](nrm.ptr_to([NQ * 4 + g]), sq)

    return qsa_prep

SCORE_C = 2.0**-13
ABS_SLACK = 2.0**-100

def _make_scores_tc(NB):

    G = txl.Var("G", txl.int32)
    NQ = txl.Var("NQ", txl.int32)
    GP = txl.Var("GP", txl.int32)
    TC = max(32, NB)
    RB = NB // 4

    @txl.kernel()
    def qsa_scores_tc(
        ik: txl.Tensor((G, 128), "bfloat16"),
        iq: txl.Tensor((NQ, 4, 128), "bfloat16"),
        sk: txl.Tensor((NQ, GP), "uint32"),
        G: G,
        NQ: NQ,
        GP: GP,
        P: "int32",
        r_sel0: "int32",
        n_mt: "int32",
        n_nt: "int32",
    ):
        a_map = txl.stack_alloca("tensormap", 1)
        b_map = txl.stack_alloca("tensormap", 1)
        txl.cu_tensor_map_encode_tiled(
            a_map, "bfloat16", 3, ik.data,
            64, G, 2,
            256, 128,
            64, 128, 2,
            1, 1, 1, 0, 3, 2, 0,
        )
        txl.cu_tensor_map_encode_tiled(
            b_map, "bfloat16", 3, iq.data,
            64, NQ * 4, 2,
            256, 128,
            64, NB, 2,
            1, 1, 1, 0, 3, 2, 0,
        )
        txl.device_entry(
            launch=_launch(n_mt * n_nt, 128, True),
            backend_config=CFG,
        )
        cta = txl.cta_id()
        warp = txl.warp_id()
        lane = txl.lane_id()
        mt = cta % n_mt
        nt = cta // n_mt

        smem = txl.smem_pool()
        mail = smem.alloc((1,), "uint32", align=4)
        full = txl.TMABar(smem, 1)
        full.init(1)
        done = txl.TCGen05Bar(smem, 1)
        done.init(1)
        smem.pool.move_base_to(1024)
        As = smem.alloc((256, 64), "bfloat16", swizzle=SW128)
        Bs = smem.alloc((2 * NB, 64), "bfloat16", swizzle=SW128)

        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                txl.address_of(mail[0]), txl.uint32(TC)
            )
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        txl.ptx.tcgen05.fence__after_thread_sync()
        tmem = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(tmem, mail.ptr_to([0]))
        txl.ptx.griddepcontrol.wait()
        _trigger()

        desc_i = txl.alloc_local((1,), "uint32")
        with txl.if_(warp == 0), txl.then_(), txl.if_(_elected()), txl.then_():
            full.arrive(0, tx_count=(128 + NB) * 256)
            bar = txl.cuda.cvta_generic_to_shared(full.ptr_to([0]))
            txl.ptx[TMA_3D](
                As.ptr_to(0, 0), txl.address_of(a_map),
                txl.int32(0), txl.cast(mt * 128, "int32"), txl.int32(0),
                bar, txl.uint64(EVICT_NORMAL),
            )
            txl.ptx[TMA_3D](
                Bs.ptr_to(0, 0), txl.address_of(b_map),
                txl.int32(0), txl.cast(nt * NB, "int32"), txl.int32(0),
                bar, txl.uint64(EVICT_LAST),
            )
            txl.cuda.tcgen05.encode_instr_descriptor(
                txl.address_of(desc_i[0]),
                d_dtype="float32",
                a_dtype="bfloat16",
                b_dtype="bfloat16",
                M=128,
                N=NB,
                K=16,
                trans_a=False,
                trans_b=False,
                n_cta_groups=1,
            )
            ad = txl.SmemDescriptor()
            ad.init(As.ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
            bd = txl.SmemDescriptor()
            bd.init(Bs.ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
            full.wait(0, 0)
            txl.ptx.tcgen05.fence__after_thread_sync()
            for c in range(2):
                for ki in range(4):
                    da = ad.desc + txl.uint64(c * 128 * 8 + 2 * ki)
                    db = bd.desc + txl.uint64(c * NB * 8 + 2 * ki)
                    acc = txl.ptx.pred(1) if (c or ki) else txl.ptx.pred(0)
                    txl.ptx[MMA_F16](
                        tmem, da, db, desc_i[0], _u32(0), _u32(0), _u32(0), _u32(0), acc
                    )
            done.arrive(0)

        g = mt * 128 + warp * 32 + lane
        rowbits = txl.shift_left(txl.cast(warp * 32, "uint32"), txl.uint32(16))
        regs = txl.alloc_local((32,), "float32")
        rl = txl.alloc_local((4,), "float32")
        sv = txl.local_scalar("float32")
        done.wait(0, 0)
        txl.ptx.tcgen05.fence__after_thread_sync()
        for ch in range((NB + 31) // 32):
            ncol = min(32, NB - ch * 32)
            if ncol == 32:
                txl.ptx[TMEM_LD32](*[regs[e] for e in range(32)], tmem + rowbits + txl.uint32(ch * 32))
            else:
                txl.ptx[TMEM_LD16](*[regs[e] for e in range(16)], tmem + rowbits + txl.uint32(ch * 32))
            txl.ptx.tcgen05.wait__ld.sync.aligned()
            for rr in range(ncol // 4):
                row = nt * RB + ch * 8 + rr
                for h in range(4):

                    txl.assign(
                        rl[h],
                        txl.reinterpret(
                            txl.max(txl.reinterpret(regs[4 * rr + h], ty="int32"), txl.int32(0)),
                            ty="float32",
                        ),
                    )
                txl.ptx["add.rn.f32"](sv, rl[0], rl[1])
                txl.ptx["add.rn.f32"](sv, sv, rl[2])
                txl.ptx["add.rn.f32"](sv, sv, rl[3])
                cnt = (P + r_sel0 + row + 1) >> 2
                with txl.if_((row < NQ) & (g < cnt)), txl.then_():
                    txl.ptx["st.global.u32"](sk.ptr_to([row, g]), txl.reinterpret(sv, ty="uint32"))

        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(TC))

    return qsa_scores_tc

NBIN = 4096
BSLOT = 64
BAND_BINS = 5
NCB = 32
CBW = NBIN // NCB

def _make_select_band(GPT):

    NS = txl.Var("NS", txl.int32)
    GP = txl.Var("GP", txl.int32)
    W = txl.Var("W", txl.int32)
    G = txl.Var("G", txl.int32)
    NN = txl.Var("NN", txl.int32)
    LPW = 32 // GPT
    GMAX = 512 * GPT
    NWMAX = GMAX // 32

    @txl.kernel()
    def qsa_select_band(
        sk: txl.Tensor((NS, GP), "uint32"),
        nrm: txl.Tensor((NN,), "float32"),
        ik: txl.Tensor((G, 128), "bfloat16"),
        iq: txl.Tensor((NS, 4, 128), "bfloat16"),
        sel: txl.Tensor((NS, W), "uint32"),
        NS: NS,
        GP: GP,
        W: W,
        G: G,
        NN: NN,
        P: "int32",
        r_sel0: "int32",
        K: "int32",
    ):
        txl.device_entry(
            launch=_launch(NS, 512, True),
            backend_config=CFG,
        )
        srow = txl.cta_id()
        tid = txl.thread_id()
        lane = tid & 31
        warp = tid >> 5
        lane_u = txl.cast(lane, "uint32")
        count = (P + r_sel0 + srow + 1) >> 2

        smem = txl.smem_pool()
        hist = smem.alloc((NBIN,), "uint32", align=16)
        coarse = smem.alloc((NCB,), "uint32", align=16)
        red = smem.alloc((8,), "uint32", align=16)
        smap = smem.alloc((NWMAX,), "uint32", align=16)
        qs = smem.alloc((544,), "float32", align=16)
        bent = smem.alloc((GMAX * 4,), "uint32", align=16)

        keys = txl.alloc_local((GPT,), "uint32", align=16)
        qb = txl.alloc_local((GPT,), "int32")
        mb = txl.alloc_local((GPT,), "uint32")
        c4 = txl.alloc_local((4,), "uint32", align=16)
        nq = txl.alloc_local((4,), "float32")
        kw = txl.alloc_local((8,), "uint32", align=16)
        hh = txl.alloc_local((4,), "float32")
        ll = txl.alloc_local((4,), "float32")
        qv = txl.alloc_local((4,), "float32")
        kh = txl.alloc_local((2,), "float32")
        kl = txl.alloc_local((2,), "float32")
        ev4 = txl.alloc_local((16,), "uint32", align=16)
        rv = txl.local_scalar("uint32")
        kmx = txl.local_scalar("uint32")
        nkv = txl.local_scalar("uint32")
        dummy = txl.local_scalar("uint32")
        tot = txl.local_scalar("uint32")
        xs = txl.local_scalar("uint32")
        ys = txl.local_scalar("uint32")
        abv = txl.local_scalar("uint32")
        msk = txl.local_scalar("uint32")
        cst = txl.local_scalar("uint32")
        lst = txl.local_scalar("uint32")
        bb = txl.local_scalar("int32")
        bbu = txl.local_scalar("uint32")
        above_b = txl.local_scalar("uint32")
        kbu = txl.local_scalar("uint32")
        bits = txl.local_scalar("uint32")
        w = txl.local_scalar("uint32")
        f = txl.local_scalar("float32")
        nqs = txl.local_scalar("float32")
        nqm8 = txl.local_scalar("float32")
        nkg = txl.local_scalar("float32")
        sig = txl.local_scalar("float32")
        tq = txl.local_scalar("float32")
        nq_ = txl.local_scalar("float32")
        ev = txl.local_scalar("float32")
        inv = txl.local_scalar("float32")
        prod = txl.local_scalar("float32")
        nband = txl.local_scalar("uint32")
        cw = txl.local_scalar("uint32")
        pc = txl.local_scalar("uint32")
        base = txl.local_scalar("uint32")
        hv = txl.local_scalar("uint32")
        xd = txl.local_scalar("float32")
        vh = txl.local_scalar("float32")
        vl = txl.local_scalar("float32")
        ph = txl.local_scalar("float32")
        pl = txl.local_scalar("float32")
        sh_ = txl.local_scalar("float32")
        sl_ = txl.local_scalar("float32")
        hi_ = txl.local_scalar("float32")
        lo_ = txl.local_scalar("float32")
        z_ = txl.local_scalar("float32")
        w_ = txl.local_scalar("float32")
        tu = txl.local_scalar("uint32")
        rank = txl.local_scalar("uint32")
        gj = txl.local_scalar("int32")
        mode = txl.local_scalar("int32")
        isin = txl.local_scalar("int32")
        isb = txl.local_scalar("int32")
        myk = txl.local_scalar("uint64")
        myg = txl.local_scalar("uint32")

        txl.ptx["st.shared.v4.b32"](hist.ptr_to([tid * 8]), _u32(0), _u32(0), _u32(0), _u32(0))
        txl.ptx["st.shared.v4.b32"](hist.ptr_to([tid * 8 + 4]), _u32(0), _u32(0), _u32(0), _u32(0))
        with txl.if_(tid < NCB), txl.then_():
            txl.ptx["st.shared.u32"](coarse.ptr_to([tid]), _u32(0))
        with txl.if_(tid < NWMAX), txl.then_():
            txl.ptx["st.shared.u32"](smap.ptr_to([tid]), _u32(0))
        with txl.if_(tid == 0), txl.then_():
            txl.ptx["st.shared.v4.b32"](red.ptr_to([0]), _u32(0), _u32(0), _u32(0), _u32(0))

        qh = tid >> 7
        qd0 = tid & 127
        txl.ptx["ld.global.u16"](w, iq.ptr_to([srow, qh, qd0]))
        for h in range(4):
            txl.ptx["ld.global.f32"](nq[h], nrm.ptr_to([srow * 4 + h]))
        txl.assign(kmx, txl.uint32(0))
        for i in range(GPT):
            g = tid * GPT + i
            txl.assign(nkv, txl.uint32(0))
            with txl.if_(g < G), txl.then_():
                txl.ptx["ld.global.b32"](nkv, nrm.ptr_to([NS * 4 + g]))
            txl.assign(kmx, txl.max(kmx, nkv))
        txl.assign(f, _bf_lo(w))
        txl.ptx["st.shared.f32"](qs.ptr_to([qd0 * 4 + qh + (qd0 >> 4) * 4]), f)
        txl.ptx["redux_sync.max.u32"](rv, kmx, _u32(FULL))
        txl.cuda.cta_sync()
        with txl.if_(lane == 0), txl.then_():
            txl.ptx["atom.shared.max.u32"](dummy, red.ptr_to([0]), rv)
        txl.cuda.cta_sync()
        txl.ptx["ld.shared.u32"](kmx, red.ptr_to([0]))
        txl.ptx["add.rp.f32"](nqs, nq[0], nq[1])
        txl.ptx["add.rp.f32"](nqs, nqs, nq[2])
        txl.ptx["add.rp.f32"](nqs, nqs, nq[3])
        txl.ptx["mul.rp.f32"](ev, txl.reinterpret(kmx, ty="float32"), nqs)
        txl.ptx["mul.rp.f32"](ev, ev, txl.float32(SCORE_C))
        txl.ptx["add.rp.f32"](ev, ev, txl.float32(ABS_SLACK))
        txl.assign(
            mode,
            txl.if_then_else(
                (kmx == txl.uint32(0)) | (nqs == txl.float32(0.0)) | (K == 0),
                txl.int32(1),
                txl.if_then_else(
                    txl.reinterpret(ev, ty="uint32") < txl.uint32(0x7E000000),
                    txl.int32(0),
                    txl.int32(2),
                ),
            ),
        )
        txl.ptx["mul.rn.f32"](
            nqm8, txl.max(txl.max(nq[0], nq[1]), txl.max(nq[2], nq[3])), txl.float32(8.0)
        )
        txl.ptx["mul.rn.f32"](inv, ev, txl.float32(0.5))
        txl.ptx["rcp.rn.f32"](inv, inv)

        txl.ptx.griddepcontrol.wait()
        _trigger()
        if GPT >= 4:

            for c in range(GPT // 4):
                txl.ptx["ld.global.v4.b32"](
                    keys[4 * c], keys[4 * c + 1], keys[4 * c + 2], keys[4 * c + 3],
                    sk.ptr_to([srow, tid * GPT + 4 * c]),
                )
        elif GPT == 2:
            txl.ptx["ld.global.v2.b32"](keys[0], keys[1], sk.ptr_to([srow, tid * 2]))
        else:
            txl.ptx["ld.global.b32"](keys[0], sk.ptr_to([srow, tid]))

        kk0 = txl.cast(K, "uint32")
        for i in range(GPT):
            txl.assign(qb[i], txl.int32(0))
        with txl.if_(mode == 0), txl.then_():
            for i in range(GPT):
                g = tid * GPT + i
                txl.ptx["mul.rn.f32"](prod, txl.reinterpret(keys[i], ty="float32"), inv)
                txl.assign(qb[i], txl.min(txl.cast(prod, "int32"), txl.int32(NBIN - 1)))
                with txl.if_(g < count), txl.then_():
                    txl.ptx["red.shared.add.u32"](hist.ptr_to([qb[i]]), _u32(1))
                    txl.ptx["red.shared.add.u32"](coarse.ptr_to([qb[i] // CBW]), _u32(1))
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            with txl.if_(mode == 0):
                with txl.then_():

                    txl.ptx["ld.shared.u32"](xs, coarse.ptr_to([lane]))
                    txl.assign(tot, xs)
                    for off in (1, 2, 4, 8, 16):
                        txl.ptx.shfl_sync.down.b32(ys, xs, _u32(off), _u32(31), _u32(FULL))
                        with txl.if_(lane + off < 32), txl.then_():
                            txl.assign(xs, xs + ys)
                    txl.ptx.vote_sync.ballot.b32(
                        msk, txl.ptx.pred(txl.cast((xs >= kk0) & (xs - tot < kk0), "uint32")), _u32(FULL)
                    )
                    txl.ptx["bfind.u32"](cst, msk)
                    txl.ptx.shfl_sync.idx.b32(abv, xs - tot, cst, _u32(31), _u32(FULL))

                    cbase = txl.cast(cst, "int32") * CBW + lane * 4
                    txl.ptx["ld.shared.v4.b32"](c4[0], c4[1], c4[2], c4[3], hist.ptr_to([cbase]))
                    txl.assign(tot, (c4[0] + c4[1]) + (c4[2] + c4[3]))
                    txl.assign(xs, tot)
                    for off in (1, 2, 4, 8, 16):
                        txl.ptx.shfl_sync.down.b32(ys, xs, _u32(off), _u32(31), _u32(FULL))
                        with txl.if_(lane + off < 32), txl.then_():
                            txl.assign(xs, xs + ys)
                    txl.assign(abv, abv + xs - tot)
                    txl.ptx.vote_sync.ballot.b32(
                        msk, txl.ptx.pred(txl.cast((abv < kk0) & (kk0 <= abv + tot), "uint32")), _u32(FULL)
                    )
                    txl.ptx["bfind.u32"](lst, msk)
                    txl.assign(bb, txl.int32(0))
                    txl.assign(above_b, txl.uint32(0))
                    for jj in range(3, -1, -1):
                        with txl.if_((abv < kk0) & (kk0 <= abv + c4[jj])), txl.then_():
                            txl.assign(bb, cbase + jj)
                            txl.assign(above_b, abv)
                        txl.assign(abv, abv + c4[jj])
                    txl.ptx.shfl_sync.idx.b32(bbu, txl.cast(bb, "uint32"), lst, _u32(31), _u32(FULL))
                    txl.ptx.shfl_sync.idx.b32(above_b, above_b, lst, _u32(31), _u32(FULL))

                    bnext = txl.cast(bbu, "int32") + lane
                    txl.assign(hv, txl.uint32(0))
                    with txl.if_((lane >= 1) & (lane <= BAND_BINS) & (bnext < NBIN)), txl.then_():
                        txl.ptx["ld.shared.u32"](hv, hist.ptr_to([bnext]))
                    txl.ptx["redux_sync.add.u32"](xs, hv, _u32(FULL))
                    with txl.if_(lane == 0), txl.then_():
                        txl.ptx["st.shared.v2.b32"](red.ptr_to([2]), bbu, kk0 - (above_b - xs))
                with txl.else_():
                    with txl.if_(lane == 0), txl.then_():
                        txl.ptx["st.shared.v2.b32"](red.ptr_to([2]), _u32(0), kk0)
        txl.cuda.cta_sync()

        txl.ptx["ld.shared.v2.b32"](bbu, kbu, red.ptr_to([2]))
        txl.assign(bb, txl.cast(bbu, "int32"))
        txl.assign(bits, txl.uint32(0))
        txl.assign(cw, txl.uint32(0))
        for i in range(GPT):
            g = tid * GPT + i
            valid = g < count
            txl.assign(
                isin,
                txl.if_then_else(
                    valid & (((mode == 0) & (qb[i] > bb + BAND_BINS)) | ((mode == 1) & (g < K))),
                    txl.int32(1),
                    txl.int32(0),
                ),
            )
            txl.assign(
                isb,
                txl.if_then_else(
                    valid
                    & ((mode == 2) | ((mode == 0) & (qb[i] >= bb - BAND_BINS) & (qb[i] <= bb + BAND_BINS))),
                    txl.int32(1),
                    txl.int32(0),
                ),
            )
            txl.assign(bits, txl.bitwise_or(bits, txl.shift_left(txl.cast(isin, "uint32"), txl.uint32(i))))
            txl.ptx.vote_sync.ballot.b32(mb[i], txl.ptx.pred(txl.cast(isb, "uint32")), _u32(FULL))
            txl.ptx["popc.b32"](pc, mb[i])
            txl.assign(cw, cw + pc)
        with txl.if_(bits != txl.uint32(0)), txl.then_():
            txl.ptx["red.shared.or.b32"](
                smap.ptr_to([tid // LPW]), txl.shift_left(bits, txl.cast((tid % LPW) * GPT, "uint32"))
            )
        txl.assign(base, txl.uint32(0))
        with txl.if_((lane == 0) & (cw != txl.uint32(0))), txl.then_():
            txl.ptx["atom.shared.add.u32"](base, red.ptr_to([1]), cw)
        txl.ptx.shfl_sync.idx.b32(base, base, _u32(0), _u32(31), _u32(FULL))
        ltm = txl.shift_left(txl.uint32(1), lane_u) - txl.uint32(1)
        for i in range(GPT):
            g = tid * GPT + i
            txl.ptx["popc.b32"](pc, txl.bitwise_and(mb[i], ltm))
            with txl.if_(txl.bitwise_and(mb[i], txl.shift_left(txl.uint32(1), lane_u)) != txl.uint32(0)), txl.then_():
                txl.ptx["st.shared.u32"](bent.ptr_to([txl.cast(base + pc, "int32") * 4 + 2]), txl.cast(g, "uint32"))
                txl.ptx["prefetch.global.L1"](ik.ptr_to([g, 0]))
                txl.ptx["prefetch.global.L1"](ik.ptr_to([g, 64]))
            txl.ptx["popc.b32"](pc, mb[i])
            txl.assign(base, base + pc)
        txl.cuda.cta_sync()
        txl.ptx["ld.shared.u32"](nband, red.ptr_to([1]))
        nb_i = txl.cast(nband, "int32")

        slot = tid >> 3
        part = tid & 7
        odd = part & 1
        s2 = (part >> 1) & 1
        with txl.serial((nb_i + BSLOT - 1) // BSLOT) as rd:
            j = rd * BSLOT + slot
            with txl.if_(rd * BSLOT + warp * 4 < nb_i), txl.then_():
                for h in range(4):
                    txl.assign(hh[h], txl.float32(0.0))
                    txl.assign(ll[h], txl.float32(0.0))
                with txl.if_(j < nb_i), txl.then_():
                    txl.ptx["ld.shared.s32"](gj, bent.ptr_to([j * 4 + 2]))
                    txl.ptx["ld.global.v4.b32"](kw[0], kw[1], kw[2], kw[3], ik.ptr_to([gj, part * 16]))
                    txl.ptx["ld.global.v4.b32"](kw[4], kw[5], kw[6], kw[7], ik.ptr_to([gj, part * 16 + 8]))
                    txl.ptx["ld.global.f32"](nkg, nrm.ptr_to([NS * 4 + gj]))
                    txl.ptx["mul.rp.f32"](sig, nkg, nqm8)
                    _pow2_ceil(sig, sig)
                    for m in range(16):
                        wsel = kw[m // 2]
                        txl.assign(xd, _bf_lo(wsel) if m % 2 == 0 else _bf_hi(wsel))
                        txl.ptx["ld.shared.v4.f32"](
                            qv[0], qv[1], qv[2], qv[3], qs.ptr_to([(part * 16 + m) * 4 + part * 4])
                        )
                        for h in range(4):
                            _split_acc(hh[h], ll[h], xd, qv[h], sig, tq, nq_)

                for c in range(2):
                    _shfl_xor_f(ph, txl.if_then_else(odd == 1, hh[c], hh[2 + c]), 1, tu)
                    _shfl_xor_f(pl, txl.if_then_else(odd == 1, ll[c], ll[2 + c]), 1, tu)
                    txl.ptx["add.rn.f32"](kh[c], txl.if_then_else(odd == 1, hh[2 + c], hh[c]), ph)
                    txl.ptx["add.rn.f32"](kl[c], txl.if_then_else(odd == 1, ll[2 + c], ll[c]), pl)

                _shfl_xor_f(ph, txl.if_then_else(s2 == 1, kh[0], kh[1]), 2, tu)
                _shfl_xor_f(pl, txl.if_then_else(s2 == 1, kl[0], kl[1]), 2, tu)
                txl.ptx["add.rn.f32"](vh, txl.if_then_else(s2 == 1, kh[1], kh[0]), ph)
                txl.ptx["add.rn.f32"](vl, txl.if_then_else(s2 == 1, kl[1], kl[0]), pl)

                _shfl_xor_f(ph, vh, 4, tu)
                _shfl_xor_f(pl, vl, 4, tu)
                txl.ptx["add.rn.f32"](vh, vh, ph)
                txl.ptx["add.rn.f32"](vl, vl, pl)

                txl.ptx["add.rn.f32"](w_, vh, vl)
                txl.assign(vh, txl.if_then_else(w_ > txl.float32(0.0), vh, txl.float32(0.0)))
                txl.assign(vl, txl.if_then_else(w_ > txl.float32(0.0), vl, txl.float32(0.0)))

                gl = txl.cast(lane & 24, "uint32")
                txl.assign(sh_, vh)
                txl.assign(sl_, vl)
                for src in (2, 1, 3):
                    _shfl_idx_f(ph, vh, gl + _u32(src), tu)
                    _shfl_idx_f(pl, vl, gl + _u32(src), tu)
                    txl.ptx["add.rn.f32"](sh_, sh_, ph)
                    txl.ptx["add.rn.f32"](sl_, sl_, pl)
                _two_sum(hi_, lo_, sh_, sl_, z_, w_)
                txl.ptx["add.rn.f32"](lo_, lo_, txl.float32(0.0))
                with txl.if_((part == 0) & (j < nb_i)), txl.then_():

                    txl.ptx["st.shared.v2.b32"](bent.ptr_to([j * 4]), _key_lo(lo_), _fbits(hi_))
        txl.cuda.cta_sync()

        with txl.serial((nb_i + 511) // 512) as er:
            e = er * 512 + tid
            with txl.if_(e < nb_i), txl.then_():
                txl.ptx["ld.shared.v4.b32"](ev4[0], ev4[1], ev4[2], ev4[3], bent.ptr_to([e * 4]))
                txl.assign(
                    myk,
                    txl.bitwise_or(
                        txl.shift_left(txl.cast(ev4[1], "uint64"), txl.uint64(32)),
                        txl.cast(ev4[0], "uint64"),
                    ),
                )
                txl.assign(myg, ev4[2])
                txl.assign(rank, txl.uint32(0))
                with txl.serial((nb_i + 3) // 4) as m4:
                    for u4 in range(4):
                        txl.ptx["ld.shared.v4.b32"](
                            ev4[4 * u4], ev4[4 * u4 + 1], ev4[4 * u4 + 2], ev4[4 * u4 + 3],
                            bent.ptr_to([(m4 * 4 + u4) * 4]),
                        )
                    for u4 in range(4):
                        ku = txl.bitwise_or(
                            txl.shift_left(txl.cast(ev4[4 * u4 + 1], "uint64"), txl.uint64(32)),
                            txl.cast(ev4[4 * u4], "uint64"),
                        )
                        beats = (m4 * 4 + u4 < nb_i) & (
                            (ku > myk) | ((ku == myk) & (ev4[4 * u4 + 2] < myg))
                        )
                        txl.assign(rank, rank + txl.cast(beats, "uint32"))
                with txl.if_(rank < kbu), txl.then_():
                    txl.ptx["red.shared.or.b32"](
                        smap.ptr_to([txl.cast(myg >> txl.uint32(5), "int32")]),
                        txl.shift_left(txl.uint32(1), txl.bitwise_and(myg, txl.uint32(31))),
                    )
        txl.cuda.cta_sync()
        with txl.if_(tid < W), txl.then_():
            txl.ptx["ld.shared.u32"](hv, smap.ptr_to([tid]))
            txl.ptx["st.global.u32"](sel.ptr_to([srow, tid]), hv)

    return qsa_select_band

CSEL_CR = 8
CSEL_EARLY_MAX_CL = 4

def _make_csel(GPT, CR, dbg):

    NS = txl.Var("NS", txl.int32)
    GP = txl.Var("GP", txl.int32)
    W = txl.Var("W", txl.int32)
    G = txl.Var("G", txl.int32)
    NN = txl.Var("NN", txl.int32)
    LPW = 32 // GPT
    GMAX = 512 * GPT
    NWMAX = GMAX // 32
    NTN = CR // 2

    @txl.kernel()
    def qsa_csel(
        sk: txl.Tensor((NS, GP), "uint32"),
        nrm: txl.Tensor((NN,), "float32"),
        ik: txl.Tensor((G, 128), "bfloat16"),
        iq: txl.Tensor((NS, 4, 128), "bfloat16"),
        sel: txl.Tensor((NS, W), "uint32"),
        NS: NS,
        GP: GP,
        W: W,
        G: G,
        NN: NN,
        P: "int32",
        r_sel0: "int32",
        K: "int32",
        NCL: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=(CR, NCL),
                block=512,
                cluster=(CR, 1),
                programmatic_stream_serialization=True,
            ),
            backend_config=CFG,
        )

        crank = txl.local_scalar("int32", init=txl.cast(txl.cuda.block_idx("x"), "int32"))
        cl = txl.local_scalar("int32", init=txl.cast(txl.cuda.block_idx("y"), "int32"))
        srow = cl * CR + crank
        row_ok = srow < NS
        tid = txl.thread_id()
        lane = tid & 31
        warp = tid >> 5
        lane_u = txl.cast(lane, "uint32")
        count = (P + r_sel0 + srow + 1) >> 2

        cmax = (P + r_sel0 + txl.min(cl * CR + CR - 1, NS - 1) + 1) >> 2
        NT = (cmax + 15) >> 4

        smem = txl.smem_pool()
        hist = smem.alloc((NBIN,), "uint32", align=16)
        coarse = smem.alloc((NCB,), "uint32", align=16)
        red = smem.alloc((8,), "uint32", align=16)
        smap = smem.alloc((NWMAX,), "uint32", align=16)
        qs = smem.alloc((544,), "float32", align=16)
        bent = smem.alloc((GMAX * 4,), "uint32", align=16)
        scs = smem.alloc((GMAX,), "float32", align=16)
        rbar = smem.alloc((2,), "uint64", align=16)

        qsm = smem.alloc((CR * 4 * 64,), "uint32", align=16)

        keys = txl.alloc_local((GPT,), "uint32", align=16)
        qb = txl.alloc_local((GPT,), "int32")
        mb = txl.alloc_local((GPT,), "uint32")
        c4 = txl.alloc_local((4,), "uint32", align=16)
        nq = txl.alloc_local((4,), "float32")
        kw = txl.alloc_local((8,), "uint32", align=16)
        hh = txl.alloc_local((4,), "float32")
        ll = txl.alloc_local((4,), "float32")
        qv = txl.alloc_local((4,), "float32")
        kh = txl.alloc_local((2,), "float32")
        kl = txl.alloc_local((2,), "float32")
        ev4 = txl.alloc_local((16,), "uint32", align=16)
        rv = txl.local_scalar("uint32")
        kmx = txl.local_scalar("uint32")
        nkv = txl.local_scalar("uint32")
        dummy = txl.local_scalar("uint32")
        tot = txl.local_scalar("uint32")
        xs = txl.local_scalar("uint32")
        ys = txl.local_scalar("uint32")
        abv = txl.local_scalar("uint32")
        msk = txl.local_scalar("uint32")
        cst = txl.local_scalar("uint32")
        lst = txl.local_scalar("uint32")
        bb = txl.local_scalar("int32")
        bbu = txl.local_scalar("uint32")
        above_b = txl.local_scalar("uint32")
        kbu = txl.local_scalar("uint32")
        bits = txl.local_scalar("uint32")
        w = txl.local_scalar("uint32")
        f = txl.local_scalar("float32")
        nqs = txl.local_scalar("float32")
        nqm8 = txl.local_scalar("float32")
        nkg = txl.local_scalar("float32")
        sig = txl.local_scalar("float32")
        tq = txl.local_scalar("float32")
        nq_ = txl.local_scalar("float32")
        ev = txl.local_scalar("float32")
        inv = txl.local_scalar("float32")
        prod = txl.local_scalar("float32")
        nband = txl.local_scalar("uint32")
        cw = txl.local_scalar("uint32")
        pc = txl.local_scalar("uint32")
        base = txl.local_scalar("uint32")
        hv = txl.local_scalar("uint32")
        xd = txl.local_scalar("float32")
        vh = txl.local_scalar("float32")
        vl = txl.local_scalar("float32")
        ph = txl.local_scalar("float32")
        pl = txl.local_scalar("float32")
        sh_ = txl.local_scalar("float32")
        sl_ = txl.local_scalar("float32")
        hi_ = txl.local_scalar("float32")
        lo_ = txl.local_scalar("float32")
        z_ = txl.local_scalar("float32")
        w_ = txl.local_scalar("float32")
        tu = txl.local_scalar("uint32")
        rank = txl.local_scalar("uint32")
        gj = txl.local_scalar("int32")
        mode = txl.local_scalar("int32")
        isin = txl.local_scalar("int32")
        isb = txl.local_scalar("int32")
        myk = txl.local_scalar("uint64")
        myg = txl.local_scalar("uint32")

        ra = txl.alloc_local((16,), "uint32", align=16)
        rb = txl.alloc_local((16,), "uint32", align=16)
        qf = txl.alloc_local((16,), "uint32", align=16)
        mac = txl.alloc_local((4 * NTN,), "float32")
        va = txl.local_scalar("float32")
        vb = txl.local_scalar("float32")
        pva = txl.local_scalar("float32")
        pvb = txl.local_scalar("float32")
        tu2 = txl.local_scalar("uint32")
        raddr = txl.local_scalar("uint32")
        rmb = txl.local_scalar("uint32")
        nkr = txl.alloc_local((GPT,), "uint32", align=16)
        qch = txl.alloc_local((4,), "uint32", align=16)

        txl.ptx["st.shared.v4.b32"](hist.ptr_to([tid * 8]), _u32(0), _u32(0), _u32(0), _u32(0))
        txl.ptx["st.shared.v4.b32"](hist.ptr_to([tid * 8 + 4]), _u32(0), _u32(0), _u32(0), _u32(0))
        with txl.if_(tid < NCB), txl.then_():
            txl.ptx["st.shared.u32"](coarse.ptr_to([tid]), _u32(0))
        with txl.if_(tid < NWMAX), txl.then_():
            txl.ptx["st.shared.u32"](smap.ptr_to([tid]), _u32(0))
        with txl.if_(tid == 0), txl.then_():
            txl.ptx["st.shared.v4.b32"](red.ptr_to([0]), _u32(0), _u32(0), _u32(0), _u32(0))

        with txl.if_(tid == 0), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(rbar.ptr_to([0]), txl.uint32(1))
        txl.ptx.fence.mbarrier_init.release.cluster()

        txl.ptx.barrier.cluster.arrive.relaxed()
        txl.ptx.barrier.cluster.wait()

        txl.ptx.griddepcontrol.wait()
        _trigger()
        with txl.if_(row_ok & (tid == 0)), txl.then_():
            txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                rbar.ptr_to([0]), txl.cast(NT * 64, "uint32")
            )

        assert CR * 4 * 16 == 512
        qh = tid >> 7
        qd0 = tid & 127
        qn = lane >> 2
        qc = lane & 3
        NIT = (NT + 16 * CR - 1) // (16 * CR)
        t0 = crank + CR * warp

        def load_tile(t):
            ga = txl.min(t * 16 + qn, cmax - 1)
            gb = txl.min(t * 16 + qn + 8, cmax - 1)
            for jj in range(4):
                txl.ptx["ld.global.v4.b32"](
                    ra[4 * jj], ra[4 * jj + 1], ra[4 * jj + 2], ra[4 * jj + 3],
                    ik.ptr_to([ga, (jj * 4 + qc) * 8]),
                )
                txl.ptx["ld.global.v4.b32"](
                    rb[4 * jj], rb[4 * jj + 1], rb[4 * jj + 2], rb[4 * jj + 3],
                    ik.ptr_to([gb, (jj * 4 + qc) * 8]),
                )

        def score_tile(t):

            for e in range(4 * NTN):
                txl.assign(mac[e], txl.float32(0.0))
            for jj in range(4):
                for nt in range(NTN):
                    col = 8 * nt + qn
                    txl.ptx["ld.shared.v4.b32"](
                        qf[4 * nt], qf[4 * nt + 1], qf[4 * nt + 2], qf[4 * nt + 3],
                        qsm.ptr_to([col * 64 + 4 * ((((jj & 1) << 2) | qc) ^ ((col & 1) << 2)) + 32 * (jj >> 1)]),
                    )

                for u in range(2):
                    s = 2 * jj + u
                    for nt in range(NTN):
                        txl.ptx[MMA_SYNC](
                            mac[4 * nt], mac[4 * nt + 1], mac[4 * nt + 2], mac[4 * nt + 3],
                            ra[2 * s], rb[2 * s], ra[2 * s + 1], rb[2 * s + 1],
                            qf[4 * nt + 2 * u], qf[4 * nt + 2 * u + 1],
                            mac[4 * nt], mac[4 * nt + 1], mac[4 * nt + 2], mac[4 * nt + 3],
                        )
            for nt in range(NTN):

                txl.assign(va, txl.max(mac[4 * nt], txl.float32(0.0)) + txl.max(mac[4 * nt + 1], txl.float32(0.0)))
                txl.assign(vb, txl.max(mac[4 * nt + 2], txl.float32(0.0)) + txl.max(mac[4 * nt + 3], txl.float32(0.0)))
                _shfl_xor_f(pva, va, 1, tu2)
                _shfl_xor_f(pvb, vb, 1, tu2)
                txl.assign(va, va + pva)
                txl.assign(vb, vb + pvb)
                dl = 2 * nt + (qc >> 1)
                with txl.if_(((qc & 1) == 0) & (cl * CR + dl < NS)), txl.then_():
                    txl.ptx.mapa.shared__cluster.u32(
                        rmb, txl.cuda.cvta_generic_to_shared(rbar.ptr_to([0])), txl.cast(dl, "uint32")
                    )
                    txl.ptx.mapa.shared__cluster.u32(
                        raddr, txl.cuda.cvta_generic_to_shared(scs.ptr_to([t * 16 + qn])),
                        txl.cast(dl, "uint32"),
                    )
                    txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.f32(raddr, va, rmb)
                    txl.ptx.mapa.shared__cluster.u32(
                        raddr, txl.cuda.cvta_generic_to_shared(scs.ptr_to([t * 16 + qn + 8])),
                        txl.cast(dl, "uint32"),
                    )
                    txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.f32(raddr, vb, rmb)

        with txl.if_(t0 < NT), txl.then_():
            load_tile(t0)
        qcol = tid >> 4
        qrow = cl * CR + (qcol >> 2)
        for e in range(4):
            txl.assign(qch[e], _u32(0))
        with txl.if_(qrow < NS), txl.then_():
            txl.ptx["ld.global.v4.b32"](
                qch[0], qch[1], qch[2], qch[3], iq.ptr_to([qrow, qcol & 3, (tid & 15) * 8])
            )
        for i in range(GPT):
            txl.assign(nkr[i], txl.uint32(0))
            with txl.if_(tid * GPT + i < G), txl.then_():
                txl.ptx["ld.global.b32"](nkr[i], nrm.ptr_to([NS * 4 + tid * GPT + i]))
        txl.assign(w, txl.uint32(0))
        for h in range(4):
            txl.assign(nq[h], txl.float32(0.0))
        with txl.if_(row_ok), txl.then_():
            txl.ptx["ld.global.u16"](w, iq.ptr_to([srow, qh, qd0]))
            for h in range(4):
                txl.ptx["ld.global.f32"](nq[h], nrm.ptr_to([srow * 4 + h]))
        c16s = tid & 15
        txl.ptx["st.shared.v4.b32"](
            qsm.ptr_to([qcol * 64 + 4 * ((c16s & 8) | ((c16s & 7) ^ ((qcol & 1) << 2)))]),
            qch[0], qch[1], qch[2], qch[3],
        )
        txl.cuda.cta_sync()

        with txl.if_(t0 < NT), txl.then_():
            score_tile(t0)
        with txl.serial(NIT - 1) as it:
            t = crank + CR * (warp + 16 * (it + 1))
            with txl.if_(t < NT), txl.then_():
                load_tile(t)
                score_tile(t)
        txl.assign(kmx, txl.uint32(0))
        for i in range(GPT):
            txl.assign(kmx, txl.max(kmx, nkr[i]))

        with txl.if_(row_ok), txl.then_():
            txl.assign(f, _bf_lo(w))
            txl.ptx["st.shared.f32"](qs.ptr_to([qd0 * 4 + qh + (qd0 >> 4) * 4]), f)
            txl.ptx["redux_sync.max.u32"](rv, kmx, _u32(FULL))
            txl.cuda.cta_sync()
            with txl.if_(lane == 0), txl.then_():
                txl.ptx["atom.shared.max.u32"](dummy, red.ptr_to([0]), rv)
            txl.cuda.cta_sync()
            txl.ptx["ld.shared.u32"](kmx, red.ptr_to([0]))
            txl.ptx["add.rp.f32"](nqs, nq[0], nq[1])
            txl.ptx["add.rp.f32"](nqs, nqs, nq[2])
            txl.ptx["add.rp.f32"](nqs, nqs, nq[3])
            txl.ptx["mul.rp.f32"](ev, txl.reinterpret(kmx, ty="float32"), nqs)
            txl.ptx["mul.rp.f32"](ev, ev, txl.float32(SCORE_C))
            txl.ptx["add.rp.f32"](ev, ev, txl.float32(ABS_SLACK))
            txl.assign(
                mode,
                txl.if_then_else(
                    (kmx == txl.uint32(0)) | (nqs == txl.float32(0.0)) | (K == 0),
                    txl.int32(1),
                    txl.if_then_else(
                        txl.reinterpret(ev, ty="uint32") < txl.uint32(0x7E000000),
                        txl.int32(0),
                        txl.int32(2),
                    ),
                ),
            )
            txl.ptx["mul.rn.f32"](
                nqm8, txl.max(txl.max(nq[0], nq[1]), txl.max(nq[2], nq[3])), txl.float32(8.0)
            )
            txl.ptx["mul.rn.f32"](inv, ev, txl.float32(0.5))
            txl.ptx["rcp.rn.f32"](inv, inv)

            txl.cuda.mbarrier_wait(rbar.ptr_to([0]), txl.int32(0))
            if GPT >= 4:

                for c in range(GPT // 4):
                    txl.ptx["ld.shared.v4.b32"](
                        keys[4 * c], keys[4 * c + 1], keys[4 * c + 2], keys[4 * c + 3],
                        scs.ptr_to([tid * GPT + 4 * c]),
                    )
            elif GPT == 2:
                txl.ptx["ld.shared.v2.b32"](keys[0], keys[1], scs.ptr_to([tid * 2]))
            else:
                txl.ptx["ld.shared.b32"](keys[0], scs.ptr_to([tid]))
            if dbg:
                for i in range(GPT):
                    with txl.if_(tid * GPT + i < GP), txl.then_():
                        txl.ptx["st.global.u32"](sk.ptr_to([srow, tid * GPT + i]), keys[i])

            kk0 = txl.cast(K, "uint32")
            for i in range(GPT):
                txl.assign(qb[i], txl.int32(0))
            with txl.if_(mode == 0), txl.then_():
                for i in range(GPT):
                    g = tid * GPT + i
                    txl.ptx["mul.rn.f32"](prod, txl.reinterpret(keys[i], ty="float32"), inv)
                    txl.assign(qb[i], txl.min(txl.cast(prod, "int32"), txl.int32(NBIN - 1)))
                    with txl.if_(g < count), txl.then_():
                        txl.ptx["red.shared.add.u32"](hist.ptr_to([qb[i]]), _u32(1))
                        txl.ptx["red.shared.add.u32"](coarse.ptr_to([qb[i] // CBW]), _u32(1))
            txl.cuda.cta_sync()
            with txl.if_(warp == 0), txl.then_():
                with txl.if_(mode == 0):
                    with txl.then_():

                        txl.ptx["ld.shared.u32"](xs, coarse.ptr_to([lane]))
                        txl.assign(tot, xs)
                        for off in (1, 2, 4, 8, 16):
                            txl.ptx.shfl_sync.down.b32(ys, xs, _u32(off), _u32(31), _u32(FULL))
                            with txl.if_(lane + off < 32), txl.then_():
                                txl.assign(xs, xs + ys)
                        txl.ptx.vote_sync.ballot.b32(
                            msk, txl.ptx.pred(txl.cast((xs >= kk0) & (xs - tot < kk0), "uint32")), _u32(FULL)
                        )
                        txl.ptx["bfind.u32"](cst, msk)
                        txl.ptx.shfl_sync.idx.b32(abv, xs - tot, cst, _u32(31), _u32(FULL))

                        cbase = txl.cast(cst, "int32") * CBW + lane * 4
                        txl.ptx["ld.shared.v4.b32"](c4[0], c4[1], c4[2], c4[3], hist.ptr_to([cbase]))
                        txl.assign(tot, (c4[0] + c4[1]) + (c4[2] + c4[3]))
                        txl.assign(xs, tot)
                        for off in (1, 2, 4, 8, 16):
                            txl.ptx.shfl_sync.down.b32(ys, xs, _u32(off), _u32(31), _u32(FULL))
                            with txl.if_(lane + off < 32), txl.then_():
                                txl.assign(xs, xs + ys)
                        txl.assign(abv, abv + xs - tot)
                        txl.ptx.vote_sync.ballot.b32(
                            msk, txl.ptx.pred(txl.cast((abv < kk0) & (kk0 <= abv + tot), "uint32")), _u32(FULL)
                        )
                        txl.ptx["bfind.u32"](lst, msk)
                        txl.assign(bb, txl.int32(0))
                        txl.assign(above_b, txl.uint32(0))
                        for jj in range(3, -1, -1):
                            with txl.if_((abv < kk0) & (kk0 <= abv + c4[jj])), txl.then_():
                                txl.assign(bb, cbase + jj)
                                txl.assign(above_b, abv)
                            txl.assign(abv, abv + c4[jj])
                        txl.ptx.shfl_sync.idx.b32(bbu, txl.cast(bb, "uint32"), lst, _u32(31), _u32(FULL))
                        txl.ptx.shfl_sync.idx.b32(above_b, above_b, lst, _u32(31), _u32(FULL))

                        bnext = txl.cast(bbu, "int32") + lane
                        txl.assign(hv, txl.uint32(0))
                        with txl.if_((lane >= 1) & (lane <= BAND_BINS) & (bnext < NBIN)), txl.then_():
                            txl.ptx["ld.shared.u32"](hv, hist.ptr_to([bnext]))
                        txl.ptx["redux_sync.add.u32"](xs, hv, _u32(FULL))
                        with txl.if_(lane == 0), txl.then_():
                            txl.ptx["st.shared.v2.b32"](red.ptr_to([2]), bbu, kk0 - (above_b - xs))
                    with txl.else_():
                        with txl.if_(lane == 0), txl.then_():
                            txl.ptx["st.shared.v2.b32"](red.ptr_to([2]), _u32(0), kk0)
            txl.cuda.cta_sync()

            txl.ptx["ld.shared.v2.b32"](bbu, kbu, red.ptr_to([2]))
            txl.assign(bb, txl.cast(bbu, "int32"))
            txl.assign(bits, txl.uint32(0))
            txl.assign(cw, txl.uint32(0))
            for i in range(GPT):
                g = tid * GPT + i
                valid = g < count
                txl.assign(
                    isin,
                    txl.if_then_else(
                        valid & (((mode == 0) & (qb[i] > bb + BAND_BINS)) | ((mode == 1) & (g < K))),
                        txl.int32(1),
                        txl.int32(0),
                    ),
                )
                txl.assign(
                    isb,
                    txl.if_then_else(
                        valid
                        & ((mode == 2) | ((mode == 0) & (qb[i] >= bb - BAND_BINS) & (qb[i] <= bb + BAND_BINS))),
                        txl.int32(1),
                        txl.int32(0),
                    ),
                )
                txl.assign(bits, txl.bitwise_or(bits, txl.shift_left(txl.cast(isin, "uint32"), txl.uint32(i))))
                txl.ptx.vote_sync.ballot.b32(mb[i], txl.ptx.pred(txl.cast(isb, "uint32")), _u32(FULL))
                txl.ptx["popc.b32"](pc, mb[i])
                txl.assign(cw, cw + pc)
            with txl.if_(bits != txl.uint32(0)), txl.then_():
                txl.ptx["red.shared.or.b32"](
                    smap.ptr_to([tid // LPW]), txl.shift_left(bits, txl.cast((tid % LPW) * GPT, "uint32"))
                )
            txl.assign(base, txl.uint32(0))
            with txl.if_((lane == 0) & (cw != txl.uint32(0))), txl.then_():
                txl.ptx["atom.shared.add.u32"](base, red.ptr_to([1]), cw)
            txl.ptx.shfl_sync.idx.b32(base, base, _u32(0), _u32(31), _u32(FULL))
            ltm = txl.shift_left(txl.uint32(1), lane_u) - txl.uint32(1)
            for i in range(GPT):
                g = tid * GPT + i
                txl.ptx["popc.b32"](pc, txl.bitwise_and(mb[i], ltm))
                with txl.if_(txl.bitwise_and(mb[i], txl.shift_left(txl.uint32(1), lane_u)) != txl.uint32(0)), txl.then_():
                    txl.ptx["st.shared.u32"](bent.ptr_to([txl.cast(base + pc, "int32") * 4 + 2]), txl.cast(g, "uint32"))
                    txl.ptx["prefetch.global.L1"](ik.ptr_to([g, 0]))
                    txl.ptx["prefetch.global.L1"](ik.ptr_to([g, 64]))
                txl.ptx["popc.b32"](pc, mb[i])
                txl.assign(base, base + pc)
            txl.cuda.cta_sync()
            txl.ptx["ld.shared.u32"](nband, red.ptr_to([1]))
            nb_i = txl.cast(nband, "int32")

            slot = tid >> 3
            part = tid & 7
            odd = part & 1
            s2 = (part >> 1) & 1
            with txl.serial((nb_i + BSLOT - 1) // BSLOT) as rd:
                j = rd * BSLOT + slot
                with txl.if_(rd * BSLOT + warp * 4 < nb_i), txl.then_():
                    for h in range(4):
                        txl.assign(hh[h], txl.float32(0.0))
                        txl.assign(ll[h], txl.float32(0.0))
                    with txl.if_(j < nb_i), txl.then_():
                        txl.ptx["ld.shared.s32"](gj, bent.ptr_to([j * 4 + 2]))
                        txl.ptx["ld.global.v4.b32"](kw[0], kw[1], kw[2], kw[3], ik.ptr_to([gj, part * 16]))
                        txl.ptx["ld.global.v4.b32"](kw[4], kw[5], kw[6], kw[7], ik.ptr_to([gj, part * 16 + 8]))
                        txl.ptx["ld.global.f32"](nkg, nrm.ptr_to([NS * 4 + gj]))
                        txl.ptx["mul.rp.f32"](sig, nkg, nqm8)
                        _pow2_ceil(sig, sig)
                        for m in range(16):
                            wsel = kw[m // 2]
                            txl.assign(xd, _bf_lo(wsel) if m % 2 == 0 else _bf_hi(wsel))
                            txl.ptx["ld.shared.v4.f32"](
                                qv[0], qv[1], qv[2], qv[3], qs.ptr_to([(part * 16 + m) * 4 + part * 4])
                            )
                            for h in range(4):
                                _split_acc(hh[h], ll[h], xd, qv[h], sig, tq, nq_)

                    for c in range(2):
                        _shfl_xor_f(ph, txl.if_then_else(odd == 1, hh[c], hh[2 + c]), 1, tu)
                        _shfl_xor_f(pl, txl.if_then_else(odd == 1, ll[c], ll[2 + c]), 1, tu)
                        txl.ptx["add.rn.f32"](kh[c], txl.if_then_else(odd == 1, hh[2 + c], hh[c]), ph)
                        txl.ptx["add.rn.f32"](kl[c], txl.if_then_else(odd == 1, ll[2 + c], ll[c]), pl)

                    _shfl_xor_f(ph, txl.if_then_else(s2 == 1, kh[0], kh[1]), 2, tu)
                    _shfl_xor_f(pl, txl.if_then_else(s2 == 1, kl[0], kl[1]), 2, tu)
                    txl.ptx["add.rn.f32"](vh, txl.if_then_else(s2 == 1, kh[1], kh[0]), ph)
                    txl.ptx["add.rn.f32"](vl, txl.if_then_else(s2 == 1, kl[1], kl[0]), pl)

                    _shfl_xor_f(ph, vh, 4, tu)
                    _shfl_xor_f(pl, vl, 4, tu)
                    txl.ptx["add.rn.f32"](vh, vh, ph)
                    txl.ptx["add.rn.f32"](vl, vl, pl)

                    txl.ptx["add.rn.f32"](w_, vh, vl)
                    txl.assign(vh, txl.if_then_else(w_ > txl.float32(0.0), vh, txl.float32(0.0)))
                    txl.assign(vl, txl.if_then_else(w_ > txl.float32(0.0), vl, txl.float32(0.0)))

                    gl = txl.cast(lane & 24, "uint32")
                    txl.assign(sh_, vh)
                    txl.assign(sl_, vl)
                    for src in (2, 1, 3):
                        _shfl_idx_f(ph, vh, gl + _u32(src), tu)
                        _shfl_idx_f(pl, vl, gl + _u32(src), tu)
                        txl.ptx["add.rn.f32"](sh_, sh_, ph)
                        txl.ptx["add.rn.f32"](sl_, sl_, pl)
                    _two_sum(hi_, lo_, sh_, sl_, z_, w_)
                    txl.ptx["add.rn.f32"](lo_, lo_, txl.float32(0.0))
                    with txl.if_((part == 0) & (j < nb_i)), txl.then_():

                        txl.ptx["st.shared.v2.b32"](bent.ptr_to([j * 4]), _key_lo(lo_), _fbits(hi_))
            txl.cuda.cta_sync()

            with txl.serial((nb_i + 511) // 512) as er:
                e = er * 512 + tid
                with txl.if_(e < nb_i), txl.then_():
                    txl.ptx["ld.shared.v4.b32"](ev4[0], ev4[1], ev4[2], ev4[3], bent.ptr_to([e * 4]))
                    txl.assign(
                        myk,
                        txl.bitwise_or(
                            txl.shift_left(txl.cast(ev4[1], "uint64"), txl.uint64(32)),
                            txl.cast(ev4[0], "uint64"),
                        ),
                    )
                    txl.assign(myg, ev4[2])
                    txl.assign(rank, txl.uint32(0))
                    with txl.serial((nb_i + 3) // 4) as m4:
                        for u4 in range(4):
                            txl.ptx["ld.shared.v4.b32"](
                                ev4[4 * u4], ev4[4 * u4 + 1], ev4[4 * u4 + 2], ev4[4 * u4 + 3],
                                bent.ptr_to([(m4 * 4 + u4) * 4]),
                            )
                        for u4 in range(4):
                            ku = txl.bitwise_or(
                                txl.shift_left(txl.cast(ev4[4 * u4 + 1], "uint64"), txl.uint64(32)),
                                txl.cast(ev4[4 * u4], "uint64"),
                            )
                            beats = (m4 * 4 + u4 < nb_i) & (
                                (ku > myk) | ((ku == myk) & (ev4[4 * u4 + 2] < myg))
                            )
                            txl.assign(rank, rank + txl.cast(beats, "uint32"))
                    with txl.if_(rank < kbu), txl.then_():
                        txl.ptx["red.shared.or.b32"](
                            smap.ptr_to([txl.cast(myg >> txl.uint32(5), "int32")]),
                            txl.shift_left(txl.uint32(1), txl.bitwise_and(myg, txl.uint32(31))),
                        )
            txl.cuda.cta_sync()
            with txl.if_(tid < W), txl.then_():
                txl.ptx["ld.shared.u32"](hv, smap.ptr_to([tid]))
                txl.ptx["st.global.u32"](sel.ptr_to([srow, tid]), hv)

    return qsa_csel

Q_ROWS = 120
Q_TILE_ROWS = 488

def _make_attn(pdl):
    R = txl.Var("R", txl.int32)
    L = txl.Var("L", txl.int32)
    NS = txl.Var("NS", txl.int32)
    W = txl.Var("W", txl.int32)
    NW = txl.Var("NW", txl.int32)
    NP = txl.Var("NP", txl.int32)

    @txl.kernel()
    def qsa_attn(
        q: txl.Tensor((R, 24, 256), "bfloat16"),
        k: txl.Tensor((L, 2, 256), "bfloat16"),
        v: txl.Tensor((L, 2, 256), "bfloat16"),
        out: txl.Tensor((R, 24, 256), "bfloat16"),
        sel: txl.Tensor((NS, W), "uint32"),
        work: txl.Tensor((NW, 8), "int32"),
        opart: txl.Tensor((NP, 128, 256), "float32"),
        lse: txl.Tensor((NP, 256), "float32"),
        R: R,
        L: L,
        NS: NS,
        W: W,
        NW: NW,
        NP: NP,
        P: "int32",
        r_sel0: "int32",
    ):
        q_map = txl.stack_alloca("tensormap", 1)
        k_map = txl.stack_alloca("tensormap", 1)
        v_map = txl.stack_alloca("tensormap", 1)

        txl.cu_tensor_map_encode_tiled(
            q_map, "bfloat16", 4, q.data,
            64, 24, R, 4,
            512, 12288, 128,
            64, 12, 10, 4,
            1, 1, 1, 1, 0, 3, 2, 0,
        )

        txl.cu_tensor_map_encode_tiled(
            k_map, "bfloat16", 4, k.data,
            64, L, 4, 2,
            1024, 128, 512,
            64, 128, 1, 1,
            1, 1, 1, 1, 0, 3, 2, 0,
        )

        txl.cu_tensor_map_encode_tiled(
            v_map, "bfloat16", 4, v.data,
            64, L, 4, 2,
            1024, 128, 512,
            64, 64, 4, 1,
            1, 1, 1, 1, 0, 3, 2, 0,
        )
        o_map = txl.stack_alloca("tensormap", 1)
        p_map = txl.stack_alloca("tensormap", 1)

        txl.cu_tensor_map_encode_tiled(
            o_map, "bfloat16", 4, out.data,
            64, 24, R, 4,
            512, 12288, 128,
            64, 12, 10, 2,
            1, 1, 1, 1, 0, 3, 2, 0,
        )

        txl.cu_tensor_map_encode_tiled(
            p_map, "float32", 4, opart.data,
            32, 128, 8, NP,
            1024, 128, 131072,
            32, 32, 4, 1,
            1, 1, 1, 1, 0, 3, 2, 0,
        )
        txl.device_entry(
            launch=_launch(NW, 192, pdl),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=CFG,
        )
        cta = txl.cta_id()
        warp = txl.warp_id()
        lane = txl.lane_id()
        tid = txl.thread_id()

        wk = txl.alloc_local((5,), "int32")
        for i in range(5):
            txl.ptx["ld.global.nc.s32"](wk[i], work.ptr_to([cta, i]))
        mt = wk[0]
        j = wk[1]
        nb = wk[2]
        ntl = wk[3] - wk[2]
        slot = wk[4]
        r0 = mt * 10
        if not pdl:
            _trigger()

        smem = txl.smem_pool()
        mail = smem.alloc((1,), "uint32", align=4)
        q_bar = txl.TMABar(smem, 1)
        q_bar.init(1)

        k_full = txl.TMABar(smem, 4)
        k_full.init(1)
        k_empty = txl.TCGen05Bar(smem, 4)
        k_empty.init(1)
        v_full = txl.TMABar(smem, 2)
        v_full.init(1)
        v_empty = txl.TCGen05Bar(smem, 2)
        v_empty.init(1)
        s_full = txl.TCGen05Bar(smem, 2)
        s_full.init(1)
        p_full = txl.MBarrier(smem, 2)
        p_full.init(128)
        o_done = txl.TCGen05Bar(smem, 1)
        o_done.init(1)

        o_half = txl.TCGen05Bar(smem, 1)
        o_half.init(1)
        smem.pool.move_base_to(1024)
        Qs = smem.alloc((Q_TILE_ROWS, 64), "bfloat16", swizzle=SW128)
        Ks = smem.alloc((4, 128, 64), "bfloat16", swizzle=SW128)
        Vs = smem.alloc((8, 64, 64), "bfloat16", swizzle=SW128)

        kv_end = smem.pool.offset
        smem.pool.move_base_to(smem.offset_of(Ks))
        stg = smem.alloc((32768,), "uint32", align=1024)
        smem.pool.move_base_to(kv_end)

        with txl.if_(tid < 64), txl.then_():
            txl.ptx["st.shared.v4.b32"](
                Qs.ptr_to(480 + tid // 8, (tid % 8) * 8),
                _u32(0), _u32(0), _u32(0), _u32(0),
            )
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                txl.address_of(mail[0]), txl.uint32(512)
            )
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        txl.ptx.tcgen05.fence__after_thread_sync()
        tmem = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(tmem, mail.ptr_to([0]))

        sp = txl.specialize()
        r_soft = sp.role("soft", warps=[0, 1, 2, 3], regs=None)
        r_tma = sp.role("tma", warps=[4], regs=None)
        r_mma = sp.role("mma", warps=[5], regs=None)

        with r_tma:
            with txl.if_(_elected()), txl.then_():
                q_bar.arrive(0, tx_count=4 * Q_ROWS * 128)
                txl.ptx[TMA_4D](
                    Qs.ptr_to(0, 0),
                    txl.address_of(q_map),
                    txl.int32(0),
                    txl.cast(12 * j, "int32"),
                    txl.cast(r0, "int32"),
                    txl.int32(0),
                    txl.cuda.cvta_generic_to_shared(q_bar.ptr_to([0])),
                    txl.uint64(EVICT_FIRST),
                )
                with txl.serial(ntl + 1) as m:
                    with txl.if_(m < ntl), txl.then_():
                        for c in range(4):
                            k_empty.wait(c, (m & 1) ^ 1)
                            k_full.arrive(c, tx_count=16384)
                            txl.ptx[TMA_4D](
                                Ks[c].ptr_to(0, 0),
                                txl.address_of(k_map),
                                txl.int32(0),
                                txl.cast((nb + m) * 128, "int32"),
                                txl.int32(c),
                                txl.cast(j, "int32"),
                                txl.cuda.cvta_generic_to_shared(k_full.ptr_to([c])),
                                txl.uint64(EVICT_NORMAL),
                            )
                    with txl.if_(m >= 1), txl.then_():
                        for hv in range(2):
                            v_empty.wait(hv, ((m - 1) & 1) ^ 1)
                            v_full.arrive(hv, tx_count=32768)
                            txl.ptx[TMA_4D](
                                Vs[4 * hv].ptr_to(0, 0),
                                txl.address_of(v_map),
                                txl.int32(0),
                                txl.cast((nb + m - 1) * 128 + 64 * hv, "int32"),
                                txl.int32(0),
                                txl.cast(j, "int32"),
                                txl.cuda.cvta_generic_to_shared(v_full.ptr_to([hv])),
                                txl.uint64(EVICT_NORMAL),
                            )

        with r_mma:
            with txl.if_(_elected()), txl.then_():
                qd = txl.SmemDescriptor()
                qd.init(Qs.ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
                kd = txl.SmemDescriptor()
                kd.init(Ks[0].ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
                vd = txl.SmemDescriptor()
                vd.init(Vs[0].ptr_to(0, 0), ldo=512, sdo=64, swizzle=3)
                q_bar.wait(0, 0)

                def issue_pv(pi, last=False):
                    pb = pi & 1
                    p_full.wait(pb, (pi >> 1) & 1)

                    for nh in range(2 if last else 1):
                        for hv in range(2):
                            if nh == 0:
                                v_full.wait(hv, pi & 1)
                                txl.ptx.tcgen05.fence__after_thread_sync()
                            for k4 in range(4):
                                kk = 4 * hv + k4
                                acc = (
                                    txl.ptx.pred(1)
                                    if kk
                                    else txl.ptx.pred(txl.cast(pi > 0, "uint32"))
                                )
                                txl.ptx[MMA_F16](
                                    tmem + txl.uint32(256 + 128 * nh),
                                    txl.cast(tmem + txl.cast(pb * 128 + kk * 8, "uint32"), "uint32"),
                                    vd.desc + txl.uint64(2048 * hv + 128 * k4 + 1024 * nh),
                                    _u32(IDESC_PV_HALF if last else IDESC_PV),
                                    _u32(0), _u32(0), _u32(0), _u32(0),
                                    acc,
                                )
                            if nh == (1 if last else 0):
                                v_empty.arrive(hv)
                        if last and nh == 0:
                            o_half.arrive(0)
                    o_done.arrive(0)

                with txl.serial(ntl) as i:
                    b = i & 1
                    for c in range(4):
                        k_full.wait(c, i & 1)
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        for s4 in range(4):
                            kk = 4 * c + s4
                            acc = txl.ptx.pred(1) if kk else txl.ptx.pred(0)
                            txl.ptx[MMA_F16](
                                tmem + txl.cast(b * 128, "uint32"),
                                qd.desc + txl.uint64(960 * c + 2 * s4),
                                kd.desc + txl.uint64(1024 * c + 2 * s4),
                                _u32(IDESC_QK),
                                _u32(0), _u32(0), _u32(0), _u32(0),
                                acc,
                            )
                        k_empty.arrive(c)
                    s_full.arrive(b)
                    with txl.if_(i > 0), txl.then_():
                        issue_pv(i - 1)
                issue_pv(ntl - 1, last=True)

        with r_soft:
            t = warp * 32 + lane
            rowbits = txl.shift_left(txl.cast(warp * 32, "uint32"), txl.uint32(16))
            rr = t // 12
            hh = t % 12
            r = r0 + rr
            h = j * 12 + hh
            valid_row = (t < Q_ROWS) & (r < R)
            pos = txl.local_scalar("int32")
            txl.assign(pos, txl.if_then_else(valid_row, P + r, -1))
            cnt = (pos + 1) >> 2
            srow_ok = valid_row & (r >= r_sel0)

            m_ref = txl.local_scalar("float32", init=txl.float32(NEG_INF))
            m_new = txl.local_scalar("float32")
            l_sum = txl.local_scalar("float32", init=txl.float32(0.0))
            mx = txl.local_scalar("float32")
            alpha = txl.local_scalar("float32")
            mu = txl.local_scalar("float32")
            rsum = txl.local_scalar("float32")
            word = txl.local_scalar("uint32")
            wnext = txl.local_scalar("uint32", init=txl.uint32(FULL))
            rsc = txl.local_scalar("uint32")
            gm = txl.local_scalar("uint32")
            tb = txl.local_scalar("int32")
            lim = txl.local_scalar("int32")
            need = txl.local_scalar("uint32")
            peer = txl.local_scalar("uint32")
            ex = txl.local_scalar("float32")
            sreg = txl.alloc_local((128,), "float32")
            preg = txl.alloc_local((64,), "uint32")
            oreg = txl.alloc_local((32,), "float32")
            mxa = txl.alloc_local((4,), "float32")
            acc2 = txl.alloc_local((4,), "uint64")
            pk = txl.local_scalar("uint64")
            nmu = txl.local_scalar("float32")
            if pdl:
                txl.ptx.griddepcontrol.wait()
                _trigger()
            with txl.if_(srow_ok), txl.then_():
                txl.ptx["ld.global.u32"](wnext, sel.ptr_to([r - r_sel0, nb]))

            with txl.serial(ntl) as i:
                n = nb + i
                b = i & 1
                s_full.wait(b, (i >> 1) & 1)
                txl.ptx.tcgen05.fence__after_thread_sync()
                for q4 in range(4):
                    txl.ptx[TMEM_LD32](
                        *[sreg[32 * q4 + e] for e in range(32)],
                        tmem + rowbits + txl.cast(b * 128 + 32 * q4, "uint32"),
                    )

                txl.assign(word, wnext)
                with txl.if_(srow_ok & (i + 1 < ntl)), txl.then_():
                    txl.ptx["ld.global.u32"](wnext, sel.ptr_to([r - r_sel0, n + 1]))
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                txl.assign(tb, cnt - n * 32)
                txl.assign(
                    gm,
                    txl.bitwise_or(
                        word,
                        txl.if_then_else(
                            tb <= 0,
                            txl.uint32(FULL),
                            txl.if_then_else(
                                tb >= 32,
                                txl.uint32(0),
                                txl.bitwise_not(
                                    txl.shift_left(txl.uint32(1), txl.cast(tb, "uint32"))
                                    - txl.uint32(1)
                                ),
                            ),
                        ),
                    ),
                )

                txl.assign(lim, txl.if_then_else(valid_row, pos - n * 128, 1 << 20))

                for g in range(32):
                    gvis = txl.bitwise_and(gm, txl.uint32(1 << g)) != txl.uint32(0)
                    for e in range(4):
                        txl.assign(
                            sreg[4 * g + e],
                            txl.if_then_else(gvis, sreg[4 * g + e], txl.float32(NEG_INF)),
                        )

                with txl.if_(lim < 127), txl.then_():
                    for c in range(128):
                        txl.assign(
                            sreg[c],
                            txl.if_then_else(lim >= c, sreg[c], txl.float32(NEG_INF)),
                        )

                for k in range(4):
                    txl.ptx["max.f32"](mxa[k], sreg[2 * k], sreg[2 * k + 1])
                for m in range(4, 64):
                    k = m % 4
                    txl.ptx["max.f32"](mxa[k], mxa[k], sreg[2 * m], sreg[2 * m + 1])
                txl.ptx["max.f32"](mxa[0], mxa[0], mxa[1], mxa[2])
                txl.ptx["max.f32"](mxa[0], mxa[0], mxa[3])
                txl.assign(mx, mxa[0] * txl.float32(SL2))
                txl.assign(m_new, txl.if_then_else(mx > m_ref + txl.float32(8.0), mx, m_ref))

                txl.assign(rsc, txl.cast(m_new != m_ref, "uint32"))
                txl.ptx.vote_sync.any.pred(need, txl.ptx.pred(rsc), txl.uint32(FULL))
                txl.ptx.ex2.approx.ftz.f32(ex, m_ref - m_new)
                txl.assign(alpha, txl.if_then_else(m_new == m_ref, txl.float32(1.0), ex))
                txl.assign(
                    mu,
                    txl.if_then_else(m_new == txl.float32(NEG_INF), txl.float32(0.0), m_new),
                )

                txl.assign(nmu, txl.float32(0.0) - mu)
                for m in range(64):
                    txl.ptx["fma.rn.ftz.f32x2"](
                        pk,
                        txl.cuda.make_float2(sreg[2 * m], sreg[2 * m + 1]),
                        txl.cuda.make_float2(txl.float32(SL2), txl.float32(SL2)),
                        txl.cuda.make_float2(nmu, nmu),
                    )
                    txl.ptx.ex2.approx.ftz.f32(sreg[2 * m], txl.cuda.float2_x(pk))
                    txl.ptx.ex2.approx.ftz.f32(sreg[2 * m + 1], txl.cuda.float2_y(pk))

                for k in range(4):
                    txl.ptx["add.rn.ftz.f32x2"](
                        acc2[k],
                        txl.cuda.make_float2(sreg[2 * k], sreg[2 * k + 1]),
                        txl.cuda.make_float2(sreg[2 * k + 8], sreg[2 * k + 9]),
                    )
                for m in range(8, 64):
                    k = m % 4
                    txl.ptx["add.rn.ftz.f32x2"](
                        acc2[k], acc2[k], txl.cuda.make_float2(sreg[2 * m], sreg[2 * m + 1])
                    )
                txl.ptx["add.rn.ftz.f32x2"](acc2[0], acc2[0], acc2[1])
                txl.ptx["add.rn.ftz.f32x2"](acc2[2], acc2[2], acc2[3])
                txl.ptx["add.rn.ftz.f32x2"](acc2[0], acc2[0], acc2[2])
                txl.assign(rsum, txl.cuda.float2_x(acc2[0]) + txl.cuda.float2_y(acc2[0]))
                txl.assign(l_sum, l_sum * alpha + rsum)
                with txl.unroll(64) as pi:
                    txl.ptx["cvt.rn.bf16x2.f32"](preg[pi], sreg[2 * pi + 1], sreg[2 * pi])
                for half in range(2):
                    txl.ptx[TMEM_ST32](
                        tmem + rowbits + txl.cast(b * 128 + 32 * half, "uint32"),
                        *[preg[32 * half + e] for e in range(32)],
                    )
                txl.ptx.tcgen05.wait__st.sync.aligned()
                with txl.if_(i > 0), txl.then_():
                    o_done.wait(0, (i - 1) & 1)
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    with txl.if_(need != txl.uint32(0)), txl.then_():
                        for ch in range(8):
                            txl.ptx[TMEM_LD32](
                                *[oreg[e] for e in range(32)],
                                tmem + rowbits + txl.uint32(256 + 32 * ch),
                            )
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            with txl.unroll(32) as e:
                                txl.assign(oreg[e], oreg[e] * alpha)
                            txl.ptx[TMEM_ST32](
                                tmem + rowbits + txl.uint32(256 + 32 * ch),
                                *[oreg[e] for e in range(32)],
                            )
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                txl.ptx.tcgen05.fence__before_thread_sync()
                p_full.arrive(b)
                txl.assign(m_ref, m_new)

            inv = txl.local_scalar("float32")
            txl.assign(
                inv,
                txl.if_then_else(
                    l_sum > txl.float32(0.0), txl.float32(1.0) / l_sum, txl.float32(0.0)
                ),
            )
            sw = txl.bitwise_and(lane, 7)
            wv8 = txl.alloc_local((4,), "uint32")

            def wait_half(nh):
                if nh == 0:
                    o_half.wait(0, 0)
                else:
                    o_done.wait(0, (ntl - 1) & 1)
                txl.ptx.tcgen05.fence__after_thread_sync()

            def stage(nh, cstride, rowoff, pred, scale):
                for c4 in range(4):
                    txl.ptx[TMEM_LD32](
                        *[sreg[32 * c4 + e] for e in range(32)],
                        tmem + rowbits + txl.uint32(256 + 128 * nh + 32 * c4),
                    )
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                for c4 in range(4):
                    ch = 4 * nh + c4
                    for kk in range(4):
                        kc = (ch % 2) * 4 + kk
                        for e in range(4):
                            lo = sreg[32 * c4 + 8 * kk + 2 * e]
                            hi = sreg[32 * c4 + 8 * kk + 2 * e + 1]
                            if scale:
                                txl.ptx["cvt.rn.bf16x2.f32"](wv8[e], hi * inv, lo * inv)
                            else:
                                txl.ptx["cvt.rn.bf16x2.f32"](wv8[e], hi, lo)

                        def st():
                            txl.ptx["st.shared.v4.b32"](
                                stg.ptr_to(
                                    [
                                        (ch // 2) * cstride + rowoff
                                        + txl.bitwise_xor(sw, txl.int32(kc)) * 4
                                    ]
                                ),
                                wv8[0], wv8[1], wv8[2], wv8[3],
                            )

                        if pred is None:
                            st()
                        else:
                            with txl.if_(pred), txl.then_():
                                st()

                txl.ptx.fence.proxy.async_.shared__cta()

            def stage32(nh):

                base = (nh * 4 + warp) * 4096
                for c4 in range(4):
                    txl.ptx[TMEM_LD32](
                        *[sreg[32 * c4 + e] for e in range(32)],
                        tmem + rowbits + txl.uint32(256 + 128 * nh + 32 * c4),
                    )
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                for c4 in range(4):
                    for kk in range(8):
                        txl.ptx["st.shared.v4.b32"](
                            stg.ptr_to(
                                [base + c4 * 1024 + lane * 32 + txl.bitwise_xor(sw, txl.int32(kk)) * 4]
                            ),
                            *[_fbits(sreg[32 * c4 + 4 * kk + e]) for e in range(4)],
                        )
                txl.ptx.fence.proxy.async_.shared__cta()

            with txl.if_(slot < 0):
                with txl.then_():

                    for nh in range(2):
                        wait_half(nh)
                        stage(nh, Q_ROWS * 32, t * 32, t < Q_ROWS, True)
                        txl.ptx["bar.sync"](_u32(1), _u32(128))
                        with txl.if_(t == 0), txl.then_():
                            txl.ptx[TMA_ST4D](
                                txl.address_of(o_map),
                                txl.int32(0),
                                txl.cast(12 * j, "int32"),
                                txl.cast(r0, "int32"),
                                txl.int32(2 * nh),
                                stg.ptr_to([2 * nh * Q_ROWS * 32]),
                            )
                            txl.ptx.cp.async_.bulk.commit_group()
                    with txl.if_(t == 0), txl.then_():
                        txl.ptx.cp.async_.bulk.wait_group(0)
                with txl.else_():

                    wrow = warp * 32
                    with txl.if_((wrow < Q_ROWS) & (r0 + wrow // 12 < R)), txl.then_():
                        for nh in range(2):
                            wait_half(nh)
                            stage32(nh)
                            txl.ptx["bar.warp.sync"](_u32(FULL))
                            with txl.if_(lane == 0), txl.then_():
                                txl.ptx[TMA_ST4D](
                                    txl.address_of(p_map),
                                    txl.int32(0),
                                    txl.cast(warp * 32, "int32"),
                                    txl.int32(4 * nh),
                                    txl.cast(slot, "int32"),
                                    stg.ptr_to([(nh * 4 + warp) * 4096]),
                                )
                                txl.ptx.cp.async_.bulk.commit_group()
                        txl.ptx["st.global.f32"](
                            lse.ptr_to([slot, t]),
                            txl.if_then_else(
                                l_sum > txl.float32(0.0),
                                txl.if_then_else(
                                    m_ref == txl.float32(NEG_INF), txl.float32(0.0), m_ref
                                ),
                                txl.float32(NEG_INF),
                            ),
                        )
                        txl.ptx["st.global.f32"](lse.ptr_to([slot, 128 + t]), l_sum)
                        with txl.if_(lane == 0), txl.then_():
                            txl.ptx.cp.async_.bulk.wait_group(0)

        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(512))

    return qsa_attn

PATTN_RESERVE = 44
PATTN_SMEM_FULL = True

def _make_pattn():
    R = txl.Var("R", txl.int32)
    L = txl.Var("L", txl.int32)
    NI = txl.Var("NI", txl.int32)

    @txl.kernel()
    def qsa_pattn(
        q: txl.Tensor((R, 24, 256), "bfloat16"),
        k: txl.Tensor((L, 2, 256), "bfloat16"),
        v: txl.Tensor((L, 2, 256), "bfloat16"),
        out: txl.Tensor((R, 24, 256), "bfloat16"),
        items: txl.Tensor((NI,), "int32"),
        qctr: txl.Tensor((2,), "uint32"),
        R: R,
        L: L,
        NI: NI,
        P: "int32",
        NC: "int32",
    ):
        q_map = txl.stack_alloca("tensormap", 1)
        k_map = txl.stack_alloca("tensormap", 1)
        v_map = txl.stack_alloca("tensormap", 1)
        o_map = txl.stack_alloca("tensormap", 1)
        txl.cu_tensor_map_encode_tiled(
            q_map, "bfloat16", 4, q.data,
            64, 24, R, 4,
            512, 12288, 128,
            64, 12, 10, 4,
            1, 1, 1, 1, 0, 3, 2, 0,
        )
        txl.cu_tensor_map_encode_tiled(
            k_map, "bfloat16", 4, k.data,
            64, L, 4, 2,
            1024, 128, 512,
            64, 128, 1, 1,
            1, 1, 1, 1, 0, 3, 2, 0,
        )
        txl.cu_tensor_map_encode_tiled(
            v_map, "bfloat16", 4, v.data,
            64, L, 4, 2,
            1024, 128, 512,
            64, 64, 4, 1,
            1, 1, 1, 1, 0, 3, 2, 0,
        )
        txl.cu_tensor_map_encode_tiled(
            o_map, "bfloat16", 4, out.data,
            64, 24, R, 4,
            512, 12288, 128,
            64, 12, 10, 2,
            1, 1, 1, 1, 0, 3, 2, 0,
        )
        txl.device_entry(
            launch=_launch(NC, 192, False),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=CFG,
        )
        warp = txl.warp_id()
        lane = txl.lane_id()
        tid = txl.thread_id()

        _trigger()

        def item_ntl(wv):
            r0 = (wv >> 1) * 10
            rend = txl.if_then_else(R < r0 + 10, R, r0 + 10)
            return (P + rend + 127) >> 7

        smem = txl.smem_pool()
        mail = smem.alloc((1,), "uint32", align=4)
        islot = smem.alloc((2,), "int32", align=8)

        it_full = txl.MBarrier(smem, 2)
        it_full.init(1)
        it_empty = txl.MBarrier(smem, 2)
        it_empty.init(129)
        q_bar = txl.TMABar(smem, 1)
        q_bar.init(1)
        q_empty = txl.TCGen05Bar(smem, 1)
        q_empty.init(1)
        k_full = txl.TMABar(smem, 4)
        k_full.init(1)
        k_empty = txl.TCGen05Bar(smem, 4)
        k_empty.init(1)
        v_full = txl.TMABar(smem, 2)
        v_full.init(1)
        v_empty = txl.TCGen05Bar(smem, 2)
        v_empty.init(1)
        s_full = txl.TCGen05Bar(smem, 2)
        s_full.init(1)
        p_full = txl.MBarrier(smem, 2)
        p_full.init(128)
        o_done = txl.TCGen05Bar(smem, 1)
        o_done.init(1)
        o_half = txl.TCGen05Bar(smem, 1)
        o_half.init(1)
        smem.pool.move_base_to(1024)
        Qs = smem.alloc((Q_TILE_ROWS, 64), "bfloat16", swizzle=SW128)
        Ks = smem.alloc((4, 128, 64), "bfloat16", swizzle=SW128)
        Vs = smem.alloc((8, 64, 64), "bfloat16", swizzle=SW128)

        stg = smem.alloc((2 * Q_ROWS * 32,), "uint32", align=1024)
        if PATTN_SMEM_FULL:

            smem.alloc((232448 - 225280,), "uint8", align=16)

        with txl.if_(tid < 64), txl.then_():
            txl.ptx["st.shared.v4.b32"](
                Qs.ptr_to(480 + tid // 8, (tid % 8) * 8),
                _u32(0), _u32(0), _u32(0), _u32(0),
            )
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                txl.address_of(mail[0]), txl.uint32(512)
            )
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        txl.ptx.tcgen05.fence__after_thread_sync()
        tmem = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(tmem, mail.ptr_to([0]))

        def take(itc, wv):
            it_full.wait(itc & 1, (itc >> 1) & 1)
            txl.ptx["ld.shared.s32"](wv, islot.ptr_to([itc & 1]))
            it_empty.arrive(itc & 1)

        sp = txl.specialize()
        r_soft = sp.role("soft", warps=[0, 1, 2, 3], regs=None)
        r_tma = sp.role("tma", warps=[4], regs=None)
        r_mma = sp.role("mma", warps=[5], regs=None)

        with r_tma:
            with txl.if_(_elected()), txl.then_():
                gbase = txl.local_scalar("int32", init=txl.int32(0))
                wv = txl.local_scalar("int32")
                it = txl.local_scalar("int32", init=txl.int32(0))
                qi = txl.local_scalar("uint32")

                def fetch():
                    txl.ptx.atom.global_.add.u32(qi, qctr.ptr_to([0]), txl.uint32(1))
                    txl.assign(wv, -1)
                    with txl.if_(txl.cast(qi, "int32") < NI), txl.then_():
                        txl.ptx["ld.global.nc.s32"](wv, items.ptr_to([txl.cast(qi, "int32")]))
                    with txl.if_(it >= 2), txl.then_():
                        it_empty.wait(it & 1, ((it >> 1) - 1) & 1)
                    txl.ptx["st.shared.s32"](islot.ptr_to([it & 1]), wv)
                    it_full.arrive(it & 1)

                fetch()
                with txl.while_(wv >= 0):
                    j = wv & 1
                    ntl = item_ntl(wv)

                    with txl.if_(it > 0), txl.then_():
                        q_empty.wait(0, (it - 1) & 1)
                    q_bar.arrive(0, tx_count=4 * Q_ROWS * 128)
                    txl.ptx[TMA_4D](
                        Qs.ptr_to(0, 0),
                        txl.address_of(q_map),
                        txl.int32(0),
                        txl.cast(12 * j, "int32"),
                        txl.cast((wv >> 1) * 10, "int32"),
                        txl.int32(0),
                        txl.cuda.cvta_generic_to_shared(q_bar.ptr_to([0])),
                        txl.uint64(EVICT_FIRST),
                    )
                    with txl.serial(ntl + 1) as m:
                        g = gbase + m
                        with txl.if_(m < ntl), txl.then_():
                            for c in range(4):
                                k_empty.wait(c, (g & 1) ^ 1)
                                k_full.arrive(c, tx_count=16384)
                                txl.ptx[TMA_4D](
                                    Ks[c].ptr_to(0, 0),
                                    txl.address_of(k_map),
                                    txl.int32(0),
                                    txl.cast(m * 128, "int32"),
                                    txl.int32(c),
                                    txl.cast(j, "int32"),
                                    txl.cuda.cvta_generic_to_shared(k_full.ptr_to([c])),
                                    txl.uint64(EVICT_NORMAL),
                                )
                        with txl.if_(m >= 1), txl.then_():
                            for hv in range(2):
                                v_empty.wait(hv, ((g - 1) & 1) ^ 1)
                                v_full.arrive(hv, tx_count=32768)
                                txl.ptx[TMA_4D](
                                    Vs[4 * hv].ptr_to(0, 0),
                                    txl.address_of(v_map),
                                    txl.int32(0),
                                    txl.cast((m - 1) * 128 + 64 * hv, "int32"),
                                    txl.int32(0),
                                    txl.cast(j, "int32"),
                                    txl.cuda.cvta_generic_to_shared(v_full.ptr_to([hv])),
                                    txl.uint64(EVICT_NORMAL),
                                )
                    txl.assign(gbase, gbase + ntl)
                    txl.assign(it, it + 1)
                    fetch()

        with r_mma:
            with txl.if_(_elected()), txl.then_():
                qd = txl.SmemDescriptor()
                qd.init(Qs.ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
                kd = txl.SmemDescriptor()
                kd.init(Ks[0].ptr_to(0, 0), ldo=0, sdo=64, swizzle=3)
                vd = txl.SmemDescriptor()
                vd.init(Vs[0].ptr_to(0, 0), ldo=512, sdo=64, swizzle=3)
                gbase = txl.local_scalar("int32", init=txl.int32(0))
                wv = txl.local_scalar("int32")

                def issue_pv(pi, g, last=False):

                    pb = g & 1
                    p_full.wait(pb, (g >> 1) & 1)
                    for nh in range(2 if last else 1):
                        for hv in range(2):
                            if nh == 0:
                                v_full.wait(hv, g & 1)
                                txl.ptx.tcgen05.fence__after_thread_sync()
                            for k4 in range(4):
                                kk = 4 * hv + k4
                                acc = (
                                    txl.ptx.pred(1)
                                    if kk
                                    else txl.ptx.pred(txl.cast(pi > 0, "uint32"))
                                )
                                txl.ptx[MMA_F16](
                                    tmem + txl.uint32(256 + 128 * nh),
                                    txl.cast(tmem + txl.cast(pb * 128 + kk * 8, "uint32"), "uint32"),
                                    vd.desc + txl.uint64(2048 * hv + 128 * k4 + 1024 * nh),
                                    _u32(IDESC_PV_HALF if last else IDESC_PV),
                                    _u32(0), _u32(0), _u32(0), _u32(0),
                                    acc,
                                )
                            if nh == (1 if last else 0):
                                v_empty.arrive(hv)
                        if last and nh == 0:
                            o_half.arrive(0)
                    o_done.arrive(0)

                it = txl.local_scalar("int32", init=txl.int32(0))
                take(it, wv)
                with txl.while_(wv >= 0):
                    ntl = item_ntl(wv)
                    q_bar.wait(0, it & 1)
                    with txl.serial(ntl) as i:
                        g = gbase + i
                        b = g & 1
                        for c in range(4):
                            k_full.wait(c, g & 1)
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            for s4 in range(4):
                                kk = 4 * c + s4
                                acc = txl.ptx.pred(1) if kk else txl.ptx.pred(0)
                                txl.ptx[MMA_F16](
                                    tmem + txl.cast(b * 128, "uint32"),
                                    qd.desc + txl.uint64(960 * c + 2 * s4),
                                    kd.desc + txl.uint64(1024 * c + 2 * s4),
                                    _u32(IDESC_QK),
                                    _u32(0), _u32(0), _u32(0), _u32(0),
                                    acc,
                                )
                            k_empty.arrive(c)
                        s_full.arrive(b)
                        with txl.if_(i == ntl - 1), txl.then_():
                            q_empty.arrive(0)
                        with txl.if_(i > 0), txl.then_():
                            issue_pv(i - 1, g - 1)
                    issue_pv(ntl - 1, gbase + ntl - 1, last=True)
                    txl.assign(gbase, gbase + ntl)
                    txl.assign(it, it + 1)
                    take(it, wv)

        with r_soft:
            t = warp * 32 + lane
            rowbits = txl.shift_left(txl.cast(warp * 32, "uint32"), txl.uint32(16))
            rr = t // 12
            gbase = txl.local_scalar("int32", init=txl.int32(0))
            wv = txl.local_scalar("int32")
            pos = txl.local_scalar("int32")
            m_ref = txl.local_scalar("float32")
            m_new = txl.local_scalar("float32")
            l_sum = txl.local_scalar("float32")
            mx = txl.local_scalar("float32")
            alpha = txl.local_scalar("float32")
            mu = txl.local_scalar("float32")
            rsum = txl.local_scalar("float32")
            rsc = txl.local_scalar("uint32")
            lim = txl.local_scalar("int32")
            need = txl.local_scalar("uint32")
            ex = txl.local_scalar("float32")
            inv = txl.local_scalar("float32")
            sreg = txl.alloc_local((128,), "float32")
            preg = txl.alloc_local((64,), "uint32")
            oreg = txl.alloc_local((32,), "float32")
            mxa = txl.alloc_local((4,), "float32")
            acc2 = txl.alloc_local((4,), "uint64")
            pk = txl.local_scalar("uint64")
            nmu = txl.local_scalar("float32")
            wv8 = txl.alloc_local((4,), "uint32")
            sw = txl.bitwise_and(lane, 7)

            it = txl.local_scalar("int32", init=txl.int32(0))
            take(it, wv)
            with txl.while_(wv >= 0):
                j = wv & 1
                r0 = (wv >> 1) * 10
                ntl = item_ntl(wv)
                r = r0 + rr
                valid_row = (t < Q_ROWS) & (r < R)
                txl.assign(pos, txl.if_then_else(valid_row, P + r, -1))
                txl.assign(m_ref, txl.float32(NEG_INF))
                txl.assign(l_sum, txl.float32(0.0))

                with txl.serial(ntl) as i:
                    g = gbase + i
                    b = g & 1
                    s_full.wait(b, (g >> 1) & 1)
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    for q4 in range(4):
                        txl.ptx[TMEM_LD32](
                            *[sreg[32 * q4 + e] for e in range(32)],
                            tmem + rowbits + txl.cast(b * 128 + 32 * q4, "uint32"),
                        )
                    txl.ptx.tcgen05.wait__ld.sync.aligned()

                    txl.assign(lim, txl.if_then_else(valid_row, pos - i * 128, 1 << 20))
                    with txl.if_(lim < 127), txl.then_():
                        for c in range(128):
                            txl.assign(
                                sreg[c],
                                txl.if_then_else(lim >= c, sreg[c], txl.float32(NEG_INF)),
                            )
                    for kq in range(4):
                        txl.ptx["max.f32"](mxa[kq], sreg[2 * kq], sreg[2 * kq + 1])
                    for mm in range(4, 64):
                        kq = mm % 4
                        txl.ptx["max.f32"](mxa[kq], mxa[kq], sreg[2 * mm], sreg[2 * mm + 1])
                    txl.ptx["max.f32"](mxa[0], mxa[0], mxa[1], mxa[2])
                    txl.ptx["max.f32"](mxa[0], mxa[0], mxa[3])
                    txl.assign(mx, mxa[0] * txl.float32(SL2))
                    txl.assign(m_new, txl.if_then_else(mx > m_ref + txl.float32(8.0), mx, m_ref))
                    txl.assign(rsc, txl.cast(m_new != m_ref, "uint32"))
                    txl.ptx.vote_sync.any.pred(need, txl.ptx.pred(rsc), txl.uint32(FULL))
                    txl.ptx.ex2.approx.ftz.f32(ex, m_ref - m_new)
                    txl.assign(alpha, txl.if_then_else(m_new == m_ref, txl.float32(1.0), ex))
                    txl.assign(
                        mu,
                        txl.if_then_else(m_new == txl.float32(NEG_INF), txl.float32(0.0), m_new),
                    )
                    txl.assign(nmu, txl.float32(0.0) - mu)
                    for mm in range(64):
                        txl.ptx["fma.rn.ftz.f32x2"](
                            pk,
                            txl.cuda.make_float2(sreg[2 * mm], sreg[2 * mm + 1]),
                            txl.cuda.make_float2(txl.float32(SL2), txl.float32(SL2)),
                            txl.cuda.make_float2(nmu, nmu),
                        )
                        txl.ptx.ex2.approx.ftz.f32(sreg[2 * mm], txl.cuda.float2_x(pk))
                        txl.ptx.ex2.approx.ftz.f32(sreg[2 * mm + 1], txl.cuda.float2_y(pk))
                    for kq in range(4):
                        txl.ptx["add.rn.ftz.f32x2"](
                            acc2[kq],
                            txl.cuda.make_float2(sreg[2 * kq], sreg[2 * kq + 1]),
                            txl.cuda.make_float2(sreg[2 * kq + 8], sreg[2 * kq + 9]),
                        )
                    for mm in range(8, 64):
                        kq = mm % 4
                        txl.ptx["add.rn.ftz.f32x2"](
                            acc2[kq], acc2[kq], txl.cuda.make_float2(sreg[2 * mm], sreg[2 * mm + 1])
                        )
                    txl.ptx["add.rn.ftz.f32x2"](acc2[0], acc2[0], acc2[1])
                    txl.ptx["add.rn.ftz.f32x2"](acc2[2], acc2[2], acc2[3])
                    txl.ptx["add.rn.ftz.f32x2"](acc2[0], acc2[0], acc2[2])
                    txl.assign(rsum, txl.cuda.float2_x(acc2[0]) + txl.cuda.float2_y(acc2[0]))
                    txl.assign(l_sum, l_sum * alpha + rsum)
                    with txl.unroll(64) as pi:
                        txl.ptx["cvt.rn.bf16x2.f32"](preg[pi], sreg[2 * pi + 1], sreg[2 * pi])
                    for half in range(2):
                        txl.ptx[TMEM_ST32](
                            tmem + rowbits + txl.cast(b * 128 + 32 * half, "uint32"),
                            *[preg[32 * half + e] for e in range(32)],
                        )
                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    with txl.if_(i > 0), txl.then_():
                        o_done.wait(0, (g - 1) & 1)
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        with txl.if_(need != txl.uint32(0)), txl.then_():
                            for ch in range(8):
                                txl.ptx[TMEM_LD32](
                                    *[oreg[e] for e in range(32)],
                                    tmem + rowbits + txl.uint32(256 + 32 * ch),
                                )
                                txl.ptx.tcgen05.wait__ld.sync.aligned()
                                with txl.unroll(32) as e:
                                    txl.assign(oreg[e], oreg[e] * alpha)
                                txl.ptx[TMEM_ST32](
                                    tmem + rowbits + txl.uint32(256 + 32 * ch),
                                    *[oreg[e] for e in range(32)],
                                )
                            txl.ptx.tcgen05.wait__st.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    p_full.arrive(b)
                    txl.assign(m_ref, m_new)

                txl.assign(
                    inv,
                    txl.if_then_else(
                        l_sum > txl.float32(0.0), txl.float32(1.0) / l_sum, txl.float32(0.0)
                    ),
                )
                gl = gbase + ntl - 1
                for nh in range(2):
                    if nh == 0:
                        o_half.wait(0, it & 1)
                    else:
                        o_done.wait(0, gl & 1)
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    for c4 in range(4):
                        txl.ptx[TMEM_LD32](
                            *[sreg[32 * c4 + e] for e in range(32)],
                            tmem + rowbits + txl.uint32(256 + 128 * nh + 32 * c4),
                        )
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    with txl.if_(t == 0), txl.then_():
                        txl.ptx.cp.async_.bulk.wait_group.read(0)
                    txl.ptx["bar.sync"](_u32(1), _u32(128))
                    for c4 in range(4):
                        for kk in range(4):
                            kc = (c4 % 2) * 4 + kk
                            for e in range(4):
                                lo = sreg[32 * c4 + 8 * kk + 2 * e]
                                hi = sreg[32 * c4 + 8 * kk + 2 * e + 1]
                                txl.ptx["cvt.rn.bf16x2.f32"](wv8[e], hi * inv, lo * inv)
                            with txl.if_(t < Q_ROWS), txl.then_():
                                txl.ptx["st.shared.v4.b32"](
                                    stg.ptr_to(
                                        [
                                            (c4 // 2) * (Q_ROWS * 32) + t * 32
                                            + txl.bitwise_xor(sw, txl.int32(kc)) * 4
                                        ]
                                    ),
                                    wv8[0], wv8[1], wv8[2], wv8[3],
                                )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.ptx["bar.sync"](_u32(1), _u32(128))
                    with txl.if_(t == 0), txl.then_():
                        txl.ptx[TMA_ST4D](
                            txl.address_of(o_map),
                            txl.int32(0),
                            txl.cast(12 * j, "int32"),
                            txl.cast(r0, "int32"),
                            txl.int32(2 * nh),
                            stg.ptr_to([0]),
                        )
                        txl.ptx.cp.async_.bulk.commit_group()
                txl.assign(gbase, gbase + ntl)
                txl.assign(it, it + 1)
                take(it, wv)
            with txl.if_(t == 0), txl.then_():
                txl.ptx.cp.async_.bulk.wait_group(0)

        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(512))

        with txl.if_(tid == 0), txl.then_():
            done = txl.local_scalar("uint32")
            txl.ptx.fence.acq_rel.gpu()
            txl.ptx.atom.global_.add.u32(done, qctr.ptr_to([1]), txl.uint32(1))
            with txl.if_(done == txl.cast(NC - 1, "uint32")), txl.then_():
                txl.ptx["st.global.u32"](qctr.ptr_to([0]), _u32(0))
                txl.ptx["st.global.u32"](qctr.ptr_to([1]), _u32(0))

    return qsa_pattn

def _pattn_items(mts, R, P):

    items = []
    for mt in mts:
        nt = (P + min(R, 10 * mt + 10) + 127) // 128
        for j in range(2):
            items.append((nt, 2 * mt + j))
    items.sort(key=lambda x: -x[0])
    return [w for _, w in items]

MAX_SPLITS = 256

def _make_combine():
    R = txl.Var("R", txl.int32)
    NC = txl.Var("NC", txl.int32)
    NP = txl.Var("NP", txl.int32)

    @txl.kernel()
    def qsa_combine(
        opart: txl.Tensor((NP, 128, 256), "float32"),
        lse: txl.Tensor((NP, 256), "float32"),
        out: txl.Tensor((R, 24, 256), "bfloat16"),
        cwork: txl.Tensor((NC, 4), "int32"),
        R: R,
        NC: NC,
        NP: NP,
    ):
        txl.device_entry(
            launch=_launch(NC * Q_ROWS, 256, True),
            backend_config=CFG,
        )
        cta = txl.cta_id()
        tid = txl.thread_id()
        warp = txl.warp_id()
        lane = txl.lane_id()
        cw = cta // Q_ROWS
        i = cta % Q_ROWS
        wk = txl.alloc_local((4,), "int32")
        for e in range(4):
            txl.ptx["ld.global.nc.s32"](wk[e], cwork.ptr_to([cw, e]))
        mt = wk[0]
        j = wk[1]
        base = wk[2]
        ns = wk[3]
        r = mt * 10 + i // 12
        h = j * 12 + i % 12

        smem = txl.smem_pool()
        wts = smem.alloc((MAX_SPLITS,), "float32", align=16)
        red = smem.alloc((4 * 256,), "float32", align=16)
        misc = smem.alloc((4,), "float32", align=16)

        mx = txl.local_scalar("float32")
        den = txl.local_scalar("float32")
        lv = txl.local_scalar("float32")
        wv = txl.local_scalar("float32")
        peer = txl.local_scalar("uint32")
        acc = txl.alloc_local((4,), "float32")
        ov = txl.alloc_local((16,), "float32")
        ww = txl.alloc_local((4,), "float32")
        sv = txl.alloc_local((4,), "float32")
        pk = txl.alloc_local((2,), "uint32")

        with txl.if_(r < R), txl.then_():
            txl.ptx.griddepcontrol.wait()
            with txl.if_(warp == 0), txl.then_():
                txl.assign(mx, txl.float32(NEG_INF))
                with txl.serial((ns + 31) // 32) as c:
                    s = c * 32 + lane
                    with txl.if_(s < ns), txl.then_():
                        txl.ptx["ld.global.f32"](lv, lse.ptr_to([base + s, i]))
                        txl.ptx["st.shared.f32"](wts.ptr_to([s]), lv)
                        txl.assign(mx, txl.max(mx, lv))
                for off in (16, 8, 4, 2, 1):
                    txl.ptx.shfl_sync.bfly.b32(
                        peer, txl.reinterpret(mx, ty="uint32"), _u32(off), _u32(31), _u32(FULL)
                    )
                    txl.assign(mx, txl.max(mx, txl.reinterpret(peer, ty="float32")))
                txl.assign(den, txl.float32(0.0))
                with txl.serial((ns + 31) // 32) as c:
                    s = c * 32 + lane
                    with txl.if_(s < ns), txl.then_():
                        txl.ptx["ld.shared.f32"](lv, wts.ptr_to([s]))
                        txl.ptx.ex2.approx.ftz.f32(wv, lv - mx)
                        txl.assign(
                            wv, txl.if_then_else(lv == txl.float32(NEG_INF), txl.float32(0.0), wv)
                        )
                        txl.ptx["st.shared.f32"](wts.ptr_to([s]), wv)

                        txl.ptx["ld.global.f32"](lv, lse.ptr_to([base + s, 128 + i]))
                        txl.assign(den, den + wv * lv)
                for off in (16, 8, 4, 2, 1):
                    txl.ptx.shfl_sync.bfly.b32(
                        peer, txl.reinterpret(den, ty="uint32"), _u32(off), _u32(31), _u32(FULL)
                    )
                    txl.assign(den, den + txl.reinterpret(peer, ty="float32"))
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx["st.shared.f32"](
                        misc.ptr_to([0]),
                        txl.if_then_else(
                            den > txl.float32(0.0), txl.float32(1.0) / den, txl.float32(0.0)
                        ),
                    )
            txl.cuda.cta_sync()
            sg = tid >> 6
            d = (tid & 63) * 4
            for e in range(4):
                txl.assign(acc[e], txl.float32(0.0))
            n_it = (ns - sg + 3) // 4
            with txl.serial((n_it + 3) // 4) as it4:
                for u in range(4):
                    s = sg + 4 * (it4 * 4 + u)
                    for e in range(4):
                        txl.assign(ov[4 * u + e], txl.float32(0.0))
                    txl.assign(ww[u], txl.float32(0.0))
                    with txl.if_(s < ns), txl.then_():
                        txl.ptx["ld.global.v4.f32"](
                            *[ov[4 * u + e] for e in range(4)], opart.ptr_to([base + s, i, d])
                        )
                        txl.ptx["ld.shared.f32"](ww[u], wts.ptr_to([s]))
                for u in range(4):
                    for e in range(4):
                        txl.assign(acc[e], acc[e] + ww[u] * ov[4 * u + e])
            txl.ptx["st.shared.v4.f32"](
                red.ptr_to([sg * 256 + d]), acc[0], acc[1], acc[2], acc[3]
            )
            txl.cuda.cta_sync()
            with txl.if_(tid < 64), txl.then_():
                d2 = tid * 4
                for e in range(4):
                    txl.assign(sv[e], txl.float32(0.0))
                for g4 in range(4):
                    txl.ptx["ld.shared.v4.f32"](
                        acc[0], acc[1], acc[2], acc[3], red.ptr_to([g4 * 256 + d2])
                    )
                    for e in range(4):
                        txl.assign(sv[e], sv[e] + acc[e])
                txl.ptx["ld.shared.f32"](wv, misc.ptr_to([0]))
                txl.ptx["cvt.rn.bf16x2.f32"](pk[0], sv[1] * wv, sv[0] * wv)
                txl.ptx["cvt.rn.bf16x2.f32"](pk[1], sv[3] * wv, sv[2] * wv)
                txl.ptx["st.global.v2.b32"](out.ptr_to([r, h, d2]), pk[0], pk[1])

    return qsa_combine

COMB_X_MAX_NS = 64

def _make_combine_x(WPR, BPW):

    R = txl.Var("R", txl.int32)
    NC = txl.Var("NC", txl.int32)
    NP = txl.Var("NP", txl.int32)
    assert 32 % WPR == 0

    @txl.kernel()
    def qsa_combine_x(
        opart: txl.Tensor((NP, 128, 256), "float32"),
        lse: txl.Tensor((NP, 256), "float32"),
        out: txl.Tensor((R, 24, 256), "bfloat16"),
        cwork: txl.Tensor((NC, 4), "int32"),
        R: R,
        NC: NC,
        NP: NP,
    ):
        txl.device_entry(
            launch=_launch(NC * Q_ROWS, 32 * WPR, True),
            backend_config=CFG,
        )
        cta = txl.cta_id()
        warp = txl.warp_id()
        lane = txl.lane_id()
        cw = cta // Q_ROWS
        i = cta % Q_ROWS
        wk = txl.alloc_local((4,), "int32")
        for e in range(4):
            txl.ptx["ld.global.nc.s32"](wk[e], cwork.ptr_to([cw, e]))
        mt = wk[0]
        j = wk[1]
        base = wk[2]
        ns = wk[3]
        r = mt * 10 + i // 12
        h = j * 12 + i % 12
        d = lane * 8
        smem = txl.smem_pool()
        red = smem.alloc((WPR * 256,), "float32", align=16)

        mx = txl.local_scalar("float32")
        den = txl.local_scalar("float32")
        inv = txl.local_scalar("float32")
        peer = txl.local_scalar("uint32")
        l0 = txl.local_scalar("float32")
        l1 = txl.local_scalar("float32")
        s0 = txl.local_scalar("float32")
        s1 = txl.local_scalar("float32")
        w0 = txl.local_scalar("float32")
        w1 = txl.local_scalar("float32")
        wu = txl.local_scalar("float32")
        acc = txl.alloc_local((8,), "float32")
        oth = txl.alloc_local((8,), "float32")
        ov = txl.alloc_local((8 * BPW,), "float32")
        pk = txl.alloc_local((4,), "uint32")

        with txl.if_(r < R), txl.then_():
            txl.ptx.griddepcontrol.wait()
            txl.assign(l0, txl.float32(NEG_INF))
            txl.assign(l1, txl.float32(NEG_INF))
            txl.assign(s0, txl.float32(0.0))
            txl.assign(s1, txl.float32(0.0))
            with txl.if_(lane < ns), txl.then_():
                txl.ptx["ld.global.f32"](l0, lse.ptr_to([base + lane, i]))
                txl.ptx["ld.global.f32"](s0, lse.ptr_to([base + lane, 128 + i]))
            with txl.if_(lane + 32 < ns), txl.then_():
                txl.ptx["ld.global.f32"](l1, lse.ptr_to([base + 32 + lane, i]))
                txl.ptx["ld.global.f32"](s1, lse.ptr_to([base + 32 + lane, 128 + i]))
            for k in range(BPW):
                u = warp + WPR * k
                for e in range(8):
                    txl.assign(ov[8 * k + e], txl.float32(0.0))
                with txl.if_(u < ns), txl.then_():
                    for hf in range(2):
                        txl.ptx["ld.global.v4.f32"](
                            *[ov[8 * k + 4 * hf + e] for e in range(4)],
                            opart.ptr_to([base + u, i, d + 4 * hf]),
                        )
            txl.assign(mx, txl.max(l0, l1))
            for off in (16, 8, 4, 2, 1):
                txl.ptx.shfl_sync.bfly.b32(
                    peer, txl.reinterpret(mx, ty="uint32"), _u32(off), _u32(31), _u32(FULL)
                )
                txl.assign(mx, txl.max(mx, txl.reinterpret(peer, ty="float32")))
            txl.ptx.ex2.approx.ftz.f32(w0, l0 - mx)
            txl.assign(w0, txl.if_then_else(l0 == txl.float32(NEG_INF), txl.float32(0.0), w0))
            txl.ptx.ex2.approx.ftz.f32(w1, l1 - mx)
            txl.assign(w1, txl.if_then_else(l1 == txl.float32(NEG_INF), txl.float32(0.0), w1))
            txl.assign(den, w0 * s0 + w1 * s1)
            for off in (16, 8, 4, 2, 1):
                txl.ptx.shfl_sync.bfly.b32(
                    peer, txl.reinterpret(den, ty="uint32"), _u32(off), _u32(31), _u32(FULL)
                )
                txl.assign(den, den + txl.reinterpret(peer, ty="float32"))
            for e in range(8):
                txl.assign(acc[e], txl.float32(0.0))
            for k in range(BPW):

                txl.ptx.shfl_sync.idx.b32(
                    peer,
                    txl.reinterpret(w0 if WPR * k < 32 else w1, ty="uint32"),
                    txl.cast(warp + (WPR * k) % 32, "uint32"), _u32(31), _u32(FULL),
                )
                txl.assign(wu, txl.reinterpret(peer, ty="float32"))
                for e in range(8):
                    txl.assign(acc[e], acc[e] + wu * ov[8 * k + e])
            for hf in range(2):
                txl.ptx["st.shared.v4.f32"](
                    red.ptr_to([(warp * 2 + hf) * 128 + lane * 4]),
                    acc[4 * hf], acc[4 * hf + 1], acc[4 * hf + 2], acc[4 * hf + 3],
                )
            txl.cuda.cta_sync()
            with txl.if_(warp == 0), txl.then_():
                for w in range(1, WPR):
                    for hf in range(2):
                        txl.ptx["ld.shared.v4.f32"](
                            oth[4 * hf], oth[4 * hf + 1], oth[4 * hf + 2], oth[4 * hf + 3],
                            red.ptr_to([(w * 2 + hf) * 128 + lane * 4]),
                        )
                    for e in range(8):
                        txl.assign(acc[e], acc[e] + oth[e])
                txl.assign(
                    inv,
                    txl.if_then_else(den > txl.float32(0.0), txl.float32(1.0) / den, txl.float32(0.0)),
                )
                for e in range(4):
                    txl.ptx["cvt.rn.bf16x2.f32"](pk[e], acc[2 * e + 1] * inv, acc[2 * e] * inv)
                txl.ptx["st.global.v4.b32"](out.ptr_to([r, h, d]), pk[0], pk[1], pk[2], pk[3])

    return qsa_combine_x

SM_TOK = 136
SM_KMAX = 8
SM_TP = 48
SM_GMAX = (SM_TOK + 1) // 4
SM_VS = 520
SM_SS = 138
SM_SENT = 136
SM_NT = 5
SM_NKB = 3
MMA_SYNC = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
BULK_G2S = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"

def _norm_rope(x, wv, wcs, wsn, wd, tmp, lane):

    nb, pr, cs, sn, t1, t2, wc, ssum, sq, rs, onew, peer = tmp
    txl.ptx["mul.rn.f32"](ssum, x[0], x[0])
    for e in range(1, 4):
        txl.ptx["mul.rn.f32"](sq, x[e], x[e])
        txl.ptx["add.rn.f32"](ssum, ssum, sq)
    for off in (16, 8, 4, 2, 1):
        txl.ptx.shfl_sync.bfly.b32(
            peer, txl.reinterpret(ssum, ty="uint32"), _u32(off), _u32(31), _u32(FULL)
        )
        txl.ptx["add.rn.f32"](ssum, ssum, txl.reinterpret(peer, ty="float32"))
    txl.ptx["mul.rn.f32"](ssum, ssum, txl.float32(1.0 / 128.0))
    txl.ptx["add.rn.f32"](ssum, ssum, txl.float32(1e-6))
    txl.ptx["rsqrt.approx.f32"](rs, ssum)
    for e in range(4):
        txl.ptx["add.rn.f32"](onew, txl.float32(1.0), wv[e])
        txl.ptx["mul.rn.f32"](nb[e], x[e], rs)
        txl.ptx["mul.rn.f32"](nb[e], nb[e], onew)
    _round_bf16_4(nb, wd)
    for e in range(4):
        txl.ptx.shfl_sync.bfly.b32(
            peer, txl.reinterpret(nb[e], ty="uint32"), _u32(8), _u32(31), _u32(FULL)
        )
        txl.assign(pr[e], txl.reinterpret(peer, ty="float32"))
    with txl.if_(lane < 16), txl.then_():
        _unpack4(cs, wcs)
        _unpack4(sn, wsn)
        with txl.if_(lane < 8), txl.then_():
            for e in range(4):
                txl.assign(
                    pr[e],
                    txl.reinterpret(
                        txl.bitwise_xor(
                            txl.reinterpret(pr[e], ty="uint32"), txl.uint32(0x80000000)
                        ),
                        ty="float32",
                    ),
                )
        for e in range(4):
            txl.ptx["mul.rn.f32"](t1[e], nb[e], cs[e])
            txl.ptx["mul.rn.f32"](t2[e], pr[e], sn[e])
        _round_bf16_4(t1, wc)
        _round_bf16_4(t2, wc)
        for e in range(4):
            txl.ptx["add.rn.f32"](nb[e], t1[e], t2[e])
    txl.ptx["cvt.rn.bf16x2.f32"](wd[0], nb[1], nb[0])
    txl.ptx["cvt.rn.bf16x2.f32"](wd[1], nb[3], nb[2])

def _pool4_exact_multi(xs, wrs, wds):

    n = len(xs)
    vals = []
    for u in range(n):
        vv = [txl.alloc_local((4,), "float32") for _ in range(4)]
        for kk in range(4):
            _unpack4(vv[kk], (wrs[u][2 * kk], wrs[u][2 * kk + 1]))
        vals.append(vv)
    for e in range(4):
        for u in range(n):
            txl.ptx["add.rn.f32"](xs[u][e], vals[u][0][e], vals[u][1][e])
        for u in range(n):
            txl.ptx["add.rn.f32"](xs[u][e], xs[u][e], vals[u][2][e])
        for u in range(n):
            txl.ptx["add.rn.f32"](xs[u][e], xs[u][e], vals[u][3][e])
        for u in range(n):
            txl.ptx["mul.rn.f32"](xs[u][e], xs[u][e], txl.float32(0.25))
    for u in range(n):
        _round_bf16_4(xs[u], wds[u])

def _norm_rope_multi(xs, wv, wcss, wsns, wds, lane):

    n = len(xs)
    ssum = [txl.local_scalar("float32") for _ in range(n)]
    sq = [txl.local_scalar("float32") for _ in range(n)]
    rs = [txl.local_scalar("float32") for _ in range(n)]
    peer = [txl.local_scalar("uint32") for _ in range(n)]
    nb = [txl.alloc_local((4,), "float32") for _ in range(n)]
    pr = [txl.alloc_local((4,), "float32") for _ in range(n)]
    cs = [txl.alloc_local((4,), "float32") for _ in range(n)]
    sn = [txl.alloc_local((4,), "float32") for _ in range(n)]
    t1 = [txl.alloc_local((4,), "float32") for _ in range(n)]
    t2 = [txl.alloc_local((4,), "float32") for _ in range(n)]
    wc = [txl.alloc_local((2,), "uint32") for _ in range(n)]
    onew = txl.alloc_local((4,), "float32")
    for u in range(n):
        txl.ptx["mul.rn.f32"](ssum[u], xs[u][0], xs[u][0])
    for e in range(1, 4):
        for u in range(n):
            txl.ptx["mul.rn.f32"](sq[u], xs[u][e], xs[u][e])
            txl.ptx["add.rn.f32"](ssum[u], ssum[u], sq[u])
    for off in (16, 8, 4, 2, 1):
        for u in range(n):
            txl.ptx.shfl_sync.bfly.b32(
                peer[u], txl.reinterpret(ssum[u], ty="uint32"), _u32(off), _u32(31), _u32(FULL)
            )
        for u in range(n):
            txl.ptx["add.rn.f32"](ssum[u], ssum[u], txl.reinterpret(peer[u], ty="float32"))
    for u in range(n):
        txl.ptx["mul.rn.f32"](ssum[u], ssum[u], txl.float32(1.0 / 128.0))
        txl.ptx["add.rn.f32"](ssum[u], ssum[u], txl.float32(1e-6))
        txl.ptx["rsqrt.approx.f32"](rs[u], ssum[u])
    for e in range(4):
        txl.ptx["add.rn.f32"](onew[e], txl.float32(1.0), wv[e])
    for e in range(4):
        for u in range(n):
            txl.ptx["mul.rn.f32"](nb[u][e], xs[u][e], rs[u])
            txl.ptx["mul.rn.f32"](nb[u][e], nb[u][e], onew[e])
    for u in range(n):
        _round_bf16_4(nb[u], wds[u])
    for e in range(4):
        for u in range(n):
            txl.ptx.shfl_sync.bfly.b32(
                peer[u], txl.reinterpret(nb[u][e], ty="uint32"), _u32(8), _u32(31), _u32(FULL)
            )
            txl.assign(pr[u][e], txl.reinterpret(peer[u], ty="float32"))
    smask = txl.if_then_else(lane < 8, txl.uint32(0x80000000), txl.uint32(0))
    lo16 = lane < 16
    for u in range(n):
        _unpack4(cs[u], wcss[u])
        _unpack4(sn[u], wsns[u])
    for e in range(4):
        for u in range(n):
            txl.assign(
                pr[u][e],
                txl.reinterpret(txl.bitwise_xor(txl.reinterpret(pr[u][e], ty="uint32"), smask), ty="float32"),
            )
            txl.ptx["mul.rn.f32"](t1[u][e], nb[u][e], cs[u][e])
            txl.ptx["mul.rn.f32"](t2[u][e], pr[u][e], sn[u][e])
    for u in range(n):
        _round_bf16_4(t1[u], wc[u])
        _round_bf16_4(t2[u], wc[u])
    for e in range(4):
        for u in range(n):
            txl.ptx["add.rn.f32"](t1[u][e], t1[u][e], t2[u][e])
            txl.assign(nb[u][e], txl.if_then_else(lo16, t1[u][e], nb[u][e]))
    for u in range(n):
        txl.ptx["cvt.rn.bf16x2.f32"](wds[u][0], nb[u][1], nb[u][0])
        txl.ptx["cvt.rn.bf16x2.f32"](wds[u][1], nb[u][3], nb[u][2])

def _row_norm_multi(sqs, wds):

    n = len(sqs)
    t2 = [txl.alloc_local((4,), "float32") for _ in range(n)]
    peer = [txl.local_scalar("uint32") for _ in range(n)]
    for u in range(n):
        _unpack4(t2[u], wds[u])
        txl.ptx["mul.rn.f32"](sqs[u], t2[u][0], t2[u][0])
    for e in range(1, 4):
        for u in range(n):
            txl.ptx["fma.rn.f32"](sqs[u], t2[u][e], t2[u][e], sqs[u])
    for off in (16, 8, 4, 2, 1):
        for u in range(n):
            txl.ptx.shfl_sync.bfly.b32(peer[u], _fbits(sqs[u]), _u32(off), _u32(31), _u32(FULL))
        for u in range(n):
            txl.ptx["add.rn.f32"](sqs[u], sqs[u], txl.reinterpret(peer[u], ty="float32"))
    for u in range(n):
        txl.ptx["mul.rp.f32"](sqs[u], sqs[u], txl.float32(1.0 + 2.0**-10))
        txl.ptx["sqrt.rp.f32"](sqs[u], sqs[u])

def _small_body(r, smem, wait_dep, idxq, newk, pref, qw, kw, cos, sin, q, k, v, out,
                iq_d, ik_d, sc_d, sel_d, R, P, L, W, r_sel0, Kg, n_pg, dbg, nks):

    TP = 16 * nks
    tid = txl.thread_id()
    warp = txl.warp_id()
    lane = txl.lane_id()
    g8 = lane >> 2
    tig = lane & 3
    p = P + r
    srow = r - r_sel0
    is_sel = r >= r_sel0
    cnt = (p + 1) >> 2
    tail = p + 1 - 4 * cnt
    nvis = txl.if_then_else(is_sel, 4 * Kg + tail, p + 1)
    npre = txl.min(cnt, n_pg)
    jv = warp >> 2
    w4 = warp & 3
    h_lo = jv * 12 + g8
    h_hi = txl.min(jv * 12 + g8 + 8, 23)
    hi_ok = g8 < 4

    iqs = smem.alloc((512,), "float32", align=16)
    scs = smem.alloc((64,), "uint64", align=16)
    lohi = smem.alloc((128,), "float32", align=16)
    nrms = smem.alloc((68,), "float32", align=16)
    tokw = smem.alloc((8 * TP,), "int32", align=16)
    rcnt = smem.alloc((32,), "uint32", align=16)
    iks = smem.alloc((64 * 128,), "bfloat16", align=16)
    Ss = smem.alloc((24 * SM_SS,), "float32", align=16)
    Vs = smem.alloc((SM_TOK * SM_VS,), "bfloat16", align=128)
    vbar = smem.alloc((8,), "uint64", align=8)

    x = txl.alloc_local((4,), "float32")
    wv = txl.alloc_local((4,), "float32")
    nb = txl.alloc_local((4,), "float32")
    pr = txl.alloc_local((4,), "float32")
    cs = txl.alloc_local((4,), "float32")
    sn = txl.alloc_local((4,), "float32")
    t1 = txl.alloc_local((4,), "float32")
    t2 = txl.alloc_local((4,), "float32")
    wd = txl.alloc_local((2,), "uint32")
    wc = txl.alloc_local((2,), "uint32")
    wcs = txl.alloc_local((2,), "uint32")
    wsn = txl.alloc_local((2,), "uint32")
    ww = txl.alloc_local((2,), "uint32")
    wr = txl.alloc_local((8,), "uint32")
    wn = txl.alloc_local((8,), "uint32")
    ssum = txl.local_scalar("float32")
    sq = txl.local_scalar("float32")
    rs = txl.local_scalar("float32")
    onew = txl.local_scalar("float32")
    peer = txl.local_scalar("uint32")
    tmp = (nb, pr, cs, sn, t1, t2, wc, ssum, sq, rs, onew, peer)

    with txl.if_(tid < 32), txl.then_():
        txl.ptx["st.shared.u32"](rcnt.ptr_to([tid]), _u32(0))
    with txl.if_(tid < 24), txl.then_():
        txl.ptx["st.shared.f32"](Ss.ptr_to([tid * SM_SS + SM_SENT]), txl.float32(NEG_INF))

    qa = txl.alloc_local((64,), "uint32")
    kb = txl.alloc_local((32 * SM_NKB,), "uint32")
    sacc = txl.alloc_local((8,), "float32")
    for c in range(8):
        d0 = c * 32 + tig * 8
        txl.ptx["ld.global.nc.v4.b32"](
            qa[8 * c], qa[8 * c + 1], qa[8 * c + 2], qa[8 * c + 3], q.ptr_to([r, h_lo, d0])
        )
        txl.ptx["ld.global.nc.v4.b32"](
            qa[8 * c + 4], qa[8 * c + 5], qa[8 * c + 6], qa[8 * c + 7], q.ptr_to([r, h_hi, d0])
        )
    ntile = (p + 8) >> 3
    nmine = (ntile + 3 - w4) >> 2

    def load_k(i):
        b = 32 * (i % SM_NKB)
        tk = txl.min((w4 + 4 * i) * 8 + g8, L - 1)
        with txl.if_(i < nmine), txl.then_():
            for c in range(8):
                txl.ptx["ld.global.nc.v4.b32"](
                    kb[b + 4 * c], kb[b + 4 * c + 1], kb[b + 4 * c + 2], kb[b + 4 * c + 3],
                    k.ptr_to([tk, jv, c * 32 + tig * 8]),
                )

    for i in range(min(SM_NKB, SM_NT)):
        load_k(i)
    nr = txl.if_then_else(is_sel, (npre + 7 - warp) >> 3, 0)
    pfr = [txl.alloc_local((8,), "uint32") for _ in range(2)]
    pcs = [txl.alloc_local((2,), "uint32") for _ in range(2)]
    psn = [txl.alloc_local((2,), "uint32") for _ in range(2)]
    for rd in range(2):
        g = warp + 8 * rd
        with txl.if_(rd < nr), txl.then_():
            for kk in range(4):
                txl.ptx["ld.global.v2.b32"](
                    pfr[rd][2 * kk], pfr[rd][2 * kk + 1], pref.ptr_to([g * 4 + kk, lane * 4])
                )
            with txl.if_(lane < 16), txl.then_():
                txl.ptx["ld.global.v2.b32"](pcs[rd][0], pcs[rd][1], cos.ptr_to([g * 4, lane * 4]))
                txl.ptx["ld.global.v2.b32"](psn[rd][0], psn[rd][1], sin.ptr_to([g * 4, lane * 4]))
    with txl.if_(nr > 0), txl.then_():
        txl.ptx["ld.global.v2.b32"](ww[0], ww[1], kw.ptr_to([lane * 4]))

    ntv = (p + 8 - warp) >> 3
    with txl.if_(lane == 0), txl.then_():
        txl.ptx.mbarrier.init.shared.b64(vbar.ptr_to([warp]), txl.uint32(1))
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
            vbar.ptr_to([warp]), txl.cast(ntv * 1024, "uint32")
        )
    txl.ptx["bar.warp.sync"](_u32(FULL))
    with txl.if_(lane < ntv), txl.then_():
        tv = warp + 8 * lane
        txl.ptx[BULK_G2S](
            Vs.ptr_to([tv * SM_VS]), v.ptr_to([tv, 0, 0]), _u32(1024), vbar.ptr_to([warp])
        )

    qf = txl.alloc_local((64,), "uint32")
    for c in range(8):
        for j, src in enumerate((0, 4, 1, 5, 2, 6, 3, 7)):
            txl.assign(qf[8 * c + j], qa[8 * c + src])
    for i in range(SM_NT):
        with txl.if_(i < nmine), txl.then_():
            b = 32 * (i % SM_NKB)
            for e in range(8):
                txl.assign(sacc[e], txl.float32(0.0))

            for c in range(8):
                for hf in range(2):
                    txl.ptx[MMA_SYNC](
                        sacc[4 * hf], sacc[4 * hf + 1], sacc[4 * hf + 2], sacc[4 * hf + 3],
                        qf[8 * c + 4 * hf], qf[8 * c + 4 * hf + 1],
                        qf[8 * c + 4 * hf + 2], qf[8 * c + 4 * hf + 3],
                        kb[b + 4 * c + 2 * hf], kb[b + 4 * c + 2 * hf + 1],
                        sacc[4 * hf], sacc[4 * hf + 1], sacc[4 * hf + 2], sacc[4 * hf + 3],
                    )
            for e in range(4):
                txl.assign(sacc[e], sacc[e] + sacc[4 + e])
            col = (w4 + 4 * i) * 8 + tig * 2
            txl.ptx["st.shared.v2.f32"](Ss.ptr_to([h_lo * SM_SS + col]), sacc[0], sacc[1])
            with txl.if_(hi_ok), txl.then_():
                txl.ptx["st.shared.v2.f32"](Ss.ptr_to([h_hi * SM_SS + col]), sacc[2], sacc[3])
        if i + SM_NKB < SM_NT:
            load_k(i + SM_NKB)

    with txl.if_(is_sel), txl.then_():

        def pg_finish(g, wrb, wcb, wsb):
            _pool4_exact(x, wrb, wd)
            _unpack4(wv, ww)
            _norm_rope(x, wv, wcb, wsb, wd, tmp, lane)
            txl.ptx["st.shared.v2.b32"](
                iks.ptr_to([g * 128 + txl.bitwise_xor(lane >> 1, g & 7) * 8 + (lane & 1) * 4]),
                wd[0], wd[1],
            )
            _row_norm(sq, wd, t2, peer)
            with txl.if_(lane == 0), txl.then_():
                txl.ptx["st.shared.f32"](nrms.ptr_to([g]), sq)
            if dbg:
                with txl.if_(r == R - 1), txl.then_():
                    txl.ptx["st.global.v2.b32"](ik_d.ptr_to([g, lane * 4]), wd[0], wd[1])

        def pg_finish_multi(gs, wrbs, wcbs, wsbs):

            xs = [txl.alloc_local((4,), "float32") for _ in gs]
            wds = [txl.alloc_local((2,), "uint32") for _ in gs]
            sqs = [txl.local_scalar("float32") for _ in gs]
            _pool4_exact_multi(xs, wrbs, wds)
            _unpack4(wv, ww)
            _norm_rope_multi(xs, wv, wcbs, wsbs, wds, lane)
            for u, g in enumerate(gs):
                txl.ptx["st.shared.v2.b32"](
                    iks.ptr_to([g * 128 + txl.bitwise_xor(lane >> 1, g & 7) * 8 + (lane & 1) * 4]),
                    wds[u][0], wds[u][1],
                )
            _row_norm_multi(sqs, wds)
            with txl.if_(lane == 0), txl.then_():
                for u, g in enumerate(gs):
                    txl.ptx["st.shared.f32"](nrms.ptr_to([g]), sqs[u])
            if dbg:
                with txl.if_(r == R - 1), txl.then_():
                    for u, g in enumerate(gs):
                        txl.ptx["st.global.v2.b32"](ik_d.ptr_to([g, lane * 4]), wds[u][0], wds[u][1])

        with txl.if_(nr >= 2):
            with txl.then_():
                pg_finish_multi([warp, warp + 8], pfr, pcs, psn)
            with txl.else_():
                with txl.if_(nr == 1), txl.then_():
                    pg_finish(warp, pfr[0], pcs[0], psn[0])
        with txl.serial(txl.max(nr - 2, 0)) as it:
            g = warp + 8 * (it + 2)
            for kk in range(4):
                txl.ptx["ld.global.v2.b32"](
                    wr[2 * kk], wr[2 * kk + 1], pref.ptr_to([g * 4 + kk, lane * 4])
                )
            with txl.if_(lane < 16), txl.then_():
                txl.ptx["ld.global.v2.b32"](wcs[0], wcs[1], cos.ptr_to([g * 4, lane * 4]))
                txl.ptx["ld.global.v2.b32"](wsn[0], wsn[1], sin.ptr_to([g * 4, lane * 4]))
            pg_finish(g, wr, wcs, wsn)

        wait_dep()

        nitem = 4 + cnt - npre
        with txl.serial((nitem + 7 - warp) >> 3) as it:
            kq = warp + 8 * it
            isq = kq < 4
            g = npre + kq - 4
            pos = txl.if_then_else(isq, p, g * 4)
            with txl.if_(isq):
                with txl.then_():
                    txl.ptx["ld.global.v2.b32"](
                        wd[0], wd[1], idxq.ptr_to([srow, kq * 128 + lane * 4])
                    )
                    txl.ptx["ld.global.v2.b32"](ww[0], ww[1], qw.ptr_to([lane * 4]))
                with txl.else_():
                    for kk in range(4):
                        txl.ptx["ld.global.v2.b32"](
                            wn[2 * kk], wn[2 * kk + 1],
                            newk.ptr_to([txl.max(g * 4 + kk - P, 0), lane * 4]),
                        )
                    with txl.if_(P > 0), txl.then_():
                        for kk in range(4):
                            txl.ptx["ld.global.v2.b32"](
                                wr[2 * kk], wr[2 * kk + 1],
                                pref.ptr_to([txl.min(g * 4 + kk, P - 1), lane * 4]),
                            )
                    txl.ptx["ld.global.v2.b32"](ww[0], ww[1], kw.ptr_to([lane * 4]))
            with txl.if_(lane < 16), txl.then_():
                txl.ptx["ld.global.v2.b32"](wcs[0], wcs[1], cos.ptr_to([pos, lane * 4]))
                txl.ptx["ld.global.v2.b32"](wsn[0], wsn[1], sin.ptr_to([pos, lane * 4]))
            with txl.if_(isq):
                with txl.then_():
                    _unpack4(x, wd)
                with txl.else_():
                    for kk in range(4):
                        for h2 in range(2):
                            txl.assign(
                                wr[2 * kk + h2],
                                txl.if_then_else(
                                    g * 4 + kk >= P, wn[2 * kk + h2], wr[2 * kk + h2]
                                ),
                            )
                    _pool4_exact(x, wr, wd)
            _unpack4(wv, ww)
            _norm_rope(x, wv, wcs, wsn, wd, tmp, lane)
            _row_norm(sq, wd, t2, peer)
            with txl.if_(lane == 0), txl.then_():
                txl.ptx["st.shared.f32"](nrms.ptr_to([txl.if_then_else(isq, 64 + kq, g)]), sq)
            with txl.if_(isq):
                with txl.then_():

                    _unpack4(t2, wd)
                    for e in range(4):
                        d = lane * 4 + e
                        txl.ptx["st.shared.f32"](
                            iqs.ptr_to(
                                [(((d >> 6) * 8 + (d & 7)) * 8 + ((d >> 3) & 7)) * 4 + kq]
                            ),
                            t2[e],
                        )
                    if dbg:
                        txl.ptx["st.global.v2.b32"](
                            iq_d.ptr_to([srow, kq, lane * 4]), wd[0], wd[1]
                        )
                with txl.else_():
                    txl.ptx["st.shared.v2.b32"](
                        iks.ptr_to(
                            [g * 128 + txl.bitwise_xor(lane >> 1, g & 7) * 8 + (lane & 1) * 4]
                        ),
                        wd[0], wd[1],
                    )
                    if dbg:
                        with txl.if_(r == R - 1), txl.then_():
                            txl.ptx["st.global.v2.b32"](
                                ik_d.ptr_to([g, lane * 4]), wd[0], wd[1]
                            )

        txl.cuda.mbarrier_wait(vbar.ptr_to([warp]), 0)
        txl.cuda.cta_sync()

        jq = lane & 7
        for rd in range(-(-SM_GMAX // 32)):
          gl = rd * 32 + warp * 4 + (lane >> 3)
          with txl.if_(rd * 32 + warp * 4 < cnt), txl.then_():
            kw4 = txl.alloc_local((8,), "uint32", align=16)
            qv = txl.alloc_local((4,), "float32")
            fac = txl.alloc_local((4,), "float32")
            nq4 = txl.alloc_local((4,), "float32")
            xd = txl.local_scalar("float32")
            pf = txl.local_scalar("float32")
            s32 = txl.local_scalar("float32")
            ev = txl.local_scalar("float32")
            nqs = txl.local_scalar("float32")
            nkg = txl.local_scalar("float32")
            for t in range(2):
                txl.ptx["ld.shared.v4.b32"](
                    kw4[4 * t], kw4[4 * t + 1], kw4[4 * t + 2], kw4[4 * t + 3],
                    iks.ptr_to([gl * 128 + (txl.bitwise_xor(jq, gl & 7) + 8 * t) * 8]),
                )
            for h in range(4):
                txl.assign(fac[h], txl.float32(0.0))
            for t in range(2):
                for e in range(8):
                    wsel = kw4[4 * t + e // 2]
                    txl.assign(xd, _bf_lo(wsel) if e % 2 == 0 else _bf_hi(wsel))
                    txl.ptx["ld.shared.v4.f32"](
                        qv[0], qv[1], qv[2], qv[3], iqs.ptr_to([((t * 8 + e) * 8 + jq) * 4])
                    )
                    for h in range(4):
                        txl.ptx["fma.rn.f32"](fac[h], xd, qv[h], fac[h])
            for off in (1, 2, 4):
                for h in range(4):
                    _shfl_xor_f(pf, fac[h], off, peer)
                    txl.ptx["add.rn.f32"](fac[h], fac[h], pf)
            with txl.if_((jq == 0) & (gl < cnt)), txl.then_():
                txl.assign(s32, txl.float32(0.0))
                for h in range(4):
                    txl.ptx["add.rn.f32"](
                        s32, s32, txl.if_then_else(fac[h] > txl.float32(0.0), fac[h], txl.float32(0.0))
                    )

                txl.ptx["ld.shared.v4.f32"](nq4[0], nq4[1], nq4[2], nq4[3], nrms.ptr_to([64]))
                txl.ptx["ld.shared.f32"](nkg, nrms.ptr_to([gl]))
                txl.ptx["add.rp.f32"](nqs, nq4[0], nq4[1])
                txl.ptx["add.rp.f32"](nqs, nqs, nq4[2])
                txl.ptx["add.rp.f32"](nqs, nqs, nq4[3])
                txl.ptx["mul.rp.f32"](ev, nkg, nqs)
                txl.ptx["mul.rp.f32"](ev, ev, txl.float32(2.0**-18))
                txl.ptx["sub.rm.f32"](pf, s32, ev)
                txl.ptx["add.rp.f32"](ev, s32, ev)
                txl.ptx["st.shared.v2.f32"](lohi.ptr_to([gl * 2]), pf, ev)
                if dbg:
                    txl.ptx["st.global.f32"](sc_d.ptr_to([srow, gl]), s32)
    txl.cuda.cta_sync()

    tw = warp * TP
    with txl.if_(is_sel):
        with txl.then_():
            sA = txl.local_scalar("uint64")
            sB = txl.local_scalar("uint64")
            su = txl.alloc_local((2,), "uint64")
            rkA = txl.local_scalar("int32")
            rkB = txl.local_scalar("int32")
            m0 = txl.local_scalar("uint32")
            m1 = txl.local_scalar("uint32")
            jA = txl.local_scalar("uint32")
            jB = txl.local_scalar("uint32")
            jC = txl.local_scalar("uint32")
            lA = txl.local_scalar("float32")
            hA = txl.local_scalar("float32")
            lB = txl.local_scalar("float32")
            hB = txl.local_scalar("float32")
            lu = txl.alloc_local((4,), "float32", align=16)
            cA = txl.local_scalar("int32")
            pA = txl.local_scalar("int32")
            cB = txl.local_scalar("int32")
            pB = txl.local_scalar("int32")
            fA = txl.local_scalar("uint32")
            fB = txl.local_scalar("uint32")
            unc = txl.local_scalar("uint32")
            vA = lane < cnt
            vB = lane + 32 < cnt
            txl.assign(lA, txl.float32(0.0))
            txl.assign(hA, txl.float32(0.0))
            txl.assign(lB, txl.float32(0.0))
            txl.assign(hB, txl.float32(0.0))
            with txl.if_(vA), txl.then_():
                txl.ptx["ld.shared.v2.f32"](lA, hA, lohi.ptr_to([lane * 2]))
            with txl.if_(vB), txl.then_():
                txl.ptx["ld.shared.v2.f32"](lB, hB, lohi.ptr_to([lane * 2 + 64]))
            txl.assign(cA, 0)
            txl.assign(pA, 0)
            txl.assign(cB, 0)
            txl.assign(pB, 0)

            for k8 in range(-(-SM_GMAX // 8)):
                ub = warp + 8 * k8
                with txl.if_(ub < cnt), txl.then_():
                    txl.ptx["ld.shared.v2.f32"](lu[0], lu[1], lohi.ptr_to([ub * 2]))
                    txl.assign(cA, cA + txl.cast(lu[0] > hA, "int32"))
                    txl.assign(pA, pA + txl.cast((ub != lane) & (lu[1] >= lA), "int32"))
                    txl.assign(cB, cB + txl.cast(lu[0] > hB, "int32"))
                    txl.assign(pB, pB + txl.cast((ub != lane + 32) & (lu[1] >= lB), "int32"))
            txl.ptx["red.shared.add.u32"](
                rcnt.ptr_to([lane]),
                txl.cast(cA + (pA << 8) + (cB << 16) + (pB << 24), "uint32"),
            )
            txl.cuda.cta_sync()
            txl.ptx["ld.shared.u32"](m0, rcnt.ptr_to([lane]))
            txl.assign(cA, txl.cast(m0 & txl.uint32(0xFF), "int32"))
            txl.assign(pA, txl.cast((m0 >> txl.uint32(8)) & txl.uint32(0xFF), "int32"))
            txl.assign(cB, txl.cast((m0 >> txl.uint32(16)) & txl.uint32(0xFF), "int32"))
            txl.assign(pB, txl.cast(m0 >> txl.uint32(24), "int32"))
            txl.assign(fA, txl.cast(vA & (pA < Kg), "uint32"))
            txl.assign(fB, txl.cast(vB & (pB < Kg), "uint32"))
            txl.ptx.vote_sync.ballot.b32(
                unc,
                txl.ptx.pred(
                    txl.cast((vA & (pA >= Kg) & (cA < Kg)) | (vB & (pB >= Kg) & (cB < Kg)), "uint32")
                ),
                _u32(FULL),
            )

            with txl.if_(unc != txl.uint32(0)), txl.then_():
                glx = warp * 8 + (lane & 7)
                jqx = lane >> 3
                with txl.if_(warp * 8 < cnt), txl.then_():
                    kx = txl.alloc_local((16,), "uint32", align=16)
                    qx = txl.alloc_local((4,), "float32")
                    hx = txl.alloc_local((4,), "float32")
                    lx = txl.alloc_local((4,), "float32")
                    nqx = txl.alloc_local((4,), "float32")
                    xx = txl.local_scalar("float32")
                    sgx = txl.local_scalar("float32")
                    tx = txl.local_scalar("float32")
                    nx = txl.local_scalar("float32")
                    px = txl.local_scalar("float32")
                    shx = txl.local_scalar("float32")
                    slx = txl.local_scalar("float32")
                    hix = txl.local_scalar("float32")
                    lox = txl.local_scalar("float32")
                    zx = txl.local_scalar("float32")
                    wx = txl.local_scalar("float32")
                    for m in range(4):
                        txl.ptx["ld.shared.v4.b32"](
                            kx[4 * m], kx[4 * m + 1], kx[4 * m + 2], kx[4 * m + 3],
                            iks.ptr_to([glx * 128 + txl.bitwise_xor(jqx + 4 * m, glx & 7) * 8]),
                        )
                    txl.ptx["ld.shared.v4.f32"](nqx[0], nqx[1], nqx[2], nqx[3], nrms.ptr_to([64]))
                    txl.ptx["ld.shared.f32"](sgx, nrms.ptr_to([glx]))
                    txl.ptx["mul.rn.f32"](
                        tx, txl.max(txl.max(nqx[0], nqx[1]), txl.max(nqx[2], nqx[3])), txl.float32(8.0)
                    )
                    txl.ptx["mul.rp.f32"](sgx, sgx, tx)
                    _pow2_ceil(sgx, sgx)
                    for h in range(4):
                        txl.assign(hx[h], txl.float32(0.0))
                        txl.assign(lx[h], txl.float32(0.0))
                    for m in range(4):
                        for e in range(8):
                            wsel = kx[4 * m + e // 2]
                            txl.assign(xx, _bf_lo(wsel) if e % 2 == 0 else _bf_hi(wsel))
                            txl.ptx["ld.shared.v4.f32"](
                                qx[0], qx[1], qx[2], qx[3],
                                iqs.ptr_to([(((m >> 1) * 8 + e) * 8 + 4 * (m & 1) + jqx) * 4]),
                            )
                            for h in range(4):
                                _split_acc(hx[h], lx[h], xx, qx[h], sgx, tx, nx)
                    for h in range(4):
                        for off in (8, 16):
                            _shfl_xor_f(px, hx[h], off, peer)
                            txl.ptx["add.rn.f32"](hx[h], hx[h], px)
                            _shfl_xor_f(px, lx[h], off, peer)
                            txl.ptx["add.rn.f32"](lx[h], lx[h], px)
                    with txl.if_((jqx == 0) & (glx < cnt)), txl.then_():
                        txl.assign(shx, txl.float32(0.0))
                        txl.assign(slx, txl.float32(0.0))
                        for h in range(4):
                            txl.ptx["add.rn.f32"](wx, hx[h], lx[h])
                            txl.ptx["add.rn.f32"](
                                shx, shx, txl.if_then_else(wx > txl.float32(0.0), hx[h], txl.float32(0.0))
                            )
                            txl.ptx["add.rn.f32"](
                                slx, slx, txl.if_then_else(wx > txl.float32(0.0), lx[h], txl.float32(0.0))
                            )
                        _two_sum(hix, lox, shx, slx, zx, wx)
                        txl.ptx["add.rn.f32"](lox, lox, txl.float32(0.0))
                        txl.ptx["st.shared.u64"](
                            scs.ptr_to([glx]),
                            txl.bitwise_or(
                                txl.shift_left(txl.cast(_fbits(hix), "uint64"), txl.uint64(32)),
                                txl.cast(_key_lo(lox), "uint64"),
                            ),
                        )
                txl.cuda.cta_sync()
                txl.assign(sA, txl.uint64(0))
                txl.assign(sB, txl.uint64(0))
                with txl.if_(vA), txl.then_():
                    txl.ptx["ld.shared.u64"](sA, scs.ptr_to([lane]))
                with txl.if_(vB), txl.then_():
                    txl.ptx["ld.shared.u64"](sB, scs.ptr_to([lane + 32]))
                txl.assign(rkA, 0)
                txl.assign(rkB, 0)
                with txl.serial((cnt + 1) >> 1) as it:
                    u = it * 2
                    txl.ptx["ld.shared.v2.u64"](su[0], su[1], scs.ptr_to([u]))
                    for b in range(2):
                        ub = u + b
                        txl.assign(
                            rkA,
                            rkA + txl.cast(
                                (ub < cnt) & ((su[b] > sA) | ((su[b] == sA) & (ub < lane))), "int32"
                            ),
                        )
                        txl.assign(
                            rkB,
                            rkB + txl.cast(
                                (ub < cnt) & ((su[b] > sB) | ((su[b] == sB) & (ub < lane + 32))),
                                "int32",
                            ),
                        )
                txl.assign(fA, txl.cast(vA & (rkA < Kg), "uint32"))
                txl.assign(fB, txl.cast(vB & (rkB < Kg), "uint32"))
            selA = fA != txl.uint32(0)
            selB = fB != txl.uint32(0)
            txl.ptx.vote_sync.ballot.b32(m0, txl.ptx.pred(txl.cast(selA, "uint32")), _u32(FULL))
            txl.ptx.vote_sync.ballot.b32(m1, txl.ptx.pred(txl.cast(selB, "uint32")), _u32(FULL))
            lowm = txl.shift_left(_u32(1), txl.cast(lane, "uint32")) - _u32(1)
            txl.ptx["popc.b32"](jA, txl.bitwise_and(m0, lowm))
            txl.ptx["popc.b32"](jC, m0)
            txl.ptx["popc.b32"](jB, txl.bitwise_and(m1, lowm))
            with txl.if_(selA), txl.then_():
                txl.ptx["st.shared.v4.b32"](
                    tokw.ptr_to([tw + txl.cast(jA, "int32") * 4]),
                    txl.cast(lane * 4, "uint32"), txl.cast(lane * 4 + 1, "uint32"),
                    txl.cast(lane * 4 + 2, "uint32"), txl.cast(lane * 4 + 3, "uint32"),
                )
            with txl.if_(selB), txl.then_():
                txl.ptx["st.shared.v4.b32"](
                    tokw.ptr_to([tw + txl.cast(jC + jB, "int32") * 4]),
                    txl.cast(lane * 4 + 128, "uint32"), txl.cast(lane * 4 + 129, "uint32"),
                    txl.cast(lane * 4 + 130, "uint32"), txl.cast(lane * 4 + 131, "uint32"),
                )
            for half in range(-(-TP // 32)):
                i = lane + 32 * half
                with txl.if_((i >= 4 * Kg) & (i < TP)), txl.then_():
                    txl.ptx["st.shared.s32"](
                        tokw.ptr_to([tw + i]),
                        txl.if_then_else(i < nvis, 4 * cnt + i - 4 * Kg, SM_SENT),
                    )
            if dbg:
                with txl.if_((warp == 0) & (lane < W)), txl.then_():
                    txl.ptx["st.global.u32"](
                        sel_d.ptr_to([srow, lane]),
                        txl.if_then_else(lane == 0, m0, txl.if_then_else(lane == 1, m1, _u32(0))),
                    )
        with txl.else_():

            for half in range(-(-TP // 32)):
                i = lane + 32 * half
                with txl.if_(i < TP), txl.then_():
                    txl.ptx["st.shared.s32"](
                        tokw.ptr_to([tw + i]), txl.if_then_else(i < nvis, i, SM_SENT)
                    )

            txl.cuda.cta_sync()
    txl.ptx["bar.warp.sync"](_u32(FULL))

    with txl.if_(r < r_sel0), txl.then_():
        for w in range(8):
            txl.cuda.mbarrier_wait(vbar.ptr_to([w]), 0)
    NS = 4 * nks
    tks = txl.alloc_local((NS,), "int32")
    tlv = txl.alloc_local((nks,), "int32")
    sv = txl.alloc_local((2 * NS,), "float32")
    mxs = [txl.alloc_local((8,), "float32") for _ in range(2)]
    nmu = txl.alloc_local((2,), "float32")
    rl = txl.alloc_local((2,), "float32")
    pu = txl.alloc_local((2,), "uint32")
    sm2 = txl.alloc_local((NS,), "uint64")
    pk = txl.local_scalar("uint64")
    pa = txl.alloc_local((4 * nks,), "uint32")
    for ks in range(nks):
        for u in range(4):
            txl.ptx["ld.shared.s32"](
                tks[4 * ks + u], tokw.ptr_to([tw + ks * 16 + tig * 2 + (u & 1) + 8 * (u >> 1)])
            )
    for ks in range(nks):
        txl.ptx["ld.shared.s32"](
            tlv[ks], tokw.ptr_to([tw + ks * 16 + (lane & 7) + 8 * ((lane >> 3) & 1)])
        )
    for j in range(NS):
        txl.ptx["ld.shared.f32"](sv[j], Ss.ptr_to([h_lo * SM_SS + tks[j]]))
        txl.ptx["ld.shared.f32"](sv[NS + j], Ss.ptr_to([h_hi * SM_SS + tks[j]]))

    vf = txl.alloc_local((16 * nks,), "uint32")
    for n2 in range(4):
        dcol = jv * 256 + w4 * 64 + n2 * 16 + 8 * (lane >> 4)
        for ks in range(nks):
            b = 4 * (nks * n2 + ks)
            txl.ptx["ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"](
                vf[b], vf[b + 1], vf[b + 2], vf[b + 3],
                Vs.ptr_to([txl.min(tlv[ks], p) * SM_VS + dcol]),
            )
    mrow = []
    for hr in range(2):
        vals = [sv[NS * hr + j] for j in range(NS)]
        k = 0
        while len(vals) > 1:
            nv = []
            i = 0
            while i < len(vals):
                rem = len(vals) - i
                if rem == 1:
                    nv.append(vals[i])
                    i += 1
                    continue
                if rem >= 3:
                    txl.ptx["max.f32"](mxs[hr][k], vals[i], vals[i + 1], vals[i + 2])
                    i += 3
                else:
                    txl.ptx["max.f32"](mxs[hr][k], vals[i], vals[i + 1])
                    i += 2
                nv.append(mxs[hr][k])
                k += 1
            vals = nv
        mrow.append(vals[0])
    for off in (1, 2):
        for hr in range(2):
            txl.ptx.shfl_sync.bfly.b32(
                pu[hr], txl.reinterpret(mrow[hr], ty="uint32"), _u32(off), _u32(31), _u32(FULL)
            )
        for hr in range(2):
            txl.ptx["max.f32"](mrow[hr], mrow[hr], txl.reinterpret(pu[hr], ty="float32"))

    for hr in range(2):
        txl.assign(nmu[hr], txl.float32(0.0) - mrow[hr] * txl.float32(SL2))
    for j in range(NS):
        txl.ptx["fma.rn.ftz.f32x2"](
            pk,
            txl.cuda.make_float2(sv[j], sv[NS + j]),
            txl.cuda.make_float2(txl.float32(SL2), txl.float32(SL2)),
            txl.cuda.make_float2(nmu[0], nmu[1]),
        )
        txl.ptx.ex2.approx.ftz.f32(sv[j], txl.cuda.float2_x(pk))
        txl.ptx.ex2.approx.ftz.f32(sv[NS + j], txl.cuda.float2_y(pk))

    for ks in range(nks):
        for hf in range(2):
            for hr in range(2):
                j = NS * hr + 4 * ks + 2 * hf
                txl.ptx["cvt.rn.bf16x2.f32"](pa[4 * ks + 2 * hf + hr], sv[j + 1], sv[j])

    oacc = txl.alloc_local((32,), "float32")
    ow = txl.local_scalar("uint32")
    for e in range(32):
        txl.assign(oacc[e], txl.float32(0.0))
    for n2 in range(4):
        for ks in range(nks):
            b = 4 * (nks * n2 + ks)
            for half in range(2):
                o = 8 * n2 + 4 * half
                txl.ptx[MMA_SYNC](
                    oacc[o], oacc[o + 1], oacc[o + 2], oacc[o + 3],
                    pa[4 * ks], pa[4 * ks + 1], pa[4 * ks + 2], pa[4 * ks + 3],
                    vf[b + 2 * half], vf[b + 2 * half + 1],
                    oacc[o], oacc[o + 1], oacc[o + 2], oacc[o + 3],
                )

    accs = []
    for j in range(0, NS, 2):
        k = j // 2
        txl.ptx["add.rn.ftz.f32x2"](
            sm2[k],
            txl.cuda.make_float2(sv[j], sv[NS + j]),
            txl.cuda.make_float2(sv[j + 1], sv[NS + j + 1]),
        )
        accs.append(k)
    while len(accs) > 1:
        nxt = []
        for i in range(0, len(accs) - 1, 2):
            txl.ptx["add.rn.ftz.f32x2"](sm2[accs[i]], sm2[accs[i]], sm2[accs[i + 1]])
            nxt.append(accs[i])
        if len(accs) % 2:
            nxt.append(accs[-1])
        accs = nxt
    txl.assign(rl[0], txl.cuda.float2_x(sm2[accs[0]]))
    txl.assign(rl[1], txl.cuda.float2_y(sm2[accs[0]]))
    for off in (1, 2):
        for hr in range(2):
            txl.ptx.shfl_sync.bfly.b32(
                pu[hr], txl.reinterpret(rl[hr], ty="uint32"), _u32(off), _u32(31), _u32(FULL)
            )
        for hr in range(2):
            txl.assign(rl[hr], rl[hr] + txl.reinterpret(pu[hr], ty="float32"))

    for hr in range(2):
        txl.ptx.rcp.approx.ftz.f32(rl[hr], rl[hr])

    ob = warp * (12 * 72)
    for nt in range(8):
        cw = nt * 8 + tig * 2
        txl.ptx["cvt.rn.bf16x2.f32"](ow, oacc[4 * nt + 1] * rl[0], oacc[4 * nt] * rl[0])
        txl.ptx["st.shared.b32"](iks.ptr_to([ob + g8 * 72 + cw]), ow)
        with txl.if_(hi_ok), txl.then_():
            txl.ptx["cvt.rn.bf16x2.f32"](ow, oacc[4 * nt + 3] * rl[1], oacc[4 * nt + 2] * rl[1])
            txl.ptx["st.shared.b32"](iks.ptr_to([ob + (g8 + 8) * 72 + cw]), ow)
    txl.ptx["bar.warp.sync"](_u32(FULL))
    ov = txl.alloc_local((4,), "uint32")
    for it in range(3):
        orow = it * 4 + (lane >> 3)
        oc = (lane & 7) * 8
        txl.ptx["ld.shared.v4.b32"](ov[0], ov[1], ov[2], ov[3], iks.ptr_to([ob + orow * 72 + oc]))
        txl.ptx["st.global.v4.b32"](
            out.ptr_to([r, jv * 12 + orow, w4 * 64 + oc]), ov[0], ov[1], ov[2], ov[3]
        )

def _make_small(dbg, nks=3):

    R = txl.Var("R", txl.int32)
    P = txl.Var("P", txl.int32)
    L = txl.Var("L", txl.int32)
    NQ = txl.Var("NQ", txl.int32)
    G = txl.Var("G", txl.int32)
    W = txl.Var("W", txl.int32)
    GP = txl.Var("GP", txl.int32)
    TP = 16 * nks

    @txl.kernel()
    def qsa_small(
        idxq: txl.Tensor((NQ, 512), "bfloat16"),
        newk: txl.Tensor((R, 128), "bfloat16"),
        pref: txl.Tensor((P, 128), "bfloat16"),
        qw: txl.Tensor((128,), "bfloat16"),
        kw: txl.Tensor((128,), "bfloat16"),
        cos: txl.Tensor((L, 64), "bfloat16"),
        sin: txl.Tensor((L, 64), "bfloat16"),
        q: txl.Tensor((R, 24, 256), "bfloat16"),
        k: txl.Tensor((L, 2, 256), "bfloat16"),
        v: txl.Tensor((L, 2, 256), "bfloat16"),
        out: txl.Tensor((R, 24, 256), "bfloat16"),
        iq_d: txl.Tensor((NQ, 4, 128), "bfloat16"),
        ik_d: txl.Tensor((G, 128), "bfloat16"),
        sc_d: txl.Tensor((NQ, GP), "float32"),
        sel_d: txl.Tensor((NQ, W), "uint32"),
        R: R,
        P: P,
        L: L,
        NQ: NQ,
        G: G,
        W: W,
        GP: GP,
        r_sel0: "int32",
        Kg: "int32",
        n_pg: "int32",
    ):
        txl.device_entry(
            launch=_launch(R, 256, True),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=CFG,
        )
        _small_body(
            txl.cta_id(), txl.smem_pool(), txl.ptx.griddepcontrol.wait,
            idxq, newk, pref, qw, kw, cos, sin, q, k, v, out, iq_d, ik_d, sc_d, sel_d,
            R, P, L, W, r_sel0, Kg, n_pg, dbg, nks,
        )

    return qsa_small

def _make_fsmall(dbg, nks, BN, ABOX, KC):

    c = _gemm_t_cfg(BN, ABOX, KC)
    assert c["WPG"] == 1
    R = txl.Var("R", txl.int32)
    P = txl.Var("P", txl.int32)
    L = txl.Var("L", txl.int32)
    NQ = txl.Var("NQ", txl.int32)
    G = txl.Var("G", txl.int32)
    W = txl.Var("W", txl.int32)
    GP = txl.Var("GP", txl.int32)

    @txl.kernel()
    def qsa_fsmall(
        hid: txl.Tensor((R, G_K), "bfloat16"),
        proj: txl.Tensor((G_N, G_K), "bfloat16"),
        idxq: txl.Tensor((NQ, 512), "bfloat16"),
        newk: txl.Tensor((R, 128), "bfloat16"),
        pref: txl.Tensor((P, 128), "bfloat16"),
        qw: txl.Tensor((128,), "bfloat16"),
        kw: txl.Tensor((128,), "bfloat16"),
        cos: txl.Tensor((L, 64), "bfloat16"),
        sin: txl.Tensor((L, 64), "bfloat16"),
        q: txl.Tensor((R, 24, 256), "bfloat16"),
        k: txl.Tensor((L, 2, 256), "bfloat16"),
        v: txl.Tensor((L, 2, 256), "bfloat16"),
        out: txl.Tensor((R, 24, 256), "bfloat16"),
        iq_d: txl.Tensor((NQ, 4, 128), "bfloat16"),
        ik_d: txl.Tensor((G, 128), "bfloat16"),
        sc_d: txl.Tensor((NQ, GP), "float32"),
        sel_d: txl.Tensor((NQ, W), "uint32"),
        hsync: txl.Tensor((2,), "uint32"),
        R: R,
        P: P,
        L: L,
        NQ: NQ,
        G: G,
        W: W,
        GP: GP,
        r_sel0: "int32",
        Kg: "int32",
        n_pg: "int32",
        n_kc: "int32",
        n_qc: "int32",
    ):
        a_map, b_map = _gemm_t_maps(BN, ABOX, KC, hid, proj, R)
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=n_kc + n_qc + R, block=256),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=CFG,
        )
        cta = txl.cta_id()
        n_g = n_kc + n_qc
        smem = txl.smem_pool()

        def wait_gemm():

            tid = txl.thread_id()
            hv = txl.local_scalar("uint32", init=txl.uint32(0))
            with txl.if_(tid == 0), txl.then_():
                txl.cuda.wait_until(hv, hsync.ptr_to([0]), lambda x: x >= txl.cast(n_g, "uint32"))
            txl.cuda.cta_sync()
            with txl.if_(tid == 224), txl.then_():
                dn = txl.local_scalar("uint32")
                txl.ptx.atom.global_.add.u32(dn, hsync.ptr_to([1]), txl.uint32(1))
                with txl.if_(dn == txl.cast(R - r_sel0 - 1, "uint32")), txl.then_():
                    txl.ptx["st.relaxed.gpu.global.u32"](hsync.ptr_to([0]), _u32(0))
                    txl.ptx["st.relaxed.gpu.global.u32"](hsync.ptr_to([1]), _u32(0))

        with txl.if_(cta < n_g):
            with txl.then_():
                _gemm_t_body(
                    BN, ABOX, KC, a_map, b_map, idxq, newk, R, r_sel0, n_kc, n_qc, cta, smem,
                    ld_last=4, tma_warp=5, mma_warp=6, n_warps=8,
                )
                with txl.if_(txl.thread_id() == 0), txl.then_():
                    txl.ptx.fence.acq_rel.gpu()
                    txl.ptx["red.relaxed.gpu.global.add.u32"](hsync.ptr_to([0]), _u32(1))
            with txl.else_():
                smem.pool.move_base_to(0)
                _small_body(
                    cta - n_g, smem, wait_gemm,
                    idxq, newk, pref, qw, kw, cos, sin, q, k, v, out, iq_d, ik_d, sc_d, sel_d,
                    R, P, L, W, r_sel0, Kg, n_pg, dbg, nks,
                )

    return qsa_fsmall

_EXEC = {}
_STREAMS = {}
DEBUG = None

def _get(name, factory, *args):
    key = (name,) + args
    ex = _EXEC.get(key)
    if ex is None:
        ex = compile_kernel(factory(*args).func, backend_config=CFG)
        _EXEC[key] = ex
    return ex

def _side_streams(dev):

    key = str(dev)
    if key not in _STREAMS:
        lo, hi = torch.cuda.Stream.priority_range()
        _STREAMS[key] = (
            torch.cuda.Stream(device=dev, priority=hi),
            torch.cuda.Stream(device=dev, priority=lo),
        )
    return _STREAMS[key]

def _attn_plan(mts, R, P, nsm):
    tiles = [(mt, (P + min(R, 10 * mt + 10) + 127) // 128) for mt in mts]
    total = 2 * sum(nt for _, nt in tiles)

    S = max(2 if len(tiles) >= 4 else 1, -(-total // nsm))

    while S < max(nt for _, nt in tiles) and 2 * sum(-(-nt // S) for _, nt in tiles) > nsm:
        S += 1
    work, comb = [], []
    slot = 0
    for mt, nt in tiles:
        ns = -(-nt // S)
        per = -(-nt // ns)
        spans = [(s * per, min(nt, (s + 1) * per)) for s in range(ns)]
        spans = [sp for sp in spans if sp[1] > sp[0]]
        assert len(spans) <= MAX_SPLITS
        for j in range(2):
            if len(spans) == 1:
                work.append((mt, j, 0, nt, -1))
            else:
                comb.append((mt, j, slot, len(spans)))
                for s, (b0, e0) in enumerate(spans):
                    work.append((mt, j, b0, e0, slot + s))
                slot += len(spans)
    work.sort(key=lambda w: -(w[3] - w[2]))
    return work, comb, slot

class _AttnPart:

    def __init__(self, mts, R, P, nsm, dev):
        work, comb, nslots = _attn_plan(mts, R, P, nsm)
        self.work = work
        self.comb = comb
        self.work_t = torch.tensor([list(w) + [0, 0, 0] for w in work], dtype=torch.int32, device=dev)
        self.NW = len(work)
        self.NP = max(nslots, 1)
        self.opart = torch.empty(self.NP, 128, 256, dtype=torch.float32, device=dev)
        self.lse = torch.empty(self.NP, 256, dtype=torch.float32, device=dev)
        self.NC = len(comb)
        self.comb_t = (
            torch.tensor(comb, dtype=torch.int32, device=dev)
            if comb
            else torch.zeros(1, 4, dtype=torch.int32, device=dev)
        )

def setup(data, budget):
    hidden = data["hidden"]
    proj = data["projection"]
    pref = data["prefix_keys"]
    qw, kw = data["qw"], data["kw"]
    cos, sin = data["cos"], data["sin"]
    q, k, v = data["q"], data["k"], data["v"]
    out, newk = data["output"], data["new_keys"]
    dev = q.device
    R = hidden.shape[0]
    P = pref.shape[0]
    L = P + R
    Kg = budget // 4
    r_sel0 = min(R, max(0, 4 * Kg + 3 - P))
    nsel = R - r_sel0
    W = (L + 127) // 128
    n_groups = L // 4
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    n_mt = (R + 9) // 10
    mt_split = r_sel0 // 10 if nsel > 0 else n_mt

    BN = 16 if R <= 128 else 64
    MM = 64 if R <= 128 else 128
    ABOX = MM if R > 64 else max(8, -(-R // 8) * 8)
    KC = 4 if ABOX <= 64 else 2
    n_pg = P // 4
    if MM == 64:
        gemm = _get("gemm_t", _make_gemm_t, BN, ABOX, KC, True)
    else:

        beside_dense = nsel > 0 and mt_split > 0 and not (1 <= Kg <= SM_KMAX and L <= SM_TOK)
        gemm = _get("gemm", _make_gemm, BN, ABOX, KC, MM, True, beside_dense)
    NQ = max(nsel, 1)
    idxq = torch.empty(NQ, 512, dtype=torch.bfloat16, device=dev)
    sel = torch.zeros(NQ, W, dtype=torch.int32, device=dev).view(torch.uint32)
    n_kc = -(-R // MM) * (128 // BN)
    n_qc = (-(-nsel // MM) * (512 // BN)) if nsel > 0 else 0

    keep = [idxq, sel]
    pre_main, post_main, side1, side2 = [], [], [], []
    pre_main.append(lambda: gemm(hidden, proj, idxq, newk, R, NQ, r_sel0, n_kc, n_qc))

    if nsel > 0 and 1 <= Kg <= SM_KMAX and L <= SM_TOK:

        dbg = DEBUG is not None
        nks = -(-(4 * Kg + 3) // 16)
        Gd = max(n_groups, 1) if dbg else 1
        iq_d = torch.zeros(NQ, 4, 128, dtype=torch.bfloat16, device=dev)
        ik_d = torch.zeros(Gd, 128, dtype=torch.bfloat16, device=dev)
        sc_d = torch.zeros(NQ, Gd, dtype=torch.float32, device=dev)
        keep += [iq_d, ik_d, sc_d]
        if MM == 64 and ABOX <= 16:
            fs = _get("fsmall", _make_fsmall, dbg, nks, BN, ABOX, KC)
            hsync = torch.zeros(2, dtype=torch.int32, device=dev).view(torch.uint32)
            keep.append(hsync)
            pre_main[:] = [
                lambda: fs(
                    hidden, proj, idxq, newk, pref, qw, kw, cos, sin, q, k, v, out,
                    iq_d, ik_d, sc_d, sel, hsync,
                    R, P, L, NQ, Gd, W, Gd, r_sel0, Kg, n_pg, n_kc, n_qc,
                )
            ]
        else:
            fused = _get("small", _make_small, dbg, nks)
            pre_main.append(
                lambda: fused(
                    idxq, newk, pref, qw, kw, cos, sin, q, k, v, out, iq_d, ik_d, sc_d, sel,
                    R, P, L, NQ, Gd, W, Gd, r_sel0, Kg, n_pg,
                )
            )
        if dbg:
            DEBUG.clear()
            DEBUG.update(
                idxq=idxq, sel=sel, r_sel0=r_sel0, nsel=nsel, iq=iq_d, ik=ik_d, sc=sc_d,
                calls=(pre_main, [], [], []),
            )

        def run_small(_keep=keep):
            for c in pre_main:
                c()

        return run_small

    dense_tab = None
    if mt_split > 0:
        dense_items = _pattn_items(range(0, mt_split), R, P)
        ncta_d = min(nsm - PATTN_RESERVE if nsel > 0 else nsm, len(dense_items))
        dense_tab = torch.tensor(dense_items, dtype=torch.int32, device=dev)
        dense_ctr = torch.zeros(2, dtype=torch.int32, device=dev).view(torch.uint32)
    sel_nsm = PATTN_RESERVE if (dense_tab is not None and nsel > 0) else nsm
    selp = _AttnPart(list(range(mt_split, n_mt)), R, P, sel_nsm, dev) if mt_split < n_mt else None
    dense = None

    def _combine_for(part):
        mns = max(c[3] for c in part.comb)
        if mns <= COMB_X_MAX_NS:
            wpr = 4 if mns > 8 else 2
            return _get("combine_x", _make_combine_x, wpr, -(-mns // wpr))
        return _get("combine", _make_combine)

    if nsel > 0:
        GPW = W * 32
        GPT = max(1, -(-GPW // 512))
        GPT = 1 << (GPT - 1).bit_length()
        if GPT > 16:

            raise NotImplementedError(f"chunk end {L} past the selection kernels' 32768-token limit")
        GP = 512 * GPT
        iq = torch.empty(NQ, 4, 128, dtype=torch.bfloat16, device=dev)
        ik = torch.empty(max(n_groups, 1), 128, dtype=torch.bfloat16, device=dev)
        G = ik.shape[0]
        NN = NQ * 4 + G
        nrm = torch.empty(NN, dtype=torch.float32, device=dev)
        keep += [iq, ik, nrm]
        fused_sel = mt_split == 0

        early_sel = fused_sel and -(-nsel // CSEL_CR) <= CSEL_EARLY_MAX_CL
        prep = _get("prep", _make_prep, True, early_sel)

        if fused_sel:
            NCL = -(-nsel // CSEL_CR)
            csel = _get("csel", _make_csel, GPT, CSEL_CR, DEBUG is not None)
        else:
            NB_S = 32 if NQ * 4 <= 32 else 64
            scores = _get("scores_tc", _make_scores_tc, NB_S)
            n_mt_s = -(-n_groups // 128)
            n_nt_s = -(-(NQ * 4) // NB_S)
            select = _get("select_band", _make_select_band, GPT)
        sk = torch.empty(NQ, GP, dtype=torch.int32, device=dev).view(torch.uint32)
        keep.append(sk)

        n_ind = (n_pg + 7) // 8
        pre_main.append(
            lambda: prep(
                idxq, newk, pref, qw, kw, cos, sin, iq, ik, nrm, R, P, L, G, NQ, NN,
                r_sel0, nsel, n_pg, n_groups, n_ind,
            )
        )
        if fused_sel:
            post_main.append(
                lambda: csel(sk, nrm, ik, iq, sel, NQ, GP, W, G, NN, P, r_sel0, Kg, NCL)
            )
        else:
            post_main.append(lambda: scores(ik, iq, sk, G, NQ, GP, P, r_sel0, n_mt_s, n_nt_s))
            post_main.append(lambda: select(sk, nrm, ik, iq, sel, NQ, GP, W, G, NN, P, r_sel0, Kg))

    if selp is not None:
        attn_s = _get("attn", _make_attn, True)
        keep.append(selp)
        post_main.append(
            lambda: attn_s(
                q, k, v, out, sel, selp.work_t, selp.opart, selp.lse,
                R, L, NQ, W, selp.NW, selp.NP, P, r_sel0,
            )
        )
        if selp.NC > 0:
            comb_s = _combine_for(selp)
            post_main.append(
                lambda: comb_s(selp.opart, selp.lse, out, selp.comb_t, R, selp.NC, selp.NP)
            )
    if dense_tab is not None:
        pattn = _get("pattn", _make_pattn)
        keep += [dense_tab, dense_ctr]
        tgt = side2 if nsel > 0 else post_main
        NId = dense_tab.shape[0]
        tgt.append(lambda: pattn(q, k, v, out, dense_tab, dense_ctr, R, L, NId, P, ncta_d))

    s_hi, s_lo = _side_streams(dev)
    ev0 = torch.cuda.Event()
    ev1 = torch.cuda.Event()
    ev2 = torch.cuda.Event()

    if DEBUG is not None:
        DEBUG.clear()
        DEBUG.update(
            idxq=idxq, sel=sel, r_sel0=r_sel0, nsel=nsel, dense=dense, selp=selp, dense_tab=dense_tab
        )
        if nsel > 0:
            DEBUG.update(iq=iq, ik=ik, nrm=nrm, sk=sk)
        DEBUG["calls"] = (pre_main, post_main, side1, side2)

    def run(_keep=keep):
        cur = torch.cuda.current_stream(dev)
        if not side2:
            for c in pre_main:
                c()
            for c in post_main:
                c()
            return

        ev0.record(cur)
        s_hi.wait_event(ev0)
        with torch.cuda.stream(s_hi):
            for c in pre_main:
                c()
        s_lo.wait_event(ev0)
        with torch.cuda.stream(s_lo):
            for c in side2:
                c()
        ev2.record(s_lo)
        with torch.cuda.stream(s_hi):
            for c in post_main:
                c()
        ev1.record(s_hi)
        cur.wait_event(ev1)
        cur.wait_event(ev2)

    return run


CONFIGS = [{"label": "full_suite"}]


def run_test(*, compare_baseline=False, **kwargs):
    """Run all correctness gates. Set compare_baseline=True to also time the baseline."""
    from tirx_kernels.qsa._qsa_prefill import benchmark
    from tirx_kernels.qsa import rubin_qsa_prefill as candidate

    rows = benchmark.run_suite(
        compare_baseline=compare_baseline,
        candidate_fn=benchmark.tirx_run,
        candidate_prepare_fn=lambda *args: benchmark.tirx_prepare(candidate, *args),
    )
    if not rows or not all(row["passed"] for row in rows):
        raise AssertionError("Workload correctness check failed")
    return rows
