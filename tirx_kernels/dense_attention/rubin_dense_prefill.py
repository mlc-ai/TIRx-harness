# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Dense BF16 prefill with tiled online softmax and split-work reduction."""

import ctypes
import math

import torch
import tvm_ffi
import tvm_tirx

import tirx_kernels.tirx_lite as txl

KERNEL_META = {
    "name": "rubin_dense_prefill",
    "category": "dense_attention",
    "runtime_cuda_archs": ["sm_107a"],
}

NUM_HEADS = 8
BLK_M = 128
BLK_N = 128
MMA_N = 128
MMA_K = 16
Q_STAGES = 2

EPI_C64, EPI_NC64, EPI_C128, EPI_NC128 = "tma", "tma", "tma", "direct"
KV_C64, KV_NC64, KV_C128, KV_NC128 = 10, 10, 3, 5
STATS_MODE = "auto"
EMU_PAIRS_D64 = 0

EMU_PAIRS_D128 = 0

F16_PAIRS_D64 = 0
F16_PAIRS_D128 = 0

MMA_SUM_D64 = False

COMB_PF_D64 = 2
COMB_PF_D128 = 2

SPLIT_C64 = "6:3:10"
SPLIT_NC64 = "6:3:10"
SPLIT_C128 = "4:2:2"
SPLIT_NC128 = "6:3:10"

EPI_LONG_C128 = ("warp", 4)
LONG_S_C128 = 16384

def _check_precision_knobs():

    assert F16_PAIRS_D64 == 0 and F16_PAIRS_D128 == 0, "FP16 exponentiation is not allowed"
    assert EMU_PAIRS_D64 == 0 and EMU_PAIRS_D128 == 0, "non-FP32-accurate exp emulation is not allowed"
    assert not MMA_SUM_D64, "the denominator must use the pre-rounding FP32 probabilities"
    assert SUM_EARLY_D64 and SUM_EARLY_D128

def _epi_cfg(head_dim, is_causal, seq_len):
    if head_dim == 128 and is_causal and EPI_LONG_C128 and seq_len >= LONG_S_C128:
        return EPI_LONG_C128
    name = ("C" if is_causal else "NC") + str(head_dim)
    kv = globals()["KV_" + name]
    if head_dim == 64 and MMA_SUM_D64:
        kv = min(kv, 9)
    return globals()["EPI_" + name], kv

def _split_cfg(head_dim, is_causal):
    cfg = {(64, True): SPLIT_C64, (64, False): SPLIT_NC64,
           (128, True): SPLIT_C128, (128, False): SPLIT_NC128}[(head_dim, is_causal)]
    k, p, r = (int(x) for x in cfg.split(":"))
    assert 1 <= k <= 2 * p and 1 <= p <= 3
    return k, p, r

CORR_STANDIN = True

CPF = True
CPF_D64 = False
LDRED_ROWMAX = True

SUM_EARLY_D64 = True
SUM_EARLY_D128 = True

SEP_P_D64 = True
SEP_P_MIN_S_CAUSAL = 8192

SEP_P_ORDER_C = "qpqp"
SEP_P_ORDER_NC = "qqpp"
TMEM_DEPTH = 2
N_COLS_TMEM = 512
SOFTMAX_LD_CHUNK = 32
TMEM_EPI_LD_SIZE = 16
BF16_BYTES = 2
NUM_SMS = 212
ARCH = "sm_107a"

CLUSTER_MIN_S_NC = {64: 32768, 128: 16384}

CL_C_MIN_64 = 0
CL_C_MIN_128 = 32768

def _cluster(head_dim, is_causal, seq_len):
    if is_causal:
        lim = {64: CL_C_MIN_64, 128: CL_C_MIN_128}.get(head_dim, 0)
        return 2 if lim and seq_len >= lim else 1
    if not CLUSTER_MIN_S_NC.get(head_dim):
        return 1
    return 2 if seq_len >= CLUSTER_MIN_S_NC[head_dim] else 1

MMA2_D128 = True

def _kernel_cfg(head_dim, is_causal, seq_len):

    epi, kv = _epi_cfg(head_dim, is_causal, seq_len)
    cl = _cluster(head_dim, is_causal, seq_len)
    mma2 = bool(MMA2_D128) and head_dim == 128 and cl == 2
    return (
        _sep_p(head_dim, is_causal, seq_len),
        epi,
        kv * 2 if mma2 else kv,
        cl,
        mma2,
    )

MODE_FULL = 0
MODE_PRODUCER = 1
MODE_COMBINER = 2
MAX_NS = 3
BAR_SM_MERGE = 9
BAR_CORR_PUB = 11
BAR_EXP_TOKEN = 12

EXP_TOKEN_D64 = True
EXP_TOKEN_D128 = False

TMA_G2S_3D = "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::1"
TMA_G2S_3D_MC = (
    "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
)
TMA_G2S_4D_MC = (
    "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
)
TMA_G2S_4D = "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::1"
TMA_S2G_3D = "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group"
TMA_S2G_4D = "cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group"
MMA_F16 = "tcgen05.mma.cta_group::1.kind::f16"
TMEM_LD_16 = "tcgen05.ld.sync.aligned.32x32b.x16.b32"
TMEM_LD_32 = "tcgen05.ld.sync.aligned.32x32b.x32.b32"
TMEM_LD_RED_32 = "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32"
TMEM_ST_16 = "tcgen05.st.sync.aligned.32x32b.x16.b32"
TMEM_ALLOC = "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"
TMEM_DEALLOC = "tcgen05.dealloc.cta_group::1.sync.aligned.b32"
TMEM_ALLOC_X = "tcgen05.alloc.exclusive.cta_group::1.sync.aligned.shared::cta.b32"
TMEM_DEALLOC_X = "tcgen05.dealloc.exclusive.cta_group::1.sync.aligned.b32"
TMEM_RELINQUISH = "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"
TCGEN05_COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"

TMA_G2S_4D_2CTA = (
    "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2"
)
MMA_F16_2CTA = "tcgen05.mma.cta_group::2.kind::f16"
TMEM_ALLOC_2CTA = "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32"
TMEM_DEALLOC_2CTA = "tcgen05.dealloc.cta_group::2.sync.aligned.b32"
TMEM_RELINQUISH_2CTA = "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned"
TCGEN05_COMMIT_2CTA = (
    "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64"
)
MAX3_F32 = "max.f32"

POLY_EX2_DEG3 = (1.0, 0.6951461434364319, 0.22756439447402954, 0.07711908966302872)
FP32_ROUND_INT = float(2**23 + 2**22)

def _idesc(m, n, trans_b):

    return (
        (1 << 4)
        | (1 << 7)
        | (1 << 10)
        | ((1 << 16) if trans_b else 0)
        | ((n >> 3) << 17)
        | ((m >> 4) << 24)
    )

def ceildiv(a, b):
    return (a + b - 1) // b

def _sep_p(head_dim, is_causal, seq_len):
    if not SEP_P_D64 or head_dim != 64:
        return False
    return (not is_causal) or seq_len >= SEP_P_MIN_S_CAUSAL

_check_precision_knobs()

def make_kernel(HEAD_DIM, is_causal, cfg):
    _check_precision_knobs()
    sep_p, EPI_MODE, KV_DEPTH, CL, MMA2 = cfg
    assert HEAD_DIM in (64, 128)
    SUM_EARLY = SUM_EARLY_D64 if HEAD_DIM == 64 else SUM_EARLY_D128
    assert EPI_MODE in ("tma", "warp", "direct")

    if STATS_MODE == "auto":
        CROSS_STAGE = HEAD_DIM == 128
    else:
        CROSS_STAGE = STATS_MODE == "cross"
    D_HALVES = HEAD_DIM // 64
    EARLY_Q_RELEASE = True
    k_split16, P_SPLIT_Q, _ = _split_cfg(HEAD_DIM, is_causal)
    K_SPLIT = k_split16 * MMA_K
    SEP_P = bool(sep_p) and HEAD_DIM == 64

    EXP_TOKEN = (EXP_TOKEN_D64 and SEP_P and not is_causal and CL == 1) if HEAD_DIM == 64 else EXP_TOKEN_D128
    SEP_P_ORDER = SEP_P_ORDER_C if is_causal else SEP_P_ORDER_NC
    assert SEP_P_ORDER in ("qqpp", "qpqp")
    assert CL in (1, 2)
    assert not MMA2 or (CL == 2 and HEAD_DIM == 128 and not SEP_P)
    KV_HALF_BYTES = BLK_N * HEAD_DIM * BF16_BYTES // 2

    KV_SLOT_BYTES = KV_HALF_BYTES if MMA2 else BLK_N * HEAD_DIM * BF16_BYTES
    MMA_OP = MMA_F16_2CTA if MMA2 else MMA_F16
    MMA_LANES = (txl.uint32(0),) * (8 if MMA2 else 4)
    CG = 2 if MMA2 else 1
    MMA2_MASK = 3 if MMA2 else None
    KV_MASK = (1 << CL) - 1 if CL > 1 else None

    MMA_SUM = bool(MMA_SUM_D64) and HEAD_DIM == 64
    assert not (MMA_SUM and MMA2)
    O_W = HEAD_DIM + 16 if MMA_SUM else HEAD_DIM
    TMEM_COLS = 576 if (MMA_SUM and SEP_P) else N_COLS_TMEM
    COMB_PF = COMB_PF_D64 if HEAD_DIM == 64 else COMB_PF_D128

    CPF_ON = bool(CPF) and CL == 1 and (HEAD_DIM == 128 or bool(CPF_D64))
    CPF_Q = CPF_ON and KV_DEPTH < 4
    assert not CPF_Q or EPI_MODE == "tma"
    CPF_CHUNK = BLK_M * HEAD_DIM * 2
    BULK_G2S = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"

    def o_col(i_q):

        if MMA_SUM and SEP_P:

            return 2 * MMA_N + i_q * 160
        return (Q_STAGES + i_q) * MMA_N

    def p_col(i_q):

        if SEP_P:
            if MMA_SUM:
                return o_col(i_q) + 96
            return (Q_STAGES + i_q) * MMA_N + HEAD_DIM
        return i_q * MMA_N + MMA_N // 2
    scale_log2 = math.log2(math.e) / math.sqrt(HEAD_DIM)
    rescale_threshold = 8.0
    NEG_INF = -float("inf")
    EMU_PAIRS = EMU_PAIRS_D64 if HEAD_DIM == 64 else EMU_PAIRS_D128
    F16_PAIRS = F16_PAIRS_D64 if HEAD_DIM == 64 else F16_PAIRS_D128
    assert not F16_PAIRS or (SUM_EARLY and not EMU_PAIRS)

    assert 0 <= F16_PAIRS <= (16 if (MMA_SUM_D64 and HEAD_DIM == 64) else 12)

    def f16_pair(i):

        return F16_PAIRS > 0 and (i * F16_PAIRS) // 16 != ((i + 1) * F16_PAIRS) // 16
    EMU_START = 0 if is_causal else 1
    SSCALE_TOTAL_SIZE = 2 * Q_STAGES * BLK_M
    ID_QK = _idesc(128 * CG, MMA_N, False)
    ID_PV = _idesc(128 * CG, O_W, True)
    softmax_regs, correction_regs, other_regs = 200, 64, 48

    @txl.kernel()
    def fa_fwd(
        Q_map: txl.Ptr(txl.TensorMap),
        K_map: txl.Ptr(txl.TensorMap),
        V_map: txl.Ptr(txl.TensorMap),
        O_map: txl.Ptr(txl.TensorMap),
        O2_map: txl.Ptr(txl.TensorMap),
        out: txl.Tensor((txl.int64(),), "bfloat16"),
        sched: txl.Tensor((txl.int64(),), "int32"),
        offs: txl.Tensor((txl.int64(),), "int32"),
        ws_o: txl.Tensor((txl.int64(),), "float32"),
        ws_ml: txl.Tensor((txl.int64(),), "float32"),
        flags: txl.Tensor((txl.int64(),), "int32"),
        seq_len: "int32",
        num_ctas: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=num_ctas,
                block=16 * 32,
                cluster=(CL,) if CL > 1 else None,
                preferred_cluster=[CL] if CL > 1 else None,
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config={"cuda": {"arch": ARCH}},
        )
        warp_cta = txl.warp_id()
        wg_id = warp_cta >> 2
        warp_id = warp_cta & 3
        tid_in_wg = txl.thread_id() & 127
        lane_id = txl.thread_id() & 31

        if CL > 1:
            cta_rank = txl.local_scalar("int32", init=txl.cast(txl.cuda.cluster_cta_id("x"), ty="int32"))
            work_id = txl.cta_id() // CL
        else:
            cta_rank = 0
            work_id = txl.cta_id()

        def slot_of(s):

            return s * CL + cta_rank if CL > 1 else s

        e_cur = txl.local_scalar("int32")
        e_end = txl.local_scalar("int32")
        txl.ptx.ld.global_.nc.b32(e_cur, offs.ptr_to([work_id]))
        txl.ptx.ld.global_.nc.b32(e_end, offs.ptr_to([work_id + 1]))

        smem = txl.smem_pool()
        q_smem = smem.alloc(
            (Q_STAGES, BLK_M, HEAD_DIM), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM
        )
        kv_base = Q_STAGES * BLK_M * HEAD_DIM * BF16_BYTES

        k_smem = smem.alloc(
            (KV_DEPTH, BLK_N // CG, HEAD_DIM), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM
        )
        smem.pool.move_base_to(kv_base)
        v_smem = smem.alloc(
            (KV_DEPTH, BLK_N, HEAD_DIM // CG), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM
        )
        smem.pool.move_base_to(kv_base + KV_DEPTH * KV_SLOT_BYTES)
        if CPF_ON:
            assert KV_SLOT_BYTES == CPF_CHUNK and Q_STAGES * BLK_M * HEAD_DIM * BF16_BYTES == kv_base

            smem.pool.move_base_to(0)
            qkv_f32 = smem.alloc(((kv_base + KV_DEPTH * KV_SLOT_BYTES) // 4,), "float32")
            smem.pool.move_base_to(kv_base + KV_DEPTH * KV_SLOT_BYTES)
        if EPI_MODE == "tma":
            o_smem = smem.alloc(
                (TMEM_DEPTH, BLK_M, HEAD_DIM), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM
            )
        elif EPI_MODE == "warp":
            o_warp = smem.alloc(
                (4, 32, HEAD_DIM), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM
            )

        def stage16(tile):
            return tile.rows * tile.cols * tile.bits // 8 // 16

        Q_STAGE16 = stage16(q_smem)
        KV_STAGE16 = stage16(k_smem)
        assert stage16(v_smem) == KV_STAGE16 and KV_STAGE16 * 16 == KV_SLOT_BYTES

        def lo_uniform(desc):
            desc_lo = txl.alloc_local((1,), "uint32")
            desc_hi = txl.alloc_local((1,), "uint32")
            txl.assign(desc_lo[0], txl.uniform(txl.cast(desc.value, ty="uint32")))
            txl.assign(
                desc_hi[0], txl.cast(txl.shift_right(desc.value, txl.uint64(32)), ty="uint32")
            )
            return desc_lo, desc_hi

        def desc_at(desc, off16):
            lo, hi = desc
            packed = txl.alloc_local((1,), "uint64")
            low = (
                lo[0]
                if isinstance(off16, int) and off16 == 0
                else lo[0] + txl.cast(off16, ty="uint32")
            )
            txl.assign(
                packed[0],
                txl.bitwise_or(
                    txl.shift_left(txl.cast(hi[0], ty="uint64"), txl.uint64(32)),
                    txl.cast(low, ty="uint64"),
                ),
            )
            return packed[0]

        def encode(view, major="k"):
            desc, off16 = view.encode(major=major, mma_k=MMA_K)
            return lo_uniform(desc), off16

        q_desc, qoff = encode(q_smem[0])
        k_desc, koff = encode(k_smem[0])
        v_desc, mnoff = encode(v_smem[0], major="mn")

        sScale = smem.alloc((SSCALE_TOTAL_SIZE,), "float32", align=1024)
        tmem_addr = smem.alloc((1,), "uint32")
        if MMA_SUM:

            ones_smem = smem.alloc((16, 64), "bfloat16", align=1024)
            ones16 = txl.local_scalar("uint32")
            txl.assign(
                ones16,
                txl.uniform(
                    txl.cast(txl.cuda.cvta_generic_to_shared(ones_smem.ptr_to([0, 0])), ty="uint32")
                    >> txl.uint32(4)
                ),
            )
            v_lo0 = txl.local_scalar("uint32")
            txl.assign(v_lo0, txl.uniform(v_desc[0][0] & txl.uint32(0xC000FFFF)))
        if F16_PAIRS:

            sOne = smem.alloc((1,), "uint32")

        kv_pipe = txl.PipelineState(KV_DEPTH, phase=0)
        softmax_epoch = txl.PipelineState(1, phase=0)
        score_epoch = txl.PipelineState(1, phase=0)
        tmem_epoch = txl.PipelineState(1, phase=0)
        q_epoch = txl.PipelineState(1, phase=0)

        epi_epoch = txl.PipelineState(1, phase=0)

        q_load = txl.Pipeline(smem, Q_STAGES, full="tma", empty="tcgen05", empty_phase_offset=1)

        kv_load = txl.Pipeline(
            smem, KV_DEPTH, full="tma", empty="tcgen05", init_empty=1 if MMA2 else CL,
            empty_phase_offset=1,
        )

        p_o_rescale = txl.MBarrier(smem, 2)
        p_o_rescale.init(256 * CG)
        s_ready = txl.MBarrier(smem, 2)
        s_ready.init(1)
        o_ready = txl.MBarrier(smem, 2)
        o_ready.init(1)
        softmax_corr = txl.Pipeline(
            smem, 2, full="mbar", empty="mbar", init_full=128, init_empty=128, empty_phase_offset=1
        )
        if EPI_MODE == "tma":
            corr_epi = txl.Pipeline(
                smem,
                TMEM_DEPTH,
                full="mbar",
                empty="mbar",
                init_full=128,
                init_empty=32,
                empty_phase_offset=1,
            )
        p_ready_2 = txl.MBarrier(smem, 2)
        p_ready_2.init(128 * CG)
        if CPF_ON:

            cpf_flag = txl.MBarrier(smem, 1)
            cpf_flag.init(1)
            cpf_bar = txl.MBarrier(smem, 2)
            cpf_bar.init(1)
            cpf_slot = smem.alloc((4,), "int32")
        if SEP_P:

            s_free = txl.MBarrier(smem, 2)
            s_free.init(128)
            pv_done = txl.MBarrier(smem, 2)
            pv_done.init(1)
            sfree_epoch = txl.PipelineState(1, phase=0)
            pvd_epoch = txl.PipelineState(1, phase=0)

        if F16_PAIRS:
            with txl.if_(txl.thread_id() == 0), txl.then_():
                txl.ptx.st.shared.u32(sOne.ptr_to([0]), txl.uint32(0x3F803F80))
        if MMA_SUM:

            with txl.if_(txl.thread_id() < 128), txl.then_():
                one4 = txl.uint32(0x3F803F80)
                txl.ptx.st.shared.v4.u32(
                    ones_smem.ptr_to([txl.thread_id() // 8, (txl.thread_id() % 8) * 8]),
                    one4, one4, one4, one4,
                )
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.ptx.fence.mbarrier_init.release.cluster()
        if CL > 1:

            txl.cuda.cluster_sync()
        else:
            txl.cuda.cta_sync()

        def elected():
            return txl.cuda.elect_sync() != txl.uint32(0)

        def commit(bar, stage):
            if MMA2:

                txl.ptx[TCGEN05_COMMIT_2CTA](bar.ptr_to([stage]), txl.cast(txl.uint32(3), ty="uint16"))
            else:
                txl.ptx[TCGEN05_COMMIT](bar.ptr_to([stage]))

        def arrive_mma_in(bar, stage):

            if MMA2:
                bar.arrive(stage, remote=0)
            else:
                bar.arrive(stage)

        def leader_bar(ptr):

            addr = txl.local_scalar("uint32")
            txl.ptx.mapa.shared__cluster.u32(
                addr, txl.cast(txl.cuda.cvta_generic_to_shared(ptr), ty="uint32"), txl.uint32(0)
            )
            return addr

        def tmem(col):
            return txl.cuda.get_tmem_addr(txl.uint32(0), 0, col)

        def tmem_load(dst, dst_offset, tmem_col, width):
            chain = TMEM_LD_16 if width == 16 else TMEM_LD_32
            txl.ptx[chain](*(dst[dst_offset + i] for i in range(width)), tmem_col)

        def tmem_store(src, src_offset, tmem_col):
            txl.ptx[TMEM_ST_16](tmem_col, *(src[src_offset + i] for i in range(16)))

        def mma_row_sum(dst, i_q):

            l16 = txl.alloc_local([16], "float32")
            tmem_load(l16, 0, tmem(o_col(i_q) + HEAD_DIM), 16)
            txl.ptx.tcgen05.wait__ld.sync.aligned()
            txl.assign(dst, l16[0])

        def iket_range(name, *, leader_only=False):
            token = txl.alloc_local([1], "uint32")
            if leader_only:
                txl.assign(token[0], txl.cuda.iket.sentinel_token(name))
                with txl.if_(warp_id == 0), txl.then_():
                    txl.assign(token[0], txl.cuda.iket.range_start(name))
            else:
                txl.assign(token[0], txl.cuda.iket.range_start(name))
            return token

        def cast_f32x2_bf16x2(dst_u32, src, offset):
            txl.ptx.cvt.rn.bf16x2.f32(dst_u32[offset // 2], src[offset + 1], src[offset])

        def fma_f32x2(values, idx, multiplier, addend_value):
            packed = txl.local_scalar("uint64")
            rhs = txl.local_scalar("uint64")
            addend = txl.local_scalar("uint64")
            txl.ptx.mov.b64(packed, values[idx], values[idx + 1])
            txl.ptx.mov.b64(rhs, multiplier, multiplier)
            txl.ptx.mov.b64(addend, addend_value, addend_value)
            txl.ptx.fma.rz.ftz.f32x2(packed, packed, rhs, addend)
            txl.ptx.mov.b64(values[idx], values[idx + 1], packed)

        def mul_f32x2(values, idx, multiplier):
            packed = txl.local_scalar("uint64")
            rhs = txl.local_scalar("uint64")
            txl.ptx.mov.b64(packed, values[idx], values[idx + 1])
            txl.ptx.mov.b64(rhs, multiplier, multiplier)
            txl.ptx.mul.rz.ftz.f32x2(packed, packed, rhs)
            txl.ptx.mov.b64(values[idx], values[idx + 1], packed)

        def add_f32x2(acc, ai, values, vi):
            packed = txl.local_scalar("uint64")
            rhs = txl.local_scalar("uint64")
            txl.ptx.mov.b64(packed, acc[ai], acc[ai + 1])
            txl.ptx.mov.b64(rhs, values[vi], values[vi + 1])
            txl.ptx.add.rn.ftz.f32x2(packed, packed, rhs)
            txl.ptx.mov.b64(acc[ai], acc[ai + 1], packed)

        def reduce_max_128(out, values, accum=False):
            temp = txl.alloc_local([4], "float32")
            for i in range(4):
                if accum and i == 0:
                    txl.ptx[MAX3_F32](temp[i], values[2 * i], values[2 * i + 1], out[0])
                else:
                    txl.ptx.mov.b32(temp[i], txl.max(values[2 * i], values[2 * i + 1]))
            with txl.serial(15) as outer:
                for i in range(4):
                    txl.ptx[MAX3_F32](
                        temp[i],
                        temp[i],
                        values[8 * (outer + 1) + 2 * i],
                        values[8 * (outer + 1) + 2 * i + 1],
                    )
            txl.assign(out[0], txl.max(temp[0], temp[1]))
            txl.ptx[MAX3_F32](out[0], out[0], temp[2], temp[3])

        def reduce_sum_128(out, values, accum=False):
            local_sum = txl.alloc_local([8], "float32")
            packed = txl.local_scalar("uint64")
            rhs = txl.local_scalar("uint64")
            for i in range(8):
                if accum and i == 0:
                    txl.ptx.mov.b32(local_sum[i], values[i] + out[0])
                else:
                    txl.ptx.mov.b32(local_sum[i], values[i])
            with txl.serial(15) as outer:
                for i in range(4):
                    txl.ptx.mov.b64(packed, local_sum[2 * i], local_sum[2 * i + 1])
                    txl.ptx.mov.b64(
                        rhs, values[8 * (outer + 1) + 2 * i], values[8 * (outer + 1) + 2 * i + 1]
                    )
                    txl.ptx.add.rn.ftz.f32x2(packed, packed, rhs)
                    txl.ptx.mov.b64(local_sum[2 * i], local_sum[2 * i + 1], packed)
            for lo, hi in ((0, 2), (4, 6), (0, 4)):
                txl.ptx.mov.b64(packed, local_sum[lo], local_sum[lo + 1])
                txl.ptx.mov.b64(rhs, local_sum[hi], local_sum[hi + 1])
                txl.ptx.add.rn.ftz.f32x2(packed, packed, rhs)
                txl.ptx.mov.b64(local_sum[lo], local_sum[lo + 1], packed)
            txl.assign(out[0], local_sum[0] + local_sum[1])

        def shl_u32_clamp(val, shift):
            result = txl.local_scalar("uint32")
            txl.ptx.shl.b32(result, val, shift)
            return result

        def combine_int_frac_ex2(x_rounded, frac_ex2):
            x_rounded_i = txl.local_scalar("int32")
            frac_ex_i = txl.local_scalar("int32")
            x_rounded_e = txl.local_scalar("int32")
            out_i = txl.local_scalar("int32")
            out = txl.local_scalar("float32")
            txl.ptx.mov.b32(x_rounded_i, x_rounded)
            txl.ptx.mov.b32(frac_ex_i, frac_ex2)
            txl.ptx.shl.b32(x_rounded_e, x_rounded_i, txl.uint32(23))
            txl.ptx.add.s32(out_i, x_rounded_e, frac_ex_i)
            txl.ptx.mov.b32(out, out_i)
            return out

        def ex2_emulation_2(out, idx, x, y):
            xy_clamped = txl.alloc_local([2], "float32")
            txl.ptx.mov.b32(xy_clamped[0], txl.max(x, -127.0))
            txl.ptx.mov.b32(xy_clamped[1], txl.max(y, -127.0))
            packed = txl.local_scalar("uint64")
            rhs = txl.local_scalar("uint64")
            addend = txl.local_scalar("uint64")
            xy_rounded = txl.alloc_local([2], "float32")
            txl.ptx.mov.b64(packed, xy_clamped[0], xy_clamped[1])
            txl.ptx.mov.b64(rhs, txl.float32(FP32_ROUND_INT), txl.float32(FP32_ROUND_INT))
            txl.ptx.add.rm.ftz.f32x2(packed, packed, rhs)
            txl.ptx.mov.b64(xy_rounded[0], xy_rounded[1], packed)
            xy_rounded_back = txl.alloc_local([2], "float32")
            txl.ptx.mov.b64(packed, xy_rounded[0], xy_rounded[1])
            txl.ptx.mov.b64(rhs, txl.float32(FP32_ROUND_INT), txl.float32(FP32_ROUND_INT))
            txl.ptx.sub.rn.ftz.f32x2(packed, packed, rhs)
            txl.ptx.mov.b64(xy_rounded_back[0], xy_rounded_back[1], packed)
            xy_frac = txl.alloc_local([2], "float32")
            txl.ptx.mov.b64(packed, xy_clamped[0], xy_clamped[1])
            txl.ptx.mov.b64(rhs, xy_rounded_back[0], xy_rounded_back[1])
            txl.ptx.sub.rn.ftz.f32x2(packed, packed, rhs)
            txl.ptx.mov.b64(xy_frac[0], xy_frac[1], packed)
            xy_frac_ex2 = txl.alloc_local([2], "float32")
            txl.ptx.mov.b32(xy_frac_ex2[0], txl.float32(POLY_EX2_DEG3[3]))
            txl.ptx.mov.b32(xy_frac_ex2[1], txl.float32(POLY_EX2_DEG3[3]))
            for coeff in (POLY_EX2_DEG3[2], POLY_EX2_DEG3[1], POLY_EX2_DEG3[0]):
                txl.ptx.mov.b64(rhs, xy_frac[0], xy_frac[1])
                txl.ptx.mov.b64(packed, xy_frac_ex2[0], xy_frac_ex2[1])
                txl.ptx.mov.b64(addend, txl.float32(coeff), txl.float32(coeff))
                txl.ptx.fma.rz.ftz.f32x2(packed, packed, rhs, addend)
                txl.ptx.mov.b64(xy_frac_ex2[0], xy_frac_ex2[1], packed)
            txl.ptx.mov.b32(out[idx], combine_int_frac_ex2(xy_rounded[0], xy_frac_ex2[0]))
            txl.ptx.mov.b32(out[idx + 1], combine_int_frac_ex2(xy_rounded[1], xy_frac_ex2[1]))

        sp = txl.specialize(chain_dispatch=True)
        r_softmax = sp.role("softmax", warps=[0, 1, 2, 3, 4, 5, 6, 7], regs=softmax_regs)
        r_correction = sp.role("correction", warps=[8, 9, 10, 11], regs=correction_regs)
        wg3 = sp.warpgroup("wg3", warps=range(12, 16), regs=other_regs)
        r_mma = sp.role("mma", warps=[12], group=wg3)
        r_load = sp.role("load", warps=[13], group=wg3)
        r_store = sp.role("store", warps=[14], group=wg3)
        r_idle = sp.role("idle", warps=[15], group=wg3)

        head_idx = txl.local_scalar("int32")
        m_block_idx = txl.local_scalar("int32")
        blk_lo = txl.local_scalar("int32")
        blk_hi = txl.local_scalar("int32")
        mode_v = txl.local_scalar("int32")
        slot_v = txl.local_scalar("int32")
        ent = txl.alloc_local([4], "int32")

        def read_entry():
            txl.ptx.ld.global_.nc.v4.b32(ent[0], ent[1], ent[2], ent[3], sched.ptr_to([e_cur * 4]))
            txl.assign(head_idx, ent[0] & 255)
            txl.assign(m_block_idx, (ent[0] >> 8) * CL + cta_rank)
            txl.assign(blk_lo, ent[1] & 65535)
            txl.assign(blk_hi, ent[1] >> 16)
            txl.assign(mode_v, ent[2])
            txl.assign(slot_v, ent[3])

        with txl.if_(warp_cta == 12), txl.then_():

            txl.ptx[TMEM_ALLOC_2CTA if MMA2 else (TMEM_ALLOC_X if TMEM_COLS > 512 else TMEM_ALLOC)](
                txl.address_of(tmem_addr[0]), txl.uint32(TMEM_COLS)
            )
            txl.cuda.warp_sync()
        with txl.if_(warp_cta == 12), txl.then_():
            allocated = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(allocated, tmem_addr.ptr_to([0]))
            txl.cuda.trap_when_assert_failed(allocated == txl.uint32(0))
        with txl.if_(wg_id == 2), txl.then_():
            for i_q in range(2):
                arrive_mma_in(p_o_rescale, i_q)
        if EXP_TOKEN:

            with txl.if_(wg_id == 1), txl.then_():
                txl.ptx.bar.arrive(txl.uint32(BAR_EXP_TOKEN), txl.uint32(256))
        if SEP_P:
            with txl.if_(wg_id < 2), txl.then_():
                s_free.arrive(wg_id)
            with txl.if_(txl.thread_id() == 12 * 32), txl.then_():
                for i_q in range(2):
                    pv_done.arrive(i_q)

        with txl.while_(e_cur < e_end):
            read_entry()

            def q_tile_start(i_q):
                return (m_block_idx * Q_STAGES + i_q) * BLK_M

            def tma_coords_qkvo(row):

                if D_HALVES == 1:
                    return (txl.int32(0), txl.cast(row, ty="int32"), txl.cast(head_idx, ty="int32"))
                return (
                    txl.int32(0),
                    txl.cast(row, ty="int32"),
                    txl.int32(0),
                    txl.cast(head_idx, ty="int32"),
                )

            tma_g2s = TMA_G2S_3D if D_HALVES == 1 else TMA_G2S_4D
            tma_mc = TMA_G2S_3D_MC if D_HALVES == 1 else TMA_G2S_4D_MC
            tma_s2g = TMA_S2G_3D if D_HALVES == 1 else TMA_S2G_4D

            def store_o_row(i_q, d_start, words, nwords):

                row = q_tile_start(i_q) + tid_in_wg
                with txl.if_(row < seq_len), txl.then_():
                    base = (head_idx * seq_len + row) * HEAD_DIM + d_start
                    for i in range(nwords // 4):
                        txl.ptx.st.global_.v4.u32(
                            out.ptr_to([base + i * 8]),
                            words[i * 4],
                            words[i * 4 + 1],
                            words[i * 4 + 2],
                            words[i * 4 + 3],
                        )

            with wg3:
                with r_load:

                    def load_q(i_q):
                        q_load.empty.wait(i_q, q_epoch.phase)
                        tok = iket_range("issue-tma-q")
                        with txl.if_(elected()), txl.then_():
                            if MMA2:

                                txl.ptx[TMA_G2S_4D_2CTA](
                                    q_smem[i_q].ptr_to(0, 0),
                                    txl.address_of(Q_map),
                                    *tma_coords_qkvo(q_tile_start(i_q)),
                                    leader_bar(q_load.full.ptr_to([i_q])),
                                )
                                with txl.if_(cta_rank == 0), txl.then_():
                                    q_load.full.arrive(
                                        i_q, tx_count=CG * BLK_M * HEAD_DIM * BF16_BYTES
                                    )
                            else:
                                txl.ptx[tma_g2s](
                                    q_smem[i_q].ptr_to(0, 0),
                                    txl.address_of(Q_map),
                                    *tma_coords_qkvo(q_tile_start(i_q)),
                                    txl.cuda.cvta_generic_to_shared(q_load.full.ptr_to([i_q])),
                                )
                                q_load.full.arrive(i_q, tx_count=BLK_M * HEAD_DIM * BF16_BYTES)
                        txl.cuda.iket.range_end(tok[0])

                    def kv_half_coords(i_kv):

                        if D_HALVES == 1:
                            return (
                                txl.int32(0),
                                txl.cast(i_kv * BLK_N + cta_rank * (BLK_N // 2), ty="int32"),
                                txl.cast(head_idx, ty="int32"),
                            )
                        return (
                            txl.int32(0),
                            txl.cast(i_kv * BLK_N, ty="int32"),
                            txl.cast(cta_rank, ty="int32"),
                            txl.cast(head_idx, ty="int32"),
                        )

                    def load_kv(i_kv, is_v):
                        kv_load.empty.wait(kv_pipe.stage, kv_pipe.phase)
                        tok = iket_range("issue-tma-v" if is_v else "issue-tma-k")
                        with txl.if_(elected()), txl.then_():
                            if MMA2:

                                if is_v:
                                    coords = (
                                        txl.int32(0),
                                        txl.cast(i_kv * BLK_N, ty="int32"),
                                        txl.cast(cta_rank, ty="int32"),
                                        txl.cast(head_idx, ty="int32"),
                                    )
                                else:
                                    coords = (
                                        txl.int32(0),
                                        txl.cast(i_kv * BLK_N + cta_rank * (BLK_N // 2), ty="int32"),
                                        txl.int32(0),
                                        txl.cast(head_idx, ty="int32"),
                                    )
                                txl.ptx[TMA_G2S_4D_2CTA](
                                    (v_smem if is_v else k_smem)[kv_pipe.stage].ptr_to(0, 0),
                                    txl.address_of(V_map if is_v else K_map),
                                    *coords,
                                    leader_bar(kv_load.full.ptr_to([kv_pipe.stage])),
                                )
                                with txl.if_(cta_rank == 0), txl.then_():
                                    kv_load.full.arrive(
                                        kv_pipe.stage, tx_count=BLK_N * HEAD_DIM * BF16_BYTES
                                    )
                            elif CL == 1:
                                txl.ptx[tma_g2s](
                                    (v_smem if is_v else k_smem)[kv_pipe.stage].ptr_to(0, 0),
                                    txl.address_of(V_map if is_v else K_map),
                                    *tma_coords_qkvo(i_kv * BLK_N),
                                    txl.cuda.cvta_generic_to_shared(
                                        kv_load.full.ptr_to([kv_pipe.stage])
                                    ),
                                )
                            else:
                                dst = txl.local_scalar("uint32")
                                txl.assign(
                                    dst,
                                    txl.cast(
                                        txl.cuda.cvta_generic_to_shared(
                                            (v_smem if is_v else k_smem)[kv_pipe.stage].ptr_to(0, 0)
                                        ),
                                        ty="uint32",
                                    )
                                    + txl.cast(cta_rank * KV_HALF_BYTES, ty="uint32"),
                                )
                                txl.ptx[tma_mc](
                                    dst,
                                    txl.address_of(V_map if is_v else K_map),
                                    *kv_half_coords(i_kv),
                                    txl.cuda.cvta_generic_to_shared(
                                        kv_load.full.ptr_to([kv_pipe.stage])
                                    ),
                                    txl.uint16((1 << CL) - 1),
                                )
                            if not MMA2:
                                kv_load.full.arrive(
                                    kv_pipe.stage, tx_count=BLK_N * HEAD_DIM * BF16_BYTES
                                )
                        txl.cuda.iket.range_end(tok[0])
                        kv_pipe.advance()

                    def cpf_fetch():

                        p0 = txl.local_scalar("int32")
                        txl.assign(p0, slot_v & 65535)

                        fv = txl.local_scalar("int32")
                        unset = txl.local_scalar("uint32")
                        for t in range(2):
                            fptr = flags.ptr_to([p0 * 2 + t])

                            def poll():
                                txl.ptx.ld.acquire.gpu.global_.b32(fv, fptr)
                                txl.ptx.vote_sync.any.pred(
                                    unset,
                                    txl.ptx.pred(txl.Select(fv == 0, txl.uint32(1), txl.uint32(0))),
                                    txl.uint32(0xFFFFFFFF),
                                )

                            poll()
                            with txl.while_(unset != txl.uint32(0)):
                                poll()

                        txl.ptx.fence.proxy.async_.global_()
                        with txl.if_(elected()), txl.then_():
                            for t in range(2):

                                txl.ptx.st.global_.b32(flags.ptr_to([p0 * 2 + t]), txl.int32(0))
                            cpf_flag.arrive(0)
                        for c in range(4):
                            t, h = c // 2, c % 2
                            in_q = CPF_Q and t == 1
                            if in_q:

                                q_load.empty.wait(h, q_epoch.phase)
                            else:
                                kv_load.empty.wait(kv_pipe.stage, kv_pipe.phase)
                            with txl.if_(elected()), txl.then_():
                                if h == 0:
                                    if not in_q:

                                        nxt = txl.local_scalar("int32")
                                        txl.assign(
                                            nxt,
                                            txl.Select(
                                                kv_pipe.stage + 1 == KV_DEPTH, 0, kv_pipe.stage + 1
                                            ),
                                        )
                                        txl.ptx.st.shared.s32(cpf_slot.ptr_to([2 * t]), kv_pipe.stage)
                                        txl.ptx.st.shared.s32(cpf_slot.ptr_to([2 * t + 1]), nxt)
                                    txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                                        cpf_bar.ptr_to([t]), txl.uint32(2 * CPF_CHUNK)
                                    )
                                txl.ptx[BULK_G2S](
                                    q_smem[h].ptr_to(0, 0) if in_q else k_smem[kv_pipe.stage].ptr_to(0, 0),
                                    ws_o.ptr_to(
                                        [(p0 * 2 + t) * (HEAD_DIM * BLK_M) + h * (HEAD_DIM * BLK_M // 2)]
                                    ),
                                    txl.uint32(CPF_CHUNK),
                                    cpf_bar.ptr_to([t]),
                                )
                            if not in_q:
                                kv_pipe.advance()

                    load_trip_count = txl.local_scalar("int32")
                    txl.assign(load_trip_count, blk_hi - blk_lo)
                    load_q(0)
                    load_kv(blk_hi - 1, False)
                    load_q(1)
                    q_epoch.advance()
                    load_kv(blk_hi - 1, True)
                    with txl.serial(load_trip_count - 1, unroll=False) as _i:
                        i_kv = blk_hi - 2 - _i
                        load_kv(i_kv, False)
                        load_kv(i_kv, True)
                    if CPF_ON:
                        with txl.if_(mode_v == MODE_COMBINER), txl.then_():
                            with txl.if_(e_cur + 1 == e_end), txl.then_():
                                cpf_fetch()

                if EPI_MODE != "tma":
                    with r_store:
                        pass
                else:
                    with r_store, txl.if_(mode_v != MODE_PRODUCER), txl.then_():
                        corr_epi.full.wait(0, epi_epoch.phase)
                        tok = iket_range("tma-store")
                        for i_q in range(Q_STAGES):
                            if i_q != 0:
                                corr_epi.full.wait(i_q, epi_epoch.phase)
                            with txl.if_(elected()), txl.then_():
                                txl.ptx[tma_s2g](
                                    txl.address_of(O_map),
                                    *tma_coords_qkvo(q_tile_start(i_q)),
                                    o_smem[i_q].ptr_to(0, 0),
                                )
                            txl.ptx.cp.async_.bulk.commit_group()

                        txl.ptx.cp.async_.bulk.wait_group.read(1)
                        corr_epi.empty.arrive(0)
                        txl.ptx.cp.async_.bulk.wait_group.read(0)
                        corr_epi.empty.arrive(1)
                        txl.cuda.iket.range_end(tok[0])
                        epi_epoch.advance()

                with r_mma:
                    def mma_role():
                        acc = txl.local_scalar("int32", init=0)

                        def gemm_qk(q_stage, kv_stage):
                            for ki in range(HEAD_DIM // MMA_K):
                                with txl.if_(elected()), txl.then_():
                                    txl.ptx[MMA_OP](
                                        txl.cast(q_stage * MMA_N, ty="uint32"),
                                        desc_at(q_desc, q_stage * Q_STAGE16 + qoff(ki)),
                                        desc_at(k_desc, kv_stage * KV_STAGE16 + koff(ki)),
                                        txl.uint32(ID_QK),
                                        *MMA_LANES,
                                        ki != 0,
                                    )
                            with txl.if_(elected()), txl.then_():
                                commit(s_ready, q_stage)

                        def v_desc_k(kv_stage, kk):
                            off16 = kv_stage * KV_STAGE16 + mnoff(kk)
                            if not MMA_SUM:
                                return desc_at(v_desc, off16)

                            start16 = (v_lo0 & txl.uint32(0x3FFF)) + txl.cast(off16, ty="uint32")
                            lo = txl.bitwise_or(
                                v_lo0 + txl.cast(off16, ty="uint32"),
                                txl.shift_left(ones16 - start16, txl.uint32(16)),
                            )
                            packed = txl.alloc_local((1,), "uint64")
                            txl.assign(
                                packed[0],
                                txl.bitwise_or(
                                    txl.shift_left(txl.cast(v_desc[1][0], ty="uint64"), txl.uint64(32)),
                                    txl.cast(lo, ty="uint64"),
                                ),
                            )
                            return packed[0]

                        def gemm_pv_part1(i_q, kv_stage, should_accumulate):
                            for ki in range(K_SPLIT // MMA_K):
                                with txl.if_(elected()), txl.then_():
                                    txl.ptx[MMA_OP](
                                        txl.cast(o_col(i_q), ty="uint32"),
                                        txl.cast(p_col(i_q) + ki * (MMA_K // 2), ty="uint32"),
                                        v_desc_k(kv_stage, ki),
                                        txl.uint32(ID_PV),
                                        *MMA_LANES,
                                        True if ki != 0 else txl.cast(should_accumulate, ty="bool"),
                                    )

                        def gemm_pv_part2(i_q, kv_stage):
                            p_ready_2.wait(i_q, tmem_epoch.phase)
                            for ki in range((BLK_N - K_SPLIT) // MMA_K):
                                with txl.if_(elected()), txl.then_():
                                    txl.ptx[MMA_OP](
                                        txl.cast(o_col(i_q), ty="uint32"),
                                        txl.cast(
                                            p_col(i_q) + K_SPLIT // 2 + ki * (MMA_K // 2),
                                            ty="uint32",
                                        ),
                                        v_desc_k(kv_stage, K_SPLIT // MMA_K + ki),
                                        txl.uint32(ID_PV),
                                        *MMA_LANES,
                                        True,
                                    )

                        def gemm_pv(i_q, kv_stage, should_accumulate):
                            gemm_pv_part1(i_q, kv_stage, should_accumulate)
                            gemm_pv_part2(i_q, kv_stage)

                        def wait_s_free(i_q):
                            if SEP_P:
                                s_free.wait(i_q, sfree_epoch.phase)
                                txl.ptx.tcgen05.fence__after_thread_sync()

                        def commit_pv_done(i_q):
                            if SEP_P:
                                with txl.if_(elected()), txl.then_():
                                    commit(pv_done, i_q)

                        entry_tok = iket_range("mma-entry")
                        for i_q in range(Q_STAGES):
                            q_load.full.wait(i_q, q_epoch.phase)
                            if i_q == 0:
                                kv_load.full.wait(kv_pipe.stage, kv_pipe.phase)
                            wait_s_free(i_q)
                            gemm_qk(i_q, kv_pipe.stage)
                            if i_q == 1:
                                with txl.if_(elected()), txl.then_():
                                    kv_load.empty.arrive(kv_pipe.stage, cta_group=CG, cta_mask=MMA2_MASK or KV_MASK)
                        if SEP_P:
                            sfree_epoch.advance()
                        kv_pipe.advance()

                        mma_trip_count = txl.local_scalar("int32")
                        txl.assign(mma_trip_count, blk_hi - blk_lo)
                        with txl.serial(mma_trip_count - 1, unroll=False) as i_kv:
                            stage_v = txl.local_scalar("int32", init=kv_pipe.stage)
                            phase_v = txl.local_scalar("int32", init=kv_pipe.phase)
                            kv_pipe.advance()
                            if SEP_P and SEP_P_ORDER == "qpqp":

                                kv_load.full.wait(kv_pipe.stage, kv_pipe.phase)
                                for i_q in range(Q_STAGES):
                                    wait_s_free(i_q)
                                    gemm_qk(i_q, kv_pipe.stage)
                                    if EARLY_Q_RELEASE:
                                        with txl.if_(i_kv == mma_trip_count - 2), txl.then_():
                                            with txl.if_(elected()), txl.then_():
                                                q_load.empty.arrive(i_q, cta_group=CG, cta_mask=MMA2_MASK)
                                    if i_q == 1:
                                        with txl.if_(elected()), txl.then_():
                                            kv_load.empty.arrive(
                                                kv_pipe.stage, cta_group=CG, cta_mask=MMA2_MASK or KV_MASK
                                            )
                                    if i_q == 0:
                                        kv_load.full.wait(stage_v, phase_v)
                                    p_o_rescale.wait(i_q, tmem_epoch.phase)
                                    gemm_pv(i_q, stage_v, acc)
                                    commit_pv_done(i_q)
                                    if i_q == 1:
                                        with txl.if_(elected()), txl.then_():
                                            kv_load.empty.arrive(stage_v, cta_group=CG, cta_mask=MMA2_MASK or KV_MASK)
                                sfree_epoch.advance()
                            elif SEP_P:

                                kv_load.full.wait(kv_pipe.stage, kv_pipe.phase)
                                for i_q in range(Q_STAGES):
                                    wait_s_free(i_q)
                                    gemm_qk(i_q, kv_pipe.stage)
                                    if EARLY_Q_RELEASE:
                                        with txl.if_(i_kv == mma_trip_count - 2), txl.then_():
                                            with txl.if_(elected()), txl.then_():
                                                q_load.empty.arrive(i_q, cta_group=CG, cta_mask=MMA2_MASK)
                                    if i_q == 1:
                                        with txl.if_(elected()), txl.then_():
                                            kv_load.empty.arrive(
                                                kv_pipe.stage, cta_group=CG, cta_mask=MMA2_MASK or KV_MASK
                                            )
                                sfree_epoch.advance()
                                kv_load.full.wait(stage_v, phase_v)
                                for i_q in range(Q_STAGES):
                                    p_o_rescale.wait(i_q, tmem_epoch.phase)
                                    gemm_pv(i_q, stage_v, acc)
                                    commit_pv_done(i_q)
                                    if i_q == 1:
                                        with txl.if_(elected()), txl.then_():
                                            kv_load.empty.arrive(stage_v, cta_group=CG, cta_mask=MMA2_MASK or KV_MASK)
                            else:
                                for i_q in range(Q_STAGES):
                                    if i_q == 0:
                                        kv_load.full.wait(stage_v, phase_v)
                                    p_o_rescale.wait(i_q, tmem_epoch.phase)
                                    gemm_pv(i_q, stage_v, acc)
                                    if i_q == 1:
                                        with txl.if_(elected()), txl.then_():
                                            kv_load.empty.arrive(stage_v, cta_group=CG, cta_mask=MMA2_MASK or KV_MASK)
                                    if i_q == 0:
                                        kv_load.full.wait(kv_pipe.stage, kv_pipe.phase)
                                    gemm_qk(i_q, kv_pipe.stage)
                                    if EARLY_Q_RELEASE:
                                        with txl.if_(i_kv == mma_trip_count - 2), txl.then_():
                                            with txl.if_(elected()), txl.then_():
                                                q_load.empty.arrive(i_q, cta_group=CG, cta_mask=MMA2_MASK)
                                    if i_q == 1:
                                        with txl.if_(elected()), txl.then_():
                                            kv_load.empty.arrive(
                                                kv_pipe.stage, cta_group=CG, cta_mask=MMA2_MASK or KV_MASK
                                            )
                            txl.assign(acc, 1)
                            kv_pipe.advance()
                            tmem_epoch.advance()
                        for i_q in range(Q_STAGES):
                            if i_q == 0:
                                kv_load.full.wait(kv_pipe.stage, kv_pipe.phase)
                            p_o_rescale.wait(i_q, tmem_epoch.phase)
                            gemm_pv(i_q, kv_pipe.stage, acc)
                            commit_pv_done(i_q)
                            if i_q == 1:
                                with txl.if_(elected()), txl.then_():
                                    kv_load.empty.arrive(kv_pipe.stage, cta_group=CG, cta_mask=MMA2_MASK or KV_MASK)
                            with txl.if_(elected()), txl.then_():
                                commit(o_ready, i_q)
                        txl.cuda.iket.range_end(entry_tok[0])
                        kv_pipe.advance()
                        tmem_epoch.advance()
                        if EARLY_Q_RELEASE:

                            with txl.if_(mma_trip_count == 1), txl.then_():
                                for i_q in range(Q_STAGES):
                                    with txl.if_(elected()), txl.then_():
                                        q_load.empty.arrive(i_q, cta_group=CG, cta_mask=MMA2_MASK)
                        else:
                            for i_q in range(Q_STAGES):
                                with txl.if_(elected()), txl.then_():
                                    q_load.empty.arrive(i_q, cta_group=CG, cta_mask=MMA2_MASK)
                        q_epoch.advance()

                    if MMA2:

                        with txl.if_(cta_rank == 0), txl.then_():
                            mma_role()
                    else:
                        mma_role()

                with r_idle:
                    pass

            with r_softmax:
                row_max = txl.local_scalar("float32")
                row_sum = txl.alloc_local([1], "float32")
                if MMA_SUM:
                    txl.assign(row_sum[0], txl.float32(0.0))
                if F16_PAIRS:
                    one_bf2 = txl.local_scalar("uint32")
                    txl.ptx.ld.shared.u32(one_bf2, sOne.ptr_to([0]))
                with txl.if_(warp_id == 0), txl.then_():
                    txl.cuda.iket.mark("softmax-baseline")

                def mask_r2p(s_chunk, col_limit, ncol):
                    CHUNK_SIZE = 32
                    for s in range(ceildiv(ncol, CHUNK_SIZE)):
                        k_keep = txl.max(col_limit - s * CHUNK_SIZE, 0)
                        mask_inv = txl.local_scalar("uint32")
                        txl.assign(
                            mask_inv,
                            shl_u32_clamp(txl.uint32(0xFFFFFFFF), txl.cast(k_keep, ty="uint32")),
                        )
                        for i in range(CHUNK_SIZE):
                            if i < ncol - s * CHUNK_SIZE:
                                c = s * CHUNK_SIZE + i
                                in_bound = txl.bitwise_and(
                                    txl.bitwise_not(mask_inv),
                                    txl.shift_left(txl.uint32(1), txl.uint32(i)),
                                )
                                txl.ptx.mov.b32(
                                    s_chunk[c],
                                    txl.Select(
                                        txl.cast(in_bound, ty="bool"),
                                        s_chunk[c],
                                        txl.float32(NEG_INF),
                                    ),
                                )

                def apply_mask_fn(s_chunk, m_blk_idx, n_blk_idx):
                    if is_causal:
                        row_idx = m_blk_idx * BLK_M * Q_STAGES + wg_id * BLK_M + tid_in_wg
                        col_limit_right = row_idx + 1 - n_blk_idx * BLK_N
                    else:
                        col_limit_right = seq_len - n_blk_idx * BLK_N
                    mask_r2p(s_chunk, col_limit_right, BLK_N)

                def softmax_step(i_kv, apply_mask=False, is_first=False):
                    s_chunk = txl.alloc_local([BLK_N], "float32")
                    p_chunk = txl.alloc_local([BLK_N // 2], "uint32")
                    s_ready.wait(wg_id, score_epoch.phase)
                    with txl.if_(warp_id == 0), txl.then_():
                        txl.cuda.iket.mark("softmax-phase-0")
                    softmax_max_token = iket_range("softmax-max", leader_only=True)
                    tile_max = txl.alloc_local([1], "float32")
                    use_red = LDRED_ROWMAX and not apply_mask and not is_first
                    if use_red:

                        chunk_max = txl.alloc_local([BLK_N // SOFTMAX_LD_CHUNK], "float32")
                        for chunk_idx in range(BLK_N // SOFTMAX_LD_CHUNK):
                            txl.ptx[TMEM_LD_RED_32](
                                *(s_chunk[chunk_idx * SOFTMAX_LD_CHUNK + i] for i in range(SOFTMAX_LD_CHUNK)),
                                chunk_max[chunk_idx],
                                tmem(wg_id * MMA_N + chunk_idx * SOFTMAX_LD_CHUNK),
                            )
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                    else:
                        for chunk_idx in range(BLK_N // SOFTMAX_LD_CHUNK):
                            tmem_load(
                                s_chunk,
                                chunk_idx * SOFTMAX_LD_CHUNK,
                                tmem(wg_id * MMA_N + chunk_idx * SOFTMAX_LD_CHUNK),
                                SOFTMAX_LD_CHUNK,
                            )
                        if SEP_P:
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                    if SEP_P:

                        txl.ptx.tcgen05.fence__before_thread_sync()
                        s_free.arrive(wg_id)
                    if apply_mask:
                        apply_mask_fn(s_chunk, m_block_idx, i_kv)
                    row_max_old = txl.local_scalar("float32")
                    if is_first:
                        reduce_max_128(tile_max, s_chunk)
                    elif use_red:
                        txl.assign(row_max_old, row_max)
                        txl.ptx[MAX3_F32](tile_max[0], row_max_old, chunk_max[0], chunk_max[1])
                        txl.ptx[MAX3_F32](tile_max[0], tile_max[0], chunk_max[2], chunk_max[3])
                    else:
                        txl.assign(row_max_old, row_max)
                        txl.assign(tile_max[0], row_max_old)
                        reduce_max_128(tile_max, s_chunk, accum=True)
                    row_max_new = txl.local_scalar("float32")
                    acc_scale = txl.local_scalar("float32")
                    acc_scale_ = txl.local_scalar("float32")
                    row_max_safe = txl.local_scalar("float32")
                    txl.assign(row_max_new, tile_max[0])
                    txl.assign(
                        row_max_safe,
                        txl.if_then_else(
                            tile_max[0] == txl.float32(NEG_INF), txl.float32(0.0), tile_max[0]
                        ),
                    )
                    if is_first:
                        txl.assign(acc_scale, txl.float32(1.0))
                    else:
                        txl.assign(acc_scale_, (row_max_old - row_max_safe) * scale_log2)
                        with txl.if_(acc_scale_ >= -rescale_threshold):
                            with txl.then_():
                                txl.assign(row_max_new, row_max_old)
                                txl.assign(row_max_safe, row_max_old)
                                txl.assign(acc_scale, txl.float32(1.0))
                            with txl.else_():
                                txl.ptx.ex2.approx.ftz.f32(acc_scale, acc_scale_)
                    txl.assign(row_max, row_max_new)
                    if CORR_STANDIN and not is_first:

                        corr_needed = txl.local_scalar("uint32")
                        row_rescales = txl.local_scalar("int32")
                        txl.assign(row_rescales, txl.Select(acc_scale < txl.float32(1.0), 1, 0))
                        txl.ptx.vote_sync.any.pred(
                            corr_needed, txl.ptx.pred(row_rescales), txl.uint32(0xFFFFFFFF)
                        )
                    row_max_scaled = row_max_safe * scale_log2
                    with txl.if_(warp_id == 0), txl.then_():
                        txl.cuda.iket.mark("softmax-phase-1")
                    txl.cuda.iket.range_end(softmax_max_token[0])
                    if not is_first:
                        sScale_idx = tid_in_wg + wg_id * BLK_M
                        txl.ptx.st.shared.f32(sScale.ptr_to([sScale_idx]), acc_scale)
                    txl.ptx.bar.arrive(txl.cast(1 + wg_id * 4 + warp_id, ty="uint32"), 64)
                    softmax_fma_token = iket_range("softmax-fma", leader_only=True)
                    for i in range(BLK_N // 2):
                        fma_f32x2(s_chunk, 2 * i, txl.float32(scale_log2), -row_max_scaled)
                    txl.cuda.iket.range_end(softmax_fma_token[0])
                    if EXP_TOKEN:
                        exp_wait_token = iket_range("softmax-token", leader_only=True)
                        txl.ptx.bar.sync(txl.cast(BAR_EXP_TOKEN + wg_id, ty="uint32"), 256)
                        txl.cuda.iket.range_end(exp_wait_token[0])
                    softmax_exp2_token = iket_range("softmax-exp2", leader_only=True)
                    DO_SUM = not MMA_SUM
                    if SUM_EARLY and DO_SUM:
                        sacc = txl.alloc_local([8], "float32")
                    if F16_PAIRS:

                        hacc = txl.alloc_local([4], "uint64")
                        zero2 = txl.local_scalar("uint64", init=txl.uint64(0))
                        f32_pairs = [i for i in range(BLK_N // 4 // 2) if not f16_pair(i)]
                        f16_pairs = [i for i in range(BLK_N // 4 // 2) if f16_pair(i)]
                    else:
                        f32_pairs = list(range(BLK_N // 4 // 2))
                        f16_pairs = []
                    for frag_idx in range(4):
                        for i in range(BLK_N // 4 // 2):
                            idx = frag_idx * BLK_N // 4 + 2 * i
                            if i in f16_pairs:
                                h2 = txl.local_scalar("uint32")
                                e2 = txl.local_scalar("uint32")
                                x2 = txl.local_scalar("uint64")
                                txl.ptx.mov.b64(x2, s_chunk[idx], s_chunk[idx + 1])
                                txl.ptx["add.rz.ftz.f16x2.f32x2.f32x2"](h2, x2, zero2)
                                txl.ptx["ex2.approx.f16x2"](e2, h2)
                                txl.ptx["mul.bf16x2.bf16x2.f16x2"](p_chunk[idx // 2], one_bf2, e2)
                                k = f16_pairs.index(i) % 4
                                first = frag_idx == 0 and f16_pairs.index(i) < 4
                                if DO_SUM:
                                    txl.ptx["add.rn.f32x2.f16x2.f32x2"](hacc[k], e2, zero2 if first else hacc[k])
                            elif (
                                i * 2 % 16 < 16 - 2 * EMU_PAIRS
                                or frag_idx >= 4 - 1
                                or frag_idx < EMU_START
                                or apply_mask
                            ):
                                txl.ptx.ex2.approx.ftz.f32(s_chunk[idx], s_chunk[idx])
                                txl.ptx.ex2.approx.ftz.f32(s_chunk[idx + 1], s_chunk[idx + 1])
                            else:
                                ex2_emulation_2(s_chunk, idx, s_chunk[idx], s_chunk[idx + 1])
                        for i in f32_pairs:
                            idx = frag_idx * BLK_N // 4 + 2 * i
                            cast_f32x2_bf16x2(p_chunk, s_chunk, idx)
                        if SUM_EARLY and DO_SUM:

                            for j, i in enumerate(f32_pairs):
                                idx = frag_idx * BLK_N // 4 + 2 * i
                                slot = 2 * (j % 4)
                                if frag_idx == 0 and j < 4:
                                    txl.assign(sacc[slot], s_chunk[idx])
                                    txl.assign(sacc[slot + 1], s_chunk[idx + 1])
                                else:
                                    add_f32x2(sacc, slot, s_chunk, idx)
                    if EXP_TOKEN:

                        txl.ptx.bar.arrive(txl.cast(BAR_EXP_TOKEN + 1 - wg_id, ty="uint32"), 256)
                    if SUM_EARLY and DO_SUM:
                        add_f32x2(sacc, 0, sacc, 2)
                        add_f32x2(sacc, 4, sacc, 6)
                        add_f32x2(sacc, 0, sacc, 4)
                        if F16_PAIRS:
                            nh = min(4, len(f16_pairs))
                            hs = txl.alloc_local([8], "float32")
                            for k in range(nh):
                                txl.ptx.mov.b64(hs[2 * k], hs[2 * k + 1], hacc[k])
                            if nh == 4:
                                add_f32x2(hs, 0, hs, 2)
                                add_f32x2(hs, 4, hs, 6)
                                add_f32x2(hs, 0, hs, 4)
                            elif nh >= 2:
                                for k in range(1, nh):
                                    add_f32x2(hs, 0, hs, 2 * k)
                            add_f32x2(sacc, 0, hs, 0)
                        if is_first:
                            txl.assign(row_sum[0], sacc[0] + sacc[1])
                        else:
                            txl.assign(row_sum[0], row_sum[0] * acc_scale + (sacc[0] + sacc[1]))
                    txl.cuda.iket.range_end(softmax_exp2_token[0])
                    softmax_tmem_st_token = iket_range("softmax-tmem-st", leader_only=True)
                    if SEP_P:

                        pv_done.wait(wg_id, pvd_epoch.phase)
                        pvd_epoch.advance()
                        txl.ptx.tcgen05.fence__after_thread_sync()
                    P_Q = BLK_N // 4 // 2
                    for i in range(P_SPLIT_Q):
                        tmem_store(p_chunk, i * P_Q, tmem(p_col(wg_id) + i * P_Q))
                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    arrive_mma_in(p_o_rescale, wg_id)
                    if CORR_STANDIN and not is_first:

                        with txl.if_(corr_needed == txl.uint32(0)), txl.then_():
                            arrive_mma_in(p_o_rescale, wg_id)
                    for i in range(4 - P_SPLIT_Q):
                        tmem_store(
                            p_chunk,
                            (P_SPLIT_Q + i) * P_Q,
                            tmem(p_col(wg_id) + (P_SPLIT_Q + i) * P_Q),
                        )
                    with txl.if_(warp_id == 0), txl.then_():
                        txl.cuda.iket.mark("softmax-phase-2")
                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    arrive_mma_in(p_ready_2, wg_id)
                    with txl.if_(warp_id == 0), txl.then_():
                        txl.cuda.iket.mark("softmax-phase-3")
                    txl.cuda.iket.range_end(softmax_tmem_st_token[0])
                    softmax_corr.empty.wait(wg_id, softmax_epoch.phase)
                    with txl.if_(warp_id == 0), txl.then_():
                        txl.cuda.iket.mark("softmax-phase-4")
                    softmax_sum_token = iket_range("softmax-sum", leader_only=True)
                    score_epoch.advance()
                    softmax_epoch.advance()
                    if not SUM_EARLY and DO_SUM:
                        if is_first:
                            reduce_sum_128(row_sum, s_chunk)
                        else:
                            txl.assign(row_sum[0], row_sum[0] * acc_scale)
                            reduce_sum_128(row_sum, s_chunk, accum=True)
                    with txl.if_(warp_id == 0), txl.then_():
                        txl.cuda.iket.mark("softmax-phase-5")
                    txl.cuda.iket.range_end(softmax_sum_token[0])

                softmax_corr.empty.wait(wg_id, softmax_epoch.phase)
                softmax_epoch.advance()

                softmax_step(blk_hi - 1, apply_mask=True, is_first=True)
                top_after_first = blk_hi - 1
                if is_causal:
                    masked_lo = txl.max(m_block_idx * Q_STAGES, blk_lo)
                    num_phase2_blocks = txl.max(top_after_first - masked_lo, 0)
                    with txl.serial(num_phase2_blocks, unroll=False) as i:
                        softmax_step(top_after_first - 1 - i, apply_mask=True)
                    top_unmasked = txl.min(top_after_first, masked_lo)
                else:
                    top_unmasked = top_after_first
                with txl.serial(top_unmasked - blk_lo, unroll=False) as i:
                    softmax_step(top_unmasked - 1 - i, apply_mask=False)

                m_log2 = txl.local_scalar("float32")
                txl.assign(
                    m_log2,
                    txl.Select(row_max == txl.float32(NEG_INF), txl.float32(0.0), row_max)
                    * scale_log2,
                )

                def combiner_epilogue():
                    s0 = txl.local_scalar("int32")
                    ns = txl.local_scalar("int32")
                    txl.assign(s0, slot_v & 65535)
                    txl.assign(ns, slot_v >> 16)
                    if CPF_ON:

                        cpf = txl.local_scalar("int32")
                        txl.assign(cpf, txl.Select(e_cur + 1 == e_end, 1, 0))

                    with txl.if_(tid_in_wg == 0), txl.then_():
                        fv = txl.local_scalar("int32")

                        def spin(j):
                            fptr = flags.ptr_to([slot_of(s0 + j) * 2 + wg_id])
                            txl.ptx.ld.acquire.gpu.global_.b32(fv, fptr)
                            with txl.while_(fv == 0):
                                txl.ptx.ld.acquire.gpu.global_.b32(fv, fptr)

                            txl.ptx.st.global_.b32(fptr, txl.int32(0))

                        for j in range(MAX_NS):
                            with txl.if_(j < ns), txl.then_():
                                if CPF_ON and j == 0:
                                    with txl.if_(cpf == 0), txl.then_():
                                        spin(j)
                                else:
                                    spin(j)
                    txl.ptx.bar.sync(txl.cast(BAR_SM_MERGE + wg_id, ty="uint32"), 128)
                    if CPF_ON:
                        with txl.if_(cpf != 0), txl.then_():

                            cpf_flag.wait(0, 0)

                    neg = txl.float32(NEG_INF)
                    mj = txl.alloc_local([MAX_NS], "float32")
                    lj = txl.alloc_local([MAX_NS], "float32")
                    wj = txl.alloc_local([MAX_NS], "float32")
                    for j in range(MAX_NS):
                        txl.assign(mj[j], neg)
                        txl.assign(lj[j], txl.float32(0.0))
                        with txl.if_(j < ns), txl.then_():
                            base = (slot_of(s0 + j) * 2 + wg_id) * (2 * BLK_M) + tid_in_wg
                            txl.ptx.ld.global_.cg.f32(mj[j], ws_ml.ptr_to([base]))
                            txl.ptx.ld.global_.cg.f32(lj[j], ws_ml.ptr_to([base + BLK_M]))
                    EPI = 32
                    NT = HEAD_DIM // EPI
                    PF = max(1, min(NT, COMB_PF))

                    pf = txl.alloc_local([PF * EPI], "float32")

                    def issue_pf(d_tile):
                        b0 = (d_tile % PF) * EPI
                        base4 = (
                            (slot_of(s0) * 2 + wg_id) * (HEAD_DIM // 4) + d_tile * (EPI // 4)
                        ) * BLK_M + tid_in_wg
                        for k in range(EPI // 4):
                            txl.ptx.ld.global_.cg.v4.f32(
                                pf[b0 + 4 * k],
                                pf[b0 + 4 * k + 1],
                                pf[b0 + 4 * k + 2],
                                pf[b0 + 4 * k + 3],
                                ws_o.ptr_to([(base4 + k * BLK_M) * 4]),
                            )

                    if not CPF_ON:
                        for t in range(PF):
                            issue_pf(t)

                    if MMA_SUM:
                        o_ready.wait(wg_id, tmem_epoch.phase)
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        for epi_q in range(2):
                            with txl.if_(wg_id == epi_q), txl.then_():
                                mma_row_sum(row_sum[0], epi_q)
                    m_own = txl.local_scalar("float32")
                    txl.assign(m_own, txl.Select(row_sum[0] > txl.float32(0.0), m_log2, neg))
                    m_tot = txl.local_scalar("float32")
                    txl.assign(m_tot, m_own)
                    for j in range(MAX_NS):
                        txl.assign(mj[j], txl.Select(lj[j] > txl.float32(0.0), mj[j], neg))
                        txl.assign(m_tot, txl.max(m_tot, mj[j]))
                    m_ref = txl.local_scalar("float32")
                    txl.assign(m_ref, txl.Select(m_tot == neg, txl.float32(0.0), m_tot))
                    w_own = txl.local_scalar("float32")
                    txl.ptx.ex2.approx.ftz.f32(w_own, m_own - m_ref)
                    total = txl.local_scalar("float32")
                    txl.assign(total, w_own * row_sum[0])
                    for j in range(MAX_NS):
                        txl.ptx.ex2.approx.ftz.f32(wj[j], mj[j] - m_ref)
                        txl.assign(total, total + wj[j] * lj[j])
                    inv_total = txl.local_scalar("float32")
                    txl.ptx.rcp.approx.ftz.f32(
                        inv_total, txl.Select(total > txl.float32(0.0), total, txl.float32(1.0))
                    )
                    txl.assign(
                        inv_total,
                        txl.Select(total > txl.float32(0.0), inv_total, txl.float32(0.0)),
                    )
                    a_own = txl.local_scalar("float32")
                    txl.assign(a_own, w_own * inv_total)
                    for j in range(MAX_NS):
                        txl.assign(wj[j], wj[j] * inv_total)

                    if not MMA_SUM:
                        o_ready.wait(wg_id, tmem_epoch.phase)
                    if EPI_MODE == "tma":
                        corr_epi.empty.wait(wg_id, epi_epoch.phase)
                    o_f = txl.alloc_local([EPI], "float32")
                    p_f = txl.alloc_local([EPI], "float32")
                    o_b = txl.alloc_local([EPI // 2], "uint32")

                    q_stage = txl.local_scalar("int32")
                    txl.assign(q_stage, txl.Select(e_cur + 1 == e_end, 1, 0))
                    for epi_q in range(2):
                        with txl.if_(wg_id == epi_q), txl.then_():
                            stage = o_smem[epi_q] if EPI_MODE == "tma" else q_smem[epi_q]

                            def finish_d_tile(d0):

                                for j in range(1, MAX_NS):
                                    with txl.if_(j < ns), txl.then_():
                                        base4 = (
                                            (slot_of(s0 + j) * 2 + epi_q) * (HEAD_DIM // 4) + d0 // 4
                                        ) * BLK_M + tid_in_wg
                                        for k in range(EPI // 4):
                                            txl.ptx.ld.global_.cg.v4.f32(
                                                p_f[4 * k],
                                                p_f[4 * k + 1],
                                                p_f[4 * k + 2],
                                                p_f[4 * k + 3],
                                                ws_o.ptr_to([(base4 + k * BLK_M) * 4]),
                                            )
                                        for i in range(EPI):
                                            txl.assign(o_f[i], o_f[i] + wj[j] * p_f[i])
                                for i in range(EPI // 2):
                                    cast_f32x2_bf16x2(o_b, o_f, 2 * i)

                                def stage_store():
                                    for i in range(EPI // 8):
                                        txl.ptx.st.shared.v4.u32(
                                            stage.ptr_to(tid_in_wg, d0 + i * 8),
                                            o_b[i * 4],
                                            o_b[i * 4 + 1],
                                            o_b[i * 4 + 2],
                                            o_b[i * 4 + 3],
                                        )

                                if EPI_MODE == "tma":
                                    stage_store()
                                else:
                                    with txl.if_(q_stage != 0):
                                        with txl.then_():
                                            stage_store()
                                        with txl.else_():
                                            store_o_row(epi_q, d0, o_b, EPI // 2)

                            def merge_global_loop():

                                if CPF_ON:
                                    for t in range(PF):
                                        issue_pf(t)
                                for d_tile in range(NT):
                                    d0 = d_tile * EPI
                                    b0 = (d_tile % PF) * EPI
                                    tmem_load(o_f, 0, tmem(o_col(epi_q) + d0), EPI)
                                    for i in range(EPI):
                                        txl.assign(o_f[i], o_f[i] * a_own + wj[0] * pf[b0 + i])
                                    if d_tile + PF < NT:
                                        issue_pf(d_tile + PF)
                                    finish_d_tile(d0)

                            def merge_cpf_loop():

                                cpf_bar.wait(epi_q, 0)
                                cbase = txl.alloc_local([2], "int32")
                                for h in range(2):
                                    if CPF_Q and epi_q == 1:
                                        txl.assign(cbase[h], h * (CPF_CHUNK // 4))
                                    else:
                                        sl = txl.local_scalar("int32")
                                        txl.ptx.ld.shared.s32(sl, cpf_slot.ptr_to([2 * epi_q + h]))
                                        txl.assign(cbase[h], (kv_base + sl * KV_SLOT_BYTES) // 4)
                                for d_tile in range(NT):
                                    d0 = d_tile * EPI
                                    tmem_load(o_f, 0, tmem(o_col(epi_q) + d0), EPI)

                                    h = d_tile // (NT // 2)
                                    dl4 = (d0 % (HEAD_DIM // 2)) // 4
                                    for k in range(EPI // 4):
                                        txl.ptx.ld.shared.v4.f32(
                                            p_f[4 * k],
                                            p_f[4 * k + 1],
                                            p_f[4 * k + 2],
                                            p_f[4 * k + 3],
                                            qkv_f32.ptr_to([cbase[h] + ((dl4 + k) * BLK_M + tid_in_wg) * 4]),
                                        )
                                    for i in range(EPI):
                                        txl.assign(o_f[i], o_f[i] * a_own + wj[0] * p_f[i])
                                    finish_d_tile(d0)

                            if CPF_ON:
                                with txl.if_(cpf != 0):
                                    with txl.then_():
                                        merge_cpf_loop()
                                    with txl.else_():
                                        merge_global_loop()
                            else:
                                merge_global_loop()
                    txl.ptx.fence.proxy.async_.shared__cta()
                    if EPI_MODE == "tma":
                        corr_epi.full.arrive(wg_id)
                    else:

                        txl.ptx.bar.sync(txl.cast(BAR_SM_MERGE + wg_id, ty="uint32"), 128)
                        with txl.if_(q_stage != 0), txl.then_():
                            with txl.if_(tid_in_wg == 0), txl.then_():
                                for epi_q in range(2):
                                    with txl.if_(wg_id == epi_q), txl.then_():
                                        txl.ptx[tma_s2g](
                                            txl.address_of(O2_map),
                                            *tma_coords_qkvo(q_tile_start(epi_q)),
                                            q_smem[epi_q].ptr_to(0, 0),
                                        )
                                txl.ptx.cp.async_.bulk.commit_group()

                                txl.ptx.cp.async_.bulk.wait_group.read(0)

                with txl.if_(mode_v == MODE_COMBINER):
                    with txl.then_():
                        combiner_epilogue()

                        softmax_corr.empty.arrive(wg_id)
                        arrive_mma_in(p_o_rescale, wg_id)
                    with txl.else_():
                        txl.ptx.st.shared.f32(
                            sScale.ptr_to([tid_in_wg + wg_id * BLK_M]), row_sum[0]
                        )
                        txl.ptx.st.shared.f32(
                            sScale.ptr_to([Q_STAGES * BLK_M + tid_in_wg + wg_id * BLK_M]), m_log2
                        )
                        txl.ptx.bar.arrive(txl.cast(1 + wg_id * 4 + warp_id, ty="uint32"), 64)
                tmem_epoch.advance()
                if EPI_MODE == "tma":
                    with txl.if_(mode_v != MODE_PRODUCER), txl.then_():
                        epi_epoch.advance()

            with r_correction:

                def stats_sync(i_q):
                    txl.ptx.bar.sync(txl.cast(1 + i_q * 4 + warp_id, ty="uint32"), 64)

                def write_partial(i_q, l_c, m_c):

                    tb = slot_of(slot_v) * 2 + i_q
                    txl.ptx.st.global_.f32(ws_ml.ptr_to([tb * (2 * BLK_M) + tid_in_wg]), m_c)
                    txl.ptx.st.global_.f32(
                        ws_ml.ptr_to([tb * (2 * BLK_M) + BLK_M + tid_in_wg]), l_c
                    )
                    W = 16
                    o_w = txl.alloc_local([W], "float32")
                    for d_tile in range(HEAD_DIM // W):
                        d0 = d_tile * W
                        tmem_load(o_w, 0, tmem(o_col(i_q) + d0), W)
                        for k in range(W // 4):
                            base4 = (tb * (HEAD_DIM // 4) + d0 // 4 + k) * BLK_M + tid_in_wg
                            txl.ptx.st.global_.v4.f32(
                                ws_o.ptr_to([base4 * 4]),
                                o_w[4 * k],
                                o_w[4 * k + 1],
                                o_w[4 * k + 2],
                                o_w[4 * k + 3],
                            )

                    txl.ptx.tcgen05.wait__ld.sync.aligned()

                def publish_partials():

                    txl.ptx.bar.sync(txl.uint32(BAR_CORR_PUB), txl.uint32(128))
                    with txl.if_(tid_in_wg == 0), txl.then_():
                        txl.ptx.fence.acq_rel.gpu()
                        for i_q in range(2):
                            txl.ptx.red.relaxed.gpu.global_.add.s32(
                                flags.ptr_to([slot_of(slot_v) * 2 + i_q]), txl.int32(1)
                            )

                stats_sync(0)
                softmax_corr.empty.arrive(0)
                stats_sync(1)
                if not CROSS_STAGE:
                    softmax_corr.empty.arrive(1)
                softmax_epoch.advance()
                if SEP_P:

                    pvd_epoch.advance()
                corr_trip_count = blk_hi - blk_lo
                with txl.serial(corr_trip_count - 1, unroll=False) as _i_kv:
                    for i_q in range(2):
                        stats_sync(i_q)
                        corr_tok = iket_range("correction", leader_only=True)
                        acc_scale = txl.local_scalar("float32")
                        should_rescale = txl.local_scalar("int32")
                        txl.ptx.ld.shared.f32(acc_scale, sScale.ptr_to([tid_in_wg + i_q * BLK_M]))
                        if not CROSS_STAGE:
                            softmax_corr.empty.arrive(i_q)
                        txl.assign(should_rescale, txl.Select(acc_scale < txl.float32(1.0), 1, 0))
                        any_needs_rescale = txl.local_scalar("uint32")
                        txl.ptx.vote_sync.any.pred(
                            any_needs_rescale, txl.ptx.pred(should_rescale), txl.uint32(0xFFFFFFFF)
                        )
                        if SEP_P:

                            pv_done.wait(i_q, pvd_epoch.phase)
                            txl.ptx.tcgen05.fence__after_thread_sync()
                        with txl.if_(any_needs_rescale != 0), txl.then_():
                            RESCALE_TILE = 16
                            o_row = txl.alloc_local([RESCALE_TILE], "float32")
                            for d_tile in range(ceildiv(O_W, RESCALE_TILE)):
                                d_start = d_tile * RESCALE_TILE
                                addr = tmem(o_col(i_q) + d_start)
                                tmem_load(o_row, 0, addr, RESCALE_TILE)
                                for i in range(RESCALE_TILE // 2):
                                    mul_f32x2(o_row, 2 * i, acc_scale)
                                tmem_store(o_row, 0, addr)
                            txl.ptx.tcgen05.wait__st.sync.aligned()
                            if CORR_STANDIN:
                                arrive_mma_in(p_o_rescale, i_q)
                        if not CORR_STANDIN:
                            arrive_mma_in(p_o_rescale, i_q)
                        if CROSS_STAGE:
                            softmax_corr.empty.arrive(1 - i_q)
                        txl.cuda.iket.range_end(corr_tok[0])
                    softmax_epoch.advance()
                    if SEP_P:
                        pvd_epoch.advance()
                if CROSS_STAGE:
                    softmax_corr.empty.arrive(1)

                with txl.if_(mode_v != MODE_COMBINER), txl.then_():
                    for i_q in range(2):
                        stats_sync(i_q)
                        row_sum_c = txl.local_scalar("float32")
                        m_c = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(row_sum_c, sScale.ptr_to([tid_in_wg + i_q * BLK_M]))
                        txl.ptx.ld.shared.f32(
                            m_c, sScale.ptr_to([Q_STAGES * BLK_M + tid_in_wg + i_q * BLK_M])
                        )
                        softmax_corr.empty.arrive(i_q)
                        o_ready.wait(i_q, tmem_epoch.phase)
                        if MMA_SUM:
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            mma_row_sum(row_sum_c, i_q)
                        with txl.if_(mode_v == MODE_PRODUCER):
                            with txl.then_():
                                write_partial(i_q, row_sum_c, m_c)
                            with txl.else_():
                                if EPI_MODE == "tma":
                                    corr_epi.empty.wait(i_q, epi_epoch.phase)
                                if EPI_MODE == "warp":

                                    with txl.if_(lane_id == 0), txl.then_():
                                        txl.ptx.cp.async_.bulk.wait_group.read(0)
                                    txl.cuda.warp_sync()
                                epi_tok = iket_range("epi-ld-tmem", leader_only=True)
                                zero_or_nan = tvm_tirx.tirx.any(
                                    row_sum_c == txl.float32(0.0), row_sum_c != row_sum_c
                                )
                                norm_scale = txl.local_scalar("float32")
                                txl.ptx.rcp.approx.ftz.f32(
                                    norm_scale, txl.Select(zero_or_nan, txl.float32(1.0), row_sum_c)
                                )
                                o_row_f32 = txl.alloc_local([TMEM_EPI_LD_SIZE], "float32")
                                o_row_bf16 = txl.alloc_local([TMEM_EPI_LD_SIZE // 2], "uint32")
                                for d_tile in range(ceildiv(HEAD_DIM, TMEM_EPI_LD_SIZE)):
                                    d_start = d_tile * TMEM_EPI_LD_SIZE
                                    tmem_load(
                                        o_row_f32,
                                        0,
                                        tmem(o_col(i_q) + d_start),
                                        TMEM_EPI_LD_SIZE,
                                    )
                                    for i in range(TMEM_EPI_LD_SIZE // 2):
                                        mul_f32x2(o_row_f32, 2 * i, norm_scale)
                                    for i in range(TMEM_EPI_LD_SIZE // 2):
                                        cast_f32x2_bf16x2(o_row_bf16, o_row_f32, 2 * i)
                                    if EPI_MODE == "direct":
                                        store_o_row(i_q, d_start, o_row_bf16, TMEM_EPI_LD_SIZE // 2)
                                    else:
                                        for i in range(TMEM_EPI_LD_SIZE // 8):
                                            if EPI_MODE == "tma":
                                                dst = o_smem[i_q].ptr_to(tid_in_wg, d_start + i * 8)
                                            else:
                                                dst = o_warp[warp_id].ptr_to(lane_id, d_start + i * 8)
                                            txl.ptx.st.shared.v4.u32(
                                                dst,
                                                o_row_bf16[i * 4],
                                                o_row_bf16[i * 4 + 1],
                                                o_row_bf16[i * 4 + 2],
                                                o_row_bf16[i * 4 + 3],
                                            )
                                txl.cuda.iket.range_end(epi_tok[0])
                                if EPI_MODE == "tma":
                                    txl.ptx.fence.proxy.async_.shared__cta()
                                    corr_epi.full.arrive(i_q)
                                elif EPI_MODE == "warp":
                                    txl.ptx.fence.proxy.async_.shared__cta()
                                    txl.cuda.warp_sync()
                                    with txl.if_(lane_id == 0), txl.then_():
                                        txl.ptx[tma_s2g](
                                            txl.address_of(O_map),
                                            *tma_coords_qkvo(q_tile_start(i_q) + warp_id * 32),
                                            o_warp[warp_id].ptr_to(0, 0),
                                        )
                                        txl.ptx.cp.async_.bulk.commit_group()
                        arrive_mma_in(p_o_rescale, i_q)
                    with txl.if_(mode_v == MODE_PRODUCER), txl.then_():
                        publish_partials()
                tmem_epoch.advance()
                if EPI_MODE == "tma":
                    with txl.if_(mode_v != MODE_PRODUCER), txl.then_():
                        epi_epoch.advance()
                softmax_epoch.advance()

            txl.assign(e_cur, e_cur + 1)

        if EPI_MODE == "warp":

            with txl.if_(wg_id == 2), txl.then_():
                with txl.if_(lane_id == 0), txl.then_():
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
        if EXP_TOKEN:

            with txl.if_(wg_id == 0), txl.then_():
                txl.ptx.bar.sync(txl.uint32(BAR_EXP_TOKEN), txl.uint32(256))
        if CL > 1:

            with txl.if_(warp_cta == 13), txl.then_():
                for _ in range(KV_DEPTH):
                    kv_load.empty.wait(kv_pipe.stage, kv_pipe.phase)
                    kv_pipe.advance()
                if MMA2:

                    for i_q in range(Q_STAGES):
                        q_load.empty.wait(i_q, q_epoch.phase)
            txl.cuda.cluster_sync()
        else:
            txl.cuda.cta_sync()
        with txl.if_(warp_cta == 0), txl.then_():
            dealloc = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(dealloc, tmem_addr.ptr_to([0]))
            txl.ptx[TMEM_RELINQUISH_2CTA if MMA2 else TMEM_RELINQUISH]()
            txl.ptx[TMEM_DEALLOC_2CTA if MMA2 else (TMEM_DEALLOC_X if TMEM_COLS > 512 else TMEM_DEALLOC)](
                dealloc, txl.uint32(TMEM_COLS)
            )

    return fa_fwd

_COMPILED = {}

def _backend_config(head_dim, is_causal):
    reg_level = str(_split_cfg(head_dim, is_causal)[2])

    return {
        "cuda": {
            "arch": ARCH,
            "compiler": "nvcc",
            "target_format": "cubin",
            "nvcc": ["--use_fast_math"],
            "ptxas": ["-v", "--warn-on-local-memory-usage", "--register-usage-level=" + reg_level],
        }
    }

def get_executable(head_dim, is_causal, cfg):
    key = (head_dim, is_causal, cfg, STATS_MODE, EMU_PAIRS_D64, EMU_PAIRS_D128,
           EXP_TOKEN_D64, EXP_TOKEN_D128, F16_PAIRS_D64, F16_PAIRS_D128, MMA_SUM_D64,
           LDRED_ROWMAX, SEP_P_ORDER_C, SEP_P_ORDER_NC, SUM_EARLY_D64, SUM_EARLY_D128, COMB_PF_D64, COMB_PF_D128, CORR_STANDIN, CPF, CPF_D64,
           _split_cfg(head_dim, is_causal))
    if key not in _COMPILED:
        func = make_kernel(head_dim, is_causal, cfg).func
        cfg = _backend_config(head_dim, is_causal)
        target = tvm_tirx.target.Target({"kind": "cuda", "arch": ARCH, "backend_config": cfg})
        _COMPILED[key] = tvm_tirx.tirx.compile(
            tvm_tirx.IRModule({"main": func}), target=target, pipeline="tirx"
        )
    return _COMPILED[key]

class _AlignedTensorMap:
    def __init__(self):
        self._storage = ctypes.create_string_buffer(128 + 64)
        base = ctypes.addressof(self._storage)
        self.ptr = ctypes.c_void_p((base + 63) & ~63)

def _encode(tensor, dims, strides, box):
    desc = _AlignedTensorMap()
    rank = len(dims)
    tvm_ffi.get_global_func("runtime.cuTensorMapEncodeTiled")(
        desc.ptr,
        "bfloat16",
        rank,
        ctypes.c_void_p(int(tensor.data_ptr())),
        *dims,
        *strides,
        *box,
        *((1,) * rank),
        0,
        3,
        2,
        0,
    )
    return desc

def _bhsd_map(t, seq_len, head_dim, box_rows, box_halves=2):
    heads = t.shape[0] * t.shape[1]
    row_bytes = head_dim * BF16_BYTES
    if head_dim == 64:
        return _encode(t, (64, seq_len, heads), (row_bytes, seq_len * row_bytes), (64, box_rows, 1))
    return _encode(
        t,
        (64, seq_len, 2, heads),
        (row_bytes, 128, seq_len * row_bytes),
        (64, box_rows, box_halves, 1),
    )

def _kv_map(t, seq_len, head_dim, cluster):

    if cluster == 1:
        return _bhsd_map(t, seq_len, head_dim, BLK_N)
    if head_dim == 64:
        return _bhsd_map(t, seq_len, head_dim, BLK_N // 2)
    return _bhsd_map(t, seq_len, head_dim, BLK_N, box_halves=1)

ENTRY_COST = 0.5
MERGE_COST = 1.0

DIAG_COST = 0.8

LONE_SLACK = 2.0
MIN_PIECE = 2
_FORCE_CTAS = None
PLAN = "auto"
L2_KV_BUDGET = 50 << 20
KV_L2_LIMIT = 96 << 20

def _num_sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count

def _piece_cost(nd, pos, take):

    return take + DIAG_COST * max(0, min(pos + take, nd) - pos)

def _max_take(nd, pos, room):
    k = int(room)
    while k > 0 and _piece_cost(nd, pos, k) > room + 1e-9:
        k -= 1
    return k

def _stream_k(tasks, rest, G, cap, nds=None):

    sk = [[] for _ in range(G)]
    loads = [0.0] * G
    c = 0
    for t in rest:
        n = tasks[t][2]
        nd = nds[t] if nds else 0
        pos = 0
        while pos < n:
            rem = n - pos
            extra = ENTRY_COST + (MERGE_COST if pos > 0 else 0.0)
            room = cap - loads[c] - extra
            if c == G - 1 or _piece_cost(nd, pos, rem) <= room:
                take = rem
            else:
                if loads[c] == 0.0:
                    room -= LONE_SLACK
                take = _max_take(nd, pos, room)
                if take < MIN_PIECE:
                    c += 1
                    continue
                if rem - take < MIN_PIECE:
                    take = rem - MIN_PIECE
                    if take < MIN_PIECE:
                        c += 1
                        continue
            sk[c].append((t, pos, pos + take))
            loads[c] += _piece_cost(nd, pos, take) + extra
            pos += take
            if pos < n:
                c += 1
    return sk, loads

def _greedy_split(tasks, G, target):

    import heapq

    heap = [(0.0, c) for c in range(G)]
    seq = [[] for _ in range(G)]
    nslot = 0
    for (h, m, n) in tasks:
        pieces = []
        pos = 0
        while pos < n:
            load, c = heapq.heappop(heap)
            rem = n - pos
            extra = ENTRY_COST + (MERGE_COST if pieces else 0.0)
            room = target - load - extra
            if room >= rem - 0.5 or len(pieces) == MAX_NS or room < MIN_PIECE:
                take = rem
            else:
                take = int(room)
                if rem - take < MIN_PIECE:
                    take = rem - MIN_PIECE
                if take < MIN_PIECE:
                    take = rem
            pieces.append((c, pos, pos + take))
            heapq.heappush(heap, (load + take + extra, c))
            pos += take
        if len(pieces) == 1:
            seq[pieces[0][0]].append((h, m, 0, n, MODE_FULL, 0))
            continue
        s0 = nslot
        for j, (c, p0, p1) in enumerate(pieces[:-1]):
            seq[c].append((h, m, n - p1, n - p0, MODE_PRODUCER, s0 + j))
        nslot += len(pieces) - 1
        c, p0, p1 = pieces[-1]
        seq[c].append((h, m, n - p1, n - p0, MODE_COMBINER, s0 | ((len(pieces) - 1) << 16)))
    return seq, max(l for (l, c) in heap), nslot

def _balanced_stream_k(tasks, rest, G, nds=None):

    base = sum(_piece_cost(nds[t] if nds else 0, 0, tasks[t][2]) + ENTRY_COST for t in rest) / G
    lo, hi = base, 1.5 * base + 10.0
    best = None

    def consider(cap):
        nonlocal best
        sk, loads = _stream_k(tasks, rest, G, cap, nds)
        if best is None or max(loads) < best[0] - 1e-9:
            best = (max(loads), sk)
        return loads

    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if consider(mid)[-1] > mid:
            lo = mid
        else:
            hi = mid
    c0, step = best[0], 0.05 * max(1.0, base / 100.0)
    for i in range(-40, 41):
        consider(c0 + i * step)
    return best[1]

def _append_sk_entries(entries, sk, tasks, G, slot_base=0):

    owners = {}
    for c in range(G):
        for (t, p0, p1) in sk[c]:
            owners.setdefault(t, []).append(c)
    for c in range(G):
        prod, full, comb = [], [], []
        for (t, p0, p1) in sk[c]:
            h, m, n = tasks[t]
            lo, hi = n - p1, n - p0
            cs = owners[t]
            if len(cs) == 1:
                full.append((h, m, lo, hi, MODE_FULL, 0))
            elif c != cs[-1]:
                prod.append((h, m, lo, hi, MODE_PRODUCER, slot_base + c))
            else:
                ns = len(cs) - 1
                assert cs == list(range(cs[0], c + 1)) and 1 <= ns <= MAX_NS, (t, cs)
                comb.append((h, m, lo, hi, MODE_COMBINER, (slot_base + cs[0]) | (ns << 16)))
        assert len(prod) <= 1 and len(comb) <= 1
        entries[c] += prod + full + comb

def plan_work(seq_len, causal, num_ctas, head_dim=128, cluster=1):

    m_blocks = ceildiv(seq_len, Q_STAGES * BLK_M * cluster)
    n_blocks = ceildiv(seq_len, BLK_N)
    num_ctas = num_ctas // cluster
    plan = PLAN
    kv_bytes = NUM_HEADS * 2 * seq_len * head_dim * 2
    if plan == "auto" and causal and kv_bytes > KV_L2_LIMIT:

        plan = "sksec"
    if causal:

        sec = NUM_HEADS
        if L2_KV_BUDGET and plan in ("sksec", "lpt", "grid", "greedy", "greedy_po"):
            per_head = 2 * seq_len * head_dim * 2
            sec = max(1, min(NUM_HEADS, L2_KV_BUDGET // per_head))
            sec = 1 << (sec.bit_length() - 1)
        tasks = [
            (h, m, min(n_blocks, (m + 1) * Q_STAGES * cluster))
            for h0 in range(0, NUM_HEADS, sec)
            for m in reversed(range(m_blocks))
            for h in range(h0, min(NUM_HEADS, h0 + sec))
        ]
        nds = [max(0, n - m * Q_STAGES * cluster) for (h, m, n) in tasks]
    else:
        tasks = [(h, m, n_blocks) for h in range(NUM_HEADS) for m in range(m_blocks)]
        nds = None
    G = num_ctas
    if len(tasks) <= G or plan == "grid":

        return [[(h, m, 0, n, MODE_FULL, 0)] for (h, m, n) in tasks], len(tasks)
    if plan == "sksec":

        sec_heads = NUM_HEADS
        if L2_KV_BUDGET:
            per_head = 2 * seq_len * head_dim * 2
            sec_heads = max(1, min(NUM_HEADS, L2_KV_BUDGET // per_head))
            sec_heads = 1 << (sec_heads.bit_length() - 1)
        per_sec = len(tasks) // ceildiv(NUM_HEADS, sec_heads)
        entries = [[] for _ in range(G)]
        for si, t0 in enumerate(range(0, len(tasks), per_sec)):
            rest = list(range(t0, min(len(tasks), t0 + per_sec)))
            sk = _balanced_stream_k(tasks, rest, G, nds)
            _append_sk_entries(entries, sk, tasks, G, slot_base=si * G)
        return entries, G
    if plan in ("greedy", "greedy_po"):
        base = sum(n + ENTRY_COST for (h, m, n) in tasks) / G
        best = None
        for i in range(48):
            seq, mx, nslot = _greedy_split(tasks, G, base * (1.0 + 0.004 * i))
            if best is None or mx < best[0] - 1e-9:
                best = (mx, seq)
        seq = best[1]
        if plan == "greedy_po":

            seq = [
                [e for e in lst if e[4] == MODE_PRODUCER]
                + [e for e in lst if e[4] == MODE_FULL]
                + [e for e in lst if e[4] == MODE_COMBINER]
                for lst in seq
            ]
        return seq, G
    if plan == "lpt":

        import heapq
        heap = [(0.0, c) for c in range(G)]
        entries = [[] for _ in range(G)]
        for (h, m, n) in tasks:
            load, c = heapq.heappop(heap)
            entries[c].append((h, m, 0, n, MODE_FULL, 0))
            heapq.heappush(heap, (load + n + ENTRY_COST, c))
        return entries, G
    if plan == "dp":
        entries = [[] for _ in range(G)]
        for i, (h, m, n) in enumerate(tasks):
            entries[i % G].append((h, m, 0, n, MODE_FULL, 0))
        return entries, G
    dp_waves = 0 if causal else max(0, len(tasks) // G - 1)
    dp = [[] for _ in range(G)]
    for w in range(dp_waves):
        for c in range(G):
            dp[c].append((w * G + c, 0, tasks[w * G + c][2]))
    rest = list(range(dp_waves * G, len(tasks)))
    sk = _balanced_stream_k(tasks, rest, G, nds)
    owners = {}
    for c in range(G):
        for (t, p0, p1) in sk[c]:
            owners.setdefault(t, []).append(c)
    entries = [[] for _ in range(G)]
    for c in range(G):
        for (t, p0, p1) in dp[c]:
            h, m, n = tasks[t]
            entries[c].append((h, m, 0, n, MODE_FULL, 0))
        prod, full, comb = [], [], []
        for (t, p0, p1) in sk[c]:
            h, m, n = tasks[t]
            lo, hi = n - p1, n - p0
            cs = owners[t]
            if len(cs) == 1:
                full.append((h, m, lo, hi, MODE_FULL, 0))
            elif c != cs[-1]:
                prod.append((h, m, lo, hi, MODE_PRODUCER, c))
            else:
                ns = len(cs) - 1
                assert cs == list(range(cs[0], c + 1)) and 1 <= ns <= MAX_NS, (t, cs)
                comb.append((h, m, lo, hi, MODE_COMBINER, cs[0] | (ns << 16)))
        assert len(prod) <= 1 and len(comb) <= 1
        entries[c] += prod + full + comb
    return entries, G

def _pack_plan(entries, device):
    flat, offs = [], [0]
    for lst in entries:
        for (h, m, lo, hi, mode, slot) in lst:
            flat += [h | (m << 8), lo | (hi << 16), mode, slot]
        offs.append(len(flat) // 4)
    if not flat:
        flat = [0, 0, 0, 0]
    sched = torch.tensor(flat, dtype=torch.int32).to(device)
    offs = torch.tensor(offs, dtype=torch.int32).to(device)
    return sched, offs

def setup(data, causal):
    q, k, v, out = data["q"], data["k"], data["v"], data["output"]
    b, h, s, d = q.shape
    assert b == 1 and h == NUM_HEADS and d in (64, 128)
    for t in (q, k, v, out):
        assert t.is_contiguous() and t.dtype == torch.bfloat16 and t.shape == q.shape
    causal = bool(causal)
    cfg = _kernel_cfg(d, causal, s)
    ex = get_executable(d, causal, cfg)
    cl = cfg[3]
    if cfg[4]:

        k_map, v_map = _bhsd_map(k, s, d, BLK_N // 2), _bhsd_map(v, s, d, BLK_N, box_halves=1)
    else:
        k_map, v_map = _kv_map(k, s, d, cl), _kv_map(v, s, d, cl)
    maps = (
        _bhsd_map(q, s, d, BLK_M),
        k_map,
        v_map,
        _bhsd_map(out, s, d, 32 if cfg[1] == "warp" else BLK_M),
        _bhsd_map(out, s, d, BLK_M),
    )
    num_ctas = _FORCE_CTAS or _num_sms(q.device)
    entries, num_lists = plan_work(s, causal, num_ctas, d, cluster=cl)
    num_ctas = num_lists * cl
    num_slots = 1
    for lst in entries:
        for (h_, m_, lo_, hi_, mode_, slot_) in lst:
            if mode_ == MODE_PRODUCER:
                num_slots = max(num_slots, slot_ + 1)
    num_slots *= cl
    sched, offs = _pack_plan(entries, q.device)
    ws_o = torch.empty(num_slots * 2 * d * BLK_M, dtype=torch.float32, device=q.device)
    ws_ml = torch.empty(num_slots * 2 * 2 * BLK_M, dtype=torch.float32, device=q.device)
    flags = torch.zeros(num_slots * 2, dtype=torch.int32, device=q.device)
    argv = tuple(m.ptr for m in maps) + (out.view(-1), sched, offs, ws_o, ws_ml, flags, s, num_ctas)

    def run():
        with tvm_ffi.use_torch_stream():
            ex(*argv)

    run._keep_alive = (q, k, v, out, maps, argv)
    return run


CONFIGS = [{"label": "full_suite"}]


def run_test(*, compare_baseline=False, **kwargs):
    """Run all correctness gates. Set compare_baseline=True to also time the baseline."""
    from tirx_kernels.dense_attention._dense_prefill import benchmark
    from tirx_kernels.dense_attention import rubin_dense_prefill as candidate

    rows = benchmark.run_suite(
        compare_baseline=compare_baseline,
        candidate_fn=benchmark.tirx_run,
        candidate_prepare_fn=lambda *args: benchmark.tirx_prepare(candidate, *args),
    )
    if not rows or not all(row["passed"] for row in rows):
        raise AssertionError("Workload correctness check failed")
    return rows
