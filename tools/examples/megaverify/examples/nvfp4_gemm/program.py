# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""NVFP4 GEMM (tirx_kernels/gemm/nvfp4_gemm.py) decomposed into tasks and links; see records/nvfp4_gemm/plan.md."""

import ml_dtypes
import numpy as np
import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import resolve_backend_config

from tirx_harness import megaverify as mk
from tirx_harness.megaverify.check.numerical import fp4_e2m1, scale_factor_atoms, ue4m3
from tirx_kernels.gemm.nvfp4_gemm import (
    _DEFAULTS,
    _EVICT_FIRST_L2_POLICY,
    _EVICT_NORMAL_L2_POLICY,
    _MMA_NVFP4_2SM,
    _TCGEN05_CP_2SM,
    _TMA_G2S_2D,
    _TMA_G2S_3D,
    _TMA_S2G_EVICT_FIRST,
    _TMEM_LD_X2,
    _TMEM_LD_X4,
    _TMEM_LD_X8,
    _W_EPILOGUE,
    _W_MMA,
    _W_TMA,
    TIRX_CONFIGS,
    _mapa_u64,
    _mul_f32x2_inplace,
)

R, W = mk.permission.R, mk.permission.W


def make_kernel(M, N, KDIM, *, backend_config=None):
    """Trace one registry shape with every original config value baked in."""
    if M % 128 != 0 or N % 256 != 0 or KDIM % 256 != 0:
        raise ValueError("M, N, K must be divisible by 128, 256, 256 respectively")
    if (M // 128) % 2 != 0:
        raise ValueError("M/128 must be divisible by the two-CTA cluster")
    if (KDIM // 16) % 4 != 0:
        raise ValueError("K/16 must be divisible by four")

    cfg = {**_DEFAULTS, **TIRX_CONFIGS.get((M, N, KDIM), {})}
    SM_COUNT = cfg["SM_COUNT"]
    CTA_GROUP = cfg["CTA_GROUP"]
    CLUSTER_M = cfg["CLUSTER_M"]
    CLUSTER_N = cfg["CLUSTER_N"]
    CTA_M = cfg["CTA_M"]
    CTA_N = cfg["CTA_N"]
    CTA_K = cfg["CTA_K"]
    MMA_K = cfg["MMA_K"]
    EPI_TILE = cfg["EPI_TILE"]
    WB_PIPE_DEPTH = cfg["WB_PIPE_DEPTH"]
    PIPE_DEPTH = cfg["PIPE_DEPTH"]
    TMEM_PIPE_DEPTH = cfg["TMEM_PIPE_DEPTH"]
    L2_GROUP_SIZE = cfg["L2_GROUP_SIZE"]
    NUM_WARPS = cfg["NUM_WARPS"]
    OVERLAP_EPI = cfg["OVERLAP_EPI"]

    CLUSTER_SIZE = CLUSTER_M * CLUSTER_N
    MMA_N = CTA_N * CTA_GROUP
    SFB_N = MMA_N
    MMA_K_BLOCKS = CTA_K // MMA_K
    SF_CTA_K = CTA_K // 16
    NUM_CLUSTERS = SM_COUNT // CLUSTER_SIZE
    D_SWIZZLE_MODE = txl.SwizzleMode.SWIZZLE_32B_ATOM if EPI_TILE == 16 else txl.SwizzleMode.SWIZZLE_64B_ATOM if EPI_TILE == 32 else txl.SwizzleMode.SWIZZLE_128B_ATOM
    A_BYTES = CTA_M * (CTA_K // 2) * CTA_GROUP
    B_BYTES = CTA_N * (CTA_K // 2) * CTA_GROUP
    SFA_BYTES = CTA_M * SF_CTA_K * CTA_GROUP
    SFB_BYTES = SFB_N * SF_CTA_K * CTA_GROUP
    K_TILES = KDIM // CTA_K
    CLUSTER_M_TILES = M // CTA_M // CLUSTER_M
    CLUSTER_N_TILES = N // MMA_N // CLUSTER_N
    TMEM_LD = _TMEM_LD_X2 if EPI_TILE == 16 else _TMEM_LD_X4 if EPI_TILE == 32 else _TMEM_LD_X8

    @txl.kernel()
    def nvfp4_gemm_kernel(
        A_tensor_map: txl.Ptr(txl.TensorMap),
        B_tensor_map: txl.Ptr(txl.TensorMap),
        SFA_tensor_map: txl.Ptr(txl.TensorMap),
        SFB_tensor_map: txl.Ptr(txl.TensorMap),
        D_tensor_map: txl.Ptr(txl.TensorMap),
        alpha: txl.Tensor((txl.int64(),), "float32"),
    ):
        # The cluster-local rank remains a low-level scope; K owns the global
        # persistent-CTA grid.
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=SM_COUNT,
                block=NUM_WARPS * 32,
                cluster=(CLUSTER_SIZE,),
                preferred_cluster=[CLUSTER_SIZE],
            ),
            backend_config=resolve_backend_config(backend_config),
        )

        cluster_rank = txl.cuda.cluster_cta_id("x")
        cta_idx = txl.cta_id()
        tid_in_cta = txl.thread_id()
        lane_id = txl.lane_id()
        warp_id = txl.warp_id()

        sp = txl.specialize()
        r_mma = sp.role("mma", warps=[_W_MMA])
        r_idle = sp.role("idle", warps=[_W_MMA + 1])
        r_tma = sp.role("tma", warps=[_W_TMA])
        r_scale = sp.role("scale", warps=[_W_TMA + 1])
        r_epi = sp.role("epilogue", warps=list(range(_W_EPILOGUE, NUM_WARPS)))

        with r_mma:
            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                for tmap in (
                    A_tensor_map,
                    B_tensor_map,
                    SFA_tensor_map,
                    SFB_tensor_map,
                    D_tensor_map,
                ):
                    txl.ptx.prefetch.tensormap(txl.address_of(tmap))

        cb_m = cluster_rank % CLUSTER_M
        cb_n = cluster_rank // CLUSTER_M
        pair_id = cluster_rank // CTA_GROUP
        id_in_pair = cluster_rank % CTA_GROUP
        pair_leader_rank = pair_id * CTA_GROUP
        tile_scheduler = txl.ClusterPersistentScheduler2D(
            "tile_scheduler",
            num_m_tiles=CLUSTER_M_TILES,
            num_n_tiles=CLUSTER_N_TILES,
            num_clusters=NUM_CLUSTERS,
            l2_group_size=L2_GROUP_SIZE,
        )
        tile_scheduler.init(cta_idx // CLUSTER_SIZE)
        m_idx = tile_scheduler.m_idx
        n_idx = tile_scheduler.n_idx
        cta_m = m_idx * CLUSTER_M + cb_m
        cta_n = n_idx * CLUSTER_N + cb_n
        a_m = cta_m * CTA_M
        d_m = cta_m * CTA_M
        b_n = cta_n * MMA_N + id_in_pair * CTA_N
        d_n = cta_n * MMA_N

        # One underlying in-tree pool.  K only gives A/B/output their swizzled
        # tensor views; all protocol allocations and explicit rebases use the
        # original pool directly.
        smem = txl.smem_pool()
        pool = smem.pool
        A_smem_packed = smem.alloc((PIPE_DEPTH, CTA_M, CTA_K // 2), "uint8", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        B_smem_packed = smem.alloc((PIPE_DEPTH, CTA_N, CTA_K // 2), "uint8", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        SFA_smem = smem.alloc((PIPE_DEPTH, CTA_M, SF_CTA_K), "uint8", align=1024)
        SFB_smem = smem.alloc((PIPE_DEPTH, SFB_N, SF_CTA_K), "uint8", align=1024)
        output_smem = smem.alloc((WB_PIPE_DEPTH, CTA_M, EPI_TILE), "bfloat16", swizzle=D_SWIZZLE_MODE)
        tmem_addr = pool.alloc([1], "uint32", align=4)
        mbar_leader = tid_in_cta == 32
        smem_pipe = txl.Pipeline(pool, PIPE_DEPTH, full="tma", empty="tcgen05", leader=mbar_leader)
        tile_full_bar = txl.TMABar(pool, PIPE_DEPTH, leader=mbar_leader)
        tile_full_bar.init(1)
        scale_full_bar = txl.TMABar(pool, PIPE_DEPTH, leader=mbar_leader)
        scale_full_bar.init(1)
        tmem_pipe = txl.Pipeline(
            pool,
            TMEM_PIPE_DEPTH,
            full="tcgen05",
            empty="mbar",
            init_empty=CTA_GROUP,
            leader=mbar_leader,
        )
        tmem_finished = txl.MBarrier(pool, 1, leader=mbar_leader)
        tmem_finished.init(1)
        smem.commit()
        with txl.if_(mbar_leader), txl.then_():
            txl.ptx.fence.mbarrier_init.release.cluster()

        A_smem = A_smem_packed.buf.view("float4_e2m1fn")
        B_smem = B_smem_packed.buf.view("float4_e2m1fn")
        sf_mma_k = 4
        SFB_n_chunks = SFB_N // 128
        # TMEM is addressed by physical columns, not represented as a TIR
        # buffer.  These offsets are the fixed map used by the tcgen05
        # allocation: D at [0, 448), SFA at 448, SFB at 464.
        tmem_col = 0
        sfa_tmem_col = 448
        sfb_tmem_col = 464
        sf_desc = txl.SmemDescriptor()
        desc_a = txl.SmemDescriptor()
        desc_b = txl.SmemDescriptor()
        sf_desc.init(txl.reinterpret(txl.uint64(0), ty="handle"), ldo=0, sdo=8, swizzle=0)
        desc_a.init(A_smem.ptr_to([0, 0, 0]), ldo=0, sdo=64, swizzle=3)
        desc_b.init(B_smem.ptr_to([0, 0, 0]), ldo=0, sdo=64, swizzle=3)
        with txl.if_(warp_id == 0), txl.then_():
            txl.ptx[f"tcgen05.alloc.cta_group::{CTA_GROUP}.sync.aligned.shared::cta.b32"](
                txl.address_of(tmem_addr[0]), txl.uint32(512)
            )
            txl.cuda.warp_sync()
        txl.ptx.barrier.cluster.arrive.release.aligned()
        txl.ptx.barrier.cluster.wait.acquire()
        with txl.if_(tid_in_cta < 32), txl.then_():
            txl.ptx[f"tcgen05.relinquish_alloc_permit.cta_group::{CTA_GROUP}.sync.aligned"]()

        pair_mask = txl.local_scalar("int32", init=txl.int32(0))
        txl.assign(pair_mask, pair_mask | (txl.int32(1) << pair_leader_rank))
        txl.assign(pair_mask, pair_mask | (txl.int32(1) << (pair_leader_rank + 1)))

        # The links on the source's barriers (records/nvfp4_gemm/plan.md). Both CTAs' TMAs complete on the leader's full barriers; the
        # MMA's commits multicast to both CTAs; the epilogues release the accumulator on the leader's copy, with
        # tcgen05 fences (the repair).
        launcher = mk.link()
        smem_free = mk.link(mk.contracts.Mbarrier, smem_pipe.empty, cta_group=CTA_GROUP, cta_mask=pair_mask)
        tile_full = mk.link(mk.contracts.Mbarrier, tile_full_bar, remote=pair_leader_rank)
        scale_full = mk.link(mk.contracts.Mbarrier, scale_full_bar, remote=pair_leader_rank)
        tmem_full = mk.link(
            mk.contracts.Mbarrier, tmem_pipe.full, cta_group=CTA_GROUP, cta_mask=pair_mask
        )
        tmem_empty = mk.link(
            mk.contracts.Mbarrier, tmem_pipe.empty, remote=pair_leader_rank
        )
        cta_pair = (pair_leader_rank, pair_leader_rank + CTA_GROUP)

        def ab_stage(stage, own=W, ctas=None):
            return (own(A_smem_packed[stage], ctas=ctas), own(B_smem_packed[stage], ctas=ctas))

        def sf_stage(stage, own=W):
            return (own(SFA_smem[stage], ctas=cta_pair), own(SFB_smem[stage], ctas=cta_pair))

        def sfb_written(stage):
            """The scale-B rows this CTA's multicast writes, in both CTAs."""
            if SFB_N == 128:
                return W(SFB_smem[stage, 0:txl.Select(id_in_pair == 0, SFB_N, 0), :], ctas=cta_pair)
            return W(SFB_smem[stage, cb_m * 128:(cb_m + 1) * 128, :], ctas=cta_pair)

        def accumulator(own=W, ctas=None):
            return own((tmem_addr, tmem_col, tmem_col + MMA_N), ctas=ctas)

        scale_columns = W((tmem_addr, sfa_tmem_col, sfb_tmem_col + 16 * SFB_n_chunks), ctas=cta_pair)

        # ---- numerical contracts (mk.check.numerical) ----
        def load_ref(item, taken, scalars):
            """The A and B boxes into their stages, byte for byte (packed e2m1)."""
            return {A_smem_packed: [np.asarray(taken[A_tensor_map][0])[None]],
                    B_smem_packed: [np.asarray(taken[B_tensor_map][0])[None]]}

        def scale_ref(item, taken, scalars):
            """The scale-factor atoms into their stages, byte for byte; scale B into both CTAs."""
            sfa = np.asarray(taken[SFA_tensor_map][0]).view(np.uint8).reshape(1, CTA_M, SF_CTA_K)
            sfb = np.asarray(taken[SFB_tensor_map][0]).view(np.uint8).reshape(-1, SF_CTA_K)
            return {SFA_smem: [sfa], SFB_smem: [np.broadcast_to(sfb, (CTA_GROUP, 1, *sfb.shape))]}

        def mma_ref(item, taken, scalars):
            """Each tile's accumulator: sum over K of A * scale A (per 16) times B * scale B (per 16), both CTAs' rows
            against the pair's B rows."""
            a, b, sfa, sfb = (taken.get(x, []) for x in (A_smem_packed, B_smem_packed, SFA_smem, SFB_smem))
            out = []
            for tile in range(len(taken.get(tmem_addr, [])) - 1):
                acc = np.zeros((CTA_GROUP, CTA_M, MMA_N))
                for i in range(tile * K_TILES, (tile + 1) * K_TILES):
                    b_scale = ue4m3(scale_factor_atoms(np.asarray(sfb[i])[0, 0], SFB_N))
                    b_values = fp4_e2m1(np.asarray(b[i])[:, 0]).reshape(MMA_N, CTA_K) * np.repeat(b_scale, 16, 1)
                    for cta in range(CTA_GROUP):
                        a_scale = ue4m3(scale_factor_atoms(np.asarray(sfa[i])[cta, 0], CTA_M))
                        acc[cta] += (fp4_e2m1(np.asarray(a[i])[cta, 0]) * np.repeat(a_scale, 16, 1)) @ b_values.T
                out.append(acc.astype(np.float32))
            return {tmem_addr: out + [None]}  # the scale columns, scratch

        def epilogue_ref(item, taken, scalars):
            """Each tile's accumulator times alpha (1 in the checker's inputs) to bf16, one EPI_TILE box at a time."""
            chunks = MMA_N // EPI_TILE
            acc = taken.get(tmem_addr, [])
            boxes = [np.asarray(acc[k // chunks])[:, k % chunks * EPI_TILE:(k % chunks + 1) * EPI_TILE]
                     .astype(ml_dtypes.bfloat16) for k in range(len(taken.get(D_tensor_map, [])))]
            return {**({D_tensor_map: boxes} if boxes else {}), output_smem: None}
        for stage in range(PIPE_DEPTH):
            mk.give(smem_free, stage, at=(stage, 1), completion="init",
                    owns=(*ab_stage(stage, ctas=cta_pair), *sf_stage(stage)))
        for slot in range(TMEM_PIPE_DEPTH):
            mk.give(tmem_empty, slot, at=(slot, 1), completion="init", owns=accumulator(ctas=cta_pair))
        tma_cur = txl.PipelineState(PIPE_DEPTH, 1)
        mma_smem = txl.PipelineState(PIPE_DEPTH, 0)
        mma_tmem = txl.PipelineState(TMEM_PIPE_DEPTH, 1)
        accum = txl.local_scalar("int32", init=0)
        epi_cur = txl.PipelineState(TMEM_PIPE_DEPTH, 0)
        epi_wb_state = txl.PipelineState(WB_PIPE_DEPTH, 1)
        alpha_local = txl.local_scalar("float32")
        txl.ptx.ld.global_.nc.f32(alpha_local, alpha.ptr_to([0]))

        # These five role blocks are intentionally adjacent: K folds their
        # guards into the original if/elif dispatch chain.
        with r_tma:

            def issue_tma_load(k_tile):
                stage = tma_cur.stage
                k = k_tile * CTA_K // 2
                mk.take(smem_free, stage, at=(tma_cur.stage, tma_cur.phase), owns=ab_stage(stage))
                # The TMA source boxes: the copies read them after the issue, so they stay with this task.
                mk.take(launcher, tile_scheduler.tile_count * K_TILES + k_tile,
                        owns=(R((A_tensor_map, (k, k + CTA_K // 2), (a_m, a_m + CTA_M))),
                              R((B_tensor_map, (k, k + CTA_K // 2), (b_n, b_n + CTA_N)))))
                single_cta_mask = txl.int32(1) << id_in_pair
                mapped_tile_bar = _mapa_u64(tile_full_bar.ptr_to([stage]), 0)
                txl.ptx[_TMA_G2S_2D](
                    A_smem_packed[stage].ptr_to(0, 0),
                    txl.address_of(A_tensor_map),
                    txl.cast(k, "int32"),
                    txl.cast(a_m, "int32"),
                    txl.cuda.cvta_generic_to_shared(txl.reinterpret(mapped_tile_bar, ty="handle")),
                    txl.cast(single_cta_mask, "uint16"),
                    txl.uint64(_EVICT_NORMAL_L2_POLICY),
                )
                txl.ptx[_TMA_G2S_2D](
                    B_smem_packed[stage].ptr_to(0, 0),
                    txl.address_of(B_tensor_map),
                    txl.cast(k, "int32"),
                    txl.cast(b_n, "int32"),
                    txl.cuda.cvta_generic_to_shared(txl.reinterpret(mapped_tile_bar, ty="handle")),
                    txl.cast(single_cta_mask, "uint16"),
                    txl.uint64(_EVICT_NORMAL_L2_POLICY),
                )
                # The leader arms both CTAs' bytes; each CTA's copies complete on the leader's barrier.
                with txl.if_(id_in_pair == 0):
                    with txl.then_():
                        mk.give(tile_full, stage, at=(stage,), owns=ab_stage(stage), completion="target",
                                tx=A_BYTES + B_BYTES)
                    with txl.else_():
                        mk.give(tile_full, stage, at=(stage,), owns=ab_stage(stage), completion="target")

            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                with txl.while_(tile_scheduler.valid()):
                    with txl.serial(K_TILES) as k_tile:
                        with mk.task("load", (tile_scheduler.tile_count, k_tile), ref=load_ref):
                            issue_tma_load(k_tile)
                        tma_cur.advance()
                    tile_scheduler.next_tile()

        with r_scale:

            def issue_scale_tma_load(k_tile):
                stage = tma_cur.stage
                sf_k = k_tile * SF_CTA_K
                sf_m = (a_m // 128) * 128
                sf_n = (d_n // 128) * 128
                written = (W(SFA_smem[stage]), sfb_written(stage))
                mk.take(smem_free, stage, at=(tma_cur.stage, tma_cur.phase), owns=written)
                if SFB_N == 128:
                    sfb_rows = (sf_n // 128, sf_n // 128 + txl.Select(id_in_pair == 0, 1, 0))
                else:
                    sfb_rows = (sf_n // 128 + cb_m, sf_n // 128 + cb_m + 1)
                mk.take(launcher, tile_scheduler.tile_count * K_TILES + k_tile,
                        owns=(R((SFA_tensor_map, (0, 256), (sf_k // 4, sf_k // 4 + 4),
                                 (sf_m // 128, sf_m // 128 + 1))),
                              R((SFB_tensor_map, (0, 256), (sf_k // 4, sf_k // 4 + 4), sfb_rows))))
                single_cta_mask = txl.int32(1) << id_in_pair
                mapped_sfa_bar = _mapa_u64(scale_full_bar.ptr_to([stage]), 0)
                txl.ptx[_TMA_G2S_3D](
                    SFA_smem.ptr_to([stage, 0, 0]),
                    txl.address_of(SFA_tensor_map),
                    txl.int32(0),
                    txl.cast(sf_k // 4, "int32"),
                    txl.cast(sf_m // 128, "int32"),
                    txl.cuda.cvta_generic_to_shared(txl.reinterpret(mapped_sfa_bar, ty="handle")),
                    txl.cast(single_cta_mask, "uint16"),
                    txl.uint64(_EVICT_NORMAL_L2_POLICY),
                )
                mapped_sfb_bar = _mapa_u64(scale_full_bar.ptr_to([stage]), 0)
                if SFB_N == 128:
                    with txl.if_(id_in_pair == 0), txl.then_():
                        txl.ptx[_TMA_G2S_3D](
                            SFB_smem.ptr_to([stage, 0, 0]),
                            txl.address_of(SFB_tensor_map),
                            txl.int32(0),
                            txl.cast(sf_k // 4, "int32"),
                            txl.cast(sf_n // 128, "int32"),
                            txl.cuda.cvta_generic_to_shared(
                                txl.reinterpret(mapped_sfb_bar, ty="handle")
                            ),
                            txl.cast(pair_mask, "uint16"),
                            txl.uint64(_EVICT_NORMAL_L2_POLICY),
                        )
                else:
                    txl.ptx[_TMA_G2S_3D](
                        SFB_smem.ptr_to([stage, cb_m * 128, 0]),
                        txl.address_of(SFB_tensor_map),
                        txl.int32(0),
                        txl.cast(sf_k // 4, "int32"),
                        txl.cast(sf_n // 128 + cb_m, "int32"),
                        txl.cuda.cvta_generic_to_shared(
                            txl.reinterpret(mapped_sfb_bar, ty="handle")
                        ),
                        txl.cast(pair_mask, "uint16"),
                        txl.uint64(_EVICT_NORMAL_L2_POLICY),
                    )
                with txl.if_(id_in_pair == 0):
                    with txl.then_():
                        mk.give(scale_full, stage, at=(stage,), owns=written, completion="target",
                                tx=SFA_BYTES + SFB_BYTES)
                    with txl.else_():
                        mk.give(scale_full, stage, at=(stage,), owns=written, completion="target")

            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                with txl.while_(tile_scheduler.valid()):
                    with txl.serial(K_TILES) as k_tile:
                        with mk.task("scale", (tile_scheduler.tile_count, k_tile), ref=scale_ref):
                            issue_scale_tma_load(k_tile)
                        tma_cur.advance()
                    tile_scheduler.next_tile()

        with r_mma:
            with txl.if_(id_in_pair == 0), txl.then_():

                def execute_mma():
                    stage = mma_smem.stage
                    mk.take(scale_full, stage, at=(mma_smem.stage, mma_smem.phase), owns=sf_stage(stage, R))
                    mk.take(tile_full, stage, at=(mma_smem.stage, mma_smem.phase), owns=ab_stage(stage, R, cta_pair))
                    for flat in range(CTA_M // 32):
                        sfa_row = flat % 4 * 32
                        sfa_shared_addr = txl.local_scalar(
                            "uint32",
                            init=txl.cuda.cvta_generic_to_shared(
                                txl.ptr_byte_offset(
                                    SFA_smem.ptr_to([0, 0, 0]),
                                    (stage * CTA_M + sfa_row) * SF_CTA_K,
                                    ty=txl.Ptr("uint8", (SFA_smem.ptr_to([0, 0, 0])).ty.scope),
                                )
                            ),
                        )
                        sfa_cp_desc = txl.local_scalar(
                            "uint64",
                            init=txl.bitwise_or(
                                txl.bitwise_and(sf_desc.desc, txl.bitwise_not(txl.uint64(0x3FFF))),
                                txl.cast(
                                    txl.bitwise_and(
                                        txl.shift_right(sfa_shared_addr, txl.uint32(4)),
                                        txl.uint32(0x3FFF),
                                    ),
                                    "uint64",
                                ),
                            ),
                        )
                        txl.ptx[_TCGEN05_CP_2SM](
                            txl.cast(sfa_tmem_col + flat % 4 * 4, "uint32"), sfa_cp_desc
                        )
                    for flat in range(SFB_N // 32):
                        sfb_row = flat % 4 * 32 + flat // 4 * 128
                        sfb_shared_addr = txl.local_scalar(
                            "uint32",
                            init=txl.cuda.cvta_generic_to_shared(
                                txl.ptr_byte_offset(
                                    SFB_smem.ptr_to([0, 0, 0]),
                                    (stage * SFB_N + sfb_row) * SF_CTA_K,
                                    ty=txl.Ptr("uint8", (SFB_smem.ptr_to([0, 0, 0])).ty.scope),
                                )
                            ),
                        )
                        sfb_cp_desc = txl.local_scalar(
                            "uint64",
                            init=txl.bitwise_or(
                                txl.bitwise_and(sf_desc.desc, txl.bitwise_not(txl.uint64(0x3FFF))),
                                txl.cast(
                                    txl.bitwise_and(
                                        txl.shift_right(sfb_shared_addr, txl.uint32(4)),
                                        txl.uint32(0x3FFF),
                                    ),
                                    "uint64",
                                ),
                            ),
                        )
                        txl.ptx[_TCGEN05_CP_2SM](
                            txl.cast(
                                sfb_tmem_col + flat % 4 * SFB_n_chunks * 4 + flat // 4 * 4, "uint32"
                            ),
                            sfb_cp_desc,
                        )
                    desc_i = txl.local_scalar("uint32")
                    txl.cuda.tcgen05.encode_instr_descriptor_block_scaled(
                        txl.address_of(desc_i),
                        d_dtype="float32",
                        a_dtype="float4_e2m1fn",
                        b_dtype="float4_e2m1fn",
                        sfa_dtype="float8_e4m3fn",
                        sfb_dtype="float8_e4m3fn",
                        M=CTA_M * CTA_GROUP,
                        N=MMA_N,
                        K=MMA_K,
                        trans_a=False,
                        trans_b=False,
                        n_cta_groups=CTA_GROUP,
                    )
                    for ki in range(MMA_K_BLOCKS):
                        desc_a_ki = desc_a.add_16B_offset(
                            (stage * CTA_M * CTA_K + ki * MMA_K) // 32
                        )
                        desc_b_ki = desc_b.add_16B_offset(
                            (stage * CTA_N * CTA_K + ki * MMA_K) // 32
                        )
                        sf_linear = ki * sf_mma_k
                        txl.ptx[_MMA_NVFP4_2SM](
                            txl.cast(tmem_col, "uint32"),
                            desc_a_ki,
                            desc_b_ki,
                            desc_i,
                            txl.cuda.get_tmem_addr(
                                txl.uint32(sfa_tmem_col),
                                sf_linear % 512 // 16,
                                sf_linear % 16 // sf_mma_k * sf_mma_k + sf_linear // 512,
                            ),
                            txl.cuda.get_tmem_addr(
                                txl.uint32(sfb_tmem_col),
                                sf_linear % 512 // 16,
                                sf_linear % 16 // sf_mma_k * sf_mma_k * SFB_n_chunks
                                + sf_linear // 512,
                            ),
                            txl.bool(True) if ki else txl.cast(accum, "bool"),
                        )
                    txl.assign(accum, 1)
                    mk.give(smem_free, stage, at=(stage,), owns=(*ab_stage(stage, ctas=cta_pair), *sf_stage(stage)),
                            completion="tcgen05")

                with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                    # The scale columns are rewritten every K tile by this thread alone: one task for the CTA.
                    with mk.task("mma", 0, ref=mma_ref):
                        mk.take(launcher, 0, owns=scale_columns)
                    with txl.while_(tile_scheduler.valid()):
                        with mk.task("mma", 0, ref=mma_ref):
                            mk.take(tmem_empty, mma_tmem.stage, at=(mma_tmem.stage, mma_tmem.phase),
                                    owns=accumulator(ctas=cta_pair))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            txl.assign(accum, 0)
                            with txl.serial(K_TILES):
                                execute_mma()
                                mma_smem.advance()
                            mk.give(tmem_full, mma_tmem.stage, at=(mma_tmem.stage,), owns=accumulator(ctas=cta_pair),
                                    completion="tcgen05")
                        mma_tmem.advance()
                        tile_scheduler.next_tile()
                    with mk.task("mma", 0, ref=mma_ref):
                        mk.give(launcher, 0, owns=scale_columns)

        with r_idle:
            pass

        with r_epi:
            tid_in_wg = txl.tid_in_role()

            def regs_to_smem(reg_bf16_words, chunk_index, fragment_cols):
                for cj in range(EPI_TILE // 16):
                    for mm in range(2):
                        row = warp_id % 4 * 32 + lane_id % 16 + mm * 16
                        col = lane_id // 16 * 8 + cj * 16
                        word_base = (
                            mm * (fragment_cols // 4) + chunk_index * (EPI_TILE // 4) + cj * 4
                        )
                        txl.ptx.stmatrix.sync.aligned.m8n8.x4.shared.b16(
                            output_smem[epi_wb_state.stage].ptr_to(row, col),
                            reg_bf16_words[word_base],
                            reg_bf16_words[word_base + 1],
                            reg_bf16_words[word_base + 2],
                            reg_bf16_words[word_base + 3],
                        )

            def release_accumulator():
                """The repair (records/nvfp4_gemm/plan.md): the first thread returns the accumulator after the warpgroup barrier that
                follows every thread's loads; each thread fences its own loads before that barrier, and the first
                thread fences around the barrier before it arrives (PTX 9.7.17.6.4.4, the composed example)."""
                with txl.if_(tid_in_wg == 0), txl.then_():
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(tmem_empty, epi_cur.stage, at=(epi_cur.stage,), owns=accumulator())

            def store_epi_chunk(reg_bf16_words, chunk_index, linear_n, fragment_cols, release=False):
                txl.ptx.cp.async_.bulk.wait_group.read(WB_PIPE_DEPTH - 1)
                if release:
                    txl.ptx.tcgen05.fence__before_thread_sync()
                txl.cuda.warpgroup_sync(1)
                if release:
                    release_accumulator()
                regs_to_smem(reg_bf16_words, chunk_index, fragment_cols)
                txl.cuda.warpgroup_sync(1)
                d_n_out = d_n + linear_n
                with txl.if_(tid_in_wg == 0), txl.then_():
                    mk.take(launcher, d_m // CTA_M * (N // EPI_TILE) + d_n_out // EPI_TILE,
                            owns=W((D_tensor_map, (d_n_out, d_n_out + EPI_TILE), (d_m, d_m + CTA_M))))
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.ptx[_TMA_S2G_EVICT_FIRST](
                        txl.address_of(D_tensor_map),
                        txl.cast(d_n_out, "int32"),
                        txl.cast(d_m, "int32"),
                        output_smem[epi_wb_state.stage].ptr_to(0, 0),
                        txl.uint64(_EVICT_FIRST_L2_POLICY),
                    )
                    txl.ptx.cp.async_.bulk.commit_group()
                epi_wb_state.advance()

            def epilogue():
                mk.take(tmem_full, epi_cur.stage, at=(epi_cur.stage, epi_cur.phase), owns=accumulator(R))
                txl.ptx.tcgen05.fence__after_thread_sync()
                if OVERLAP_EPI:
                    reg_f32 = txl.alloc_local((EPI_TILE,), "float32")
                    reg_bf16_words = txl.alloc_local((EPI_TILE // 2,), "uint32", align=16)
                    for no in range(MMA_N // EPI_TILE):
                        linear_n = no * EPI_TILE
                        for slab in range(2):
                            reg_base = slab * (EPI_TILE // 2)
                            txl.ptx[TMEM_LD](
                                *[reg_f32[reg_base + j] for j in range(EPI_TILE // 2)],
                                txl.cuda.get_tmem_addr(txl.uint32(tmem_col), slab * 16, linear_n),
                            )
                        if no == MMA_N // EPI_TILE - 1:
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                        for pair in range(EPI_TILE // 2):
                            _mul_f32x2_inplace(reg_f32, pair * 2, alpha_local)
                        for pair in range(EPI_TILE // 2):
                            txl.ptx.cvt.rn.bf16x2.f32(
                                reg_bf16_words[pair], reg_f32[pair * 2 + 1], reg_f32[pair * 2]
                            )
                        store_epi_chunk(reg_bf16_words, 0, linear_n, EPI_TILE,
                                        release=no == MMA_N // EPI_TILE - 1)
                else:
                    reg_all_f32 = txl.alloc_local((MMA_N,), "float32")
                    reg_all_pairs = reg_all_f32.view("uint64")
                    reg_all_bf16_words = txl.alloc_local((MMA_N // 2,), "uint32", align=16)
                    for no in range(MMA_N // EPI_TILE):
                        linear_n = no * EPI_TILE
                        for slab in range(2):
                            reg_base = no * (EPI_TILE // 2) + slab * (MMA_N // 2)
                            txl.ptx[TMEM_LD](
                                *[reg_all_f32[reg_base + j] for j in range(EPI_TILE // 2)],
                                txl.cuda.get_tmem_addr(txl.uint32(tmem_col), slab * 16, linear_n),
                            )
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    for pair in range(MMA_N // 2):
                        txl.ptx.mul.rz.ftz.f32x2(
                            reg_all_pairs[pair],
                            txl.cuda.make_float2(reg_all_f32[pair * 2], reg_all_f32[pair * 2 + 1]),
                            txl.cuda.make_float2(alpha_local, alpha_local),
                        )
                    for pair in range(MMA_N // 2):
                        txl.ptx.cvt.rn.bf16x2.f32(
                            reg_all_bf16_words[pair],
                            reg_all_f32[pair * 2 + 1],
                            reg_all_f32[pair * 2],
                        )
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    txl.cuda.warpgroup_sync(1)
                    release_accumulator()
                    for no in range(MMA_N // EPI_TILE):
                        store_epi_chunk(reg_all_bf16_words, no, no * EPI_TILE, MMA_N)

            # The output ring is reused through this role's own bulk waits and barriers: one task for the CTA.
            with mk.task("epilogue", 0, ref=epilogue_ref):
                mk.take(launcher, 0, owns=W(output_smem))
            with txl.while_(tile_scheduler.valid()):
                with mk.task("epilogue", 0, ref=epilogue_ref):
                    epilogue()
                epi_cur.advance()
                tile_scheduler.next_tile()
            with mk.task("epilogue", 0, ref=epilogue_ref):
                with txl.if_(tid_in_wg == 0), txl.then_():
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                txl.cuda.warpgroup_sync(1)
                # The stores' reads of the ring are complete; their global writes are not (they stay held).
                mk.give(launcher, 0, owns=W(output_smem))

        with txl.if_(warp_id == _W_EPILOGUE), txl.then_():
            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                rem = txl.local_scalar("uint64")
                txl.ptx.mapa.shared__cluster.u64(
                    rem, tmem_finished.ptr_to([0]), txl.uint32(pair_leader_rank + 1 - id_in_pair)
                )
                txl.ptx.mbarrier.arrive.b64(rem, txl.uint32(1), pred=txl.bool(True))
            txl.cuda.mbarrier_wait_acquire_cluster(tmem_finished.ptr_to([0]), 0)
            tmem_dealloc_addr = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tmem_dealloc_addr, tmem_addr.ptr_to([0]))
            txl.ptx[f"tcgen05.dealloc.cta_group::{CTA_GROUP}.sync.aligned.b32"](
                tmem_dealloc_addr, txl.uint32(512)
            )

    return nvfp4_gemm_kernel


def get_kernel(M, N, K, *, backend_config=None):
    return make_kernel(M, N, K, backend_config=backend_config).func
