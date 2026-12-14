# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

from __future__ import annotations

from dataclasses import dataclass

import ml_dtypes
import numpy as np
import torch
import tvm_ffi

import tirx_kernels.tirx_lite as txl
from tirx_harness import megaverify as mk
import tvm_tirx
from tirx_kernels.tirx_lite.scheduler import query_cancel_first_ctaid_x
from tirx_kernels.runner import bench, resolve_backend_config

R, W = mk.permission.R, mk.permission.W


def _run_scheduler(clc, cbx, clc_full, clc_free):
    """``ClusterLaunchControlScheduler.run_scheduler`` with its handoffs declared, then CTA 0 takes the readers'
    release of the last response: no other CTA's arrival on CTA 0's ``sched_fin.empty`` may follow CTA 0's exit
    (records/gemm/plan.md)."""
    both = W(clc.clc_handle[:], ctas=(0, 2))
    with txl.if_(txl.cuda.elect_sync()), txl.then_():
        sa = txl.PipelineState(1, 0)
        sf = txl.PipelineState(1, 1)
        item = txl.local_scalar("int32", init=0)
        txl.assign(clc._s_done, txl.int32(0))
        with txl.while_(clc._s_done == txl.int32(0)):
            with mk.task("schedule", (item, cbx)):
                with txl.if_(cbx == 0):
                    with txl.then_():
                        mk.take(clc_free, item - 1, at=(0, sf.phase), owns=both)
                        sf.advance()
                        txl.ptx[
                            "clusterlaunchcontrol.try_cancel.async.shared::cta"
                            ".mbarrier::complete_tx::bytes.multicast::cluster::all.b128"
                        ](txl.address_of(clc.clc_handle[0]), txl.address_of(clc.sched_arr.full.buf[0]))
                        # The response lands in both CTAs, each completing its own sched_arr copy.
                        mk.give(clc_full, item, at=(0,), completion="target", tx=16, owns=both)
                    with txl.else_():
                        mk.give(clc_full, item, at=(0,), completion="target", tx=16, owns=())
            # The scheduler also reads the response it requested: a Tile of its own (records/gemm/plan.md).
            with mk.task("schedule_read", (item, cbx)):
                mk.take(clc_full, item, at=(0, sa.phase), owns=R(clc.clc_handle[:]))
                sa.advance()
                query_cancel_first_ctaid_x(clc._s_nxt, txl.address_of(clc.clc_handle[0]))
                mk.give(clc_free, item, at=(0,), owns=R(clc.clc_handle[:]))
            with txl.if_(clc._s_nxt == txl.uint32(0xFFFFFFFF)), txl.then_():
                txl.assign(clc._s_done, txl.int32(1))
            txl.assign(item, item + 1)
        with txl.if_(cbx == 0), txl.then_(), mk.task("schedule_end", cbx):
            mk.take(clc_free, item - 1, at=(0, sf.phase), owns=both)


def prepare_data(dtype, M, N, K):
    # Pin the ordinal: a bare "cuda" is resolved at each allocation against the
    # then-current device, so every tensor here must name the same one.
    torch_dev = torch.device("cuda", torch.cuda.current_device())
    if dtype == "fp16":
        dtype = torch.float16
    elif dtype == "bf16":
        dtype = torch.bfloat16
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    A = torch.randn(M, K).to(dtype).to(torch_dev)
    B = torch.randn(N, K).to(dtype).to(torch_dev)
    C = torch.zeros((M, N), dtype=dtype).to(torch_dev)
    return (A, B, C)


_DTYPE_MAP = {"fp16": tvm_ffi.dtype("float16"), "bf16": tvm_ffi.dtype("bfloat16")}

_TMA_G2S_2SM = (
    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2"
)
_TMA_G2S_3D_2SM = (
    "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2"
)
_TMA_S2G_EVICT_FIRST = "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint"
_MMA_F16_2SM = "tcgen05.mma.cta_group::2.kind::f16"
_MMA_KEEP_ALL_LANES = (0, 0, 0, 0, 0, 0, 0, 0)
_TMEM_LD_16 = "tcgen05.ld.sync.aligned.32x32b.x16.b32"
_TMEM_LD_32 = "tcgen05.ld.sync.aligned.32x32b.x32.b32"
_TMEM_LD_64 = "tcgen05.ld.sync.aligned.32x32b.x64.b32"
_EVICT_FIRST_L2_POLICY = 0x12F0000000000000


_NUMPY_DTYPE = {"float16": np.float16, "bfloat16": ml_dtypes.bfloat16}


def _swizzle_for_row_bytes(row_bytes):
    """Pick the MMA-shared swizzle atom matching the tile row width (the 128/64/32B
    swizzle is selected from the row byte width)."""
    if row_bytes % 128 == 0:
        return txl.SwizzleMode.SWIZZLE_128B_ATOM
    if row_bytes % 64 == 0:
        return txl.SwizzleMode.SWIZZLE_64B_ATOM
    return txl.SwizzleMode.SWIZZLE_32B_ATOM


# Per-shape tuning knobs (CTA_M=256 always): cta_n/cta_k MMA tile, l2_group_size (L2
# supergroup), overlap_epilogue, pipe_depth (A/B smem), wb_pipe_depth (epilogue).
GEMM_CONFIGS = {
    1024: {
        "cta_n": 64,
        "cta_k": 128,
        "l2_group_size": 4,
        "overlap_epilogue": True,
        "pipe_depth": 5,
        "wb_pipe_depth": 2,
    },
    2048: {
        "cta_n": 256,
        "cta_k": 64,
        "l2_group_size": 8,
        "overlap_epilogue": True,
        "pipe_depth": 5,
        "wb_pipe_depth": 4,
    },
    4096: {
        "cta_n": 256,
        "cta_k": 64,
        "l2_group_size": 4,
        "overlap_epilogue": False,
        "pipe_depth": 4,
        "wb_pipe_depth": 8,
    },
    8192: {
        "cta_n": 256,
        "cta_k": 64,
        "l2_group_size": 8,
        "overlap_epilogue": False,
        "pipe_depth": 4,
        "wb_pipe_depth": 8,
    },
    16384: {
        "cta_n": 256,
        "cta_k": 64,
        "l2_group_size": 8,
        "overlap_epilogue": False,
        "pipe_depth": 4,
        "wb_pipe_depth": 8,
    },
}
# Default config for shapes not in the table above.
_DEFAULT_CONFIG = {
    "cta_n": 256,
    "cta_k": 64,
    "l2_group_size": 8,
    "overlap_epilogue": False,
    "pipe_depth": 4,
    "wb_pipe_depth": 8,
}


# Thor has fewer SMs and a different cache hierarchy than the datacenter parts.
# Keep its tile ordering and pipeline choices separate so tuning it does not
# change the established SM100/SM103/SM107 code paths.
_THOR_GEMM_CONFIGS = {
    4096: {
        "cta_n": 256,
        "cta_k": 64,
        "l2_group_size": 4,
        "overlap_epilogue": True,
        "pipe_depth": 4,
        "wb_pipe_depth": 8,
    },
    8192: {
        "cta_n": 256,
        "cta_k": 64,
        "l2_group_size": 4,
        "overlap_epilogue": True,
        "pipe_depth": 4,
        "wb_pipe_depth": 8,
    },
    16384: {
        "cta_n": 256,
        "cta_k": 64,
        "l2_group_size": 2,
        "overlap_epilogue": True,
        "pipe_depth": 4,
        "wb_pipe_depth": 8,
    },
}


# Thor knobs measured per (M, N, K) rather than per N. The square rows overlap
# _THOR_GEMM_CONFIGS and win where they disagree; the rectangular rows have no
# equivalent in the N-keyed table, which cannot distinguish them at all.
# fmt: off
_THOR_SHAPE_CONFIGS = {
    (1024, 1024, 1024): {"cta_k": 64, "cta_n": 256, "l2_group_size": 4, "overlap_epilogue": True, "pipe_depth": 5, "wb_pipe_depth": 8},
    (1024, 8192, 2048): {"cta_k": 64, "cta_n": 256, "l2_group_size": 6, "overlap_epilogue": True, "pipe_depth": 5, "wb_pipe_depth": 8},
    (2048, 2048, 2048): {"cta_k": 64, "cta_n": 256, "l2_group_size": 1, "overlap_epilogue": True, "pipe_depth": 5, "wb_pipe_depth": 8},
    (2048, 4096, 11008): {"cta_k": 128, "cta_n": 128, "l2_group_size": 4, "overlap_epilogue": True, "pipe_depth": 4, "wb_pipe_depth": 4},
    (2048, 8192, 1024): {"cta_k": 64, "cta_n": 256, "l2_group_size": 1, "overlap_epilogue": True, "pipe_depth": 4, "wb_pipe_depth": 8},
    (2048, 11008, 4096): {"cta_k": 64, "cta_n": 256, "l2_group_size": 8, "overlap_epilogue": False, "pipe_depth": 4, "wb_pipe_depth": 8},
    (4096, 2048, 8192): {"cta_k": 128, "cta_n": 256, "l2_group_size": 4, "overlap_epilogue": True, "pipe_depth": 3, "wb_pipe_depth": 8},
    (4096, 4096, 4096): {"cta_k": 64, "cta_n": 256, "l2_group_size": 4, "overlap_epilogue": False, "pipe_depth": 4, "wb_pipe_depth": 8},
    (4096, 4096, 11008): {"cta_k": 128, "cta_n": 128, "l2_group_size": 3, "overlap_epilogue": True, "pipe_depth": 4, "wb_pipe_depth": 4},
    (4096, 11008, 4096): {"cta_k": 64, "cta_n": 256, "l2_group_size": 2, "overlap_epilogue": False, "pipe_depth": 4, "wb_pipe_depth": 8},
    (8192, 1024, 2048): {"cta_k": 64, "cta_n": 256, "l2_group_size": 1, "overlap_epilogue": True, "pipe_depth": 5, "wb_pipe_depth": 8},
    (8192, 8192, 8192): {"cta_k": 128, "cta_n": 256, "l2_group_size": 4, "overlap_epilogue": True, "pipe_depth": 3, "wb_pipe_depth": 8},
}
# fmt: on

# Thor's shared memory budget per CTA.
_THOR_SMEM_LIMIT = 232448


def _smem_bytes(cfg):
    """Bytes the traced kernel's pool holds for this config.

    The literal 2s are the element size: both supported dtypes are 16-bit, so
    this is dtype-independent. A wider operand dtype would need them replaced
    by ``ab_type.bits // 8``.
    """
    mma_n, blk_k, pipe = cfg["cta_n"], cfg["cta_k"], cfg["pipe_depth"]
    nc = 1 if cfg["overlap_epilogue"] else 2
    wb = cfg["wb_pipe_depth"]
    epi_n = mma_n // wb
    nd = 2 if wb > 1 else 1
    return (
        1024
        + pipe * nc * 128 * blk_k * 2
        + pipe * (mma_n // 2) * blk_k * 2
        + nc * nd * 128 * epi_n * 2
    )


def _cfg_valid(K, cfg):
    mma_n, wb = cfg["cta_n"], cfg["wb_pipe_depth"]
    if mma_n % wb or (mma_n // wb) not in (32, 64):
        return False
    if cfg["cta_k"] == 128 and K % 64:
        return False
    return _smem_bytes(cfg) <= _THOR_SMEM_LIMIT


def _thor_heuristic_cfg(M, N, K):
    """Pick a workable Thor config for a shape with no measured entry.

    Larger N tiles amortize the A stream; two consumer warpgroups double the
    tile's M extent while sharing one B tile. Both are taken only when the
    shape is large enough to keep the machine busy at that tile size, and the
    L2 group is sized so the resident A panel plus the concurrently streamed B
    columns stay inside this device's L2.
    """
    clusters = 10  # 20 SMs, 2-CTA clusters
    best = None
    for mma_n in (256, 128, 64):
        for overlap in (False, True):
            nc = 1 if overlap else 2
            tile_m = 256 * nc
            if -(-M // tile_m) * -(-N // mma_n) < clusters:
                continue
            for wb in sorted({mma_n // 32, mma_n // 64} - {0}):
                for group in (8, 6, 4, 3, 2, 1):
                    cfg = {
                        "cta_n": mma_n,
                        "cta_k": 64,
                        "l2_group_size": group,
                        "overlap_epilogue": overlap,
                        "pipe_depth": 4,
                        "wb_pipe_depth": wb,
                    }
                    if not _cfg_valid(K, cfg):
                        continue
                    n_live = -(-clusters // group)
                    if (group * tile_m + n_live * mma_n) * K * 2 > 30 * 1024 * 1024:
                        continue
                    # Prefer the largest panel: B traffic scales as 1/panel.
                    score = (group * tile_m, mma_n)
                    if best is None or score > best[0]:
                        best = (score, cfg)
        if best is not None:
            return best[1]
    for mma_n in (64, 128, 256):
        cfg = dict(_DEFAULT_CONFIG)
        cfg.update(
            cta_n=mma_n,
            overlap_epilogue=True,
            l2_group_size=1,
            wb_pipe_depth=max(mma_n // 64, 1),
            pipe_depth=4,
        )
        if _cfg_valid(K, cfg):
            return cfg
    raise ValueError(f"no valid GEMM config for M={M} N={N} K={K}")


def _cfg_for(M, N, K, *, backend_config=None):
    if resolve_backend_config(backend_config)["cuda"]["arch"] == "sm_110a":
        override = _THOR_SHAPE_CONFIGS.get((M, N, K))
        if override is not None:
            cfg = dict(_DEFAULT_CONFIG)
            cfg.update(override)
            return cfg
        # Unmeasured shapes keep the established N-keyed fallback chain; the
        # heuristic runs only for an N neither table knows.
        if N in _THOR_GEMM_CONFIGS:
            return _THOR_GEMM_CONFIGS[N]
        if N in GEMM_CONFIGS:
            return GEMM_CONFIGS[N]
        return _thor_heuristic_cfg(M, N, K)
    return GEMM_CONFIGS.get(N, _DEFAULT_CONFIG)


def _make_device_kernel(dtype: str, M: int, N: int, Kdim: int, *, backend_config=None):
    """Trace the kernel for one (dtype, M, N, K). Every knob is baked."""
    if dtype not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype: {dtype}")
    ab_type = _DTYPE_MAP[dtype]
    cfg = _cfg_for(M, N, Kdim, backend_config=backend_config)
    MMA_N = cfg["cta_n"]
    BLK_K = cfg["cta_k"]
    PIPE_DEPTH = cfg["pipe_depth"]
    WB_PIPE_DEPTH = cfg["wb_pipe_depth"]
    L2_GROUP_SIZE = cfg["l2_group_size"]
    OVERLAP = cfg["overlap_epilogue"]

    # orig:L134-145 — everything below is derived from the knobs above.
    NUM_CONSUMER = 1 if OVERLAP else 2
    MMA_PIPE = 2 if OVERLAP else 1
    TMEM_SLOTS = MMA_PIPE if OVERLAP else NUM_CONSUMER
    TMEM_PHASE_DEPTH = MMA_PIPE if OVERLAP else 1
    NUM_D_TILES = 2 if WB_PIPE_DEPTH > 1 else 1
    BLK_M = 128  # CTA_M/2: per-CTA A rows (the 2-SM MMA combines the cluster)
    BLK_N = MMA_N // 2  # per-CTA B rows (the cluster covers MMA_N)
    EPI_N = MMA_N // WB_PIPE_DEPTH  # epilogue N tile
    AB_DTYPE = str(ab_type)
    ELEM_BYTES = ab_type.bits // 8
    D_SWIZZLE = _swizzle_for_row_bytes(EPI_N * ELEM_BYTES)
    CVT_F32X2 = "cvt.rn.f16x2.f32" if AB_DTYPE == "float16" else "cvt.rn.bf16x2.f32"
    TMEM_LD_OVERLAP = _TMEM_LD_32 if EPI_N == 32 else _TMEM_LD_64

    # Ceil-round so shapes that do not divide the tile are still covered. The
    # tensor maps carry the true global extents, so an overhanging tile reads
    # zeros -- contributing nothing to the dot product -- and its out-of-range
    # output rows are dropped by the TMA store.
    CTA_TILE_M = 256 * NUM_CONSUMER
    NUM_M_TILES = -(-M // CTA_TILE_M)
    NUM_N_TILES = -(-N // MMA_N)
    NUM_K_TILES = -(-Kdim // BLK_K)
    WARPS = (NUM_CONSUMER + 1) * 4
    CONSUMER_WARPS = list(range(NUM_CONSUMER * 4))

    def prepare_host(params):
        a = params["a"]
        b = params["b"]
        d = params["d"]
        a_map = txl.stack_alloca("tensormap", 1)
        b_map = txl.stack_alloca("tensormap", 1)
        d_map = txl.stack_alloca("tensormap", 1)

        def encode(descriptor, rank, data, *shape):
            txl.cu_tensor_map_encode_tiled(descriptor, AB_DTYPE, rank, data, *shape)

        # A and B encode identically apart from their map, data pointer, row count
        # and block tile.
        ab_operands = ((a_map, a.data, M, BLK_M), (b_map, b.data, N, BLK_N))
        if BLK_K == 128:
            for _map, _data, _dim, _blk in ab_operands:
                encode(
                    _map, 3, _data, 64, _dim, Kdim // 64, Kdim * ELEM_BYTES,
                    64 * ELEM_BYTES, 64, _blk, BLK_K // 64, 1, 1, 1, 0, 3, 2, 0,
                )  # fmt: skip
        else:
            for _map, _data, _dim, _blk in ab_operands:
                encode(
                    _map, 2, _data, Kdim, _dim, Kdim * ELEM_BYTES, BLK_K, _blk, 1, 1, 0, 3, 2, 0,
                )  # fmt: skip
        encode(d_map, 2, d.data, N, M, N * ELEM_BYTES, EPI_N, BLK_M, 1, 1, 0, D_SWIZZLE.value, 2, 0)
        return a_map, b_map, d_map

    def gemm(
        # A/B/D are never dereferenced by the device code — every access goes
        # through a tensor map. They stay in the signature because the launch
        # is what keeps the tensors the maps point at alive.
        a,
        b,
        d,
    ):
        host = prepare_host({"a": a, "b": b, "d": d})
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                block=WARPS * 32,
                grid=NUM_M_TILES * NUM_N_TILES * 2,
                cluster=[2, 1],
                preferred_cluster=[2, 1],
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=resolve_backend_config(backend_config),
        )

        a_map, b_map, d_map = host
        cbx, _cby = (txl.cuda.cluster_cta_id("x"), txl.cuda.cluster_cta_id("y"))
        bx = txl.cta_id()
        warp_in_cta = txl.warp_id()  # the entry's warp-uniform cta->warp scope id

        def elected():
            """The original's ``if txl.cuda.elect_sync():`` — one lane per warp.

            Read straight into the ``If`` *condition*, not materialised into a
            local first. The G3 hazard (port notes §4) is a value-returning
            collective emitted at a use site *inside* a guard, where the
            excluded lanes never execute it; a condition is evaluated by every
            thread that reaches the ``If``, so this placement is convergent.
            Spelling it any other way costs a live register, and this kernel's
            consumer is allocated at exactly the 255-register ceiling.
            """
            return txl.cuda.elect_sync() != txl.uint32(0)

        # orig:L259-263 — warp 0 prefetches the three descriptors.
        with txl.if_(warp_in_cta == 0), txl.then_():
            with txl.if_(elected()), txl.then_():
                txl.ptx.prefetch.tensormap(txl.address_of(a_map))
                txl.ptx.prefetch.tensormap(txl.address_of(b_map))
                txl.ptx.prefetch.tensormap(txl.address_of(d_map))

        # ---------------- smem plan + protocol — orig:L265-295 --------------
        # Declaration order reproduces the original's byte layout. The pool's
        # commit is emitted for us at trace end (same high-water mark: nothing
        # is allocated after this point).
        smem = txl.smem_pool()
        tmem_addr = smem.alloc((1,), "uint32")
        # Input smem pipeline (full=tma expect_tx, empty=tcgen05 consumed).
        smem_full_bar = txl.TMABar(smem, PIPE_DEPTH)
        smem_full_bar.init(1)
        smem_empty_bar = txl.TCGen05Bar(smem, PIPE_DEPTH)
        smem_empty_bar.init(NUM_CONSUMER)
        tmem_full_bar = txl.TCGen05Bar(smem, TMEM_SLOTS)
        tmem_full_bar.init(1)
        tmem_empty_bar = txl.MBarrier(smem, TMEM_SLOTS)
        tmem_empty_bar.init(2 * 128)
        # CLC tile scheduler: owns the work-stealing handshake + scheduling barriers.
        clc = txl.ClusterLaunchControlScheduler(
            smem.pool,
            num_m_tiles=NUM_M_TILES,
            num_n_tiles=NUM_N_TILES,
            l2_group_size=L2_GROUP_SIZE,
            cta_group=2,
            finish_arrivals=((2 + NUM_CONSUMER) * 2 + NUM_CONSUMER),
        )
        # Teardown handshake: 1-arrival cross-CTA mbarrier (OVERLAP) vs cluster_sync.
        tmem_fin = txl.Pipeline(smem, 1, full="mbar", empty="mbar", init_full=1)
        smem.pool.move_base_to(1024)
        Asmem = smem.alloc(
            (PIPE_DEPTH, NUM_CONSUMER, BLK_M, BLK_K),
            ab_type,
            swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM,
        )
        Bsmem = smem.alloc(
            (PIPE_DEPTH, BLK_N, BLK_K), ab_type, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM
        ).buf
        Dsmem = smem.alloc((NUM_CONSUMER, NUM_D_TILES, BLK_M, EPI_N), ab_type, swizzle=D_SWIZZLE)
        smem_full_cta0 = smem_full_bar.remote_view(0)
        launcher = mk.link()
        smem_full = mk.link(mk.contracts.Mbarrier, smem_full_bar, remote=smem_full_cta0)
        smem_empty = mk.link(
            mk.contracts.Mbarrier, smem_empty_bar, cta_group=2, cta_mask=3
        )
        tmem_full = mk.link(
            mk.contracts.Mbarrier,
            tmem_full_bar,
            cta_group=2,
            cta_mask=3,
        )
        tmem_empty = mk.link(
            mk.contracts.Mbarrier, tmem_empty_bar, remote=0
        )
        # Each consumer warpgroup's D staging buffer is reused across output
        # tiles through its own warpgroup_sync(wg + 10): every lane gives its
        # staging hold before that bar.sync and takes it after.
        dsmem_free = mk.link(
            mk.contracts.NamedBarrier, count=128, rendezvous=True
        )
        # The CLC response: CTA 0's try_cancel writes it into both CTAs (sched_arr), every reader reads its own
        # CTA's copy and returns it to CTA 0's scheduler (sched_fin).
        clc_full = mk.link(mk.contracts.Mbarrier, clc.sched_arr.full, domain="cluster")
        clc_free = mk.link(mk.contracts.Mbarrier, clc.sched_fin.empty, remote=0)
        response = R(clc.clc_handle[:])

        # Numerical contracts of load, mma and store (mk.check.numerical).
        def padded_stages(rows, height):
            full = np.zeros((height, NUM_K_TILES * BLK_K), rows.dtype)
            full[:rows.shape[0], :rows.shape[1]] = rows
            return [full[:, k * BLK_K:(k + 1) * BLK_K] for k in range(NUM_K_TILES)]

        def load_ref(item, taken, scalars):
            """Each K block of the CTA's A and B rows, zero past M, N and K, into one stage."""
            a_rows, b_rows = taken[a][0], taken[b][0]
            return {Asmem: [s.reshape(1, NUM_CONSUMER, BLK_M, BLK_K)
                            for s in padded_stages(a_rows, NUM_CONSUMER * BLK_M)],
                    Bsmem: [s.reshape(1, BLK_N, BLK_K) for s in padded_stages(b_rows, BLK_N)]}

        def mma_ref(item, taken, scalars):
            """Both CTAs' accumulator rows: their A rows times the cluster's B rows (CTA 0's first)."""
            acc = np.zeros((2, BLK_M, MMA_N))
            for a_stage, b_stage in zip(taken[Asmem], taken[Bsmem], strict=True):
                b_cluster = b_stage.reshape(2 * BLK_N, BLK_K).astype(np.float64)
                for cta in range(2):
                    acc[cta] += a_stage[cta, 0, 0].astype(np.float64) @ b_cluster.T
            return {tmem_addr: [acc.astype(np.float32)]}

        def store_ref(item, taken, scalars):
            """The warpgroup's accumulator rows below M and columns below N, rounded to the output type."""
            m_idx, n_idx, wg, cta = item
            row, col = ((m_idx * 2 + cta) * NUM_CONSUMER + wg) * BLK_M, n_idx * MMA_N
            rows, cols = max(0, min(row + BLK_M, M) - row), max(0, min(col + MMA_N, N) - min(col, N))
            acc = taken[tmem_addr][0]
            return {d: [acc[:rows, :cols].astype(_NUMPY_DTYPE[AB_DTYPE])], Dsmem: None}

        def consume(worker, item):
            """``_CLCWorker.consume`` with its handoffs declared."""
            mk.take(clc_full, item, at=(0, worker._sa.phase), owns=response)
            worker._sa.advance()
            query_cancel_first_ctaid_x(worker._nxt, txl.address_of(clc.clc_handle[0]))
            mk.give(clc_free, item, at=(0,), owns=response)

        def consume_wg(worker, item, wg_id, warp_id, lane_id):
            """``_CLCWorker.consume_wg``: the warpgroup's reads precede its first lane's return at the source's
            warpgroup_sync, a barrier inside the Task."""
            mk.take(clc_full, item, at=(0, worker._sa.phase), owns=response)
            worker._sa.advance()
            query_cancel_first_ctaid_x(worker._nxt, txl.address_of(clc.clc_handle[0]))
            first = (warp_id == 0) & (lane_id == 0)
            txl.ptx.bar.sync(txl.cast(wg_id + 1, "uint32"), txl.uint32(128))
            with txl.if_(first), txl.then_():
                mk.give(clc_free, item, at=(0,), owns=response)

        def accumulator(slot, *, shared=False, read=False):
            own = R if read else W
            return own((tmem_addr, slot * MMA_N, (slot + 1) * MMA_N),
                       **({"ctas": (0, 2)} if shared else {}))

        for stage in range(PIPE_DEPTH):
            mk.give(smem_empty, stage - PIPE_DEPTH,
                    at=(stage, 1), completion="init",
                    owns=(W(Asmem[stage], ctas=(0, 2)), W(Bsmem[stage], ctas=(0, 2))))
        for slot in range(TMEM_SLOTS):
            mk.give(tmem_empty, slot - TMEM_SLOTS,
                    at=(slot, 1), completion="init", owns=accumulator(slot, shared=True))
        mk.give(clc_free, -1, at=(0, 1), completion="init", owns=W(clc.clc_handle[:], ctas=(0, 2)))
        with txl.if_(warp_in_cta == 0), txl.then_():
            txl.ptx.tcgen05.alloc.cta_group__2.sync.aligned.shared__cta.b32(
                txl.address_of(tmem_addr[0]), txl.uint32(512)
            )
            txl.cuda.warp_sync()
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.ptx.fence.mbarrier_init.release.cluster()
        # OVERLAP shapes split the prologue cluster barrier: arrive (relaxed) here,
        # then each active role waits(acquire) after its own setup so the latency
        # overlaps it. No-overlap shapes keep the cheaper fused cluster_sync.
        if OVERLAP:
            txl.ptx.barrier.cluster.arrive.relaxed.aligned()
        else:
            txl.cuda.cluster_sync()

        def split_barrier_wait():
            if OVERLAP:
                txl.ptx.barrier.cluster.wait.acquire()

        # ---------------- roles — orig:L306/L483 ----------------------------
        # K owns the functional partition, including the producer warpgroup's
        # loader/scheduler/MMA split. The register instruction remains on the
        # enclosing warpgroup scope because it is collective across all four
        # producer warps, including CTA-local idle participants.
        sp = txl.specialize()
        producer_first = NUM_CONSUMER * 4
        mma_role = sp.role(
            "mma",
            warps=range(producer_first, producer_first + NUM_CONSUMER),
            regs=None,
            when=cbx == 0,
        )
        if NUM_CONSUMER == 1:
            idle_role = sp.role("idle", warps=[producer_first + 1], regs=None)
        scheduler_role = sp.role("scheduler", warps=[producer_first + 2], regs=None)
        loader_role = sp.role("loader", warps=[producer_first + 3], regs=None)
        consumer = sp.role("consumer", warps=CONSUMER_WARPS, regs=None)
        producer_regs = sp.register_scope(
            "producer_regs", warps=range(producer_first, producer_first + 4), regs=56
        )
        consumer_regs = (
            sp.register_scope("consumer_regs", warps=CONSUMER_WARPS, regs=224)
            if not OVERLAP
            else None
        )

        # Emit the functional role guards as one adjacent run. Chaining is the
        # original if/elif shape and avoids the measured N=2048 register cliff.
        def emit_roles():
            def input_stage_for_cta(k_tile, m_idx, n_idx):
                k = k_tile * BLK_K
                a_row = (m_idx * 2 + cbx) * NUM_CONSUMER * BLK_M
                b_row = (n_idx * 2 + cbx) * BLK_N
                # A tail tile's rows past M (or N) and columns past K are not read: TMA fills them with zeros.
                return (
                    R(a[txl.min(a_row, M):txl.min(a_row + NUM_CONSUMER * BLK_M, M), k:txl.min(k + BLK_K, Kdim)]),
                    R(b[txl.min(b_row, N):txl.min(b_row + BLK_N, N), k:txl.min(k + BLK_K, Kdim)]),
                )

            def input_stage_for_cluster(k_tile, m_idx, n_idx):
                """The two CTA source fragments completed by one 2-SM stage."""
                k = k_tile * BLK_K
                a_row = m_idx * 2 * NUM_CONSUMER * BLK_M
                b_row = n_idx * 2 * BLK_N
                return (
                    R(a[txl.min(a_row, M):txl.min(a_row + 2 * NUM_CONSUMER * BLK_M, M), k:txl.min(k + BLK_K, Kdim)]),
                    R(b[txl.min(b_row, N):txl.min(b_row + 2 * BLK_N, N), k:txl.min(k + BLK_K, Kdim)]),
                )

            def loader_body():
                # -------- LOADER (TMA) -------- orig:L309-390
                ld = clc.worker("ld_sched")
                ld.init(bx // 2)
                tma_cur = txl.PipelineState(PIPE_DEPTH, 1)
                load_item = txl.local_scalar("int32", init=0)
                split_barrier_wait()

                def tma_load_stage(k_tile, m_idx, n_idx):
                    handoff = load_item * NUM_K_TILES + k_tile
                    mk.take(smem_empty, handoff - PIPE_DEPTH,
                                at=(tma_cur.stage, tma_cur.phase),
                                owns=(W(Asmem[tma_cur.stage]), W(Bsmem[tma_cur.stage])))
                    stage = tma_cur.stage
                    k = k_tile * BLK_K
                    b_n = (n_idx * 2 + cbx) * BLK_N
                    source = input_stage_for_cta(k_tile, m_idx, n_idx)
                    mbar = txl.cuda.cvta_generic_to_shared(smem_full_cta0.ptr_to([stage]))
                    # Each CTA loads its OWN A rows / B cols (they depend on cbx);
                    # cta_group=2 routes the completion mbarrier to the cluster,
                    # it is not a data multicast.
                    for c in range(NUM_CONSUMER):
                        a_m = ((m_idx * 2 + cbx) * NUM_CONSUMER + c) * BLK_M
                        if BLK_K == 128:
                            txl.ptx[_TMA_G2S_3D_2SM](
                                Asmem.ptr_to([stage, c, 0, 0]),
                                txl.address_of(a_map),
                                txl.int32(0),
                                txl.cast(a_m, ty="int32"),
                                txl.cast(k // 64, ty="int32"),
                                mbar,
                            )
                        else:
                            txl.ptx[_TMA_G2S_2SM](
                                Asmem.ptr_to([stage, c, 0, 0]),
                                txl.address_of(a_map),
                                txl.cast(k, ty="int32"),
                                txl.cast(a_m, ty="int32"),
                                mbar,
                            )
                    if BLK_K == 128:
                        txl.ptx[_TMA_G2S_3D_2SM](
                            Bsmem.ptr_to([stage, 0, 0]),
                            txl.address_of(b_map),
                            txl.int32(0),
                            txl.cast(b_n, ty="int32"),
                            txl.cast(k // 64, ty="int32"),
                            mbar,
                        )
                    else:
                        txl.ptx[_TMA_G2S_2SM](
                            Bsmem.ptr_to([stage, 0, 0]),
                            txl.address_of(b_map),
                            txl.cast(k, ty="int32"),
                            txl.cast(b_n, ty="int32"),
                            mbar,
                        )
                    # Loader-side expect_tx for the whole stage; cbx==0 owns the mbar.
                    with txl.if_(cbx == 0):
                        with txl.then_():
                            mk.give(smem_full, handoff, at=(stage, tma_cur.phase ^ 1),
                                    owns=(W(Asmem[stage]), W(Bsmem[stage]), *source),
                                    completion="target",
                                    tx=2 * (NUM_CONSUMER * BLK_M * BLK_K + BLK_N * BLK_K)
                                    * ELEM_BYTES)
                        with txl.else_():
                            mk.give(smem_full, handoff, at=(stage, tma_cur.phase ^ 1),
                                    owns=(W(Asmem[stage]), W(Bsmem[stage]), *source),
                                    completion="target")

                def tma_load(m_idx, n_idx):
                    a_row = (m_idx * 2 + cbx) * NUM_CONSUMER * BLK_M
                    b_row = (n_idx * 2 + cbx) * BLK_N
                    inputs = (R(a[txl.min(a_row, M):txl.min(a_row + NUM_CONSUMER * BLK_M, M), :]),
                              R(b[txl.min(b_row, N):txl.min(b_row + BLK_N, N), :]))
                    with mk.task("load", (load_item, m_idx, n_idx, cbx), ref=load_ref):
                        mk.take(launcher, load_item, owns=inputs)
                        with txl.serial(NUM_K_TILES) as k_tile:
                            tma_load_stage(k_tile, m_idx, n_idx)
                            tma_cur.advance()
                        # Every source fragment left this Tile through the
                        # target-completed smem_full handoff.  The MMA waiter,
                        # which observes that exact generation before reuse,
                        # returns them to Launcher.

                # CLC loader: load the current tile, then consume the schedule
                # for the next one.
                with txl.if_(elected()), txl.then_():
                    with txl.while_(ld.valid()):
                        tma_load(ld.m_idx, ld.n_idx)
                        with mk.task("ld_schedule", (load_item, cbx)):
                            consume(ld, load_item)
                        ld.advance_coords()
                        ld.mark_done_if_drained()
                        txl.assign(load_item, load_item + 1)

            def scheduler_body():
                # -------- CLC SCHEDULER -------- orig:L391-395
                split_barrier_wait()
                _run_scheduler(clc, cbx, clc_full, clc_free)

            def mma_body():
                # -------- MMA (tcgen05) -------- orig:L396-482
                # Preserve the source's warpgroup-local lowering; subtracting
                # the role's global first warp expands every descriptor address.
                pw = warp_in_cta % 4
                mma_smem = txl.PipelineState(PIPE_DEPTH, 0)
                mma_item = txl.local_scalar("int32", init=0)
                # tmem wait state: double-buffered (overlap, depth=MMA_PIPE) or a
                # single slot toggled per tile (no-overlap, depth=1).
                tmem_buf = txl.PipelineState(TMEM_PHASE_DEPTH, 1)
                desc_a = txl.SmemDescriptor()
                desc_b = txl.SmemDescriptor()
                desc_i = txl.alloc_local((1,), "uint32")
                accum = txl.alloc_local((1,), "int32")
                split_barrier_wait()

                def mma_stage(buf, k_tile):
                    handoff = mma_item * NUM_K_TILES + k_tile
                    a_part = Asmem[mma_smem.stage, pw:pw + 1, :, :]
                    b_part = Bsmem[mma_smem.stage]
                    stage_reads = (R(a_part, ctas=(0, 2)), R(b_part, ctas=(0, 2)))
                    # One take, so one wait, per warp and K step. MMA warp 0's
                    # take also receives the source side of the same completed
                    # event: the two loaders contributed adjacent CTA fragments,
                    # so this exact cluster view joins them without inventing a
                    # new completion witness. The MMA worker follows the same
                    # CLC schedule as the loader, so its coordinates name the
                    # staged tile; they feed only these markers and vanish from
                    # the CUDA build.
                    with txl.if_(pw == 0):
                        with txl.then_():
                            source = input_stage_for_cluster(k_tile, mm.m_idx, mm.n_idx)
                            mk.take(smem_full, handoff, at=(mma_smem.stage, mma_smem.phase),
                                        owns=stage_reads + source)
                            mk.give(launcher, mma_item, owns=source)
                        with txl.else_():
                            mk.take(smem_full, handoff, at=(mma_smem.stage, mma_smem.phase),
                                        owns=stage_reads)
                    stage = mma_smem.stage
                    tmem_n = buf * MMA_N
                    # 2-SM tcgen05 A@B^T (B is stored (N,K), so transB=False).
                    for ki in range(BLK_K // 16):
                        # Descriptor stepping is a plain 64-bit add, not
                        # `add_16B_offset`: the helper's unpack/add/pack round
                        # trip needs three extra locals per operand and, with
                        # eight of them live in this loop, ptxas spills the MMA
                        # warp (STACK 72 -> 168 B, +25% static SASS, measured).
                        # The arithmetic is identical here — the low half of a
                        # tcgen05 descriptor holds the 14-bit address and the
                        # 14-bit leading-dim offset with bits 31:30 clear, so no
                        # offset this kernel forms can carry out of it.
                        desc_a_ki = desc_a.desc + txl.cast(
                            (stage * NUM_CONSUMER + pw) * BLK_M * BLK_K // 8
                            + ki // 4 * BLK_M * 8
                            + 2 * (ki % 4),
                            ty="uint64",
                        )
                        desc_b_ki = desc_b.desc + txl.cast(
                            stage * BLK_N * BLK_K // 8 + ki // 4 * BLK_N * 8 + 2 * (ki % 4),
                            ty="uint64",
                        )
                        # orig: pred = any(ki != 0, accum). `ki` is a trace-time
                        # int here, so the disjunction folds: every k-phase after
                        # the first accumulates unconditionally, and only phase 0
                        # asks the runtime flag (0 on the first k-tile of a
                        # tile => overwrite, 1 after).
                        acc_pred = (
                            txl.ptx.pred(1) if ki else txl.ptx.pred(txl.cast(accum[0], ty="bool"))
                        )
                        txl.ptx[_MMA_F16_2SM](
                            txl.cast(tmem_n, ty="uint32"),
                            desc_a_ki,
                            desc_b_ki,
                            desc_i[0],
                            *_MMA_KEEP_ALL_LANES,
                            acc_pred,
                        )
                    txl.assign(accum[0], 1)
                    with txl.if_(pw == 0):
                        with txl.then_():
                            mk.give(smem_empty, handoff,
                                        at=(mma_smem.stage, mma_smem.phase),
                                        owns=(W(a_part, ctas=(0, 2)), W(b_part, ctas=(0, 2))),
                                        completion="tcgen05")
                        with txl.else_():
                            mk.give(smem_empty, handoff,
                                        at=(mma_smem.stage, mma_smem.phase),
                                        owns=(W(a_part, ctas=(0, 2)), W(b_part, ctas=(0, 2))),
                                        completion="tcgen05")

                def mma():
                    slot = tmem_buf.stage if OVERLAP else pw
                    identity = mma_item if OVERLAP else mma_item * NUM_CONSUMER + pw
                    with mk.task("mma", (mma_item, pw), ref=mma_ref):
                        mk.take(tmem_empty, identity - TMEM_SLOTS,
                                at=(slot, tmem_buf.phase), owns=accumulator(slot, shared=True))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        txl.assign(accum[0], 0)
                        with txl.serial(NUM_K_TILES) as _k_tile:
                            mma_stage(slot, _k_tile)
                            mma_smem.advance()
                        mk.give(tmem_full, identity, at=(slot, tmem_buf.phase ^ 1),
                                owns=accumulator(slot, shared=True), completion="tcgen05")
                    tmem_buf.advance()

                # CLC MMA: consume the schedule, then accumulate.  The original
                # MMA did not inspect coordinates and could reset this worker.
                # The migrated permission markers do inspect them to return the
                # staged source tile, so initialize the same cluster tile as the
                # loader and advance it after each item.
                mm = clc.worker("mma_sched")
                mm.init(bx // 2)
                with txl.if_(elected()), txl.then_():
                    desc_a.init(
                        Asmem.ptr_to([0, 0, 0, 0]),
                        ldo=BLK_M * 8 if BLK_K == 128 else 0,
                        sdo=64,
                        swizzle=3,
                    )
                    desc_b.init(
                        Bsmem.ptr_to([0, 0, 0]),
                        ldo=BLK_N * 8 if BLK_K == 128 else 0,
                        sdo=64,
                        swizzle=3,
                    )
                    txl.cuda.tcgen05.encode_instr_descriptor(
                        txl.address_of(desc_i[0]),
                        d_dtype="float32",
                        a_dtype=AB_DTYPE,
                        b_dtype=AB_DTYPE,
                        M=256,
                        N=MMA_N,
                        K=16,
                        trans_a=False,
                        trans_b=False,
                        n_cta_groups=2,
                    )
                    with txl.while_(mm.valid()):
                        with mk.task("mma_schedule", (mma_item, pw)):
                            consume(mm, mma_item)
                        mma()
                        mm.advance_coords()
                        mm.mark_done_if_drained()
                        txl.assign(mma_item, mma_item + 1)

            with loader_role:
                loader_body()
            with scheduler_role:
                scheduler_body()
            with mma_role:
                mma_body()
            if NUM_CONSUMER == 1:
                with idle_role:
                    pass

        def consumer_body():
            # ============== CONSUMER / EPILOGUE warpgroup(s) ==============
            wg = txl.warp_id_in_role() >> 2  # the original's wg_id
            wid = txl.warp_id_in_role() & 3  # the original's warp_id (in warpgroup)
            lane = txl.lane_id()
            wb = clc.worker("wb_sched")
            wb.init(bx // 2)
            wb_buf = txl.PipelineState(TMEM_PHASE_DEPTH, 0)
            store_item = txl.local_scalar("int32", init=0)
            split_barrier_wait()
            def staging_round(item):
                return item * NUM_CONSUMER + wg

            # The first output tile's staging buffer comes from the launch.
            with mk.task("staging", (wg,)):
                mk.take(launcher, -1 - wg, owns=W(Dsmem[wg:wg + 1, :, :, :]))
                mk.give(dsmem_free, staging_round(-1), at=(wg + 10,),
                        owns=W(Dsmem[wg:wg + 1, :, :, :]))

            def store_slice(dtile, db, regs, r0):
                """One 128-bit row slice reg->smem — orig:L522-530/L576-585.

                Eight 16-bit values per store keeps each store inside a single
                swizzle chunk (st.128), avoiding the scalar 16b loop and its
                bank conflicts. Keep the slice loop in IR so layout lowering
                shares its swizzle address algebra.
                """
                with txl.unroll(EPI_N // 8) as jv:
                    base = r0 + jv * 4
                    txl.ptx.st.shared.v4.u32(
                        Dsmem.ptr_to([dtile, db, wid * 32 + lane, jv * 8]),
                        regs[base],
                        regs[base + 1],
                        regs[base + 2],
                        regs[base + 3],
                    )

            def tma_store(dtile, db, m_idx, n_idx, i):
                """The single-thread S2G store — orig:L532-548/L587-602."""
                with txl.if_((wid == 0) & (lane == 0)), txl.then_():
                    # Proxy fence by the single TMA-issuing thread; the
                    # warpgroup_sync above already made the writes CTA-visible,
                    # and an all-128-thread fence was the dominant stall.
                    txl.ptx.fence.proxy.async_.shared__cta()
                    d_m = ((m_idx * 2 + cbx) * NUM_CONSUMER + wg) * BLK_M
                    d_n = n_idx * MMA_N + i * EPI_N
                    txl.ptx[_TMA_S2G_EVICT_FIRST](
                        txl.address_of(d_map),
                        txl.cast(d_n, ty="int32"),
                        txl.cast(d_m, ty="int32"),
                        Dsmem.ptr_to([dtile, db, 0, 0]),
                        txl.uint64(_EVICT_FIRST_L2_POLICY),
                    )
                # commit_group collectively reconverges the warpgroup (no post-sync).
                txl.ptx.cp.async_.bulk.commit_group()

            def writeback(m_idx, n_idx, launch_round):
                slot = wb_buf.stage if OVERLAP else wg
                identity = store_item if OVERLAP else store_item * NUM_CONSUMER + wg
                mk.take(tmem_full, identity, at=(slot, wb_buf.phase),
                            owns=accumulator(slot, read=True))
                txl.ptx.tcgen05.fence__after_thread_sync()
                tmem_base = slot * MMA_N
                if OVERLAP:
                    # Fused per-chunk load+store, overlapping the next MMA. Keep
                    # Dreg_16b exactly EPI_N wide: a wider fragment spills
                    # registers (measured, orig:L501-503).
                    Dreg_16b = txl.alloc_local((EPI_N // 2,), "uint32", align=16)
                    for i in range(WB_PIPE_DEPTH):
                        Dreg = txl.alloc_local((EPI_N,), "float32")
                        tn = tmem_base + i * EPI_N
                        txl.ptx[TMEM_LD_OVERLAP](
                            *[Dreg[j] for j in range(EPI_N)], txl.cast(tn, ty="uint32")
                        )
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        for j in range(EPI_N // 2):
                            # The packed cvt puts its second source in the low halfword.
                            txl.ptx[CVT_F32X2](Dreg_16b[j], Dreg[j * 2 + 1], Dreg[j * 2])
                        if i == WB_PIPE_DEPTH - 1:
                            # Each lane fences its own TMEM loads before its arrival (PTX 9.7.18.6.4.4).
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            mk.give(tmem_empty, identity, at=(slot, wb_buf.phase), owns=accumulator(slot))
                        db = i % NUM_D_TILES
                        txl.ptx.cp.async_.bulk.wait_group.read(NUM_D_TILES - 1)
                        if i == 0:
                            # The warpgroup_sync(wg + 10) of the staging handoff.
                            mk.take(dsmem_free, staging_round(store_item - 1), at=(wg + 10,),
                                    owns=W(Dsmem[wg:wg + 1, :, :, :]))
                        else:
                            txl.cuda.warpgroup_sync(wg + 10)
                        # the consumer is wg 0 here, so its D tile index is 0
                        store_slice(0, db, Dreg_16b, 0)
                        txl.cuda.warpgroup_sync(wg + 10)
                        tma_store(0, db, m_idx, n_idx, i)
                else:
                    # No-overlap: load+cast every chunk, free the accumulator,
                    # then store. The tmem->reg f32 load is staged in 16-column
                    # sub-chunks so the f32 footprint stays 16 (not MMA_N) --
                    # otherwise the consumer spills (LDL/STL). orig:L549-568.
                    NOL = 16
                    Dreg_16b = txl.alloc_local((MMA_N // 2,), "uint32", align=16)
                    for i in range(MMA_N // NOL):
                        Dreg = txl.alloc_local((NOL,), "float32")
                        tn = tmem_base + i * NOL
                        txl.ptx[_TMEM_LD_16](
                            *[Dreg[j] for j in range(NOL)], txl.cast(tn, ty="uint32")
                        )
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        for j in range(NOL // 2):
                            # Keep the logical (lo, hi) pair in low/high halfword order.
                            txl.ptx[CVT_F32X2](
                                Dreg_16b[i * (NOL // 2) + j], Dreg[j * 2 + 1], Dreg[j * 2]
                            )
                    # Each lane fences its own TMEM loads before its arrival (PTX 9.7.18.6.4.4).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(tmem_empty, identity, at=(wg, wb_buf.phase), owns=accumulator(wg))
                    for i in range(WB_PIPE_DEPTH):
                        db = i % NUM_D_TILES
                        txl.ptx.cp.async_.bulk.wait_group.read(NUM_D_TILES - 1)
                        if i == 0:
                            # The warpgroup_sync(wg + 10) of the staging handoff.
                            mk.take(dsmem_free, staging_round(store_item - 1), at=(wg + 10,),
                                    owns=W(Dsmem[wg:wg + 1, :, :, :]))
                        else:
                            txl.cuda.warpgroup_sync(wg + 10)
                        store_slice(wg, db, Dreg_16b, (i * EPI_N) // 2)
                        txl.cuda.warpgroup_sync(wg + 10)
                        tma_store(wg, db, m_idx, n_idx, i)

            # CLC consumer: capture the current tile, consume the schedule for
            # the next (overlapping it with the MMA-output wait), then store the
            # captured tile. The capture must be a real local: `wb.m_idx` is a
            # live slot that `advance_coords()` rewrites.
            cur_m = txl.alloc_local((1,), "int32")
            cur_n = txl.alloc_local((1,), "int32")
            with txl.while_(wb.valid()):
                txl.assign(cur_m[0], wb.m_idx)
                txl.assign(cur_n[0], wb.n_idx)
                with mk.task("wb_schedule", (store_item, wg, cbx)):
                    consume_wg(wb, store_item, wg, wid, lane)
                wb.advance_coords()
                row = ((cur_m[0] * 2 + cbx) * NUM_CONSUMER + wg) * BLK_M
                # The launch link has grid domain.  A per-CTA sequence number
                # aliases as soon as more than one cluster is launched, so its
                # round must name the actual global output tile.
                output_round = (row // BLK_M) * NUM_N_TILES + cur_n[0]
                # A tail tile writes only the rows below M and the columns below N.
                output = W(d[txl.min(row, M):txl.min(row + BLK_M, M),
                             txl.min(cur_n[0] * MMA_N, N):txl.min((cur_n[0] + 1) * MMA_N, N)])
                with mk.task("store", (cur_m[0], cur_n[0], wg, cbx), ref=store_ref):
                    mk.take(launcher, output_round, owns=output)
                    writeback(cur_m[0], cur_n[0], output_round)
                    # All WB_PIPE_DEPTH chunks for this dynamically scheduled
                    # output tile have now been committed.  Complete them
                    # before returning either the global destination or the
                    # shared staging buffers to Launcher.  The read waits in
                    # writeback only make a reused Dsmem slot writable; they
                    # do not prove that the corresponding global writes are
                    # complete.
                    txl.ptx.cp.async_.bulk.wait_group(0)
                    with txl.if_((wid == 0) & (lane == 0)), txl.then_():
                        mk.give(launcher, output_round, owns=output)
                    mk.give(dsmem_free, staging_round(store_item), at=(wg + 10,),
                            owns=W(Dsmem[wg:wg + 1, :, :, :]))
                wb_buf.advance()
                wb.mark_done_if_drained()
                txl.assign(store_item, store_item + 1)
            if OVERLAP:
                # Teardown: warpgroup_sync (all tmem reads done), then warp 0
                # does a 1-arrival cross-CTA handshake before dealloc — lighter
                # than a full cluster_sync.
                txl.cuda.warpgroup_sync(wg + 10)
                with txl.if_((wid == 0) & (lane == 0)), txl.then_():
                    tmem_fin.full.arrive(0, remote=1 - cbx, pred=True)
                with txl.if_(wid == 0), txl.then_():
                    tmem_fin.full.wait(0, 0)

        producer_group = warp_in_cta >> 2
        with txl.if_(producer_group == NUM_CONSUMER):
            with txl.then_():
                producer_regs.emit()
                emit_roles()
            with txl.else_():
                with consumer:
                    if not OVERLAP:
                        consumer_regs.emit()
                    consumer_body()

        if not OVERLAP:
            # No-overlap keeps the full cluster_sync teardown.
            txl.cuda.cluster_sync()
        with txl.if_(warp_in_cta == 0), txl.then_():
            # tcgen05 allocation/deallocation are warp-uniform. Read the
            # allocator's shared slot explicitly so the low-level IR contains a
            # real shared load.
            txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__2.sync.aligned()
            dealloc = txl.alloc_local((1,), "uint32")
            txl.ptx.ld.shared.u32(dealloc[0], tmem_addr.ptr_to([0]))
            txl.ptx["tcgen05.dealloc.cta_group::2.sync.aligned.b32"](dealloc[0], txl.uint32(512))

    gemm.__annotations__ = {
        "a": txl.Tensor((M, Kdim), AB_DTYPE),
        "b": txl.Tensor((N, Kdim), AB_DTYPE),
        "d": txl.Tensor((M, N), AB_DTYPE),
    }
    return txl.kernel()(gemm)


def make_kernel(dtype: str, M: int, N: int, Kdim: int, *, backend_config=None):
    return _make_device_kernel(dtype, M, N, Kdim, backend_config=backend_config).func


KERNEL_META = {
    "name": "fp16_bf16_gemm",
    "category": "gemm",
    "runtime_cuda_archs": ["sm_100a", "sm_103a", "sm_107a", "sm_110a"],
}
# Rectangular shapes the square sweep cannot reach: LLM projection and FFN
# aspect ratios.
_RECT_SHAPES = [
    (1024, 8192, 2048),
    (2048, 4096, 11008),
    (2048, 8192, 1024),
    (2048, 11008, 4096),
    (4096, 2048, 8192),
    (4096, 4096, 11008),
    (4096, 11008, 4096),
    (8192, 1024, 2048),
]
CONFIGS = [
    {"dtype": d, "M": s, "N": s, "K": s, "label": f"{d}_{s}x{s}x{s}"}
    for d in ["fp16", "bf16"]
    for s in [1024, 2048, 4096, 8192, 16384]
] + [
    {"dtype": d, "M": M, "N": N, "K": K, "label": f"{d}_{M}x{N}x{K}"}
    for d in ["fp16", "bf16"]
    for M, N, K in _RECT_SHAPES
]


def get_kernel(dtype, M, N, K, *, backend_config=None, **kwargs):
    return make_kernel(dtype, M, N, K, backend_config=backend_config)


def run_test(dtype, M, N, K, *, backend_config=None, **kwargs):
    """Compile, run, and verify fp16/bf16 GEMM kernel."""
    from tirx_kernels.runner import compile_kernel

    A, B, C = prepare_data(dtype, M, N, K)
    kernel = get_kernel(dtype, M, N, K, backend_config=backend_config)
    C_tvm = torch.zeros_like(C)
    ex = compile_kernel(kernel, backend_config=backend_config)
    ex(A, B, C_tvm)
    # cuBLAS baseline: torch.matmul dispatches to cuBLAS, so this IS the
    # library comparison.
    C_ref = torch.matmul(A, B.T)
    torch.testing.assert_close(C_tvm.cpu(), C_ref.cpu(), rtol=0.001, atol=0.01)


@dataclass(frozen=True)
class PreparedBench:
    """Kernel-owned state produced before GPU assignment."""

    dtype: str
    M: int
    N: int
    K: int
    executable: object


def run_gpu(
    prepared: PreparedBench, *, warmup=None, repeat=None, timer=None, backend_config=None, **kwargs
):
    """Allocate inputs/references and run the unchanged GPU timing protocol."""
    A, B, C = prepare_data(prepared.dtype, prepared.M, prepared.N, prepared.K)
    C_tir = torch.zeros_like(C, device="cuda")

    funcs = {"tir": lambda: prepared.executable(A, B, C_tir)}

    def _torch_cublas():
        C_out = torch.zeros_like(C, device="cuda")
        return lambda: torch.matmul(A, B.T, out=C_out)

    references = {"torch-cublas": _torch_cublas}
    # DeepGEMM's BF16 references reject Thor; cuBLAS supports the device.
    if prepared.dtype == "bf16" and torch.cuda.get_device_capability() != (11, 0):

        def _deepgemm_cublaslt():
            import deep_gemm

            C_out = torch.zeros(prepared.M, prepared.N, dtype=torch.bfloat16, device="cuda")
            return lambda: deep_gemm.cublaslt_gemm_nt(A, B, C_out, None)

        def _deepgemm_bf16():
            import deep_gemm

            C_out = torch.zeros(prepared.M, prepared.N, dtype=torch.bfloat16, device="cuda")
            return lambda: deep_gemm.bf16_gemm_nt(A, B, C_out)

        references.update(
            {"deepgemm-cublaslt": _deepgemm_cublaslt, "deepgemm-bf16": _deepgemm_bf16}
        )

    return bench(funcs, warmup=warmup, repeat=repeat, timer=timer, references=references, **kwargs)


def prepare_bench(dtype, M, N, K, *, backend_config=None, **kwargs):
    """Specialize and compile the GEMM without initializing CUDA."""
    from tirx_kernels.runner import cuda_initialization_guard, cuda_target, prepared_gpu_benchmark

    with cuda_initialization_guard():
        kernel = get_kernel(dtype, M, N, K, backend_config=backend_config)
        target = cuda_target(backend_config=backend_config)
        mod = tvm_tirx.IRModule({"main": kernel})
        ex = tvm_tirx.tirx.compile(mod, target=target, pipeline="tirx")
    state = PreparedBench(dtype=dtype, M=M, N=N, K=K, executable=ex)
    return prepared_gpu_benchmark(run_gpu, state, backend_config=backend_config)


def run_bench(
    dtype, M, N, K, warmup=None, repeat=None, timer=None, *, backend_config=None, **kwargs
):
    """Benchmark fp16/bf16 GEMM."""
    return prepare_bench(dtype, M, N, K, backend_config=backend_config).run_gpu(
        warmup=warmup, repeat=repeat, timer=timer, **kwargs
    )
