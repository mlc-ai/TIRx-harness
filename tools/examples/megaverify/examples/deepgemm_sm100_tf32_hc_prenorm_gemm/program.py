# This file is a TIRx port of code from DeepGEMM
# (https://github.com/deepseek-ai/DeepGEMM @ 559d79fb), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors
# ruff: noqa: SIM117

import ctypes
from dataclasses import asdict, dataclass
from typing import Any
from unittest import SkipTest

import tirx_kernels.tirx_lite as txl
import torch
import tvm_ffi
import tvm_tirx
from tirx_kernels.runner import cache_backend_config

from tirx_harness import megaverify as mk

R, W = mk.permission.R, mk.permission.W

_DEEP_GEMM_MODULE_NAME = "deep_gemm"
_SM100_SMEM_CAPACITY = 232448
_TEST_DIFF_THRESHOLD = 1e-8
_COMPILE_CACHE_NAMESPACE = "deepgemm.tf32_hc_prenorm_gemm.compile"


@dataclass(frozen=True)
class TF32HCPrenormGemmConfig:
    m: int = 13
    n: int = 24
    k: int = 512
    num_splits: int = 1
    seed: int = 0
    num_sms: int = 148

    @property
    def block_m(self) -> int:
        return 64

    @property
    def block_k(self) -> int:
        return 64

    @property
    def block_n(self) -> int:
        return _align_up(self.n, 16)

    @property
    def num_threads(self) -> int:
        return 256

    @property
    def num_mma_threads(self) -> int:
        return 128

    @property
    def num_cast_and_reduce_threads(self) -> int:
        return 128

    @property
    def swizzle_cd_mode(self) -> int:
        return _get_swizzle_mode(
            self.block_n, torch.empty((), dtype=torch.float32).element_size()
        )

    @property
    def smem_a_size_per_stage(self) -> int:
        return (
            self.block_m
            * self.block_k
            * torch.empty((), dtype=torch.bfloat16).element_size()
        )

    @property
    def smem_b_size_per_stage(self) -> int:
        return (
            self.block_n
            * self.block_k
            * torch.empty((), dtype=torch.float32).element_size()
        )

    @property
    def smem_cd_size(self) -> int:
        return self.block_m * self.swizzle_cd_mode

    @property
    def num_stages(self) -> int:
        num_stages = 12
        while num_stages > 0:
            smem_barriers = (num_stages * 4 + 1) * 8
            smem_tmem_ptr = 4
            smem_size = (
                (self.smem_a_size_per_stage + self.smem_b_size_per_stage) * num_stages
                + self.smem_cd_size
                + smem_barriers
                + smem_tmem_ptr
            )
            if smem_size <= _SM100_SMEM_CAPACITY:
                return num_stages
            num_stages -= 1
        raise ValueError("no valid stage count fits SM100 shared memory")

    @property
    def smem_size(self) -> int:
        num_stages = self.num_stages
        return (
            (self.smem_a_size_per_stage + self.smem_b_size_per_stage) * num_stages
            + self.smem_cd_size
            + (num_stages * 4 + 1) * 8
            + 4
        )

    @property
    def grid_blocks(self) -> int:
        return self.num_splits * _ceil_div(self.m, self.block_m)

    @property
    def num_k_blocks(self) -> int:
        return self.k // self.block_k

    @property
    def d_shape(self) -> tuple[int, ...]:
        if self.num_splits == 1:
            return (self.m, self.n)
        return (self.num_splits, self.m, self.n)

    @property
    def sqr_sum_shape(self) -> tuple[int, ...]:
        if self.num_splits == 1:
            return (self.m,)
        return (self.num_splits, self.m)

    def validate(self) -> None:
        if self.m <= 0 or self.n <= 0 or self.k <= 0:
            raise ValueError("m, n, and k must be positive")
        if self.n > 128 or self.n % 8 != 0:
            raise ValueError("DeepGEMM requires n <= 128 and n % 8 == 0")
        if self.k % self.block_k != 0:
            raise ValueError("DeepGEMM requires k % 64 == 0")
        if (
            self.swizzle_cd_mode // torch.empty((), dtype=torch.float32).element_size()
            != self.block_n
        ):
            raise ValueError(
                "DeepGEMM requires swizzle_cd_mode / sizeof(float) == BLOCK_N"
            )
        if self.num_splits <= 0:
            raise ValueError("num_splits must be positive")
        if self.num_sms <= 0:
            raise ValueError("num_sms must be positive")


def _make_config(**kwargs: Any) -> TF32HCPrenormGemmConfig:
    kwargs = {key: value for key, value in kwargs.items() if key != "label"}
    config = TF32HCPrenormGemmConfig(**kwargs)
    config.validate()
    return config


def _align_up(x: int, y: int) -> int:
    return (x + y - 1) // y * y


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _get_swizzle_mode(block_size: int, elem_size: int) -> int:
    for mode in (128, 64, 32, 16):
        if block_size * elem_size % mode == 0:
            return mode
    return 0


def _config_label(config: dict[str, Any]) -> str:
    split = config["num_splits"]
    return f"m{config['m']}_n{config['n']}_k{config['k']}_s{split}"


def _make_case(*, m: int, n: int, k: int, num_splits: int, seed: int) -> dict[str, Any]:
    config = {"m": m, "n": n, "k": k, "num_splits": num_splits, "seed": seed}
    config["label"] = _config_label(config)
    return config


KERNEL_META = {
    "name": "deepgemm_sm100_tf32_hc_prenorm_gemm",
    "category": "ported.deepgemm",
    "runtime_cuda_archs": ["sm_100a", "sm_103a", "sm_107a"],
    "reference_requirements": (
        {
            "package": "deep-gemm",
            "git": {
                "url": "https://github.com/deepseek-ai/DeepGEMM.git",
                "commit": "559d79fb6994a58b8a15b4b93bf13ccc16edf247",
            },
            "import": "deep_gemm",
        },
    ),
}

DEEPGEMM_TEST_COVERAGE = [
    _make_case(m=m, n=n, k=k, num_splits=num_splits, seed=1000 + seed)
    for seed, (m, n, k, num_splits) in enumerate(
        (m, n, k, num_splits)
        for m in (13, 137, 4096, 8192)
        for n, k in ((24, 28672), (24, 7680), (24, 7168))
        for num_splits in (1, 16)
    )
]

# ── Bench shape set ─────────────────────────────────────────────────────────
# num_splits follows SGLang's _compute_num_split_for_mhc_pre with n_sms pinned
# to 148 (SM100 / B200):
#   grid = ceil(M/64); num_block_k = ceil(K/64)
#   num_splits = max(1, min(n_sms // max(grid, 1), num_block_k // 4))
_MHC_NUM_SMS = 148


def _compute_num_split_for_mhc_pre(num_tokens: int, hc_hidden_size: int) -> int:
    grid_size = (num_tokens + 63) // 64
    num_block_k = (hc_hidden_size + 63) // 64
    return max(1, min(_MHC_NUM_SMS // max(grid_size, 1), num_block_k // 4))


def _mhc_pre_token_count_representatives(
    max_num_tokens: int, hc_hidden_size: int
) -> tuple[int, ...]:
    """One representative M per distinct num_splits bucket over [1, max_tokens]
    (SGLang's get_mhc_pre_token_count_representatives)."""
    reps = {}
    for grid in range(1, (max(1, max_num_tokens) + 63) // 64 + 1):
        num_tokens = min(grid * 64, max_num_tokens)
        reps[_compute_num_split_for_mhc_pre(num_tokens, hc_hidden_size)] = num_tokens
    return tuple(sorted(reps.values()))


# Main set: the two production hc_hidden sizes x the M buckets from
# max_tokens 2048/4096/8192, deduped by (m, k, num_splits).
_PROD_HC_HIDDENS = (16384, 28672)
_MHC_PRE_MAX_TOKENS = (2048, 4096, 8192)

CONFIGS = [
    _make_case(m=m, n=24, k=k, num_splits=s, seed=3000 + i)
    for i, (m, k, s) in enumerate(
        sorted(
            {
                (m, k, _compute_num_split_for_mhc_pre(m, k))
                for k in _PROD_HC_HIDDENS
                for max_tokens in _MHC_PRE_MAX_TOKENS
                for m in _mhc_pre_token_count_representatives(max_tokens, k)
            }
        )
    )
]

# Legacy shapes kept for regression continuity with the pinned baseline. The
# k=7168/7680 ones are edge (hidden=1792/1920, non-production) and stay out of
# the main set.
LEGACY_CONFIGS = [
    _make_case(m=13, n=24, k=7168, num_splits=1, seed=2000),  # edge: hidden=1792
    _make_case(m=137, n=24, k=7680, num_splits=16, seed=2001),  # edge: hidden=1920
    _make_case(m=4096, n=24, k=7168, num_splits=1, seed=2002),  # edge: hidden=1792
    _make_case(m=4096, n=24, k=28672, num_splits=16, seed=2003),
]

BENCH_CONFIGS = CONFIGS + LEGACY_CONFIGS


def load_deep_gemm_hc() -> tuple[Any, str]:
    try:
        import deep_gemm as module

        source = "installed"
    except Exception as exc:
        raise SkipTest(
            f"DeepGEMM HC prenorm GEMM runtime unavailable: {_DEEP_GEMM_MODULE_NAME}: {exc}"
        ) from exc

    if not hasattr(module, "tf32_hc_prenorm_gemm"):
        raise SkipTest("DeepGEMM runtime unavailable: missing tf32_hc_prenorm_gemm")
    return module, source


def _get_num_sms(default: int) -> int:
    from tirx_kernels.runner import hardware_num_sms

    return hardware_num_sms(default)


def prepare_data(**kwargs: Any) -> dict[str, Any]:
    deep_gemm, source = load_deep_gemm_hc()
    config = _make_config(**kwargs)
    if torch.cuda.is_available():
        torch.cuda.set_device(torch.cuda.current_device())
    else:
        raise SkipTest("CUDA is required for SM100 TF32 HC prenorm GEMM")
    if torch.cuda.get_device_capability()[0] < 10:
        raise SkipTest("SM100 TF32 HC prenorm GEMM requires compute capability 10.x")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(config.seed)

    runtime_config = TF32HCPrenormGemmConfig(
        **{
            **asdict(config),
            "num_sms": int(
                getattr(
                    deep_gemm, "get_num_sms", lambda: _get_num_sms(config.num_sms)
                )()
            ),
        }
    )
    a = torch.randn((config.m, config.k), dtype=torch.bfloat16, device="cuda")
    b = torch.randn((config.n, config.k), dtype=torch.float32, device="cuda")
    d_deepgemm = torch.empty(config.d_shape, dtype=torch.float32, device="cuda")
    sqr_deepgemm = torch.empty(config.sqr_sum_shape, dtype=torch.float32, device="cuda")
    d_tirx = torch.empty(config.d_shape, dtype=torch.float32, device="cuda")
    sqr_tirx = torch.empty(config.sqr_sum_shape, dtype=torch.float32, device="cuda")
    reference_d = a.float() @ b.T
    reference_sqr = a.float().square().sum(dim=-1)
    return {
        "config": runtime_config,
        "reference_source": source,
        "a": a,
        "b": b,
        "d_deepgemm": d_deepgemm,
        "sqr_deepgemm": sqr_deepgemm,
        "d_tirx": d_tirx,
        "sqr_tirx": sqr_tirx,
        "reference_d": reference_d,
        "reference_sqr": reference_sqr,
        "deep_gemm": deep_gemm,
    }


@dataclass
class TF32HCBenchCase:
    config: TF32HCPrenormGemmConfig
    deep_gemm: Any
    a: torch.Tensor
    b: torch.Tensor
    d_deepgemm: torch.Tensor
    sqr_deepgemm: torch.Tensor
    d_tirx: torch.Tensor
    sqr_tirx: torch.Tensor
    reference_d: torch.Tensor
    reference_sqr: torch.Tensor
    tensor_maps: dict[str, Any]


def _make_kernel(
    *,
    m: int,
    n: int,
    k: int,
    num_splits: int,
    seed: int,
    num_sms: int,
    enable_pdl: bool,
    backend_config=None,
):
    """Trace the canonical K-owned device body for one specialization."""
    config = _make_config(
        m=m, n=n, k=k, num_splits=num_splits, seed=seed, num_sms=num_sms
    )

    # orig:L361-403 -- all derived from the config, transcribed value for value.
    block_m = config.block_m
    block_n = config.block_n
    block_k = config.block_k
    num_threads = config.num_threads
    num_warps = num_threads // 32
    num_mma_threads = config.num_mma_threads
    num_cast_and_reduce_threads = config.num_cast_and_reduce_threads
    num_mma_warps = num_mma_threads // 32
    num_stages = config.num_stages
    num_cast_stages = 2
    swizzle_b_mode = min(block_k * 4, 128)
    smem_a_size_per_stage = config.smem_a_size_per_stage
    smem_b_size_per_stage = config.smem_b_size_per_stage
    num_tmem_cols = 256
    block_swizzled_bk = swizzle_b_mode // 4
    num_b_tma_atoms = block_k // block_swizzled_bk
    umma_k = 32 // 4
    d_tmem_start_col = block_k * num_cast_stages
    cast_per_thread = block_m * block_k // num_cast_and_reduce_threads
    cast_pairs = cast_per_thread // 4
    num_k_blocks = config.num_k_blocks
    num_k_blocks_per_split = num_k_blocks // num_splits
    remain_k_blocks = num_k_blocks % num_splits

    # Instruction spellings. These live inside the original's ``get_kernel`` as
    # function locals, so there is nothing importable to bind to; they are
    # transcribed. The per-builtin call-site census is what catches a drift.
    tma_g2s_2d = (
        "cp.async.bulk.tensor.2d.shared::cluster.global"
        ".mbarrier::complete_tx::bytes.cta_group::1.L2::cache_hint"
    )
    tma_s2g_2d = (
        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint"
    )
    tma_s2g_3d = (
        "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint"
    )
    tcgen05_mma_tf32 = "tcgen05.mma.cta_group::1.kind::tf32"
    cache_policy_evict_first = txl.uint64(0x12F0000000000000)
    cache_policy_evict_last = txl.uint64(0x14F0000000000000)
    tf32_instr_desc = txl.uint32(67635472)

    def local(dtype, value=None):
        """One declared local, the way the original declares one.

        The original's body is full of annotated (and unannotated) assignments,
        which TVMScript binds as declared locals -- ``alignas(64) uint x_ptr[1]``
        in the generated code. A traced body has no such binding: a Python name
        holding an Expr re-emits the WHOLE expression at every use site. Where
        the original declares a local, so does this port.
        """
        buf = txl.alloc_local((1,), dtype)
        if value is not None:
            txl.assign(buf[0], value)
        return buf

    def add_smem_desc_offset(desc, offset):
        # orig:L404-413. Descriptor offsets wrap in the low 32 bits without
        # carrying into the encoded layout fields in the high half.
        desc_lo = txl.local_scalar("uint32")
        desc_hi = txl.local_scalar("uint32")
        result = txl.local_scalar("uint64")
        txl.ptx.mov.b64(desc_lo, desc_hi, desc)
        txl.ptx.add.u32(desc_lo, desc_lo, txl.cast(offset, "uint32"))
        txl.ptx.mov.b64(result, desc_lo, desc_hi)
        return result

    def cuda_grid_dependency_synchronize():
        txl.ptx.griddepcontrol.wait()

    @txl.kernel()
    def sm100_tf32_hc_prenorm_gemm(
        shape_m: "uint32",  # noqa: F821
        # A/B/D are never dereferenced by the device code -- every access goes
        # through a tensor map. They stay in the signature because the launch is
        # what keeps the tensors the maps point at alive.
        a: txl.Tensor((txl.int64(),), "bfloat16"),
        b: txl.Tensor((txl.int64(),), "float32"),
        d: txl.Tensor((txl.int64(),), "float32"),
        sqr_sum: txl.Tensor((txl.int64(),), "float32"),
        a_map: txl.Ptr(txl.TensorMap),
        b_map: txl.Ptr(txl.TensorMap),
        d_map: txl.Ptr(txl.TensorMap),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=config.grid_blocks,
                block=num_warps * 32,
                programmatic_stream_serialization=enable_pdl,
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        warp_idx = txl.warp_id()
        lane_idx = txl.lane_id()

        # orig:L517-525 -- three separate guarded prefetches, kept separate.
        with txl.if_(warp_idx == 0), txl.then_():
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                txl.ptx.prefetch.tensormap(txl.address_of(a_map))
        with txl.if_(warp_idx == 0), txl.then_():
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                txl.ptx.prefetch.tensormap(txl.address_of(b_map))
        with txl.if_(warp_idx == 0), txl.then_():
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                txl.ptx.prefetch.tensormap(txl.address_of(d_map))
        lane_u32 = local("uint32", txl.cast(lane_idx, "uint32"))

        # ---------------- smem plan -- orig:L528-594 ------------------------
        # Declaration order reproduces the original's byte layout
        # (cd | a | b | barriers | tmem_ptr).
        smem = txl.smem_pool()
        # The original pins the arena at ``config.smem_size``, which is 160
        # bytes MORE than the pool's true high-water mark: its barrier term
        # ``(num_stages*4+1)*8`` budgets 49 barriers where the body allocates
        # 29. Pinning the original's number keeps the launch's dynamic-smem
        # request identical rather than merely sufficient.
        smem.commit(config.smem_size)
        # D-epilogue staging buffer: reg tile staged in, then stored via TMA as a
        # 128B-swizzled mma_shared_layout atom.
        smem_cd_mma = smem.alloc(
            (block_m, block_n),
            "float32",
            swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM,
            align=1024,
        )
        # A stages: TMA writes; cast warps read via ldmatrix.x4 into the .16x256b atom.
        smem_a_mma = smem.alloc(
            (num_stages, block_m, block_k),
            "bfloat16",
            swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM,
            align=1024,
        )
        # B stages: TMA writes (spanning 2 x 128B atoms); the MMA reads tf32.
        smem_b_mma = smem.alloc(
            (num_stages, block_n, block_k),
            "float32",
            swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM,
            align=1024,
        )
        # Pipes: smem (TMA full / MMA-commit empty), cast (128-thread deposit
        # full / MMA-commit empty), tmem (MMA signals D ready). Inits on warp 1.
        smem_full_bar = txl.TMABar(
            smem.pool, num_stages, leader=(txl.cuda.thread_rank() == 32)
        )
        smem_full_bar.init(1)
        smem_empty_bar = txl.TCGen05Bar(
            smem.pool, num_stages, leader=(txl.cuda.thread_rank() == 32)
        )
        smem_empty_bar.init(1)
        cast_full_bar = txl.MBarrier(
            smem.pool, num_cast_stages, leader=(txl.cuda.thread_rank() == 32)
        )
        cast_full_bar.init(num_cast_and_reduce_threads)
        cast_empty_bar = txl.TCGen05Bar(
            smem.pool, num_cast_stages, leader=(txl.cuda.thread_rank() == 32)
        )
        cast_empty_bar.init(1)
        # One-way "tmem freed" signal, so a bare TCGen05Bar.
        tmem_pipe = txl.TCGen05Bar(smem.pool, 1, leader=(txl.cuda.thread_rank() == 32))
        tmem_pipe.init(1)
        tmem_ptr_in_smem = smem.alloc((1,), "uint32", align=4)
        launcher = mk.link()
        smem_full = mk.link(mk.contracts.Mbarrier, smem_full_bar)
        smem_empty = mk.link(mk.contracts.Mbarrier, smem_empty_bar)
        cast_full = mk.link(mk.contracts.Mbarrier, cast_full_bar)
        cast_empty = mk.link(mk.contracts.Mbarrier, cast_empty_bar)
        output_ready = mk.link(mk.contracts.Mbarrier, tmem_pipe)
        output_staged = mk.link(
            mk.contracts.NamedBarrier,
            count=num_mma_threads,
            rendezvous=True,
        )

        def shared_stage(slot):
            return (W(smem_a_mma[slot]), W(smem_b_mma[slot]))

        def cast_stage(slot):
            return tuple(
                W(
                    (
                        tmem_ptr_in_smem,
                        warp * 32,
                        warp * 32 + 16,
                        slot * block_k,
                        (slot + 1) * block_k,
                    )
                )
                for warp in range(4)
            )

        accumulator = W(
            (tmem_ptr_in_smem, d_tmem_start_col, d_tmem_start_col + block_n)
        )
        for slot in range(num_stages):
            mk.give(
                smem_empty,
                slot - num_stages,
                at=(slot, 1),
                completion="init",
                owns=shared_stage(slot),
            )
        for slot in range(num_cast_stages):
            mk.give(
                cast_empty,
                slot - num_cast_stages,
                at=(slot, 1),
                completion="init",
                owns=cast_stage(slot),
            )
        # Single full-256-col tcgen05.alloc (warp-2) + relinquish/dealloc (warp-1);
        # the TMEM base stays compile-time 0 so the MMA never reloads it from SMEM.
        # Make the inited barriers visible before the cta_sync.
        txl.ptx.fence.mbarrier_init.release.cluster()
        with txl.if_(warp_idx == 2), txl.then_():
            txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                txl.address_of(tmem_ptr_in_smem[0]), txl.uint32(num_tmem_cols)
            )
        txl.cuda.cta_sync()

        block_idx = local("uint32", txl.cast(txl.cta_id(), "uint32"))
        m_block_idx = local("uint32", block_idx[0] // txl.uint32(num_splits))
        k_split_idx = local("uint32", block_idx[0] % txl.uint32(num_splits))
        k_offset = local(
            "uint32",
            (
                k_split_idx[0] * txl.uint32(num_k_blocks_per_split)
                + txl.min(k_split_idx[0], txl.uint32(remain_k_blocks))
            )
            * txl.uint32(block_k),
        )
        m_offset = local("uint32", shape_m * k_split_idx[0])
        num_total_stages = local(
            "uint32",
            txl.uint32(num_k_blocks_per_split)
            + txl.cast(k_split_idx[0] < txl.uint32(remain_k_blocks), "uint32"),
        )

        def source_stage(s):
            """Tensor-map source rectangles read by TMA stage ``s``."""
            m0 = m_block_idx[0] * txl.uint32(block_m)
            k0 = k_offset[0] + s * txl.uint32(block_k)
            return (
                R((a_map, (k0, k0 + block_k), (m0, m0 + block_m))),
                R((b_map, (k0, k0 + block_k), (0, block_n))),
            )

        if enable_pdl:
            cuda_grid_dependency_synchronize()

        # ---------------- roles -- orig:L615/L783 ---------------------------
        # The original dispatches on ``warp_idx < num_mma_warps``; K partitions
        # by warp. The two role blocks are deliberately ADJACENT and unwrapped
        # so txl.specialize's chain_dispatch can fold them.
        sp = txl.specialize(chain_dispatch=True)
        mma_side = sp.role("mma", warps=list(range(num_mma_warps)))
        cast_side = sp.role("cast", warps=list(range(num_mma_warps, num_warps)))

        with mma_side:
            # ==================== TMA / MMA / D epilogue ====================
            mw = txl.warp_id_in_role()  # == warp_idx; this role starts at warp 0

            with txl.if_(mw == 0), txl.then_():
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    # -------- LOADER (TMA) -------- orig:L616-662
                    tma_state = txl.PipelineState(num_stages, phase=1)
                    with txl.serial(txl.uint32(0), num_total_stages[0]) as s:
                        with mk.task("load_inputs", s):
                            stage_idx = local(
                                "uint32", txl.cast(tma_state.stage, "uint32")
                            )
                            mk.take(
                                smem_empty,
                                txl.cast(s, "int64") - num_stages,
                                at=(stage_idx[0], txl.cast(tma_state.phase, "uint32")),
                                owns=shared_stage(stage_idx[0]),
                            )
                            m_idx0 = local(
                                "uint32", m_block_idx[0] * txl.uint32(block_m)
                            )
                            k_idx0 = local(
                                "uint32", k_offset[0] + s * txl.uint32(block_k)
                            )
                            source_inputs = source_stage(s)
                            mk.take(launcher, s, owns=source_inputs)
                            # The cast warps read a reused slot through the generic proxy (ldmatrix);
                            # this TMA rewrites it through the async proxy, and PTX 8.6 needs a proxy
                            # fence on the path between them. The source omitted it. It is here, once per
                            # reused slot after its empty wait: in every cast warp's loop it cost 9-11%.
                            if num_k_blocks_per_split + int(remain_k_blocks > 0) > num_stages:
                                with txl.if_(s >= txl.uint32(num_stages)), txl.then_():
                                    txl.ptx.fence.proxy.async_.shared__cta()
                            # A remains bf16 (exact in tf32); B's tensor map uses
                            # TFLOAT32 OOB-fill mode 11 so the load RN-truncates as
                            # before. Coordinates are tensor-map order: K, then M/N.
                            txl.ptx[tma_g2s_2d](
                                txl.ptr_byte_offset(
                                    smem_a_mma[0].ptr_to(0, 0),
                                    stage_idx[0] * txl.uint32(block_m * block_k * 2),
                                    ty=txl.Ptr(
                                        "bfloat16",
                                        (smem_a_mma[0].ptr_to(0, 0)).ty.scope,
                                    ),
                                ),
                                txl.address_of(a_map),
                                txl.cast(k_idx0[0], "int32"),
                                txl.cast(m_idx0[0], "int32"),
                                smem_full_bar.ptr_to([stage_idx[0]]),
                                cache_policy_evict_first,
                            )
                            with txl.unroll(num_b_tma_atoms) as b_atom:
                                txl.ptx[tma_g2s_2d](
                                    txl.ptr_byte_offset(
                                        smem_b_mma[0].ptr_to(0, 0),
                                        stage_idx[0] * txl.uint32(block_n * block_k * 4)
                                        + txl.cast(
                                            b_atom * (block_n * block_swizzled_bk * 4),
                                            "uint32",
                                        ),
                                        ty=txl.Ptr(
                                            "float32",
                                            (smem_b_mma[0].ptr_to(0, 0)).ty.scope,
                                        ),
                                    ),
                                    txl.address_of(b_map),
                                    txl.cast(
                                        k_idx0[0]
                                        + txl.cast(
                                            b_atom * block_swizzled_bk, "uint32"
                                        ),
                                        "int32",
                                    ),
                                    txl.int32(0),
                                    smem_full_bar.ptr_to([stage_idx[0]]),
                                    cache_policy_evict_last,
                                )
                            mk.give(
                                smem_full,
                                s,
                                at=(
                                    stage_idx[0],
                                    txl.cast(tma_state.phase, "uint32") ^ txl.uint32(1),
                                ),
                                owns=(*shared_stage(stage_idx[0]), *source_inputs),
                                completion="target",
                                tx=txl.uint32(
                                    smem_a_size_per_stage + smem_b_size_per_stage
                                ),
                            )
                        tma_state.advance()

            with txl.if_(mw == 1), txl.then_():
                # -------- MMA (tcgen05) -------- orig:L664-713
                with mk.task("mma_output", block_idx[0]):
                    mk.take(launcher, 0, owns=accumulator)
                    mma_smem_state = txl.PipelineState(num_stages, phase=0)
                    mma_cast_state = txl.PipelineState(num_cast_stages, phase=0)
                    with txl.serial(txl.uint32(0), num_total_stages[0]) as s:
                        stage_idx = local(
                            "uint32", txl.cast(mma_smem_state.stage, "uint32")
                        )
                        cast_stage_idx = local(
                            "uint32", txl.cast(mma_cast_state.stage, "uint32")
                        )
                        mk.take(
                            cast_full,
                            s,
                            at=(
                                cast_stage_idx[0],
                                txl.cast(mma_cast_state.phase, "uint32"),
                            ),
                            owns=(
                                *cast_stage(cast_stage_idx[0]),
                                *shared_stage(stage_idx[0]),
                            ),
                        )
                        # The mbarrier wait transfers TMEM written by the cast
                        # warps to this MMA warp.  DeepGEMM places the matching
                        # tcgen05 after-thread-sync fence at this site.
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        # TMEM A columns and the swizzled B matrix descriptor match
                        # the former tcgen05 tile dispatch exactly.
                        a_col = local(
                            "int32",
                            txl.cast(cast_stage_idx[0] * txl.uint32(block_k), "int32"),
                        )
                        desc_b = txl.local_scalar("uint64")
                        txl.cuda.tcgen05.encode_matrix_descriptor(
                            txl.address_of(desc_b),
                            smem_b_mma[0].ptr_to(0, 0),
                            ldo=256,
                            sdo=64,
                            swizzle=3,
                        )
                        with txl.unroll(block_k // umma_k) as ki:
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                txl.ptx[tcgen05_mma_tf32](
                                    txl.uint32(d_tmem_start_col),
                                    txl.cast(a_col[0] + ki * umma_k, "uint32"),
                                    add_smem_desc_offset(
                                        desc_b,
                                        (
                                            txl.cast(
                                                (ki // 4) * 1024 + (ki % 4) * 8,
                                                "uint32",
                                            )
                                            + stage_idx[0]
                                            * txl.uint32(block_n * block_k)
                                        )
                                        // txl.uint32(4),
                                    ),
                                    tf32_instr_desc,
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    # NOT a Python conditional: ``ki`` is a symbolic
                                    # unroll var, so ``bool(ki == 0)`` is False for
                                    # every ki and all eight MMAs would accumulate
                                    # unconditionally. The original's Python
                                    # conditional expression is what the TVMScript
                                    # parser rewrites into exactly this select.
                                    txl.ptx.pred(
                                        txl.if_then_else(
                                            ki == 0, s != txl.uint32(0), txl.bool(True)
                                        )
                                    ),
                                )
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(
                                cast_empty,
                                s,
                                at=(
                                    cast_stage_idx[0],
                                    txl.cast(mma_cast_state.phase, "uint32"),
                                ),
                                owns=cast_stage(cast_stage_idx[0]),
                                completion="tcgen05",
                            )
                            mk.give(
                                smem_empty,
                                s,
                                at=(
                                    stage_idx[0],
                                    txl.cast(mma_smem_state.phase, "uint32"),
                                ),
                                owns=shared_stage(stage_idx[0]),
                                completion="tcgen05",
                            )
                        mma_smem_state.advance()
                        mma_cast_state.advance()
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        mk.give(
                            output_ready,
                            0,
                            at=(0, 0),
                            owns=accumulator,
                            completion="tcgen05",
                        )

            with mk.task("stage_output", mw):
                output_fragment = W(
                    (
                        tmem_ptr_in_smem,
                        mw * 32,
                        (mw + 1) * 32,
                        d_tmem_start_col,
                        d_tmem_start_col + block_n,
                    )
                )
                mk.take(output_ready, 0, at=(0, 0), owns=output_fragment)
                txl.ptx.tcgen05.fence__after_thread_sync()
                shared_output = W(smem_cd_mma.buf[mw * 16 : (mw + 1) * 16, :])
                mk.take(launcher, mw, owns=shared_output)
                # D epilogue, hand-aligned: 8 x [tcgen05.ld.32x32b.x4 + wait.ld +
                # st.shared.v4 (lane<16) + syncwarp] into the 128B-swizzled smem_cd.
                d_frag = txl.alloc_local((4,), "float32")
                d_words = d_frag.view("uint32")
                with txl.unroll(block_n // 4) as i:
                    taddr_d = local("uint32", txl.uint32(d_tmem_start_col + i * 4))
                    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x4.b32"](
                        d_frag[0],
                        d_frag[1],
                        d_frag[2],
                        d_frag[3],
                        txl.uint32(taddr_d[0]),
                    )
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    with txl.if_(lane_u32[0] < txl.uint32(16)), txl.then_():
                        # Per-thread 4-col slice store; the offset reproduces the
                        # 128B-swizzled layout the former tile copy selected.
                        m_row = local(
                            "uint32",
                            txl.cast(mw, "uint32") * txl.uint32(16) + lane_u32[0],
                        )
                        compose_m = local(
                            "uint32", m_row[0] * txl.uint32(block_n) + txl.uint32(i * 4)
                        )
                        compose_q = local("uint32", compose_m[0] // txl.uint32(4))
                        smem_cd_offset = local(
                            "uint32",
                            (
                                (
                                    compose_q[0]
                                    ^ ((compose_q[0] & txl.uint32(56)) >> txl.uint32(3))
                                )
                                << txl.uint32(2)
                            )
                            + compose_m[0] % txl.uint32(4),
                        )
                        txl.ptx.st.shared.v4.u32(
                            txl.ptr_byte_offset(
                                smem_cd_mma.ptr_to(0, 0),
                                smem_cd_offset[0] * txl.uint32(4),
                                ty=txl.Ptr(
                                    "float32", (smem_cd_mma.ptr_to(0, 0)).ty.scope
                                ),
                            ),
                            d_words[0],
                            d_words[1],
                            d_words[2],
                            d_words[3],
                        )
                    txl.cuda.warp_sync()

                # Publish every lane's completed TMEM loads to the existing
                # 128-thread barrier before warp 1 deallocates Tensor Memory.
                txl.ptx.tcgen05.fence__before_thread_sync()
                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(launcher, mw, owns=output_fragment)
                mk.give(
                    output_staged,
                    block_idx[0],
                    at=(0,),
                    owns=shared_output,
                )
            with mk.task("store_output", block_idx[0]):
                # This take is the source's bar.sync 0 itself; all 128 MMA-side
                # threads rendezvous, then the elected lane issues the TMA.
                mk.take(
                    output_staged,
                    block_idx[0],
                    at=(0,),
                    owns=R(smem_cd_mma),
                )
                with txl.if_(mw == 0), txl.then_():
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        # D store via TMA (writes only the valid region of boundary tiles).
                        m0 = local("uint32", m_block_idx[0] * txl.uint32(block_m))
                        if num_splits == 1:
                            output = W(
                                (
                                    d_map,
                                    (0, n),
                                    (m0[0], txl.min(m0[0] + block_m, shape_m)),
                                )
                            )
                        else:
                            output = W(
                                (
                                    d_map,
                                    (0, n),
                                    (m0[0], txl.min(m0[0] + block_m, shape_m)),
                                    (k_split_idx[0], k_split_idx[0] + 1),
                                )
                            )
                        mk.take(launcher, 0, owns=output)
                        if num_splits == 1:
                            txl.ptx[tma_s2g_2d](
                                txl.address_of(d_map),
                                txl.int32(0),
                                txl.cast(m0[0], "int32"),
                                smem_cd_mma.ptr_to(0, 0),
                                cache_policy_evict_first,
                            )
                        else:
                            ks = local("uint32", k_split_idx[0])
                            txl.ptx[tma_s2g_3d](
                                txl.address_of(d_map),
                                txl.int32(0),
                                txl.cast(m0[0], "int32"),
                                txl.cast(ks[0], "int32"),
                                smem_cd_mma.ptr_to(0, 0),
                                cache_policy_evict_first,
                            )
                        txl.ptx.cp.async_.bulk.commit_group()
            # Keep the TMEM teardown on warp 1, and spell the allocator-slot read
            # explicitly so the low-level IR contains a real PTX shared load.
            with txl.if_(mw == 1), txl.then_():
                txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
                tmem_dealloc_addr = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(tmem_dealloc_addr, tmem_ptr_in_smem.ptr_to([0]))
                txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                    tmem_dealloc_addr, txl.uint32(num_tmem_cols)
                )

        with cast_side:
            # ============== CAST / SUM-OF-SQUARES warps ==============
            # ``warp_id_in_role`` is the original's ``sub_warp_idx``:
            # ``warp_idx - num_mma_warps``.
            sub_warp_idx = local("uint32", txl.cast(txl.warp_id_in_role(), "uint32"))
            # A cast/deposit register tiles -- orig:L784-822. Each participating
            # thread owns 32 bf16 inputs and 32 fp32 outputs in physical register
            # order; raw ldmatrix and tcgen05.st consume those arrays directly.
            a_bf16_flat = txl.alloc_local((cast_per_thread,), "bfloat16")
            a_flat = txl.alloc_local((cast_per_thread,), "float32")
            # Dual packed fma.f32x2 sum-of-squares accumulators (the hand kernel's
            # sum0/sum1); the fused form is the only no-regression reduce shape.
            sqr0 = txl.alloc_local((2,), "float32")
            sqr1 = txl.alloc_local((2,), "float32")
            a_words = a_flat.view("uint32")
            a_bf16_u16 = a_bf16_flat.view("uint16")
            a_bf16_words = a_bf16_flat.view("uint32")
            txl.ptx.mov.b32(sqr0[0], txl.float32(0))
            txl.ptx.mov.b32(sqr0[1], txl.float32(0))
            txl.ptx.mov.b32(sqr1[0], txl.float32(0))
            txl.ptx.mov.b32(sqr1[1], txl.float32(0))
            cast_smem_state = txl.PipelineState(num_stages, phase=0)
            cast_tmem_state = txl.PipelineState(num_cast_stages, phase=1)
            # ``unroll=True`` emits the bare ``#pragma unroll`` the original
            # emits, which the postproc then binds. Under the "native"
            # disposition the bound is spelled here instead (NOTES §4); the
            # generated text is the same either way.
            cast_unroll = 12
            with txl.serial(
                txl.uint32(0), num_total_stages[0], unroll=cast_unroll
            ) as s:
                with mk.task("cast_inputs", s):
                    stage_idx = local(
                        "uint32", txl.cast(cast_smem_state.stage, "uint32")
                    )
                    cast_stage_idx = local(
                        "uint32", txl.cast(cast_tmem_state.stage, "uint32")
                    )
                    a_col = local(
                        "int32",
                        txl.cast(cast_stage_idx[0] * txl.uint32(block_k), "int32"),
                    )
                    source_inputs = source_stage(s)
                    mk.take(
                        smem_full,
                        s,
                        at=(stage_idx[0], txl.cast(cast_smem_state.phase, "uint32")),
                        owns=(*shared_stage(stage_idx[0]), *source_inputs),
                    )
                    # Observing the target-completed TMA handoff proves that the
                    # asynchronous global reads are finished.  The cast task no
                    # longer needs those source rectangles, so return them now.
                    mk.give(launcher, s, owns=source_inputs)
                    # Four x4 ldmatrix instructions reproduce the warpgroup copy's
                    # physical register order. Keep the dispatcher's explicit
                    # swizzled element offset so ptxas sees the same address DAG.
                    with txl.unroll(4) as mm:
                        smem_off = local(
                            "uint32",
                            txl.cast(
                                txl.cast(sub_warp_idx[0], "int32") * txl.int32(1024)
                                + (mm // 2) * txl.int32(512),
                                "uint32",
                            )
                            + stage_idx[0] * txl.uint32(block_m * block_k)
                            + txl.cast(
                                lane_idx % txl.int32(8) * txl.int32(block_k), "uint32"
                            )
                            + (
                                txl.cast(
                                    (mm % 2) * txl.int32(32)
                                    + lane_idx // txl.int32(8) * txl.int32(8),
                                    "uint32",
                                )
                                ^ (
                                    (
                                        txl.cast(
                                            txl.cast(sub_warp_idx[0], "int32")
                                            * txl.int32(16)
                                            + (mm // 2) * txl.int32(8),
                                            "uint32",
                                        )
                                        + stage_idx[0] * txl.uint32(block_k)
                                        + txl.cast(
                                            lane_idx
                                            % txl.int32(8)
                                            * txl.int32(block_k),
                                            "uint32",
                                        )
                                        // txl.uint32(block_k)
                                    )
                                    & txl.uint32(7)
                                )
                                << txl.uint32(3)
                            ),
                        )
                        # Unannotated in the original -- and TVMScript binds an
                        # unannotated Expr assignment as a declared local all the
                        # same, so this is a local here too.
                        reg_base = local("int32", (mm % 2) * txl.int32(8) + mm // 2)
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                            a_bf16_words[reg_base[0]],
                            a_bf16_words[reg_base[0] + 2],
                            a_bf16_words[reg_base[0] + 4],
                            a_bf16_words[reg_base[0] + 6],
                            txl.ptr_byte_offset(
                                smem_a_mma[0].ptr_to(0, 0),
                                smem_off[0] * 2,
                                ty=txl.Ptr(
                                    "bfloat16", (smem_a_mma[0].ptr_to(0, 0)).ty.scope
                                ),
                            ),
                        )
                    mk.take(
                        cast_empty,
                        txl.cast(s, "int64") - num_cast_stages,
                        at=(
                            cast_stage_idx[0],
                            txl.cast(cast_tmem_state.phase, "uint32"),
                        ),
                        owns=cast_stage(cast_stage_idx[0]),
                    )
                    txl.ptx.tcgen05.fence__after_thread_sync()

                    def sqr_fma(lo, hi, acc):
                        """One packed fma.f32x2 sum-of-squares accumulation."""
                        lhs = txl.local_scalar("uint64")
                        rhs = txl.local_scalar("uint64")
                        accu = txl.local_scalar("uint64")
                        txl.ptx.mov.b64(lhs, lo, hi)
                        txl.ptx.mov.b64(rhs, lo, hi)
                        txl.ptx.mov.b64(accu, acc[0], acc[1])
                        txl.ptx.fma.rz.ftz.f32x2(lhs, lhs, rhs, accu)
                        txl.ptx.mov.b64(acc[0], acc[1], lhs)

                    # bf16->tf32 + sqr-fma + TMEM deposit: interleaved per 8-col atom on
                    # short mainloops (hand structure); single wide STTM.x8 on deep
                    # pipelines. orig:L882-939.
                    if num_k_blocks_per_split <= 16:
                        with txl.serial(block_k // 8) as p:
                            with txl.serial(2) as f:
                                txl.ptx.cvt.f32.bf16(
                                    a_flat[p * 4 + f * 2], a_bf16_u16[p * 4 + f * 2]
                                )
                                txl.ptx.cvt.f32.bf16(
                                    a_flat[p * 4 + f * 2 + 1],
                                    a_bf16_u16[p * 4 + f * 2 + 1],
                                )
                            # sqr{0,1} += a*a for this atom's packed pair per row.
                            sqr_fma(a_flat[p * 4], a_flat[p * 4 + 1], sqr0)
                            sqr_fma(a_flat[p * 4 + 2], a_flat[p * 4 + 3], sqr1)
                            txl.ptx["tcgen05.st.sync.aligned.16x256b.x1.b32"](
                                txl.cuda.get_tmem_addr(
                                    txl.uint32(0), 0, a_col[0] + p * 8
                                ),
                                a_words[p * 4],
                                a_words[p * 4 + 1],
                                a_words[p * 4 + 2],
                                a_words[p * 4 + 3],
                            )
                    else:
                        with txl.serial(cast_per_thread // 2) as f:
                            txl.ptx.cvt.f32.bf16(a_flat[f * 2], a_bf16_u16[f * 2])
                            txl.ptx.cvt.f32.bf16(
                                a_flat[f * 2 + 1], a_bf16_u16[f * 2 + 1]
                            )
                        with txl.unroll(cast_pairs) as p:
                            sqr_fma(a_flat[p * 4], a_flat[p * 4 + 1], sqr0)
                            sqr_fma(a_flat[p * 4 + 2], a_flat[p * 4 + 3], sqr1)
                        txl.ptx["tcgen05.st.sync.aligned.16x256b.x8.b32"](
                            txl.cuda.get_tmem_addr(txl.uint32(0), 0, a_col[0]),
                            *[a_words[i] for i in range(cast_per_thread)],
                        )
                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(
                        cast_full,
                        s,
                        at=(
                            cast_stage_idx[0],
                            txl.cast(cast_tmem_state.phase, "uint32") ^ txl.uint32(1),
                        ),
                        owns=(
                            *cast_stage(cast_stage_idx[0]),
                            *shared_stage(stage_idx[0]),
                        ),
                    )
                cast_smem_state.advance()
                cast_tmem_state.advance()

            with mk.task("store_square_sums", sub_warp_idx[0]):
                # Cross-lane sum-of-squares reduce over the 4 K-lanes (the hand
                # kernel's shfl_xor 2,1), then store the two per-row results.
                # G3: the activemask/shuffle collectives keep the original's loop
                # placement exactly -- inside the ``spa`` loop, not hoisted.
                sqr_part = txl.alloc_local((2,), "float32")
                txl.ptx.mov.b32(sqr_part[0], sqr0[0] + sqr0[1])
                txl.ptx.mov.b32(sqr_part[1], sqr1[0] + sqr1[1])
                with txl.serial(2) as spa:
                    reduce_mask = local("uint32", txl.gpu_warp_activemask())
                    txl.ptx.mov.b32(
                        sqr_part[spa],
                        sqr_part[spa]
                        + txl.gpu_warp_shuffle_xor(
                            reduce_mask[0], sqr_part[spa], 1, 32, 32
                        ),
                    )
                    txl.ptx.mov.b32(
                        sqr_part[spa],
                        sqr_part[spa]
                        + txl.gpu_warp_shuffle_xor(
                            reduce_mask[0], sqr_part[spa], 2, 32, 32
                        ),
                    )
                reduced0 = local("float32", sqr_part[0])
                reduced1 = local("float32", sqr_part[1])
                m_idx0 = local(
                    "uint32",
                    m_block_idx[0] * txl.uint32(block_m)
                    + sub_warp_idx[0] * txl.uint32(block_m // 4)
                    + lane_u32[0] // txl.uint32(4),
                )
                m_idx1 = local("uint32", m_idx0[0] + txl.uint32(8))
                with (
                    txl.if_((lane_u32[0] % txl.uint32(4)) == txl.uint32(0)),
                    txl.then_(),
                ):
                    with txl.if_(m_idx0[0] < shape_m), txl.then_():
                        target_index = txl.cast(m_offset[0] + m_idx0[0], "int32")
                        mk.take(
                            launcher,
                            target_index,
                            owns=W(sqr_sum[target_index : target_index + 1]),
                        )
                        txl.ptx.st.global_.f32(
                            sqr_sum.ptr_to(
                                [txl.cast(m_offset[0] + m_idx0[0], "int32")]
                            ),
                            reduced0[0],
                        )
                        mk.give(
                            launcher,
                            target_index,
                            owns=W(sqr_sum[target_index : target_index + 1]),
                        )
                    with txl.if_(m_idx1[0] < shape_m), txl.then_():
                        target_index = txl.cast(m_offset[0] + m_idx1[0], "int32")
                        mk.take(
                            launcher,
                            target_index,
                            owns=W(sqr_sum[target_index : target_index + 1]),
                        )
                        txl.ptx.st.global_.f32(
                            sqr_sum.ptr_to(
                                [txl.cast(m_offset[0] + m_idx1[0], "int32")]
                            ),
                            reduced1[0],
                        )
                        mk.give(
                            launcher,
                            target_index,
                            owns=W(sqr_sum[target_index : target_index + 1]),
                        )

    # orig:L981-989 -- @txl.kernel has no attrs= parameter, so the launch-param
    # attribute is attached to the PrimFunc afterwards (entry.py documents
    # ``func`` as a plain attribute and ``Kernel.mod`` reads it).
    return sm100_tf32_hc_prenorm_gemm


class _AlignedTensorMap:
    def __init__(self):
        self._storage = ctypes.create_string_buffer(192)
        base = ctypes.addressof(self._storage)
        self.ptr = ctypes.c_void_p((base + 63) & ~63)


def _encode_tensor_map(
    dtype: str,
    rank: int,
    tensor: torch.Tensor,
    dims: tuple[int, ...],
    strides: tuple[int, ...],
    box: tuple[int, ...],
    swizzle: int,
    *,
    force_cu_dtype: int | None = None,
) -> _AlignedTensorMap:
    descriptor = _AlignedTensorMap()
    args = [
        descriptor.ptr,
        dtype,
        rank,
        ctypes.c_void_p(int(tensor.data_ptr())),
        *dims,
        *strides,
        *box,
        *(1 for _ in range(rank)),
        0,
        swizzle,
        2,
        0,
    ]
    if force_cu_dtype is not None:
        args.append(force_cu_dtype)
    tvm_ffi.get_global_func("runtime.cuTensorMapEncodeTiled")(*args)
    return descriptor


def _build_tirx_tensor_maps(data: dict[str, Any]) -> tuple[Any, Any, Any]:
    config: TF32HCPrenormGemmConfig = data["config"]
    block_swizzled_bk = min(config.block_k * 4, 128) // 4
    if config.num_splits == 1:
        d_map = _encode_tensor_map(
            "float32",
            2,
            data["d_tirx"],
            (config.n, config.m),
            (config.n * 4,),
            (config.block_n, config.block_m),
            3,
        )
    else:
        d_map = _encode_tensor_map(
            "float32",
            3,
            data["d_tirx"],
            (config.n, config.m, config.num_splits),
            (config.n * 4, config.m * config.n * 4),
            (config.block_n, config.block_m, 1),
            3,
        )
    b_map = _encode_tensor_map(
        "float32",
        2,
        data["b"],
        (config.k, config.n),
        (config.k * 4,),
        (block_swizzled_bk, config.block_n),
        3,
        force_cu_dtype=11,
    )
    a_map = _encode_tensor_map(
        "bfloat16",
        2,
        data["a"],
        (config.k, config.m),
        (config.k * 2,),
        (config.block_k, config.block_m),
        3,
    )
    return a_map, b_map, d_map


def get_kernel(*, backend_config=None, enable_pdl=True, **kwargs: Any):
    config = _make_config(**kwargs)
    return _make_kernel(
        **asdict(config), enable_pdl=enable_pdl, backend_config=backend_config
    ).func


def _compile_tirx_tf32_hc_for_config(
    *,
    m: int,
    n: int,
    k: int,
    num_splits: int,
    seed: int,
    num_sms: int,
    backend_config=None,
) -> Any:
    from tirx_kernels.runner import cuda_target

    target = cuda_target(backend_config=backend_config)
    kernel = get_kernel(
        m=m,
        n=n,
        k=k,
        num_splits=num_splits,
        seed=seed,
        num_sms=num_sms,
        backend_config=backend_config,
    )
    return tvm_tirx.tirx.compile(
        tvm_tirx.IRModule({"main": kernel}), target=target, pipeline="tirx"
    )


_compile_tirx_tf32_hc_for_config = cache_backend_config(
    _compile_tirx_tf32_hc_for_config
)


def _compile_tirx_tf32_hc_key(
    config: TF32HCPrenormGemmConfig,
) -> tuple[tuple[str, Any], ...]:
    return tuple(asdict(config).items())


def _compile_tirx_tf32_hc(
    config: TF32HCPrenormGemmConfig, *, backend_config=None
) -> Any:
    compile_kwargs = asdict(config)
    return _compile_tirx_tf32_hc_for_config(
        **compile_kwargs, backend_config=backend_config
    )


def _run_tirx_with_tensor_maps(
    data: dict[str, Any], executable: Any, tensor_maps: tuple[Any, Any, Any]
) -> tuple[torch.Tensor, torch.Tensor]:
    config: TF32HCPrenormGemmConfig = data["config"]
    executable.mod(
        config.m,
        data["a"].view(-1),
        data["b"].view(-1),
        data["d_tirx"].view(-1),
        data["sqr_tirx"].view(-1),
        *(tensor_map.ptr for tensor_map in tensor_maps),
    )
    return data["d_tirx"], data["sqr_tirx"]


def _launch_tirx_hc(
    data: dict[str, Any], *, backend_config=None
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_tirx_with_tensor_maps(
        data,
        _compile_tirx_tf32_hc(data["config"], backend_config=backend_config),
        _build_tirx_tensor_maps(data),
    )


def _run_deepgemm_hc(data: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    config: TF32HCPrenormGemmConfig = data["config"]
    data["deep_gemm"].tf32_hc_prenorm_gemm(
        data["a"],
        data["b"],
        data["d_deepgemm"],
        data["sqr_deepgemm"],
        num_splits=None if config.num_splits == 1 else config.num_splits,
    )
    return data["d_deepgemm"], data["sqr_deepgemm"]


def _final_outputs(
    d: torch.Tensor, sqr_sum: torch.Tensor, config: TF32HCPrenormGemmConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    if config.num_splits == 1:
        return d, sqr_sum
    return d.sum(dim=0), sqr_sum.sum(dim=0)


def _calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.double()
    y = y.double()
    denominator = (x * x + y * y).sum()
    if denominator == 0:
        return 0.0
    sim = 2 * (x * y).sum() / denominator
    return float((1 - sim).item())


def _assert_correct(
    data: dict[str, Any], d: torch.Tensor, sqr_sum: torch.Tensor, *, name: str
) -> float:
    config: TF32HCPrenormGemmConfig = data["config"]
    final_d, final_sqr = _final_outputs(d, sqr_sum, config)
    diff = max(
        _calc_diff(final_d, data["reference_d"]),
        _calc_diff(final_sqr, data["reference_sqr"]),
    )
    if diff >= _TEST_DIFF_THRESHOLD:
        raise AssertionError(f"{name} diff {diff:.10g} >= {_TEST_DIFF_THRESHOLD}")
    return diff


def _assert_correct_case(
    case: TF32HCBenchCase, d: torch.Tensor, sqr_sum: torch.Tensor, *, name: str
) -> float:
    final_d, final_sqr = _final_outputs(d, sqr_sum, case.config)
    diff = max(
        _calc_diff(final_d, case.reference_d), _calc_diff(final_sqr, case.reference_sqr)
    )
    if diff >= _TEST_DIFF_THRESHOLD:
        raise AssertionError(f"{name} diff {diff:.10g} >= {_TEST_DIFF_THRESHOLD}")
    return diff


def run_test(*, backend_config=None, **kwargs: Any) -> None:
    data = prepare_data(**kwargs)
    deepgemm_d, deepgemm_sqr = _run_deepgemm_hc(data)
    torch.cuda.synchronize()
    # Library-anchored: the torch ref is a yardstick, not the arbiter --
    # DeepGEMM's own diff on the same inputs bounds what TIRx must achieve.
    deepgemm_diff = _assert_correct(data, deepgemm_d, deepgemm_sqr, name="DeepGEMM")
    tirx_d, tirx_sqr = _launch_tirx_hc(data, backend_config=backend_config)
    torch.cuda.synchronize()
    tirx_diff = _assert_correct(data, tirx_d, tirx_sqr, name="TIRx")
    if tirx_diff > max(deepgemm_diff, _TEST_DIFF_THRESHOLD):
        raise AssertionError(
            f"TIRx diff {tirx_diff:.10g} is worse than DeepGEMM diff {deepgemm_diff:.10g}"
        )


def _make_bench_case(config_kwargs: dict[str, Any]) -> TF32HCBenchCase:
    data = prepare_data(**config_kwargs)
    return TF32HCBenchCase(
        config=data["config"],
        deep_gemm=data["deep_gemm"],
        a=data["a"],
        b=data["b"],
        d_deepgemm=data["d_deepgemm"],
        sqr_deepgemm=data["sqr_deepgemm"],
        d_tirx=data["d_tirx"],
        sqr_tirx=data["sqr_tirx"],
        reference_d=data["reference_d"],
        reference_sqr=data["reference_sqr"],
        tensor_maps=_build_tirx_tensor_maps(data),
    )


def _bench_tirx_case(
    case: TF32HCBenchCase, executable: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    executable.mod(
        case.config.m,
        case.a.view(-1),
        case.b.view(-1),
        case.d_tirx.view(-1),
        case.sqr_tirx.view(-1),
        *(tensor_map.ptr for tensor_map in case.tensor_maps),
    )
    return case.d_tirx, case.sqr_tirx


def _bench_deepgemm_case(case: TF32HCBenchCase) -> tuple[torch.Tensor, torch.Tensor]:
    case.deep_gemm.tf32_hc_prenorm_gemm(
        case.a,
        case.b,
        case.d_deepgemm,
        case.sqr_deepgemm,
        num_splits=None if case.config.num_splits == 1 else case.config.num_splits,
    )
    return case.d_deepgemm, case.sqr_deepgemm


def prepare_bench(*, backend_config=None, **kwargs: Any):
    """Compile the hardware-profile specialization before GPU assignment."""
    from tirx_kernels.runner import hardware_num_sms, prepared_gpu_benchmark

    config = _make_config(**kwargs)
    runtime_config = TF32HCPrenormGemmConfig(
        **{**asdict(config), "num_sms": hardware_num_sms(config.num_sms)}
    )
    executable = _compile_tirx_tf32_hc(runtime_config, backend_config=backend_config)
    return prepared_gpu_benchmark(
        run_gpu,
        {"config": dict(kwargs), "executable": executable},
        backend_config=backend_config,
    )


def run_gpu(prepared, *, backend_config=None, **kwargs: Any) -> dict[str, Any]:
    from tirx_kernels.runner import bench

    kwargs = {**prepared["config"], **kwargs}
    timer = kwargs.pop("timer", None)  # None inherits the global default (proton)
    warmup = kwargs.pop("warmup", None)
    repeat = kwargs.pop("repeat", None)
    _rounds = kwargs.pop("rounds", 1)
    _cooldown_s = kwargs.pop("cooldown_s", 1.0)
    config_kwargs = dict(kwargs)
    executable = prepared["executable"]

    # Allocate inputs once, outside the timed region (Triton-standard pure launch).
    case = _make_bench_case(config_kwargs)

    # Correctness gate for our kernel before timing (preserves the tirx half of
    # the old validate_case; the deepgemm reference is trusted).
    tirx_d, tirx_sqr = _bench_tirx_case(case, executable)
    torch.cuda.synchronize()
    tirx_diff = _assert_correct_case(case, tirx_d, tirx_sqr, name="TIRx")

    funcs = {"tirx": lambda: _bench_tirx_case(case, executable)}

    def _deepgemm():
        return lambda: _bench_deepgemm_case(case)

    references = {"deepgemm": _deepgemm}

    result = bench(
        funcs,
        warmup=warmup,
        repeat=repeat,
        timer=timer,
        references=references,
        rounds=_rounds,
        cooldown_s=_cooldown_s,
    )
    result["tirx_diff"] = tirx_diff
    result["max_diff"] = tirx_diff
    return result


def run_bench(*, backend_config=None, **kwargs: Any) -> dict[str, Any]:
    protocol = {
        name: kwargs.pop(name)
        for name in ("warmup", "repeat", "timer", "rounds", "cooldown_s")
        if name in kwargs
    }
    return prepare_bench(**kwargs, backend_config=backend_config).run_gpu(**protocol)


__all__ = [
    "CONFIGS",
    "DEEPGEMM_TEST_COVERAGE",
    "KERNEL_META",
    "TF32HCPrenormGemmConfig",
    "get_kernel",
    "prepare_data",
    "run_bench",
    "run_test",
]
