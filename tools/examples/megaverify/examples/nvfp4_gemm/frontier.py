# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""NVFP4 GEMM frontiers: every configuration of the original at a small persistent shape, and its own shapes."""

import contextlib

import numpy as np

from examples.example import Defect, Example, Fault, covering, without_after_fence, warned

_PROGRAM = __import__("pathlib").Path(__file__).with_name("program.py")
from . import program
from tirx_kernels.gemm import nvfp4_gemm as original

_SIZES = tuple(config["M"] for config in original.CONFIGS)


def case(label, m, n, k, like=None, sms=None):
    """``M x N x K`` with the configuration of the tuned shape ``like`` (None: the default one) on ``sms`` CTAs."""
    result = {"label": label, "M": m, "N": n, "K": k}
    if like is not None:
        result["like"] = like
    if sms is not None:
        result["sms"] = sms
    return result


def config(case):
    like = case.get("like")
    if like is None and "sms" not in case:
        return original._shape_config(case["M"], case["N"], case["K"])
    base = original._shape_config(*(like,) * 3) if like else dict(original._DEFAULTS)
    return {**base, **({"SM_COUNT": case["sms"]} if "sms" in case else {})}


@contextlib.contextmanager
def configured(case):
    """The case's configuration in the original's table (program.py reads the same table) while a kernel or its
    TensorMaps are built."""
    shape = (case["M"], case["N"], case["K"])
    real = shape in original.TIRX_CONFIGS
    if real and "like" not in case and "sms" not in case:
        yield
        return
    if real:
        raise ValueError(f"{case['label']}: a tuned shape keeps its own configuration")
    original.TIRX_CONFIGS[shape] = config(case)
    try:
        yield
    finally:
        del original.TIRX_CONFIGS[shape]


# One or two clusters, at least three tiles per cluster (the one accumulator stage used three times), 6 K tiles a
# tile over 4-5 ring stages: every stage and the accumulator are reused. 1024: CTA_N 64 (the leader multicasts scale
# B), overlap; 2048: CTA_N 128, overlap; 4096: no overlap; 8192/16384: EPI_TILE 16, 4 stages, L2 groups 1/12 (two
# clusters of 3 tiles); default: EPI_TILE 64, overlap.
_SMALL = (
    case("like1024_sms2", 512, 512, 1536, like=1024, sms=2),
    case("like2048_sms2", 512, 512, 1536, like=2048, sms=2),
    case("like4096_sms2", 512, 512, 1536, like=4096, sms=2),
    case("like8192_sms4", 512, 768, 1536, like=8192, sms=4),
    case("like16384_sms4", 512, 768, 1536, like=16384, sms=4),
    case("default_sms2", 512, 512, 1536, sms=2),
    case("like1024_sms10_uneven", 512, 768, 1536, like=1024, sms=10),
    # Two tiles on four clusters: two clusters have no tile (setup, TMEM allocation and teardown only).
    case("default_sms8_idle", 256, 512, 1536, sms=8),
)

# The original's 4096^3 and 8192^3 on their own grids (14 tiles of 32 K tiles a cluster), and 16384^3's per-cluster
# work (56 tiles of 64 K tiles) on one cluster.
_LARGE = tuple(case(f"{s}x{s}x{s}", s, s, s) for s in (4096, 8192)) + (
    case("like16384_sms2_56_tiles", 1792, 2048, 16384, like=16384, sms=2),)
# 16384^3 on its own grid: MK 275-325 s.
_PRESSURE = (case("pressure_16384x16384x16384", 16384, 16384, 16384),)

_COST = tuple({**case(f"cost_{s}", s, s, s), "series": "MNK", "size": s} for s in (1024, 2048, 4096, 8192))


def _upstream(case):
    """Upstream verdicts on the original (records/nvfp4_gemm/plan.md, defect of the original): Racecheck reports the accumulator race
    wherever a cluster reuses the accumulator; Synccheck, without the overlapped epilogue, a tmem_pipe.full wait
    overtaken by the next generation. The marker-erased program is clean."""
    if case["label"] not in _REUSED:
        return {}
    expected = {"racecheck": "error"}
    if not config(case)["OVERLAP_EPI"]:
        expected["synccheck"] = "error"
    if case["label"] == "8192x8192x8192":
        expected["synccheck-port"] = "incomplete"
    return expected


# The frontiers on which a cluster reuses the accumulator (1024^3 and 2048^3 give each cluster one tile; upstream is
# clean on both sides there).
_REUSED = ({c["label"] for c in _SMALL} - {"default_sms8_idle"}
           | {"4096x4096x4096", "8192x8192x8192", "like16384_sms2_56_tiles", "pressure_16384x16384x16384"})
_SMALL = tuple({**c, "expected_verdicts": _upstream(c)} for c in _SMALL)
_LARGE = tuple({**c, "expected_verdicts": _upstream(c)} if c["label"] in _REUSED else c for c in _LARGE)
_PRESSURE = tuple({**c, "expected_verdicts": _upstream(c)} for c in _PRESSURE)

_BENCH = tuple(case(c["label"], c["M"], c["N"], c["K"]) for c in original.CONFIGS)

# The original's shapes that, with the frontiers, pressure and benchmark rows, take every value of M, N, K: 1024^3 and
# 2048^3 (example.covering; the benchmark rows are every shape, so the GPU runs each).
_GPU_ONLY = covering(tuple(original.CONFIGS), covered=_SMALL + _LARGE + _PRESSURE)


def _aligned_zeros(size, dtype):
    count = size * np.dtype(dtype).itemsize
    storage = np.zeros(count + 128, dtype=np.uint8)
    offset = (-storage.ctypes.data) % 128
    return storage[offset:offset + count].view(dtype)


def _tensor_map(base, shape, strides, box, dtype, swizzle=None):
    from tirx_harness.numsim.cases import TensorMap  # checker inputs only

    return TensorMap(base=base, dtype=dtype, global_shape=shape, global_strides=strides, box_shape=box,
                     element_strides=(1,) * len(shape), swizzle=swizzle, fill_mode="none").numpy()


def _source_span(first, last):
    """The text of program.py from the line holding ``first`` through the line holding ``last``."""
    source = open(program.__file__).read()
    start = source.index(first)
    start = source.rindex("\n", 0, start) + 1
    end = source.index("\n", source.index(last, start)) + 1
    return source[start:end]


def _overlap_release_at_source():
    """The overlap epilogue's release back at the original's place (right after warp 4's own wait::ld, before any
    barrier), with every lane's fence kept."""
    old = _source_span("txl.ptx.tcgen05.wait__ld.sync.aligned()\n                        for pair",
                       "release=no == MMA_N // EPI_TILE - 1)")
    new = old.replace("txl.ptx.tcgen05.wait__ld.sync.aligned()\n",
                      "txl.ptx.tcgen05.wait__ld.sync.aligned()\n"
                      "                            txl.ptx.tcgen05.fence__before_thread_sync()\n"
                      "                            release_accumulator()\n", 1)
    new = new.replace("release=no == MMA_N // EPI_TILE - 1)", "release=False)")
    return Fault(old, new, {"like2048_sms2": "error", "like1024_sms2": "error"})


_OVERLAP = ("like1024_sms2", "like2048_sms2", "default_sms2")
_NO_OVERLAP = ("like4096_sms2", "like8192_sms4")

_FAULTS = {
    # ---- the numerical contracts: a computation the separation check cannot see, reported in its Task ----
    "load_b_from_a_box": Fault(
        'txl.address_of(B_tensor_map),\n                    txl.cast(k, "int32"),\n                    txl.cast(b_n, "int32"),',
        'txl.address_of(A_tensor_map),\n                    txl.cast(k, "int32"),\n                    txl.cast(a_m, "int32"),',
        {"default_sms2": {"verdict": "numerical", "pattern": "^Task load "}}),
    "scale_a_from_element_128": Fault(
        "txl.address_of(SFA_tensor_map),\n                    txl.int32(0),",
        "txl.address_of(SFA_tensor_map),\n                    txl.int32(128),",
        {"default_sms2": {"verdict": "numerical", "pattern": "^Task scale "}}),
    "mma_next_block_scales": Fault(
        "sf_linear = ki * sf_mma_k", "sf_linear = (ki + 1) % MMA_K_BLOCKS * sf_mma_k",
        {"default_sms2": {"verdict": "numerical", "pattern": "^Task mma "}}),
    "epilogue_halves_swapped": Fault(
        "reg_bf16_words[pair], reg_f32[pair * 2 + 1], reg_f32[pair * 2]",
        "reg_bf16_words[pair], reg_f32[pair * 2], reg_f32[pair * 2 + 1]",
        {"default_sms2": {"verdict": "numerical", "pattern": "^Task epilogue "}}),
    # The accumulator repair undone piece by piece (records/nvfp4_gemm/plan.md).
    "release_at_source_overlap": _overlap_release_at_source(),
    "release_at_source_no_overlap": Fault(
        "                    txl.cuda.warpgroup_sync(1)\n                    release_accumulator()\n",
        "                    release_accumulator()\n                    txl.cuda.warpgroup_sync(1)\n",
        {c: "error" for c in _NO_OVERLAP}),
    "no_release_fence_overlap": warned(Fault(
        "                if release:\n                    txl.ptx.tcgen05.fence__before_thread_sync()\n",
        "",
        {c: "error" for c in _OVERLAP}), 'W-tcgen'),
    "no_release_fence_no_overlap": warned(Fault(
        "                    txl.ptx.tcgen05.fence__before_thread_sync()\n                    txl.cuda.warpgroup_sync(1)\n",
        "                    txl.cuda.warpgroup_sync(1)\n",
        {c: "error" for c in _NO_OVERLAP}), 'W-tcgen'),
    "no_fence_after_tmem_full": without_after_fence(
        _PROGRAM, "owns=accumulator(R))", {"like2048_sms2": "warning", "like4096_sms2": "warning"}),
    # The teardown repair undone: the original's CTA-scope arrive.
    # The original's own synchronization, each removed where the frontiers execute it.
    "no_ab_free_wait": Fault(
        "                mk.take(smem_free, stage, at=(tma_cur.stage, tma_cur.phase), owns=ab_stage(stage))\n",
        "",
        {"like2048_sms2": "error"}),
    "no_tile_full_wait": Fault(
        "                    mk.take(tile_full, stage, at=(mma_smem.stage, mma_smem.phase), owns=ab_stage(stage, R, cta_pair))\n",
        "",
        {"like2048_sms2": "error"}),
    "no_ring_read_wait": Fault(
        "                txl.ptx.cp.async_.bulk.wait_group.read(WB_PIPE_DEPTH - 1)\n",
        "",
        {"like2048_sms2": "error", "like8192_sms4": "error"}),
    "no_staging_barrier": Fault(
        "                regs_to_smem(reg_bf16_words, chunk_index, fragment_cols)\n                txl.cuda.warpgroup_sync(1)\n",
        "                regs_to_smem(reg_bf16_words, chunk_index, fragment_cols)\n",
        {"like2048_sms2": "error", "like4096_sms2": "error"}),
    "no_store_proxy_fence": Fault(
        "                    txl.ptx.fence.proxy.async_.shared__cta()\n",
        "",
        {"like2048_sms2": "error"}),
    "no_teardown_wait": Fault(
        "            txl.cuda.mbarrier_wait_acquire_cluster(tmem_finished.ptr_to([0]), 0)\n",
        "",
        {"like2048_sms2": "error", "like4096_sms2": "error", "default_sms8_idle": "error"}),
    # The pair meets once after the barrier init: without it the peer's TMA and commits reach uninitialized barriers.
    "no_cluster_init_barrier": Fault(
        "        txl.ptx.barrier.cluster.arrive.release.aligned()\n        txl.ptx.barrier.cluster.wait.acquire()\n",
        "",
        {"like2048_sms2": "error", "like1024_sms2": "error"}),
}


class Nvfp4Gemm(Example):
    original, program = original, program
    meta = frozenset({"like", "sms"})
    small = _SMALL
    large = _LARGE
    pressure = _PRESSURE
    gpu_only = _GPU_ONLY
    cost = _COST
    bench = _BENCH
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/nvfp4_gemm/plan.md).
    defects = (
        Defect("tmem_empty released before warps 5-7 finish their tcgen05.ld", kind="async", ptx="9.7.17.8.5",
               control="release_at_source_overlap", upstream="racecheck"),
        Defect("no tcgen05.fence::before_thread_sync before the accumulator release", kind="tcgen05",
               ptx="9.7.17.6.4.4", control="no_release_fence_no_overlap", upstream="racecheck"),
        Defect("no tcgen05.fence::after_thread_sync after the tmem_full and tmem_empty waits", kind="tcgen05",
               ptx="9.7.17.6.4.4", control="no_fence_after_tmem_full"),
        Defect("tmem_empty arrive from CTA 1 at .cta scope", kind="scope", ptx="8.7", control=None),
        Defect("tmem_finished teardown arrive at .cta scope before the pair's dealloc", kind="lifetime",
               ptx="9.7.17.7.1", control=None),
    )

    def get_kernel(self, module, case):
        with configured(case):
            return module.get_kernel(case["M"], case["N"], case["K"], backend_config=self.backend)

    def checker_inputs(self, case):
        m, n, k = case["M"], case["N"], case["K"]
        cfg = config(case)
        cta_m, cta_n, cta_k, epi = cfg["CTA_M"], cfg["CTA_N"], cfg["CTA_K"], cfg["EPI_TILE"]
        # Random e2m1 pairs and ue4m3 scales 0.5, 1 or 2: every product sum is exact in float32 (the numerical
        # contracts compare exactly).
        rng = np.random.default_rng(0)
        a = _aligned_zeros(m * k // 2, np.uint8)
        b = _aligned_zeros(n * k // 2, np.uint8)
        sfa = _aligned_zeros(m * k // 32, np.uint16)
        sfb = _aligned_zeros(n * k // 32, np.uint16)
        for packed in (a, b):
            packed[:] = rng.integers(0, 256, packed.size, dtype=np.uint8)
        for scales in (sfa, sfb):
            scales.view(np.uint8)[:] = rng.choice(np.array([0x30, 0x38, 0x40], np.uint8), scales.size * 2)
        d = _aligned_zeros(m * n, np.uint16)
        return {
            "A_tensor_map": _tensor_map(a, (k // 2, m), (k // 2,), (cta_k // 2, cta_m), "uint8", "128B"),
            "B_tensor_map": _tensor_map(b, (k // 2, n), (k // 2,), (cta_k // 2, cta_n), "uint8", "128B"),
            "SFA_tensor_map": _tensor_map(sfa, (256, k // 64, m // 128), (512, k * 8), (256, 4, 1), "uint16"),
            "SFB_tensor_map": _tensor_map(sfb, (256, k // 64, n // 128), (512, k * 8), (256, 4, 1), "uint16"),
            "D_tensor_map": _tensor_map(d, (n, m), (n * 2,), (epi, cta_m), "bfloat16",
                                        {16: "32B", 32: "64B", 64: "128B"}[epi]),
            "alpha": np.ones(1, dtype=np.float32),
        }




EXAMPLE = Nvfp4Gemm()
