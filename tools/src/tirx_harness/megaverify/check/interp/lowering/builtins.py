"""A ``pure`` helper must have no effects: pure operands of ``?:``, ``&&`` and
``||`` are evaluated on every lane."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Helper:
    roles: str
    kind: str = "pure"


def _p(roles: str = "a*") -> Helper:
    return Helper(roles, "pure")


def _s(roles: str = "a*") -> Helper:
    return Helper(roles, "special")


HELPERS: dict[str, Helper] = {
    "tirx.cuda.mbarrier_wait": _s("vv"),
    "tirx.cuda.mbarrier_wait_acquire_cluster": _s("vv"),
    "tirx.cuda.cta_sync": _s(""),
    "tirx.cuda.warp_sync": _s("a*"),
    "tirx.cuda.warpgroup_sync": _s("v"),
    "tirx.cuda.cluster_sync": _s(""),
    "tirx.cuda.grid_sync": _s(""),
    "tirx.cuda.syncthreads_and": _s("v"),
    "tirx.cuda.syncthreads_or": _s("v"),
    "tirx.gpu_storage_sync": _s("a*"),
    "tirx.cuda.thread_fence": _s(""),
    "tirx.cuda.elect_sync": _s("a*"),
    "tirx.cuda.__shfl_sync": _s("vvvv"),
    "tirx.cuda.__shfl_up_sync": _s("vvvv"),
    "tirx.cuda.__shfl_down_sync": _s("vvvv"),
    "tirx.cuda.__shfl_xor_sync": _s("vvvv"),
    "tirx.gpu_warp_shuffle": _s("vvvvv"),
    "tirx.gpu_warp_shuffle_up": _s("vvvvv"),
    "tirx.gpu_warp_shuffle_down": _s("vvvvv"),
    "tirx.gpu_warp_shuffle_xor": _s("vvvvv"),
    "tirx.cuda.ballot_sync": _s("vv"),
    "tirx.cuda.any_sync": _s("vv"),
    "tirx.cuda.__activemask": _s(""),
    "tirx.gpu_warp_activemask": _s(""),
    "tirx.cuda.reduce_add_sync_u32": _s("vv"),
    "tirx.cuda.reduce_min_sync_u32": _s("vv"),
    "tirx.cuda.warp_reduce": _s("vsv"),
    "tirx.cuda.cta_reduce": _s("vsvv"),
    "tirx.cuda.atomic_add": _s("vv"),
    "tirx.cuda.atomic_cas": _s("vvv"),
    "tirx.cuda.cvta_generic_to_shared": _s("v"),
    "tirx.cuda.smem_addr_from_uint64": _s("v"),
    "tirx.cuda.float22half2": _s("vv"),
    "tirx.cuda.float8tohalf8": _s("vv"),
    "tirx.cuda.half8tofloat8": _s("vv"),
    "tirx.cuda.thread_rank": _s(""),
    "tirx.cuda.clock64": _s(""),
    "tirx.cuda.mov_sreg": _s("va"),
    "tirx.cuda.nano_sleep": _s("v"),
    "tirx.cuda.printf": _s("a*"),
    "tirx.cuda.iket_mark": _s("a*"),
    "tirx.cuda.iket_range_start": _s("a*"),
    "tirx.cuda.iket_range_end": _s("a*"),
    "tirx.cuda.iket_range_push": _s("a*"),
    "tirx.cuda.iket_range_pop": _s(""),
    "tirx.cuda.iket_sentinel_token": _s("a*"),
    "tirx.cuda.iket_official_event": _s("a*"),
    "tirx.cuda.trap_when_assert_failed": _s("v"),
    "tirx.cuda.wait_until": _s("a*"),
    "tirx.cuda.get_tmem_addr": _p("vvv"),
    "tirx.cuda.tcgen05_encode_matrix_descriptor": _p("oa*"),
    "tirx.cuda.tcgen05_encode_instr_descriptor": _s("o"),
    "tirx.cuda.tcgen05_encode_instr_descriptor_block_scaled": _s("o"),
    "tirx.cuda.runtime_instr_desc": _p("xv"),
    "tirx.cuda.make_float2": _p("vv"),
    "tirx.cuda.float2_x": _p("v"),
    "tirx.cuda.float2_y": _p("v"),
    "tirx.cuda.uint_as_float": _p("v"),
    "tirx.cuda.float_as_uint": _p("v"),
    "tirx.cuda.ffs_u32": _p("v"),
    "tirx.cuda.float22bfloat162_rn": _p("vv"),
    "tirx.cuda.float22bfloat162_rn_from_float2": _p("v"),
    "tirx.cuda.bfloat1622float2": _p("v"),
    "tirx.cuda.hmin2": _p("vv"),
    "tirx.cuda.hmax2": _p("vv"),
    "tirx.cuda.fmul2_rn": _p("vv"),
    "tirx.cuda.fadd2_rn": _p("vv"),
    "tirx.cuda.fdividef": _p("vv"),
    "tirx.cuda.fp8x4_e4m3_from_float4": _p("vvvv"),
    "tirx.cuda.half2float": _p("v"),
    "tirx.cuda.bfloat162float": _p("v"),
    "prim.log1p": _p("v"),
    "prim.sigmoid": _p("v"),
    "prim.exp10": _p("v"),
    "prim.log10": _p("v"),
    "prim.erf": _p("v"),
    "prim.nearbyint": _p("v"),
}

UNARY_OPS: dict[str, str] = {
    "prim.exp": "Exp",
    "prim.exp2": "Exp2",
    "prim.log": "Log",
    "prim.log2": "Log2",
    "prim.sqrt": "Sqrt",
    "prim.rsqrt": "Rsqrt",
    "prim.fabs": "Abs",
    "prim.sin": "Sin",
    "prim.cos": "Cos",
    "prim.tanh": "Tanh",
    "prim.popcount": "Popcount",
    "prim.clz": "Clz",
    "prim.floor": "Floor",
    "prim.ceil": "Ceil",
    "prim.round": "Round",
    "prim.trunc": "Trunc",
    "prim.isnan": "IsNan",
}


def role(roles: str, position: int) -> str:
    if roles.endswith("*"):
        fixed = roles[:-2]
        return fixed[position] if position < len(fixed) else roles[-2]
    return roles[position] if position < len(roles) else "?"


__all__ = ["HELPERS", "UNARY_OPS", "Helper", "role"]
