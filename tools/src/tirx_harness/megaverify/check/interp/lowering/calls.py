from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from tvm_ffi import structural_equal, structural_visit

from tvm_tirx import ir

from . import builtins, dtypes, ptx_decode
from . import program_builder as pb
from .dtypes import dtype_of, handle, int32, int_value, op_name, string_value, type_key
from .memory import RegArray, _Unsupported
from .ptx_lower import SCOPES, lower_ptx

WARPS_PER_WARPGROUP = 4

if TYPE_CHECKING:
    from .ir_walk import Lowerer


_SREGS = {
    "laneid": "LaneId",
    "warpid": "WarpInCta",
    "smid": "SmId",
    "locality_domain_id": "LocalityDomainId",
    "nsmid": "NSmId",
    "gridid": "GridId",
    "clock": "Clock",
    "clock64": "Clock64",
    "globaltimer": "GlobalTimer",
    "lanemask_eq": "LaneMaskEq",
    "lanemask_lt": "LaneMaskLt",
    "lanemask_le": "LaneMaskLe",
    "lanemask_gt": "LaneMaskGt",
    "lanemask_ge": "LaneMaskGe",
    "cluster_ctarank": "ClusterCtaRank",
    "cluster_nctarank": "ClusterNCtaRank",
    "dynamic_smem_size": "DynamicSmemSize",
    "total_smem_size": "TotalSmemSize",
    "nwarpid": "NWarpId",
}
_SREG_AXIS = {
    "tid": "Tid",
    "ntid": "NTid",
    "ctaid": "CtaId",
    "nctaid": "NCtaId",
    "clusterid": "ClusterId",
    "nclusterid": "NClusterId",
    "cluster_ctaid": "ClusterCtaId",
    "cluster_nctaid": "ClusterNCtaId",
}

_PURE_STRUCTURAL = frozenset({"tirx.reinterpret", "prim.if_then_else", "prim.likely"})


class CallsMixin:
    def call(self: Lowerer, node: Any) -> pb.Operand | None:
        name = op_name(node)
        if name.startswith("tirx.ptx.") and ptx_decode.is_table_op(name):
            lower_ptx(self, node)
            return None
        unary = builtins.UNARY_OPS.get(name)
        if unary is not None:
            ty = self.ty(dtypes.dtype_of(node), node)
            value = self.cast_to(self.expr(node.args[0]), ty)
            dst = self.builder.reg(ty, uniform=self.is_uniform(value))
            self.builder.emit("Unary", op=unary, ty=ty, dst=dst, a=value)
            return dst
        structural = getattr(self, "call_" + name.replace(".", "_"), None)
        helper = builtins.HELPERS.get(name)
        if structural is not None and (helper is None or helper.kind == "special"):
            result: pb.Operand | None = structural(node)
            return result
        if helper is not None and helper.kind == "pure":
            return self.pure_helper(node, name, helper.roles)
        raise _Unsupported(node, f"builtin {name}")

    def nvshmem_context(self: Lowerer, node: Any) -> tuple[int, int]:
        if self.nvshmem is None:
            raise _Unsupported(
                node,
                "NVSHMEM queries require explicit execution_context with nvshmem_rank and "
                "nvshmem_npes",
            )
        return self.nvshmem

    def call_tirx_nvshmem_my_pe(self: Lowerer, node: Any) -> pb.Operand:
        return self.const(dtype_of(node), self.nvshmem_context(node)[0])

    def call_tirx_nvshmem_n_pes(self: Lowerer, node: Any) -> pb.Operand:
        return self.const(dtype_of(node), self.nvshmem_context(node)[1])

    def call_tirx_call_extern(self: Lowerer, node: Any) -> pb.Operand:
        name = string_value(node.args[0]) if node.args else None
        if name != "nvshmem_ptr" or len(node.args) != 3:
            raise _Unsupported(node, f"call_extern {name!r}")
        # nvshmem_ptr(p, pe): the executing PE's own symmetric address is `p`;
        # another PE's memory is not this launch's (incomplete if a lane asks).
        rank, npes = self.nvshmem_context(node)
        pointer = self.cast_to(self.expr(node.args[1]), pb.Ty("U64"))
        pe = self.cast_to(self.expr(node.args[2]), pb.Ty("S32"))
        other = self.builder.reg(pb.Ty("Pred"))
        self.builder.emit(
            "Compare", op="Ne", ty=pb.Ty("S32"), dst=other, a=pe, b=self.const("int32", rank)
        )
        site = self.site(node)
        reason = f"nvshmem_ptr to another PE: only the executing PE {rank} of {npes} is modeled"
        self.builder.guarded(
            other,
            lambda: self.builder.emit("Unsupported", site=site, reason=self.builder.string(reason)),
            site=site,
        )
        result = self.builder.reg(pb.Ty("U64"))
        self.builder.emit("Mov", dst=result, src=pointer)
        return result

    def call_tirx_call_pure_extern(self: Lowerer, node: Any) -> pb.Operand:
        name = string_value(node.args[0]) if node.args else None
        if name is None:
            raise _Unsupported(node, "call_pure_extern needs a literal function name")
        if not getattr(self, "marker_reads", False):
            raise _Unsupported(node, f"call_pure_extern {name!r} is only supported in MK metadata")
        from tvm_tirx.backend.cuda.script import PTXNamespace

        try:
            chain = PTXNamespace()[name]
        except KeyError:
            raise _Unsupported(
                node, f"call_pure_extern {name!r} names no PTX instruction"
            ) from None
        candidates = [
            (entry, tokens)
            for entry, tokens in object.__getattribute__(chain, "_cands")
            if [o.rw for o in entry.operands] == ["w"] + ["r"] * (len(node.args) - 1)
            and all(o.kind == "reg" for o in entry.operands)
        ]
        if len(candidates) != 1:
            raise _Unsupported(
                node, f"call_pure_extern {name!r} is not one register-to-register PTX instruction"
            )
        entry, tokens = candidates[0]
        dst = self.builder.reg(self.ty(dtypes.dtype_of(node), node))
        op = self.builder.op(pb.OpKey(str(entry.op_name), tuple(t for t in tokens if t)))
        srcs = [self.expr(arg) for arg in node.args[1:]]
        self.builder.emit(
            "Ptx", site=self.site(node), op=op, dsts=[dst], srcs=srcs, pred=None, keep_dst=False
        )
        return dst

    def pure_helper(
        self: Lowerer,
        node: Any,
        name: str,
        roles: str,
        args: list[Any] | None = None,
        extra_mods: tuple[str, ...] = (),
    ) -> pb.Operand | None:
        dsts: list[pb.Reg] = []
        srcs: list[pb.Operand] = []
        mods: list[str] = []
        write_backs = []
        result = None
        result_dtype = dtypes.dtype_of(node)
        if result_dtype:
            result = self.builder.reg(self.ty(result_dtype, node))
            dsts.append(result)
        for position, arg in enumerate(node.args if args is None else args):
            role = builtins.role(roles, position)
            text = string_value(arg)
            if role == "?":
                raise _Unsupported(node, f"{name}: unexpected argument {position}")
            if role == "s" or (role == "a" and text is not None):
                if text is None:
                    raise _Unsupported(
                        node, f"{name}: argument {position} must be a string literal"
                    )
                mods.append(f"arg{position}={text}")
                continue
            if role in "ox" and not self.is_lvalue_ref(arg):
                # A pointer value: read/write through memory around the op.
                element = getattr(getattr(arg, "ty", None), "element_type", None)
                elem_dtype = str(getattr(element, "dtype", "")) if element is not None else ""
                if not elem_dtype or elem_dtype == "void":
                    raise _Unsupported(
                        node, f"{name}: out-parameter {position} has no element type"
                    )
                ty = self.ty(elem_dtype, node)
                addr = self.as_address(self.expr(arg))
                reg = self.builder.reg(ty)
                site = self.site(node, op_name=name)
                if role == "x":
                    self.generic_load(site, ty, reg, addr)
                    srcs.append(reg)
                dsts.append(reg)

                def store_through(
                    reg: pb.Reg = reg, addr: pb.Operand = addr, ty: pb.Ty = ty, site: int = site
                ) -> None:
                    self.generic_store(site, ty, addr, reg)

                write_backs.append(store_through)
                continue
            if role in "ox":
                reg, write_back = self.lvalue_target(arg)
                if role == "x":
                    current = self.expr(arg.args[0])
                    if write_back is not None:
                        self.builder.emit("Mov", dst=reg, src=current)
                    srcs.append(reg)
                dsts.append(reg)
                if write_back is not None:
                    write_backs.append(write_back)
                continue
            srcs.append(self.expr(arg))
        op = self.builder.op(pb.OpKey(name, tuple(mods) + extra_mods))
        self.builder.emit(
            "Ptx",
            site=self.site(node, op_name=name),
            op=op,
            dsts=dsts,
            srcs=srcs,
            pred=None,
            keep_dst=False,
        )
        for write_back in write_backs:
            write_back()
        return result

    def is_lvalue_ref(self: Lowerer, arg: Any) -> bool:
        return (
            type_key(arg) == "ir.Call"
            and op_name(arg) == "tirx.address_of"
            and type_key(arg.args[0]) == "ir.TensorLoad"
        )

    def result_from(self: Lowerer, node: Any, value: pb.Operand) -> pb.Operand:
        dtype = dtypes.dtype_of(node)
        return self.cast_to(value, dtype) if dtype else value

    def full_mask(self: Lowerer) -> pb.Const:
        return self.const("uint32", 0xFFFF_FFFF)

    def generic_load(self: Lowerer, site: int, ty: pb.Ty, dst: pb.Reg, addr: pb.Operand) -> None:
        self.builder.emit(
            "LoadAddr",
            site=site,
            ty=ty,
            dst=dst,
            addr=addr,
            space="Generic",
            sem="Weak",
            scope="Gpu",
            mods=pb.mem_mods(),
        )

    def generic_store(
        self: Lowerer, site: int, ty: pb.Ty, addr: pb.Operand, value: pb.Operand
    ) -> None:
        self.builder.emit(
            "StoreAddr",
            site=site,
            ty=ty,
            addr=addr,
            space="Generic",
            value=value,
            sem="Weak",
            scope="Gpu",
            mods=pb.mem_mods(),
        )

    def call_tirx_address_of(self: Lowerer, node: Any) -> pb.Operand:
        return self.address_of(node)

    def call_tirx_tensor_data_ptr(self: Lowerer, node: Any) -> pb.Operand:
        return self.tensor_data_ptr(node)

    def call_tirx_reinterpret(self: Lowerer, node: Any) -> pb.Operand:
        dtype = dtypes.dtype_of(node)
        reason = _reinterpret_rejection(dtypes.dtype_of(node.args[0]) or "", dtype or "")
        if reason is not None:
            raise _Unsupported(node, f"tirx.reinterpret: {reason}")
        value = self.expr(node.args[0])
        if dtype == "handle":
            return self.as_address(value)
        return self.reinterpret(value, self.ty(dtype, node))

    def call_tirx_ptr_byte_offset(self: Lowerer, node: Any) -> pb.Operand:
        base = self.as_address(self.expr(node.args[0]))
        offset = self.reinterpret(self.cast_to(self.expr(node.args[1]), "int64"), pb.Ty("U64"))
        return self.binary("Add", pb.Ty("U64"), base, offset)

    call_tirx_handle_add_byte_offset = call_tirx_ptr_byte_offset
    call_tirx_ptx_addr = call_tirx_ptr_byte_offset

    def call_tirx_isnullptr(self: Lowerer, node: Any) -> pb.Operand:
        value = self.as_address(self.expr(node.args[0]))
        dst = self.builder.reg(pb.Ty("Pred"), uniform=self.is_uniform(value))
        self.builder.emit(
            "Compare", op="Eq", ty=pb.Ty("U64"), dst=dst, a=value, b=self.const(pb.Ty("U64"), 0)
        )
        return dst

    def call_prim_likely(self: Lowerer, node: Any) -> pb.Operand:
        return self.expr(node.args[0])

    def call_prim_fma(self: Lowerer, node: Any) -> pb.Operand:
        ty = self.ty(dtypes.dtype_of(node), node)
        a, b, c = (self.cast_to(self.expr(x), ty) for x in node.args)
        dst = self.builder.reg(ty, uniform=all(self.is_uniform(v) for v in (a, b, c)))
        self.builder.emit("Ternary", op="Fma", ty=ty, dst=dst, a=a, b=b, c=c)
        return dst

    def call_prim_if_then_else(self: Lowerer, node: Any) -> pb.Operand:
        return self.conditional(node, *node.args)

    def special(self: Lowerer, sreg: Any, uniform: bool) -> pb.Reg:
        reg = self.builder.reg(pb.Ty("S32"), uniform=uniform)
        self.builder.emit("ReadSpecial", dst=reg, sreg=sreg)
        return reg

    def launch_axis(self: Lowerer, node: Any) -> str:
        if not node.args:
            return "X"
        axis = string_value(node.args[0])
        if axis not in ("x", "y", "z"):
            raise _Unsupported(node, f"{op_name(node)}: axis must be x, y or z")
        return axis.upper()

    def call_tirx_cuda_block_idx(self: Lowerer, node: Any) -> pb.Operand:
        return self.special({"CtaId": self.launch_axis(node)}, True)

    def call_tirx_cuda_cluster_id(self: Lowerer, node: Any) -> pb.Operand:
        return self.special({"ClusterId": self.launch_axis(node)}, True)

    def call_tirx_cuda_cluster_cta_id(self: Lowerer, node: Any) -> pb.Operand:
        return self.special({"ClusterCtaId": self.launch_axis(node)}, True)

    def call_tirx_cuda_thread_idx(self: Lowerer, node: Any) -> pb.Operand:
        return self.special({"Tid": self.launch_axis(node)}, False)

    def call_tirx_cuda_grid_dim(self: Lowerer, node: Any) -> pb.Operand:
        return self.special({"NCtaId": self.launch_axis(node)}, True)

    def call_tirx_cuda_cluster_dim(self: Lowerer, node: Any) -> pb.Operand:
        return self.special({"ClusterNCtaId": self.launch_axis(node)}, True)

    def call_tirx_cuda_block_dim(self: Lowerer, node: Any) -> pb.Operand:
        return self.special({"NTid": self.launch_axis(node)}, True)

    def call_tirx_cuda_cta_pair_id(self: Lowerer, node: Any) -> pb.Operand:
        rank = self.special("ClusterCtaRank", True)
        return self.binary("FloorMod", "int32", rank, self.const("int32", 2))

    def call_tirx_cuda_warp_id(self: Lowerer, node: Any) -> pb.Operand:
        return self.special("WarpInCta", True)

    def call_tirx_cuda_warpgroup_id(self: Lowerer, node: Any) -> pb.Operand:
        return self.special("WarpgroupInCta", True)

    def call_tirx_cuda_warp_in_warpgroup(self: Lowerer, node: Any) -> pb.Operand:
        warp = self.special("WarpInCta", True)
        return self.binary("FloorMod", "int32", warp, self.const("int32", WARPS_PER_WARPGROUP))

    def call_tirx_cuda_lane_id(self: Lowerer, node: Any) -> pb.Operand:
        return self.special("LaneId", False)

    def call_tirx_cuda_linear_thread_id(self: Lowerer, node: Any) -> pb.Operand:
        return self.special("ThreadInCta", False)

    def call_tirx_cuda_thread_in_warpgroup(self: Lowerer, node: Any) -> pb.Operand:
        thread = self.special("ThreadInCta", False)
        return self.binary(
            "FloorMod", "int32", thread, self.const("int32", WARPS_PER_WARPGROUP * 32)
        )

    def read_special(self: Lowerer, node: Any, sreg: Any, ty: pb.Ty) -> pb.Operand:
        dst = self.builder.reg(ty)
        self.builder.emit("ReadSpecial", dst=dst, sreg=sreg)
        return self.result_from(node, dst)

    def call_tirx_cuda_thread_rank(self: Lowerer, node: Any) -> pb.Operand:
        return self.read_special(node, "ThreadInCta", pb.Ty("S32"))

    def call_tirx_cuda_clock64(self: Lowerer, node: Any) -> pb.Operand:
        return self.read_special(node, "Clock64", pb.Ty("U64"))

    def call_tirx_cuda___activemask(self: Lowerer, node: Any) -> pb.Operand:
        return self.read_special(node, "ActiveMask", pb.Ty("U32"))

    call_tirx_gpu_warp_activemask = call_tirx_cuda___activemask

    def call_tirx_cuda_mov_sreg(self: Lowerer, node: Any) -> pb.Operand:
        name = string_value(node.args[1])
        if name is None:
            raise _Unsupported(node, "mov_sreg register name must be a literal")
        name = name.removeprefix("%")
        bits = int(node.args[0].value)
        ty = pb.Ty("U64") if bits == 64 else pb.Ty("U32")
        if name in _SREGS:
            return self.read_special(node, _SREGS[name], ty)
        if name in ("clock_hi", "globaltimer_hi", "globaltimer_lo"):
            clock = self.builder.reg(pb.Ty("U64"))
            self.builder.emit(
                "ReadSpecial",
                dst=clock,
                sreg="Clock64" if name.startswith("clock") else "GlobalTimer",
            )
            value: pb.Operand = clock
            if name.endswith("_hi"):
                value = self.binary("Shr", pb.Ty("U64"), clock, self.const("uint64", 32))
            return self.cast_to(value, dtypes.dtype_of(node) or "uint32")
        base, _, axis = name.partition(".")
        if base in _SREG_AXIS and axis in ("x", "y", "z"):
            return self.read_special(node, {_SREG_AXIS[base]: axis.upper()}, ty)
        raise _Unsupported(node, f"special register %{name}")

    def nop(self: Lowerer, node: Any) -> pb.Operand | None:
        self.builder.emit("Nop", site=self.site(node, op_name=op_name(node)))
        dtype = dtypes.dtype_of(node)
        if dtype:
            return self.const(dtype, 0)
        return None

    call_tirx_cuda_printf = nop
    call_tirx_cuda_iket_mark = nop
    call_tirx_cuda_iket_range_start = nop
    call_tirx_cuda_iket_range_end = nop
    call_tirx_cuda_iket_range_push = nop
    call_tirx_cuda_iket_range_pop = nop
    call_tirx_cuda_iket_sentinel_token = nop
    call_tirx_cuda_iket_official_event = nop
    call_tirx_cuda_nano_sleep = nop

    def call_tirx_cuda_trap_when_assert_failed(self: Lowerer, node: Any) -> None:
        cond = self.cast_to(self.expr(node.args[0]), pb.Ty("Pred"))
        self.builder.emit(
            "Assert",
            site=self.site(node),
            cond=cond,
            msg=self.builder.string("trap_when_assert_failed"),
        )
        return None

    def mbar_wait(self: Lowerer, node: Any, scope: str) -> None:
        addr = self.expr(node.args[0])
        space = "Shared" if self.operand_ty(addr).bits == 32 else "Generic"
        phase = self.cast_to(self.expr(node.args[1]), pb.Ty("U32"))
        self.builder.emit(
            "MbarWait",
            site=self.site(node, op_name=op_name(node)),
            mbar=addr,
            space=space,
            phase=pb.phase_parity(phase),
            sem="Acquire",
            scope=scope,
        )

    def call_tirx_cuda_mbarrier_wait(self: Lowerer, node: Any) -> None:
        self.mbar_wait(node, "Cta")

    def call_tirx_cuda_mbarrier_wait_acquire_cluster(self: Lowerer, node: Any) -> None:
        self.mbar_wait(node, "Cluster")

    def barrier(
        self: Lowerer, node: Any, kind: Any, ident: pb.Operand, count: pb.Operand | None
    ) -> None:
        self.builder.emit(
            "Barrier",
            site=self.site(node, op_name=op_name(node)),
            kind=kind,
            id=ident,
            count=count,
            aligned=True,
        )

    def call_tirx_cuda_cta_sync(self: Lowerer, node: Any) -> None:
        self.barrier(node, "Sync", self.const("uint32", 0), None)

    def call_tirx_gpu_storage_sync(self: Lowerer, node: Any) -> None:
        scope = string_value(node.args[0]) if node.args else "shared"
        if scope not in ("shared", "shared.dyn"):
            raise _Unsupported(node, f"gpu_storage_sync({scope!r})")
        self.barrier(node, "Sync", self.const("uint32", 0), None)

    def call_tirx_cuda_warpgroup_sync(self: Lowerer, node: Any) -> None:
        ident = self.cast_to(self.expr(node.args[0]), pb.Ty("U32"))
        self.barrier(node, "Sync", ident, self.const("uint32", 128))

    def call_tirx_cuda_warp_sync(self: Lowerer, node: Any) -> None:
        mask = (
            self.cast_to(self.expr(node.args[0]), pb.Ty("U32")) if node.args else self.full_mask()
        )
        self.builder.emit("WarpSync", site=self.site(node, op_name=op_name(node)), membermask=mask)

    def call_tirx_cuda_cluster_sync(self: Lowerer, node: Any) -> None:
        site = self.site(node, op_name=op_name(node))
        self.builder.emit("ClusterArrive", site=site, sem="Release", aligned=True)
        self.builder.emit("ClusterWait", site=site, acquire=True, aligned=True)

    def call_tirx_cuda_grid_sync(self: Lowerer, node: Any) -> None:
        self.builder.emit("GridSync", site=self.site(node, op_name=op_name(node)))

    def syncthreads_red(self: Lowerer, node: Any, op: str) -> pb.Operand:
        pred = self.cast_to(self.expr(node.args[0]), pb.Ty("Pred"))
        dst = self.builder.reg(pb.Ty("Pred"))
        self.barrier(
            node,
            {"Red": {"op": op, "pred": pb.opnd(pred), "dst": dst}},
            self.const("uint32", 0),
            None,
        )
        return self.result_from(node, dst)

    def call_tirx_cuda_syncthreads_and(self: Lowerer, node: Any) -> pb.Operand:
        return self.syncthreads_red(node, "And")

    def call_tirx_cuda_syncthreads_or(self: Lowerer, node: Any) -> pb.Operand:
        return self.syncthreads_red(node, "Or")

    def call_tirx_cuda_thread_fence(self: Lowerer, node: Any) -> None:
        self.builder.emit(
            "Fence",
            site=self.site(node, op_name=op_name(node)),
            kind="Thread",
            sem="Sc",
            scope="Gpu",
        )

    def call_tirx_cuda_tcgen05_encode_instr_descriptor(self: Lowerer, node: Any) -> None:
        return self.encode_instr_descriptor(node, block_scaled=False)

    def call_tirx_cuda_tcgen05_encode_instr_descriptor_block_scaled(
        self: Lowerer, node: Any
    ) -> None:
        return self.encode_instr_descriptor(node, block_scaled=True)

    def encode_instr_descriptor(self: Lowerer, node: Any, *, block_scaled: bool) -> None:
        """The block-scaled form's two scale-factor TMEM addresses do not enter
        the encoding and are passed as 0."""
        attrs = node.attrs
        names = ["d_dtype", "a_dtype", "b_dtype"]
        if block_scaled:
            names += ["sfa_dtype", "sfb_dtype"]
        fields = ["M", "N", "K", "trans_a", "trans_b", "n_cta_groups", "neg_a", "neg_b"]
        fields += ["is_sparse"] if block_scaled else ["sat_d", "is_sparse"]
        values = [int(getattr(attrs, f)) for f in fields]
        if block_scaled:
            values = [0, 0, *values]
        args = [
            node.args[0],
            *(ir.StringImm(str(getattr(attrs, n))) for n in names),
            *(int32(v) for v in values),
        ]
        self.pure_helper(node, op_name(node), "oa*", args=args)
        return None

    def call_tirx_mk_fence_release_shared_cta_cluster(self: Lowerer, node: Any) -> None:
        self.builder.emit(
            "Fence", site=self.site(node), kind="ReleaseSharedCta", sem="Release", scope="Cluster"
        )
        return None

    def call_tirx_cuda_elect_sync(self: Lowerer, node: Any) -> pb.Operand:
        mask = (
            self.cast_to(self.expr(node.args[0]), pb.Ty("U32")) if node.args else self.full_mask()
        )
        pred = self.builder.reg(pb.Ty("Pred"))
        self.builder.emit(
            "Elect",
            site=self.site(node, op_name=op_name(node)),
            dst_pred=pred,
            dst_lane=None,
            membermask=mask,
        )
        return self.result_from(node, pred)

    def shfl(
        self: Lowerer, node: Any, mode: str, mask: Any, value: Any, lane: Any, width: Any
    ) -> pb.Operand:
        ty = self.ty(dtypes.dtype_of(node), node)
        src = self.cast_to(self.expr(value), ty)
        lane_op = self.cast_to(self.expr(lane), pb.Ty("U32"))
        width_op = self.cast_to(self.expr(width), pb.Ty("U32"))
        self.check_shfl_width(node, width_op)
        # CUDA: c = ((32 - width) << 8) | (up ? 0 : 0x1f)
        segment = self.binary(
            "Shl",
            pb.Ty("U32"),
            self.binary("Sub", pb.Ty("U32"), self.const("uint32", 32), width_op),
            self.const("uint32", 8),
        )
        clamp = (
            segment
            if mode == "Up"
            else self.binary("Or", pb.Ty("U32"), segment, self.const("uint32", 0x1F))
        )
        dst = self.builder.reg(ty)
        self.builder.emit(
            "Shfl",
            site=self.site(node, op_name=op_name(node)),
            mode=mode,
            ty=ty,
            dst=dst,
            dst_pred=None,
            src=src,
            lane=lane_op,
            clamp=clamp,
            membermask=self.cast_to(self.expr(mask), pb.Ty("U32")),
        )
        return dst

    def check_shfl_width(self: Lowerer, node: Any, width: pb.Operand) -> None:
        message = "invalid warp shuffle selector/width (width must be a power of two in [1, 32])"
        if isinstance(width, pb.Const):
            value = self.builder.program.const_value(width)
            if not (1 <= value <= 32 and value & (value - 1) == 0):
                raise _Unsupported(node, message)
            return
        u32 = pb.Ty("U32")
        minus_one = self.binary("Sub", u32, width, self.const("uint32", 1))
        bad = self.binary(
            "Or",
            u32,
            self.binary("And", u32, width, minus_one),
            self.binary("Shr", u32, minus_one, self.const("uint32", 5)),
        )
        ok = self.builder.reg(pb.Ty("Pred"))
        self.builder.emit("Compare", op="Eq", ty=u32, dst=ok, a=bad, b=self.const("uint32", 0))
        self.builder.emit(
            "Assert",
            site=self.site(node, op_name=op_name(node)),
            cond=ok,
            msg=self.builder.string(message),
        )

    def call_tirx_cuda___shfl_sync(self: Lowerer, node: Any) -> pb.Operand:
        return self.shfl(node, "Idx", *node.args)

    def call_tirx_cuda___shfl_up_sync(self: Lowerer, node: Any) -> pb.Operand:
        return self.shfl(node, "Up", *node.args)

    def call_tirx_cuda___shfl_down_sync(self: Lowerer, node: Any) -> pb.Operand:
        return self.shfl(node, "Down", *node.args)

    def call_tirx_cuda___shfl_xor_sync(self: Lowerer, node: Any) -> pb.Operand:
        return self.shfl(node, "Bfly", *node.args)

    def call_tirx_gpu_warp_shuffle(self: Lowerer, node: Any) -> pb.Operand:
        mask, value, lane, width, _warp_size = node.args
        return self.shfl(node, "Idx", mask, value, lane, width)

    def call_tirx_gpu_warp_shuffle_up(self: Lowerer, node: Any) -> pb.Operand:
        mask, value, lane, width, _warp_size = node.args
        return self.shfl(node, "Up", mask, value, lane, width)

    def call_tirx_gpu_warp_shuffle_down(self: Lowerer, node: Any) -> pb.Operand:
        mask, value, lane, width, _warp_size = node.args
        return self.shfl(node, "Down", mask, value, lane, width)

    def call_tirx_gpu_warp_shuffle_xor(self: Lowerer, node: Any) -> pb.Operand:
        mask, value, lane, width, _warp_size = node.args
        return self.shfl(node, "Bfly", mask, value, lane, width)

    def vote(self: Lowerer, node: Any, mode: str, dst_ty: pb.Ty) -> pb.Operand:
        mask, pred = node.args
        dst = self.builder.reg(dst_ty)
        self.builder.emit(
            "Vote",
            site=self.site(node, op_name=op_name(node)),
            mode=mode,
            dst=dst,
            pred=self.cast_to(self.expr(pred), pb.Ty("Pred")),
            membermask=self.cast_to(self.expr(mask), pb.Ty("U32")),
        )
        return self.result_from(node, dst)

    def call_tirx_cuda_ballot_sync(self: Lowerer, node: Any) -> pb.Operand:
        return self.vote(node, "Ballot", pb.Ty("U32"))

    def call_tirx_cuda_any_sync(self: Lowerer, node: Any) -> pb.Operand:
        return self.vote(node, "Any", pb.Ty("Pred"))

    def redux(self: Lowerer, node: Any, op: str) -> pb.Operand:
        mask, value = node.args
        dst = self.builder.reg(pb.Ty("U32"))
        self.builder.emit(
            "Redux",
            site=self.site(node, op_name=op_name(node)),
            op=op,
            ty=pb.Ty("U32"),
            dst=dst,
            src=self.cast_to(self.expr(value), pb.Ty("U32")),
            membermask=self.cast_to(self.expr(mask), pb.Ty("U32")),
        )
        return self.result_from(node, dst)

    def call_tirx_cuda_reduce_add_sync_u32(self: Lowerer, node: Any) -> pb.Operand:
        return self.redux(node, "Add")

    def call_tirx_cuda_reduce_min_sync_u32(self: Lowerer, node: Any) -> pb.Operand:
        return self.redux(node, "Min")

    def butterfly(self: Lowerer, node: Any, value: pb.Operand, op: str, width: int) -> pb.Operand:
        """``tvm_builtin_cuda_warp_reduce_<op>_<width>``: log2(width) shfl.bfly steps."""
        ty = self.operand_ty(value)
        step = {"sum": "Add", "max": "Max", "min": "Min"}[op]
        site = self.site(node, op_name=op_name(node))
        mask = width >> 1
        while mask > 0:
            shuffled = self.builder.reg(ty)
            self.builder.emit(
                "Shfl",
                site=site,
                mode="Bfly",
                ty=ty,
                dst=shuffled,
                dst_pred=None,
                src=value,
                lane=self.const("uint32", mask),
                clamp=self.const("uint32", 0x1F),
                membermask=self.full_mask(),
            )
            value = self.binary(step, ty, value, shuffled)
            mask >>= 1
        return value

    def reduce_args(
        self: Lowerer, node: Any, op_arg: Any, count_arg: Any, what: str
    ) -> tuple[str, int]:
        op = string_value(op_arg)
        if op not in ("sum", "max", "min"):
            raise _Unsupported(node, f"{what} op {op!r}")
        if type_key(count_arg) != "ir.IntImm":
            raise _Unsupported(node, f"{what} width must be a constant")
        count = int(count_arg.value)
        if count < 1 or count > 32 or count & (count - 1):
            raise _Unsupported(node, f"{what} width {count} is not a power of two in [1, 32]")
        return op, count

    def call_tirx_cuda_warp_reduce(self: Lowerer, node: Any) -> pb.Operand:
        value_arg, op_arg = node.args[0], node.args[1]
        width_arg = node.args[2] if len(node.args) > 2 else None
        op, width = self.reduce_args(
            node, op_arg, width_arg if width_arg is not None else int32(32), "warp_reduce"
        )
        ty = self.ty(dtypes.dtype_of(node), node)
        return self.butterfly(node, self.cast_to(self.expr(value_arg), ty), op, width)

    def call_tirx_cuda_cta_reduce(self: Lowerer, node: Any) -> pb.Operand:
        """``tvm_builtin_cuda_cta_reduce_<op>_<nw>(val, scratch)`` expanded
        (TVM cpp/builtins.py)."""
        value_arg, op_arg, warps_arg, scratch_arg = node.args
        op, num_warps = self.reduce_args(node, op_arg, warps_arg, "cta_reduce")
        dtype = dtypes.dtype_of(node)
        ty = self.ty(dtype, node)
        b = self.builder
        site = self.site(node, op_name=op_name(node))
        scratch = self.as_address(self.expr(scratch_arg))
        value = self.butterfly(node, self.cast_to(self.expr(value_arg), ty), op, 32)
        tid = b.reg(pb.Ty("S32"))
        b.emit("ReadSpecial", dst=tid, sreg="ThreadInCta")
        warp = self.binary("FloorDiv", "int32", tid, self.const("int32", 32))
        lane = self.binary("FloorMod", "int32", tid, self.const("int32", 32))

        def slot(index: pb.Operand) -> pb.Operand:
            return self.binary("Add", pb.Ty("U64"), scratch, self.element_bytes(dtype, index))

        def store(index: pb.Operand, data: pb.Operand) -> None:
            self.generic_store(site, ty, slot(index), data)

        def load(index: pb.Operand, dst: pb.Reg) -> None:
            self.generic_load(site, ty, dst, slot(index))

        def is_zero(x: pb.Operand) -> pb.Reg:
            dst = b.reg(pb.Ty("Pred"))
            b.emit("Compare", op="Eq", ty=pb.Ty("S32"), dst=dst, a=x, b=self.const("int32", 0))
            return dst

        b.guarded(is_zero(lane), lambda: store(warp, value), site=site)
        b.emit(
            "Barrier", site=site, kind="Sync", id=self.const("uint32", 0), count=None, aligned=True
        )
        partial = b.reg(ty)

        def leader_warp() -> None:
            in_range = b.reg(pb.Ty("Pred"))
            b.emit(
                "Compare",
                op="Lt",
                ty=pb.Ty("S32"),
                dst=in_range,
                a=lane,
                b=self.const("int32", num_warps),
            )
            b.guarded(
                in_range,
                lambda: load(lane, partial),
                lambda: b.emit("Mov", dst=partial, src=self.reduce_identity(dtype, op)),
                site=site,
            )
            reduced = self.butterfly(node, partial, op, 32)
            b.guarded(is_zero(lane), lambda: store(self.const("int32", 0), reduced), site=site)

        b.guarded(is_zero(warp), leader_warp, site=site)
        b.emit(
            "Barrier", site=site, kind="Sync", id=self.const("uint32", 0), count=None, aligned=True
        )
        result = b.reg(ty)
        load(self.const("int32", 0), result)
        return result

    def reduce_identity(self: Lowerer, dtype: str, op: str) -> pb.Const:
        if op == "sum":
            return self.const(dtype, 0)
        if dtypes.is_float(dtype):
            return self.const(dtype, float("-inf") if op == "max" else float("inf"))
        # CUDA converts +-INFINITY to the integer type's extreme.
        width = dtypes.bits(dtype)
        if dtypes.is_signed(dtype):
            return self.const(dtype, -(1 << (width - 1)) if op == "max" else (1 << (width - 1)) - 1)
        return self.const(dtype, 0 if op == "max" else (1 << width) - 1)

    def atomic(self: Lowerer, node: Any, op: str) -> pb.Operand:
        args = list(node.args)
        addr = self.as_address(self.expr(args[0]))
        ty = self.ty(dtypes.dtype_of(node), node)
        cmp = self.cast_to(self.expr(args[1]), ty) if op == "Cas" else None
        value = self.cast_to(self.expr(args[-1]), ty)
        dst = self.builder.reg(ty)
        self.builder.emit(
            "Atom",
            site=self.site(node, op_name=op_name(node)),
            op=op,
            ty=ty,
            dst=dst,
            addr=addr,
            space="Generic",
            value=value,
            cmp=cmp,
            sem="Relaxed",
            scope="Gpu",
            ftz=False,
        )
        return dst

    def call_tirx_cuda_atomic_add(self: Lowerer, node: Any) -> pb.Operand:
        return self.atomic(node, "Add")

    def call_tirx_cuda_atomic_cas(self: Lowerer, node: Any) -> pb.Operand:
        return self.atomic(node, "Cas")

    def call_tirx_cuda_cvta_generic_to_shared(self: Lowerer, node: Any) -> pb.Operand:
        src = self.as_address(self.expr(node.args[0]))
        dst = self.builder.reg(self.ty(dtypes.dtype_of(node) or "uint32", node))
        self.builder.emit("Cvta", dst=dst, src=src, space="Shared", to_generic=False)
        return dst

    call_tirx_cuda_smem_addr_from_uint64 = call_tirx_cuda_cvta_generic_to_shared

    def convert_through_memory(
        self: Lowerer, node: Any, src_ty: pb.Ty, dst_ty: pb.Ty, src_first: bool = False
    ) -> None:
        # TVM's signatures differ: `cuda_float22half2(void* dst, void* src)` but
        # `cuda_{half8tofloat8,float8tohalf8}(void* src_addr, void* dst_addr)`.
        first, second = (self.as_address(self.expr(a)) for a in node.args)
        src_ptr, dst_ptr = (first, second) if src_first else (second, first)
        site = self.site(node, op_name=op_name(node))
        loaded = self.builder.reg(src_ty)
        self.generic_load(site, src_ty, loaded, src_ptr)
        converted = self.builder.reg(dst_ty)
        op = self.builder.op(pb.OpKey(op_name(node) + ".value"))
        self.builder.emit(
            "Ptx", site=site, op=op, dsts=[converted], srcs=[loaded], pred=None, keep_dst=False
        )
        self.generic_store(site, dst_ty, dst_ptr, converted)

    def call_tirx_cuda_float22half2(self: Lowerer, node: Any) -> None:
        self.convert_through_memory(node, pb.Ty("F32", 2), pb.Ty("F16", 2))

    def call_tirx_cuda_float8tohalf8(self: Lowerer, node: Any) -> None:
        self.convert_through_memory(node, pb.Ty("F32", 8), pb.Ty("F16", 8), src_first=True)

    def call_tirx_cuda_half8tofloat8(self: Lowerer, node: Any) -> None:
        self.convert_through_memory(node, pb.Ty("F16", 8), pb.Ty("F32", 8), src_first=True)

    def pointer_offset(self: Lowerer, node: Any, pointer: Any, offset: Any) -> pb.Operand:
        """TVM's ``tvm_builtin_pointer_offset(T* ptr, int offset)`` = ``ptr + offset`` elements."""
        if (
            type_key(pointer) == "ir.Call"
            and op_name(pointer) == "tirx.address_of"
            and type_key(pointer.args[0]) == "ir.TensorLoad"
        ):
            elem = dtypes.dtype_of(pointer.args[0])
        else:
            element = getattr(getattr(pointer, "ty", None), "element_type", None)
            elem = str(getattr(element, "dtype", "")) if element is not None else ""
        if not elem or elem == "void":
            raise _Unsupported(node, "tvm_builtin_pointer_offset on an untyped pointer")
        base = self.as_address(self.expr(pointer))
        return self.binary("Add", pb.Ty("U64"), base, self.element_bytes(elem, self.expr(offset)))

    def call_tirx_cuda_wait_until(self: Lowerer, node: Any) -> None:
        args = list(node.args)
        if len(args) < 3:
            raise _Unsupported(node, "wait_until needs (dst, ptr, predicate, ...)")
        dst_node, ptr_node, pred_node = args[:3]
        strings = [string_value(a) for a in args[3:]]
        scope = strings[0] if len(strings) > 0 and strings[0] else "gpu"
        space_name = strings[1] if len(strings) > 1 and strings[1] else "global"
        width = strings[2] if len(strings) > 2 and strings[2] else ""
        self.emit_wait(node, dst_node, ptr_node, pred_node, scope, space_name, width)
        return None

    def emit_wait(
        self: Lowerer,
        node: Any,
        dst_node: Any,
        ptr_node: Any,
        pred_node: Any,
        scope: str,
        space_name: str,
        width: str,
    ) -> None:
        if type_key(dst_node) != "ir.TensorLoad" or not isinstance(
            self.ref_of(dst_node.source), RegArray
        ):
            raise _Unsupported(node, "wait_until destination must be a promoted local scalar")
        dst, write_back = self.lvalue_target(dst_node)
        if write_back is not None:
            raise _Unsupported(node, "wait_until destination must have a constant index")
        addr = self.as_address(self.expr(ptr_node))
        ty = pb.Ty.from_ptx(width) if width else self.builder.reg_ty(dst)
        pred_index, captures = self.lower_predicate(pred_node, dst)
        comparison = self.wait_comparison(pred_node, dst_node)
        space = {"global": "Global", "shared": "Shared"}.get(space_name, "Generic")
        self.mark_sync_words(ptr_node)
        self.builder.emit(
            "WaitUntil",
            site=self.site(node, op_name="tirx.cuda.wait_until"),
            dst=dst,
            addr=addr,
            ty=ty,
            space=space,
            sem="Acquire",
            scope=SCOPES[scope],
            pred=pred_index,
            captures=captures,
            comparison=comparison,
        )

    def wait_comparison(self: Lowerer, pred: Any, dst_node: Any) -> tuple[int, pb.Operand] | None:
        """Codes as in the Rust `WaitComparison`."""
        dtype = dtype_of(dst_node)
        if dtype not in ("int32", "int64", "uint32"):
            return None
        unsigned = dtype == "uint32"

        def is_word(node: Any) -> bool:
            return type_key(node) == "ir.TensorLoad" and structural_equal(node, dst_node)

        def free(node: Any) -> bool:
            return not dtypes.reads_tensor(node, dst_node.source)

        kind = type_key(pred)
        if unsigned and kind == "prim.NE" and int_value(pred.b) == 0:
            masked = pred.a
            if type_key(masked) == "prim.BitwiseAnd" and int_value(masked.b) == 0x8000_0000:
                mixed = masked.a
                if type_key(mixed) == "prim.BitwiseXor" and is_word(mixed.a) and free(mixed.b):
                    return (6, self.expr(mixed.b))
        codes = {"prim.GE": 0, "prim.EQ": 1, "prim.NE": 2}
        if kind not in codes or not is_word(pred.a) or not free(pred.b):
            return None
        return (codes[kind] + (3 if unsigned else 0), self.expr(pred.b))

    def mark_sync_words(self: Lowerer, ptr_node: Any) -> None:
        if type_key(ptr_node) == "ir.Call" and op_name(ptr_node) == "tirx.address_of":
            target = ptr_node.args[0]
            var = target.source if type_key(target) == "ir.TensorLoad" else target
            buf = getattr(self.refs.get(handle(var)), "buf", None)
            if buf is not None:
                # The polled buffer itself (a shared/cluster view or a global
                # parameter), never its backing pool.
                self.set_sync_words(buf)

    def out_of_line(
        self: Lowerer,
        node: Any,
        what: str,
        arg: pb.Reg,
        build: Callable[[], pb.Reg],
        *,
        memory: bool,
        captures: bool,
    ) -> tuple[int, list[pb.Reg]]:
        """``build()`` computes its returned result from ``arg``, which must be
        the newest register: registers below it are the kernel's (captures)."""
        code: list[pb.Instr] = []
        sites: list[int] = []
        first_reg = arg.index + 1
        saved = self.builder.redirect(code, sites)
        try:
            result = build()
        finally:
            self.builder.redirect(*saved)
        reads_memory = False
        captured: list[pb.Reg] = []
        defined = {arg.index}
        for instr in code:
            loads = instr.variant in ("Load", "LoadAddr", "LoadRegIndexed")
            if instr.variant not in pb.PRED_ALLOWED or (loads and not memory):
                raise _Unsupported(node, f"{what} contains {instr.variant}")
            reads_memory |= loads
            for value in instr.operands():
                if (
                    isinstance(value, pb.Reg)
                    and value.index < first_reg
                    and value.index not in defined
                    and value not in captured
                ):
                    if not captures:
                        raise _Unsupported(node, f"{what} reads a register of the kernel")
                    captured.append(value)
            defined.update(reg.index for reg in instr.writes())
        self.pending_preds.append((code, sites, arg, result, reads_memory))
        return len(self.pending_preds) - 1, captured

    def lower_predicate(self: Lowerer, pred_node: Any, dst: pb.Reg) -> tuple[int, list[pb.Reg]]:
        arg = self.builder.reg(self.builder.reg_ty(dst), name="wait_value")

        def build() -> pb.Reg:
            saved_args = self.pred_args
            self.pred_args = {dst.index: arg}
            try:
                value = self.cast_to(self.expr(pred_node), pb.Ty("Pred"))
            finally:
                self.pred_args = saved_args
            if not isinstance(value, pb.Const):
                return value
            result = self.builder.reg(pb.Ty("Pred"))
            self.builder.emit("Mov", dst=result, src=value)
            return result

        return self.out_of_line(
            pred_node, "wait_until predicate", arg, build, memory=True, captures=True
        )

    def layout_program(self: Lowerer, layout: Any) -> int | None:
        key = handle(layout)
        if key in self.layout_programs:
            return self.layout_programs[key]
        arg = self.builder.reg(pb.Ty("S64"), name="layout_index")

        def build() -> pb.Reg:
            mapped = self.apply_layout(layout, arg, "int64")
            result = self.builder.reg(pb.Ty("S64"))
            self.builder.emit("Mov", dst=result, src=self.cast_to(mapped, pb.Ty("S64")))
            return result

        try:
            program: int | None = self.out_of_line(
                None, "layout", arg, build, memory=False, captures=False
            )[0]
        except _Unsupported:
            program = None
        self.layout_programs[key] = program
        return program

    def is_pure(self: Lowerer, node: Any) -> bool:
        pure = True

        def on_load(sub: Any, visitor: Any) -> None:
            nonlocal pure
            if not isinstance(self.ref_of(sub.source), RegArray):
                pure = False
            visitor.default_visit(sub)

        def on_call(sub: Any, visitor: Any) -> None:
            nonlocal pure
            name = op_name(sub)
            helper = builtins.HELPERS.get(name)
            if not (
                name in builtins.UNARY_OPS
                or name in _PURE_STRUCTURAL
                or (helper is not None and helper.kind == "pure")
            ):
                pure = False
            visitor.default_visit(sub)

        structural_visit(node, [(ir.TensorLoad, on_load), (ir.Call, on_call)])
        return pure


__all__ = ["CallsMixin"]


# Registers hold bits, so the interpreter could model more, but scalar
# low-precision and storage-only payload reinterprets are rejected.
_RAW_REINTERPRET = frozenset(
    {"int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"}
    | {"float32", "float64"}
)
_SAME_REINTERPRET = _RAW_REINTERPRET | {"bool", "float16", "bfloat16"}


def _reinterpret_rejection(source: str, target: str) -> str | None:
    if {source, target} <= {"handle", "uint64"} and "handle" in (source, target):
        return None
    if not (dtypes.known(source) and dtypes.known(target)):
        return None  # pointer forms and the like are checked elsewhere
    if dtypes.bits(source) != dtypes.bits(target):
        return "source and result must have identical bit widths"
    if (source, target) in {
        ("uint16", "float16"),
        ("float16", "uint16"),
        ("uint16", "bfloat16"),
        ("bfloat16", "uint16"),
    }:
        return None
    source_vector = dtypes.split(source)[1] > 1
    target_vector = dtypes.split(target)[1] > 1
    if source == target and (source in _SAME_REINTERPRET or source_vector):
        return None
    if (source in _RAW_REINTERPRET or source_vector) and (
        target in _RAW_REINTERPRET or target_vector
    ):
        return None
    return (
        "raw payload reinterpret is not modeled for scalar low-precision/storage-only dtype; "
        "use an explicitly supported packed storage dtype"
    )
