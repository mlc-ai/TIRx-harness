"""- The region validator holds the invariant that erasing a region (its body replaces it) changes
  no execution.
- TIRx's PTX table does not register ``fence.release.sync_restrict::shared::cta.cluster`` (PTX
  9.7.15.4).
- Kernels compile with ``pipeline="tirx"`` (tirx-lite and the originals' host code), so mk extends
  that name.
- tirx-lite's low-level IR check has no registration point for metadata, hence the patch.
"""

import tvm_ffi

import tvm_tirx
from tirx_harness.megaverify._marker import FENCE_RELEASE_SHARED_CTA, KEYS, PAYLOAD
from tvm_tirx import ir, tirx


def _validate_region(region):
    if region.args or region.result_vars or not set(region.attrs.keys()) <= {PAYLOAD}:
        raise ValueError(
            f"{region.op.name} takes no arguments, has no results, and carries only {PAYLOAD}"
        )


def register_region(name, validate=None):
    if name in ir.Op.list_op_names():
        return
    tvm_ffi.get_global_func("ir.RegisterOp")(name, "Megakernel checker metadata")
    op = ir.Op.get(name)
    op.set_signature()
    op.set_attr("FRegionGetBodyParams", lambda region: [])
    if validate is not None:
        op.set_attr("FRegionValidate", validate)


def _register_fence():
    if FENCE_RELEASE_SHARED_CTA in ir.Op.list_op_names():
        return
    tvm_ffi.get_global_func("ir.RegisterOp")(
        FENCE_RELEASE_SHARED_CTA, "fence.release.sync_restrict::shared::cta.cluster"
    )
    ir.register_op_attr(FENCE_RELEASE_SHARED_CTA, "TCallEffectKind", ir.CallEffectKind.Opaque.value)
    ir.Op.get(FENCE_RELEASE_SHARED_CTA).set_signature()
    ir.register_op_attr(FENCE_RELEASE_SHARED_CTA, "TFixedReturnType", ir.PrimType("void"))


def _register_pipeline():
    from tirx_harness.megaverify.lowering import lower
    from tvm_tirx.tirx import compilation_pipeline

    base = compilation_pipeline.PIPELINE_MAP["tirx"]
    if getattr(base, "_mk", False):
        return

    @tirx.transform.function_pass(opt_level=0, name="LowerMK")
    def lower_mk(func, _mod, _ctx):
        return lower(func)

    def pipeline(*, prepare_only=False, target=None):
        lowering, host, device = base(prepare_only=prepare_only, target=target)
        return tvm_tirx.ir.transform.Sequential([lower_mk, lowering]), host, device

    pipeline._mk = True
    compilation_pipeline.register_tir_pipeline("tirx", pipeline)


def _inspect_region_bodies():
    from tirx_harness.megaverify.lowering import erase_metadata_aliases_for_inspection
    from tirx_kernels.tirx_lite.low_level_ir import _LowLevelIRInspector

    if getattr(_LowLevelIRInspector._visit_region, "_mk", False):
        return
    visit_other_region, inspect = _LowLevelIRInspector._visit_region, _LowLevelIRInspector.__call__

    def visit_region(self, region, visitor):
        if region.op.name in KEYS:
            visitor.visit(region.body)
        else:
            visit_other_region(self, region, visitor)

    def inspect_executable(self, body):
        return inspect(self, erase_metadata_aliases_for_inspection(body))

    visit_region._mk = True
    _LowLevelIRInspector._visit_region = visit_region
    _LowLevelIRInspector.__call__ = inspect_executable


def install():
    for name in KEYS:
        register_region(name, _validate_region)
    _register_fence()
    _register_pipeline()
    _inspect_region_bodies()
