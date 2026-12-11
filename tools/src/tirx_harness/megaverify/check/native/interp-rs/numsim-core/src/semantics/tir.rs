//! TIR ops follow C/TVM semantics. Every form is resolved before touching
//! lanes, so an unmodeled (op, dtype) is `Unsupported` even under an empty
//! mask.
//!
//! f16/bf16 ops compute in f32 and round back (RNE) per op; keeping an f32
//! carrier across a half expression chain is lowering's job.

mod alu;
mod convert;
mod elem;
mod fast;
#[cfg(test)]
mod tests;

use super::{OpError, OpErrorKind, OpResult};
use crate::dtype::{Dtype, Ty};
use crate::program::{BinOp, CmpOp, Rounding, TerOp, UnOp};
use crate::value::{WarpMask, WarpValue};
use elem::{check_slots, get, load, put, store, Packed};

/// Propagate only `Unsupported` from a probe evaluation (value-dependent
/// `Invalid` errors are reported per lane).
#[inline]
fn probe<T>(r: OpResult<T>) -> OpResult {
    match r {
        Err(e) if e.kind == OpErrorKind::Unsupported => Err(e),
        _ => Ok(()),
    }
}

#[inline]
fn map_elems<const N: usize>(
    in_ty: Ty,
    out_ty: Ty,
    ins: [&[WarpValue<u64>]; N],
    out: &mut [WarpValue<u64>],
    mask: WarpMask,
    mut f: impl FnMut([u128; N]) -> OpResult<u128>,
) -> OpResult {
    let (ib, ob) = (in_ty.elem.bits(), out_ty.elem.bits());
    for lane in mask.lanes() {
        let vals: [Packed; N] = std::array::from_fn(|k| load(ins[k], in_ty, lane));
        let mut r: Packed = [0; 4];
        for e in 0..in_ty.lanes as usize {
            let x: [u128; N] = std::array::from_fn(|k| get(&vals[k], e, ib));
            put(&mut r, e, ob, f(x)?);
        }
        store(out, out_ty, lane, &r);
    }
    Ok(())
}

pub(super) fn unary_generic(op: UnOp, ty: Ty, a: &[WarpValue<u64>], out: &mut [WarpValue<u64>], mask: WarpMask) -> OpResult {
    let out_ty = if alu::unary_yields_pred(op) { Ty::vector(Dtype::Pred, ty.lanes) } else { ty };
    check_slots(a.len(), ty, "unary operand")?;
    check_slots(out.len(), out_ty, "unary result")?;
    probe(alu::unary(op, ty.elem, 0))?;
    map_elems(ty, out_ty, [a], out, mask, |[x]| alu::unary(op, ty.elem, x))
}

pub(super) fn binary_generic(
    op: BinOp,
    ty: Ty,
    a: &[WarpValue<u64>],
    b: &[WarpValue<u64>],
    out: &mut [WarpValue<u64>],
    mask: WarpMask,
) -> OpResult {
    check_slots(a.len(), ty, "binary lhs")?;
    check_slots(b.len(), ty, "binary rhs")?;
    check_slots(out.len(), ty, "binary result")?;
    probe(alu::binary(op, ty.elem, 0, 1))?;
    map_elems(ty, ty, [a, b], out, mask, |[x, y]| alu::binary(op, ty.elem, x, y))
}

pub(super) fn ternary_generic(
    op: TerOp,
    ty: Ty,
    a: &[WarpValue<u64>],
    b: &[WarpValue<u64>],
    c: &[WarpValue<u64>],
    out: &mut [WarpValue<u64>],
    mask: WarpMask,
) -> OpResult {
    check_slots(a.len(), ty, "ternary a")?;
    check_slots(b.len(), ty, "ternary b")?;
    check_slots(c.len(), ty, "ternary c")?;
    check_slots(out.len(), ty, "ternary result")?;
    probe(alu::ternary(op, ty.elem, 0, 1, 1))?;
    map_elems(ty, ty, [a, b, c], out, mask, |[x, y, z]| alu::ternary(op, ty.elem, x, y, z))
}

pub(super) fn compare_generic(op: CmpOp, ty: Ty, a: &[WarpValue<u64>], b: &[WarpValue<u64>], mask: WarpMask) -> OpResult<WarpMask> {
    if !ty.is_scalar() {
        return Err(OpError::unsupported(format!("compare {op:?} on vector {ty}")));
    }
    check_slots(a.len(), ty, "compare lhs")?;
    check_slots(b.len(), ty, "compare rhs")?;
    probe(alu::compare(op, ty.elem, 0, 0))?;
    let bits = ty.elem.bits();
    let mut result = 0u32;
    for lane in mask.lanes() {
        let x = get(&load(a, ty, lane), 0, bits);
        let y = get(&load(b, ty, lane), 0, bits);
        if alu::compare(op, ty.elem, x, y)? {
            result |= 1 << lane;
        }
    }
    Ok(WarpMask(result))
}

fn check_cast(from: Ty, to: Ty) -> OpResult {
    if from.lanes != to.lanes {
        return Err(OpError::invalid(format!("cast {from} -> {to}: lane counts differ")));
    }
    Ok(())
}

pub(super) fn cast_generic(
    from: Ty,
    to: Ty,
    rnd: Rounding,
    sat: bool,
    src: &[WarpValue<u64>],
    out: &mut [WarpValue<u64>],
    mask: WarpMask,
) -> OpResult {
    check_cast(from, to)?;
    check_slots(src.len(), from, "cast source")?;
    check_slots(out.len(), to, "cast result")?;
    probe(convert::cast_elem(from.elem, to.elem, rnd, sat, 0))?;
    map_elems(from, to, [src], out, mask, |[x]| convert::cast_elem(from.elem, to.elem, rnd, sat, x))
}

#[inline]
pub(super) fn unary(op: UnOp, ty: Ty, a: &[WarpValue<u64>], out: &mut [WarpValue<u64>], mask: WarpMask) -> OpResult {
    fast::unary(op, ty, a, out, mask).unwrap_or_else(|| unary_generic(op, ty, a, out, mask))
}

#[inline]
pub(super) fn binary(
    op: BinOp,
    ty: Ty,
    a: &[WarpValue<u64>],
    b: &[WarpValue<u64>],
    out: &mut [WarpValue<u64>],
    mask: WarpMask,
) -> OpResult {
    fast::binary(op, ty, a, b, out, mask).unwrap_or_else(|| binary_generic(op, ty, a, b, out, mask))
}

#[inline]
pub(super) fn ternary(
    op: TerOp,
    ty: Ty,
    a: &[WarpValue<u64>],
    b: &[WarpValue<u64>],
    c: &[WarpValue<u64>],
    out: &mut [WarpValue<u64>],
    mask: WarpMask,
) -> OpResult {
    fast::ternary(op, ty, a, b, c, out, mask).unwrap_or_else(|| ternary_generic(op, ty, a, b, c, out, mask))
}

#[inline]
pub(super) fn compare(op: CmpOp, ty: Ty, a: &[WarpValue<u64>], b: &[WarpValue<u64>], mask: WarpMask) -> OpResult<WarpMask> {
    fast::compare(op, ty, a, b, mask).unwrap_or_else(|| compare_generic(op, ty, a, b, mask))
}

#[inline]
pub(super) fn cast(
    from: Ty,
    to: Ty,
    rnd: Rounding,
    sat: bool,
    src: &[WarpValue<u64>],
    out: &mut [WarpValue<u64>],
    mask: WarpMask,
) -> OpResult {
    fast::cast(from, to, rnd, sat, src, out, mask).unwrap_or_else(|| cast_generic(from, to, rnd, sat, src, out, mask))
}

#[cfg(test)]
pub(super) fn convert_bits(from: Ty, to: Ty, rnd: Rounding, sat: bool, src: u128) -> OpResult<u128> {
    check_cast(from, to)?;
    if from.bits() > 128 || to.bits() > 128 {
        return Err(OpError::unsupported(format!("convert {from} -> {to}: wider than 128 bits")));
    }
    let v: Packed = [src as u64, (src >> 64) as u64, 0, 0];
    let mut r: Packed = [0; 4];
    let (ib, ob) = (from.elem.bits(), to.elem.bits());
    for e in 0..from.lanes as usize {
        put(&mut r, e, ob, convert::cast_elem(from.elem, to.elem, rnd, sat, get(&v, e, ib))?);
    }
    Ok(u128::from(r[0]) | (u128::from(r[1]) << 64))
}
