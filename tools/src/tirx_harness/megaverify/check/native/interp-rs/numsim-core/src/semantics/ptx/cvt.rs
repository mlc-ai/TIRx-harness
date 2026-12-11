//! Sources are in PTX operand order: `a` is the UPPER element of two-primary
//! packs (ISA 9.7.10.24:65-68), and `abef:f32x4` arrives as four registers
//! `a, b, e, f` with `a` in the most significant field.

use super::{Mods, Operands, Resolved, Slot};
use crate::semantics::{OpError, OpResult, PtxIo};
use numsim_oplib::cvt::{CvtOperands, CvtSpelling, CvtType};

mod hot;
mod table;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::semantics) enum Layout {
    Unary,
    Pair,
    PairRbits,
    Quad,
    Pack,
    PackC,
}

impl Layout {
    pub(in crate::semantics) fn sources(self) -> usize {
        match self {
            Layout::Unary => 1,
            Layout::Pair | Layout::Pack => 2,
            Layout::PairRbits | Layout::PackC => 3,
            Layout::Quad => 5,
        }
    }
}

pub(in crate::semantics) struct OpSpec {
    pub name: &'static str,
    pub layout: Layout,
    pub slots: &'static [Slot],
}

pub(in crate::semantics) fn spec(name: &str) -> Option<&'static OpSpec> {
    table::SPECS.iter().find(|spec| spec.name == name)
}

/// `mods` must be normalized ([`Mods::normalize`]): named, in slot order.
pub(in crate::semantics) fn spelling(spec: &OpSpec, mods: &Mods) -> OpResult<String> {
    if matches!(spec.layout, Layout::Pack | Layout::PackC) {
        let convert = mods
            .get("convert")
            .ok_or_else(|| OpError::unsupported(format!("{}: missing `convert`", spec.name)))?;
        let tail = if spec.layout == Layout::PackC {
            ".b32"
        } else {
            ""
        };
        return Ok(format!("cvt.pack.sat.{convert}.s32{tail}"));
    }
    let mut text = String::from("cvt");
    for (slot, token) in &mods.pairs {
        if slot != "dtype" && slot != "atype" {
            text.push('.');
            text.push_str(token);
        }
    }
    for slot in ["dtype", "atype"] {
        let value = mods
            .get(slot)
            .ok_or_else(|| OpError::unsupported(format!("{}: missing `{slot}`", spec.name)))?;
        text.push('.');
        text.push_str(value);
    }
    Ok(text)
}

fn destination(parsed: &CvtSpelling) -> (u32, bool) {
    if parsed.pack.is_some() {
        return (32, false);
    }
    match parsed.dst {
        CvtType::Int(kind) => (kind.bits(), kind.signed()),
        other => (other.bits(), false),
    }
}

#[inline]
fn gather(
    layout: Layout,
    scaled: bool,
    ops: &Operands,
    io: &PtxIo<'_>,
    lane: usize,
) -> CvtOperands {
    let mut operands = CvtOperands::unary(ops.src(io, 0, lane));
    match layout {
        Layout::Unary => {}
        Layout::Pair | Layout::Pack => operands.b = ops.src(io, 1, lane),
        Layout::PairRbits => {
            operands.b = ops.src(io, 1, lane);
            operands.rbits = ops.src(io, 2, lane) as u32;
        }
        Layout::PackC => {
            operands.b = ops.src(io, 1, lane);
            operands.c = ops.src(io, 2, lane);
        }
        Layout::Quad => {
            operands.b = ops.src(io, 1, lane);
            operands.c = ops.src(io, 2, lane);
            operands.d = ops.src(io, 3, lane);
            operands.rbits = ops.src(io, 4, lane) as u32;
        }
    }
    if scaled {
        operands.scale = ops.src(io, layout.sources(), lane) as u16;
    }
    operands
}

pub(in crate::semantics) fn resolve(
    name: &str,
    mods: &Mods,
    ops: &Operands,
) -> OpResult<Option<Resolved>> {
    let Some(spec) = spec(name) else {
        return Ok(None);
    };
    let mods = mods.normalize(spec.slots, spec.name)?;
    let text = spelling(spec, &mods)?;
    let parsed =
        CvtSpelling::parse(&text).map_err(|e| OpError::unsupported(format!("{name}: {}", e.message)))?;
    // Every rejection in `execute` is form-level; probing once moves it to
    // resolve time so an illegal spelling never reaches a lane.
    parsed
        .execute(&CvtOperands::default())
        .map_err(|e| OpError::unsupported(format!("{name} ({text}): {}", e.message)))?;
    let scaled = mods.get("scaled").is_some();
    let layout = spec.layout;
    ops.arity(1, layout.sources() + usize::from(scaled), name)?;
    let (dst_bits, signed) = destination(&parsed);
    if ops.dst_tys[0].bits() < dst_bits || ops.dst_tys[0].slots() > 2 {
        return Err(OpError::unsupported(format!(
            "{name} ({text}): destination carrier {:?} cannot hold a {dst_bits}-bit result",
            ops.dst_tys[0]
        )));
    }
    // A 128-bit source carrier holds the operand in its low slot (cvt reads
    // at most 64 source bits, truncating the carrier).
    if ops.src_tys.iter().any(|ty| ty.slots() > 2) {
        return Err(OpError::unsupported(format!(
            "{name} ({text}): source carriers {:?} wider than 128 bits",
            ops.src_tys
        )));
    }
    if let Some(direct) = hot::select(&parsed, ops) {
        return Ok(Some(Resolved::Direct(direct)));
    }
    let ops = ops.clone();
    Ok(Some(Resolved::Boxed(Box::new(
        move |io: &mut PtxIo<'_>| {
            for lane in 0..numsim_types::WARP_SIZE {
                if !io.mask.contains(lane) {
                    continue;
                }
                let operands = gather(layout, scaled, &ops, io, lane);
                let result = parsed.execute(&operands)?;
                ops.put(io, 0, lane, result, dst_bits, signed);
            }
            Ok(())
        },
    ))))
}
