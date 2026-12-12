use super::BoolOp;
use crate::scalar;
use crate::types::{OpError, OpResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Equ,
    Neu,
    Ltu,
    Leu,
    Gtu,
    Geu,
    Num,
    Nan,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CompareAtom {
    Bits(u64),
    Signed(i64),
    Unsigned(u64),
    Float(f64),
}

fn invalid(op: CmpOp, what: &str) -> OpError {
    OpError::invalid(format!(
        "comparison {op:?} is not defined for {what} sources"
    ))
}

pub fn compare_atom(op: CmpOp, lhs: CompareAtom, rhs: CompareAtom) -> OpResult<bool> {
    Ok(match (lhs, rhs) {
        (CompareAtom::Bits(lhs), CompareAtom::Bits(rhs)) => match op {
            CmpOp::Eq => lhs == rhs,
            CmpOp::Ne => lhs != rhs,
            _ => return Err(invalid(op, "bit-size")),
        },
        (CompareAtom::Signed(lhs), CompareAtom::Signed(rhs)) => {
            ordered_integer(op, lhs.cmp(&rhs)).ok_or_else(|| invalid(op, "signed integer"))?
        }
        (CompareAtom::Unsigned(lhs), CompareAtom::Unsigned(rhs)) => {
            ordered_integer(op, lhs.cmp(&rhs)).ok_or_else(|| invalid(op, "unsigned integer"))?
        }
        (CompareAtom::Float(lhs), CompareAtom::Float(rhs)) => compare_float(op, lhs, rhs),
        _ => {
            return Err(OpError::invalid(
                "comparison sources have different PTX types",
            ))
        }
    })
}

fn ordered_integer(op: CmpOp, order: std::cmp::Ordering) -> Option<bool> {
    use std::cmp::Ordering::*;
    Some(match op {
        CmpOp::Eq => order == Equal,
        CmpOp::Ne => order != Equal,
        CmpOp::Lt => order == Less,
        CmpOp::Le => order != Greater,
        CmpOp::Gt => order == Greater,
        CmpOp::Ge => order != Less,
        _ => return None,
    })
}

pub fn compare_float(op: CmpOp, lhs: f64, rhs: f64) -> bool {
    let unordered = lhs.is_nan() || rhs.is_nan();
    match op {
        CmpOp::Eq => !unordered && lhs == rhs,
        CmpOp::Ne => !unordered && lhs != rhs,
        CmpOp::Lt => !unordered && lhs < rhs,
        CmpOp::Le => !unordered && lhs <= rhs,
        CmpOp::Gt => !unordered && lhs > rhs,
        CmpOp::Ge => !unordered && lhs >= rhs,
        CmpOp::Equ => unordered || lhs == rhs,
        CmpOp::Neu => unordered || lhs != rhs,
        CmpOp::Ltu => unordered || lhs < rhs,
        CmpOp::Leu => unordered || lhs <= rhs,
        CmpOp::Gtu => unordered || lhs > rhs,
        CmpOp::Geu => unordered || lhs >= rhs,
        CmpOp::Num => !unordered,
        CmpOp::Nan => unordered,
    }
}

pub fn f32_atom(value: f32, ftz: bool) -> CompareAtom {
    let value = if ftz {
        scalar::flush_subnormal_f32(value)
    } else {
        value
    };
    CompareAtom::Float(value.into())
}

pub fn f16_atom(bits: u16, ftz: bool) -> CompareAtom {
    let bits = if ftz {
        scalar::flush_subnormal_f16_bits(bits)
    } else {
        bits
    };
    CompareAtom::Float(f64::from(scalar::cuda_fp16_bits_to_f32(bits)))
}

pub fn bf16_atom(bits: u16) -> CompareAtom {
    CompareAtom::Float(f64::from(crate::cvt::bf16_bits_to_f32(bits)))
}

pub fn combine_mask(bool_op: BoolOp, mask: u8, predicate: bool) -> u8 {
    u8::from(bool_op.apply(mask & 1 != 0, predicate))
        | (u8::from(bool_op.apply(mask & 2 != 0, predicate)) << 1)
}

pub fn predicate_pair(mask: u8, lanes: usize) -> (bool, bool) {
    let first = mask & 1 != 0;
    (first, if lanes == 1 { !first } else { mask & 2 != 0 })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetDst {
    U32,
    S32,
    F32,
    U16,
    S16,
    F16,
    Bf16,
    F16x2,
    Bf16x2,
}

pub fn set_encode(dst: SetDst, mask: u8, lanes: usize) -> u32 {
    let lane16 = |bit: u8, one: u16| u32::from(if mask & bit != 0 { one } else { 0 });
    match dst {
        SetDst::U32 | SetDst::S32 => {
            if lanes == 2 {
                lane16(1, u16::MAX) | (lane16(2, u16::MAX) << 16)
            } else if mask & 1 != 0 {
                u32::MAX
            } else {
                0
            }
        }
        SetDst::F32 => {
            if mask & 1 != 0 {
                1.0_f32.to_bits()
            } else {
                0.0_f32.to_bits()
            }
        }
        SetDst::U16 | SetDst::S16 => lane16(1, u16::MAX),
        SetDst::F16 => lane16(1, 0x3c00),
        SetDst::Bf16 => lane16(1, 0x3f80),
        SetDst::F16x2 => lane16(1, 0x3c00) | (lane16(2, 0x3c00) << 16),
        SetDst::Bf16x2 => lane16(1, 0x3f80) | (lane16(2, 0x3f80) << 16),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackedIntLane {
    U8,
    S8,
    U16,
    S16,
}

#[inline(always)]
fn signed_packed_lane(value: u32, width: u32) -> i32 {
    let shift = 32 - width;
    ((value << shift) as i32) >> shift
}

pub fn set_packed(op: CmpOp, lane: PackedIntLane, lhs: u32, rhs: u32) -> OpResult<u32> {
    let (width, signed) = match lane {
        PackedIntLane::U8 => (8, false),
        PackedIntLane::S8 => (8, true),
        PackedIntLane::U16 => (16, false),
        PackedIntLane::S16 => (16, true),
    };
    let lane_mask = (1_u32 << width) - 1;
    let atom = |bits: u32| {
        if signed {
            CompareAtom::Signed(i64::from(signed_packed_lane(bits, width)))
        } else {
            CompareAtom::Unsigned(u64::from(bits))
        }
    };
    let mut packed = 0_u32;
    for index in 0..(32 / width) {
        let shift = index * width;
        if compare_atom(
            op,
            atom((lhs >> shift) & lane_mask),
            atom((rhs >> shift) & lane_mask),
        )? {
            packed |= lane_mask << shift;
        }
    }
    Ok(packed)
}

pub fn selp<T>(predicate: bool, on_true: T, on_false: T) -> T {
    if predicate {
        on_true
    } else {
        on_false
    }
}

pub fn slct_s32<T>(a: T, b: T, c: i32) -> T {
    if c >= 0 {
        a
    } else {
        b
    }
}

pub fn slct_f32<T>(a: T, b: T, c: f32, ftz: bool) -> T {
    let c = if ftz {
        scalar::flush_subnormal_f32(c)
    } else {
        c
    };
    if c >= 0.0 {
        a
    } else {
        b
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TestpClass {
    Finite,
    Infinite,
    Number,
    NotANumber,
    /// PTX `.normal` includes zero.
    Normal,
    Subnormal,
}

pub fn testp_f32(class: TestpClass, value: f32) -> bool {
    match class {
        TestpClass::Finite => value.is_finite(),
        TestpClass::Infinite => value.is_infinite(),
        TestpClass::Number => !value.is_nan(),
        TestpClass::NotANumber => value.is_nan(),
        TestpClass::Normal => value == 0.0 || value.is_normal(),
        TestpClass::Subnormal => value.is_subnormal(),
    }
}

pub fn testp_f64(class: TestpClass, value: f64) -> bool {
    match class {
        TestpClass::Finite => value.is_finite(),
        TestpClass::Infinite => value.is_infinite(),
        TestpClass::Number => !value.is_nan(),
        TestpClass::NotANumber => value.is_nan(),
        TestpClass::Normal => value == 0.0 || value.is_normal(),
        TestpClass::Subnormal => value.is_subnormal(),
    }
}
