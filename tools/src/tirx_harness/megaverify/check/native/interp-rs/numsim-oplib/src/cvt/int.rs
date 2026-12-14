use crate::cvt::formats::bf16_bits_to_f32;
use crate::cvt::ptx::{
    ptx_cvt_integer_to_bf16, ptx_cvt_integer_to_f16, ptx_cvt_integer_to_f32,
    ptx_cvt_integer_to_f64, ptx_cvt_integral_f32, ptx_cvt_integral_f64, PtxFloatRounding,
};
use crate::scalar::RoundingMode;
use crate::scalar::cuda_fp16_bits_to_f32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntKind {
    S8,
    S16,
    S32,
    S64,
    U8,
    U16,
    U32,
    U64,
}

impl IntKind {
    pub const fn bits(self) -> u32 {
        match self {
            Self::S8 | Self::U8 => 8,
            Self::S16 | Self::U16 => 16,
            Self::S32 | Self::U32 => 32,
            Self::S64 | Self::U64 => 64,
        }
    }

    pub const fn signed(self) -> bool {
        matches!(self, Self::S8 | Self::S16 | Self::S32 | Self::S64)
    }

    pub const fn min(self) -> i128 {
        if self.signed() {
            -(1_i128 << (self.bits() - 1))
        } else {
            0
        }
    }

    pub const fn max(self) -> i128 {
        if self.signed() {
            (1_i128 << (self.bits() - 1)) - 1
        } else {
            (1_i128 << self.bits()) - 1
        }
    }

    pub const fn mask(self) -> u64 {
        if self.bits() == 64 {
            u64::MAX
        } else {
            (1_u64 << self.bits()) - 1
        }
    }

    pub const fn value(self, payload: u64) -> i128 {
        let shift = 64 - self.bits();
        if self.signed() {
            (((payload << shift) as i64) >> shift) as i128
        } else {
            ((payload << shift) >> shift) as i128
        }
    }

    pub const fn payload(self, value: i128) -> u64 {
        (value as u64) & self.mask()
    }

    pub fn from_ptx(name: &str) -> Option<Self> {
        Some(match name {
            "s8" => Self::S8,
            "s16" => Self::S16,
            "s32" => Self::S32,
            "s64" => Self::S64,
            "u8" => Self::U8,
            "u16" => Self::U16,
            "u32" => Self::U32,
            "u64" => Self::U64,
            _ => return None,
        })
    }
}

pub fn cvt_int_to_int(payload: u64, src: IntKind, dst: IntKind, sat: bool) -> u64 {
    let value = src.value(payload);
    let value = if sat {
        value.clamp(dst.min(), dst.max())
    } else {
        value
    };
    dst.payload(value)
}

pub const fn cvt_float_to_int_nan(dst: IntKind, f64_source: bool) -> u64 {
    if f64_source || dst.bits() == 64 {
        1_u64 << (dst.bits() - 1)
    } else {
        0
    }
}

fn saturate_integral(value: i128, dst: IntKind) -> u64 {
    dst.payload(value.clamp(dst.min(), dst.max()))
}

/// Float-to-integer conversion always saturates in PTX, so `.sat` is inert.
pub fn cvt_f32_to_int(
    value: f32,
    rounding: RoundingMode,
    ftz: bool,
    sat: bool,
    dst: IntKind,
) -> u64 {
    let _ = sat;
    if value.is_nan() {
        return cvt_float_to_int_nan(dst, false);
    }
    saturate_integral(ptx_cvt_integral_f32(value, rounding, ftz) as i128, dst)
}

pub fn cvt_f64_to_int(value: f64, rounding: RoundingMode, sat: bool, dst: IntKind) -> u64 {
    let _ = sat;
    if value.is_nan() {
        return cvt_float_to_int_nan(dst, true);
    }
    saturate_integral(ptx_cvt_integral_f64(value, rounding) as i128, dst)
}

pub fn cvt_f16_to_int(bits: u16, rounding: RoundingMode, sat: bool, dst: IntKind) -> u64 {
    cvt_f32_to_int(cuda_fp16_bits_to_f32(bits), rounding, false, sat, dst)
}

pub fn cvt_bf16_to_int(bits: u16, rounding: RoundingMode, sat: bool, dst: IntKind) -> u64 {
    cvt_f32_to_int(bf16_bits_to_f32(bits), rounding, false, sat, dst)
}

fn magnitude_and_sign(payload: u64, src: IntKind) -> (u64, bool) {
    let value = src.value(payload);
    (value.unsigned_abs() as u64, value < 0)
}

const fn exact_pair(src: IntKind, significand_bits: u32) -> bool {
    src.bits() <= significand_bits
}

fn effective(src: IntKind, significand_bits: u32, rounding: PtxFloatRounding) -> PtxFloatRounding {
    if exact_pair(src, significand_bits) {
        PtxFloatRounding::NearestEven
    } else {
        rounding
    }
}

pub fn cvt_int_to_f32(payload: u64, src: IntKind, rounding: PtxFloatRounding) -> f32 {
    let (magnitude, negative) = magnitude_and_sign(payload, src);
    ptx_cvt_integer_to_f32(magnitude, negative, effective(src, 24, rounding))
}

pub fn cvt_int_to_f64(payload: u64, src: IntKind, rounding: PtxFloatRounding) -> f64 {
    let (magnitude, negative) = magnitude_and_sign(payload, src);
    ptx_cvt_integer_to_f64(magnitude, negative, effective(src, 53, rounding))
}

pub fn cvt_int_to_f16(payload: u64, src: IntKind, rounding: PtxFloatRounding) -> u16 {
    let (magnitude, negative) = magnitude_and_sign(payload, src);
    ptx_cvt_integer_to_f16(magnitude, negative, effective(src, 8, rounding))
}

pub fn cvt_int_to_bf16(payload: u64, src: IntKind, rounding: PtxFloatRounding) -> u16 {
    let (magnitude, negative) = magnitude_and_sign(payload, src);
    ptx_cvt_integer_to_bf16(magnitude, negative, rounding)
}

pub fn cvt_int_sat_is_one(payload: u64, src: IntKind) -> bool {
    src.value(payload) > 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_to_integer_nan_depends_on_both_widths() {
        let rz = RoundingMode::Zero;
        assert_eq!(cvt_f32_to_int(f32::NAN, rz, false, false, IntKind::U8), 0);
        assert_eq!(cvt_f32_to_int(f32::NAN, rz, false, false, IntKind::U32), 0);
        assert_eq!(
            cvt_f32_to_int(f32::NAN, rz, false, false, IntKind::U64),
            1 << 63
        );
        assert_eq!(cvt_f64_to_int(f64::NAN, rz, false, IntKind::U8), 0x80);
        assert_eq!(
            cvt_f64_to_int(f64::NAN, rz, false, IntKind::U32),
            0x8000_0000
        );
        assert_eq!(cvt_f64_to_int(f64::NAN, rz, false, IntKind::S16), 0x8000);
    }

    #[test]
    fn float_to_integer_saturates_and_rounds() {
        let rn = RoundingMode::Nearest;
        assert_eq!(cvt_f32_to_int(2.5, rn, false, false, IntKind::S32), 2);
        assert_eq!(
            cvt_f32_to_int(-2.5, rn, false, false, IntKind::S32),
            0xffff_fffe
        );
        assert_eq!(
            cvt_f32_to_int(1e20, rn, false, false, IntKind::S32),
            0x7fff_ffff
        );
        assert_eq!(cvt_f32_to_int(-1.0, rn, false, true, IntKind::U16), 0);
        assert_eq!(
            cvt_f32_to_int(f32::INFINITY, rn, false, false, IntKind::U64),
            u64::MAX
        );
        let rp = RoundingMode::Up;
        let tiny = f32::from_bits(1);
        assert_eq!(cvt_f32_to_int(tiny, rp, false, false, IntKind::S32), 1);
        assert_eq!(cvt_f32_to_int(tiny, rp, true, false, IntKind::S32), 0);
    }

    #[test]
    fn integer_to_integer_wraps_or_clamps() {
        assert_eq!(
            cvt_int_to_int(0xff, IntKind::S8, IntKind::U32, false),
            0xffff_ffff
        );
        assert_eq!(cvt_int_to_int(0xff, IntKind::S8, IntKind::U32, true), 0);
        assert_eq!(
            cvt_int_to_int(u64::MAX, IntKind::U64, IntKind::S64, true),
            i64::MAX as u64
        );
        assert_eq!(
            cvt_int_to_int(0x1_23, IntKind::U32, IntKind::U8, false),
            0x23
        );
        assert_eq!(
            cvt_int_to_int(0x1_23, IntKind::U32, IntKind::U8, true),
            0xff
        );
    }

    #[test]
    fn exact_integer_pairs_ignore_the_rounding_axis() {
        for rounding in [
            PtxFloatRounding::NearestEven,
            PtxFloatRounding::Zero,
            PtxFloatRounding::NegativeInfinity,
            PtxFloatRounding::PositiveInfinity,
        ] {
            assert_eq!(cvt_int_to_f32(0x8000, IntKind::S16, rounding), -32768.0);
            assert_eq!(cvt_int_to_f16(0x80, IntKind::S8, rounding), 0xd800);
        }
        // 2^24 + 1 is not exact in f32: directed modes differ.
        assert_eq!(
            cvt_int_to_f32(16_777_217, IntKind::U32, PtxFloatRounding::PositiveInfinity),
            16_777_218.0
        );
        assert!(cvt_int_sat_is_one(5, IntKind::S32));
        assert!(!cvt_int_sat_is_one(0xffff_ffff, IntKind::S32));
    }
}
