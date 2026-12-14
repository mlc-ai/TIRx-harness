use crate::cvt::formats::bf16_bits_to_f32;
use crate::cvt::ptx::{
    ptx_cvt_f32_to_bf16, ptx_cvt_f32_to_f16, ptx_cvt_f32_to_f32, ptx_cvt_f32_to_f64,
    ptx_cvt_f32_to_tf32, ptx_cvt_f64_to_f32, ptx_cvt_f64_to_low, ptx_cvt_integral_f32,
    ptx_cvt_integral_f32_to_f32, ptx_cvt_integral_f64_to_f64, ptx_cvt_low_to_f64, ptx_cvt_pzo_u16,
    ptx_cvt_pzo_u32, ptx_cvt_widen_to_f32, PtxFloatRounding,
};
use crate::scalar::RoundingMode;
use crate::scalar::{
    cuda_f32_to_bf16_bits, cuda_f32_to_fp16_bits, cuda_fp16_bits_to_f32, flush_subnormal_f32,
    ptx_saturate_f32, ptx_saturate_f64, LowPrecisionFormat,
};

pub fn reg_decode_half(bits: u16, format: LowPrecisionFormat) -> f32 {
    match format {
        LowPrecisionFormat::F16 => cuda_fp16_bits_to_f32(bits),
        LowPrecisionFormat::Bf16 => bf16_bits_to_f32(bits),
    }
}

pub fn reg_encode_half(value: f32, format: LowPrecisionFormat) -> u16 {
    match format {
        LowPrecisionFormat::F16 => cuda_f32_to_fp16_bits(value),
        LowPrecisionFormat::Bf16 => cuda_f32_to_bf16_bits(value),
    }
}

pub fn ptx_cvt_f32_to_half(
    value: f32,
    format: LowPrecisionFormat,
    rounding: PtxFloatRounding,
    relu: bool,
    satfinite: bool,
) -> u16 {
    match format {
        LowPrecisionFormat::F16 => ptx_cvt_f32_to_f16(value, rounding, relu, satfinite),
        LowPrecisionFormat::Bf16 => ptx_cvt_f32_to_bf16(value, rounding, relu, satfinite),
    }
}

pub fn cvt_f32_to_f32(value: f32, irnd: Option<RoundingMode>, ftz: bool, sat: bool) -> f32 {
    let result = match irnd {
        Some(mode) => ptx_cvt_integral_f32_to_f32(value, mode, ftz),
        None if ftz => ptx_cvt_f32_to_f32(value, true),
        None => value,
    };
    if sat {
        ptx_saturate_f32(result)
    } else {
        result
    }
}

pub fn cvt_f64_to_f64(value: f64, irnd: Option<RoundingMode>, sat: bool) -> f64 {
    let result = match irnd {
        Some(mode) => ptx_cvt_integral_f64_to_f64(value, mode),
        None => value,
    };
    if sat {
        ptx_saturate_f64(result)
    } else {
        result
    }
}

pub fn cvt_f32_to_f64(value: f32, ftz: bool, sat: bool) -> f64 {
    let result = if ftz {
        ptx_cvt_f32_to_f64(value, true)
    } else {
        f64::from(value)
    };
    if sat {
        ptx_saturate_f64(result)
    } else {
        result
    }
}

pub fn cvt_f64_to_f32(value: f64, rounding: PtxFloatRounding, ftz: bool, sat: bool) -> f32 {
    let result = ptx_cvt_f64_to_f32(value, rounding, ftz);
    if sat {
        ptx_saturate_f32(result)
    } else {
        result
    }
}

/// The plain same-type form still canonicalizes NaN; integral rounding of a
/// widened half stays exactly representable, so encoding cannot round twice.
pub fn cvt_half_to_half(
    bits: u16,
    format: LowPrecisionFormat,
    irnd: Option<RoundingMode>,
    sat: bool,
) -> u16 {
    let value = reg_decode_half(bits, format);
    match (irnd, sat) {
        (None, false) => {
            ptx_cvt_f32_to_half(value, format, PtxFloatRounding::NearestEven, false, false)
        }
        (None, true) => reg_encode_half(ptx_saturate_f32(value), format),
        (Some(mode), false) => reg_encode_half(ptx_cvt_integral_f32(value, mode, false), format),
        (Some(mode), true) => reg_encode_half(
            ptx_saturate_f32(ptx_cvt_integral_f32(value, mode, false)),
            format,
        ),
    }
}

pub fn cvt_half_to_f32(bits: u16, format: LowPrecisionFormat, ftz: bool, sat: bool) -> f32 {
    let value = reg_decode_half(bits, format);
    let value = if ftz {
        ptx_cvt_widen_to_f32(value, true)
    } else {
        value
    };
    if sat {
        ptx_saturate_f32(value)
    } else {
        value
    }
}

pub fn cvt_half_to_f64(bits: u16, format: LowPrecisionFormat, sat: bool) -> f64 {
    if sat {
        ptx_saturate_f64(f64::from(reg_decode_half(bits, format)))
    } else {
        ptx_cvt_low_to_f64(bits, format)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HalfNarrowing {
    pub ftz: bool,
    pub sat: bool,
    pub relu: bool,
    pub satfinite: bool,
    pub pzo: bool,
}

pub fn cvt_f32_to_half(
    value: f32,
    format: LowPrecisionFormat,
    rounding: PtxFloatRounding,
    modifiers: HalfNarrowing,
) -> u16 {
    let input = if modifiers.ftz {
        flush_subnormal_f32(value)
    } else {
        value
    };
    let mut result =
        ptx_cvt_f32_to_half(input, format, rounding, modifiers.relu, modifiers.satfinite);
    if modifiers.sat {
        result = reg_encode_half(ptx_saturate_f32(reg_decode_half(result, format)), format);
    }
    if modifiers.pzo {
        result = ptx_cvt_pzo_u16(result);
    }
    result
}

pub fn cvt_f32_to_tf32(
    value: f32,
    rounding: PtxFloatRounding,
    relu: bool,
    satfinite: bool,
    pzo: bool,
) -> u32 {
    let result = ptx_cvt_f32_to_tf32(value, rounding, relu, satfinite);
    if pzo {
        ptx_cvt_pzo_u32(result)
    } else {
        result
    }
}

pub fn cvt_f64_to_half(
    value: f64,
    format: LowPrecisionFormat,
    rounding: PtxFloatRounding,
    sat: bool,
) -> u16 {
    let result = ptx_cvt_f64_to_low(value, rounding, format);
    if sat {
        reg_encode_half(ptx_saturate_f32(reg_decode_half(result, format)), format)
    } else {
        result
    }
}

/// The source widens exactly to f32, so the narrowing is the only rounding.
pub fn cvt_half_cross(bits: u16, source: LowPrecisionFormat, rounding: PtxFloatRounding) -> u16 {
    let value = reg_decode_half(bits, source);
    let destination = match source {
        LowPrecisionFormat::F16 => LowPrecisionFormat::Bf16,
        LowPrecisionFormat::Bf16 => LowPrecisionFormat::F16,
    };
    ptx_cvt_f32_to_half(value, destination, rounding, false, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_f16_round_trip_ties_to_even() {
        let f16 = cvt_f32_to_half(
            f32::from_bits(0x3f80_0400), // 1 + 2^-11, an f16 tie
            LowPrecisionFormat::F16,
            PtxFloatRounding::NearestEven,
            HalfNarrowing::default(),
        );
        assert_eq!(f16, 0x3c00);
        assert_eq!(
            cvt_half_to_f32(f16, LowPrecisionFormat::F16, false, false).to_bits(),
            1.0_f32.to_bits()
        );
    }

    #[test]
    fn same_type_half_canonicalizes_nan_and_saturates() {
        assert_eq!(
            cvt_half_to_half(0x7e01, LowPrecisionFormat::F16, None, false),
            0x7fff
        );
        assert_eq!(
            cvt_half_to_half(0x4100, LowPrecisionFormat::F16, None, true),
            0x3c00
        );
        assert_eq!(
            cvt_half_to_half(
                0x3e00,
                LowPrecisionFormat::F16,
                Some(RoundingMode::Nearest),
                false
            ),
            0x4000
        );
    }

    #[test]
    fn pzo_clears_only_negative_zero_results() {
        let rz = PtxFloatRounding::Zero;
        let pzo = HalfNarrowing {
            pzo: true,
            ..HalfNarrowing::default()
        };
        assert_eq!(cvt_f32_to_half(-1e-30, LowPrecisionFormat::F16, rz, pzo), 0);
        assert_eq!(
            cvt_f32_to_half(-1.0, LowPrecisionFormat::Bf16, rz, pzo),
            0xbf80
        );
        assert_eq!(cvt_f32_to_tf32(-1e-45, rz, false, false, true), 0);
    }
}
