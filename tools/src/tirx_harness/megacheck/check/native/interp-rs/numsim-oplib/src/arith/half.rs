use super::float::apply_f32_clamp;
use crate::cvt::{self, PtxFloatRounding};
use crate::scalar::{self, RoundingMode, LowPrecisionFormat};

pub fn map_half2<const N: usize>(args: [u32; N], operation: impl Fn([u16; N]) -> u16) -> u32 {
    let mut result = 0_u32;
    for component in 0..2 {
        result |=
            u32::from(operation(args.map(|x| (x >> (component * 16)) as u16))) << (component * 16);
    }
    result
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HalfClamp {
    None,
    /// `.sat`: NaN and negatives map to `+0`.
    Sat,
    /// `.relu`: NaN maps to canonical `0x7fff`.
    Relu,
}

pub fn apply_half_clamp(bits: u16, format: LowPrecisionFormat, clamp: HalfClamp) -> u16 {
    match clamp {
        HalfClamp::None => bits,
        HalfClamp::Sat => {
            if bits & 0x7fff > format.infinity() || bits & 0x8000 != 0 {
                0
            } else {
                bits.min(format.one())
            }
        }
        HalfClamp::Relu => {
            if bits & 0x7fff > format.infinity() {
                0x7fff
            } else if bits & 0x8000 != 0 {
                0
            } else {
                bits
            }
        }
    }
}

pub fn add_half(a: u16, b: u16, format: LowPrecisionFormat, ftz: bool, clamp: HalfClamp) -> u16 {
    apply_half_clamp(scalar::low_add_rn(a, b, format, false, ftz), format, clamp)
}

pub fn sub_half(a: u16, b: u16, format: LowPrecisionFormat, ftz: bool, clamp: HalfClamp) -> u16 {
    apply_half_clamp(scalar::low_add_rn(a, b, format, true, ftz), format, clamp)
}

pub fn mul_half(a: u16, b: u16, format: LowPrecisionFormat, ftz: bool, clamp: HalfClamp) -> u16 {
    apply_half_clamp(scalar::low_mul_rn(a, b, format, ftz), format, clamp)
}

/// `.oob`: a PTX OOB NaN in either multiplicand yields `+0`; a NaN addend
/// remains NaN.
pub fn fma_half(
    a: u16,
    b: u16,
    c: u16,
    format: LowPrecisionFormat,
    ftz: bool,
    clamp: HalfClamp,
    oob: bool,
) -> u16 {
    let value = if oob && [a, b].iter().any(|x| x & 0x7fff == scalar::PTX_OOB_NAN) {
        0
    } else {
        scalar::low_fma_rn(a, b, c, format, ftz)
    };
    apply_half_clamp(value, format, clamp)
}

pub fn add_half2(a: u32, b: u32, format: LowPrecisionFormat, ftz: bool, clamp: HalfClamp) -> u32 {
    map_half2([a, b], |[a, b]| add_half(a, b, format, ftz, clamp))
}

pub fn sub_half2(a: u32, b: u32, format: LowPrecisionFormat, ftz: bool, clamp: HalfClamp) -> u32 {
    map_half2([a, b], |[a, b]| sub_half(a, b, format, ftz, clamp))
}

pub fn mul_half2(a: u32, b: u32, format: LowPrecisionFormat, ftz: bool, clamp: HalfClamp) -> u32 {
    map_half2([a, b], |[a, b]| mul_half(a, b, format, ftz, clamp))
}

pub fn fma_half2(
    a: u32,
    b: u32,
    c: u32,
    format: LowPrecisionFormat,
    ftz: bool,
    clamp: HalfClamp,
    oob: bool,
) -> u32 {
    map_half2([a, b, c], |[a, b, c]| {
        fma_half(a, b, c, format, ftz, clamp, oob)
    })
}

pub fn minmax_half(
    a: u16,
    b: u16,
    format: LowPrecisionFormat,
    ftz: bool,
    propagate_nan: bool,
    xor_sign: bool,
    maximum: bool,
) -> u16 {
    cvt::low_minmax(a, b, format, ftz, propagate_nan, xor_sign, maximum)
}

pub fn minmax_half2(
    a: u32,
    b: u32,
    format: LowPrecisionFormat,
    ftz: bool,
    propagate_nan: bool,
    xor_sign: bool,
    maximum: bool,
) -> u32 {
    map_half2([a, b], |[a, b]| {
        minmax_half(a, b, format, ftz, propagate_nan, xor_sign, maximum)
    })
}

pub fn neg_bf16(value: u16) -> u16 {
    value ^ 0x8000
}

pub fn neg_bf16x2(value: u32) -> u32 {
    value ^ 0x8000_8000
}

pub fn abs_f16(value: u16, ftz: bool) -> u16 {
    if ftz {
        scalar::flush_subnormal_f16_bits(value) & 0x7fff
    } else {
        value & 0x7fff
    }
}

pub fn abs_f16x2(value: u32, ftz: bool) -> u32 {
    if ftz {
        u32::from(scalar::flush_subnormal_f16_bits(value as u16) & 0x7fff)
            | (u32::from(scalar::flush_subnormal_f16_bits((value >> 16) as u16) & 0x7fff) << 16)
    } else {
        value & 0x7fff_7fff
    }
}

pub fn abs_bf16(value: u16) -> u16 {
    value & 0x7fff
}

pub fn abs_bf16x2(value: u32) -> u32 {
    value & 0x7fff_7fff
}

pub fn add_mixed_f32(
    low: u16,
    format: LowPrecisionFormat,
    addend: f32,
    mode: RoundingMode,
    sat: bool,
) -> f32 {
    apply_f32_clamp(
        scalar::add_f32(scalar::decode_low(low, format), addend, mode),
        sat,
    )
}

pub fn sub_mixed_f32(
    low: u16,
    format: LowPrecisionFormat,
    subtrahend: f32,
    mode: RoundingMode,
    sat: bool,
) -> f32 {
    apply_f32_clamp(
        scalar::sub_f32(scalar::decode_low(low, format), subtrahend, mode),
        sat,
    )
}

pub fn fma_mixed_f32(
    lhs: u16,
    rhs: u16,
    format: LowPrecisionFormat,
    addend: f32,
    mode: RoundingMode,
    sat: bool,
) -> f32 {
    apply_f32_clamp(
        scalar::fma_f32(
            scalar::decode_low(lhs, format),
            scalar::decode_low(rhs, format),
            addend,
            mode,
        ),
        sat,
    )
}

fn mixed_x2_decode(bits: u16, format: LowPrecisionFormat) -> f32 {
    match format {
        LowPrecisionFormat::F16 => scalar::cuda_fp16_bits_to_f32(bits),
        LowPrecisionFormat::Bf16 => cvt::bf16_bits_to_f32(bits),
    }
}

fn mixed_x2_source(packed: u32, format: LowPrecisionFormat) -> (f32, f32) {
    (
        mixed_x2_decode(packed as u16, format),
        mixed_x2_decode((packed >> 16) as u16, format),
    )
}

fn mixed_x2_result(low: f32, high: f32) -> u64 {
    cvt::make_float2(
        scalar::cuda_canonicalize_nan_f32(low),
        scalar::cuda_canonicalize_nan_f32(high),
    )
}

pub fn add_mixed_f32x2(
    packed: u32,
    format: LowPrecisionFormat,
    addend: u64,
    mode: RoundingMode,
) -> u64 {
    let (low, high) = mixed_x2_source(packed, format);
    mixed_x2_result(
        scalar::add_f32(low, cvt::float2_x(addend), mode),
        scalar::add_f32(high, cvt::float2_y(addend), mode),
    )
}

pub fn sub_mixed_f32x2(
    packed: u32,
    format: LowPrecisionFormat,
    subtrahend: u64,
    mode: RoundingMode,
) -> u64 {
    let (low, high) = mixed_x2_source(packed, format);
    mixed_x2_result(
        scalar::sub_f32(low, cvt::float2_x(subtrahend), mode),
        scalar::sub_f32(high, cvt::float2_y(subtrahend), mode),
    )
}

pub fn fma_mixed_f32x2(
    packed: u32,
    format: LowPrecisionFormat,
    multiplier: u64,
    addend: u64,
    mode: RoundingMode,
) -> u64 {
    let (low, high) = mixed_x2_source(packed, format);
    mixed_x2_result(
        scalar::fma_f32(low, cvt::float2_x(multiplier), cvt::float2_x(addend), mode),
        scalar::fma_f32(high, cvt::float2_y(multiplier), cvt::float2_y(addend), mode),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixedDownOp {
    Add,
    Sub,
    Mul,
}

fn mixed_x2_down_lane(lhs: f32, rhs: f32, op: MixedDownOp, dst: LowPrecisionFormat) -> u16 {
    // PTX 9.4 requires `.ftz` on the f16x2 destination spelling. Not checked
    // on SM107 hardware: this follows PTX's general `.ftz` contract.
    let ftz = matches!(dst, LowPrecisionFormat::F16);
    let flush = |value: f32| {
        if ftz {
            scalar::flush_subnormal_f32(value)
        } else {
            value
        }
    };
    let (lhs, rhs) = (flush(lhs), flush(rhs));
    let operation = match op {
        MixedDownOp::Add => scalar::add_f32,
        MixedDownOp::Sub => scalar::sub_f32,
        MixedDownOp::Mul => scalar::mul_f32,
    };
    // The destination formats are subsets of f32. Rounding the exact
    // operation toward zero to f32 and then toward zero again therefore
    // equals one direct destination-format RZ conversion.
    let value = flush(operation(lhs, rhs, RoundingMode::Zero));
    match dst {
        LowPrecisionFormat::F16 => scalar::flush_subnormal_f16_bits(cvt::ptx_cvt_f32_to_f16(
            value,
            PtxFloatRounding::Zero,
            false,
            false,
        )),
        LowPrecisionFormat::Bf16 => {
            cvt::ptx_cvt_f32_to_bf16(value, PtxFloatRounding::Zero, false, false)
        }
    }
}

pub fn mixed_f32x2_down(lhs: u64, rhs: u64, op: MixedDownOp, dst: LowPrecisionFormat) -> u32 {
    u32::from(mixed_x2_down_lane(
        cvt::float2_x(lhs),
        cvt::float2_x(rhs),
        op,
        dst,
    )) | (u32::from(mixed_x2_down_lane(
        cvt::float2_y(lhs),
        cvt::float2_y(rhs),
        op,
        dst,
    )) << 16)
}

pub fn mul_bf16x2_f16x2(lhs: u32, rhs: u32) -> u32 {
    map_half2([lhs, rhs], |[a, b]| {
        scalar::mul_bf16_bits_rn(a, scalar::cuda_f32_to_bf16_bits(scalar::cuda_fp16_bits_to_f32(b)))
    })
}

pub fn mul_f16x2_bf16x2(lhs: u32, rhs: u32) -> u32 {
    map_half2([lhs, rhs], |[a, b]| {
        scalar::mul_f16_bits_rn(a, scalar::cuda_f32_to_fp16_bits(cvt::bf16_bits_to_f32(b)))
    })
}
