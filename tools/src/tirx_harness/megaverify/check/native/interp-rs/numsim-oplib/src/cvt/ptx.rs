//! Rules follow the PTX ISA section "Data Movement and Conversion
//! Instructions: cvt". "Measured" marks NaN/FTZ behavior observed on hardware
//! where the specification leaves representation details open; compiler
//! defects are not ISA semantics.
use crate::cvt::formats::*;
use crate::scalar::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtxFloatRounding {
    NearestEven,
    NearestAway,
    Zero,
    NegativeInfinity,
    PositiveInfinity,
}

pub(crate) const PTX_CVT_CANONICAL_NAN_F32: u32 = 0x7fff_ffff;

pub(crate) const PTX_CVT_CANONICAL_NAN_NARROW: u16 = 0x7fff;

pub(crate) const TF32_ULP: u32 = 0x2000;

/// `.ftz` is observable here: without it `cvt.rmi.f32.f32` of the smallest
/// negative subnormal answers `-1.0` and `cvt.rpi.f32.f32` of the smallest
/// positive subnormal answers `1.0`; with it both answer signed zero.
pub fn ptx_cvt_integral_f32(value: f32, rounding: RoundingMode, ftz: bool) -> f32 {
    let value = if ftz {
        flush_subnormal_f32(value)
    } else {
        value
    };
    match rounding {
        RoundingMode::Nearest => value.round_ties_even(),
        RoundingMode::Zero => value.trunc(),
        RoundingMode::Down => value.floor(),
        RoundingMode::Up => value.ceil(),
    }
}

/// Measured: every NaN input answers `0x7fffffff`, with and without `.ftz`.
pub fn ptx_cvt_integral_f32_to_f32(value: f32, rounding: RoundingMode, ftz: bool) -> f32 {
    if value.is_nan() {
        return f32::from_bits(PTX_CVT_CANONICAL_NAN_F32);
    }
    ptx_cvt_integral_f32(value, rounding, ftz)
}

pub fn ptx_cvt_integral_f64(value: f64, rounding: RoundingMode) -> f64 {
    match rounding {
        RoundingMode::Nearest => value.round_ties_even(),
        RoundingMode::Zero => value.trunc(),
        RoundingMode::Down => value.floor(),
        RoundingMode::Up => value.ceil(),
    }
}

/// Measured: unlike the `f32` form this preserves the NaN sign and payload and
/// only quiets a signalling NaN.
pub fn ptx_cvt_integral_f64_to_f64(value: f64, rounding: RoundingMode) -> f64 {
    if value.is_nan() {
        return f64::from_bits(value.to_bits() | 0x0008_0000_0000_0000);
    }
    ptx_cvt_integral_f64(value, rounding)
}

/// Measured: `.ftz` flushes a subnormal source to signed zero *and*
/// canonicalizes NaN; without it the value passes through bit-for-bit.
pub fn ptx_cvt_f32_to_f32(value: f32, ftz: bool) -> f32 {
    if !ftz {
        return value;
    }
    if value.is_nan() {
        return f32::from_bits(PTX_CVT_CANONICAL_NAN_F32);
    }
    flush_subnormal_f32(value)
}

pub(crate) fn round_integer_magnitude(
    magnitude: u64,
    mantissa_bits: u32,
    away_from_zero: bool,
) -> (u64, u32) {
    if magnitude == 0 {
        return (0, 0);
    }
    let significant = u64::BITS - magnitude.leading_zeros();
    if significant <= mantissa_bits {
        return (magnitude, 0);
    }
    let mut exponent = significant - mantissa_bits;
    let mut head = magnitude >> exponent;
    if away_from_zero && magnitude & ((1u64 << exponent) - 1) != 0 {
        head += 1;
        if head == 1u64 << mantissa_bits {
            head >>= 1;
            exponent += 1;
        }
    }
    (head, exponent)
}

pub(crate) fn rounds_away_from_zero(rounding: PtxFloatRounding, negative: bool) -> bool {
    match rounding {
        PtxFloatRounding::Zero => false,
        PtxFloatRounding::NegativeInfinity => negative,
        PtxFloatRounding::PositiveInfinity => !negative,
        PtxFloatRounding::NearestEven | PtxFloatRounding::NearestAway => {
            unreachable!("nearest rounding does not select a directed magnitude")
        }
    }
}

pub fn ptx_cvt_integer_to_f32(magnitude: u64, negative: bool, rounding: PtxFloatRounding) -> f32 {
    assert!(
        rounding != PtxFloatRounding::NearestAway,
        "PTX has no cvt.rna integer-to-f32 form"
    );
    if rounding == PtxFloatRounding::NearestEven {
        let nearest = magnitude as f32;
        return if negative { -nearest } else { nearest };
    }
    let (head, exponent) = round_integer_magnitude(
        magnitude,
        f32::MANTISSA_DIGITS,
        rounds_away_from_zero(rounding, negative),
    );
    let scale = f32::from_bits((127 + exponent) << 23);
    let result = (head as f32) * scale;
    if negative {
        -result
    } else {
        result
    }
}

pub fn ptx_cvt_integer_to_f64(magnitude: u64, negative: bool, rounding: PtxFloatRounding) -> f64 {
    assert!(
        rounding != PtxFloatRounding::NearestAway,
        "PTX has no cvt.rna integer-to-f64 form"
    );
    if rounding == PtxFloatRounding::NearestEven {
        let nearest = magnitude as f64;
        return if negative { -nearest } else { nearest };
    }
    let (head, exponent) = round_integer_magnitude(
        magnitude,
        f64::MANTISSA_DIGITS,
        rounds_away_from_zero(rounding, negative),
    );
    let scale = f64::from_bits(((1023 + exponent) as u64) << 52);
    let result = (head as f64) * scale;
    if negative {
        -result
    } else {
        result
    }
}

pub(crate) fn ptx_cvt_integer_to_low(
    magnitude: u64,
    negative: bool,
    rounding: PtxFloatRounding,
    format: LowPrecisionFormat,
) -> u16 {
    if rounding == PtxFloatRounding::NearestEven {
        return encode_exact_low(negative, &[magnitude], 0, format, false);
    }
    let away = rounds_away_from_zero(rounding, negative);
    let (head, exponent) =
        round_integer_magnitude(magnitude, format.fraction_bits() as u32 + 1, away);
    // The directed result already has the target precision. Encoding it is
    // exact except for F16 exponent overflow, which still needs its direction.
    let bits = encode_exact_low(negative, &[head], exponent as i32, format, false);
    if !away && narrow_is_infinite(bits, format.infinity()) {
        narrow_step_toward_zero(bits)
    } else {
        bits
    }
}

pub fn ptx_cvt_integer_to_f16(magnitude: u64, negative: bool, rounding: PtxFloatRounding) -> u16 {
    ptx_cvt_integer_to_low(magnitude, negative, rounding, LowPrecisionFormat::F16)
}

pub fn ptx_cvt_integer_to_bf16(magnitude: u64, negative: bool, rounding: PtxFloatRounding) -> u16 {
    ptx_cvt_integer_to_low(magnitude, negative, rounding, LowPrecisionFormat::Bf16)
}

/// Measured: a NaN source keeps its sign, is quieted, and carries its high
/// payload bits down. At the normal/subnormal boundary, measured `.ftz`
/// behavior detects tininess after rounding to 24-bit precision without
/// restricting the exponent, not after gradual-underflow rounding.
pub fn ptx_cvt_f64_to_f32(value: f64, rounding: PtxFloatRounding, ftz: bool) -> f32 {
    if value.is_nan() {
        let bits = value.to_bits();
        let sign = ((bits >> 32) as u32) & 0x8000_0000;
        let payload = ((bits >> 29) as u32) & 0x003f_ffff;
        return f32::from_bits(sign | 0x7fc0_0000 | payload);
    }
    let nearest = value as f32;
    let exact = f64::from(nearest) == value;
    let rounded = if exact {
        nearest
    } else {
        match rounding {
            PtxFloatRounding::NearestEven | PtxFloatRounding::NearestAway => nearest,
            PtxFloatRounding::Zero => {
                if value > 0.0 {
                    if f64::from(nearest) > value {
                        nearest.next_down()
                    } else {
                        nearest
                    }
                } else if f64::from(nearest) < value {
                    nearest.next_up()
                } else {
                    nearest
                }
            }
            PtxFloatRounding::NegativeInfinity => {
                if f64::from(nearest) > value {
                    nearest.next_down()
                } else {
                    nearest
                }
            }
            PtxFloatRounding::PositiveInfinity => {
                if f64::from(nearest) < value {
                    nearest.next_up()
                } else {
                    nearest
                }
            }
        }
    };
    if ftz {
        flush_f32_result(rounded, || {
            // Only the MIN_NORMAL boundary enters here. Exact scaling moves
            // it into the normal range so the existing converter retains all
            // 24 significand bits before the tininess comparison.
            ptx_cvt_f64_to_f32(value * 2.0, rounding, false).abs() < 2.0 * f32::MIN_POSITIVE
        })
    } else {
        rounded
    }
}

/// Measured: `.ftz` on these forms canonicalizes NaN to `0x7fffffff`.
pub fn ptx_cvt_widen_to_f32(value: f32, ftz: bool) -> f32 {
    if !ftz {
        return value;
    }
    if value.is_nan() {
        return f32::from_bits(PTX_CVT_CANONICAL_NAN_F32);
    }
    flush_subnormal_f32(value)
}

/// `.ftz` still applies to the source.
pub fn ptx_cvt_f32_to_f64(value: f32, ftz: bool) -> f64 {
    f64::from(ptx_cvt_widen_to_f32(value, ftz))
}

pub(crate) fn narrow_step_toward_zero(bits: u16) -> u16 {
    let sign = bits & 0x8000;
    let magnitude = bits & 0x7fff;
    if magnitude == 0 {
        bits
    } else {
        sign | (magnitude - 1)
    }
}

/// `nearest` must have been rounded directly from `value`, not through a
/// narrower intermediate.
pub(crate) fn ptx_cvt_narrow_rounded(
    value: f64,
    rounding: PtxFloatRounding,
    nearest: u16,
    decode: fn(u16) -> f32,
) -> u16 {
    match rounding {
        PtxFloatRounding::NearestEven => return nearest,
        PtxFloatRounding::Zero
        | PtxFloatRounding::NegativeInfinity
        | PtxFloatRounding::PositiveInfinity => {}
        PtxFloatRounding::NearestAway => {
            unreachable!("half CVT has no .rna spelling")
        }
    }
    let decoded = f64::from(decode(nearest));
    let away = rounds_away_from_zero(rounding, value.is_sign_negative());
    if away && decoded.abs() < value.abs() {
        nearest + 1
    } else if !away && decoded.abs() > value.abs() {
        narrow_step_toward_zero(nearest)
    } else {
        nearest
    }
}

/// FP64 narrowing preserves the NaN sign/high payload and quiets it (B200).
/// Finite inputs reuse the exact dyadic codec, avoiding FP32 double rounding.
pub fn ptx_cvt_f64_to_low(
    value: f64,
    rounding: PtxFloatRounding,
    format: LowPrecisionFormat,
) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 48) as u16) & 0x8000;
    let fraction_bits = format.fraction_bits();
    if value.is_nan() {
        let payload = ((bits >> (52 - fraction_bits)) as u16) & ((1 << fraction_bits) - 1);
        return sign | format.infinity() | payload | (1 << (fraction_bits - 1));
    }
    if value.is_infinite() {
        return sign | format.infinity();
    }
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let significand = (bits & ((1_u64 << 52) - 1)) | (u64::from(exponent != 0) << 52);
    let nearest = encode_exact_low(
        sign != 0,
        &[significand],
        exponent.max(1) - 1023 - 52,
        format,
        false,
    );
    let decode = match format {
        LowPrecisionFormat::F16 => fp16_bits_to_f32,
        LowPrecisionFormat::Bf16 => bf16_bits_to_f32,
    };
    ptx_cvt_narrow_rounded(value, rounding, nearest, decode)
}

/// NaNs retain sign/payload and become quiet (B200).
pub fn ptx_cvt_low_to_f64(bits: u16, format: LowPrecisionFormat) -> f64 {
    if bits & 0x7fff > format.infinity() {
        let fraction_bits = format.fraction_bits();
        let payload = u64::from(bits & ((1 << fraction_bits) - 1)) << (52 - fraction_bits);
        return f64::from_bits((u64::from(bits & 0x8000) << 48) | 0x7ff8_0000_0000_0000 | payload);
    }
    f64::from(decode_low(bits, format))
}

pub(crate) fn narrow_is_infinite(bits: u16, exponent_mask: u16) -> bool {
    bits & 0x7fff == exponent_mask
}

pub(crate) fn ptx_cvt_narrow(
    value: f32,
    rounding: PtxFloatRounding,
    relu: bool,
    satfinite: bool,
    encode: fn(f32) -> u16,
    decode: fn(u16) -> f32,
    infinity: u16,
) -> u16 {
    if value.is_nan() {
        // Measured: `.relu` and `.satfinite` both leave this canonical NaN.
        return PTX_CVT_CANONICAL_NAN_NARROW;
    }
    let mut bits = ptx_cvt_narrow_rounded(f64::from(value), rounding, encode(value), decode);
    if satfinite && narrow_is_infinite(bits, infinity) {
        bits = narrow_step_toward_zero(bits);
    }
    if relu && bits & 0x8000 != 0 {
        bits = 0;
    }
    bits
}

pub fn ptx_cvt_f32_to_f16(
    value: f32,
    rounding: PtxFloatRounding,
    relu: bool,
    satfinite: bool,
) -> u16 {
    ptx_cvt_narrow(
        value,
        rounding,
        relu,
        satfinite,
        f32_to_fp16_bits,
        fp16_bits_to_f32,
        0x7c00,
    )
}

/// Agrees on NaN with `scalar::cuda_f32_to_bf16_bits` (bf16 rounding outside
/// `cvt`): both answer the `0x7fff` measured on hardware.
pub fn ptx_cvt_f32_to_bf16(
    value: f32,
    rounding: PtxFloatRounding,
    relu: bool,
    satfinite: bool,
) -> u16 {
    ptx_cvt_narrow(
        value,
        rounding,
        relu,
        satfinite,
        f32_to_bf16_bits,
        bf16_bits_to_f32,
        0x7f80,
    )
}

/// Comparing the discarded fraction plus the supplied random fraction with
/// one is exactly the PTX carry test. All operands are binary32 values or
/// powers of two; binary64 keeps this comparison exact even at half subnormal
/// boundaries.
pub fn ptx_cvt_half_rs<const RANDOM_BITS: u32>(
    value: f32,
    random: u16,
    relu: bool,
    satfinite: bool,
    convert: fn(f32, PtxFloatRounding, bool, bool) -> u16,
    decode: fn(u16) -> f32,
) -> u16 {
    let truncated = convert(value, PtxFloatRounding::Zero, relu, satfinite);
    if !value.is_finite() || (relu && value.is_sign_negative()) {
        return truncated;
    }
    let magnitude = truncated & 0x7fff;
    let base = f64::from(decode(magnitude));
    let next = f64::from(decode(magnitude + 1));
    if satfinite && next.is_infinite() {
        return truncated;
    }
    let step = if next.is_infinite() {
        // Infinity's rounding boundary is the next value at this precision,
        // not an infinite distance from MAX_NORM.
        base - f64::from(decode(magnitude - 1))
    } else {
        next - base
    };
    let units = f64::from(1_u32 << RANDOM_BITS);
    let carry = (f64::from(value.abs()) - base) * units >= step * (units - f64::from(random));
    truncated + u16::from(carry)
}

/// PTX 9.4 `.pzo` acts after conversion: applying it to the input would miss
/// negative values that round to zero.
pub fn ptx_cvt_pzo_u16(bits: u16) -> u16 {
    if bits & 0x7fff == 0 {
        0
    } else {
        bits
    }
}

pub fn ptx_cvt_pzo_u32(bits: u32) -> u32 {
    if bits & 0x7fff_ffff == 0 {
        0
    } else {
        bits
    }
}

pub fn ptx_cvt_pzo_narrow_x2(bits: u16, format: NarrowFloatFormat) -> u16 {
    debug_assert!(format.signed);
    let field_mask = (1_u16 << format.storage_bits) - 1;
    let value_mask = (1_u16 << format.width_bits) - 1;
    let sign_mask = u16::from(format.sign_mask());
    let normalize = |field: u16| {
        if field & value_mask == sign_mask {
            field & !sign_mask
        } else {
            field
        }
    };
    let low = normalize(bits & field_mask);
    let high = normalize((bits >> format.storage_bits) & field_mask);
    (high << format.storage_bits) | low
}

/// Measured behaviour that the ISA prose does not state:
///
/// * `.rn` and `.rz` answer the canonical tf32 NaN `0x7fffe000` for every NaN
///   input, dropping the sign.
/// * `.rna` instead rounds a NaN arithmetically, so a signalling NaN whose
///   payload lives in the discarded bits becomes infinity; the carry saturates
///   at `0x7fffe000` rather than reaching the sign bit.
/// * `.satfinite` clamps by stepping one tf32 ulp down from any result whose
///   exponent field is all ones, which is why `.rna.satfinite` of a quiet NaN
///   is `0x7fbfe000` rather than a NaN-class constant.
pub fn ptx_cvt_f32_to_tf32(
    value: f32,
    rounding: PtxFloatRounding,
    relu: bool,
    satfinite: bool,
) -> u32 {
    let source = value.to_bits();
    let sign = source & 0x8000_0000;
    let magnitude = source & 0x7fff_ffff;
    if rounding != PtxFloatRounding::NearestAway && value.is_nan() {
        // Measured: `.relu` and `.satfinite` both leave this canonical NaN.
        return 0x7fff_e000;
    }
    let mut bits = match rounding {
        PtxFloatRounding::NearestAway => {
            let carried = (magnitude + 0x1000) & !(TF32_ULP - 1);
            sign | carried.min(0x7fff_e000)
        }
        PtxFloatRounding::Zero => sign | (magnitude & !(TF32_ULP - 1)),
        PtxFloatRounding::NearestEven => f32_to_tf32(value).to_bits(),
        PtxFloatRounding::NegativeInfinity | PtxFloatRounding::PositiveInfinity => {
            unreachable!("PTX cvt.tf32.f32 admits only .rna, .rn and .rz")
        }
    };
    if satfinite && bits & 0x7f80_0000 == 0x7f80_0000 {
        bits = (bits & 0x8000_0000) | ((bits & 0x7fff_ffff) - TF32_ULP);
    }
    if relu && bits & 0x8000_0000 != 0 {
        bits = 0;
    }
    bits
}
