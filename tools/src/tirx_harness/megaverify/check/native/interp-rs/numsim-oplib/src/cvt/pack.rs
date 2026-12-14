use crate::cvt::formats::*;
use crate::cvt::*;
use crate::scalar::*;
pub fn make_float2(x: f32, y: f32) -> u64 {
    x.to_bits() as u64 | ((y.to_bits() as u64) << 32)
}

pub fn float2_x(value: u64) -> f32 {
    f32::from_bits(value as u32)
}

pub fn float2_y(value: u64) -> f32 {
    f32::from_bits((value >> 32) as u32)
}

/// PTX vector `mov`: the first lane occupies the least-significant bits.
pub fn ptx_mov_pack_b16x4(values: [u16; 4]) -> u64 {
    values
        .into_iter()
        .enumerate()
        .fold(0_u64, |packed, (lane, value)| {
            packed | (u64::from(value) << (lane * 16))
        })
}

pub fn ptx_mov_unpack_b16x4(value: u64) -> [u16; 4] {
    std::array::from_fn(|lane| (value >> (lane * 16)) as u16)
}

pub fn ptx_mov_pack_b32x4(values: [u32; 4]) -> U64x2 {
    [
        u64::from(values[0]) | (u64::from(values[1]) << 32),
        u64::from(values[2]) | (u64::from(values[3]) << 32),
    ]
}

pub fn ptx_mov_unpack_b32x4(value: U64x2) -> [u32; 4] {
    [
        value[0] as u32,
        (value[0] >> 32) as u32,
        value[1] as u32,
        (value[1] >> 32) as u32,
    ]
}

pub fn ptx_mov_unpack_b64x2(value: U64x2) -> [u64; 2] {
    value
}

pub fn ptx_cvt_pack<const BITS: u32, const SIGNED: bool>(a: i32, b: i32, c: u32) -> u32 {
    debug_assert!(matches!(BITS, 2 | 4 | 8 | 16));
    let (minimum, maximum) = if SIGNED {
        (-(1_i32 << (BITS - 1)), (1_i32 << (BITS - 1)) - 1)
    } else {
        (0, ((1_u32 << BITS) - 1) as i32)
    };
    let mask = (1_u32 << BITS) - 1;
    let field = |value: i32| value.clamp(minimum, maximum) as u32 & mask;
    let packed = field(b) | (field(a) << BITS);
    if BITS == 16 {
        packed
    } else {
        packed | (c << (2 * BITS))
    }
}

pub fn pack_bf16x2(lhs: f32, rhs: f32) -> u32 {
    let encode = |value: f32| {
        if value.is_nan() {
            0x7fff_u16
        } else {
            f32_to_bf16_bits(value)
        }
    };
    encode(lhs) as u32 | ((encode(rhs) as u32) << 16)
}

pub fn unpack_bf16x2(value: u32) -> u64 {
    make_float2(
        bf16_bits_to_f32(value as u16),
        bf16_bits_to_f32((value >> 16) as u16),
    )
}

/// `.relu` deliberately leaves NaN alone: that is the measured hardware
/// behaviour, not a "NaN is not positive" reading.
pub(crate) fn clamp_negative<const CLAMP: bool>(value: f32) -> f32 {
    if CLAMP && value.is_sign_negative() && !value.is_nan() {
        0.0_f32
    } else {
        value
    }
}

pub fn ptx_cvt_pack_narrow_x2<const CLAMP_NEGATIVE: bool>(
    high: f32,
    low: f32,
    format: NarrowFloatFormat,
) -> u16 {
    let encode = |value: f32| {
        f32_to_narrow_float_bits_rn_satfinite(clamp_negative::<CLAMP_NEGATIVE>(value), format)
    };
    (u16::from(encode(high)) << format.storage_bits) | u16::from(encode(low))
}

/// The unsigned UE5M3 destination converts a source's magnitude, matching the
/// ISA's unsigned narrow-float encoding.
pub fn ptx_cvt_pack_narrow_x2_rounded<const CLAMP_NEGATIVE: bool>(
    high: f32,
    low: f32,
    rounding: PtxFloatRounding,
    format: NarrowFloatFormat,
) -> u16 {
    let encode = |value: f32| {
        ptx_cvt_narrow_bits_satfinite(clamp_negative::<CLAMP_NEGATIVE>(value), rounding, format)
    };
    (u16::from(encode(high)) << format.storage_bits) | u16::from(encode(low))
}

/// UE5M3 without saturation, following CUDA 13.4's `cuda_fp8` contract.
/// Scaled callers must first flush source subnormals with their n1 preprocessing.
pub fn ptx_cvt_pack_ue5m3x2_unsaturated(
    high: f32,
    low: f32,
    rounding: PtxFloatRounding,
    scale: u8,
) -> u16 {
    let format = FLOAT8_UE5M3;
    let decode = |code| f64::from(narrow_float_bits_to_f32_checked(code, format).unwrap());
    let max = decode(format.max_finite_code);
    let midpoint = max + (max - decode(format.max_finite_code - 1)) / 2.0;
    let divisor = f64::from(float8_e8m0fnu_bits_to_f32(scale));
    let encode = |value: f32| {
        // Power-of-two scaling is exact in f64. Do not turn finite scaled
        // overflow into an artificial f32 infinity: RZ must still produce MAX.
        let magnitude = f64::from(value).abs() / divisor;
        if !magnitude.is_finite()
            || matches!(rounding, PtxFloatRounding::PositiveInfinity) && magnitude > max
            || matches!(rounding, PtxFloatRounding::NearestEven) && magnitude > midpoint
        {
            format.nan_code
        } else if magnitude > max {
            // The highest finite code is even, so RN's exact midpoint stays here.
            format.max_finite_code
        } else {
            ptx_cvt_narrow_bits_satfinite(magnitude as f32, rounding, format)
        }
    };
    (u16::from(encode(high)) << format.storage_bits) | u16::from(encode(low))
}

/// `.scaled::n1::ue8m0` flushes a source subnormal to positive zero before
/// dividing by the scale.
pub fn ptx_cvt_scaled_n1_f32(value: f32, scale: u8) -> f32 {
    let value = if value.is_subnormal() { 0.0 } else { value };
    value / float8_e8m0fnu_bits_to_f32(scale)
}

pub fn ptx_cvt_scaled_n1_f16(bits: u16, scale: u8) -> f32 {
    let flushed = if is_subnormal_f16_bits(bits) { 0 } else { bits };
    fp16_bits_to_f32(flushed) / float8_e8m0fnu_bits_to_f32(scale)
}

pub fn ptx_cvt_scaled_n1_bf16(bits: u16, scale: u8) -> f32 {
    let flushed = if bits & 0x7f80 == 0 && bits & 0x007f != 0 {
        0
    } else {
        bits
    };
    bf16_bits_to_f32(flushed) / float8_e8m0fnu_bits_to_f32(scale)
}

pub(crate) fn ptx_cvt_narrow_bits_satfinite(
    value: f32,
    rounding: PtxFloatRounding,
    format: NarrowFloatFormat,
) -> u8 {
    let nearest = f32_to_narrow_float_bits_rn_satfinite(value, format);
    if matches!(rounding, PtxFloatRounding::NearestEven) || !value.is_finite() || value == 0.0 {
        return nearest;
    }

    let sign_mask = format.sign_mask();
    let sign = nearest & sign_mask;
    let nearest_magnitude = nearest & !sign_mask;
    let magnitude = value.abs();
    let nearest_value = narrow_float_bits_to_f32_checked(nearest_magnitude, format)
        .expect("satfinite narrow conversion never selects a NaN code");
    let toward_zero = if nearest_value > magnitude {
        nearest_magnitude.saturating_sub(1)
    } else {
        nearest_magnitude
    };

    match rounding {
        PtxFloatRounding::Zero => sign | toward_zero,
        PtxFloatRounding::PositiveInfinity if format.signed && value.is_sign_negative() => {
            sign | toward_zero
        }
        PtxFloatRounding::PositiveInfinity => {
            let truncated = narrow_float_bits_to_f32_checked(toward_zero, format)
                .expect("a finite magnitude's predecessor is finite");
            let upward = if truncated < magnitude {
                toward_zero.saturating_add(1).min(format.max_finite_code)
            } else {
                toward_zero
            };
            sign | upward
        }
        PtxFloatRounding::NearestEven => nearest,
        PtxFloatRounding::NearestAway | PtxFloatRounding::NegativeInfinity => {
            unreachable!("unsupported packed narrow-float rounding mode")
        }
    }
}

pub fn ptx_cvt_pack_narrow_x4<const CLAMP_NEGATIVE: bool>(
    values: [f32; 4],
    randoms: [u16; 4],
    format: NarrowFloatFormat,
) -> u32 {
    let mut packed = 0_u32;
    for (index, (value, random)) in values.into_iter().zip(randoms).enumerate() {
        let code =
            f32_to_narrow_float_bits_rs(clamp_negative::<CLAMP_NEGATIVE>(value), random, format);
        packed |= u32::from(code) << (format.storage_bits * (3 - index as u32));
    }
    packed
}

/// Established on an NVIDIA B200: each *pair* of primaries shares one sixteen
/// bit field, the first primary of the pair reading it bit-reversed and the
/// second as written.
pub fn ptx_cvt_rs_randoms(rbits: u32, format: NarrowFloatFormat) -> [u16; 4] {
    let (high, low) = if format.storage_bits == 8 {
        ((rbits >> 16) as u16, rbits as u16)
    } else {
        (
            ((rbits >> 8) & 0xff) as u16 | ((((rbits >> 24) & 0xff) as u16) << 8),
            (rbits & 0xff) as u16 | ((((rbits >> 16) & 0xff) as u16) << 8),
        )
    };
    [high.reverse_bits(), high, low.reverse_bits(), low]
}

pub fn ptx_cvt_unpack_narrow_x2_f16x2<const CLAMP_NEGATIVE: bool>(
    value: u16,
    format: NarrowFloatFormat,
) -> u32 {
    let convert = |code: u8| -> u16 {
        match narrow_float_bits_to_f32_checked(code, format) {
            None => WIDE_CANONICAL_NAN,
            Some(decoded) if CLAMP_NEGATIVE && decoded.is_sign_negative() => 0,
            Some(decoded) => f32_to_fp16_bits(decoded),
        }
    };
    let (high, low) = split_packed_pair(value, format);
    (u32::from(convert(high)) << 16) | u32::from(convert(low))
}

pub fn ptx_cvt_unpack_narrow_x2_bf16x2<const CLAMP_NEGATIVE: bool, const SATURATE_FINITE: bool>(
    value: u16,
    format: NarrowFloatFormat,
) -> u32 {
    let convert = |code: u8| -> u16 {
        match narrow_float_bits_to_f32_checked(code, format) {
            None => WIDE_CANONICAL_NAN,
            Some(decoded) if CLAMP_NEGATIVE && decoded.is_sign_negative() => 0,
            Some(decoded) if SATURATE_FINITE && decoded.is_infinite() => {
                saturate_bf16(decoded.is_sign_negative())
            }
            Some(decoded) => f32_to_bf16_bits(decoded),
        }
    };
    let (high, low) = split_packed_pair(value, format);
    (u32::from(convert(high)) << 16) | u32::from(convert(low))
}

/// The product is formed in binary32 and narrowed once. That is exact, not a
/// convenience: an element carries at most four significant bits and the
/// factor is an exact power of two in `2^-127 ..= 2^127`. Every product within
/// binary32's range is exact; a product outside it has already overflowed
/// bfloat16. `every_reachable_scaled_product_is_exact_or_already_overflows_bf16`
/// pins that over all 197625 reachable pairs.
pub fn ptx_cvt_unpack_scaled_bf16x2<const CLAMP_NEGATIVE: bool, const SATURATE_FINITE: bool>(
    value: u16,
    scale: u16,
    format: NarrowFloatFormat,
) -> u32 {
    let convert = |code: u8, scale_code: u8| -> u16 {
        let Some(decoded) = narrow_float_bits_to_f32_checked(code, format) else {
            return WIDE_CANONICAL_NAN;
        };
        if scale_code == E8M0_NAN_CODE {
            return WIDE_CANONICAL_NAN;
        }
        let scaled = decoded * float8_e8m0fnu_bits_to_f32(scale_code);
        if CLAMP_NEGATIVE && scaled.is_sign_negative() {
            return 0;
        }
        let rounded = f32_to_bf16_bits(scaled);
        if SATURATE_FINITE && rounded & 0x7fff == BF16_INFINITY {
            return saturate_bf16(rounded & 0x8000 != 0);
        }
        rounded
    };
    let (high, low) = split_packed_pair(value, format);
    (u32::from(convert(high, (scale >> 8) as u8)) << 16) | u32::from(convert(low, scale as u8))
}

/// S2F6 is a signed two's-complement byte in units of 1/64, not FP6.
pub fn ptx_cvt_pack_s2f6x2(high: f32, low: f32, scale: u16, relu: bool) -> u16 {
    let convert = |value: f32, scale: u8| {
        let value = value / float8_e8m0fnu_bits_to_f32(scale);
        if value.is_nan() {
            return 127_u8;
        }
        let value = if relu { value.max(0.0) } else { value };
        // Power-of-two scaling is exact near every fixed-point midpoint;
        // values overflowing binary32 already require fixed-point saturation.
        (value * 64.0).round_ties_even().clamp(-128.0, 127.0) as i8 as u8
    };
    (u16::from(convert(high, (scale >> 8) as u8)) << 8) | u16::from(convert(low, scale as u8))
}

pub fn ptx_cvt_unpack_s2f6x2(value: u16, scale: u16, relu: bool, satfinite: bool) -> u32 {
    let convert = |code: u8, scale: u8| {
        let decoded = f32::from(code as i8) / 64.0;
        let scaled = decoded * float8_e8m0fnu_bits_to_f32(scale);
        ptx_cvt_f32_to_bf16(scaled, PtxFloatRounding::NearestEven, relu, satfinite)
    };
    (u32::from(convert((value >> 8) as u8, (scale >> 8) as u8)) << 16)
        | u32::from(convert(value as u8, scale as u8))
}

pub fn ptx_cvt_pack_e8m0x2_f32<const ROUND_UP: bool, const SATURATE: bool>(
    high: f32,
    low: f32,
) -> u16 {
    let encode = f32_to_float8_e8m0fnu_bits_rounded::<ROUND_UP, SATURATE>;
    (u16::from(encode(high)) << 8) | u16::from(encode(low))
}

pub fn ptx_cvt_pack_e8m0x2_bf16x2<const ROUND_UP: bool, const SATURATE: bool>(value: u32) -> u16 {
    ptx_cvt_pack_e8m0x2_f32::<ROUND_UP, SATURATE>(
        bf16_bits_to_f32((value >> 16) as u16),
        bf16_bits_to_f32(value as u16),
    )
}

pub fn ptx_cvt_unpack_e8m0x2_bf16x2(value: u16) -> u32 {
    let convert = |code: u8| -> u16 {
        if code == E8M0_NAN_CODE {
            WIDE_CANONICAL_NAN
        } else {
            f32_to_bf16_bits(float8_e8m0fnu_bits_to_f32(code))
        }
    };
    (u32::from(convert((value >> 8) as u8)) << 16) | u32::from(convert(value as u8))
}

pub(crate) fn split_packed_pair(value: u16, format: NarrowFloatFormat) -> (u8, u8) {
    let mask = (1_u16 << format.width_bits) - 1;
    (
        ((value >> format.storage_bits) & mask) as u8,
        (value & mask) as u8,
    )
}

pub(crate) fn saturate_bf16(negative: bool) -> u16 {
    if negative {
        0x8000 | BF16_MAX_FINITE
    } else {
        BF16_MAX_FINITE
    }
}

pub(crate) const WIDE_CANONICAL_NAN: u16 = 0x7fff;

pub(crate) const BF16_MAX_FINITE: u16 = 0x7f7f;

pub(crate) const BF16_INFINITY: u16 = 0x7f80;

pub(crate) const E8M0_NAN_CODE: u8 = 0xff;

pub fn hmin2_bf16(lhs: u32, rhs: u32) -> u32 {
    low_minmax2(lhs, rhs, LowPrecisionFormat::Bf16, false)
}

pub fn hmin2_f16(lhs: u32, rhs: u32) -> u32 {
    low_minmax2(lhs, rhs, LowPrecisionFormat::F16, false)
}

pub fn hmax2_bf16(lhs: u32, rhs: u32) -> u32 {
    low_minmax2(lhs, rhs, LowPrecisionFormat::Bf16, true)
}

pub fn hmax2_f16(lhs: u32, rhs: u32) -> u32 {
    low_minmax2(lhs, rhs, LowPrecisionFormat::F16, true)
}

pub(crate) fn low_minmax2(lhs: u32, rhs: u32, format: LowPrecisionFormat, maximum: bool) -> u32 {
    let component = |shift| {
        u32::from(low_minmax(
            (lhs >> shift) as u16,
            (rhs >> shift) as u16,
            format,
            false,
            false,
            false,
            maximum,
        ))
    };
    component(0) | (component(16) << 16)
}

/// Comparing ordered encodings gives PTX's `-0 < +0` and avoids host
/// floating-point conversion or rounding, including for BF16 subnormals.
pub fn low_minmax(
    lhs: u16,
    rhs: u16,
    format: LowPrecisionFormat,
    ftz: bool,
    propagate_nan: bool,
    xor_sign: bool,
    maximum: bool,
) -> u16 {
    let sign = (lhs ^ rhs) & 0x8000;
    let prepare = |bits| {
        let bits = if ftz {
            format.flush_subnormal(bits)
        } else {
            bits
        };
        if xor_sign {
            bits & 0x7fff
        } else {
            bits
        }
    };
    let (lhs, rhs) = (prepare(lhs), prepare(rhs));
    let (lhs_nan, rhs_nan) = (
        lhs & 0x7fff > format.infinity(),
        rhs & 0x7fff > format.infinity(),
    );
    if (lhs_nan && rhs_nan) || (propagate_nan && (lhs_nan || rhs_nan)) {
        return WIDE_CANONICAL_NAN;
    }
    let order = |bits: u16| {
        if bits & 0x8000 != 0 {
            !bits
        } else {
            bits ^ 0x8000
        }
    };
    let result = if lhs_nan || (!rhs_nan && (order(lhs) > order(rhs)) != maximum) {
        rhs
    } else {
        lhs
    };
    if xor_sign {
        (result & 0x7fff) | sign
    } else {
        result
    }
}

pub fn fp8x4_e4m3_from_float4(x: f32, y: f32, z: f32, w: f32) -> u32 {
    f32_to_float8_e4m3fn_bits(x) as u32
        | ((f32_to_float8_e4m3fn_bits(y) as u32) << 8)
        | ((f32_to_float8_e4m3fn_bits(z) as u32) << 16)
        | ((f32_to_float8_e4m3fn_bits(w) as u32) << 24)
}

pub(crate) fn pack_f32x2(low: f32, high: f32) -> u64 {
    u64::from(low.to_bits()) | (u64::from(high.to_bits()) << 32)
}

pub(crate) fn pack_f32x2_result(low: f32, high: f32) -> u64 {
    pack_f32x2(
        cuda_canonicalize_nan_f32(low),
        cuda_canonicalize_nan_f32(high),
    )
}

pub fn add_f32x2(lhs: u64, rhs: u64, mode: RoundingMode, ftz: bool) -> u64 {
    let lhs_x = f32::from_bits(lhs as u32);
    let lhs_y = f32::from_bits((lhs >> 32) as u32);
    let rhs_x = f32::from_bits(rhs as u32);
    let rhs_y = f32::from_bits((rhs >> 32) as u32);
    let operation = if ftz { add_f32_ftz } else { add_f32 };
    pack_f32x2_result(operation(lhs_x, rhs_x, mode), operation(lhs_y, rhs_y, mode))
}

pub fn fma_f32x2(lhs: u64, rhs: u64, addend: u64, mode: RoundingMode, ftz: bool) -> u64 {
    let lhs_x = f32::from_bits(lhs as u32);
    let lhs_y = f32::from_bits((lhs >> 32) as u32);
    let rhs_x = f32::from_bits(rhs as u32);
    let rhs_y = f32::from_bits((rhs >> 32) as u32);
    let addend_x = f32::from_bits(addend as u32);
    let addend_y = f32::from_bits((addend >> 32) as u32);
    let operation = if ftz { fma_f32_ftz } else { fma_f32 };
    pack_f32x2_result(
        operation(lhs_x, rhs_x, addend_x, mode),
        operation(lhs_y, rhs_y, addend_y, mode),
    )
}

pub fn sub_f32x2(lhs: u64, rhs: u64, mode: RoundingMode, ftz: bool) -> u64 {
    let lhs_low = f32::from_bits(lhs as u32);
    let lhs_high = f32::from_bits((lhs >> 32) as u32);
    let rhs_low = f32::from_bits(rhs as u32);
    let rhs_high = f32::from_bits((rhs >> 32) as u32);
    let operation = if ftz { sub_f32_ftz } else { sub_f32 };
    pack_f32x2_result(
        operation(lhs_low, rhs_low, mode),
        operation(lhs_high, rhs_high, mode),
    )
}

pub fn mul_f32x2(lhs: u64, rhs: u64, mode: RoundingMode, ftz: bool) -> u64 {
    let lhs_low = f32::from_bits(lhs as u32);
    let lhs_high = f32::from_bits((lhs >> 32) as u32);
    let rhs_low = f32::from_bits(rhs as u32);
    let rhs_high = f32::from_bits((rhs >> 32) as u32);
    let operation = if ftz { mul_f32_ftz } else { mul_f32 };
    pack_f32x2_result(
        operation(lhs_low, rhs_low, mode),
        operation(lhs_high, rhs_high, mode),
    )
}
