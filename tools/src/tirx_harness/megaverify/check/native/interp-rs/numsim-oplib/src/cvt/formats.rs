use numsim_types::Dtype;

pub fn f32_to_fp16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let fraction = bits & 0x007f_ffff;

    if exponent == 0xff {
        if fraction == 0 {
            return sign | 0x7c00;
        }
        let payload = ((fraction >> 13) as u16) | 0x0200;
        return sign | 0x7c00 | payload;
    }

    // Every binary32 subnormal is smaller than half of the least binary16
    // subnormal, so it rounds to signed zero.
    if exponent == 0 {
        return sign;
    }

    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        let significand = fraction | 0x0080_0000;
        let rounded = round_shift_right_even(significand, (14 - half_exponent) as u32);
        return sign | rounded as u16;
    }

    let rounded_fraction = round_shift_right_even(fraction, 13);
    let encoded = ((half_exponent as u32) << 10) + rounded_fraction;
    if encoded >= 0x7c00 {
        sign | 0x7c00
    } else {
        sign | encoded as u16
    }
}

#[inline]
pub fn fp16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exponent = ((bits >> 10) & 0x1f) as u32;
    let fraction = (bits & 0x03ff) as u32;

    let decoded = match exponent {
        0 if fraction == 0 => sign,
        0 => {
            let leading_zeros = fraction.leading_zeros() - (u32::BITS - 10);
            let normalized_fraction = (fraction << (leading_zeros + 1)) & 0x03ff;
            let decoded_exponent = (127 - 15 - leading_zeros) << 23;
            sign | decoded_exponent | (normalized_fraction << 13)
        }
        0x1f => sign | 0x7f80_0000 | (fraction << 13),
        _ => sign | ((exponent + (127 - 15)) << 23) | (fraction << 13),
    };
    f32::from_bits(decoded)
}

pub fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let exponent = bits & 0x7f80_0000;
    let fraction = bits & 0x007f_ffff;
    if exponent == 0x7f80_0000 && fraction != 0 {
        // Keep the narrowed value a quiet NaN rather than infinity.
        return ((bits >> 16) as u16) | 0x0040;
    }
    let tie = (bits >> 16) & 1;
    bits.wrapping_add(0x7fff + tie).wrapping_shr(16) as u16
}

#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

pub fn f32_to_tf32(value: f32) -> f32 {
    let bits = value.to_bits();
    let exponent = bits & 0x7f80_0000;
    if exponent == 0x7f80_0000 {
        return value;
    }
    let tie = (bits >> 13) & 1;
    f32::from_bits(bits.wrapping_add(0x0fff + tie) & 0xffff_e000)
}

pub fn float8_e4m3fn_bits_to_f32(bits: u8) -> f32 {
    let sign = if bits & 0x80 != 0 { -1.0_f32 } else { 1.0_f32 };
    let exponent = ((bits >> 3) & 0x0f) as i32;
    let mantissa = (bits & 0x07) as f32;
    if exponent == 0x0f && bits & 0x07 == 0x07 {
        return f32::NAN;
    }
    let magnitude = if exponent == 0 {
        (mantissa / 8.0_f32) * 2.0_f32.powi(-6)
    } else {
        (1.0_f32 + mantissa / 8.0_f32) * 2.0_f32.powi(exponent - 7)
    };
    sign * magnitude
}

pub fn f32_to_float8_e4m3fn_bits(value: f32) -> u8 {
    f32_to_narrow_float_bits_rn_satfinite(value, FLOAT8_E4M3)
}

#[cfg(test)]
pub(crate) fn f32_to_float8_e4m3fn_bits_search(value: f32) -> u8 {
    if value.is_nan() {
        return 0x7f;
    }
    let sign = if value.is_sign_negative() { 0x80 } else { 0 };
    let magnitude = value.abs();
    let mut best = 0_u8;
    let mut best_distance = f32::INFINITY;
    for code in 0_u8..=0x7e {
        let candidate = float8_e4m3fn_bits_to_f32(code);
        let distance = (candidate - magnitude).abs();
        if distance < best_distance || (distance == best_distance && code & 1 == 0) {
            best = code;
            best_distance = distance;
        }
    }
    sign | best
}

#[cfg(test)]
mod e4m3_tests {
    #[test]
    fn e4m3_encoder_matches_the_nearest_code_search() {
        for hi in 0..=u16::MAX as u32 {
            for lo in [0, 0x8000, 0x7fff, 0x8001, 0xffff] {
                let v = f32::from_bits((hi << 16) | lo);
                assert_eq!(
                    super::f32_to_float8_e4m3fn_bits(v),
                    super::f32_to_float8_e4m3fn_bits_search(v),
                    "{:#010x}",
                    v.to_bits()
                );
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NarrowFloatSpecials {
    Ieee,
    NanOnly,
    Finite,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NarrowFloatFormat {
    pub width_bits: u32,
    pub storage_bits: u32,
    pub signed: bool,
    pub mantissa_bits: u32,
    pub exponent_bias: i32,
    pub max_finite_code: u8,
    /// What a NaN input converts to; for the pre-PTX-9.4 formats, measured on
    /// an NVIDIA B200 (driver 595.58.03, CUDA 13.2).
    pub nan_code: u8,
    pub specials: NarrowFloatSpecials,
}

impl NarrowFloatFormat {
    pub const fn sign_mask(self) -> u8 {
        if self.signed {
            1 << (self.width_bits - 1)
        } else {
            0
        }
    }

    const fn exponent_bits(self) -> u32 {
        self.width_bits - self.mantissa_bits - self.signed as u32
    }

    pub const fn of_dtype(dtype: Dtype) -> Option<Self> {
        Some(match dtype {
            Dtype::E4M3 => FLOAT8_E4M3,
            Dtype::E5M2 => FLOAT8_E5M2,
            Dtype::E2M3 => FLOAT6_E2M3,
            Dtype::E3M2 => FLOAT6_E3M2,
            Dtype::E2M1 => FLOAT4_E2M1,
            Dtype::UE5M3 => FLOAT8_UE5M3,
            _ => return None,
        })
    }
}

pub const FLOAT8_E4M3: NarrowFloatFormat = NarrowFloatFormat {
    width_bits: 8,
    storage_bits: 8,
    signed: true,
    mantissa_bits: 3,
    exponent_bias: 7,
    max_finite_code: 0x7e,
    nan_code: 0x7f,
    specials: NarrowFloatSpecials::NanOnly,
};

pub const FLOAT8_E5M2: NarrowFloatFormat = NarrowFloatFormat {
    width_bits: 8,
    storage_bits: 8,
    signed: true,
    mantissa_bits: 2,
    exponent_bias: 15,
    max_finite_code: 0x7b,
    nan_code: 0x7f,
    specials: NarrowFloatSpecials::Ieee,
};

pub const FLOAT4_E2M1: NarrowFloatFormat = NarrowFloatFormat {
    width_bits: 4,
    storage_bits: 4,
    signed: true,
    mantissa_bits: 1,
    exponent_bias: 1,
    max_finite_code: 0x07,
    nan_code: 0x07,
    specials: NarrowFloatSpecials::Finite,
};

pub const FLOAT6_E2M3: NarrowFloatFormat = NarrowFloatFormat {
    width_bits: 6,
    storage_bits: 8,
    signed: true,
    mantissa_bits: 3,
    exponent_bias: 1,
    max_finite_code: 0x1f,
    nan_code: 0x1f,
    specials: NarrowFloatSpecials::Finite,
};

pub const FLOAT6_E3M2: NarrowFloatFormat = NarrowFloatFormat {
    width_bits: 6,
    storage_bits: 8,
    signed: true,
    mantissa_bits: 2,
    exponent_bias: 3,
    max_finite_code: 0x1f,
    nan_code: 0x1f,
    specials: NarrowFloatSpecials::Finite,
};

pub const FLOAT8_UE5M3: NarrowFloatFormat = NarrowFloatFormat {
    width_bits: 8,
    storage_bits: 8,
    signed: false,
    mantissa_bits: 3,
    exponent_bias: 15,
    max_finite_code: 0xfe,
    nan_code: 0xff,
    specials: NarrowFloatSpecials::NanOnly,
};

/// Binary32 subnormals are below half of the least narrow-float subnormal, so
/// they become a signed zero.
pub fn f32_to_narrow_float_bits_rn_satfinite(value: f32, format: NarrowFloatFormat) -> u8 {
    let (sign, exponent, fraction) = split_binary32(value, format);

    if exponent == 0xff {
        if fraction != 0 {
            return format.nan_code;
        }
        return sign | format.max_finite_code;
    }
    if exponent == 0 {
        return sign;
    }

    let target_exponent = exponent - 127 + format.exponent_bias;
    if target_exponent <= 0 {
        let shift = 24 - format.mantissa_bits as i32 - target_exponent;
        if shift >= 25 {
            return sign;
        }
        let code = round_shift_right_even(fraction | 0x0080_0000, shift as u32);
        return sign | code as u8;
    }

    let code = ((target_exponent as u32) << format.mantissa_bits)
        + round_shift_right_even(fraction, 23 - format.mantissa_bits);
    sign | code.min(u32::from(format.max_finite_code)) as u8
}

/// The significand bits below the random field cannot carry on their own —
/// their greatest value is one short of the field — so truncating them and
/// keeping them are the same function.
pub fn f32_to_narrow_float_bits_rs(value: f32, random: u16, format: NarrowFloatFormat) -> u8 {
    let (sign, exponent, fraction) = split_binary32(value, format);

    if exponent == 0xff {
        if fraction != 0 {
            return format.nan_code;
        }
        return sign | format.max_finite_code;
    }
    if exponent == 0 {
        return sign;
    }

    let random = u32::from(random);
    let target_exponent = exponent - 127 + format.exponent_bias;
    if target_exponent <= 0 {
        let shift = 24 - format.mantissa_bits as i32 - target_exponent;
        // Beyond this the random field alone cannot reach the kept part, and
        // neither can it plus the whole significand.
        if shift >= 40 {
            return sign;
        }
        let significand = u64::from(fraction | 0x0080_0000);
        let biased = significand + (u64::from(random) << (shift - 16));
        return sign | (biased >> shift) as u8;
    }

    let shift = 23 - format.mantissa_bits;
    let code = ((target_exponent as u32) << format.mantissa_bits)
        + ((fraction + (random << (shift - 16))) >> shift);
    sign | code.min(u32::from(format.max_finite_code)) as u8
}

fn split_binary32(value: f32, format: NarrowFloatFormat) -> (u8, i32, u32) {
    let bits = value.to_bits();
    let sign = if bits & 0x8000_0000 != 0 {
        format.sign_mask()
    } else {
        0
    };
    (sign, ((bits >> 23) & 0xff) as i32, bits & 0x007f_ffff)
}

/// Every finite value of these formats is exactly representable in bfloat16
/// and binary32, and in binary16 except UE5M3 values above 65504, so the caller
/// re-encodes without a second rounding step.
pub fn narrow_float_bits_to_f32_checked(bits: u8, format: NarrowFloatFormat) -> Option<f32> {
    let mantissa_bits = format.mantissa_bits;
    let exponent_mask = (1_u8 << format.exponent_bits()) - 1;
    let fraction_mask = (1_u8 << mantissa_bits) - 1;
    let sign = (u32::from(bits & format.sign_mask())) << (32 - format.width_bits);
    let exponent = (bits >> mantissa_bits) & exponent_mask;
    let fraction = bits & fraction_mask;

    if exponent == exponent_mask {
        match format.specials {
            NarrowFloatSpecials::Ieee => {
                if fraction == 0 {
                    return Some(f32::from_bits(sign | 0x7f80_0000));
                }
                return None;
            }
            NarrowFloatSpecials::NanOnly if fraction == fraction_mask => return None,
            _ => {}
        }
    }
    if exponent == 0 {
        if fraction == 0 {
            return Some(f32::from_bits(sign));
        }
        let leading = u8::BITS - fraction.leading_zeros();
        let shift = mantissa_bits + 1 - leading;
        let normalized = (u32::from(fraction) << shift) & u32::from(fraction_mask);
        let biased = (127 - format.exponent_bias + 1 - shift as i32) as u32;
        return Some(f32::from_bits(
            sign | (biased << 23) | (normalized << (23 - mantissa_bits)),
        ));
    }
    let biased = (i32::from(exponent) + 127 - format.exponent_bias) as u32;
    Some(f32::from_bits(
        sign | (biased << 23) | (u32::from(fraction) << (23 - mantissa_bits)),
    ))
}

/// Built from the bit pattern rather than `powi` (perf: the block-scale reads
/// decode one scale per row per MMA).
#[inline]
pub fn float8_e8m0fnu_bits_to_f32(bits: u8) -> f32 {
    match bits {
        0xff => f32::NAN,
        0 => f32::from_bits(0x0040_0000),
        _ => f32::from_bits(u32::from(bits) << 23),
    }
}

#[inline]
pub fn float4_e2m1fn_bits_to_f32(bits: u8) -> f32 {
    const VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let bits = bits & 0x0f;
    let magnitude = VALUES[usize::from(bits & 0x07)];
    if bits & 0x08 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

pub fn f32_to_float8_e8m0fnu_bits(value: f32) -> u8 {
    if value.is_nan() {
        return 0xff;
    }
    if value <= 0.0_f32 {
        return 0;
    }
    let exponent = crate::scalar::det::log2_f32(value).round_ties_even().clamp(-127.0, 127.0) as i32;
    (exponent + 127) as u8
}

/// The exponent is read from the bit pattern rather than through `log2`, which
/// rounds a magnitude just below a power of two up to the exact power and then
/// reports an exponent one too high.
pub fn f32_to_float8_e8m0fnu_bits_rounded<const ROUND_UP: bool, const SATURATE: bool>(
    value: f32,
) -> u8 {
    let ceiling: i32 = if SATURATE { 0xfe } else { 0xff };
    let bits = value.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32;
    let fraction = bits & 0x007f_ffff;

    if exponent == 0xff {
        return if fraction != 0 { 0xff } else { ceiling as u8 };
    }
    if exponent == 0 {
        if fraction == 0 {
            return 0;
        }
        let floor_log2 = (32 - fraction.leading_zeros()) as i32 - 1 - 149;
        let inexact = i32::from(ROUND_UP && !fraction.is_power_of_two());
        return (floor_log2 + 127 + inexact).clamp(0, ceiling) as u8;
    }
    let inexact = i32::from(ROUND_UP && fraction != 0);
    (exponent + inexact).clamp(0, ceiling) as u8
}

fn round_shift_right_even(value: u32, shift: u32) -> u32 {
    debug_assert!((1..u32::BITS).contains(&shift));
    let quotient = value >> shift;
    let remainder_mask = (1_u32 << shift) - 1;
    let remainder = value & remainder_mask;
    let halfway = 1_u32 << (shift - 1);
    quotient + u32::from(remainder > halfway || (remainder == halfway && quotient & 1 != 0))
}

#[cfg(test)]
mod codec_tests {

    #[test]
    fn e8m0_decode_matches_powi_exhaustively() {
        for bits in 0..=255_u8 {
            let reference = if bits == 0xff {
                f32::NAN
            } else {
                2.0_f32.powi(i32::from(bits) - 127)
            };
            assert_eq!(
                float8_e8m0fnu_bits_to_f32(bits).to_bits(),
                reference.to_bits(),
                "{bits:#04x}"
            );
        }
    }

    use super::*;

    #[test]
    fn fp16_known_values_and_rounding_edges() {
        assert_eq!(f32_to_fp16_bits(0.0), 0x0000);
        assert_eq!(f32_to_fp16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_fp16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_fp16_bits(-2.0), 0xc000);
        assert_eq!(f32_to_fp16_bits(65_504.0), 0x7bff);
        assert_eq!(f32_to_fp16_bits(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_fp16_bits(f32::NEG_INFINITY), 0xfc00);
        assert_eq!(f32_to_fp16_bits(2.0_f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_fp16_bits(2.0_f32.powi(-14)), 0x0400);

        let one = fp16_bits_to_f32(0x3c00);
        let next = fp16_bits_to_f32(0x3c01);
        let halfway = one + (next - one) * 0.5;
        assert_eq!(f32_to_fp16_bits(halfway), 0x3c00);
        let next_even = fp16_bits_to_f32(0x3c02);
        let odd_halfway = next + (next_even - next) * 0.5;
        assert_eq!(f32_to_fp16_bits(odd_halfway), 0x3c02);
    }

    #[test]
    fn every_non_nan_fp16_value_round_trips_exactly() {
        for bits in 0_u16..=u16::MAX {
            let exponent = bits & 0x7c00;
            let fraction = bits & 0x03ff;
            if exponent != 0x7c00 || fraction == 0 {
                assert_eq!(f32_to_fp16_bits(fp16_bits_to_f32(bits)), bits);
            }
        }
    }

    #[test]
    fn float8_codecs_cover_known_values_and_finite_saturation() {
        assert_eq!(float8_e4m3fn_bits_to_f32(0x00), 0.0);
        assert_eq!(float8_e4m3fn_bits_to_f32(0x38), 1.0);
        assert_eq!(float8_e4m3fn_bits_to_f32(0xb8), -1.0);
        assert!(float8_e4m3fn_bits_to_f32(0x7f).is_nan());
        assert_eq!(f32_to_float8_e4m3fn_bits(1.0), 0x38);
        assert_eq!(f32_to_float8_e4m3fn_bits(-1.0), 0xb8);
        assert_eq!(f32_to_float8_e4m3fn_bits(f32::INFINITY), 0x7e);

        assert_eq!(float8_e8m0fnu_bits_to_f32(127), 1.0);
        assert_eq!(float8_e8m0fnu_bits_to_f32(128), 2.0);
        assert!(float8_e8m0fnu_bits_to_f32(0xff).is_nan());
        assert_eq!(f32_to_float8_e8m0fnu_bits(1.0), 127);
        assert_eq!(f32_to_float8_e8m0fnu_bits(2.0), 128);

        assert_eq!(float4_e2m1fn_bits_to_f32(0x0), 0.0);
        assert_eq!(float4_e2m1fn_bits_to_f32(0x7), 6.0);
        assert_eq!(float4_e2m1fn_bits_to_f32(0xf), -6.0);
    }

    /// Directed cases from an NVIDIA B200 (driver 595.58.03, CUDA 13.2).
    #[test]
    fn packed_float8_rn_satfinite_encode_matches_hardware() {
        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(0.0, FLOAT8_E4M3),
            0x00
        );
        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(-0.0, FLOAT8_E4M3),
            0x80
        );
        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(f32::from_bits(0x0000_0001), FLOAT8_E5M2),
            0x00
        );
        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(f32::from_bits(0x8000_0001), FLOAT8_E5M2),
            0x80
        );

        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(1.0, FLOAT8_E4M3),
            0x38
        );
        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(1.0625, FLOAT8_E4M3),
            0x38
        );
        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(1.1875, FLOAT8_E4M3),
            0x3a
        );

        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(2.0_f32.powi(-9), FLOAT8_E4M3),
            0x01
        );
        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(2.0_f32.powi(-10), FLOAT8_E4M3),
            0x00
        );
        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(2.0_f32.powi(-16), FLOAT8_E5M2),
            0x01
        );
        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(2.0_f32.powi(-17), FLOAT8_E5M2),
            0x00
        );

        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(448.0, FLOAT8_E4M3),
            0x7e
        );
        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(464.0, FLOAT8_E4M3),
            0x7e
        );
        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(-512.0, FLOAT8_E4M3),
            0xfe
        );
        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(f32::INFINITY, FLOAT8_E4M3),
            0x7e
        );
        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(57344.0, FLOAT8_E5M2),
            0x7b
        );
        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(61440.0, FLOAT8_E5M2),
            0x7b
        );
        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(f32::NEG_INFINITY, FLOAT8_E5M2),
            0xfb
        );

        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(f32::NAN, FLOAT8_E4M3),
            0x7f
        );
        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(-f32::NAN, FLOAT8_E5M2),
            0x7f
        );
        assert_eq!(
            f32_to_narrow_float_bits_rn_satfinite(f32::from_bits(0x7f80_0001), FLOAT8_E4M3),
            0x7f
        );
    }

    #[test]
    fn packed_narrow_float_decode_round_trips_every_finite_encoding() {
        for format in [
            FLOAT8_E4M3,
            FLOAT8_E5M2,
            FLOAT4_E2M1,
            FLOAT6_E2M3,
            FLOAT6_E3M2,
            FLOAT8_UE5M3,
        ] {
            let last = (1_u16 << format.width_bits) - 1;
            for code in (0..=last).map(|code| code as u8) {
                match narrow_float_bits_to_f32_checked(code, format) {
                    None => {}
                    Some(value) if value.is_infinite() => {
                        assert_eq!(format.specials, NarrowFloatSpecials::Ieee);
                        assert_eq!(code & 0x7f, 0x7c);
                    }
                    Some(value) => {
                        assert_eq!(
                            f32_to_narrow_float_bits_rn_satfinite(value, format),
                            code,
                            "code {code:#04x} did not round-trip"
                        );
                    }
                }
            }
        }
        let nan_count = |format: NarrowFloatFormat| {
            (0..(1_u16 << format.width_bits))
                .filter(|code| narrow_float_bits_to_f32_checked(*code as u8, format).is_none())
                .count()
        };
        assert_eq!(
            (
                nan_count(FLOAT8_E4M3),
                nan_count(FLOAT8_E5M2),
                nan_count(FLOAT4_E2M1),
                nan_count(FLOAT6_E2M3),
                nan_count(FLOAT6_E3M2),
                nan_count(FLOAT8_UE5M3)
            ),
            (2, 6, 0, 0, 0, 1)
        );
        let grid: Vec<f32> = (0_u8..16)
            .map(|code| narrow_float_bits_to_f32_checked(code, FLOAT4_E2M1).unwrap())
            .collect();
        assert_eq!(
            grid,
            vec![
                0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
                -6.0
            ]
        );

        assert_eq!(
            narrow_float_bits_to_f32_checked(0x01, FLOAT6_E2M3),
            Some(0.125)
        );
        assert_eq!(
            narrow_float_bits_to_f32_checked(0x1f, FLOAT6_E2M3),
            Some(7.5)
        );
        assert_eq!(
            narrow_float_bits_to_f32_checked(0x21, FLOAT6_E2M3),
            Some(-0.125)
        );
        assert_eq!(
            narrow_float_bits_to_f32_checked(0x01, FLOAT6_E3M2),
            Some(0.0625)
        );
        assert_eq!(
            narrow_float_bits_to_f32_checked(0x1f, FLOAT6_E3M2),
            Some(28.0)
        );
        assert_eq!(
            narrow_float_bits_to_f32_checked(0x01, FLOAT8_UE5M3),
            Some(2.0_f32.powi(-17))
        );
        assert_eq!(
            narrow_float_bits_to_f32_checked(0x78, FLOAT8_UE5M3),
            Some(1.0)
        );
        assert_eq!(
            narrow_float_bits_to_f32_checked(0xfe, FLOAT8_UE5M3),
            Some(114_688.0)
        );
        assert_eq!(narrow_float_bits_to_f32_checked(0xff, FLOAT8_UE5M3), None);
    }

    /// Directed cases from an NVIDIA B200 (driver 595.58.03, CUDA 13.2).
    #[test]
    fn e8m0_exponent_rounding_matches_hardware() {
        let rz = f32_to_float8_e8m0fnu_bits_rounded::<false, false>;
        let rp = f32_to_float8_e8m0fnu_bits_rounded::<true, false>;
        let rz_sat = f32_to_float8_e8m0fnu_bits_rounded::<false, true>;
        let rp_sat = f32_to_float8_e8m0fnu_bits_rounded::<true, true>;

        assert_eq!((rz(1.0), rp(1.0)), (127, 127));
        assert_eq!((rz(2.0), rp(2.0)), (128, 128));
        assert_eq!((rz(1.5), rp(1.5)), (127, 128));
        assert_eq!((rz(-3.0), rp(-3.0)), (128, 129));
        assert_eq!((rz(0.75), rp(0.75)), (126, 127));
        assert_eq!((rz(0.0), rp(-0.0)), (0, 0));
        assert_eq!(
            (
                rz(f32::from_bits(0x0040_0000)),
                rp(f32::from_bits(0x0040_0000))
            ),
            (0, 0)
        );
        // The largest binary32 subnormal is just under 2^-126: this is the case
        // an `f32::log2().floor()` encoder gets wrong, reporting 1 for `.rz`.
        let largest_subnormal = f32::from_bits(0x007f_ffff);
        assert_eq!((rz(largest_subnormal), rp(largest_subnormal)), (0, 1));
        assert_eq!((rz(f32::INFINITY), rz_sat(f32::INFINITY)), (0xff, 0xfe));
        assert_eq!(
            (rp(f32::NEG_INFINITY), rp_sat(f32::NEG_INFINITY)),
            (0xff, 0xfe)
        );
        assert_eq!((rp(f32::MAX), rp_sat(f32::MAX)), (0xff, 0xfe));
        assert_eq!((rz(f32::MAX), rz_sat(f32::MAX)), (0xfe, 0xfe));
        assert_eq!((rz(f32::NAN), rz_sat(-f32::NAN)), (0xff, 0xff));
    }

    #[test]
    fn every_reachable_scaled_product_is_exact_or_already_overflows_bf16() {
        let greatest_finite_bf16 = f64::from(bf16_bits_to_f32(0x7f7f));
        let mut checked = 0_u32;
        let mut infinite_elements = 0_u32;
        let mut smallest = f64::INFINITY;
        let mut largest = 0.0_f64;
        for format in [FLOAT8_E4M3, FLOAT8_E5M2, FLOAT4_E2M1, FLOAT8_UE5M3] {
            let last = (1_u16 << format.width_bits) - 1;
            for code in (0..=last).map(|code| code as u8) {
                let Some(element) = narrow_float_bits_to_f32_checked(code, format) else {
                    continue;
                };
                // The `0xff` scale byte is the E8M0 NaN and never reaches the
                // multiply.
                for scale_code in 0_u8..=0xfe {
                    let factor = float8_e8m0fnu_bits_to_f32(scale_code);
                    let exact = f64::from(element) * f64::from(factor);
                    let narrowed = element * factor;
                    checked += 1;
                    if !element.is_finite() {
                        infinite_elements += 1;
                        assert!(narrowed.is_infinite() && exact.is_infinite());
                        assert_eq!(narrowed.is_sign_negative(), exact.is_sign_negative());
                        continue;
                    }
                    let magnitude = exact.abs();
                    if magnitude > 0.0 {
                        smallest = smallest.min(magnitude);
                        largest = largest.max(magnitude);
                    }
                    if narrowed.is_finite() {
                        assert_eq!(
                            f64::from(narrowed),
                            exact,
                            "binary32 lost the product of {code:#04x} and scale {scale_code}"
                        );
                    } else {
                        assert!(magnitude > greatest_finite_bf16);
                    }
                }
            }
        }
        assert_eq!(checked, 197_625);
        assert_eq!(infinite_elements, 2 * 255);
        assert_eq!(smallest, 2.0_f64.powi(-144));
        assert_eq!(largest, 1.75 * 2.0_f64.powi(143));
    }

    #[test]
    fn every_e8m0_decode_is_exact_in_binary32() {
        for code in 0_u8..=0xfe {
            let value = float8_e8m0fnu_bits_to_f32(code);
            assert!(value.is_finite() && value > 0.0);
            assert_eq!(f64::from(value), 2.0_f64.powi(i32::from(code) - 127));
        }
        // The least one lands mid-subnormal in bfloat16 and still narrows
        // exactly, which is the case a naive encoder gets wrong.
        assert_eq!(f32_to_bf16_bits(float8_e8m0fnu_bits_to_f32(0)), 0x0040);
        assert_eq!(f32_to_bf16_bits(float8_e8m0fnu_bits_to_f32(127)), 0x3f80);
        assert_eq!(f32_to_bf16_bits(float8_e8m0fnu_bits_to_f32(254)), 0x7f00);
    }

    #[test]
    fn stochastic_rounding_truncates_the_biased_significand() {
        // 1.0 plus m/65536 of an e4m3 ulp, with the element's sixteen random
        // bits: the pair carries exactly when it reaches one whole ulp.
        let residue = |m: u32| f32::from_bits(0x3f80_0000 | (m << 4));
        for (m, random, expected) in [
            (0, 0xffff, 0x38),
            (1, 0xfffe, 0x38),
            (1, 0xffff, 0x39),
            (0x8000, 0x7fff, 0x38),
            (0x8000, 0x8000, 0x39),
            (0xffff, 0x0001, 0x39),
            (0xffff, 0x0000, 0x38),
        ] {
            assert_eq!(
                f32_to_narrow_float_bits_rs(residue(m), random, FLOAT8_E4M3),
                expected,
                "m={m} random={random:#06x}"
            );
        }
        for random in [0_u16, 1, 0x8000, 0xffff] {
            assert_eq!(f32_to_narrow_float_bits_rs(1.0, random, FLOAT8_E4M3), 0x38);
            assert_eq!(f32_to_narrow_float_bits_rs(-6.0, random, FLOAT4_E2M1), 0x0f);
            assert_eq!(
                f32_to_narrow_float_bits_rs(f32::NAN, random, FLOAT8_E5M2),
                0x7f
            );
            assert_eq!(
                f32_to_narrow_float_bits_rs(-f32::NAN, random, FLOAT4_E2M1),
                0x07
            );
            assert_eq!(
                f32_to_narrow_float_bits_rs(f32::NEG_INFINITY, random, FLOAT8_E4M3),
                0xfe
            );
            assert_eq!(f32_to_narrow_float_bits_rs(1e30, random, FLOAT4_E2M1), 0x07);
            assert_eq!(f32_to_narrow_float_bits_rs(-0.0, random, FLOAT8_E4M3), 0x80);
        }
        // The target-subnormal path uses the same rule: 0.75 is half an e2m1
        // ulp above 0.5, so it carries at exactly half the random range.
        assert_eq!(f32_to_narrow_float_bits_rs(0.75, 0x7fff, FLOAT4_E2M1), 0x01);
        assert_eq!(f32_to_narrow_float_bits_rs(0.75, 0x8000, FLOAT4_E2M1), 0x02);
    }

    #[test]
    fn fp16_nan_stays_nan_and_known_payloads_round_trip() {
        let encoded_nan = f32_to_fp16_bits(f32::from_bits(0xff80_0001));
        assert_eq!(encoded_nan & 0x8000, 0x8000);
        assert_eq!(encoded_nan & 0x7c00, 0x7c00);
        assert_ne!(encoded_nan & 0x03ff, 0);
        assert!(fp16_bits_to_f32(encoded_nan).is_nan());

        let source = vec![1.0, -2.0, 0.5];
        let encoded = source
            .iter()
            .copied()
            .map(f32_to_fp16_bits)
            .collect::<Vec<_>>();
        let decoded = encoded
            .iter()
            .copied()
            .map(fp16_bits_to_f32)
            .collect::<Vec<_>>();
        assert_eq!(encoded, vec![0x3c00, 0xc000, 0x3800]);
        assert_eq!(decoded, source);
    }

    #[test]
    fn bf16_known_values_and_rounding_edges() {
        assert_eq!(f32_to_bf16_bits(0.0), 0x0000);
        assert_eq!(f32_to_bf16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_bf16_bits(1.0), 0x3f80);
        assert_eq!(f32_to_bf16_bits(-2.0), 0xc000);
        assert_eq!(f32_to_bf16_bits(f32::INFINITY), 0x7f80);
        assert_eq!(f32_to_bf16_bits(f32::NEG_INFINITY), 0xff80);

        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3f81_8000)), 0x3f82);
    }

    #[test]
    fn tf32_rounds_to_nearest_even_and_preserves_special_values() {
        assert_eq!(f32_to_tf32(0.0).to_bits(), 0x0000_0000);
        assert_eq!(f32_to_tf32(-0.0).to_bits(), 0x8000_0000);
        assert_eq!(f32_to_tf32(f32::INFINITY), f32::INFINITY);
        assert_eq!(f32_to_tf32(f32::NEG_INFINITY), f32::NEG_INFINITY);

        let one = 1.0_f32;
        let tf32_ulp = 2.0_f32.powi(-10);
        assert_eq!(f32_to_tf32(one + tf32_ulp / 2.0), one);
        assert_eq!(
            f32_to_tf32(one + tf32_ulp + tf32_ulp / 2.0),
            one + 2.0 * tf32_ulp
        );
        assert_eq!(f32_to_tf32(-(one + tf32_ulp / 2.0)), -one);

        let nan = f32::from_bits(0x7fc1_2345);
        assert_eq!(f32_to_tf32(nan).to_bits(), nan.to_bits());
    }

    #[test]
    fn bf16_nan_stays_nan_and_known_payloads_round_trip() {
        let encoded_nan = f32_to_bf16_bits(f32::from_bits(0x7f80_0001));
        assert_eq!(encoded_nan & 0x7f80, 0x7f80);
        assert_ne!(encoded_nan & 0x007f, 0);
        assert!(bf16_bits_to_f32(encoded_nan).is_nan());

        let source = vec![1.0, -2.0, 0.5];
        let encoded = source
            .iter()
            .copied()
            .map(f32_to_bf16_bits)
            .collect::<Vec<_>>();
        let decoded = encoded
            .iter()
            .copied()
            .map(bf16_bits_to_f32)
            .collect::<Vec<_>>();
        assert_eq!(encoded, vec![0x3f80, 0xc000, 0x3f00]);
        assert_eq!(decoded, source);
    }

    #[test]
    fn every_non_nan_bf16_value_round_trips_exactly() {
        for bits in 0_u16..=u16::MAX {
            let exponent = bits & 0x7f80;
            let fraction = bits & 0x007f;
            if exponent != 0x7f80 || fraction == 0 {
                assert_eq!(f32_to_bf16_bits(bf16_bits_to_f32(bits)), bits);
            }
        }
    }
}
