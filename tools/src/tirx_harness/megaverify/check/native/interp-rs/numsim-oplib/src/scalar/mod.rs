pub mod det;
mod exact;
mod low;
mod math;
mod round;
#[cfg(test)]
mod tests;

pub(crate) use exact::*;
pub use low::*;
pub use math::*;
pub use round::*;

use crate::cvt::formats::*;
use crate::types::OpError;

pub type U64x2 = [u64; 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundingMode {
    /// Ties to even.
    Nearest,
    Down,
    Up,
    Zero,
}

impl RoundingMode {
    pub fn from_ptx(token: &str) -> Option<Self> {
        Some(match token {
            "rn" => Self::Nearest,
            "rz" => Self::Zero,
            "rm" => Self::Down,
            "rp" => Self::Up,
            _ => return None,
        })
    }
}

#[inline]
pub fn floor_div_i64(lhs: i64, rhs: i64) -> Result<i64, OpError> {
    let quotient = lhs
        .checked_div(rhs)
        .ok_or_else(|| OpError::invalid(format!("invalid floor division: {lhs} // {rhs}")))?;
    let remainder = lhs
        .checked_rem(rhs)
        .ok_or_else(|| OpError::invalid(format!("invalid floor remainder: {lhs} % {rhs}")))?;
    Ok(if remainder != 0 && ((remainder < 0) != (rhs < 0)) {
        quotient - 1
    } else {
        quotient
    })
}

#[inline]
pub fn floor_mod_i64(lhs: i64, rhs: i64) -> Result<i64, OpError> {
    let quotient = floor_div_i64(lhs, rhs)?;
    // Wrapping: e.g. `1 mod i64::MIN` has quotient -1 and `-1 * MIN`
    // overflows although the result (`MIN + 1`) is representable.
    Ok(lhs.wrapping_sub(quotient.wrapping_mul(rhs)))
}

pub fn ptx_fns_b32(mask: u32, base: u32, offset: i32) -> u32 {
    debug_assert!(base < 32);
    if offset == 0 {
        return if mask & (1_u32 << base) != 0 {
            base
        } else {
            u32::MAX
        };
    }
    let mut position = base as i32;
    let mut remaining = offset.unsigned_abs() - 1;
    let increment = if offset > 0 { 1_i32 } else { -1_i32 };
    while (0..32).contains(&position) {
        if mask & (1_u32 << position) != 0 {
            if remaining == 0 {
                return position as u32;
            }
            remaining -= 1;
        }
        position += increment;
    }
    u32::MAX
}

pub fn flush_subnormal_f32(value: f32) -> f32 {
    if value.is_subnormal() {
        f32::from_bits(value.to_bits() & 0x8000_0000)
    } else {
        value
    }
}

pub const fn is_subnormal_f16_bits(bits: u16) -> bool {
    bits & 0x7c00 == 0 && bits & 0x03ff != 0
}

pub const fn flush_subnormal_f16_bits(bits: u16) -> u16 {
    if is_subnormal_f16_bits(bits) {
        bits & 0x8000
    } else {
        bits
    }
}

pub(crate) fn cuda_canonical_nan_f32() -> f32 {
    f32::from_bits(0x7fff_ffff)
}

pub fn cuda_canonicalize_nan_f32(value: f32) -> f32 {
    if value.is_nan() {
        cuda_canonical_nan_f32()
    } else {
        value
    }
}

pub fn cuda_f32_to_fp16_bits(value: f32) -> u16 {
    if value.is_nan() {
        0x7fff
    } else {
        f32_to_fp16_bits(value)
    }
}

pub fn cuda_fp16_bits_to_f32(bits: u16) -> f32 {
    cuda_canonicalize_nan_f32(fp16_bits_to_f32(bits))
}

/// Every NaN lands on `0x7fff`, the value `cvt.rn.bf16.f32` was measured to
/// produce on a B200 for every NaN encoding.
pub fn cuda_f32_to_bf16_bits(value: f32) -> u16 {
    f32_to_bf16_bits(cuda_canonicalize_nan_f32(value))
}

pub fn cuda_f32_max(lhs: f32, rhs: f32) -> f32 {
    match (lhs.is_nan(), rhs.is_nan()) {
        (true, true) => cuda_canonical_nan_f32(),
        (true, false) => rhs,
        (false, true) => lhs,
        (false, false) if lhs == 0.0 && rhs == 0.0 => {
            if lhs.is_sign_positive() || rhs.is_sign_positive() {
                0.0
            } else {
                -0.0
            }
        }
        (false, false) if lhs > rhs => lhs,
        (false, false) => rhs,
    }
}

pub fn cuda_f32_min(lhs: f32, rhs: f32) -> f32 {
    match (lhs.is_nan(), rhs.is_nan()) {
        (true, true) => cuda_canonical_nan_f32(),
        (true, false) => rhs,
        (false, true) => lhs,
        (false, false) if lhs == 0.0 && rhs == 0.0 => {
            if lhs.is_sign_negative() || rhs.is_sign_negative() {
                -0.0
            } else {
                0.0
            }
        }
        (false, false) if lhs < rhs => lhs,
        (false, false) => rhs,
    }
}

pub(crate) fn quiet_f64_nan(value: f64) -> f64 {
    f64::from_bits(value.to_bits() | 0x0008_0000_0000_0000)
}

/// CUDA binary64 add: a NaN `rhs` wins over a NaN `lhs`.
pub fn cuda_f64_add(lhs: f64, rhs: f64) -> f64 {
    if rhs.is_nan() {
        quiet_f64_nan(rhs)
    } else if lhs.is_nan() {
        quiet_f64_nan(lhs)
    } else if lhs.is_infinite()
        && rhs.is_infinite()
        && lhs.is_sign_negative() != rhs.is_sign_negative()
    {
        f64::from_bits(0xfff8_0000_0000_0000)
    } else {
        lhs + rhs
    }
}

/// The f64 analogue of the CUDA canonical `0x7fff_ffff`.
pub const CUDA_CANONICAL_NAN_F64_BITS: u64 = 0x7fff_ffff_ffff_ffff;

pub fn cuda_f64_max(lhs: f64, rhs: f64) -> f64 {
    match (lhs.is_nan(), rhs.is_nan()) {
        (true, true) => f64::from_bits(CUDA_CANONICAL_NAN_F64_BITS),
        (true, false) => rhs,
        (false, true) => lhs,
        (false, false) if lhs == 0.0 && rhs == 0.0 => {
            if lhs.is_sign_positive() || rhs.is_sign_positive() {
                0.0
            } else {
                -0.0
            }
        }
        (false, false) if lhs > rhs => lhs,
        (false, false) => rhs,
    }
}

pub fn cuda_f64_min(lhs: f64, rhs: f64) -> f64 {
    match (lhs.is_nan(), rhs.is_nan()) {
        (true, true) => f64::from_bits(CUDA_CANONICAL_NAN_F64_BITS),
        (true, false) => rhs,
        (false, true) => lhs,
        (false, false) if lhs == 0.0 && rhs == 0.0 => {
            if lhs.is_sign_negative() || rhs.is_sign_negative() {
                -0.0
            } else {
                0.0
            }
        }
        (false, false) if lhs < rhs => lhs,
        (false, false) => rhs,
    }
}

/// Like every `*.approx` representative here, deliberately not a GPU
/// polynomial: one target-independent value inside PTX's
/// architecture-dependent approximation bound.
pub fn ptx_exp2_approx_f32(value: f32) -> f32 {
    pin_nan1_f32(value, libm::exp2(value as f64) as f32)
}

pub fn ptx_exp2_approx_ftz_f32(value: f32) -> f32 {
    let value = flush_subnormal_f32(value);
    flush_subnormal_f32(ptx_exp2_approx_f32(value))
}

pub fn ptx_sin_approx_f32(value: f32, ftz: bool) -> f32 {
    let value = if ftz {
        flush_subnormal_f32(value)
    } else {
        value
    };
    let result = pin_nan1_f32(value, libm::sin(value as f64) as f32);
    if ftz {
        flush_subnormal_f32(result)
    } else {
        result
    }
}

pub fn ptx_cos_approx_f32(value: f32, ftz: bool) -> f32 {
    let value = if ftz {
        flush_subnormal_f32(value)
    } else {
        value
    };
    let result = pin_nan1_f32(value, libm::cos(value as f64) as f32);
    if ftz {
        flush_subnormal_f32(result)
    } else {
        result
    }
}

pub fn ptx_exp2_approx_ftz_bf16x2(value: u32) -> u32 {
    u32::from(ptx_exp2_approx_ftz_bf16(value as u16))
        | (u32::from(ptx_exp2_approx_ftz_bf16((value >> 16) as u16)) << 16)
}

pub fn ptx_exp2_approx_ftz_bf16(value: u16) -> u16 {
    let result = ptx_exp2_approx_ftz_f32(bf16_bits_to_f32(value));
    let encoded = f32_to_bf16_bits(cuda_canonicalize_nan_f32(result));
    if encoded & 0x7f80 == 0 {
        encoded & 0x8000
    } else {
        encoded
    }
}

pub fn ptx_exp2_approx_f16(value: u16) -> u16 {
    cuda_f32_to_fp16_bits(ptx_exp2_approx_f32(cuda_fp16_bits_to_f32(value)))
}

pub fn ptx_exp2_approx_f16x2(value: u32) -> u32 {
    u32::from(ptx_exp2_approx_f16(value as u16))
        | (u32::from(ptx_exp2_approx_f16((value >> 16) as u16)) << 16)
}

pub fn ptx_lg2_approx_ftz_f32(value: f32) -> f32 {
    let value = flush_subnormal_f32(value);
    flush_subnormal_f32(pin_nan1_f32(value, libm::log2(value as f64) as f32))
}

pub fn ptx_tanh_approx_f32(value: f32) -> f32 {
    pin_nan1_f32(value, libm::tanh(value as f64) as f32)
}

pub fn ptx_tanh_approx_f16(value: u16) -> u16 {
    cuda_f32_to_fp16_bits(ptx_tanh_approx_f32(cuda_fp16_bits_to_f32(value)))
}

pub fn ptx_tanh_approx_f16x2(value: u32) -> u32 {
    u32::from(ptx_tanh_approx_f16(value as u16))
        | (u32::from(ptx_tanh_approx_f16((value >> 16) as u16)) << 16)
}

pub fn ptx_tanh_approx_bf16(value: u16) -> u16 {
    f32_to_bf16_bits(cuda_canonicalize_nan_f32(ptx_tanh_approx_f32(
        bf16_bits_to_f32(value),
    )))
}

pub fn ptx_tanh_approx_bf16x2(value: u32) -> u32 {
    u32::from(ptx_tanh_approx_bf16(value as u16))
        | (u32::from(ptx_tanh_approx_bf16((value >> 16) as u16)) << 16)
}

pub fn ptx_rsqrt_approx_ftz_f32(value: f32) -> f32 {
    let value = flush_subnormal_f32(value);
    flush_subnormal_f32(pin_nan1_f32(value, 1.0_f32 / value.sqrt()))
}

pub fn ptx_rsqrt_approx_f32(value: f32) -> f32 {
    pin_nan1_f32(value, 1.0_f32 / value.sqrt())
}

pub fn ptx_rcp_approx_ftz_f32(value: f32) -> f32 {
    let value = flush_subnormal_f32(value);
    flush_subnormal_f32(pin_nan1_f32(value, 1.0_f32 / value))
}

pub fn ptx_rcp_approx_f32(value: f32) -> f32 {
    pin_nan1_f32(value, 1.0_f32 / value)
}

pub fn ptx_max_f32(lhs: f32, rhs: f32, ftz: bool, propagate_nan: bool) -> f32 {
    let lhs = if ftz { flush_subnormal_f32(lhs) } else { lhs };
    let rhs = if ftz { flush_subnormal_f32(rhs) } else { rhs };
    let result = if propagate_nan && (lhs.is_nan() || rhs.is_nan()) {
        cuda_canonical_nan_f32()
    } else {
        cuda_f32_max(lhs, rhs)
    };
    if ftz {
        flush_subnormal_f32(result)
    } else {
        result
    }
}

pub fn ptx_min_f32(lhs: f32, rhs: f32, ftz: bool, propagate_nan: bool) -> f32 {
    let lhs = if ftz { flush_subnormal_f32(lhs) } else { lhs };
    let rhs = if ftz { flush_subnormal_f32(rhs) } else { rhs };
    let result = if propagate_nan && (lhs.is_nan() || rhs.is_nan()) {
        cuda_canonical_nan_f32()
    } else {
        cuda_f32_min(lhs, rhs)
    };
    if ftz {
        flush_subnormal_f32(result)
    } else {
        result
    }
}

pub fn cuda_ffs_u32(value: u32) -> i32 {
    if value == 0 {
        0
    } else {
        value.trailing_zeros() as i32 + 1
    }
}
