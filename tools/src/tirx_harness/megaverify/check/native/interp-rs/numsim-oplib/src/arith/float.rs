use crate::scalar::{self, RoundingMode};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F32DivMode {
    Rounded(RoundingMode),
    Approx,
    Full,
}

#[inline(always)]
pub fn apply_f32_clamp(value: f32, saturate: bool) -> f32 {
    if saturate {
        scalar::ptx_saturate_f32(value)
    } else {
        value
    }
}

pub fn add_f32(lhs: f32, rhs: f32, mode: RoundingMode, ftz: bool, sat: bool) -> f32 {
    let value = if ftz {
        scalar::add_f32_ftz(lhs, rhs, mode)
    } else {
        scalar::add_f32(lhs, rhs, mode)
    };
    apply_f32_clamp(value, sat)
}

pub fn sub_f32(lhs: f32, rhs: f32, mode: RoundingMode, ftz: bool, sat: bool) -> f32 {
    let value = if ftz {
        scalar::sub_f32_ftz(lhs, rhs, mode)
    } else {
        scalar::sub_f32(lhs, rhs, mode)
    };
    apply_f32_clamp(value, sat)
}

pub fn mul_f32(lhs: f32, rhs: f32, mode: RoundingMode, ftz: bool, sat: bool) -> f32 {
    let value = if ftz {
        scalar::mul_f32_ftz(lhs, rhs, mode)
    } else {
        scalar::mul_f32(lhs, rhs, mode)
    };
    apply_f32_clamp(value, sat)
}

/// Also `mad.rnd{.ftz}{.sat}.f32`, which PTX defines as fused.
pub fn fma_f32(a: f32, b: f32, c: f32, mode: RoundingMode, ftz: bool, sat: bool) -> f32 {
    let value = if ftz {
        scalar::fma_f32_ftz(a, b, c, mode)
    } else {
        scalar::fma_f32(a, b, c, mode)
    };
    apply_f32_clamp(value, sat)
}

pub fn div_f32(lhs: f32, rhs: f32, mode: F32DivMode, ftz: bool) -> f32 {
    match mode {
        F32DivMode::Rounded(round) => scalar::ptx_div_f32(lhs, rhs, round, ftz),
        F32DivMode::Approx => scalar::ptx_div_approx_f32(lhs, rhs, ftz, false),
        F32DivMode::Full => scalar::ptx_div_approx_f32(lhs, rhs, ftz, true),
    }
}

pub fn rcp_f32(value: f32, mode: RoundingMode, ftz: bool) -> f32 {
    scalar::ptx_div_f32(1.0, value, mode, ftz)
}

pub fn rcp_approx_f32(value: f32, ftz: bool) -> f32 {
    if ftz {
        scalar::ptx_rcp_approx_ftz_f32(value)
    } else {
        scalar::ptx_rcp_approx_f32(value)
    }
}

pub fn rcp_f64(value: f64, mode: RoundingMode) -> f64 {
    scalar::div_f64(1.0, value, mode)
}

/// `sqrt.approx{.ftz}.f32` passes `Nearest`: the correctly rounded value is its
/// deterministic representative.
pub fn sqrt_f32(value: f32, mode: RoundingMode, ftz: bool) -> f32 {
    scalar::ptx_sqrt_f32(value, mode, ftz)
}

pub fn ex2_approx_f32(value: f32, ftz: bool) -> f32 {
    if ftz {
        scalar::ptx_exp2_approx_ftz_f32(value)
    } else {
        scalar::ptx_exp2_approx_f32(value)
    }
}

pub fn lg2_approx_f32(value: f32, ftz: bool) -> f32 {
    if ftz {
        scalar::ptx_lg2_approx_ftz_f32(value)
    } else {
        scalar::det::log2_f32(value)
    }
}

pub fn rsqrt_approx_f32(value: f32, ftz: bool) -> f32 {
    if ftz {
        scalar::ptx_rsqrt_approx_ftz_f32(value)
    } else {
        scalar::ptx_rsqrt_approx_f32(value)
    }
}

/// `rsqrt.approx.f64` representative.
pub fn rsqrt_f64(value: f64) -> f64 {
    1.0 / value.sqrt()
}

pub fn neg_f32(value: f32, ftz: bool) -> f32 {
    if ftz {
        scalar::ptx_neg_ftz_f32(value)
    } else {
        -value
    }
}

pub fn neg_f64(value: f64) -> f64 {
    -value
}

pub fn abs_f32(value: f32, ftz: bool) -> f32 {
    if ftz {
        scalar::flush_subnormal_f32(value).abs()
    } else {
        value.abs()
    }
}

/// `abs.f64`: PTX passes NaNs through unchanged, unlike its f32/half forms.
pub fn abs_f64(value: f64) -> f64 {
    if value.is_nan() {
        value
    } else {
        value.abs()
    }
}

pub fn copysign_f32(sign: f32, magnitude: f32) -> f32 {
    f32::from_bits((magnitude.to_bits() & 0x7fff_ffff) | (sign.to_bits() & 0x8000_0000))
}

pub fn copysign_f64(sign: f64, magnitude: f64) -> f64 {
    f64::from_bits(
        (magnitude.to_bits() & 0x7fff_ffff_ffff_ffff) | (sign.to_bits() & 0x8000_0000_0000_0000),
    )
}

pub fn minmax_f32<const N: usize>(
    args: [f32; N],
    ftz: bool,
    propagate_nan: bool,
    absolute: bool,
    xor_sign: bool,
    maximum: bool,
) -> f32 {
    let operation = if maximum {
        scalar::ptx_max_f32
    } else {
        scalar::ptx_min_f32
    };
    let sign = (args[0].to_bits() ^ args[1].to_bits()) & 0x8000_0000;
    let values = args.map(|value| if absolute { value.abs() } else { value });
    let result = values[1..].iter().fold(values[0], |acc, &next| {
        operation(acc, next, ftz, propagate_nan)
    });
    if xor_sign && !result.is_nan() {
        f32::from_bits((result.to_bits() & 0x7fff_ffff) | sign)
    } else {
        result
    }
}

