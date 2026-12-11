//! Host-rule math builtins: values come from `libm` (see [`super::det`]), and
//! an invalid operation gives the x86 default NaN. A NaN `sigmoid` input comes
//! back with its sign flipped, the `-x` of `1 / (1 + exp(-x))`.

use crate::cvt::{bf16_bits_to_f32, f32_to_bf16_bits, f32_to_fp16_bits, fp16_bits_to_f32};

const F32_DEFAULT_NAN: u32 = 0xffc0_0000;
const F64_DEFAULT_NAN: u64 = 0xfff8_0000_0000_0000;

pub fn log1p_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(x.to_bits() | 0x0040_0000);
    }
    if x < -1.0 {
        return f32::from_bits(F32_DEFAULT_NAN);
    }
    if x == -1.0 {
        return f32::NEG_INFINITY;
    }
    if x == 0.0 || x == f32::INFINITY {
        return x;
    }
    super::det::ln_1p_f32(x)
}

pub fn log1p_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000);
    }
    if x < -1.0 {
        return f64::from_bits(F64_DEFAULT_NAN);
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    if x == 0.0 || x == f64::INFINITY {
        return x;
    }
    super::det::ln_1p_f64(x)
}

pub fn sigmoid_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits((x.to_bits() ^ 0x8000_0000) | 0x0040_0000);
    }
    1.0_f32 / (1.0_f32 + super::det::exp_f32(-x))
}

pub fn sigmoid_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::from_bits((x.to_bits() ^ (1 << 63)) | 0x0008_0000_0000_0000);
    }
    1.0_f64 / (1.0_f64 + super::det::exp_f64(-x))
}

pub fn half_unary(bits: u16, bf16: bool, f: impl Fn(f32) -> f32) -> u16 {
    if bf16 {
        f32_to_bf16_bits(f(bf16_bits_to_f32(bits)))
    } else {
        f32_to_fp16_bits(f(fp16_bits_to_f32(bits)))
    }
}

#[inline]
fn quiet32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() | 0x0040_0000)
}

#[inline]
fn quiet64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000)
}

pub fn erf_f32(x: f32) -> f32 {
    if x.is_nan() {
        quiet32(x)
    } else {
        libm::erff(x)
    }
}

pub fn erf_f64(x: f64) -> f64 {
    if x.is_nan() {
        quiet64(x)
    } else {
        libm::erf(x)
    }
}

/// Goes through binary64 because `libm::exp10f` is off by more than one ulp
/// near -4.
pub fn exp10_f32(x: f32) -> f32 {
    if x.is_nan() {
        quiet32(x)
    } else {
        libm::exp10(f64::from(x)) as f32
    }
}

pub fn exp10_f64(x: f64) -> f64 {
    if x.is_nan() {
        quiet64(x)
    } else {
        libm::exp10(x)
    }
}

pub fn log10_f32(x: f32) -> f32 {
    if x.is_nan() {
        quiet32(x)
    } else if x == 0.0 {
        f32::NEG_INFINITY
    } else if x < 0.0 {
        f32::from_bits(F32_DEFAULT_NAN)
    } else {
        libm::log10f(x)
    }
}

pub fn log10_f64(x: f64) -> f64 {
    if x.is_nan() {
        quiet64(x)
    } else if x == 0.0 {
        f64::NEG_INFINITY
    } else if x < 0.0 {
        f64::from_bits(F64_DEFAULT_NAN)
    } else {
        libm::log10(x)
    }
}

pub fn nearbyint_f32(x: f32) -> f32 {
    if x.is_nan() {
        quiet32(x)
    } else {
        x.round_ties_even()
    }
}

pub fn nearbyint_f64(x: f64) -> f64 {
    if x.is_nan() {
        quiet64(x)
    } else {
        x.round_ties_even()
    }
}
