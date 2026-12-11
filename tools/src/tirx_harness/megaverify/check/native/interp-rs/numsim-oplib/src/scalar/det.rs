//! Transcendentals on kernel data use the pure-Rust `libm` crate (pinned in
//! `Cargo.toml`), never Rust `std`, whose `f32::exp`, `f64::ln`, ... call the
//! system C library: glibc's results differ by an ulp between versions.
//!
//! The binary32 functions here evaluate the binary64 `libm` routine and round
//! once, because `libm`'s binary32 routines are up to one ulp off (e.g.
//! `log2f(6)`).
//!
//! A unary function of a NaN returns it quieted, matching glibc's x86-64 bits
//! (`libm` alone returns a signaling NaN unquieted). glibc's signaling-NaN
//! results for `pow`/`atan2` are inconsistent; here a signaling NaN in the
//! first operand, else in the second, is returned quieted, and every other
//! input takes `libm`.

#[inline]
pub fn exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(x.to_bits() | 0x0040_0000);
    }
    libm::exp(f64::from(x)) as f32
}
#[inline]
pub fn exp2_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(x.to_bits() | 0x0040_0000);
    }
    libm::exp2(f64::from(x)) as f32
}
#[inline]
pub fn ln_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(x.to_bits() | 0x0040_0000);
    }
    libm::log(f64::from(x)) as f32
}
#[inline]
pub fn log2_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(x.to_bits() | 0x0040_0000);
    }
    libm::log2(f64::from(x)) as f32
}
#[inline]
pub fn ln_1p_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(x.to_bits() | 0x0040_0000);
    }
    libm::log1p(f64::from(x)) as f32
}
#[inline]
pub fn sin_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(x.to_bits() | 0x0040_0000);
    }
    libm::sin(f64::from(x)) as f32
}
#[inline]
pub fn cos_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(x.to_bits() | 0x0040_0000);
    }
    libm::cos(f64::from(x)) as f32
}
#[inline]
pub fn tanh_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(x.to_bits() | 0x0040_0000);
    }
    libm::tanh(f64::from(x)) as f32
}
#[inline]
pub fn pow_f32(x: f32, y: f32) -> f32 {
    if let Some(nan) = signaling_f32(x).or_else(|| signaling_f32(y)) {
        return nan;
    }
    libm::pow(f64::from(x), f64::from(y)) as f32
}
#[inline]
pub fn atan2_f32(y: f32, x: f32) -> f32 {
    if let Some(nan) = signaling_f32(y).or_else(|| signaling_f32(x)) {
        return nan;
    }
    libm::atan2(f64::from(y), f64::from(x)) as f32
}

#[inline]
pub fn exp_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000);
    }
    libm::exp(x)
}
#[inline]
pub fn exp2_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000);
    }
    libm::exp2(x)
}
#[inline]
pub fn ln_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000);
    }
    libm::log(x)
}
#[inline]
pub fn log2_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000);
    }
    libm::log2(x)
}
#[inline]
pub fn ln_1p_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000);
    }
    libm::log1p(x)
}
#[inline]
pub fn sin_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000);
    }
    libm::sin(x)
}
#[inline]
pub fn cos_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000);
    }
    libm::cos(x)
}
#[inline]
pub fn tanh_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000);
    }
    libm::tanh(x)
}
#[inline]
pub fn pow_f64(x: f64, y: f64) -> f64 {
    if let Some(nan) = signaling_f64(x).or_else(|| signaling_f64(y)) {
        return nan;
    }
    libm::pow(x, y)
}
#[inline]
pub fn atan2_f64(y: f64, x: f64) -> f64 {
    if let Some(nan) = signaling_f64(y).or_else(|| signaling_f64(x)) {
        return nan;
    }
    libm::atan2(y, x)
}

#[inline]
fn signaling_f32(x: f32) -> Option<f32> {
    (x.is_nan() && x.to_bits() & 0x0040_0000 == 0).then(|| f32::from_bits(x.to_bits() | 0x0040_0000))
}

#[inline]
fn signaling_f64(x: f64) -> Option<f64> {
    (x.is_nan() && x.to_bits() & 0x0008_0000_0000_0000 == 0).then(|| f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nan_inputs_are_quieted_deterministically() {
        for bits in [0x7f80_0001_u32, 0xff80_0005, 0x7fc0_1234, 0xffa0_0001] {
            let x = f32::from_bits(bits);
            let quiet = bits | 0x0040_0000;
            for f in [exp_f32, exp2_f32, ln_f32, log2_f32, ln_1p_f32, sin_f32, cos_f32, tanh_f32] {
                assert_eq!(f(x).to_bits(), quiet, "{bits:#x}");
            }
        }
        let s = f32::from_bits(0xffa0_0001);
        assert_eq!(pow_f32(1.0, s).to_bits(), 0xffe0_0001);
        assert_eq!(pow_f32(s, 0.0).to_bits(), 0xffe0_0001);
        assert_eq!(atan2_f32(f32::from_bits(0x7fc0_1234), s).to_bits(), 0xffe0_0001);
        assert_eq!(pow_f32(f32::from_bits(0x7fc0_1234), 0.0), 1.0, "quiet NaN keeps C99 pow(NaN, 0) = 1");
        assert_eq!(exp_f64(f64::from_bits(0x7ff0_0000_0000_0001)).to_bits(), 0x7ff8_0000_0000_0001);
    }

    #[test]
    fn values_are_libm() {
        for x in [-3.5_f32, -0.0, 0.25, 1.0, 7.75, 88.0] {
            assert_eq!(exp_f32(x).to_bits(), (libm::exp(f64::from(x)) as f32).to_bits());
            assert_eq!(tanh_f32(x).to_bits(), (libm::tanh(f64::from(x)) as f32).to_bits());
            assert_eq!(atan2_f32(x, 2.0).to_bits(), (libm::atan2(f64::from(x), 2.0) as f32).to_bits());
        }
        assert_eq!(log2_f32(6.0).to_bits(), (6.0_f64.log2() as f32).to_bits());
        assert_eq!(log2_f32(12.0).to_bits(), (12.0_f64.log2() as f32).to_bits());
        assert_ne!(log2_f32(6.0).to_bits(), libm::log2f(6.0).to_bits());
    }
}
