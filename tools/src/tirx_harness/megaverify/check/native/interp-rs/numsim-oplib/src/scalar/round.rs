use crate::scalar::*;
use std::cmp::Ordering;
pub(crate) fn compare_f32_to_exact_fma(rounded: f32, exact: ExactFmaValue) -> Ordering {
    debug_assert!(!rounded.is_nan());
    if rounded == f32::INFINITY {
        return Ordering::Greater;
    }
    if rounded == f32::NEG_INFINITY {
        return Ordering::Less;
    }
    ExactFmaValue::addend(rounded).compare(exact)
}

pub(crate) fn round_exact_zero_sum_f32(
    rounded: f32,
    lhs: f32,
    rhs: f32,
    mode: RoundingMode,
) -> f32 {
    debug_assert_eq!(rounded, 0.0);
    let both_positive_zero = lhs.to_bits() == 0 && rhs.to_bits() == 0;
    if mode == RoundingMode::Down && !both_positive_zero {
        -0.0
    } else {
        rounded
    }
}

pub(crate) fn round_f32_from_exact_fma(
    rounded: f32,
    exact: ExactFmaValue,
    lhs: f32,
    rhs: f32,
    mode: RoundingMode,
) -> f32 {
    if exact.is_zero() {
        return round_exact_zero_sum_f32(rounded, lhs, rhs, mode);
    }
    let comparison = compare_f32_to_exact_fma(rounded, exact);
    round_f32_candidate(rounded, comparison, exact.negative, mode)
}

pub(crate) fn compare_f32_to_exact(rounded: f32, exact: ExactF32Value) -> Ordering {
    debug_assert!(!rounded.is_nan());
    if rounded == f32::INFINITY {
        return Ordering::Greater;
    }
    if rounded == f32::NEG_INFINITY {
        return Ordering::Less;
    }
    if exact.is_zero() {
        return if rounded == 0.0 {
            Ordering::Equal
        } else if rounded.is_sign_negative() {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    if rounded == 0.0 {
        return if exact.negative {
            Ordering::Greater
        } else {
            Ordering::Less
        };
    }
    let rounded = ExactF32Value::from_f32(rounded);
    if rounded.negative != exact.negative {
        return if rounded.negative {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    let magnitude_order = rounded.magnitude.compare(exact.magnitude);
    if rounded.negative {
        magnitude_order.reverse()
    } else {
        magnitude_order
    }
}

pub(crate) fn round_f32_from_exact_sum(
    rounded: f32,
    exact: ExactF32Value,
    lhs: f32,
    rhs: f32,
    mode: RoundingMode,
) -> f32 {
    if exact.is_zero() {
        return round_exact_zero_sum_f32(rounded, lhs, rhs, mode);
    }
    let comparison = compare_f32_to_exact(rounded, exact);
    round_f32_candidate(rounded, comparison, exact.negative, mode)
}

pub(crate) fn round_f32_candidate(
    rounded: f32,
    comparison: Ordering,
    negative: bool,
    mode: RoundingMode,
) -> f32 {
    match rounding_adjustment(comparison, negative, mode) {
        Ordering::Less => next_f32(rounded, false),
        Ordering::Greater => next_f32(rounded, true),
        Ordering::Equal => rounded,
    }
}

pub fn add_f32(lhs: f32, rhs: f32, mode: RoundingMode) -> f32 {
    let rounded = pin_nan2_f32(lhs, rhs, lhs + rhs);
    if mode == RoundingMode::Nearest || !lhs.is_finite() || !rhs.is_finite() {
        return rounded;
    }
    let exact = exact_f32_sum(ExactF32Value::from_f32(lhs), ExactF32Value::from_f32(rhs));
    round_f32_from_exact_sum(rounded, exact, lhs, rhs, mode)
}

pub fn sub_f32(lhs: f32, rhs: f32, mode: RoundingMode) -> f32 {
    let rounded = pin_nan2_f32(lhs, rhs, lhs - rhs);
    if mode == RoundingMode::Nearest || !lhs.is_finite() || !rhs.is_finite() {
        return rounded;
    }
    let rhs = -rhs;
    let exact = exact_f32_sum(ExactF32Value::from_f32(lhs), ExactF32Value::from_f32(rhs));
    round_f32_from_exact_sum(rounded, exact, lhs, rhs, mode)
}

pub fn mul_f32(lhs: f32, rhs: f32, mode: RoundingMode) -> f32 {
    round_f32_from_exact(
        pin_nan2_f32(lhs, rhs, lhs * rhs),
        (lhs as f64) * (rhs as f64),
        mode,
    )
}

pub fn add_f32_ftz(lhs: f32, rhs: f32, mode: RoundingMode) -> f32 {
    flush_subnormal_f32(add_f32(
        flush_subnormal_f32(lhs),
        flush_subnormal_f32(rhs),
        mode,
    ))
}

pub fn sub_f32_ftz(lhs: f32, rhs: f32, mode: RoundingMode) -> f32 {
    flush_subnormal_f32(sub_f32(
        flush_subnormal_f32(lhs),
        flush_subnormal_f32(rhs),
        mode,
    ))
}

pub fn mul_f32_ftz(lhs: f32, rhs: f32, mode: RoundingMode) -> f32 {
    let lhs = flush_subnormal_f32(lhs);
    let rhs = flush_subnormal_f32(rhs);
    flush_f32_result(mul_f32(lhs, rhs, mode), || {
        (f64::from(lhs) * f64::from(rhs)).abs() < f64::from(f32::MIN_POSITIVE)
    })
}

/// At the smallest normal result, use the instruction's tininess rule;
/// ordinary subnormal outputs are identified by their rounded representation.
pub(crate) fn flush_f32_result(rounded: f32, is_tiny: impl FnOnce() -> bool) -> f32 {
    if rounded.abs() == f32::MIN_POSITIVE && is_tiny() {
        0.0_f32.copysign(rounded)
    } else {
        flush_subnormal_f32(rounded)
    }
}

pub fn div_f32_rn(lhs: f32, rhs: f32) -> f32 {
    pin_nan2_f32(lhs, rhs, lhs / rhs)
}

pub fn ptx_div_f32(lhs: f32, rhs: f32, mode: RoundingMode, ftz: bool) -> f32 {
    let lhs = if ftz { flush_subnormal_f32(lhs) } else { lhs };
    let rhs = if ftz { flush_subnormal_f32(rhs) } else { rhs };
    let nearest = div_f32_rn(lhs, rhs);
    let rounded = if mode == RoundingMode::Nearest
        || !lhs.is_finite()
        || !rhs.is_finite()
        || lhs == 0.0
        || rhs == 0.0
    {
        nearest
    } else {
        let comparison =
            compare_division_candidate(f64::from(nearest), f64::from(lhs), f64::from(rhs));
        round_f32_candidate(
            nearest,
            comparison,
            lhs.is_sign_negative() != rhs.is_sign_negative(),
            mode,
        )
    };
    if ftz {
        flush_f32_result(rounded, || {
            compare_division_candidate(
                f64::from(f32::MIN_POSITIVE),
                f64::from(lhs.abs()),
                f64::from(rhs.abs()),
            ) == Ordering::Greater
        })
    } else {
        rounded
    }
}

/// The nearest quotient is a stable in-bound representative of both PTX
/// division approximations; neither requires a rounded FP32 reciprocal
/// intermediate. The limited-range form additionally has PTX's prescribed
/// large-divisor zeros/NaNs.
pub fn ptx_div_approx_f32(lhs: f32, rhs: f32, ftz: bool, full: bool) -> f32 {
    let lhs = if ftz { flush_subnormal_f32(lhs) } else { lhs };
    let rhs = if ftz { flush_subnormal_f32(rhs) } else { rhs };
    let result = if !full && rhs.is_finite() && rhs.abs() > f32::from_bits(0x7e80_0000) {
        lhs * 0.0_f32.copysign(rhs)
    } else {
        div_f32_rn(lhs, rhs)
    };
    if ftz {
        flush_f32_result(result, || {
            compare_division_candidate(
                f64::from(f32::MIN_POSITIVE),
                f64::from(lhs.abs()),
                f64::from(rhs.abs()),
            ) == Ordering::Greater
        })
    } else {
        result
    }
}

/// PTX `rcp.approx.ftz.f64`: ignore both low words, honor canonical NaN
/// and FTZ, and choose nearest-even at the reduced precision for finite values.
pub fn ptx_rcp_approx_ftz_f64(value: f64) -> f64 {
    gross_f64_approx(value, |value| 1.0 / value)
}

/// Same contract as [`ptx_rcp_approx_ftz_f64`].
pub fn ptx_rsqrt_approx_ftz_f64(value: f64) -> f64 {
    gross_f64_approx(value, |value| 1.0 / value.sqrt())
}

pub(crate) fn gross_f64_approx(value: f64, operation: impl FnOnce(f64) -> f64) -> f64 {
    let value = f64::from_bits(value.to_bits() & 0xffff_ffff_0000_0000);
    if value.is_nan() {
        return f64::from_bits(0x7fff_ffff_0000_0000);
    }
    let value = if value.is_subnormal() {
        0.0_f64.copysign(value)
    } else {
        value
    };
    let reciprocal = operation(value);
    if reciprocal.is_nan() {
        return f64::from_bits(0x7fff_ffff_0000_0000);
    }
    let bits = reciprocal.to_bits();
    let upper = bits >> 32;
    let discarded = bits & 0xffff_ffff;
    let increment = discarded > 0x8000_0000 || (discarded == 0x8000_0000 && upper & 1 != 0);
    let rounded = f64::from_bits((upper + u64::from(increment)) << 32);
    if rounded.is_subnormal() {
        0.0_f64.copysign(rounded)
    } else {
        rounded
    }
}

pub fn ptx_neg_ftz_f32(value: f32) -> f32 {
    let value = flush_subnormal_f32(value);
    flush_subnormal_f32(f32::from_bits(value.to_bits() ^ 0x8000_0000))
}

pub fn ptx_neg_f16_bits(value: u16, ftz: bool) -> u16 {
    let value = if ftz {
        flush_subnormal_f16_bits(value)
    } else {
        value
    };
    value ^ 0x8000
}

pub fn ptx_neg_f16x2_bits(value: u32, ftz: bool) -> u32 {
    u32::from(ptx_neg_f16_bits(value as u16, ftz))
        | (u32::from(ptx_neg_f16_bits((value >> 16) as u16, ftz)) << 16)
}

pub fn ptx_sqrt_f32(value: f32, mode: RoundingMode, ftz: bool) -> f32 {
    let value = if ftz {
        flush_subnormal_f32(value)
    } else {
        value
    };
    let nearest = pin_nan1_f32(value, value.sqrt());
    let rounded = if mode == RoundingMode::Nearest
        || !value.is_finite()
        || value <= 0.0
        || nearest.is_nan()
    {
        nearest
    } else {
        // A binary32 square has at most 48 significant bits, so binary64
        // compares the rounded candidate's square with the input exactly.
        let comparison = ((nearest as f64) * (nearest as f64)).total_cmp(&(value as f64));
        match mode {
            RoundingMode::Down | RoundingMode::Zero if comparison == Ordering::Greater => {
                next_f32(nearest, false)
            }
            RoundingMode::Up if comparison == Ordering::Less => next_f32(nearest, true),
            RoundingMode::Nearest
            | RoundingMode::Down
            | RoundingMode::Up
            | RoundingMode::Zero => nearest,
        }
    };
    if ftz {
        flush_subnormal_f32(rounded)
    } else {
        rounded
    }
}

pub(crate) fn positive_f64_dyadic(value: f64) -> (u128, i32) {
    debug_assert!(value.is_finite() && value > 0.0);
    let bits = value.to_bits();
    let exponent_field = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & 0x000f_ffff_ffff_ffff;
    let (significand, exponent) = if exponent_field == 0 {
        (fraction, -1074)
    } else {
        ((1_u64 << 52) | fraction, exponent_field - 1023 - 52)
    };
    let trailing = significand.trailing_zeros();
    (
        u128::from(significand >> trailing),
        exponent + trailing as i32,
    )
}

pub(crate) fn compare_positive_dyadics(
    lhs_significand: u128,
    lhs_exponent: i32,
    rhs_significand: u128,
    rhs_exponent: i32,
) -> Ordering {
    let lhs_bits = (u128::BITS - lhs_significand.leading_zeros()) as i32;
    let rhs_bits = (u128::BITS - rhs_significand.leading_zeros()) as i32;
    match (lhs_bits + lhs_exponent).cmp(&(rhs_bits + rhs_exponent)) {
        Ordering::Equal => {}
        order => return order,
    }
    if lhs_exponent >= rhs_exponent {
        let shift = u32::try_from(lhs_exponent - rhs_exponent).unwrap();
        lhs_significand
            .checked_shl(shift)
            .expect("equal-magnitude dyadics fit after alignment")
            .cmp(&rhs_significand)
    } else {
        let shift = u32::try_from(rhs_exponent - lhs_exponent).unwrap();
        lhs_significand.cmp(
            &rhs_significand
                .checked_shl(shift)
                .expect("equal-magnitude dyadics fit after alignment"),
        )
    }
}

pub(crate) fn compare_f64_square_to_input(root: f64, input: f64) -> Ordering {
    let (root_significand, root_exponent) = positive_f64_dyadic(root);
    let square = root_significand * root_significand;
    let trailing = square.trailing_zeros();
    let square = square >> trailing;
    let square_exponent = 2 * root_exponent + trailing as i32;
    let (input_significand, input_exponent) = positive_f64_dyadic(input);
    compare_positive_dyadics(square, square_exponent, input_significand, input_exponent)
}

pub fn ptx_sqrt_f64(value: f64, mode: RoundingMode) -> f64 {
    let nearest = pin_nan1_f64(value, value.sqrt());
    if mode == RoundingMode::Nearest || !value.is_finite() || value <= 0.0 || nearest.is_nan() {
        return nearest;
    }
    match (mode, compare_f64_square_to_input(nearest, value)) {
        (RoundingMode::Down | RoundingMode::Zero, Ordering::Greater) => nearest.next_down(),
        (RoundingMode::Up, Ordering::Less) => nearest.next_up(),
        (
            RoundingMode::Nearest
            | RoundingMode::Down
            | RoundingMode::Up
            | RoundingMode::Zero,
            _,
        ) => nearest,
    }
}

pub fn fma_f32_rn(lhs: f32, rhs: f32, addend: f32) -> f32 {
    host_fma_f32(lhs, rhs, addend)
}

/// Pinned to unoptimized x86 `addss lhs, rhs`: optimized builds may commute
/// the operands, so the payload is not left to codegen.
#[inline]
pub fn pin_nan2_f32(lhs: f32, rhs: f32, result: f32) -> f32 {
    if !result.is_nan() {
        return result;
    }
    for value in [lhs, rhs] {
        if value.is_nan() {
            return f32::from_bits(value.to_bits() | 0x0040_0000);
        }
    }
    f32::from_bits(0xffc0_0000)
}

/// Pinned so the result depends neither on the host libm nor on the f64->f32
/// cast's payload handling.
#[inline]
pub fn pin_nan1_f32(input: f32, result: f32) -> f32 {
    pin_nan2_f32(input, input, result)
}

#[inline]
pub fn pin_nan1_f64(input: f64, result: f64) -> f64 {
    pin_nan2_f64(input, input, result)
}

#[inline]
pub fn pin_nan2_f64(lhs: f64, rhs: f64, result: f64) -> f64 {
    if !result.is_nan() {
        return result;
    }
    for value in [lhs, rhs] {
        if value.is_nan() {
            return f64::from_bits(value.to_bits() | 0x0008_0000_0000_0000);
        }
    }
    f64::from_bits(0xfff8_0000_0000_0000)
}

/// The NaN payload of a host FMA depends on the operand order LLVM picks for
/// `vfmadd`, so it is pinned to glibc's x86 `fmaf`: the first NaN among
/// `(rhs, lhs, addend)`, quieted, else the x86 default NaN.
#[inline]
pub fn host_fma_f32(lhs: f32, rhs: f32, addend: f32) -> f32 {
    let value = lhs.mul_add(rhs, addend);
    if value.is_nan() {
        fma_nan_f32(lhs, rhs, addend)
    } else {
        value
    }
}

/// Call only when the result is NaN.
#[inline]
pub fn fma_nan_f32(lhs: f32, rhs: f32, addend: f32) -> f32 {
    for value in [rhs, lhs, addend] {
        if value.is_nan() {
            return f32::from_bits(value.to_bits() | 0x0040_0000);
        }
    }
    f32::from_bits(0xffc0_0000)
}

#[inline]
pub fn host_fma_f64(lhs: f64, rhs: f64, addend: f64) -> f64 {
    let value = lhs.mul_add(rhs, addend);
    if value.is_nan() {
        fma_nan_f64(lhs, rhs, addend)
    } else {
        value
    }
}

/// Call only when the result is NaN.
#[inline]
pub fn fma_nan_f64(lhs: f64, rhs: f64, addend: f64) -> f64 {
    for value in [rhs, lhs, addend] {
        if value.is_nan() {
            return f64::from_bits(value.to_bits() | 0x0008_0000_0000_0000);
        }
    }
    f64::from_bits(0xfff8_0000_0000_0000)
}

pub fn fma_f64(lhs: f64, rhs: f64, addend: f64, mode: RoundingMode) -> f64 {
    let rounded = host_fma_f64(lhs, rhs, addend);
    if mode == RoundingMode::Nearest
        || !lhs.is_finite()
        || !rhs.is_finite()
        || !addend.is_finite()
    {
        return rounded;
    }
    let exact = exact_fma_sum(
        ExactFmaValue::product_f64(lhs, rhs),
        ExactFmaValue::addend_f64(addend),
    );
    if exact.is_zero() {
        let positive_zero_product =
            (lhs == 0.0 || rhs == 0.0) && lhs.is_sign_negative() == rhs.is_sign_negative();
        return if mode == RoundingMode::Down && !(positive_zero_product && addend.to_bits() == 0)
        {
            -0.0
        } else {
            rounded
        };
    }
    let comparison = if rounded == f64::INFINITY {
        Ordering::Greater
    } else if rounded == f64::NEG_INFINITY {
        Ordering::Less
    } else {
        ExactFmaValue::addend_f64(rounded).compare(exact)
    };
    round_f64_candidate(rounded, comparison, exact.negative, mode)
}

pub(crate) fn round_f64_candidate(
    rounded: f64,
    comparison: Ordering,
    negative: bool,
    mode: RoundingMode,
) -> f64 {
    match rounding_adjustment(comparison, negative, mode) {
        Ordering::Less => rounded.next_down(),
        Ordering::Greater => rounded.next_up(),
        Ordering::Equal => rounded,
    }
}

pub(crate) fn rounding_adjustment(
    comparison: Ordering,
    negative: bool,
    mode: RoundingMode,
) -> Ordering {
    match mode {
        RoundingMode::Down if comparison == Ordering::Greater => Ordering::Less,
        RoundingMode::Up if comparison == Ordering::Less => Ordering::Greater,
        RoundingMode::Zero if !negative && comparison == Ordering::Greater => Ordering::Less,
        RoundingMode::Zero if negative && comparison == Ordering::Less => Ordering::Greater,
        _ => Ordering::Equal,
    }
}

pub fn add_f64(lhs: f64, rhs: f64, mode: RoundingMode) -> f64 {
    if mode == RoundingMode::Nearest || !lhs.is_finite() || !rhs.is_finite() {
        cuda_f64_add(lhs, rhs)
    } else {
        fma_f64(lhs, 1.0, rhs, mode)
    }
}

pub fn sub_f64(lhs: f64, rhs: f64, mode: RoundingMode) -> f64 {
    if mode == RoundingMode::Nearest || !lhs.is_finite() || !rhs.is_finite() {
        pin_nan2_f64(lhs, rhs, lhs - rhs)
    } else {
        fma_f64(lhs, 1.0, -rhs, mode)
    }
}

/// The zero addend takes the product's sign so `-0` survives.
pub fn mul_f64(lhs: f64, rhs: f64, mode: RoundingMode) -> f64 {
    if mode == RoundingMode::Nearest || !lhs.is_finite() || !rhs.is_finite() {
        pin_nan2_f64(lhs, rhs, lhs * rhs)
    } else {
        let zero = f64::from_bits((lhs.to_bits() ^ rhs.to_bits()) & (1_u64 << 63));
        fma_f64(lhs, rhs, zero, mode)
    }
}

pub fn div_f64(lhs: f64, rhs: f64, mode: RoundingMode) -> f64 {
    let rounded = pin_nan2_f64(lhs, rhs, lhs / rhs);
    if mode == RoundingMode::Nearest
        || !lhs.is_finite()
        || !rhs.is_finite()
        || lhs == 0.0
        || rhs == 0.0
    {
        return rounded;
    }
    let comparison = compare_division_candidate(rounded, lhs, rhs);
    round_f64_candidate(
        rounded,
        comparison,
        lhs.is_sign_negative() != rhs.is_sign_negative(),
        mode,
    )
}

pub(crate) fn compare_division_candidate(rounded: f64, lhs: f64, rhs: f64) -> Ordering {
    debug_assert!(lhs.is_finite() && rhs.is_finite() && lhs != 0.0 && rhs != 0.0);
    // Compare |candidate| * |denominator| with |numerator| exactly. The
    // product has at most 106 significand bits; no floating division residual
    // or thread-local rounding state is needed, even at exponent extremes.
    let magnitude_comparison = if rounded.is_infinite() {
        Ordering::Greater
    } else if rounded == 0.0 {
        Ordering::Less
    } else {
        let (candidate, candidate_exp) = positive_f64_dyadic(rounded.abs());
        let (denominator, denominator_exp) = positive_f64_dyadic(rhs.abs());
        let (numerator, numerator_exp) = positive_f64_dyadic(lhs.abs());
        compare_positive_dyadics(
            candidate * denominator,
            candidate_exp + denominator_exp,
            numerator,
            numerator_exp,
        )
    };
    let negative = lhs.is_sign_negative() != rhs.is_sign_negative();
    if negative {
        magnitude_comparison.reverse()
    } else {
        magnitude_comparison
    }
}

pub fn fma_f32(lhs: f32, rhs: f32, addend: f32, mode: RoundingMode) -> f32 {
    let rounded = host_fma_f32(lhs, rhs, addend);
    if mode == RoundingMode::Nearest
        || !lhs.is_finite()
        || !rhs.is_finite()
        || !addend.is_finite()
    {
        return rounded;
    }
    let exact = exact_fma_sum(
        ExactFmaValue::product(lhs, rhs),
        ExactFmaValue::addend(addend),
    );
    round_f32_from_exact_fma(rounded, exact, lhs * rhs, addend, mode)
}

pub fn fma_f32_ftz(lhs: f32, rhs: f32, addend: f32, mode: RoundingMode) -> f32 {
    let lhs = flush_subnormal_f32(lhs);
    let rhs = flush_subnormal_f32(rhs);
    let addend = flush_subnormal_f32(addend);
    flush_f32_result(fma_f32(lhs, rhs, addend, mode), || {
        let exact = exact_fma_sum(
            ExactFmaValue::product(lhs, rhs),
            ExactFmaValue::addend(addend),
        );
        exact
            .magnitude
            .compare(ExactFmaValue::addend(f32::MIN_POSITIVE).magnitude)
            == Ordering::Less
    })
}

pub(crate) fn saturate_float<T: PartialOrd + From<u8>>(value: T) -> T {
    if value.partial_cmp(&T::from(0)) != Some(Ordering::Greater) {
        T::from(0)
    } else if value > T::from(1) {
        T::from(1)
    } else {
        value
    }
}

/// PTX `.sat`: NaN and both zeros map to `+0`.
pub fn ptx_saturate_f32(value: f32) -> f32 {
    saturate_float(value)
}

pub fn ptx_saturate_f64(value: f64) -> f64 {
    saturate_float(value)
}
