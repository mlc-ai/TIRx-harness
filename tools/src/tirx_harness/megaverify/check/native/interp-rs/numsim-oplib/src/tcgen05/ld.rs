use numsim_types::TcShape;
use crate::types::{OpError, OpResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LdReduction {
    F32 {
        max: bool,
        abs: bool,
        nan: bool,
    },
    U32 {
        max: bool,
    },
    I32 {
        max: bool,
    },
}

impl LdReduction {
    pub fn apply(self, lhs: u32, rhs: u32) -> u32 {
        match self {
            Self::F32 { max, abs, nan } => {
                let value = |bits| {
                    let value = f32::from_bits(bits);
                    if abs {
                        value.abs()
                    } else {
                        value
                    }
                };
                let (lhs, rhs) = (value(lhs), value(rhs));
                if max {
                    crate::scalar::ptx_max_f32(lhs, rhs, false, nan).to_bits()
                } else {
                    crate::scalar::ptx_min_f32(lhs, rhs, false, nan).to_bits()
                }
            }
            Self::U32 { max } => {
                if max {
                    lhs.max(rhs)
                } else {
                    lhs.min(rhs)
                }
            }
            Self::I32 { max } => {
                let (lhs, rhs) = (lhs as i32, rhs as i32);
                (if max { lhs.max(rhs) } else { lhs.min(rhs) }) as u32
            }
        }
    }

    pub fn reduce(self, values: impl IntoIterator<Item = u32>) -> Option<u32> {
        values.into_iter().reduce(|lhs, rhs| self.apply(lhs, rhs))
    }
}

pub fn ld_destination_count(
    shape: TcShape,
    num: usize,
    packed: bool,
    reduction: bool,
    compression: Option<(bool, bool)>,
) -> OpResult<usize> {
    let expected = shape
        .registers_per_num()
        .checked_mul(num)
        .ok_or_else(|| OpError::invalid("tcgen05.ld register count overflow"))?;
    if reduction
        && (packed
            || num < 2
            || !matches!(shape, TcShape::S32x32b | TcShape::S16x32bx2 { .. }))
    {
        return Err(OpError::invalid(
            "tcgen05.ld.red requires an unpacked 32x32b/16x32bx2 load with at least x2",
        ));
    }
    if compression.is_some() && (packed || num < 4 || !matches!(shape, TcShape::S32x32b)) {
        return Err(OpError::invalid(
            "tcgen05.ld.spcompress requires unpacked 32x32b with at least x4",
        ));
    }
    Ok(if compression.is_some() {
        num.div_ceil(32) + num / 2
    } else {
        expected
    } + usize::from(reduction))
}

pub fn spcompress_lane(
    values: &[u32],
    valid: &[bool],
    maximum: bool,
    absolute: bool,
    pair_indices: impl Fn([f32; 4], bool) -> [usize; 2],
) -> (Vec<u32>, Vec<bool>) {
    let num = values.len();
    let metadata_count = num.div_ceil(32);
    let outputs = metadata_count + num / 2;
    let mut output = vec![0_u32; outputs];
    let mut output_valid = vec![true; outputs];
    for group in 0..num / 4 {
        let group_valid = (0..4).all(|i| valid[group * 4 + i]);
        let pair = pair_indices(
            std::array::from_fn(|i| {
                let value = f32::from_bits(values[group * 4 + i]);
                if absolute {
                    value.abs()
                } else {
                    value
                }
            }),
            maximum,
        );
        for (j, index) in pair.into_iter().enumerate() {
            let element = group * 2 + j;
            output[element / 16] |= (index as u32) << ((element % 16) * 2);
            output_valid[element / 16] &= group_valid;
            output[metadata_count + element] = values[group * 4 + index];
            output_valid[metadata_count + element] = group_valid;
        }
    }
    (output, output_valid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reductions_follow_their_operand_type() {
        let r = LdReduction::I32 { max: true };
        assert_eq!(r.reduce([(-3_i32) as u32, 2, (-7_i32) as u32]), Some(2));
        assert_eq!(LdReduction::U32 { max: false }.reduce([5, 3, 9]), Some(3));
        let abs_max = LdReduction::F32 {
            max: true,
            abs: true,
            nan: false,
        };
        assert_eq!(
            abs_max.reduce([(-4.0_f32).to_bits(), 3.0_f32.to_bits()]),
            Some(4.0_f32.to_bits())
        );
        let nan_min = LdReduction::F32 {
            max: false,
            abs: false,
            nan: true,
        };
        assert!(f32::from_bits(nan_min.apply(f32::NAN.to_bits(), 1.0_f32.to_bits())).is_nan());
    }

    #[test]
    fn ld_variant_register_counts() {
        assert_eq!(
            ld_destination_count(TcShape::S16x256b, 2, false, false, None).unwrap(),
            8
        );
        assert_eq!(
            ld_destination_count(TcShape::S32x32b, 4, false, true, None).unwrap(),
            5
        );
        assert_eq!(
            ld_destination_count(
                TcShape::S32x32b,
                64,
                false,
                false,
                Some((true, false))
            )
            .unwrap(),
            2 + 32
        );
        assert!(ld_destination_count(TcShape::S16x64b, 4, false, true, None).is_err());
        assert!(
            ld_destination_count(TcShape::S32x32b, 2, false, false, Some((true, true)))
                .is_err()
        );
    }

    #[test]
    fn spcompress_keeps_two_of_four_with_metadata() {
        let values = [1.0_f32, -5.0, 3.0, 0.5].map(f32::to_bits);
        let (out, valid) = spcompress_lane(
            &values,
            &[true; 4],
            true,
            true,
            crate::arith::sparse_pair_indices,
        );
        assert_eq!(out.len(), 1 + 2);
        assert_eq!(out[0], 1 | (2 << 2));
        assert_eq!(out[1..], [(-5.0_f32).to_bits(), 3.0_f32.to_bits()]);
        assert!(valid.iter().all(|v| *v));
    }
}
