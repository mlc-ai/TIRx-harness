//! The swizzle XOR is a function of the absolute shared address, so callers
//! pass the destination pointer's absolute byte address as `absolute_base`
//! (for a shared::cluster address, only its byte-offset field).

use super::descriptor::table_entry;
use crate::types::{OpError, OpResult};

/// Independent of swizzle width so `tensormap.replace.swizzle_mode` preserves
/// this field. Only `B16` is legal for 32B/64B/96B swizzle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SwizzleAtomicity {
    B16,
    B32,
    B32Flip8,
    B64,
}

impl SwizzleAtomicity {
    /// PTX `swizzle_atomicity` codes are the variant order, which `code`
    /// relies on.
    pub fn from_code(code: u64) -> Option<Self> {
        table_entry(&[Self::B16, Self::B32, Self::B32Flip8, Self::B64], code)
    }

    pub const fn code(self) -> u8 {
        self as u8
    }

    pub const fn bytes(self) -> usize {
        match self {
            Self::B16 => 16,
            Self::B32 | Self::B32Flip8 => 32,
            Self::B64 => 64,
        }
    }

    /// Bits OR-ed into the NumSim TensorMap image format tag (byte 63).
    pub const fn tag_bits(self) -> u8 {
        match self {
            Self::B16 => 0,
            Self::B32 => 8,
            Self::B32Flip8 => 64,
            Self::B64 => 72,
        }
    }

    pub const fn from_tag(tag: u8) -> Self {
        match tag & 0x48 {
            0 => Self::B16,
            8 => Self::B32,
            64 => Self::B32Flip8,
            _ => Self::B64,
        }
    }
}

/// 96B swizzle (PTX Figure 32): 96-byte rows are packed consecutively, then
/// adjacent 16-byte atoms are exchanged in every odd 128-byte band.
pub fn swizzle_96b_offset(
    outer_linear: usize,
    inner_byte: usize,
    absolute_base: usize,
) -> OpResult<usize> {
    let absolute = outer_linear
        .checked_mul(96)
        .and_then(|row| row.checked_add(inner_byte))
        .and_then(|offset| absolute_base.checked_add(offset))
        .ok_or_else(|| OpError::invalid("96B swizzle address overflow"))?;
    (absolute ^ ((absolute >> 3) & 16))
        .checked_sub(absolute_base)
        .ok_or_else(|| OpError::invalid("96B swizzle precedes shared base"))
}

pub fn swizzle_absolute_address(
    absolute: usize,
    swizzle_bytes: usize,
    atomicity: SwizzleAtomicity,
) -> OpResult<usize> {
    let atom_bytes = atomicity.bytes();
    let groups = swizzle_bytes / atom_bytes;
    if !matches!(groups, 2 | 4 | 8) {
        return Err(OpError::unsupported(format!(
            "TensorMap swizzle has unsupported atom group count {groups}"
        )));
    }
    let flipped = if atomicity == SwizzleAtomicity::B32Flip8 {
        absolute ^ ((absolute >> 4) & 8)
    } else {
        absolute
    };
    Ok(flipped ^ (((absolute >> 7) & (groups - 1)) * atom_bytes))
}

/// Swizzled rows occupy at least one swizzle span; interleaved rows can span
/// several groups and use the same absolute-address atom XOR.
pub fn shared_byte_offset(
    swizzle_bytes: Option<usize>,
    atomicity: SwizzleAtomicity,
    outer_linear: usize,
    inner_byte: usize,
    inner_row_bytes: usize,
    absolute_base: usize,
) -> OpResult<usize> {
    let Some(swizzle_bytes) = swizzle_bytes else {
        return outer_linear
            .checked_mul(inner_row_bytes)
            .and_then(|row| row.checked_add(inner_byte))
            .ok_or_else(|| OpError::invalid("dense TensorMap shared offset overflow"));
    };
    if swizzle_bytes == 96 {
        return swizzle_96b_offset(outer_linear, inner_byte, absolute_base);
    }
    let atom_bytes = atomicity.bytes();
    let groups = swizzle_bytes / atom_bytes;
    if !matches!(groups, 2 | 4 | 8) {
        return Err(OpError::unsupported(format!(
            "TensorMap swizzle has unsupported atom group count {groups}"
        )));
    }
    let absolute = outer_linear
        .checked_mul(inner_row_bytes.max(swizzle_bytes))
        .and_then(|row| row.checked_add(inner_byte))
        .and_then(|offset| absolute_base.checked_add(offset))
        .ok_or_else(|| OpError::invalid("swizzled TensorMap shared offset overflow"))?;
    swizzle_absolute_address(absolute, swizzle_bytes, atomicity)?
        .checked_sub(absolute_base)
        .ok_or_else(|| OpError::invalid("swizzled TensorMap precedes shared base"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swizzle_matches_rank_coordinates_oracle() {
        assert_eq!(
            shared_byte_offset(Some(32), SwizzleAtomicity::B16, 4, 0, 32, 0).unwrap(),
            144
        );
        assert_eq!(
            shared_byte_offset(Some(128), SwizzleAtomicity::B16, 1, 0, 128, 0).unwrap(),
            144
        );
        assert_eq!(
            shared_byte_offset(Some(128), SwizzleAtomicity::B16, 1, 16, 128, 0).unwrap(),
            128
        );
    }

    #[test]
    fn swizzle_atom_rotation_matches_pointer_phase_oracle() {
        for swizzle in [32_usize, 64, 128] {
            let groups = swizzle / 16;
            let row_shift = match groups {
                2 => 2,
                4 => 1,
                _ => 0,
            };
            for phase in 0..8_usize {
                for outer in 0..16_usize {
                    for byte in [0_usize, 7, 15] {
                        let expected =
                            outer * swizzle + ((outer >> row_shift) + phase) % groups * 16 + byte;
                        assert_eq!(
                            shared_byte_offset(
                                Some(swizzle),
                                SwizzleAtomicity::B16,
                                outer,
                                byte,
                                16,
                                phase * 128
                            )
                            .unwrap(),
                            expected
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn atomicity_tag_round_trips_and_96b_swaps_odd_bands() {
        for atomicity in [
            SwizzleAtomicity::B16,
            SwizzleAtomicity::B32,
            SwizzleAtomicity::B32Flip8,
            SwizzleAtomicity::B64,
        ] {
            assert_eq!(
                SwizzleAtomicity::from_tag(0xA7 | atomicity.tag_bits()),
                atomicity
            );
        }
        // Row 1 starts at absolute 96: band 0 (bit 7 clear) -> unchanged.
        assert_eq!(swizzle_96b_offset(1, 0, 0).unwrap(), 96);
        // Absolute 128 is in odd band: atom exchanged with its neighbour.
        assert_eq!(swizzle_96b_offset(1, 32, 0).unwrap(), 144);
        assert_eq!(swizzle_96b_offset(1, 48, 0).unwrap(), 128);
        // B32Flip8 flips bit 3 by bit 7.
        assert_eq!(
            swizzle_absolute_address(128, 128, SwizzleAtomicity::B32Flip8).unwrap(),
            128 ^ 8 ^ 32
        );
        assert!(shared_byte_offset(Some(32), SwizzleAtomicity::B32, 0, 0, 16, 0).is_err());
    }
}
