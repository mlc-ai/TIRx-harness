use super::layouts::block_scale_location;
use crate::cvt::{
    float8_e4m3fn_bits_to_f32, float8_e8m0fnu_bits_to_f32, narrow_float_bits_to_f32_checked,
    FLOAT8_UE5M3,
};
use crate::types::{OpError, OpResult};

pub type ScaleDecoder = fn(u8) -> OpResult<f32>;

pub fn decode_ue8m0_scale(bits: u8) -> OpResult<f32> {
    Ok(float8_e8m0fnu_bits_to_f32(bits))
}

pub fn decode_ue5m3_scale(bits: u8) -> OpResult<f32> {
    Ok(narrow_float_bits_to_f32_checked(bits, FLOAT8_UE5M3).unwrap_or(f32::NAN))
}

/// `ue4m3` is a 7-bit unsigned format whose MSB is padding PTX ISA 5.2.3
/// requires to be zero.
pub fn decode_ue4m3_scale(bits: u8) -> OpResult<f32> {
    if bits & 0x80 != 0 {
        return Err(OpError::invalid(format!(
            "raw mxf4nvf4 ue4m3 scale byte {bits:#04x} sets the padding MSB"
        )));
    }
    Ok(float8_e4m3fn_bits_to_f32(bits))
}

#[allow(clippy::too_many_arguments)]
pub fn read_block_scale(
    read_byte: &mut impl FnMut(usize, usize, usize) -> OpResult<u8>,
    address: u32,
    scale_id: usize,
    matrix_row: usize,
    vector_index: usize,
    decode: ScaleDecoder,
    matrix_rows: usize,
    lanes_per_column: usize,
) -> OpResult<f32> {
    let (lane, column, byte) = block_scale_location(
        address,
        scale_id,
        matrix_row,
        vector_index,
        matrix_rows,
        lanes_per_column,
    )?;
    decode(read_byte(lane, column, byte)?)
}

pub fn apply_row_scales(
    values: &mut [f32],
    k: usize,
    scales: &[f32],
    scale_row_base: usize,
    negate: bool,
) {
    for (row, values) in values.chunks_exact_mut(k).enumerate() {
        let scale = scales[scale_row_base + row];
        for value in values {
            *value *= scale;
            if negate {
                *value = -*value;
            }
        }
    }
}

pub fn check_joint_scales(previous: Option<&[f32]>, scales: &[f32]) -> OpResult<()> {
    if previous.is_some_and(|previous| {
        previous
            .iter()
            .zip(scales)
            .any(|(a, b)| a.to_bits() != b.to_bits())
    }) {
        return Err(OpError::invalid(
            "raw TCGEN SFB copies disagree across CTAs",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ue4m3_scale_decodes_as_unsigned_e4m3_and_rejects_a_set_padding_bit() {
        assert_eq!(decode_ue4m3_scale(0x38).unwrap(), 1.0_f32);
        assert_eq!(decode_ue4m3_scale(0x3c).unwrap(), 1.5_f32);
        assert_eq!(decode_ue4m3_scale(0x00).unwrap(), 0.0_f32);
        assert!(decode_ue4m3_scale(0x7f).unwrap().is_nan());
        let error = decode_ue4m3_scale(0xb8).unwrap_err();
        assert!(error.to_string().contains("sets the padding MSB"));
    }
}
