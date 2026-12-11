/// `tirx.cuda.runtime_instr_desc`: sets both scale-factor ID fields of the
/// tcgen05 instruction descriptor to `sf_id`.
pub const fn tcgen_runtime_instruction_descriptor(bits: u32, sf_id: u32) -> u32 {
    (bits & !0x6000_0030_u32) | sf_id.wrapping_shl(29) | sf_id.wrapping_shl(4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tcgen_runtime_descriptor_replaces_only_the_two_scale_factor_fields() {
        let original = 0xa5a5_5a5a;
        for scale_factor_id in 0..=3 {
            let encoded = tcgen_runtime_instruction_descriptor(original, scale_factor_id);
            assert_eq!(encoded & !0x6000_0030, original & !0x6000_0030);
            assert_eq!((encoded >> 29) & 0x3, scale_factor_id);
            assert_eq!((encoded >> 4) & 0x3, scale_factor_id);
        }
    }

    #[test]
    fn cuda_ffs_matches_frontend_formula() {
        assert_eq!(crate::scalar::cuda_ffs_u32(0), 0);
        assert_eq!(crate::scalar::cuda_ffs_u32(1), 1);
        assert_eq!(crate::scalar::cuda_ffs_u32(0x8000_0000), 32);
        assert_eq!(crate::scalar::cuda_ffs_u32(0b1100), 3);
    }
}
