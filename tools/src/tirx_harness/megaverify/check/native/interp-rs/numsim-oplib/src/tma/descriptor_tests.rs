use super::*;
use numsim_types::TmapField;
use crate::tma::tensor_map::{TensorMapLayout, TensorMapSpec};

fn u32_map(
    global_shape: Vec<usize>,
    global_strides: Vec<usize>,
    box_shape: Vec<usize>,
) -> TensorMapLayout {
    let rank = global_shape.len();
    TensorMapLayout::new(
        TensorMapSpec::tiled(
            global_shape,
            global_strides,
            box_shape,
            vec![1; rank],
            TensorMapElementType::U32,
            None,
            None,
            TensorMapFillMode::Zero,
        ),
        0,
        1 << 20,
    )
    .unwrap()
}

#[test]
fn replacement_fields_use_ptx_encodings_and_preserve_other_image_fields() {
    let map = u32_map(vec![8, 8], vec![32], vec![8, 8]);
    let original = map.to_image(16);
    for (field, limit) in [
        (TmapField::BoxDim, MAX_BOX_DIMENSION),
        (TmapField::ElementStride, MAX_ELEMENT_STRIDE),
    ] {
        for index in 0..5 {
            for value in [1, 2, limit] {
                let mut image = original.clone();
                image.replace_field(field, Some(index), value as u64).unwrap();
                let mut expected = original.clone();
                if field == TmapField::BoxDim {
                    expected.box_shape[index] = value;
                } else {
                    expected.element_strides[index] = value;
                }
                assert_eq!(
                    TensorMapImage::decode(&image.encode().unwrap()).unwrap(),
                    expected
                );
            }
        }
        for (index, value) in [(0, 0), (0, limit as u64 + 1), (0, u64::MAX), (5, 1)] {
            let mut image = original.clone();
            assert!(image.replace_field(field, Some(index), value).is_err());
            assert_eq!(image, original);
        }
    }
    for (code, dtype) in [
        (0, TensorMapElementType::U8),
        (1, TensorMapElementType::U16),
        (2, TensorMapElementType::U32),
        (3, TensorMapElementType::I32),
        (4, TensorMapElementType::U64),
        (5, TensorMapElementType::I64),
        (6, TensorMapElementType::F16),
        (7, TensorMapElementType::F32),
        (8, TensorMapElementType::F32Ftz),
        (9, TensorMapElementType::F64),
        (10, TensorMapElementType::Bf16),
        (11, TensorMapElementType::Tf32),
        (12, TensorMapElementType::Tf32Ftz),
    ] {
        let mut image = original.clone();
        image.replace_field(TmapField::ElemType, None, code).unwrap();
        let expected = TensorMapImage {
            element_type: dtype,
            ..original.clone()
        };
        assert_eq!(
            TensorMapImage::decode(&image.encode().unwrap()).unwrap(),
            expected
        );
    }
    for (field, value) in [
        (TmapField::Rank, 4),
        (TmapField::SwizzleMode, 3),
        (TmapField::SwizzleMode, 4),
        (TmapField::FillMode, 1),
        (TmapField::InterleaveLayout, 0),
        (TmapField::InterleaveLayout, 1),
        (TmapField::InterleaveLayout, 2),
        (TmapField::SwizzleAtomicity, 3),
        (TmapField::GlobalAddress, 0x2000),
    ] {
        let mut image = original.clone();
        image.replace_field(field, None, value).unwrap();
        let mut expected = original.clone();
        match field {
            TmapField::Rank => expected.rank = 5,
            TmapField::SwizzleMode => expected.swizzle_bytes = Some(if value == 4 { 96 } else { 128 }),
            TmapField::FillMode => expected.fill_mode = TensorMapFillMode::OobNan,
            TmapField::SwizzleAtomicity => expected.swizzle_atomicity = SwizzleAtomicity::B64,
            TmapField::GlobalAddress => expected.global_address = value,
            TmapField::InterleaveLayout => {
                expected.interleave_bytes = match value {
                    0 => None,
                    1 => Some(16),
                    2 => Some(32),
                    _ => unreachable!(),
                }
            }
            _ => unreachable!(),
        }
        assert_eq!(
            TensorMapImage::decode(&image.encode().unwrap()).unwrap(),
            expected
        );
    }
    for (field, index, value) in [
        (TmapField::Rank, None, 5),
        (TmapField::ElemType, None, 13),
        (TmapField::ElemType, None, 16),
        (TmapField::SwizzleMode, None, 5),
        (TmapField::FillMode, None, 2),
        (TmapField::InterleaveLayout, None, 3),
        (TmapField::SwizzleAtomicity, None, 4),
        (TmapField::GlobalAddress, None, 0x2008),
        (TmapField::GlobalStrideUpper, None, 0),
        (TmapField::Rank, Some(0), 1),
        (TmapField::GlobalDim, None, 1),
        (TmapField::GlobalStride, Some(4), 16),
    ] {
        let mut image = original.clone();
        assert!(image.replace_field(field, index, value).is_err());
        assert_eq!(image, original);
    }
}

#[test]
fn private_image_round_trips_documented_field_maxima() {
    let maximum_stride = usize::try_from(MAX_GLOBAL_STRIDE - 16).unwrap();
    let maximum_dimension = usize::try_from(MAX_GLOBAL_DIMENSION).unwrap();
    let image = TensorMapImage {
        global_address: u64::MAX,
        im2col: None,
        rank: 5,
        physical_global_shape: [maximum_dimension; 5],
        physical_global_strides: [0, 16, maximum_stride, 32],
        box_shape: [MAX_BOX_DIMENSION; 5],
        element_strides: [MAX_ELEMENT_STRIDE; 5],
        element_type: TensorMapElementType::U32x2,
        interleave_bytes: None,
        fp4_shared_layout: None,
        swizzle_bytes: Some(128),
        swizzle_atomicity: SwizzleAtomicity::B16,
        fill_mode: TensorMapFillMode::Zero,
    };

    let encoded = image.encode().unwrap();
    assert_eq!(encoded.len(), TENSOR_MAP_PAYLOAD_BYTES);
    assert_eq!(u32::from_le_bytes(encoded[16..20].try_into().unwrap()), 0);
    assert_eq!(TensorMapImage::decode(&encoded).unwrap(), image);
}

#[test]
fn override_decodes_all_four_stride_nibbles_without_mutating_source() {
    let original = TensorMapLayout::new(
        TensorMapSpec::tiled(
            vec![4, 1, 1, 1, 1],
            vec![16; 4],
            vec![4, 1, 1, 1, 1],
            vec![1; 5],
            TensorMapElementType::F32,
            None,
            None,
            TensorMapFillMode::Zero,
        ),
        0,
        128 * 1024,
    )
    .unwrap();
    let source = original.to_image(16);
    let mut image = source.clone();
    image
        .apply_overrides(5, &[4, 1, 1, 1, 1], &[1, 2, 3, 4], 0x4321, &[0; 5])
        .unwrap();
    // The overridden image must still materialize: strides are not
    // validated against a span here.
    for axis in 0..4 {
        assert_eq!(
            image.physical_global_strides[axis],
            (((axis + 1) << 32) | (axis + 1)) << 4
        );
    }
    let overridden = image.materialize().unwrap();
    assert_eq!(overridden.global_strides, image.physical_global_strides);
    assert_eq!(source.physical_global_strides, [16; 4]);
    assert_eq!(original.global_strides, [16; 4]);
    let mut bad = source.clone();
    assert!(bad
        .apply_overrides(5, &[4, 1, 1, 1, 1], &[1, 2, 3, 4], 0x14321, &[0; 5])
        .is_err());
    assert!(bad
        .apply_overrides(5, &[4, 1, 1, 1, 1], &[1, 2, 3, 4], 0, &[1, 0, 0, 0, 0])
        .unwrap_err()
        .to_string()
        .contains("zero coordinates"));
    assert!(bad.apply_overrides(5, &[], &[1], 0, &[0; 5]).is_err());
}

#[test]
fn private_image_write_leaves_descriptor_tail_untouched() {
    let mut descriptor = vec![0xa5; TENSOR_MAP_DESCRIPTOR_BYTES];
    let image = TensorMapImage {
        global_address: 7,
        im2col: None,
        rank: 1,
        physical_global_shape: [16, 1, 1, 1, 1],
        physical_global_strides: [0; 4],
        box_shape: [16, 1, 1, 1, 1],
        element_strides: [1; 5],
        element_type: TensorMapElementType::U8,
        interleave_bytes: None,
        fp4_shared_layout: None,
        swizzle_bytes: None,
        swizzle_atomicity: SwizzleAtomicity::B16,
        fill_mode: TensorMapFillMode::Zero,
    };

    image.write_descriptor(&mut descriptor).unwrap();

    assert_eq!(
        TensorMapImage::decode_descriptor(&descriptor).unwrap(),
        image
    );
    assert_eq!(
        &descriptor[TENSOR_MAP_PAYLOAD_BYTES..],
        &[0xa5; TENSOR_MAP_DESCRIPTOR_BYTES - TENSOR_MAP_PAYLOAD_BYTES][..],
    );
}

#[test]
fn im2col_image_extension_round_trips() {
    let image = TensorMapImage {
        global_address: 3,
        im2col: Some(TensorMapIm2col {
            lower: [-1, -2, 0],
            upper: [3, 0, 0],
            wide: true,
        }),
        rank: 4,
        physical_global_shape: [64, 8, 8, 2, 1],
        physical_global_strides: [128, 1024, 8192, 0],
        box_shape: [64, 1000, 1, 1, 1],
        element_strides: [1; 5],
        element_type: TensorMapElementType::F16,
        interleave_bytes: None,
        fp4_shared_layout: None,
        swizzle_bytes: Some(128),
        swizzle_atomicity: SwizzleAtomicity::B32,
        fill_mode: TensorMapFillMode::OobNan,
    };
    let encoded = image.encode().unwrap();
    assert_eq!(encoded.len(), 80);
    assert_eq!(tensor_map_payload_bytes(encoded[63]), 80);
    assert_eq!(TensorMapImage::decode(&encoded).unwrap(), image);
    let mut bad = encoded.clone();
    bad[77] = 1;
    assert_eq!(
        TensorMapImage::decode(&bad).unwrap_err().message,
        "invalid im2col TensorMap extension"
    );
}

#[test]
fn relocated_images_are_unsupported() {
    let image = u32_map(vec![8, 8], vec![32], vec![8, 8]).to_image(0x1000);
    let encoded = image.encode().unwrap();
    assert_eq!(TensorMapImage::decode(&encoded).unwrap(), image);
    let mut no_host_flag = encoded.clone();
    no_host_flag[60] &= !(1 << 5);
    let mut offset = encoded;
    offset[8] = 16;
    for bytes in [no_host_flag, offset] {
        let error = TensorMapImage::decode(&bytes).unwrap_err();
        assert_eq!(error.kind, crate::types::OpErrorKind::Unsupported);
        assert!(error.message.contains("relocated"), "{error}");
    }
}
