use super::*;

#[test]
fn resolves_a_cuda_helper() {
    let key = OpKey { name: "tirx.cuda.float_as_uint".into(), mods: vec![] };
    assert!(resolve_ptx(&key, &[Ty::U32], &[Ty::F32]).is_ok());
}

#[test]
fn shfl_and_redux_follow_legacy_lane_rules() {
    let src: WarpValue<u64> = std::array::from_fn(|l| 100 + l as u64);
    let b = [1u64; 32];
    let c = [0x1fu64; 32];
    let full = [u64::from(u32::MAX); 32];
    let (down, valid) = shfl_sync(ShflMode::Down, &src, &b, &c, &full, WarpMask::ALL).unwrap();
    assert_eq!(down[0], 101);
    assert_eq!(down[31], 131); // out of range: own value, predicate false
    assert!(!valid.contains(31) && valid.contains(30));
    let (bfly, _) = shfl_sync(ShflMode::Bfly, &src, &[1u64; 32], &c, &full, WarpMask::ALL).unwrap();
    // Lane 1 reads lane 2, which is not active.
    let err = shfl_sync(ShflMode::Down, &src, &b, &c, &full, WarpMask(0b11)).unwrap_err();
    assert_eq!(err.kind, OpErrorKind::Invalid);
    assert_eq!((bfly[0], bfly[1]), (101, 100));

    let values: WarpValue<u64> = std::array::from_fn(|l| l as u64);
    assert_eq!(redux(ReduxOp::Add, Ty::U32, &values, WarpMask::ALL).unwrap(), 496);
    assert_eq!(redux(ReduxOp::Max, Ty::U32, &values, WarpMask(0x0000_00f0)).unwrap(), 7);
    let neg: WarpValue<u64> = std::array::from_fn(|l| (-(l as i32)) as u32 as u64);
    assert_eq!(redux(ReduxOp::Min, Ty::S32, &neg, WarpMask::ALL).unwrap(), (-31i32) as u32 as u64);
    let f: WarpValue<u64> = std::array::from_fn(|l| (l as f32 * 0.5).to_bits() as u64);
    assert_eq!(redux(ReduxOp::Max, Ty::F32, &f, WarpMask::ALL).unwrap(), 15.5f32.to_bits() as u64);
    assert!(redux(ReduxOp::Add, Ty::U32, &values, WarpMask::NONE).is_err());
}

#[test]
fn reserved_operand_bits_are_operand_errors_not_unsupported() {
    use super::OpErrorKind;
    use numsim_oplib::tcgen05::integer::{decode_ti16, integer_shape, IntegerKind};
    use numsim_oplib::tcgen05::smem_desc::decode_matrix_descriptor;
    // The message says "unsupported", but reserved bits are an operand error.
    let error = decode_matrix_descriptor((1 << 46) | (1 << 50)).unwrap_err();
    assert!(error.message.contains("unsupported reserved/base/LBO-mode bits"), "{error}");
    assert_eq!(error.kind, OpErrorKind::Invalid);
    assert_eq!(decode_ti16(0x800, false).unwrap_err().kind, OpErrorKind::Invalid);
    let ti16 = (2 << 4) | (3 << 7) | (3 << 10) | (1 << 17) | (4 << 24) | (1 << 15);
    assert_eq!(integer_shape(IntegerKind::Ti16, ti16, 1, false, false).unwrap_err().kind, OpErrorKind::Unsupported);
}

#[test]
fn bulk_copy_layout_requires_16_byte_sizes_and_alignment() {
    use super::{bulk_copy_layout, OpErrorKind};
    for reduce in [false, true] {
        bulk_copy_layout(16, 0x1000, 0x2000, 0, reduce).unwrap();
        bulk_copy_layout(4096, 0x1010, 0x20f0, 3, reduce).unwrap();
        for (size, src, dst, needle) in [
            (12, 0x1000, 0x2000, "positive multiple of 16"),
            (0, 0x1000, 0x2000, "positive multiple of 16"),
            (u64::MAX, 0x1000, 0x2000, "positive multiple of 16"),
            (16, 0x1004, 0x2000, "16-byte aligned source and destination"),
            (16, 0x1000, 0x2001, "16-byte aligned source and destination"),
        ] {
            let err = bulk_copy_layout(size, src, dst, 1, reduce).unwrap_err();
            assert_eq!(err.kind, OpErrorKind::Invalid, "{err}");
            assert!(err.message.contains(needle), "{err}");
            assert!(err.message.contains(if reduce { "cp.reduce.async.bulk" } else { "cp.async.bulk" }));
        }
    }
}

#[test]
fn tcgen_mma_runtime_descriptor_must_match_declared_shape() {
    use crate::program::TcMmaKind;
    let mx = (8_u32 << 24) | (2 << 17) | (1 << 23);
    tcgen_mma_check_declared(TcMmaKind::MxF8f6f4, mx, [128, 16, 32]).unwrap();
    let err = tcgen_mma_check_declared(TcMmaKind::MxF8f6f4, mx ^ (1 << 17), [128, 16, 32]).unwrap_err();
    assert_eq!(err.kind, OpErrorKind::Invalid);
    assert!(err.message.contains("N=24") && err.message.contains("N=16"), "{err}");
    let f16 = (8_u32 << 24) | (2 << 17) | (1 << 4);
    tcgen_mma_check_declared(TcMmaKind::F16, f16, [128, 16, 16]).unwrap();
    assert!(tcgen_mma_check_declared(TcMmaKind::Tf32, f16, [128, 16, 16]).is_err());
}

/// `TcgenMmaArgs.declared` defaults to `None` when the JSON key is absent, so
/// older modules load.
#[test]
fn tcgen_mma_declared_field_serde_and_legality() {
    use crate::program::{CollectorOp, ConstId, Operand, TcA, TcMmaKind, TcgenMmaArgs};
    let op = Operand::Const(ConstId(0));
    let args = TcgenMmaArgs {
        kind: TcMmaKind::MxF8f6f4,
        cta_group: 1,
        d: op,
        a: TcA::Smem(op),
        b_desc: op,
        idesc: op,
        enable_input_d: op,
        ws: false,
        ws_b_buffer: 0,
        block_scale: Some((op, op, 32)),
        scale_input_d: None,
        sparse_meta: None,
        disable_output_lane: Vec::new(),
        collector_a: CollectorOp::None,
        collector_b: CollectorOp::None,
        ashift: false,
        lut_b: false,
        lut_b_addr: None,
        declared: None,
    };
    let mut json = serde_json::to_value(&args).unwrap();
    assert_eq!(json["declared"], serde_json::Value::Null);
    json.as_object_mut().unwrap().remove("declared");
    let back: TcgenMmaArgs = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(back.declared, None);
    json["declared"] = serde_json::json!([128, 16, 32]);
    let back: TcgenMmaArgs = serde_json::from_value(json).unwrap();
    assert_eq!(back.declared, Some([128, 16, 32]));

    use crate::program::declared_mma_shape_legal;
    declared_mma_shape_legal(TcMmaKind::MxF8f6f4, 1, [128, 16, 32]).unwrap();
    declared_mma_shape_legal(TcMmaKind::MxF8f6f4, 2, [256, 32, 32]).unwrap();
    declared_mma_shape_legal(TcMmaKind::F16, 1, [64, 8, 16]).unwrap();
    declared_mma_shape_legal(TcMmaKind::MxF4Nvf4, 1, [128, 256, 64]).unwrap();
    for (kind, cg, d) in [
        (TcMmaKind::MxF8f6f4, 1, [256, 16, 32]), // M=256 needs cta_group::2
        (TcMmaKind::F16, 1, [128, 12, 16]),      // N not a multiple of 8
        (TcMmaKind::F16, 1, [128, 16, 32 + 8]),  // K not the kind's
        (TcMmaKind::Tf32, 1, [128, 512, 8]),     // N > 256
    ] {
        assert!(declared_mma_shape_legal(kind, cg, d).is_err(), "{kind:?} {cg} {d:?}");
    }
}
