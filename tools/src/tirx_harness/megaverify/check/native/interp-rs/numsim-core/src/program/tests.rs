use super::*;

#[test]
fn dim_expr_eval() {
    let e = DimExpr::CeilDiv(
        Box::new(DimExpr::Param(ParamId(0))),
        Box::new(DimExpr::Const(128)),
    );
    assert_eq!(e.eval(&|_| Some(1000)), Some(8));
    let e = DimExpr::FloorDiv(Box::new(DimExpr::Const(-7)), Box::new(DimExpr::Const(2)));
    assert_eq!(e.eval(&|_| None), Some(-4));
    assert_eq!(DimExpr::Param(ParamId(0)).eval(&|_| None), None);
}

#[test]
fn instr_size_is_bounded() {
    assert!(
        std::mem::size_of::<Instr>() <= 128,
        "Instr is {} bytes",
        std::mem::size_of::<Instr>()
    );
}

fn base() -> Program {
    let mut p = Program::empty("t", 32);
    p.regs.push(RegDecl {
        ty: Ty::U32,
        name: None,
        uniform: false,
    });
    p.regs.push(RegDecl {
        ty: Ty::PRED,
        name: None,
        uniform: false,
    });
    p.consts.push(Const {
        ty: Ty::U32,
        bits: 7,
    });
    p
}

fn with_code(mut p: Program, code: Vec<Instr>) -> Program {
    p.code_sites = vec![SiteId::NONE; code.len()];
    p.code = code;
    p
}

#[test]
fn validate_rejects_corrupt_programs() {
    let k = Operand::Const(ConstId(0));
    let p = with_code(
        base(),
        vec![Instr::Binary {
            op: BinOp::Add,
            ty: Ty::vector(Dtype::U32, 4),
            dst: Reg(0),
            a: k,
            b: k,
        }],
    );
    assert!(p.validate().is_err());
    let p = with_code(
        base(),
        vec![Instr::Binary {
            op: BinOp::Add,
            ty: Ty::vector(Dtype::U32, 0),
            dst: Reg(0),
            a: k,
            b: k,
        }],
    );
    assert!(p.validate().is_err());
    let mut p = base();
    p.consts[0].bits = 1 << 40;
    assert!(p.validate().is_err());
    // Else pointing at another frame's EndIf.
    let c = Operand::Reg(Reg(1));
    let p = with_code(
        base(),
        vec![
            Instr::If {
                cond: c,
                else_pc: Pc(1),
                end_pc: Pc(4),
                elect: false,
            },
            Instr::Else { end_pc: Pc(3) },
            Instr::If {
                cond: c,
                else_pc: Pc(3),
                end_pc: Pc(3),
                elect: false,
            },
            Instr::EndIf,
            Instr::EndIf,
        ],
    );
    assert!(p.validate().is_err());
    // Main body falling through into predicate code.
    let mut p = with_code(
        base(),
        vec![
            Instr::Nop,
            Instr::Mov {
                dst: Reg(0),
                src: k,
            },
        ],
    );
    p.preds.push(PredProgram {
        arg: Reg(0),
        start: Pc(1),
        end: Pc(2),
        result: Reg(1),
        reads_memory: false,
    });
    assert!(p.validate().is_err());
    let mut p = with_code(
        base(),
        vec![
            Instr::Exit,
            Instr::Mov {
                dst: Reg(0),
                src: k,
            },
        ],
    );
    p.preds.push(PredProgram {
        arg: Reg(0),
        start: Pc(1),
        end: Pc(2),
        result: Reg(1),
        reads_memory: false,
    });
    assert!(p.validate().is_ok());
    let p = with_code(base(), vec![Instr::Unsupported { reason: StrId(3) }]);
    assert!(p.validate().is_err());
}

#[test]
fn serde_is_strict() {
    let ok = r#"{"Assert":{"cond":{"Reg":0},"msg":null}}"#;
    assert!(serde_json::from_str::<Instr>(ok).is_ok());
    let missing = r#"{"Assert":{"cond":{"Reg":0}}}"#;
    assert!(serde_json::from_str::<Instr>(missing).is_err());
    let unknown = r#"{"Assert":{"cond":{"Reg":0},"msg":null,"mesage":null}}"#;
    assert!(serde_json::from_str::<Instr>(unknown).is_err());
    assert!(serde_json::from_str::<Ty>(r#"{"elem":"F32","lanes":1,"x":0}"#).is_err());
}

#[test]
fn sub_byte_offsets() {
    let b = BufferDecl {
        name: "a".into(),
        space: Space::Shared,
        dtype: Ty::scalar(Dtype::E2M1),
        shape: vec![],
        strides: vec![],
        param_slot: None,
        base: 0,
        base_reg: None,
        byte_len: None,
        align: 16,
        view_of: None,
        sync_words: false,
        address: None,
    };
    assert_eq!(b.byte_offset(6), Some(3));
    assert_eq!(b.byte_offset(5), None);
}

#[test]
fn json_is_externally_tagged() {
    let j = serde_json::to_string(&Instr::Else { end_pc: Pc(3) }).unwrap();
    assert_eq!(j, r#"{"Else":{"end_pc":3}}"#);
    assert_eq!(serde_json::to_string(&Instr::EndIf).unwrap(), r#""EndIf""#);
    let j = serde_json::to_string(&Operand::Const(ConstId(2))).unwrap();
    assert_eq!(j, r#"{"Const":2}"#);
}
