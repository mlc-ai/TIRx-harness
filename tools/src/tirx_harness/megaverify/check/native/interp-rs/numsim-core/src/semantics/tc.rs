//! Not modeled (fail closed): `.sp.ashift` CTA-pair M=128, sparse
//! block-scaled FP4 beyond the SS CTA1 UE8M0 form.

mod mma;

use super::{InstrDesc, OpError, OpResult, TcArch, TcMmaOptions, TcSmemRead, TcTmemRead, TcTmemWrite};
use crate::dtype::Dtype;
use crate::program::{CollectorOp, TcMmaKind};
use numsim_oplib::tcgen05::instr_desc::{
    decode_b16, decode_f8f6f4, decode_mxf4_for_cta_group, decode_mxf8f6f4, decode_sparse_mxf4,
    decode_tf32, mxf4nvf4_vec2x_scale, mxf4nvf4_vec4x_scale, Mxf4ScaleSpelling,
};
use numsim_oplib::tcgen05::integer::{integer_shape, IntegerKind};
use numsim_oplib::tcgen05::narrow::NarrowFormat;

pub(crate) fn mxf4_spellings(
    kind: TcMmaKind,
    idesc: u32,
    block: Option<u8>,
) -> OpResult<Vec<Mxf4ScaleSpelling>> {
    Ok(match (kind, block) {
        (TcMmaKind::MxF4, None | Some(32)) => vec![Mxf4ScaleSpelling::Ue8m0Vec2x],
        (TcMmaKind::MxF4Nvf4, Some(16)) => vec![mxf4nvf4_vec4x_scale(idesc)],
        (TcMmaKind::MxF4Nvf4, Some(32)) => vec![mxf4nvf4_vec2x_scale(idesc)],
        (TcMmaKind::MxF4Nvf4, None) => {
            vec![mxf4nvf4_vec4x_scale(idesc), mxf4nvf4_vec2x_scale(idesc)]
        }
        (kind, block) => {
            return Err(OpError::invalid(format!(
                "{kind:?} block-scale block size {block:?} is invalid"
            )))
        }
    })
}

fn scale_dtype(spelling: Mxf4ScaleSpelling) -> Dtype {
    match spelling.scale_format_bit() {
        0 => Dtype::UE4M3,
        2 => Dtype::UE5M3,
        _ => Dtype::UE8M0,
    }
}

fn decode_one(idesc: u32, kind: TcMmaKind, cta: usize, ws: bool) -> OpResult<InstrDesc> {
    let ws_shift = ((idesc >> 30) & 3) as u8;
    let bit = |n: u32| idesc & (1 << n) != 0;
    let sparse = bit(2);
    let common = InstrDesc {
        a_major_mn: bit(15),
        b_major_mn: bit(16),
        negate_a: bit(13),
        negate_b: bit(14),
        sparse,
        max_shift: if ws { ws_shift } else { 0 },
        ..InstrDesc::default()
    };
    let shape = |m: usize, n: usize| -> OpResult<(u16, u16)> {
        Ok((
            u16::try_from(m).map_err(|_| OpError::invalid("idesc M overflow"))?,
            u16::try_from(n).map_err(|_| OpError::invalid("idesc N overflow"))?,
        ))
    };
    Ok(match kind {
        TcMmaKind::F16 => {
            let a_bf16 = (idesc >> 7) & 7 == 1;
            let b_bf16 = (idesc >> 10) & 7 == 1;
            let decoded = decode_b16(idesc, a_bf16, b_bf16, cta as u32, ws, sparse)?;
            let (m, n) = shape(decoded.m, decoded.n)?;
            let ab = if a_bf16 { Dtype::BF16 } else { Dtype::F16 };
            let d = if bit(4) { Dtype::F32 } else { Dtype::F16 };
            InstrDesc {
                m,
                n,
                a: Some(ab),
                b: Some(ab),
                d: Some(d),
                ..common
            }
        }
        TcMmaKind::Tf32 => {
            let decoded = decode_tf32(idesc, cta, ws, sparse)?;
            let (m, n) = shape(decoded.m, decoded.n)?;
            InstrDesc {
                m,
                n,
                a: Some(Dtype::TF32),
                b: Some(Dtype::TF32),
                d: Some(Dtype::F32),
                ..common
            }
        }
        TcMmaKind::F8f6f4 => {
            let a = NarrowFormat::decode((idesc >> 7) & 7, "A")?;
            let b = NarrowFormat::decode((idesc >> 10) & 7, "B")?;
            let d_f16 = (idesc >> 4) & 3 == 0;
            let decoded = decode_f8f6f4(idesc, a, b, d_f16, cta as u32, false, ws, sparse)?;
            let (m, n) = shape(decoded.m, decoded.n)?;
            let d = if d_f16 { Dtype::F16 } else { Dtype::F32 };
            InstrDesc {
                m,
                n,
                a: Some(a.dtype()),
                b: Some(b.dtype()),
                d: Some(d),
                ..common
            }
        }
        TcMmaKind::I8 | TcMmaKind::Ti16 => {
            let ti16 = (idesc >> 7) & 7 == 3;
            let integer = if ti16 {
                IntegerKind::Ti16
            } else {
                IntegerKind::I8
            };
            let (m, n, _, _) = integer_shape(integer, idesc, cta, ws, sparse)?;
            let (m, n) = shape(m, n)?;
            let int = |format: u32| match format {
                1 => Some(Dtype::S8),
                0 => Some(Dtype::U8),
                _ => None,
            };
            InstrDesc {
                m,
                n,
                a: int((idesc >> 7) & 7),
                b: int((idesc >> 10) & 7),
                d: Some(Dtype::S32),
                // kind::i8 reserves bits 13/14 (checked above); TI16 negates.
                negate_a: ti16 && bit(13),
                negate_b: ti16 && bit(14),
                ..common
            }
        }
        TcMmaKind::MxF8f6f4 => {
            if ws {
                return Err(OpError::invalid("block-scaled MMA has no .ws form"));
            }
            let decoded = decode_mxf8f6f4(idesc, cta, TcArch::Sm100)?;
            let (m, n) = shape(decoded.m, decoded.n)?;
            InstrDesc {
                m,
                n,
                a: Some(decoded.a_format.dtype()),
                b: Some(decoded.b_format.dtype()),
                d: Some(Dtype::F32),
                sparse: decoded.sparse,
                scale_type: Some(Dtype::UE8M0),
                ..common
            }
        }
        TcMmaKind::MxF4 | TcMmaKind::MxF4Nvf4 => {
            if ws {
                return Err(OpError::invalid("block-scaled MMA has no .ws form"));
            }
            if sparse && kind == TcMmaKind::MxF4 && cta == 1 {
                let decoded = decode_sparse_mxf4(idesc)?;
                let (m, n) = shape(decoded.m, decoded.n)?;
                return Ok(InstrDesc {
                    m,
                    n,
                    a: Some(Dtype::E2M1),
                    b: Some(Dtype::E2M1),
                    d: Some(Dtype::F32),
                    scale_type: Some(Dtype::UE8M0),
                    ..common
                });
            }
            let mut last = None;
            for spelling in mxf4_spellings(kind, idesc, None)? {
                match decode_mxf4_for_cta_group(
                    idesc,
                    spelling,
                    cta,
                    TcArch::Sm100,
                    false,
                ) {
                    Ok(decoded) => {
                        let (m, n) = shape(decoded.m, decoded.n)?;
                        return Ok(InstrDesc {
                            m,
                            n,
                            a: Some(Dtype::E2M1),
                            b: Some(Dtype::E2M1),
                            d: Some(Dtype::F32),
                            sparse: false,
                            scale_type: Some(scale_dtype(spelling)),
                            ..common
                        });
                    }
                    Err(error) => last = Some(OpError::from(error)),
                }
            }
            return Err(
                last.unwrap_or_else(|| OpError::invalid("mxf4 descriptor has no scale spelling"))
            );
        }
    })
}

pub(super) fn decode_instr_desc_for(
    idesc: u32,
    kind: TcMmaKind,
    cta_group: u8,
) -> OpResult<InstrDesc> {
    let cta = match cta_group {
        1 | 2 => usize::from(cta_group),
        other => {
            return Err(OpError::invalid(format!(
                "tcgen05 cta_group {other} is invalid"
            )))
        }
    };
    match decode_one(idesc, kind, cta, false) {
        Ok(value) => Ok(value),
        Err(first)
            if cta == 1
                && !matches!(
                    kind,
                    TcMmaKind::MxF8f6f4 | TcMmaKind::MxF4 | TcMmaKind::MxF4Nvf4
                ) =>
        {
            decode_one(idesc, kind, cta, true).map_err(|_| first)
        }
        Err(first) => Err(first),
    }
}

pub(super) fn collector_transition(
    state: u8,
    collector_a: CollectorOp,
    collector_b: CollectorOp,
    b_buffer: u8,
) -> OpResult<u8> {
    if b_buffer > 3 {
        return Err(OpError::invalid(format!(
            "tcgen05.mma collector B buffer b{b_buffer} is invalid"
        )));
    }
    let (mut fill, mut require, mut discard) = (0_u8, 0_u8, 0_u8);
    for (op, bit) in [(collector_a, 1_u8), (collector_b, 2_u8 << b_buffer)] {
        match op {
            CollectorOp::None => {}
            CollectorOp::Fill => fill |= bit,
            CollectorOp::Use => require |= bit,
            CollectorOp::LastUse => {
                require |= bit;
                discard |= bit;
            }
            CollectorOp::Discard => discard |= bit,
        }
    }
    if fill & (require | discard) != 0 {
        return Err(OpError::invalid("invalid TCGEN collector transition"));
    }
    if state & require != require {
        return Err(OpError::invalid(format!(
            "tcgen05.mma collector use/lastuse requires a valid previous fill (missing slots {:#x})",
            require & !state
        )));
    }
    Ok((state | fill) & !discard)
}

pub(super) fn tc_mma_ctas(
    payload: &crate::sync::completion::TcgenMmaPayload,
    options: &TcMmaOptions,
    smem: TcSmemRead<'_>,
    tmem_read: TcTmemRead<'_>,
    tmem_write: TcTmemWrite<'_>,
    io: Option<&super::TcMmaIo<'_>>,
) -> OpResult {
    let mut options = *options;
    options.ti16 |= payload.args.kind == TcMmaKind::Ti16;
    if payload.args.lut_b && options.lut_b.is_none() {
        return Err(OpError::unsupported(
            "tcgen05.mma .lut_b needs the lookup-table taddr in TcMmaOptions::lut_b",
        ));
    }
    if !payload.args.lut_b {
        options.lut_b = None;
    }
    mma::run(payload, &options, smem, tmem_read, tmem_write, io)
}

#[cfg(test)]
mod tests;
