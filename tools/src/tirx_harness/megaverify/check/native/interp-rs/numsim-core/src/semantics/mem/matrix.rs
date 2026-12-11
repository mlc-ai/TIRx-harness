use super::super::{OpError, OpResult};
use crate::program::{MatrixFmt, MatrixShape};
use crate::value::WarpValue;
use numsim_oplib::layout::matrix as lib;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LdMatrixPlan {
    pub registers: usize,
    pub transpose: bool,
    pub source_bits: usize,
    pub signed: bool,
    pub providers: usize,
    /// Bytes each provider row contributes; row padding is never read.
    pub row_bytes: usize,
}

pub fn ldmatrix_plan(
    shape: MatrixShape,
    num: u8,
    trans: bool,
    fmt: MatrixFmt,
) -> OpResult<LdMatrixPlan> {
    if !matches!(num, 1 | 2 | 4) {
        return Err(OpError::invalid(format!(
            "ldmatrix .x{num} is not x1/x2/x4"
        )));
    }
    let num = usize::from(num);
    let (registers, source_bits, signed) = match (shape, fmt, trans) {
        (MatrixShape::M8N8, MatrixFmt::B16, _) => (num, 16, false),
        (MatrixShape::M16N16, MatrixFmt::B8, true) => (2 * num, 8, false),
        (MatrixShape::M8N16, MatrixFmt::S8S4, false) => (num, 4, true),
        (MatrixShape::M8N16, MatrixFmt::B6x16P32, false) => (num, 6, false),
        (MatrixShape::M8N16, MatrixFmt::B4x16P64, false) => (num, 4, false),
        (MatrixShape::M16N16, MatrixFmt::B6x16P32, true) => (2 * num, 6, false),
        (MatrixShape::M16N16, MatrixFmt::B4x16P64, true) => (2 * num, 4, false),
        (shape, fmt, trans) => {
            return Err(OpError::invalid(format!(
                "ldmatrix has no {shape:?}.{fmt:?} form with trans={trans}"
            )))
        }
    };
    if registers > 4 {
        return Err(OpError::invalid(format!(
            "ldmatrix {shape:?} .x{num} needs {registers} registers (max 4)"
        )));
    }
    Ok(LdMatrixPlan {
        registers,
        transpose: trans,
        source_bits,
        signed,
        providers: registers * 8,
        row_bytes: if source_bits == 16 {
            16
        } else {
            16 * source_bits / 8
        },
    })
}

/// `row_address(provider)` is the provider lane's row address (b8 formats
/// require 16-byte alignment); `read(provider, byte_delta, len)` returns
/// `len` bytes past that row pointer.
pub fn ldmatrix_fragments(
    plan: &LdMatrixPlan,
    row_address: impl Fn(usize) -> OpResult<u64>,
    mut read: impl FnMut(usize, usize, usize) -> OpResult<Vec<u8>>,
) -> OpResult<Vec<WarpValue<u32>>> {
    let read = |provider: usize, delta: usize, len: usize| -> OpResult<Vec<u8>> {
        read(provider, delta, len)
    };
    let mut fragments = if plan.source_bits == 16 {
        let zeros = [0_i64; 32];
        lib::ldmatrix_b16_fragments(
            &zeros,
            1,
            plan.registers,
            plan.transpose,
            read,
        )?
    } else {
        let row_base = |provider: usize| -> OpResult<usize> {
            let address = row_address(provider)?;
            usize::try_from(address)
                .map_err(|_| OpError::invalid("ldmatrix row address overflow"))
        };
        lib::ldmatrix_b8_fragments(
            plan.registers,
            plan.transpose,
            plan.source_bits,
            row_base,
            read,
        )?
    };
    if plan.signed {
        for fragment in &mut fragments {
            for word in fragment.iter_mut() {
                *word = u32::from_le_bytes(
                    word.to_le_bytes()
                        .map(|byte| ((byte as i8) << 4 >> 4) as u8),
                );
            }
        }
    }
    Ok(fragments)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StMatrixPlan {
    pub registers: usize,
    shape: lib::StmatrixShape,
    /// Lanes `0..providers` supply 16-byte-aligned row addresses.
    pub providers: usize,
}

pub fn stmatrix_plan(shape: MatrixShape, num: u8, trans: bool) -> OpResult<StMatrixPlan> {
    if !matches!(num, 1 | 2 | 4) {
        return Err(OpError::invalid(format!(
            "stmatrix .x{num} is not x1/x2/x4"
        )));
    }
    let shape = match (shape, trans) {
        (MatrixShape::M8N8, transpose) => lib::StmatrixShape::M8n8B16 { transpose },
        (MatrixShape::M16N8, true) => lib::StmatrixShape::M16n8B8Transposed,
        (shape, trans) => {
            return Err(OpError::invalid(format!(
                "stmatrix has no {shape:?} form with trans={trans}"
            )))
        }
    };
    let registers = usize::from(num);
    Ok(StMatrixPlan {
        registers,
        shape,
        providers: registers * 8,
    })
}

/// `(provider_lane, byte_delta, bytes)` past the provider's row pointer,
/// register-major, then source lane.
pub fn stmatrix_writes(
    plan: &StMatrixPlan,
    sources: &[WarpValue<u32>],
    row_address: impl Fn(usize) -> OpResult<u64>,
) -> OpResult<Vec<(usize, usize, lib::WriteBytes)>> {
    if sources.len() != plan.registers {
        return Err(OpError::invalid(format!(
            "stmatrix needs {} source registers, got {}",
            plan.registers,
            sources.len()
        )));
    }
    let row = |provider: usize| -> OpResult<usize> {
        let address = row_address(provider)?;
        usize::try_from(address)
            .map_err(|_| OpError::invalid("stmatrix row address overflow"))
    };
    let refs: Vec<&WarpValue<u32>> = sources.iter().collect();
    lib::stmatrix_writes(plan.shape, &refs, row)
}
