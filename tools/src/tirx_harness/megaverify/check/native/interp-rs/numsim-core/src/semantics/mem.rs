//! Full-warp/issue-lane checks, TMEM allocation/lifecycle validation, byte
//! validity, memory resolution and footprint emission stay with the caller.

mod matrix;
mod tcgen;

pub use matrix::{
    ldmatrix_fragments, ldmatrix_plan, stmatrix_plan, stmatrix_writes, LdMatrixPlan, StMatrixPlan,
};
pub use tcgen::{
    tcgen_cp_decode, tcgen_cp_plan, tcgen_ld_reduce, tcgen_ld_spcompress, tcgen_ldst_map, tcgen_ldst_registers,
    TcgenCpPlan, TcgenCpWord, TcgenLdRed, TcgenLdstMap,
    TcgenCellRun, TcgenLdstPiece,
};

#[cfg(test)]
mod tests;
