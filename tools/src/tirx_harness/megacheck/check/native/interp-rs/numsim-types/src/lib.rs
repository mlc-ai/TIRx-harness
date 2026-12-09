//! No dependencies beyond serde, so `numsim-core` and `numsim-oplib` can
//! both use these without a cycle.

pub mod dtype;
pub mod instr;
pub mod value;

pub use dtype::{Dtype, Ty, MAX_VALUE_BITS};
pub use instr::{ReduxOp, TcShape, TmapField};
pub use value::{splat, LaneMask, WarpMask, WarpValue, WARP_SIZE};
