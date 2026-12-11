//! Accumulation contract of every float MMA (`mma.sync`, `mma.sp`, tcgen05):
//! each output element is one binary32 FMA chain in increasing K whose initial
//! accumulator is `d_in * scale` (+0.0 without D), never a separately rounded
//! addend. An f16 D is that chain rounded once; `.f64` is the same chain in
//! binary64. SIMD only advances independent columns together; it never
//! reassociates a chain.

pub mod backend;
pub mod fragments;
pub mod sparse;
pub mod sync;

pub use backend::*;
pub use fragments::*;
pub use sparse::*;
pub use sync::*;
