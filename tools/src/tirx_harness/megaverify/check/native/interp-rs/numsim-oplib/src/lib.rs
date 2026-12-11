//! Every function here is pure: no engine state, no locks, no observer.

pub mod arith;
pub mod codec;
pub mod cvt;
pub mod fpenv;
pub mod layout;
pub mod mma;
pub mod scalar;
pub mod tcgen05;
pub mod tma;
pub mod types;
pub mod warp;
