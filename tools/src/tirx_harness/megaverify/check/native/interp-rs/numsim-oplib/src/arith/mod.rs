//! Per-lane kernels: active-mask gating and error site/lane attribution are
//! the engine's job.

pub mod bits;
pub mod compare;
pub mod float;
pub mod half;
pub mod int;
pub mod mov;
pub mod sparse;
#[cfg(test)]
mod tests;

pub use bits::*;
pub use compare::*;
pub use float::*;
pub use half::*;
pub use int::*;
pub use mov::*;
pub use sparse::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoolOp {
    And,
    Or,
    Xor,
}

impl BoolOp {
    pub fn apply(self, value: bool, predicate: bool) -> bool {
        match self {
            Self::And => value && predicate,
            Self::Or => value || predicate,
            Self::Xor => value ^ predicate,
        }
    }
}
