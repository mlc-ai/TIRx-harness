//! The interpreter's behaviour does not depend on which observer
//! ([`observe`]) is attached.

#![allow(clippy::too_many_arguments)]

pub mod arena;
pub mod dtype;
pub mod effect;
pub mod effect_adapter;
pub mod effect_audit;
pub mod effect_replay;
pub mod interp;
pub mod numerics;
pub mod observe;
pub mod semantics;
pub mod program;
pub mod report;
pub mod sched;
pub mod site;
pub mod sync;
#[cfg(any(test, feature = "testutil"))]
pub mod testutil;
pub mod value;

pub use dtype::{Dtype, Ty};
pub use program::{Instr, Module, Program};
pub use value::{WarpMask, WarpValue, WARP_SIZE};
