//! Every family with engine-visible semantics (memory, synchronization,
//! async copies, tcgen05, warp collectives, control flow) has a dedicated
//! instruction; [`Instr::Ptx`] is only for pure-register ALU ops, and
//! effectful CUDA helpers are lowered to primitives. Checkers never decode
//! PTX strings.
//!
//! No guard predicate except on `Ptx` (whose semantics function needs PTX
//! preserve-dst semantics); everything else uses `If`.
//!
//! wgmma, multimem and fabric forms are not representable; lowering rejects
//! them.

use crate::arena::Space;
use crate::dtype::{Dtype, Ty};
use crate::site::{SiteId, SiteInfo};
use crate::sync::async_group::Domain;
use serde::{Deserialize, Serialize};
use std::fmt;

pub use numsim_types::{ReduxOp, TcShape, TmapField};

/// Serialization format version of [`Module`]/[`Program`]. Bump on any
/// change to the types in this module (or the `numsim_types` instruction
/// vocabulary it re-exports), together with `FORMAT_VERSION` in
/// `megaverify/check/interp/lowering/program_builder.py`, which produces it.
pub const FORMAT_VERSION: u32 = 6;

/// Used through `deserialize_with`, which stops serde from defaulting a
/// missing `Option` field to `None`: an omitted field is a decode error
/// instead of a silent default.
pub(crate) fn required<'de, D, T>(d: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(d)
}

mod decl;
mod display;
mod ids;
mod instr;
mod validate;
mod vocab;
#[cfg(test)]
mod tests;

pub use decl::*;
pub use ids::*;
pub use instr::*;
pub use validate::Ref;
pub use vocab::*;
