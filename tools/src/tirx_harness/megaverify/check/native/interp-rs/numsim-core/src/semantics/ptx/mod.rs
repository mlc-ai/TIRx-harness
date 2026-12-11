//! `PtxIo.dsts` are the write operands in `OpKey` operand order (a
//! value-returning call's result first), `srcs` the read and read-write
//! operands. Multi-lane PTX operands (`{a, b}` of `mov.b64`, `f32x4` of
//! `cvt.rs`) arrive as one register per lane.

mod clc;
mod cvt;
mod func_call;
mod helpers;
mod hints;
mod io;
mod vector;
mod warp;

pub(super) mod alu;

pub(super) use io::{Mods, Operands, Slot};

use super::{OpError, OpResult, PtxFn, PtxIo};
use crate::dtype::Ty;
use crate::program::OpKey;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

pub(super) type Op = Box<super::PtxOp>;

pub(in crate::semantics) type DirectFn = fn(&mut PtxIo<'_>) -> OpResult;

pub(super) enum Resolved {
    Direct(DirectFn),
    Boxed(Op),
}

fn intern(identity: String, op: Op) -> OpResult<PtxFn> {
    static INDEX: OnceLock<Mutex<HashMap<String, &'static super::PtxOp>>> = OnceLock::new();
    let mut index = INDEX
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .map_err(|_| OpError::invalid("PTX intern table poisoned"))?;
    let op = *index.entry(identity).or_insert_with(|| Box::leak(op));
    Ok(PtxFn::from_static(op))
}

pub(super) fn resolve(key: &OpKey, dst_tys: &[Ty], src_tys: &[Ty]) -> OpResult<PtxFn> {
    let mods = Mods::parse(&key.mods);
    let ops = Operands::new(dst_tys, src_tys);
    let name = key.name.as_str();
    let resolved = if let Some(found) = vector::resolve(name, &mods, &ops)? {
        found
    } else if let Some(found) = hints::resolve(name, &mods, &ops)? {
        found
    } else if let Some(found) = clc::resolve(name, &mods, &ops)? {
        found
    } else if let Some(found) = func_call::resolve(name, &mods, &ops)? {
        found
    } else if let Some(found) = helpers::resolve(name, &mods, &ops)? {
        found
    } else if let Some(found) = cvt::resolve(name, &mods, &ops)? {
        found
    } else if let Some(found) = warp::resolve(name, &mods, &ops)? {
        found
    } else if let Some(found) = alu::resolve(name, &mods, &ops)? {
        found
    } else {
        return Err(OpError::unsupported(format!(
            "no semantics implementation for {} {:?}",
            key.name, key.mods
        )));
    };
    match resolved {
        Resolved::Direct(f) => Ok(PtxFn::new(f)),
        Resolved::Boxed(op) => intern(format!("{}|{:?}|{:?}|{:?}", key.name, key.mods, dst_tys, src_tys), op),
    }
}
