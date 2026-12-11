//! Each command is already warpgroup-collective: the collective layer
//! rejects divergence and full-warp violations.
//!
//! The pool starts empty: only registers released by `dec` can satisfy
//! `inc`.

pub const CTA_REGISTER_POOL: u32 = 512;
pub const MIN_COUNT: u32 = 24;
pub const MAX_COUNT: u32 = 256;
pub const GRANULARITY: u32 = 8;
pub const WARPS_PER_GROUP: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Pending {
    pub target: u32,
    pub required: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct State {
    pub warps_per_cta: u32,
    pub current: Vec<u32>,
    pub pending: Vec<Option<Pending>>,
    pub needs_sync: Vec<bool>,
    pub available: u32,
    pub started: bool,
    pub configured: Option<u32>,
}

impl State {
    pub fn new(warps_per_cta: u32) -> Self {
        let groups = warps_per_cta.div_ceil(WARPS_PER_GROUP).max(1);
        let default = default_count(warps_per_cta);
        Self {
            warps_per_cta,
            current: vec![default; groups as usize],
            pending: vec![None; groups as usize],
            needs_sync: vec![false; groups as usize],
            ..Self::default()
        }
    }
}

pub fn default_count(warps_per_cta: u32) -> u32 {
    let groups = warps_per_cta.div_ceil(WARPS_PER_GROUP).max(1);
    CTA_REGISTER_POOL / groups / GRANULARITY * GRANULARITY
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Cmd {
    Configure { count: u32 },
    Set { wg: u32, inc: bool, count: u32 },
    /// A completed `.aligned bar.sync` with all four warps of `wg` on the
    /// same generation and full masks.
    WarpgroupSync { wg: u32 },
    Grant { wg: u32 },
    Poll { wg: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Outcome {
    Done,
    Applied { count: u32 },
    Pending { required: u32 },
    Ready,
    Blocked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Error {
    InvalidCount { count: u32 },
    ConfigureConflict,
    IncompleteWarpgroup { wg: u32 },
    MissingWarpgroupSync { wg: u32 },
    InvalidDirection { inc: bool, current: u32, count: u32 },
    WarpgroupPending { wg: u32 },
    GrantNotEnabled { wg: u32 },
    PendingAtExit { wg: u32 },
}

pub fn step(state: &mut State, cmd: Cmd) -> Result<Outcome, Error> {
    match cmd {
        Cmd::Configure { count } => {
            if !valid_count(count) || count > default_count(state.warps_per_cta) {
                return Err(Error::InvalidCount { count });
            }
            if state.started || state.configured.is_some_and(|c| c != count) {
                return Err(Error::ConfigureConflict);
            }
            state.configured = Some(count);
            state.current.fill(count);
            state.available = 0;
            Ok(Outcome::Done)
        }
        Cmd::Set { wg, inc, count } => {
            if !valid_count(count) {
                return Err(Error::InvalidCount { count });
            }
            let i = warpgroup(state, wg)?;
            if state.pending[i].is_some() {
                return Err(Error::WarpgroupPending { wg });
            }
            if state.needs_sync[i] {
                return Err(Error::MissingWarpgroupSync { wg });
            }
            let current = state.current[i];
            let legal = if inc { count >= current } else { count <= current };
            if !legal {
                return Err(Error::InvalidDirection { inc, current, count });
            }
            state.started = true;
            state.needs_sync[i] = true;
            if !inc {
                state.available += current - count;
                state.current[i] = count;
                return Ok(Outcome::Applied { count });
            }
            let required = count - current;
            if required > state.available {
                state.pending[i] = Some(Pending { target: count, required });
                return Ok(Outcome::Pending { required });
            }
            state.available -= required;
            state.current[i] = count;
            Ok(Outcome::Applied { count })
        }
        Cmd::WarpgroupSync { wg } => {
            // A PTX warpgroup is four contiguous warps whose first warp rank
            // is a multiple of 4. Trailing warps of a CTA whose warp count is
            // not a multiple of 4 form none, so `setmaxnreg` there is
            // `IncompleteWarpgroup` (UB, PTX 9.7.21.5), but an aligned
            // `bar.sync` among them is legal and owes no setmaxnreg sync.
            match warpgroup(state, wg) {
                Ok(i) => state.needs_sync[i] = false,
                Err(Error::IncompleteWarpgroup { .. }) => {}
                Err(e) => return Err(e),
            }
            Ok(Outcome::Done)
        }
        Cmd::Grant { wg } => {
            let i = warpgroup(state, wg)?;
            let p = state.pending[i].filter(|p| p.required <= state.available).ok_or(Error::GrantNotEnabled { wg })?;
            state.available -= p.required;
            state.current[i] = p.target;
            state.pending[i] = None;
            Ok(Outcome::Applied { count: p.target })
        }
        Cmd::Poll { wg } => {
            let i = warpgroup(state, wg)?;
            Ok(if state.pending[i].is_some() { Outcome::Blocked } else { Outcome::Ready })
        }
    }
}

pub fn quiescent(s: &State) -> Result<(), Error> {
    match s.pending.iter().position(Option::is_some) {
        Some(i) => Err(Error::PendingAtExit { wg: i as u32 }),
        None => Ok(()),
    }
}

fn valid_count(count: u32) -> bool {
    (MIN_COUNT..=MAX_COUNT).contains(&count) && count.is_multiple_of(GRANULARITY)
}

fn warpgroup(s: &State, wg: u32) -> Result<usize, Error> {
    let complete = wg.checked_add(1).and_then(|n| n.checked_mul(WARPS_PER_GROUP)).is_some_and(|end| end <= s.warps_per_cta);
    if complete {
        Ok(wg as usize)
    } else {
        Err(Error::IncompleteWarpgroup { wg })
    }
}

use crate::report::FindingKind;

pub fn finding_kind(e: &Error) -> FindingKind {
    match e {
        Error::PendingAtExit { .. } => FindingKind::Deadlock,
        Error::GrantNotEnabled { .. } => FindingKind::RuntimeError,
        _ => FindingKind::RegPoolMisuse,
    }
}
