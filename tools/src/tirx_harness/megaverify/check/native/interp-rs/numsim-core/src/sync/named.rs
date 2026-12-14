//! A barrier instruction makes each executing thread wait for all non-exited
//! threads of its warp, then marks the **warp's** arrival (PTX 9.4 §9.7.15.1).
//! The model therefore requires each contribution's lane mask to equal the
//! warp's non-exited lanes; the caller first gathers a non-aligned partial
//! warp (the lanes wait for the rest of the warp, which then arrives once).
//!
//! `.aligned` is a convergence promise, not barrier state: mixing aligned and
//! unaligned forms on one barrier is legal, and `Contribution::aligned` is
//! carried for observers only. Mixing `.red` with `sync`/`arrive` on one
//! active barrier is "unpredictable" and is rejected.
//!
//! PTX allows mixed forms only "using the same barrier name and thread count";
//! a generation whose contributions both omit and name the count is rejected:
//! B200 traps on it (illegal instruction) even when the named count equals the
//! CTA's threads.

use std::collections::BTreeMap;

use super::{LaneMask, Warp};

pub const NUM_IDS: u32 = 16;
pub const WARP_SIZE: u64 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub enum Flavor {
    Arrive,
    Sync,
    Red,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Contribution {
    pub warp: Warp,
    pub mask: LaneMask,
    pub live: LaneMask,
    /// `b`; the whole CTA when the instruction omits it.
    pub count: u64,
    /// The instruction omits `b`.
    pub implicit: bool,
    /// `bar.*` or `barrier.*.aligned`.
    pub aligned: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct State {
    pub expected: Option<u64>,
    pub gen: u64,
    pub complete: bool,
    pub arrived: u64,
    /// The generation's contributions omit `b`.
    pub implicit: bool,
    pub warps: BTreeMap<(Warp, Flavor), ()>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Cmd {
    Arrive(Contribution),
    Sync(Contribution),
    Red(Contribution),
    Resume {
        gen: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Outcome {
    Arrived { gen: u64, completed: bool },
    Registered { gen: u64 },
    Ready { gen: u64 },
    Blocked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Error {
    /// `b == 0` or `b` not a multiple of 32 (PTX §9.7.15.1).
    InvalidCount {
        count: u64,
    },
    PartialWarp {
        mask: LaneMask,
        live: LaneMask,
    },
    /// PTX: "using the same barrier name and thread count".
    ContractMismatch {
        expected: u64,
        observed: u64,
    },
    /// PTX: "using the same barrier name and thread count"; B200 traps.
    CountFormMixed {
        warp: Warp,
        implicit: bool,
    },
    /// PTX: "keep a warp from executing more barrier instructions than
    /// intended".
    Duplicate {
        warp: Warp,
    },
    RedMixed {
        warp: Warp,
    },
    ArrivalOverflow {
        expected: u64,
        arrived: u64,
    },
    ResumeFuture {
        gen: u64,
    },
    /// PTX would release a dangling `bar.arrive` at exit (§9.7.14.7), but it
    /// is rejected like every other synchronization leftover at exit.
    IncompleteAtExit {
        gen: u64,
        arrived: u64,
        expected: u64,
    },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Error::InvalidCount { count } => {
                write!(f, "named barrier thread count {count} must be a non-zero multiple of 32")
            }
            Error::PartialWarp { mask, live } => write!(
                f,
                "named barrier executed by lanes {mask:#010x} of a warp whose non-exited lanes are {live:#010x}: every non-exited lane must arrive"
            ),
            Error::ContractMismatch { expected, observed } => {
                write!(f, "named barrier generation expects {expected} threads, a warp arrived declaring {observed}")
            }
            Error::CountFormMixed { warp, implicit } => write!(
                f,
                "warp {warp} {} the thread count at a named barrier generation whose other warps {}: every warp of one generation names the count or every warp omits it (PTX: \"using the same barrier name and thread count\"; B200 traps on the mix)",
                if implicit { "omits" } else { "names" },
                if implicit { "name it" } else { "omit it" }
            ),
            Error::Duplicate { warp } => write!(f, "warp {warp} arrived twice at one named barrier generation"),
            Error::RedMixed { warp } => write!(f, "warp {warp} mixed bar.red with bar.sync/arrive on one active barrier"),
            Error::ArrivalOverflow { expected, arrived } => {
                write!(f, "named barrier received {arrived} thread arrivals, expected {expected}")
            }
            Error::ResumeFuture { gen } => write!(f, "named barrier resumed at generation {gen} it never reached"),
            Error::IncompleteAtExit { gen, arrived, expected } => {
                write!(f, "named barrier generation {gen} is incomplete: arrivals={arrived}/{expected}")
            }
        }
    }
}

pub fn step(state: &mut State, cmd: Cmd) -> Result<Outcome, Error> {
    let (c, flavor) = match cmd {
        Cmd::Resume { gen } => {
            return match state.expected {
                Some(_) if gen < state.gen || (gen == state.gen && state.complete) => Ok(Outcome::Ready { gen }),
                Some(_) if gen == state.gen => Ok(Outcome::Blocked),
                _ => Err(Error::ResumeFuture { gen }),
            };
        }
        Cmd::Arrive(c) => (c, Flavor::Arrive),
        Cmd::Sync(c) => (c, Flavor::Sync),
        Cmd::Red(c) => (c, Flavor::Red),
    };
    if c.count == 0 || c.count % WARP_SIZE != 0 {
        return Err(Error::InvalidCount { count: c.count });
    }
    if c.mask == 0 || c.mask != c.live {
        return Err(Error::PartialWarp { mask: c.mask, live: c.live });
    }
    let fresh = state.complete || state.expected.is_none();
    let expected = if fresh { c.count } else { state.expected.unwrap_or(c.count) };
    if expected != c.count {
        return Err(Error::ContractMismatch { expected, observed: c.count });
    }
    let (arrived_before, warps_empty) = if fresh { (0, true) } else { (state.arrived, state.warps.is_empty()) };
    if !warps_empty {
        if state.implicit != c.implicit {
            return Err(Error::CountFormMixed { warp: c.warp, implicit: c.implicit });
        }
        if state.warps.contains_key(&(c.warp, flavor)) {
            return Err(Error::Duplicate { warp: c.warp });
        }
        let red = flavor == Flavor::Red;
        if state.warps.keys().any(|&(_, f)| (f == Flavor::Red) != red) {
            return Err(Error::RedMixed { warp: c.warp });
        }
    }
    let arrived = arrived_before + WARP_SIZE;
    if arrived > expected {
        return Err(Error::ArrivalOverflow { expected, arrived });
    }
    if fresh {
        if state.complete {
            state.gen += 1;
        }
        state.expected = Some(expected);
        state.implicit = c.implicit;
        state.warps.clear();
    }
    state.arrived = arrived;
    state.warps.insert((c.warp, flavor), ());
    state.complete = arrived == expected;
    let (gen, completed) = (state.gen, state.complete);
    Ok(match (flavor, completed) {
        (Flavor::Arrive, _) => Outcome::Arrived { gen, completed },
        (_, true) => Outcome::Ready { gen },
        (_, false) => Outcome::Registered { gen },
    })
}

pub fn quiescent(s: &State) -> Result<(), Error> {
    match s.expected {
        Some(expected) if !s.complete => Err(Error::IncompleteAtExit { gen: s.gen, arrived: s.arrived, expected }),
        _ => Ok(()),
    }
}

use crate::report::FindingKind;

pub fn finding_kind(e: &Error) -> FindingKind {
    match e {
        Error::ResumeFuture { .. } => FindingKind::RuntimeError,
        _ => FindingKind::BarrierMismatch,
    }
}

