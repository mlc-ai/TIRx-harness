//! Lifecycle rules follow PTX 9.4 §9.7.18.7.1. The column count may not
//! increase between any two allocations of a CTA, so the last count stays in
//! force across deallocs.
//!
//! A `cta_group::2` command has already been matched by the collective layer,
//! which requires one warp from each peer CTA and no particular warp index.

pub const TMEM_COLUMNS: u32 = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Allocation {
    pub base: u32,
    pub columns: u32,
    pub exclusive: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct CtaTmem {
    pub allocations: Vec<Allocation>,
    pub relinquished: bool,
    pub last_alloc_columns: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct State {
    pub capacity: u32,
    /// Largest `.exclusive` allocation: 512 on sm_100f/103/110, 576 on
    /// sm_107f (PTX Table 58).
    pub exclusive_max: u32,
    pub ctas: [CtaTmem; 2],
}

impl Default for State {
    fn default() -> Self {
        Self::new(TMEM_COLUMNS)
    }
}

impl State {
    pub fn new(exclusive_max: u32) -> Self {
        Self {
            capacity: TMEM_COLUMNS,
            exclusive_max,
            ctas: Default::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Who {
    One(u8),
    Pair,
}

impl Who {
    pub fn group(self) -> u8 {
        match self {
            Who::One(_) => 1,
            Who::Pair => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Cmd {
    Alloc {
        who: Who,
        columns: u32,
        exclusive: bool,
    },
    Dealloc {
        who: Who,
        taddr: u32,
        columns: u32,
        exclusive: bool,
    },
    Relinquish { who: Who },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Outcome {
    Allocated { base: u32 },
    Blocked,
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Error {
    InvalidCtaGroup,
    CtaGroupMismatch {
        established: u8,
        requested: u8,
    },
    InvalidColumns {
        columns: u32,
    },
    AllocAfterRelinquish,
    AllocationSizeIncrease {
        previous: u32,
        requested: u32,
    },
    DeallocationMismatch {
        taddr: u32,
        columns: u32,
    },
    LiveAllocationsAtExit {
        cta: u8,
    },
    /// PTX §9.7.18.7.1 on `.exclusive`: "This must be the only live
    /// allocation, until it is deallocated with a corresponding
    /// tcgen05.dealloc.exclusive operation".
    AllocWhileExclusive {
        cta: u8,
    },
}

pub fn valid_columns(s: &State, columns: u32, exclusive: bool) -> bool {
    let (max, shape_ok) = if exclusive {
        (s.exclusive_max, columns.is_multiple_of(32))
    } else {
        (s.capacity, columns.is_power_of_two())
    };
    columns >= 32 && columns <= max && shape_ok
}

pub fn step(state: &mut State, cmd: Cmd) -> Result<Outcome, Error> {
    match cmd {
        Cmd::Alloc { who, columns, exclusive } => {
            let ctas = participants(who)?;
            if !valid_columns(state, columns, exclusive) {
                return Err(Error::InvalidColumns { columns });
            }
            for &i in ctas {
                let cta = &state.ctas[i];
                if cta.relinquished {
                    return Err(Error::AllocAfterRelinquish);
                }
                if cta.allocations.iter().any(|a| a.exclusive) {
                    return Err(Error::AllocWhileExclusive { cta: i as u8 });
                }
                if let Some(previous) = cta.last_alloc_columns.filter(|&p| columns > p) {
                    return Err(Error::AllocationSizeIncrease { previous, requested: columns });
                }
            }
            // PTX §9.7.18.7.1: alloc blocks until the columns are free.
            let Some(base) = free_base(state, ctas, columns, exclusive) else {
                return Ok(Outcome::Blocked);
            };
            for &i in ctas {
                let cta = &mut state.ctas[i];
                let at = cta.allocations.partition_point(|a| a.base < base);
                cta.allocations.insert(at, Allocation { base, columns, exclusive });
                cta.last_alloc_columns = Some(columns);
            }
            Ok(Outcome::Allocated { base })
        }
        Cmd::Dealloc { who, taddr, columns, exclusive } => {
            let ctas = participants(who)?;
            let wanted = Allocation { base: taddr, columns, exclusive };
            let mut found = [0usize; 2];
            for (k, &i) in ctas.iter().enumerate() {
                found[k] = state.ctas[i]
                    .allocations
                    .iter()
                    .position(|a| *a == wanted)
                    .ok_or(Error::DeallocationMismatch { taddr, columns })?;
            }
            for (k, &i) in ctas.iter().enumerate() {
                state.ctas[i].allocations.remove(found[k]);
            }
            Ok(Outcome::Done)
        }
        Cmd::Relinquish { who } => {
            for &i in participants(who)? {
                state.ctas[i].relinquished = true;
            }
            Ok(Outcome::Done)
        }
    }
}

pub fn quiescent(s: &State) -> Result<(), Error> {
    match s.ctas.iter().position(|c| !c.allocations.is_empty()) {
        Some(i) => Err(Error::LiveAllocationsAtExit { cta: i as u8 }),
        None => Ok(()),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct KernelState {
    pub cta_group: Option<u8>,
}

pub fn use_cta_group(k: &mut KernelState, cta_group: u8) -> Result<(), Error> {
    if cta_group != 1 && cta_group != 2 {
        return Err(Error::InvalidCtaGroup);
    }
    if let Some(established) = k.cta_group.filter(|&g| g != cta_group) {
        return Err(Error::CtaGroupMismatch { established, requested: cta_group });
    }
    k.cta_group = Some(cta_group);
    Ok(())
}

/// Tokens are counted because the lifecycle model has no footprints.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct WorkState {
    pub uncommitted: u32,
    pub loads: u32,
    pub stores: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum WorkCmd {
    Issue,
    Load,
    Store,
    /// The arrive-on is `mbarrier::Cmd::{Issue, DeferredArrive { count: 1 }}`.
    Commit,
    /// `tcgen05.commit.sync_restrict::shared::read::mma::a`: the arrive-on
    /// fires when the shared-memory reads of operand A of every prior
    /// `tcgen05.mma` are done, not their completion (PTX §9.7.18.12.1). The
    /// MMAs stay uncommitted for a later unrestricted commit, so the token
    /// count is reported without draining it.
    CommitSharedA,
    WaitLd,
    WaitSt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum WorkOutcome {
    Queued,
    Drained { tokens: u32 },
}

pub fn work_step(s: &mut WorkState, cmd: WorkCmd) -> WorkOutcome {
    if cmd == WorkCmd::CommitSharedA {
        return WorkOutcome::Drained { tokens: s.uncommitted };
    }
    let counter = match cmd {
        WorkCmd::Issue | WorkCmd::Commit | WorkCmd::CommitSharedA => &mut s.uncommitted,
        WorkCmd::Load | WorkCmd::WaitLd => &mut s.loads,
        WorkCmd::Store | WorkCmd::WaitSt => &mut s.stores,
    };
    match cmd {
        WorkCmd::Issue | WorkCmd::Load | WorkCmd::Store => {
            *counter += 1;
            WorkOutcome::Queued
        }
        WorkCmd::Commit | WorkCmd::CommitSharedA | WorkCmd::WaitLd | WorkCmd::WaitSt => {
            WorkOutcome::Drained { tokens: std::mem::take(counter) }
        }
    }
}

fn participants(who: Who) -> Result<&'static [usize], Error> {
    match who {
        Who::One(0) => Ok(&[0]),
        Who::One(1) => Ok(&[1]),
        Who::Pair => Ok(&[0, 1]),
        Who::One(_) => Err(Error::InvalidCtaGroup),
    }
}

fn free_base(s: &State, ctas: &[usize], columns: u32, exclusive: bool) -> Option<u32> {
    let live = |i: usize| s.ctas[i].allocations.iter();
    if exclusive {
        return ctas.iter().all(|&i| live(i).next().is_none()).then_some(0);
    }
    if ctas.iter().any(|&i| live(i).any(|a| a.exclusive)) {
        return None;
    }
    let mut base = 0u32;
    while base + columns <= s.capacity {
        let conflict = ctas
            .iter()
            .flat_map(|&i| live(i))
            .filter(|a| base < a.base + a.columns && a.base < base + columns)
            .map(|a| a.base + a.columns)
            .max();
        match conflict {
            None => return Some(base),
            Some(end) => base = end.div_ceil(32) * 32,
        }
    }
    None
}

use crate::report::FindingKind;

pub fn finding_kind(_e: &Error) -> FindingKind {
    FindingKind::TmemMisuse
}
