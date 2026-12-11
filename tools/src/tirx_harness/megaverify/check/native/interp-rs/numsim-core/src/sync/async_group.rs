//! Async-groups are per thread (PTX 9.4 §9.7.10.28.1.1), so this state
//! lives per (warp, lane, domain), and a wait makes completions visible
//! only to the executing lane. The caller builds a warp-level wait from 32
//! instances.

use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Domain {
    #[default]
    CpAsync,
    Bulk,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub enum Milestone {
    Pending,
    ReadsDone,
    FullyDone,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Group {
    pub ordinal: u64,
    /// `false` for a batch cut by `cp.async.mbarrier.arrive`. Such a batch
    /// schedules its copies but does not close a PTX group.
    pub closes: bool,
    pub ops: u32,
    pub milestone: Milestone,
    pub arrivals: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct State {
    pub domain: Domain,
    pub open: u32,
    pub groups: VecDeque<Group>,
    pub next_ordinal: u64,
}

impl State {
    pub fn new(domain: Domain) -> Self {
        Self {
            domain,
            ..Self::default()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Cmd {
    Issue,
    Commit,
    /// The mbarrier half is `mbarrier::Cmd::{IncPending, Issue}`.
    ArriveOn,
    Complete {
        ordinal: u64,
        milestone: Milestone,
    },
    /// `cp.async.wait_all` lowers to `Commit` followed by `Wait { n: 0 }`.
    Wait {
        n: u64,
        read: bool,
    },
    Exit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Outcome {
    Done,
    Committed {
        ordinal: u64,
        empty: bool,
    },
    ArriveOn {
        group: Option<u64>,
    },
    Completed {
        arrivals: u32,
    },
    /// `ReadsDone` (`.read`) releases the sources for reuse and never makes
    /// destination writes visible (PTX 9.4 §9.7.10.28.6.2).
    Ready {
        retired: u32,
        acquired: Milestone,
    },
    Blocked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Error {
    InvalidForm,
    NotEnabled {
        ordinal: u64,
        milestone: Milestone,
    },
    /// Rejected like every other synchronization leftover at exit, although
    /// the ISA does not require the commit.
    UncommittedAtExit {
        open: u32,
    },
    /// Committed groups always complete once the completion queue drains, so
    /// this is an infrastructure fault.
    PendingAtExit {
        groups: u32,
        issues: u32,
    },
}

pub fn step(state: &mut State, cmd: Cmd) -> Result<Outcome, Error> {
    match cmd {
        Cmd::Issue => {
            state.open += 1;
            Ok(Outcome::Done)
        }
        Cmd::Commit => {
            let g = close(state, true, 0);
            Ok(Outcome::Committed { ordinal: g.ordinal, empty: g.ops == 0 })
        }
        Cmd::ArriveOn => {
            if state.domain != Domain::CpAsync {
                return Err(Error::InvalidForm);
            }
            if state.open != 0 {
                let g = close(state, false, 1);
                return Ok(Outcome::ArriveOn { group: Some(g.ordinal) });
            }
            // FIFO completion: the newest unfinished group completes last.
            let newest = state.groups.iter_mut().rev().find(|g| g.milestone != Milestone::FullyDone);
            Ok(Outcome::ArriveOn {
                group: newest.map(|g| {
                    g.arrivals += 1;
                    g.ordinal
                }),
            })
        }
        Cmd::Complete { ordinal, milestone } => {
            let Some(i) = enabled_index(state, milestone).filter(|&i| state.groups[i].ordinal == ordinal) else {
                return Err(Error::NotEnabled { ordinal, milestone });
            };
            let g = &mut state.groups[i];
            g.milestone = milestone;
            let arrivals = if milestone == Milestone::FullyDone { std::mem::take(&mut g.arrivals) } else { 0 };
            Ok(Outcome::Completed { arrivals })
        }
        Cmd::Wait { n, read } => {
            if read && state.domain == Domain::CpAsync {
                return Err(Error::InvalidForm);
            }
            let acquired = if read { Milestone::ReadsDone } else { Milestone::FullyDone };
            let prefix = wait_prefix_len(state, n);
            if state.groups.range(..prefix).any(|g| g.milestone < acquired) {
                return Ok(Outcome::Blocked);
            }
            let retired = if read {
                let mut kept = VecDeque::with_capacity(state.groups.len());
                let mut retired = 0u32;
                for (i, g) in std::mem::take(&mut state.groups).into_iter().enumerate() {
                    if i < prefix && g.ops == 0 {
                        retired += 1;
                    } else {
                        kept.push_back(g);
                    }
                }
                state.groups = kept;
                retired
            } else {
                state.groups.drain(..prefix);
                prefix as u32
            };
            Ok(Outcome::Ready { retired, acquired })
        }
        Cmd::Exit => {
            if state.domain == Domain::Bulk && state.open != 0 {
                close(state, true, 0);
            }
            Ok(Outcome::Done)
        }
    }
}

pub fn wait_prefix_len(s: &State, n: u64) -> usize {
    let mut remaining = n;
    for (i, g) in s.groups.iter().enumerate().rev() {
        if !g.closes {
            continue;
        }
        if remaining == 0 {
            return i + 1;
        }
        remaining -= 1;
    }
    0
}

pub fn quiescent(s: &State) -> Result<(), Error> {
    if s.open != 0 {
        return Err(Error::UncommittedAtExit { open: s.open });
    }
    let pending = s.groups.iter().filter(|g| g.milestone != Milestone::FullyDone);
    let (groups, issues) = pending.fold((0, 0), |(n, ops), g| (n + 1, ops + g.ops));
    if groups != 0 {
        return Err(Error::PendingAtExit { groups, issues });
    }
    Ok(())
}

fn close(s: &mut State, closes: bool, arrivals: u32) -> Group {
    let ops = std::mem::take(&mut s.open);
    let milestone = if ops == 0 { Milestone::FullyDone } else { Milestone::Pending };
    let g = Group { ordinal: s.next_ordinal, closes, ops, milestone, arrivals };
    s.next_ordinal += 1;
    s.groups.push_back(g);
    g
}

fn enabled_index(s: &State, milestone: Milestone) -> Option<usize> {
    match milestone {
        Milestone::ReadsDone => s.groups.iter().position(|g| g.milestone == Milestone::Pending),
        Milestone::FullyDone => s
            .groups
            .iter()
            .position(|g| g.milestone != Milestone::FullyDone)
            .filter(|&i| s.groups[i].milestone == Milestone::ReadsDone),
        Milestone::Pending => None,
    }
}

pub fn milestone_enabled(s: &State, ordinal: u64, milestone: Milestone) -> bool {
    enabled_index(s, milestone).is_some_and(|i| s.groups[i].ordinal == ordinal)
}

use crate::report::FindingKind;

pub fn finding_kind(e: &Error) -> FindingKind {
    match e {
        Error::InvalidForm => FindingKind::AsyncGroupMisuse,
        Error::UncommittedAtExit { .. } => FindingKind::UnwaitedAsync,
        Error::NotEnabled { .. } | Error::PendingAtExit { .. } => FindingKind::RuntimeError,
    }
}
