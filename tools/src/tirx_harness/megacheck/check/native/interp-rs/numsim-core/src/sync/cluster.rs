//! Membership is exit-aware: the barrier completes when every **non-exited**
//! thread of the cluster has arrived (PTX 9.4 §9.7.15.3), and barriers waiting
//! only on exited threads are released (§9.7.14.7).
//!
//! Release, relaxed and acquire change no barrier state. They select HB edges
//! in the checkers only, so the commands do not carry them.

use std::collections::BTreeSet;

use super::{LaneMask, Warp, FULL_MASK};

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct State {
    pub live: Vec<LaneMask>,
    pub gen: u64,
    pub arrived: BTreeSet<Warp>,
    pub last_arrival: std::collections::BTreeMap<Warp, u64>,
    pub last_waited: std::collections::BTreeMap<Warp, u64>,
}

impl State {
    pub fn new(participants: u32) -> Self {
        Self {
            live: vec![FULL_MASK; participants as usize],
            ..Self::default()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Cmd {
    Arrive {
        warp: Warp,
        mask: LaneMask,
        aligned: bool,
    },
    Wait {
        warp: Warp,
        mask: LaneMask,
        aligned: bool,
    },
    Exit { warp: Warp, lanes: LaneMask },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Outcome {
    /// The ISA is silent on `rearrival_without_wait`, so checkers report it
    /// as unmodeled.
    Arrived {
        gen: u64,
        completed: bool,
        rearrival_without_wait: bool,
    },
    Ready {
        gen: u64,
    },
    Blocked,
    Exited {
        completed: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Error {
    UnexpectedParticipant {
        warp: Warp,
    },
    PartialWarp {
        mask: LaneMask,
        live: LaneMask,
    },
    /// "Each thread must arrive at the barrier only once before the barrier
    /// completes."
    EarlyArrival {
        warp: Warp,
    },
    /// Waiting before one's own arrive waits on oneself: a guaranteed hang.
    WaitBeforeArrival {
        warp: Warp,
    },
    DuplicateWait {
        warp: Warp,
        gen: u64,
    },
}

pub fn step(state: &mut State, cmd: Cmd) -> Result<Outcome, Error> {
    match cmd {
        Cmd::Arrive { warp, mask, .. } => {
            participation(state, warp, mask)?;
            if state.arrived.contains(&warp) {
                return Err(Error::EarlyArrival { warp });
            }
            let gen = state.gen;
            let previous = state.last_arrival.insert(warp, gen);
            let rearrival_without_wait = previous.is_some() && state.last_waited.get(&warp) != previous.as_ref();
            state.arrived.insert(warp);
            let completed = roll_if_complete(state);
            Ok(Outcome::Arrived { gen, completed, rearrival_without_wait })
        }
        Cmd::Wait { warp, mask, .. } => {
            participation(state, warp, mask)?;
            let gen = *state.last_arrival.get(&warp).ok_or(Error::WaitBeforeArrival { warp })?;
            if matches!(state.last_waited.get(&warp), Some(&w) if w >= gen) {
                return Err(Error::DuplicateWait { warp, gen });
            }
            if gen >= state.gen {
                return Ok(Outcome::Blocked);
            }
            state.last_waited.insert(warp, gen);
            Ok(Outcome::Ready { gen })
        }
        Cmd::Exit { warp, lanes } => {
            if live_lanes(state, warp) == 0 {
                return Err(Error::UnexpectedParticipant { warp });
            }
            state.live[warp as usize] &= !lanes;
            Ok(Outcome::Exited { completed: roll_if_complete(state) })
        }
    }
}

/// Never an error: exit-aware membership completes every generation by
/// kernel exit.
pub fn quiescent(_s: &State) -> Result<(), Error> {
    Ok(())
}

/// PTX: "barrier.cluster instructions cause the executing thread to wait for
/// all non-exited threads from its warp", and only `.aligned` requires every
/// thread of the warp to execute the *same* instruction. So a non-aligned
/// partial warp waits for the rest of the warp to execute the same kind
/// (arrive or wait, any site), and the warp then arrives or waits once.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Gather {
    pub warp: Warp,
    pub pending: Option<Pending>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Pending {
    pub wait: bool,
    pub lanes: LaneMask,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum GatherCmd {
    Execute { wait: bool, mask: LaneMask, live: LaneMask, aligned: bool },
    Exit { live: LaneMask },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum GatherOutcome {
    Wait,
    Complete { mask: LaneMask },
    Idle,
}

pub fn gather(g: &mut Gather, cmd: GatherCmd) -> Result<GatherOutcome, Error> {
    match cmd {
        GatherCmd::Exit { live } => match g.pending {
            Some(p) => Err(Error::PartialWarp { mask: p.lanes, live }),
            None => Ok(GatherOutcome::Idle),
        },
        GatherCmd::Execute { wait, mask, live, aligned } => {
            let so_far = g.pending.map_or(0, |p| p.lanes);
            if mask == 0 || mask & !live != 0 {
                return Err(Error::PartialWarp { mask: mask | so_far, live });
            }
            if aligned {
                if g.pending.is_some() || mask != live {
                    return Err(Error::PartialWarp { mask: mask | so_far, live });
                }
                return Ok(GatherOutcome::Complete { mask: live });
            }
            if let Some(p) = g.pending {
                if p.wait != wait {
                    return Err(Error::PartialWarp { mask: p.lanes, live });
                }
                if p.lanes & mask != 0 {
                    return Err(Error::EarlyArrival { warp: g.warp });
                }
            }
            let lanes = so_far | mask;
            if lanes & !live != 0 {
                return Err(Error::PartialWarp { mask: lanes, live });
            }
            if lanes == live {
                g.pending = None;
                Ok(GatherOutcome::Complete { mask: live })
            } else {
                g.pending = Some(Pending { wait, lanes });
                Ok(GatherOutcome::Wait)
            }
        }
    }
}

fn live_lanes(s: &State, warp: Warp) -> LaneMask {
    s.live.get(warp as usize).copied().unwrap_or(0)
}

/// PTX §9.7.15.3: the instruction is executed by exactly the warp's
/// non-exited lanes.
fn participation(s: &State, warp: Warp, mask: LaneMask) -> Result<(), Error> {
    let live = live_lanes(s, warp);
    if live == 0 {
        return Err(Error::UnexpectedParticipant { warp });
    }
    if mask != live {
        return Err(Error::PartialWarp { mask, live });
    }
    Ok(())
}

fn complete(s: &State) -> bool {
    let members = s.live.iter().filter(|&&m| m != 0).count();
    let arrived_members = s.arrived.iter().filter(|&&w| live_lanes(s, w) != 0).count();
    !s.arrived.is_empty() && arrived_members == members
}

fn roll_if_complete(s: &mut State) -> bool {
    let done = complete(s);
    if done {
        s.gen += 1;
        s.arrived.clear();
    }
    done
}

use crate::report::FindingKind;

pub fn finding_kind(e: &Error) -> FindingKind {
    match e {
        Error::UnexpectedParticipant { .. } => FindingKind::RuntimeError,
        _ => FindingKind::BarrierMismatch,
    }
}
