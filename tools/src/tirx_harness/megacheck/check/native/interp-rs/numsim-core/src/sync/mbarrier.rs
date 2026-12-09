//! The caller aggregates arrival counts per instruction and target, and
//! validates operands: lane-uniformity, address space, and the rule that a
//! lane-varying instruction resolves to distinct targets.
//!
//! The hardware parity of generation `gen` is `gen & 1`. After `init` the
//! barrier behaves as if a phase of parity 1 has just completed, so a
//! parity-1 wait succeeds vacuously.

use std::collections::BTreeMap;

/// `mbarrier.init` count limit (PTX: 2^20 - 1).
pub const MAX_COUNT: u64 = (1 << 20) - 1;
/// PTX limit under `mbarrier.init.layout::v1`.
pub const MAX_COUNT_V1: u64 = (1 << 9) - 1;
/// The tx-count is signed and its state range is `-(2^20-1) ..= 2^20-1`
/// (PTX 9.4 §9.7.15.16.3, Table 43). The range is checked on the barrier
/// state, never on the 32-bit `txCount` operand.
pub const MAX_TX: u64 = (1 << 20) - 1;

pub const fn arrival_limit(layout_v1: bool) -> u64 {
    if layout_v1 {
        MAX_COUNT_V1
    } else {
        MAX_COUNT
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct State {
    pub live: bool,
    pub layout_v1: bool,
    pub expected: u64,
    pub gen: u64,
    pub complete: bool,
    pub consumed: bool,
    pub last_completed: Option<u64>,
    pub arrived: u64,
    /// Phase-only extra arrivals: `cp.async.mbarrier.arrive` without `.noinc`,
    /// and the current-phase share of `arrive_drop`.
    pub extra: u64,
    pub tx_expected: u64,
    pub tx_completed: u64,
    pub buffered_next: u64,
    pub outstanding: BTreeMap<u64, u32>,
    pub armed: bool,
}

impl State {
    pub const fn required(&self) -> u64 {
        self.expected.saturating_add(self.extra)
    }

    pub fn completed_parity(&self) -> u64 {
        self.last_completed.map_or(1, |g| g & 1)
    }

    fn outstanding_total(&self) -> u64 {
        self.outstanding.values().map(|&n| u64::from(n)).sum()
    }

    fn active(&self) -> bool {
        self.armed
            || !self.outstanding.is_empty()
            || self.buffered_next != 0
            || (!self.complete
                && (self.arrived != 0
                    || self.extra != 0
                    || self.tx_expected != 0
                    || self.tx_completed != 0))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Op {
    Arrive,
    ExpectTx,
    IncPending,
    DeferredArrive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Cmd {
    Init { count: u64, layout_v1: bool },
    Inval,
    Arrive {
        count: u64,
        tx: Option<u64>,
        drop: bool,
        no_complete: bool,
    },
    ExpectTx { bytes: u64 },
    IncPending { count: u64 },
    Issue,
    CompleteTx { gen: u64, bytes: u64 },
    DeferredArrive { gen: u64, count: u64 },
    /// `try_wait` is modeled as its zero-suspension execution.
    TestParity { parity: u64 },
    WaitParity { parity: u64 },
    TestState { gen: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Outcome {
    Done,
    Arrived {
        gen: u64,
        pending_before: u64,
        completed: bool,
    },
    Updated {
        gen: u64,
    },
    Issued {
        gen: u64,
    },
    Landed {
        completed: Option<u64>,
    },
    Ready {
        gen: Option<u64>,
    },
    NotReady,
    Blocked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Error {
    Uninitialized,
    InvalidCount {
        count: u64,
        limit: u64,
    },
    InvalidPhase {
        parity: u64,
    },
    InvalidStateToken {
        gen: u64,
        current: u64,
    },
    ReinitActive,
    ReinitWithoutInval,
    ReinitBeforeConsumption {
        gen: u64,
    },
    InvalWithOutstanding,
    ArrivalOverflow {
        required: u64,
        arrived: u64,
    },
    DropUnderflow {
        expected: u64,
        count: u64,
    },
    NoCompleteWouldComplete {
        count: u64,
        pending: u64,
    },
    TxCountOutOfRange {
        tx_count: i64,
    },
    TxOverDelivery {
        expected: u64,
        completed: u64,
    },
    PendingOverflow {
        required: u64,
    },
    ReuseBeforeConsumption {
        op: Op,
        gen: u64,
    },
    UnknownToken {
        gen: u64,
    },
    StaleCompletion {
        gen: u64,
        current: u64,
    },
    CompletionAfterComplete {
        gen: u64,
    },
    FutureNotBufferable {
        gen: u64,
        current: u64,
    },
    IncompleteAtExit {
        gen: u64,
        arrived: u64,
        required: u64,
        tx_completed: u64,
        tx_expected: u64,
        buffered: u64,
        outstanding: u32,
    },
    TxUnderDelivered {
        gen: u64,
        expected: u64,
        completed: u64,
    },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Error::Uninitialized => f.write_str("mbarrier was used before mbarrier.init"),
            Error::InvalidCount { count, limit } => write!(f, "mbarrier requires an arrival count in 1..={limit}, got {count}"),
            Error::InvalidPhase { parity } => write!(f, "mbarrier phase must be 0 or 1, got {parity}"),
            Error::InvalidStateToken { gen, current } => write!(
                f,
                "mbarrier state token names generation {gen}, but the current generation is {current}; a token may name only the current or immediately preceding generation"
            ),
            Error::ReinitActive => f.write_str("mbarrier was reinitialized while active"),
            Error::ReinitWithoutInval => f.write_str("mbarrier was reinitialized without mbarrier.inval"),
            Error::ReinitBeforeConsumption { gen } => write!(f, "mbarrier generation {gen} was reinitialized before it was consumed"),
            Error::InvalWithOutstanding => f.write_str("mbarrier.inval with outstanding arrivals or transactions"),
            Error::ArrivalOverflow { required, arrived } => {
                write!(f, "mbarrier phase received {arrived} lane arrivals, expected {required}")
            }
            Error::DropUnderflow { expected, count } => {
                write!(f, "mbarrier.arrive_drop of {count} exceeds the expected arrival count {expected}")
            }
            Error::NoCompleteWouldComplete { count, pending } => write!(
                f,
                "mbarrier.arrive.noComplete of {count} would complete the phase ({pending} arrivals pending)"
            ),
            Error::TxCountOutOfRange { tx_count } => write!(f, "mbarrier tx-count {tx_count} is out of range"),
            Error::TxOverDelivery { expected, completed } => {
                write!(f, "mbarrier phase completed {completed} transactions, expected {expected}")
            }
            Error::PendingOverflow { required } => write!(f, "mbarrier pending count overflows {required}"),
            Error::ReuseBeforeConsumption { op, gen } => {
                write!(f, "mbarrier {op:?} reuses generation {gen} before it was consumed")
            }
            Error::UnknownToken { gen } => write!(f, "mbarrier completion names unknown generation {gen}"),
            Error::StaleCompletion { gen, current } => {
                write!(f, "mbarrier completion for generation {gen} arrived at generation {current}")
            }
            Error::CompletionAfterComplete { gen } => write!(f, "mbarrier completion after generation {gen} completed"),
            Error::FutureNotBufferable { gen, current } => {
                write!(f, "mbarrier completion for future generation {gen} cannot be buffered at generation {current}")
            }
            Error::IncompleteAtExit { gen, arrived, required, tx_completed, tx_expected, buffered, outstanding } => write!(
                f,
                "mbarrier generation {gen} is incomplete: arrivals={arrived}/{required}, transactions={tx_completed}/{tx_expected}, buffered_transactions={buffered}, completions in flight={outstanding}"
            ),
            Error::TxUnderDelivered { gen, expected, completed } => {
                write!(f, "mbarrier phase {gen} completed {completed} transactions, expected {expected}")
            }
        }
    }
}

pub fn step(state: &mut State, cmd: Cmd) -> Result<Outcome, Error> {
    // Every command validates against `&State` and builds a small plan; only
    // a fully validated plan mutates, so `Err` needs no per-step clone.
    match cmd {
        Cmd::Init { count, layout_v1 } => {
            let limit = arrival_limit(layout_v1);
            if count == 0 || count > limit {
                return Err(Error::InvalidCount { count, limit });
            }
            if state.live {
                // PTX §9.7.15.16.12: init on a valid object is UB; report
                // the most specific diagnosis.
                return Err(if state.complete && !state.consumed {
                    Error::ReinitBeforeConsumption { gen: state.gen }
                } else if state.active() {
                    Error::ReinitActive
                } else {
                    Error::ReinitWithoutInval
                });
            }
            *state = State { live: true, layout_v1, expected: count, ..State::default() };
            Ok(Outcome::Done)
        }
        _ if !state.live => Err(Error::Uninitialized),
        Cmd::Inval => {
            if state.armed || !state.outstanding.is_empty() {
                return Err(Error::InvalWithOutstanding);
            }
            *state = State::default();
            Ok(Outcome::Done)
        }
        Cmd::Arrive { count, tx, drop, no_complete } => {
            if count == 0 {
                return Ok(Outcome::Arrived { gen: state.gen, pending_before: 0, completed: false });
            }
            if no_complete {
                // Pending before roll-over and drop.
                let pending = if state.complete { state.expected } else { state.required() - state.arrived };
                if count >= pending {
                    return Err(Error::NoCompleteWouldComplete { count, pending });
                }
            }
            let mut p = Phase::of(state, Op::Arrive)?;
            let mut expected = state.expected;
            if drop {
                if count >= expected {
                    return Err(Error::DropUnderflow { expected, count });
                }
                expected -= count;
                p.extra += count;
            }
            let pending_before = expected.saturating_add(p.extra) - p.arrived;
            p.arrive(expected, count, tx.unwrap_or(0))?;
            let gen = p.gen;
            p.commit(state);
            state.expected = expected;
            let completed = complete_if_ready(state);
            Ok(Outcome::Arrived { gen, pending_before, completed })
        }
        Cmd::ExpectTx { bytes } => {
            let mut p = Phase::of(state, Op::ExpectTx)?;
            p.tx_expected = p.tx_expected.saturating_add(bytes);
            range_check(p.tx_expected, p.tx_completed)?;
            let gen = p.gen;
            p.commit(state);
            Ok(Outcome::Updated { gen })
        }
        Cmd::IncPending { count } => {
            if count == 0 {
                return Ok(Outcome::Updated { gen: state.gen });
            }
            let mut p = Phase::of(state, Op::IncPending)?;
            let required = state.expected.saturating_add(p.extra).saturating_add(count);
            if required > arrival_limit(state.layout_v1) {
                return Err(Error::PendingOverflow { required });
            }
            p.extra += count;
            let gen = p.gen;
            p.commit(state);
            Ok(Outcome::Updated { gen })
        }
        Cmd::Issue => {
            let gen = state.gen + u64::from(state.complete);
            *state.outstanding.entry(gen).or_default() += 1;
            Ok(Outcome::Issued { gen })
        }
        Cmd::CompleteTx { gen, bytes } => {
            if !state.outstanding.contains_key(&gen) {
                return Err(Error::UnknownToken { gen });
            }
            if bytes == 0 {
                take_token(state, gen);
                return Ok(Outcome::Landed { completed: None });
            }
            if landing_target(state, gen)? {
                let buffered = state.buffered_next.saturating_add(bytes);
                if buffered > MAX_TX {
                    return Err(Error::TxCountOutOfRange { tx_count: -(buffered.min(i64::MAX as u64) as i64) });
                }
                take_token(state, gen);
                state.buffered_next = buffered;
                return Ok(Outcome::Landed { completed: None });
            }
            let completed_tx = state.tx_completed.saturating_add(bytes);
            if state.arrived == state.required() && completed_tx > state.tx_expected {
                return Err(Error::TxOverDelivery { expected: state.tx_expected, completed: completed_tx });
            }
            range_check(state.tx_expected, completed_tx)?;
            take_token(state, gen);
            state.tx_completed = completed_tx;
            let completed = complete_if_ready(state).then_some(state.gen);
            Ok(Outcome::Landed { completed })
        }
        Cmd::DeferredArrive { gen, count } => {
            if count == 0 {
                return Err(Error::InvalidCount { count, limit: arrival_limit(state.layout_v1) });
            }
            if !state.outstanding.contains_key(&gen) {
                return Err(Error::UnknownToken { gen });
            }
            landing_target(state, gen)?;
            let mut p = Phase::of(state, Op::DeferredArrive)?;
            p.arrive(state.expected, count, 0)?;
            take_token(state, gen);
            p.commit(state);
            let completed = complete_if_ready(state).then_some(state.gen);
            Ok(Outcome::Landed { completed })
        }
        Cmd::TestParity { parity } => parity_query(state, parity, false),
        Cmd::WaitParity { parity } => parity_query(state, parity, true),
        Cmd::TestState { gen } => {
            let preceding = gen.checked_add(1) == Some(state.gen);
            if gen != state.gen && !preceding {
                return Err(Error::InvalidStateToken { gen, current: state.gen });
            }
            if gen == state.gen && !state.complete {
                return Ok(Outcome::NotReady);
            }
            if gen == state.gen {
                state.consumed = true;
            }
            Ok(Outcome::Ready { gen: Some(gen) })
        }
    }
}

/// An open phase with unresolved transactions is still quiescent as a
/// terminal reservation: every arrival is in but bytes are missing, or an
/// `expect_tx` with no arrival and no byte delivered.
pub fn quiescent(s: &State) -> Result<(), Error> {
    if !s.live {
        return Ok(());
    }
    let outstanding = s.outstanding_total();
    let resolved = s.tx_completed == s.tx_expected;
    let reservation = s.arrived >= s.required() || (s.arrived == 0 && s.tx_completed == 0);
    if outstanding == 0 && s.buffered_next == 0 && (resolved || reservation) {
        return Ok(());
    }
    Err(Error::IncompleteAtExit {
        gen: s.gen,
        arrived: s.arrived,
        required: s.required(),
        tx_completed: s.tx_completed,
        tx_expected: s.tx_expected,
        buffered: s.buffered_next,
        outstanding: outstanding.min(u32::MAX as u64) as u32,
    })
}

/// The caller must have proven that no warp, completion, landing or delivery
/// can make progress.
pub fn stuck(s: &State) -> Option<Error> {
    let in_flight = s.outstanding.values().any(|&n| n != 0) || s.buffered_next != 0;
    if !s.live || s.complete || in_flight {
        return None;
    }
    if s.arrived >= s.required() && s.tx_completed < s.tx_expected {
        return Some(Error::TxUnderDelivered { gen: s.gen, expected: s.tx_expected, completed: s.tx_completed });
    }
    None
}

struct Phase {
    gen: u64,
    rolled: bool,
    arrived: u64,
    extra: u64,
    tx_expected: u64,
    tx_completed: u64,
}

impl Phase {
    /// PTX §9.7.15.16.5.1: rolling over a completed phase needs a successful
    /// wait on it for arrive-on operations; `expect_tx` may roll over an
    /// unconsumed phase.
    fn of(s: &State, op: Op) -> Result<Phase, Error> {
        if !s.complete {
            return Ok(Phase {
                gen: s.gen,
                rolled: false,
                arrived: s.arrived,
                extra: s.extra,
                tx_expected: s.tx_expected,
                tx_completed: s.tx_completed,
            });
        }
        if !s.consumed && op != Op::ExpectTx {
            return Err(Error::ReuseBeforeConsumption { op, gen: s.gen });
        }
        Ok(Phase { gen: s.gen + 1, rolled: true, arrived: 0, extra: 0, tx_expected: 0, tx_completed: s.buffered_next })
    }

    fn arrive(&mut self, expected: u64, count: u64, tx: u64) -> Result<(), Error> {
        let required = expected.saturating_add(self.extra);
        let arrived = self.arrived.saturating_add(count);
        if arrived > required {
            return Err(Error::ArrivalOverflow { required, arrived });
        }
        let tx_expected = self.tx_expected.saturating_add(tx);
        if arrived == required && self.tx_completed > tx_expected {
            return Err(Error::TxOverDelivery { expected: tx_expected, completed: self.tx_completed });
        }
        range_check(tx_expected, self.tx_completed)?;
        self.arrived = arrived;
        self.tx_expected = tx_expected;
        Ok(())
    }

    fn commit(self, s: &mut State) {
        if self.rolled {
            s.gen = self.gen;
            s.complete = false;
            s.consumed = false;
            s.buffered_next = 0;
        }
        s.arrived = self.arrived;
        s.extra = self.extra;
        s.tx_expected = self.tx_expected;
        s.tx_completed = self.tx_completed;
    }
}

fn range_check(tx_expected: u64, tx_completed: u64) -> Result<(), Error> {
    let tx = tx_expected as i128 - tx_completed as i128;
    if tx.unsigned_abs() > MAX_TX as u128 {
        return Err(Error::TxCountOutOfRange { tx_count: tx.clamp(i64::MIN as i128, i64::MAX as i128) as i64 });
    }
    Ok(())
}

fn complete_if_ready(s: &mut State) -> bool {
    let ready = !s.complete && s.arrived == s.required() && s.tx_completed == s.tx_expected;
    if ready {
        s.complete = true;
        s.last_completed = Some(s.gen);
        s.consumed = s.armed;
        s.armed = false;
    }
    ready
}

fn landing_target(s: &State, gen: u64) -> Result<bool, Error> {
    if gen < s.gen {
        Err(Error::StaleCompletion { gen, current: s.gen })
    } else if gen == s.gen && s.complete {
        Err(Error::CompletionAfterComplete { gen })
    } else if gen == s.gen {
        Ok(false)
    } else if s.complete && gen == s.gen + 1 {
        Ok(true)
    } else {
        Err(Error::FutureNotBufferable { gen, current: s.gen })
    }
}

fn take_token(s: &mut State, gen: u64) {
    if let Some(n) = s.outstanding.get_mut(&gen) {
        *n -= 1;
        if *n == 0 {
            s.outstanding.remove(&gen);
        }
    }
}

fn parity_query(s: &mut State, parity: u64, blocking: bool) -> Result<Outcome, Error> {
    if parity > 1 {
        return Err(Error::InvalidPhase { parity });
    }
    if parity != s.completed_parity() {
        if !blocking {
            return Ok(Outcome::NotReady);
        }
        s.armed = true;
        return Ok(Outcome::Blocked);
    }
    if s.complete && s.last_completed == Some(s.gen) {
        s.consumed = true;
    }
    Ok(Outcome::Ready { gen: s.last_completed })
}

use crate::report::FindingKind;

pub fn finding_kind(e: &Error) -> FindingKind {
    match e {
        // A landing the scheduler should never produce: infrastructure.
        Error::UnknownToken { .. } | Error::FutureNotBufferable { .. } => FindingKind::RuntimeError,
        Error::IncompleteAtExit { .. } => FindingKind::UnwaitedAsync,
        Error::TxUnderDelivered { .. } => FindingKind::Deadlock,
        _ => FindingKind::MbarrierMisuse,
    }
}
