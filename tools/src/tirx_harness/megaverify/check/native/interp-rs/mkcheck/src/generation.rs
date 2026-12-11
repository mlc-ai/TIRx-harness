//! Barrier generation order (impl-contracts M-gen).
//!
//! A hardware barrier counts arrivals; it does not check who arrives. One
//! simulated schedule shows which arrivals formed each generation, but the
//! program fixes that grouping only if every contribution to generation g+1
//! happens after generation g is over:
//!
//! - mbarrier: some wait that consumed generation g happens before every
//!   arrival, expect-tx and asynchronous completion of generation g+1, and a
//!   wait acquires the generation it consumes in every schedule (a parity
//!   wait also passes while the preceding generation is pending); and every
//!   wait that consumed generation g happens before some contribution to
//!   generation g+1, and every standalone expect-tx of a generation before
//!   some arrival of it, so g+1 cannot close before the wait returns;
//! - named barrier: every contribution to generation g happens before every
//!   contribution to generation g+1.
//!
//! The clocks record synchronization events only; they never order or
//! authorize memory accesses. The first half of a clock records what a warp
//! observed: a wait that saw a generation complete saw every arrival of it,
//! whatever the scopes. The second records synchronization that orders other
//! operations (M-life): a thread's arrival synchronizes with a wait in another
//! CTA only when both are at cluster scope or wider (PTX morally strong pairs).

use std::collections::BTreeMap;

use crate::{
    AsyncTokenId, ClusterBarrierId, NamedBarrierId, PhysicalBarrierId, PhysicalCompletionActionId,
};

/// Older generations were checked while current.
const WINDOW: u64 = 8;

/// Three components per slot: what the slot observed, what orders its later operations, and the program position
/// of the slot's latest ordered asynchronous completion (a `tcgen05.commit` of its commit lane) a wait observed.
/// The third travels with the first.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Clock(Vec<u64>);

impl Clock {
    fn half(&self) -> usize {
        self.0.len() / 3
    }

    fn happens_before(&self, other: &Self) -> bool {
        let w = self.half();
        self.0[..w].iter().zip(&other.0[..w]).all(|(mine, theirs)| mine <= theirs)
    }

    fn ordered_before(&self, other: &Self) -> bool {
        let w = self.half();
        self.0[w..2 * w].iter().zip(&other.0[w..2 * w]).all(|(mine, theirs)| mine <= theirs)
    }

    fn merge(&mut self, other: &Self) {
        for (mine, theirs) in self.0.iter_mut().zip(&other.0) {
            *mine = (*mine).max(*theirs);
        }
    }

    fn merge_observed(&mut self, other: &Self) {
        let w = self.half();
        for (mine, theirs) in self.0[..w].iter_mut().zip(&other.0[..w]) {
            *mine = (*mine).max(*theirs);
        }
        for (mine, theirs) in self.0[2 * w..].iter_mut().zip(&other.0[2 * w..]) {
            *mine = (*mine).max(*theirs);
        }
    }

    fn merge_ordered(&mut self, other: &Self) {
        let w = self.half();
        for (mine, theirs) in self.0[w..2 * w].iter_mut().zip(&other.0[w..2 * w]) {
            *mine = (*mine).max(*theirs);
        }
    }
}

#[derive(Debug, Default)]
struct MbarrierGeneration {
    release: BTreeMap<u64, Clock>,
    consumed: Vec<Clock>,
    /// Its asynchronous completions: (issuing slot, the issue's position in that slot's program order, whether it
    /// is an ordered completion: a `tcgen05.commit` of the slot's commit lane).
    async_from: Vec<(usize, u64, bool)>,
    /// Per slot, the slot's latest wait that observed the generation before this one, and its latest event that some
    /// contribution to this one follows.
    waited: Vec<u64>,
    joined: Vec<u64>,
    /// Per slot, the slot's latest standalone expect_tx of this generation, and its latest event that some arrival (not
    /// a transaction's completion) of it follows.
    expected: Vec<u64>,
    arrived: Vec<u64>,
    closed: bool,
}

impl MbarrierGeneration {
    /// This generation closed, so in every schedule it closes after
    /// - the waits that observed the one before it: each precedes one of its contributions (a slower wait would find
    ///   this generation complete too, whose parity is the other one);
    /// - its standalone expect_txs: each precedes one of its arrivals (without the bytes it expects, the arrivals
    ///   alone complete the generation).
    fn check_closed(&self, barrier: PhysicalBarrierId, generation: u64, base: usize) -> Result<(), String> {
        if !self.closed {
            return Ok(());
        }
        let late = |events: &[u64], known: &[u64]| {
            (0..events.len()).find(|&slot| events[slot] > known.get(slot).copied().unwrap_or(0)).map(|slot| base + slot)
        };
        if let Some(warp) = late(&self.waited, &self.joined) {
            return Err(format!(
                "mbarrier {barrier:?} generation {generation} can complete before the wait of warp {warp} that observed the phase before it returns: no contribution to it happens after that wait, which then misses its phase (M-gen)"
            ));
        }
        if let Some(warp) = late(&self.expected, &self.arrived) {
            return Err(format!(
                "mbarrier {barrier:?} generation {generation} can complete before the expect_tx of warp {warp}: no arrival of the generation happens after it, so its arrivals can complete the generation without the bytes it expects (M-gen)"
            ));
        }
        Ok(())
    }
}

/// Each of `known` raised to `clock`'s.
fn raise(known: &mut Vec<u64>, clock: &Clock) {
    known.resize(clock.half(), 0);
    for (mine, theirs) in known.iter_mut().zip(&clock.0) {
        *mine = (*mine).max(*theirs);
    }
}

/// Asynchronous completions (TMA, commit): every wait acquires them.
pub(super) const ASYNC: u64 = u64::MAX;

#[derive(Debug, Default)]
struct Mbarrier {
    generations: BTreeMap<u64, MbarrierGeneration>,
    first: Option<u64>,
}

impl Mbarrier {
    fn retire(&mut self, newest: u64) {
        let floor = newest.saturating_sub(WINDOW - 1);
        self.generations.retain(|&generation, _| generation >= floor);
    }

    fn retired(&self, generation: u64) -> bool {
        self.first.is_none_or(|first| generation < first)
            || self
                .generations
                .keys()
                .next()
                .is_some_and(|&oldest| generation < oldest)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Issue {
    Action(PhysicalCompletionActionId),
    Payload(AsyncTokenId),
}

#[derive(Debug)]
struct NamedGeneration {
    release: Clock,
    witness: String,
}

#[derive(Clone, Debug)]
pub(super) struct SyncStamp(Clock);

impl SyncStamp {
    pub(super) fn merge(&mut self, other: &Self) {
        self.0.merge(&other.0);
    }

    pub(super) fn ordered_before(&self, other: &Self) -> bool {
        self.0.ordered_before(&other.0)
    }

    /// An event of the warp in `slot` whose own component was `v` is ordered
    /// before `self` iff this is over `v`.
    pub(super) fn ordered_component(&self, slot: usize) -> u64 {
        self.0 .0[self.0.half() + slot]
    }
}

#[derive(Debug, Default)]
pub(super) struct GenerationOrder {
    base: usize,
    clocks: Vec<Clock>,
    mbarriers: BTreeMap<PhysicalBarrierId, Mbarrier>,
    named: BTreeMap<NamedBarrierId, BTreeMap<u64, NamedGeneration>>,
    cluster: BTreeMap<ClusterBarrierId, BTreeMap<u64, Clock>>,
    release_fences: BTreeMap<usize, Clock>,
    /// An issued asynchronous completion: its issue clock, slot, position, and whether it is ordered.
    issued: BTreeMap<Issue, (Clock, usize, u64, bool)>,
    /// Per slot, the lane whose `tcgen05.commit`s are ordered completions (the first lane that committed): a
    /// commit tracks the prior tcgen05 operations of its own thread only.
    commit_lane: BTreeMap<usize, u8>,
}

impl GenerationOrder {
    pub(super) fn new(warps: std::ops::Range<usize>) -> Self {
        let width = warps.len();
        Self {
            base: warps.start,
            clocks: vec![Clock(vec![0; 3 * width]); width],
            ..Self::default()
        }
    }

    fn slot(&self, warp: usize) -> Result<usize, String> {
        warp.checked_sub(self.base)
            .filter(|slot| *slot < self.clocks.len())
            .ok_or_else(|| format!("warp {warp} synchronizes on a barrier outside its cluster"))
    }

    fn event(&mut self, warp: usize) -> Result<Clock, String> {
        let slot = self.slot(warp)?;
        let width = self.clocks.len();
        self.clocks[slot].0[slot] += 1;
        self.clocks[slot].0[width + slot] += 1;
        Ok(self.clocks[slot].clone())
    }

    pub(super) fn mark(&mut self, warp: usize) -> Result<SyncStamp, String> {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        Ok(SyncStamp(self.event(warp)?))
    }

    pub(super) fn stamp(&self, warp: usize) -> Result<SyncStamp, String> {
        Ok(SyncStamp(self.clocks[self.slot(warp)?].clone()))
    }

    /// A point of `warp` after its latest event is ordered before a clock whose
    /// component in the slot is over the returned value.
    pub(super) fn position(&self, warp: usize) -> Result<(usize, u64), String> {
        let slot = self.slot(warp)?;
        Ok((slot, self.clocks[slot].0[self.clocks.len() + slot]))
    }

    pub(super) fn observed_from_any(&self, warp: usize, warps: std::ops::Range<usize>) -> Result<bool, String> {
        let clock = &self.clocks[self.slot(warp)?];
        Ok(warps.filter_map(|other| self.slot(other).ok()).any(|slot| clock.0[slot] > 0))
    }

    pub(super) fn ordered_after_position(&self, slot: usize, position: u64, warps: std::ops::Range<usize>) -> bool {
        let width = self.clocks.len();
        warps
            .filter_map(|warp| self.slot(warp).ok())
            .any(|other| self.clocks[other].0[width + slot] > position)
    }

    pub(super) fn observed_by_any(&self, stamp: &SyncStamp, warps: std::ops::Range<usize>) -> bool {
        warps
            .filter_map(|warp| self.slot(warp).ok())
            .any(|slot| stamp.0.happens_before(&self.clocks[slot]))
    }

    pub(super) fn ordered_by_any(&self, stamp: &SyncStamp, warps: std::ops::Range<usize>) -> bool {
        warps
            .filter_map(|warp| self.slot(warp).ok())
            .any(|slot| stamp.0.ordered_before(&self.clocks[slot]))
    }

    pub(super) fn acquire_stamp(&mut self, warp: usize, stamp: &SyncStamp) -> Result<(), String> {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        self.acquire(warp, &stamp.0)
    }

    fn acquire(&mut self, warp: usize, release: &Clock) -> Result<(), String> {
        let slot = self.slot(warp)?;
        self.clocks[slot].merge(release);
        self.event(warp).map(|_| ())
    }

    pub(super) fn mbarrier_init(&mut self, barriers: &[PhysicalBarrierId]) {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        for barrier in barriers {
            self.mbarriers.remove(barrier);
        }
    }

    fn check_mbarrier(
        &mut self,
        barrier: PhysicalBarrierId,
        generation: u64,
        clock: &Clock,
        what: &str,
    ) -> Result<(), String> {
        let state = self.mbarriers.entry(barrier).or_default();
        state.first.get_or_insert(generation);
        raise(&mut state.generations.entry(generation).or_default().joined, clock);
        let Some(prior) = generation.checked_sub(1) else {
            return Ok(());
        };
        if state.retired(prior) {
            return Ok(());
        }
        let consumed = state
            .generations
            .get(&prior)
            .map(|prior| prior.consumed.as_slice())
            .unwrap_or_default();
        if consumed.iter().any(|consumption| consumption.happens_before(clock)) {
            return Ok(());
        }
        Err(if consumed.is_empty() {
            format!(
                "{what} on mbarrier {barrier:?} joins generation {generation} before any wait consumed generation {prior}: a faster arrival can complete generations a waiter has not observed"
            )
        } else {
            format!(
                "{what} on mbarrier {barrier:?} joins generation {generation}, but no wait that consumed generation {prior} happens before it: the program does not fix which generation this arrival joins"
            )
        })
    }

    fn release_mbarrier(&mut self, barrier: PhysicalBarrierId, generation: u64, class: u64, clock: &Clock) {
        let state = self.mbarriers.entry(barrier).or_default();
        state
            .generations
            .entry(generation)
            .or_default()
            .release
            .entry(class)
            .or_insert_with(|| Clock(vec![0; clock.0.len()]))
            .merge(clock);
        state.retire(generation);
    }

    pub(super) fn mbarrier_join(
        &mut self,
        barrier: PhysicalBarrierId,
        generation: u64,
        warp: usize,
        class: u64,
        what: &str,
    ) -> Result<(), String> {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        let clock = self.event(warp)?;
        self.check_mbarrier(barrier, generation, &clock, what)?;
        self.arrived(barrier, generation, &clock);
        self.release_mbarrier(barrier, generation, class, &clock);
        Ok(())
    }

    /// `mbarrier.expect_tx` joins generation g like an arrival and releases nothing.
    pub(super) fn mbarrier_expect_tx(&mut self, barrier: PhysicalBarrierId, generation: u64, warp: usize) -> Result<(), String> {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        let clock = self.event(warp)?;
        let slot = self.slot(warp)?;
        self.check_mbarrier(barrier, generation, &clock, "mbarrier.expect_tx")?;
        let expected = &mut self.mbarriers.entry(barrier).or_default().generations.entry(generation).or_default().expected;
        expected.resize(clock.half(), 0);
        expected[slot] = clock.0[slot];
        Ok(())
    }

    fn arrived(&mut self, barrier: PhysicalBarrierId, generation: u64, clock: &Clock) {
        raise(&mut self.mbarriers.entry(barrier).or_default().generations.entry(generation).or_default().arrived, clock);
    }

    /// The generation is known only when the completion lands
    /// (`mbarrier_completion`).
    /// `commit`: the lane of a `tcgen05.commit` (None for every other completion, which is unordered).
    pub(super) fn completion_issue(&mut self, issue: Issue, warp: usize, commit: Option<u8>) -> Result<(), String> {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        let clock = self.event(warp)?;
        let slot = self.slot(warp)?;
        let position = clock.0[slot];
        let ordered = commit.is_some_and(|lane| *self.commit_lane.entry(slot).or_insert(lane) == lane);
        self.issued.insert(issue, (clock, slot, position, ordered));
        Ok(())
    }

    /// `arrives`: it is an arrival on its targets, not a transaction's bytes.
    pub(super) fn mbarrier_completion(
        &mut self,
        issue: &Issue,
        targets: impl IntoIterator<Item = (PhysicalBarrierId, u64)>,
        arrives: bool,
    ) -> Result<(), String> {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        let (clock, slot, position, ordered) = self
            .issued
            .get(issue)
            .cloned()
            .ok_or_else(|| format!("asynchronous completion {issue:?} has no observed issue"))?;
        for (barrier, generation) in targets {
            self.check_mbarrier(barrier, generation, &clock, "asynchronous completion")?;
            if arrives {
                self.arrived(barrier, generation, &clock);
            }
            self.release_mbarrier(barrier, generation, ASYNC, &clock);
            let state = self.mbarriers.entry(barrier).or_default();
            if let Some(record) = state.generations.get_mut(&generation) {
                record.async_from.push((slot, position, ordered));
            }
        }
        Ok(())
    }

    /// The completion landed on every target.
    pub(super) fn completion_landed(&mut self, issue: &Issue) {
        self.issued.remove(issue);
    }

    pub(super) fn mbarrier_wait(
        &mut self,
        barrier: PhysicalBarrierId,
        generation: u64,
        warp: usize,
        classes: &[u64],
    ) -> Result<bool, String> {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        // The wait observed every release of the generation and every completion. W-scope (user, 2026-11-21): it
        // synchronizes with each of them, a `.cta`-scope arrival of another CTA of the cluster included; `narrow`
        // tells whether one outside `classes` (the scope's own) was used.
        let slot = self.slot(warp)?;
        let mut narrow = false;
        if let Some(state) = self.mbarriers.get(&barrier).and_then(|state| state.generations.get(&generation)) {
            let clock = &mut self.clocks[slot];
            for (class, release) in &state.release {
                narrow |= *class != ASYNC && !classes.contains(class);
                clock.merge(release);
            }
        }
        self.event(warp)?;
        let slot = self.slot(warp)?;
        let width = self.clocks.len();
        if let Some(record) = self.mbarriers.get(&barrier).and_then(|state| state.generations.get(&generation)) {
            let clock = &mut self.clocks[slot];
            for &(issuer, position, ordered) in &record.async_from {
                if ordered {
                    let done = &mut clock.0[2 * width + issuer];
                    *done = (*done).max(position);
                }
            }
        }
        let clock = self.clocks[slot].clone();
        let state = self.mbarriers.entry(barrier).or_default();
        if !state.retired(generation) || state.first.is_none() {
            state.generations.entry(generation).or_default().consumed.push(clock);
        }
        Ok(narrow)
    }

    /// `warp` waited and observed the phase before generation `next` (the initial one before generation 0).
    pub(super) fn mbarrier_observed(&mut self, barrier: PhysicalBarrierId, next: u64, warp: usize) -> Result<(), String> {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        let clock = self.event(warp)?;
        let slot = self.slot(warp)?;
        let generations = &mut self.mbarriers.entry(barrier).or_default().generations;
        let retired = generations.keys().next().is_some_and(|&oldest| next < oldest);
        let record = generations.entry(next).or_default();
        record.closed |= retired;
        record.waited.resize(clock.half(), 0);
        record.waited[slot] = clock.0[slot];
        record.check_closed(barrier, next, self.base)
    }

    pub(super) fn mbarrier_closed(&mut self, barrier: PhysicalBarrierId, generation: u64) -> Result<(), String> {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        let Some(record) = self.mbarriers.get_mut(&barrier).and_then(|state| state.generations.get_mut(&generation)) else {
            return Ok(());
        };
        record.closed = true;
        record.check_closed(barrier, generation, self.base)
    }

    /// The generation a parity wait that consumed `generation` consumes in every schedule (None: the initial
    /// phase). The parity names the current or the preceding phase: while generation h - 1 may still be pending, a
    /// wait for h passes at once on the completion of h - 2. So it is the latest h of the same parity, h <= g, whose
    /// h - 1 is complete before the wait (M-gen): some wait that consumed h - 1 happens before it, or each arrival of
    /// h - 1 does and, for each asynchronous completion of h - 1, a wait that consumed the same or a later completion
    /// of the issuing thread's `tcgen05.commit` (assumption: a thread's commits complete in its program order, each
    /// tracking every operation its earlier ones tracked).
    pub(super) fn parity_floor(&self, barrier: PhysicalBarrierId, generation: u64, warp: usize) -> Result<Option<u64>, String> {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        let clock = &self.clocks[self.slot(warp)?];
        let Some(state) = self.mbarriers.get(&barrier) else { return Ok(Some(generation)) };
        let complete = |prior: u64| {
            state.retired(prior)
                || state.generations.get(&prior).is_some_and(|record| {
                    record.consumed.iter().any(|c| c.happens_before(clock))
                        || (!record.release.is_empty()
                            && record.release.iter().filter(|(class, _)| **class != ASYNC).all(|(_, r)| r.happens_before(clock))
                            && record.async_from.iter().all(|&(issuer, position, ordered)| {
                                ordered && clock.0[2 * clock.half() + issuer] >= position
                            }))
                })
        };
        let mut h = generation;
        loop {
            match h.checked_sub(1) {
                None => return Ok(Some(h)),
                Some(prior) if complete(prior) => return Ok(Some(h)),
                Some(_) if h < 2 => return Ok(None),
                Some(_) => h -= 2,
            }
        }
    }

    pub(super) fn named_join(
        &mut self,
        barrier: NamedBarrierId,
        generation: u64,
        warp: usize,
        witness: impl FnOnce() -> String,
    ) -> Result<(), String> {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        let clock = self.event(warp)?;
        let generations = self.named.entry(barrier).or_default();
        if let Some(prior) = generation.checked_sub(1) {
            match generations.get(&prior) {
                Some(prior_state) if !prior_state.release.happens_before(&clock) => {
                    return Err(format!(
                        "named barrier {barrier:?} generation {generation} contribution {} is not ordered after every contribution to generation {prior} (first: {}): the program does not fix which generation it joins",
                        witness(),
                        prior_state.witness
                    ));
                }
                Some(_) => {}
                None if generations.keys().next().is_some_and(|&oldest| prior < oldest) => {}
                None => {
                    return Err(format!(
                        "named barrier {barrier:?} generation {generation} contribution {} has no observed generation {prior}",
                        witness()
                    ));
                }
            }
        }
        match generations.get_mut(&generation) {
            Some(state) => state.release.merge(&clock),
            None => {
                generations.insert(generation, NamedGeneration { release: clock, witness: witness() });
            }
        }
        let floor = generation.saturating_sub(WINDOW - 1);
        generations.retain(|&kept, _| kept >= floor);
        Ok(())
    }

    pub(super) fn named_resume(
        &mut self,
        barrier: NamedBarrierId,
        generation: u64,
        warp: usize,
    ) -> Result<(), String> {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        let release = self
            .named
            .get(&barrier)
            .and_then(|generations| generations.get(&generation))
            .map(|state| state.release.clone())
            .ok_or_else(|| format!("named barrier {barrier:?} generation {generation} resumed without contributions"))?;
        self.acquire(warp, &release)
    }

    pub(super) fn release_fence(&mut self, warp: usize) -> Result<(), String> {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        let clock = self.event(warp)?;
        self.release_fences.insert(warp, clock);
        Ok(())
    }

    /// A relaxed arrival is observed by the waits of its generation but orders
    /// only what precedes the warp's latest release fence (a fence and a relaxed
    /// arrival form a release pattern).
    pub(super) fn cluster_arrive(
        &mut self,
        barrier: ClusterBarrierId,
        generation: u64,
        warp: usize,
        release: bool,
    ) -> Result<(), String> {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        let clock = self.event(warp)?;
        let generations = self.cluster.entry(barrier).or_default();
        let merged = generations.entry(generation).or_insert_with(|| Clock(vec![0; clock.0.len()]));
        if release {
            merged.merge(&clock);
        } else {
            merged.merge_observed(&clock);
            if let Some(fenced) = self.release_fences.get(&warp) {
                merged.merge_ordered(fenced);
            }
        }
        let floor = generation.saturating_sub(WINDOW - 1);
        generations.retain(|&kept, _| kept >= floor);
        Ok(())
    }

    pub(super) fn cluster_resume(
        &mut self,
        barrier: ClusterBarrierId,
        generation: u64,
        warp: usize,
    ) -> Result<(), String> {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        match self
            .cluster
            .get(&barrier)
            .and_then(|generations| generations.get(&generation))
            .cloned()
        {
            Some(release) => self.acquire(warp, &release),
            None => self.event(warp).map(|_| ()),
        }
    }
}
