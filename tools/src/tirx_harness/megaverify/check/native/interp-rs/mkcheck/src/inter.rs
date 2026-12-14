//! This module never sees a clock or an access: what crosses an instance
//! boundary is shares, nothing else.
//!
//! The Launcher has two forms only:
//! - root: bytes no instance took yet, or more shared-mode shares of bytes the
//!   root issued in that mode;
//! - same-thread reuse: a take supplied by Launcher returns, where every
//!   taking lane is one of the returning lanes, so program order orders the
//!   return before the take.
//! Any other reuse through the Launcher is an error: the synchronization
//! between the returning and the taking lanes must be declared as a link.

use super::prof::Waited;
use std::collections::{BTreeMap, BTreeSet};
use super::fasthash::HashMap;
use std::sync::{Arc, Mutex};

use crate::PermKind;

use super::intra::Fault;
use super::region::{kind_name, Span, SpanSet, StorageKey};

/// Later participants of the same give add themselves.
pub(super) type Givers = Arc<Mutex<BTreeSet<(usize, u8)>>>;

/// A run's share bookkeeping grows with the instances that share its bytes; splitting a run clones it and merging
/// compares it, so both stay O(1) while the halves are unchanged.
#[derive(Default)]
struct Cow<T: Clone>(Arc<T>);

impl<T: Clone> Cow<T> {
    fn new(value: T) -> Self {
        Self(Arc::new(value))
    }

    fn same_value(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl<T: Clone> Clone for Cow<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T: Clone> std::ops::Deref for Cow<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: Clone> std::ops::DerefMut for Cow<T> {
    fn deref_mut(&mut self) -> &mut T {
        Arc::make_mut(&mut self.0)
    }
}

impl<T: Clone + PartialEq> PartialEq for Cow<T> {
    fn eq(&self, other: &Self) -> bool {
        self.same_value(other) || *self.0 == *other.0
    }
}

/// Indexed by thread: a take finds a return of its own threads among the deposits of its first thread, not among
/// every deposit (a run read by many threads in turn keeps one deposit per return).
#[derive(Clone, Default)]
struct Deposits {
    list: Vec<Givers>,
    /// A return can be deposited in a run twice.
    position: HashMap<usize, Vec<usize>>,
    /// Kept exact as late participants join a return.
    by_thread: HashMap<(usize, u8), Vec<usize>>,
}

fn key(givers: &Givers) -> usize {
    Arc::as_ptr(givers) as usize
}

impl Deposits {
    fn len(&self) -> usize {
        self.list.len()
    }

    fn iter(&self) -> std::slice::Iter<'_, Givers> {
        self.list.iter()
    }

    fn push(&mut self, givers: Givers) {
        let at = key(&givers);
        for thread in givers.waited().iter() {
            self.by_thread.entry(*thread).or_default().push(at);
        }
        self.position.entry(at).or_default().push(self.list.len());
        self.list.push(givers);
    }

    fn joined(&mut self, givers: &Givers, threads: &[(usize, u8)]) {
        let at = key(givers);
        let occurrences = self.position.get(&at).map_or(0, Vec::len);
        for thread in threads {
            let deposits = self.by_thread.entry(*thread).or_default();
            let known = deposits.iter().filter(|d| **d == at).count();
            deposits.extend(std::iter::repeat_n(at, occurrences.saturating_sub(known)));
        }
    }

    fn swap_remove(&mut self, index: usize) -> Givers {
        let last = self.list.len() - 1;
        let givers = self.list.swap_remove(index);
        let at = key(&givers);
        if let Some(positions) = self.position.get_mut(&at) {
            positions.retain(|p| *p != index);
            if positions.is_empty() {
                self.position.remove(&at);
            }
        }
        if index != last {
            let moved = key(&self.list[index]);
            if let Some(positions) = self.position.get_mut(&moved) {
                for p in positions.iter_mut().filter(|p| **p == last) {
                    *p = index;
                }
            }
        }
        for thread in givers.waited().iter() {
            if let Some(deposits) = self.by_thread.get_mut(thread) {
                if let Some(one) = deposits.iter().position(|d| *d == at) {
                    deposits.swap_remove(one);
                }
                if deposits.is_empty() {
                    self.by_thread.remove(thread);
                }
            }
        }
        givers
    }

    fn take(&mut self) -> Vec<Givers> {
        self.position.clear();
        self.by_thread.clear();
        std::mem::take(&mut self.list)
    }

    /// A return some thread of `takers` returned (design §3.5, C4).
    fn first_intersecting(&self, takers: &[(usize, u8)]) -> Option<usize> {
        takers.iter().find_map(|taker| {
            self.by_thread.get(taker)?.iter().find_map(|at| self.position.get(at).and_then(|p| p.first().copied()))
        })
    }

    /// `list.iter().position(covers)`, for a `covers` that holds only of deposits whose threads include every one
    /// of `takers`.
    fn covering(&self, takers: &[(usize, u8)], covers: impl Fn(&Givers) -> bool) -> Option<usize> {
        let Some(first) = takers.first() else { return self.list.iter().position(covers) };
        let mut best: Option<usize> = None;
        let mut seen: Vec<usize> = Vec::new();
        for at in self.by_thread.get(first)? {
            if seen.contains(at) {
                continue;
            }
            seen.push(*at);
            let Some(positions) = self.position.get(at) else { continue };
            let Some(&lowest) = positions.iter().min() else { continue };
            if best.is_some_and(|b| b <= lowest) {
                continue;
            }
            if covers(&self.list[lowest]) {
                best = Some(lowest);
            }
        }
        best
    }
}

#[derive(Clone, Default)]
struct Shares {
    held: Cow<HashMap<u64, u32>>,
    pending: Cow<HashMap<u64, u32>>,
    deposits: Cow<Deposits>,
    held_count: usize,
    pending_count: usize,
}

impl Shares {
    fn held_by(instance: u64) -> Self {
        let mut shares = Self::default();
        shares.add_held(instance);
        shares
    }

    fn len(&self) -> usize {
        self.held_count + self.pending_count + self.deposits.len()
    }

    fn add_held(&mut self, instance: u64) {
        *self.held.entry(instance).or_default() += 1;
        self.held_count += 1;
    }

    fn holds(&self, instance: u64) -> bool {
        self.held.contains_key(&instance)
    }

    fn remove_held(&mut self, instance: u64) -> bool {
        let Some(count) = self.held.get_mut(&instance) else { return false };
        *count -= 1;
        if *count == 0 {
            self.held.remove(&instance);
        }
        self.held_count -= 1;
        true
    }

    fn add_pending(&mut self, occurrence: u64) {
        *self.pending.entry(occurrence).or_default() += 1;
        self.pending_count += 1;
    }

    fn pending_in(&self, occurrences: &[u64]) -> usize {
        occurrences.iter().map(|o| self.pending.get(o).copied().unwrap_or(0) as usize).sum()
    }

    fn remove_pending(&mut self, occurrences: &[u64]) -> bool {
        for occurrence in occurrences {
            if let Some(count) = self.pending.get_mut(occurrence) {
                *count -= 1;
                if *count == 0 {
                    self.pending.remove(occurrence);
                }
                self.pending_count -= 1;
                return true;
            }
        }
        false
    }

    fn holders(&self) -> Vec<u64> {
        self.held.keys().copied().collect()
    }

    fn same(&self, other: &Self) -> bool {
        self.held_count == other.held_count
            && self.pending_count == other.pending_count
            && self.held == other.held
            && self.pending == other.pending
            && (self.deposits.same_value(&other.deposits) || same_givers(&self.deposits.list, &other.deposits.list))
    }
}

fn same_givers(a: &[Givers], b: &[Givers]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| Arc::ptr_eq(x, y))
}

#[derive(Clone)]
struct Run {
    end: usize,
    epoch: u32,
    mode: PermKind,
    root: Option<PermKind>,
    shares: Shares,
    /// A Launcher take that turned returned bytes into a shared kind: lanes
    /// that returned them may take further shares of that kind.
    launcher_voucher: Cow<Vec<Givers>>,
    launcher_held: Cow<HashMap<u64, u32>>,
    /// Shares a Launcher take minted while a give of the instance's earlier root share was not placed yet:
    /// (instance, that give's occurrence), one per share. They follow that give in the instance's program, so its
    /// further namings (`occurrence_give`) do not release them, as they cannot when the give is placed first.
    held_after: Cow<Vec<(u64, u64)>>,
}

impl Run {
    /// Every later operation treats the bytes of both runs alike. APPEND
    /// writes carry their own bounds, so they are not compared.
    fn same(&self, other: &Self) -> bool {
        self.epoch == other.epoch
            && self.mode == other.mode
            && self.root == other.root
            && self.launcher_held == other.launcher_held
            && *self.held_after == *other.held_after
            && (self.launcher_voucher.same_value(&other.launcher_voucher) || same_givers(&self.launcher_voucher, &other.launcher_voucher))
            && self.shares.same(&other.shares)
    }
}

#[derive(Clone, Copy, Default)]
struct ResidualUse {
    end: usize,
    read_by: Option<usize>,
    read_elsewhere: bool,
    written_by: Option<usize>,
}

/// Strong accesses of the same bytes at GPU scope are morally strong (PTX
/// memory model) and never race, whichever clusters make them.
#[derive(Clone, Copy)]
struct StrongUse {
    end: usize,
    cluster: usize,
    other_cluster: bool,
    written: bool,
}

#[derive(Default)]
struct Ledger {
    runs: HashMap<StorageKey, BTreeMap<usize, Run>>,
    appended: HashMap<StorageKey, Appended>,
    residual: HashMap<StorageKey, BTreeMap<usize, ResidualUse>>,
    residual_strong: HashMap<StorageKey, BTreeMap<usize, StrongUse>>,
}

const APPEND_ATOMIC: u64 = 1 << 63;

/// Kept beside the runs, so that splitting and merging runs never copies them.
#[derive(Default)]
struct Appended {
    by_start: BTreeMap<(usize, u64), usize>,
    max_len: usize,
}

impl Appended {
    fn overlapping(&self, lo: usize, hi: usize) -> impl Iterator<Item = (usize, u64, usize)> + '_ {
        self.by_start
            .range((lo.saturating_sub(self.max_len), 0)..(hi, 0))
            .filter(move |((start, _), end)| *start < hi && **end > lo)
            .map(|((start, instance), end)| (*start, *instance, *end))
    }

    fn insert(&mut self, lo: usize, hi: usize, instance: u64) {
        let end = self.by_start.entry((lo, instance)).or_insert(hi);
        *end = (*end).max(hi);
        self.max_len = self.max_len.max(hi - lo);
    }

    fn clear(&mut self, start: usize, end: usize) {
        for (lo, instance, hi) in self.overlapping(start, end).collect::<Vec<_>>() {
            self.by_start.remove(&(lo, instance));
            if lo < start {
                self.insert(lo, start, instance);
            }
            if hi > end {
                self.insert(end, hi, instance);
            }
        }
    }
}

fn release_launcher_held(run: &mut Run, instance: u64) {
    if let Some(count) = run.launcher_held.get_mut(&instance) {
        *count -= 1;
        if *count == 0 {
            run.launcher_held.remove(&instance);
        }
    }
}

fn shared(kind: PermKind) -> bool {
    kind != PermKind::Write
}

impl Ledger {
    /// Gaps stay absent (untouched bytes).
    fn split(&mut self, span: &Span) {
        let runs = self.runs.entry(span.storage).or_default();
        for cut in [span.start, span.end] {
            if let Some((&start, run)) = runs.range(..cut).next_back() {
                if run.end > cut {
                    let mut right = run.clone();
                    let left_end = cut;
                    right.end = run.end;
                    runs.get_mut(&start).expect("present").end = left_end;
                    runs.insert(cut, right);
                }
            }
        }
    }

    fn clear_appended(&mut self, storage: StorageKey, ranges: &[(usize, usize)]) {
        if let Some(appended) = self.appended.get_mut(&storage) {
            for (start, end) in ranges {
                appended.clear(*start, *end);
            }
        }
    }

    /// The ledger stays as fragmented as the states are, not as the history of
    /// pieces that made them, so a take of a whole buffer visits few runs.
    fn merge(&mut self, span: &Span) {
        let Some(runs) = self.runs.get_mut(&span.storage) else { return };
        let first = runs.range(..span.start).next_back().map_or(span.start, |(start, _)| *start);
        let starts = runs.range(first..=span.end).map(|(start, _)| *start).collect::<Vec<_>>();
        let mut current: Option<usize> = None;
        for start in starts {
            if let Some(left) = current {
                let mergeable = {
                    let (a, b) = (&runs[&left], &runs[&start]);
                    a.end == start && a.same(b)
                };
                if mergeable {
                    let right = runs.remove(&start).expect("listed");
                    let run = runs.get_mut(&left).expect("listed");
                    run.end = right.end;
                    continue;
                }
            }
            current = Some(start);
        }
    }

    fn segments(&self, span: &Span) -> Vec<(usize, usize, bool)> {
        let mut out = Vec::new();
        let mut cursor = span.start;
        if let Some(runs) = self.runs.get(&span.storage) {
            for (&start, run) in runs.range(span.start..span.end) {
                if start > cursor {
                    out.push((cursor, start, false));
                }
                out.push((start, run.end, true));
                cursor = run.end;
            }
        }
        if cursor < span.end {
            out.push((cursor, span.end, false));
        }
        out
    }
}

/// A shared buffer's ledger is cut into blocks locked separately, so
/// operations on different parts of it (each CTA's slice) do not wait for each
/// other. A storage's blocks spread over its own group of shards: an operation
/// on a whole buffer locks that group, not every shard.
const LEDGER_SHARDS: usize = 1024;
const LEDGER_GROUP: usize = 32;

fn ledger_block(size: usize) -> usize {
    (size / 1024).next_power_of_two().max(64 << 10)
}

pub(super) struct LauncherGrant {
    pub(super) from_root: bool,
    /// The returns it consumed, each with the bytes it returned of the take's: a later participant of the same take
    /// must be among the returning lanes of every return of each of its bytes.
    pub(super) deposits: Vec<(SpanSet, Givers)>,
    /// The returns of a shared kind some of its lanes made, which it took back (`Instance::retook`).
    pub(super) absorbed: Vec<(SpanSet, Givers)>,
    /// The ledger epoch of the shares it received (`Inter::occurrence_take`).
    pub(super) epoch: u32,
    /// From the root with no return of other threads left on the bytes: a later participant takes nothing back.
    pub(super) root_settled: bool,
    /// Every byte was a shared piece the instance already held a share of: the take minted nothing and joins that
    /// share (C4: an instance holds one share however many of its threads take it).
    pub(super) repeated: bool,
}

/// The latest epoch of the runs on `span`, under its shard's lock. After a take, the epoch of the shares it
/// received: a later exclusive epoch needs them back first.
fn latest_epoch(ledger: &Ledger, span: &Span) -> u32 {
    ledger.runs.get(&span.storage).map_or(0, |runs| {
        runs.range(..span.end).rev().take_while(|(_, run)| run.end > span.start).map(|(_, run)| run.epoch).max().unwrap_or(0)
    })
}

/// Kept per occurrence, so a take's check costs that occurrence's own handoffs, not the bytes' history.
type Vouchers = HashMap<u64, Vec<(StorageKey, usize, usize, u32, PermKind)>>;

type Takers = HashMap<u64, Vec<(u64, StorageKey, usize, usize, u32, u64)>>;

pub(super) struct Inter {
    shards: Vec<Mutex<Ledger>>,
    vouchers: Vec<Mutex<Vouchers>>,
    takers: Vec<Mutex<Takers>>,
    blocks: HashMap<StorageKey, usize>,
    /// Some run recorded a share minted after an unplaced give (`Run::held_after`): until then placing a give has
    /// nothing to clear.
    any_held_after: std::sync::atomic::AtomicBool,
}

/// `givers`' return, of bytes `at`, is one of `returns`.
fn note(returns: &mut Vec<(SpanSet, Givers)>, at: Span, givers: &Givers) {
    let bytes = SpanSet::from_spans([at]);
    match returns.iter_mut().find(|(_, d)| Arc::ptr_eq(d, givers)) {
        Some((spans, _)) => *spans = spans.union(&bytes),
        None => returns.push((bytes, Arc::clone(givers))),
    }
}

impl Inter {
    pub(super) fn new(sizes: impl IntoIterator<Item = (StorageKey, usize)>) -> Self {
        Self {
            shards: (0..LEDGER_SHARDS).map(|_| Mutex::new(Ledger::default())).collect(),
            vouchers: (0..64).map(|_| Mutex::new(Vouchers::default())).collect(),
            takers: (0..64).map(|_| Mutex::new(Takers::default())).collect(),
            any_held_after: std::sync::atomic::AtomicBool::new(false),
            blocks: sizes.into_iter().map(|(storage, size)| (storage, ledger_block(size))).collect(),
        }
    }

    fn block(&self, storage: &StorageKey) -> usize {
        self.blocks.get(storage).copied().unwrap_or(usize::MAX)
    }

    fn span_blocks(&self, span: Span) -> impl Iterator<Item = Span> {
        let block = self.block(&span.storage);
        let mut start = span.start;
        std::iter::from_fn(move || {
            (start < span.end).then(|| {
                let end = span.end.min((start / block).saturating_add(1).saturating_mul(block));
                let piece = Span { storage: span.storage, start, end };
                start = end;
                piece
            })
        })
    }

    fn blocks<'a>(&'a self, spans: &'a SpanSet) -> impl Iterator<Item = Span> + 'a {
        spans.iter().flat_map(|span| self.span_blocks(span))
    }

    fn takers_stripe(&self, occurrence: u64) -> std::sync::MutexGuard<'_, Takers> {
        self.takers[(occurrence as usize).wrapping_mul(0x9e37_79b9) % self.takers.len()]
            .waited()
    }

    fn note_taker(&self, occurrences: &[u64], instance: u64, storage: StorageKey, start: usize, end: usize, epoch: u32, site: u64) {
        for &occurrence in occurrences {
            self.takers_stripe(occurrence).entry(occurrence).or_default().push((instance, storage, start, end, epoch, site));
        }
    }

    /// If so, the instance holds one share of the bytes: its gives of them to one occurrence release once
    /// (`finalize_if_ready`). The pieces of one take each count.
    fn taken_by_other_site(&self, occurrences: &[u64], instance: u64, storage: StorageKey, start: usize, end: usize, epoch: u32, site: u64) -> bool {
        occurrences.iter().any(|&occurrence| {
            self.takers_stripe(occurrence).get(&occurrence).is_some_and(|list| {
                list.iter().any(|&(i, s, a, b, e, t)| i == instance && s == storage && e == epoch && t != site && a <= start && end <= b)
            })
        })
    }

    fn voucher_stripe(&self, occurrence: u64) -> std::sync::MutexGuard<'_, Vouchers> {
        self.vouchers[(occurrence as usize).wrapping_mul(0x9e37_79b9) % self.vouchers.len()]
            .waited()
    }

    fn vouch(&self, occurrences: &[u64], storage: StorageKey, start: usize, end: usize, epoch: u32, kind: PermKind) {
        for &occurrence in occurrences {
            let mut stripe = self.voucher_stripe(occurrence);
            let list = stripe.entry(occurrence).or_default();
            match list.last_mut() {
                // Adjacent segments of one take arrive in order: extend the last entry.
                Some(last) if last.0 == storage && last.2 == start && last.3 == epoch && last.4 == kind => last.2 = end,
                _ => list.push((storage, start, end, epoch, kind)),
            }
        }
    }

    fn vouched(&self, occurrences: &[u64], storage: StorageKey, start: usize, end: usize, epoch: u32, kind: PermKind) -> bool {
        occurrences.iter().any(|&occurrence| {
            let stripe = self.voucher_stripe(occurrence);
            let Some(list) = stripe.get(&occurrence) else { return false };
            let mut covered: Vec<(usize, usize)> = list
                .iter()
                .filter(|e| e.0 == storage && e.3 == epoch && e.4 == kind && e.1 < end && start < e.2)
                .map(|e| (e.1, e.2))
                .collect();
            covered.sort_unstable();
            let mut cursor = start;
            for (a, b) in covered {
                if a > cursor {
                    break;
                }
                cursor = cursor.max(b);
            }
            cursor >= end
        })
    }

    /// `span` must lie in one block ([`Inter::blocks`]).
    fn shard_index(&self, span: &Span) -> usize {
        let group = super::fasthash::fast_hash(&span.storage) as usize % (LEDGER_SHARDS / LEDGER_GROUP);
        group * LEDGER_GROUP + (span.start / self.block(&span.storage)) % LEDGER_GROUP
    }

    fn shard(&self, span: &Span) -> std::sync::MutexGuard<'_, Ledger> {
        self.shards[self.shard_index(span)].waited()
    }

    /// Locked in index order. An operation that checks and then applies holds them throughout, so a concurrent
    /// operation cannot pass the same check in between.
    fn shards_of(&self, spans: &SpanSet) -> BTreeMap<usize, std::sync::MutexGuard<'_, Ledger>> {
        let indices = self.blocks(spans).map(|span| self.shard_index(&span)).collect::<BTreeSet<_>>();
        indices
            .into_iter()
            .map(|index| (index, self.shards[index].waited()))
            .collect()
    }

    pub(super) fn run_count(&self) -> usize {
        self.shards.iter().map(|s| s.waited().runs.values().map(|r| r.len()).sum::<usize>()).sum()
    }

    /// Checks every byte before applying any. A shared piece the instance
    /// already holds `copy + 1` shares of is taken again without a new share:
    /// repeated takes mint nothing.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launcher_take(
        &self,
        instance: u64,
        takers: &[(usize, u8)],
        kind: PermKind,
        spans: &SpanSet,
        label: &str,
        copy: usize,
        committed: &[u64],
    ) -> Result<LauncherGrant, String> {
        let _cost = super::prof::scope(super::prof::Term::Ledger);
        // `committed`: the occurrences of the instance's root shares in a give. The run counts such a share as held
        // until that give is placed (`occurrence_give`) and as pending after, whichever the take is delivered
        // between: only the ones it still counts as held add to the copy.
        let unplaced = |run: &Run| {
            let mut placed: HashMap<u64, usize> = HashMap::default();
            committed
                .iter()
                .filter(|occurrence| {
                    let seen = placed.entry(**occurrence).or_default();
                    *seen += 1;
                    *seen > run.shares.pending.get(*occurrence).copied().unwrap_or(0) as usize
                })
                .copied()
                .collect::<Vec<_>>()
        };
        let already = |run: &Run| {
            let still_held = unplaced(run).len();
            shared(kind) && run.mode == kind && run.launcher_held.get(&instance).copied().unwrap_or(0) as usize > copy + still_held
        };
        let mut from_root = true;
        let mut deposits: Vec<(SpanSet, Givers)> = Vec::new();
        let mut absorbed: Vec<(SpanSet, Givers)> = Vec::new();
        let mut epoch = 0;
        // A root run with a return left (another thread's, which a later participant takes back).
        let mut root_left = false;
        let covers = |givers: &Givers| {
            let givers = givers.waited();
            takers.iter().all(|taker| givers.contains(taker))
        };
        let mut minted = false;
        let mut shards = self.shards_of(spans);
        for span in self.blocks(spans) {
            let span = &span;
            let ledger: &Ledger = &shards[&self.shard_index(span)];
            Self::residual_conflict(ledger, kind, span, label)?;
            let Some(runs) = ledger.runs.get(&span.storage) else { continue };
            for (&start, run) in runs.range(..span.end).rev() {
                if run.end <= span.start {
                    break;
                }
                let _ = start;
                if already(run) || (shared(kind) && run.mode == kind && run.root == Some(kind)) {
                    continue;
                }
                from_root = false;
                let ok = if shared(kind) && run.mode == kind {
                    run.shares.deposits.covering(takers, &covers).is_some() || run.launcher_voucher.iter().any(&covers)
                } else {
                    run.shares.len() > 0 && run.shares.len() == run.shares.deposits.len() && run.shares.deposits.iter().all(&covers)
                };
                if !ok {
                    let held = run.shares.held_count;
                    let returned = run.shares.deposits.len();
                    return Err(format!(
                        "Launcher take of {label} ({}) cannot be supplied by the Launcher: bytes {}#{}[{}, {}) are {} ({} live shares: {held} held by Tiles [{}], {returned} returned by other threads, the rest given to links). A Launcher take may only reuse bytes the same threads returned; declare the synchronization between the returning and the taking threads as a link",
                        kind_name(kind),
                        span.storage.0,
                        span.storage.1,
                        start.max(span.start),
                        run.end.min(span.end),
                        kind_name(run.mode),
                        run.shares.len(),
                        run.shares.holders().into_iter().map(|i| format!("{{tile {i}}}")).collect::<Vec<_>>().join(", "),
                    ));
                }
            }
        }
        for span in self.blocks(spans) {
            let span = &span;
            let ledger: &mut Ledger = shards.get_mut(&self.shard_index(span)).expect("locked above");
            ledger.split(span);
            let mut new_epochs = Vec::new();
            for (start, end, exists) in ledger.segments(span) {
                let at = Span { storage: span.storage, start, end };
                let runs = ledger.runs.entry(span.storage).or_default();
                if !exists {
                    minted = true;
                    runs.insert(
                        start,
                        Run {
                            end,
                            epoch: 1,
                            mode: kind,
                            root: shared(kind).then_some(kind),
                            shares: Shares::held_by(instance),
                            launcher_voucher: Cow::default(),
                            launcher_held: Cow::new(HashMap::from_iter([(instance, 1)])),
                            held_after: Cow::default(),
                        },
                    );
                    continue;
                }
                let run = runs.get_mut(&start).expect("segment run");
                // A take by threads T absorbs every return one of them returned (C4): each of its returning
                // threads gave it after every access of its instance, and the thread of T after its own give in
                // program order. Whether a thread of T is a returner is fixed by the take itself (its own gives
                // precede it), so neither which returns are absorbed nor the share count depends on the order of
                // delivery; a returning thread that joins later only adds a returner.
                let mut consume = |run: &mut Run, index: usize, deposits: &mut Vec<(SpanSet, Givers)>| {
                    let givers = run.shares.deposits.swap_remove(index);
                    note(deposits, at, &givers);
                    note(&mut absorbed, at, &givers);
                    givers
                };
                if already(run) {
                    // The instance holds its share already (one instance taking an R byte twice mints no more), but
                    // T's returns are absorbed all the same: which of the instance's takes came first decides
                    // nothing.
                    if shared(kind) && run.mode == kind && run.root != Some(kind) {
                        while let Some(index) = run.shares.deposits.first_intersecting(takers) {
                            let givers = consume(run, index, &mut deposits);
                            if !run.launcher_voucher.iter().any(|v| Arc::ptr_eq(v, &givers)) {
                                run.launcher_voucher.push(givers);
                            }
                        }
                    }
                    root_left |= run.root == Some(kind) && run.shares.deposits.len() > 0;
                    continue;
                }
                minted = true;
                let after = if shared(kind) && run.mode == kind { unplaced(run) } else { Vec::new() };
                if shared(kind) && run.mode == kind && run.root == Some(kind) {
                    // The root could issue the share either way: absorbing returns only bounds the share count, so
                    // it supplies nothing a joining thread must have returned itself.
                    while let Some(index) = run.shares.deposits.first_intersecting(takers) {
                        let givers = run.shares.deposits.swap_remove(index);
                        note(&mut absorbed, at, &givers);
                    }
                    root_left |= run.shares.deposits.len() > 0;
                    run.shares.add_held(instance);
                } else if shared(kind) && run.mode == kind {
                    let mut supplied = false;
                    while let Some(index) = run.shares.deposits.first_intersecting(takers) {
                        let givers = consume(run, index, &mut deposits);
                        supplied = true;
                        if !run.launcher_voucher.iter().any(|v| Arc::ptr_eq(v, &givers)) {
                            run.launcher_voucher.push(givers);
                        }
                    }
                    if !supplied {
                        let voucher = run.launcher_voucher.iter().find(|g| covers(g)).cloned().expect("checked above");
                        note(&mut deposits, at, &voucher);
                    }
                    run.shares.add_held(instance);
                } else {
                    let returned = run.shares.deposits.take();
                    for givers in &returned {
                        note(&mut deposits, at, givers);
                    }
                    run.epoch += 1;
                    run.mode = kind;
                    run.root = None;
                    new_epochs.push((start, end));
                    run.launcher_voucher = Cow::new(if shared(kind) { returned } else { Vec::new() });
                    run.launcher_held.clear();
                    run.held_after.clear();
                    run.shares = Shares::held_by(instance);
                }
                *run.launcher_held.entry(instance).or_default() += 1;
                let mut seen = Vec::new();
                for occurrence in after {
                    if !seen.contains(&occurrence) {
                        seen.push(occurrence);
                        run.held_after.push((instance, occurrence));
                        self.any_held_after.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
            ledger.clear_appended(span.storage, &new_epochs);
            ledger.merge(span);
            epoch = epoch.max(latest_epoch(&ledger, span));
        }
        Ok(LauncherGrant { from_root, deposits, absorbed, epoch, root_settled: from_root && !root_left, repeated: from_root && !minted })
    }

    /// On `spans`, the return `old` is the return `new` (the same share): a later participant of the return event
    /// named these bytes too, so their returning threads are both's (design §3.2: each piece by the lanes that
    /// named it).
    pub(super) fn deposit_regiven(&self, spans: &SpanSet, old: &Givers, new: &Givers) {
        for span in self.blocks(spans) {
            let span = &span;
            let mut ledger = self.shard(span);
            ledger.split(span);
            for (start, _, exists) in ledger.segments(span) {
                if !exists {
                    continue;
                }
                let Some(run) = ledger.runs.get_mut(&span.storage).and_then(|runs| runs.get_mut(&start)) else { continue };
                if let Some(index) = run.shares.deposits.iter().position(|d| Arc::ptr_eq(d, old)) {
                    run.shares.deposits.swap_remove(index);
                    run.shares.deposits.push(Arc::clone(new));
                }
                // A retake that already turned the return into a voucher: the voucher is the return of both too.
                if run.launcher_voucher.iter().any(|v| Arc::ptr_eq(v, old)) {
                    for voucher in run.launcher_voucher.iter_mut().filter(|v| Arc::ptr_eq(v, old)) {
                        *voucher = Arc::clone(new);
                    }
                }
            }
            ledger.merge(span);
        }
    }

    /// A later participant `takers` of a Launcher take of a shared kind, judged as the first one is
    /// (`launcher_take`), without another held share: its own return (absorbed), a voucher of a return it was one
    /// of the threads of, or a share the root issues. Returns whose threads are all among the take's participants
    /// so far (`event`) are absorbed too. W takes leave this to the returns the first participant took. The returns it
    /// absorbed, as `LauncherGrant::absorbed`.
    pub(super) fn launcher_join(&self, takers: &[(usize, u8)], _event: &[(usize, u8)], kind: PermKind, spans: &SpanSet, label: &str) -> Result<Vec<(SpanSet, Givers)>, String> {
        self.launcher_join_checked(takers, kind, spans, label, true)
    }

    /// A later participant the first one's supply already covers: it still absorbs its threads' returns, as any
    /// take by them does (otherwise which returns stay would depend on which participant is delivered first).
    pub(super) fn launcher_absorb(&self, takers: &[(usize, u8)], kind: PermKind, spans: &SpanSet, label: &str) -> Vec<(SpanSet, Givers)> {
        self.launcher_join_checked(takers, kind, spans, label, false).unwrap_or_default()
    }

    fn launcher_join_checked(&self, takers: &[(usize, u8)], kind: PermKind, spans: &SpanSet, label: &str, check: bool) -> Result<Vec<(SpanSet, Givers)>, String> {
        let mut absorbed = Vec::new();
        if !shared(kind) {
            return Ok(absorbed);
        }
        let _cost = super::prof::scope(super::prof::Term::Ledger);
        let covers = |givers: &Givers| {
            let givers = givers.waited();
            takers.iter().all(|taker| givers.contains(taker))
        };
        for span in self.blocks(spans) {
            let span = &span;
            let mut ledger = self.shard(span);
            ledger.split(span);
            for (start, end, exists) in ledger.segments(span) {
                if !exists {
                    continue;
                }
                let Some(run) = ledger.runs.get_mut(&span.storage).and_then(|runs| runs.get_mut(&start)) else { continue };
                if run.mode != kind {
                    continue;
                }
                let root = run.root == Some(kind);
                // Supplied by a return of all of its threads, or a voucher of one; then it absorbs the returns
                // its threads returned, as a take does.
                let supplied = run.shares.deposits.covering(takers, &covers).is_some() || run.launcher_voucher.iter().any(&covers);
                while let Some(index) = run.shares.deposits.first_intersecting(takers) {
                    let givers = run.shares.deposits.swap_remove(index);
                    note(&mut absorbed, Span { storage: span.storage, start, end }, &givers);
                    if !root && !run.launcher_voucher.iter().any(|v| Arc::ptr_eq(v, &givers)) {
                        run.launcher_voucher.push(givers);
                    }
                }
                if check && !supplied && !root {
                    return Err(format!(
                        "Launcher take of {label} ({}) cannot be supplied by the Launcher to a later participant: bytes {}#{}[{start}, {end}) have no return of its threads and no voucher of one. A Launcher take may only reuse bytes the same threads returned; declare the synchronization between the returning and the taking threads as a link",
                        kind_name(kind),
                        span.storage.0,
                        span.storage.1,
                    ));
                }
            }
            ledger.merge(span);
        }
        Ok(absorbed)
    }

    pub(super) fn deposit_joined(&self, spans: &SpanSet, givers: &Givers, threads: &[(usize, u8)]) {
        for span in self.blocks(spans) {
            let mut ledger = self.shard(&span);
            let Some(runs) = ledger.runs.get_mut(&span.storage) else { continue };
            for (_, run) in runs.range_mut(..span.end).rev().take_while(|(_, run)| run.end > span.start) {
                run.shares.deposits.joined(givers, threads);
            }
        }
    }

    pub(super) fn launcher_give(
        &self,
        instance: u64,
        kind: PermKind,
        spans: &SpanSet,
        givers: &Givers,
        label: &str,
    ) -> Result<(), String> {
        let _cost = super::prof::scope(super::prof::Term::Ledger);
        for span in self.blocks(spans) {
            let span = &span;
            let mut ledger = self.shard(span);
            ledger.split(span);
            for (start, end, exists) in ledger.segments(span) {
                let held = exists && ledger.runs[&span.storage][&start].shares.holds(instance);
                if !held {
                    return Err(format!(
                        "give of {label} ({}) to the launch: the Tile does not hold {}#{}[{start}, {end}) (no usable covering permission segment, G1)",
                        kind_name(kind),
                        span.storage.0,
                        span.storage.1,
                    ));
                }
            }
            for (start, _, _) in ledger.segments(span) {
                let run = ledger
                    .runs
                    .get_mut(&span.storage)
                    .and_then(|runs| runs.get_mut(&start))
                    .expect("checked above");
                run.shares.remove_held(instance);
                run.shares.deposits.push(Arc::clone(givers));
                release_launcher_held(run, instance);
            }
            ledger.merge(span);
        }
        Ok(())
    }

    pub(super) fn epoch(&self, span: &Span) -> Option<u32> {
        let ledger = self.shard(span);
        let (&start, run) = ledger.runs.get(&span.storage)?.range(..=span.start).next_back()?;
        (start <= span.start && span.end <= run.end).then_some(run.epoch)
    }

    pub(super) fn append_written(&self, instance: u64, appends: &super::intra::Appends) -> Result<(), String> {
        let _cost = super::prof::scope(super::prof::Term::Ledger);
        for (set, atomic) in [(&appends.writes, false), (&appends.atomics, true)] {
            let entry = instance | if atomic { APPEND_ATOMIC } else { 0 };
            for span in self.blocks(set) {
                let span = &span;
                let mut guard = self.shard(span);
                let ledger = &mut *guard;
                let (runs, appended) = (&mut ledger.runs, &mut ledger.appended);
                let Some(runs) = runs.get_mut(&span.storage) else { continue };
                let starts = runs
                    .range(..span.end)
                    .rev()
                    .take_while(|(_, run)| run.end > span.start)
                    .map(|(start, _)| *start)
                    .collect::<Vec<_>>();
                for start in starts {
                    let run = runs.get_mut(&start).expect("present");
                    if run.mode != PermKind::Append {
                        continue;
                    }
                    let (lo, hi) = (span.start.max(start), span.end.min(run.end));
                    let appended = appended.entry(span.storage).or_default();
                    let conflicts = |other: u64| {
                        other & !APPEND_ATOMIC != instance && !(atomic && other & APPEND_ATOMIC != 0)
                    };
                    if let Some((other_lo, _, other_hi)) = appended.overlapping(lo, hi).find(|(_, i, _)| conflicts(*i)) {
                        return Err(format!(
                            "overlapping APPEND writes: {}#{}[{}, {}) is written by two Tiles under APPEND shares of one epoch",
                            span.storage.0,
                            span.storage.1,
                            lo.max(other_lo),
                            hi.min(other_hi)
                        ));
                    }
                    appended.insert(lo, hi, entry);
                }
            }
        }
        Ok(())
    }

    /// A Tile took some of the bytes in this launch.
    pub(super) fn tile_touched(&self, span: &Span) -> bool {
        self.span_blocks(*span).any(|piece| {
            let ledger = self.shard(&piece);
            ledger.runs.get(&piece.storage).is_some_and(|runs| runs.range(..piece.end).next_back().is_some_and(|(_, run)| run.end > piece.start))
        })
    }

    pub(super) fn residual_touched(&self, span: &Span) -> bool {
        self.span_blocks(*span).any(|piece| self.residual_touched_block(&piece))
    }

    fn residual_touched_block(&self, span: &Span) -> bool {
        let ledger = self.shard(span);
        ledger.residual.get(&span.storage).is_some_and(|m| m.range(..span.end).any(|(_, u)| u.end > span.start))
            || ledger.residual_strong.get(&span.storage).is_some_and(|m| m.range(..span.end).any(|(_, u)| u.end > span.start))
    }

    /// Residual instances are per cluster, so bytes another cluster wrote, or
    /// that another cluster read before a write, are not modeled. `Ok(Some(..))`
    /// names such a sharing: the caller records it as incomplete and the launch
    /// goes on, since leaving those bytes unchecked across clusters drops no
    /// synchronization (a later error is still real, whichever access came
    /// first).
    pub(super) fn residual_access(&self, span: &Span, write: bool, strong: bool, cluster: usize) -> Result<Option<String>, Fault> {
        let mut note = None;
        for piece in self.span_blocks(*span) {
            if let Some(n) = self.residual_access_block(&piece, write, strong, cluster)? {
                note.get_or_insert(n);
            }
        }
        Ok(note)
    }

    fn residual_access_block(&self, span: &Span, write: bool, strong: bool, cluster: usize) -> Result<Option<String>, Fault> {
        let _cost = super::prof::scope(super::prof::Term::Residual);
        let mut ledger = self.shard(span);
        if let Some(runs) = ledger.runs.get(&span.storage) {
            for (_, run) in runs.range(..span.end).rev().take_while(|(_, run)| run.end > span.start) {
                if write || run.mode != PermKind::Read {
                    return Err(Fault::Error(format!(
                        "Residual {} of {span}: the bytes belong to a Tile region held {} (Residual bytes are disjoint from Tile regions unless both only read)",
                        if write { "write" } else { "read" },
                        kind_name(run.mode)
                    )));
                }
            }
        }
        let unmodeled = |what: &str| {
            format!(
                "Residual {} of {span} by cluster {cluster}: Residual bytes shared across clusters with a write are not modeled ({what})",
                if write { "write" } else { "read" }
            )
        };
        let mut note: Option<String> = None;
        let strong_uses = ledger.residual_strong.entry(span.storage).or_default();
        let overlapping = strong_uses
            .range(..span.end)
            .rev()
            .take_while(|(_, used)| used.end > span.start)
            .map(|(start, used)| (*start, *used))
            .collect::<Vec<_>>();
        let foreign = |used: &StrongUse| used.cluster != cluster || used.other_cluster;
        if strong {
            // Morally strong only with strong accesses of exactly these bytes.
            for (start, used) in &overlapping {
                if foreign(used) && (*start != span.start || used.end != span.end) {
                    note.get_or_insert_with(|| unmodeled("strong accesses of partly overlapping bytes"));
                }
            }
            if let Some(uses) = ledger.residual.get(&span.storage) {
                for (_, used) in uses.range(..span.end).rev().take_while(|(_, u)| u.end > span.start) {
                    let foreign_write = used.written_by.is_some_and(|c| c != cluster);
                    let foreign_read = used.read_elsewhere || used.read_by.is_some_and(|c| c != cluster);
                    if foreign_write || (write && foreign_read) {
                        note.get_or_insert_with(|| unmodeled("a strong and a weak access"));
                    }
                }
            }
            let strong_uses = ledger.residual_strong.entry(span.storage).or_default();
            match strong_uses.get_mut(&span.start) {
                Some(used) if used.end == span.end => {
                    used.other_cluster |= used.cluster != cluster;
                    used.written |= write;
                }
                _ => {
                    strong_uses.insert(span.start, StrongUse { end: span.end, cluster, other_cluster: false, written: write });
                }
            }
            return Ok(note);
        }
        for (_, used) in &overlapping {
            if foreign(used) && (write || used.written) {
                note.get_or_insert_with(|| unmodeled("a weak and a strong access"));
            }
        }
        let uses = ledger.residual.entry(span.storage).or_default();
        let overlapping = uses
            .range(..span.end)
            .rev()
            .take_while(|(_, u)| u.end > span.start)
            .map(|(s, u)| (*s, *u))
            .collect::<Vec<_>>();
        for (_, used) in &overlapping {
            let foreign_write = used.written_by.is_some_and(|c| c != cluster);
            let foreign_read = used.read_elsewhere || used.read_by.is_some_and(|c| c != cluster);
            if foreign_write || (write && foreign_read) {
                note.get_or_insert_with(|| unmodeled("weak accesses"));
            }
        }
        let mut merged = ResidualUse { end: span.end, ..Default::default() };
        let mut start = span.start;
        for (s, used) in overlapping {
            start = start.min(s);
            merged.end = merged.end.max(used.end);
            merged.read_by = merged.read_by.or(used.read_by);
            merged.read_elsewhere |= used.read_elsewhere;
            merged.written_by = merged.written_by.or(used.written_by);
            uses.remove(&s);
        }
        if write {
            merged.written_by = Some(cluster);
        } else {
            match merged.read_by {
                None => merged.read_by = Some(cluster),
                Some(c) if c != cluster => merged.read_elsewhere = true,
                _ => {}
            }
        }
        uses.insert(start, merged);
        Ok(note)
    }

    fn residual_conflict(ledger: &Ledger, kind: PermKind, span: &Span, label: &str) -> Result<(), String> {
        if let Some(uses) = ledger.residual.get(&span.storage) {
            for (_, used) in uses.range(..span.end).rev().take_while(|(_, u)| u.end > span.start) {
                if used.written_by.is_some() || kind != PermKind::Read {
                    return Err(format!(
                        "take of {label} ({}): {span} is Residual memory {} outside every Tile",
                        kind_name(kind),
                        if used.written_by.is_some() { "written" } else { "read" }
                    ));
                }
            }
        }
        Ok(())
    }

    pub(super) fn root_give(&self, occurrence: u64, kind: PermKind, spans: &SpanSet, label: &str) -> Result<(), String> {
        let _cost = super::prof::scope(super::prof::Term::Ledger);
        for span in self.blocks(spans) {
            let span = &span;
            let mut ledger = self.shard(span);
            Self::residual_conflict(&ledger, kind, span, label)?;
            ledger.split(span);
            for (start, end, exists) in ledger.segments(span) {
                let runs = ledger.runs.entry(span.storage).or_default();
                if !exists {
                    runs.insert(start, Run {
                        end,
                        epoch: 1,
                        mode: kind,
                        root: None,
                        shares: { let mut s = Shares::default(); s.add_pending(occurrence); s },
                        launcher_voucher: Cow::default(),
                        launcher_held: Cow::default(),
                        held_after: Cow::default(),
                    });
                    continue;
                }
                let run = runs.get_mut(&start).expect("segment run");
                if run.shares.pending_in(&[occurrence]) > 0 {
                    continue;
                }
                if shared(kind) && run.mode == kind && run.root == Some(kind) {
                    run.shares.add_pending(occurrence);
                    continue;
                }
                // Init gives of another occurrence issued the same shared kind and nothing has taken them yet: the
                // launch hands each initially complete reader barrier its own share of never-written bytes (two
                // readers that release one buffer on two barriers). A W recovery needs every share.
                let pristine = run.epoch == 1 && run.root.is_none() && run.shares.held_count == 0 && run.shares.deposits.len() == 0;
                if shared(kind) && run.mode == kind && pristine {
                    run.shares.add_pending(occurrence);
                    continue;
                }
                return Err(format!(
                    "init give of {label} ({}): bytes {}#{}[{start}, {end}) were already issued ({} {} shares)",
                    kind_name(kind), span.storage.0, span.storage.1, run.shares.len(), kind_name(run.mode)
                ));
            }
            ledger.merge(span);
        }
        Ok(())
    }

    /// Every give of `occurrence` is placed: the shares minted after it are ordinary held shares now (`Run::held_after`).
    pub(super) fn occurrence_placed(&self, occurrence: u64, spans: &SpanSet) {
        if !self.any_held_after.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        for span in self.blocks(spans) {
            let span = &span;
            let mut ledger = self.shard(span);
            let Some(runs) = ledger.runs.get_mut(&span.storage) else { continue };
            for (_, run) in runs.range_mut(..span.end).rev() {
                if run.end <= span.start {
                    break;
                }
                if run.held_after.iter().any(|(_, o)| *o == occurrence) {
                    run.held_after.retain(|(_, o)| *o != occurrence);
                }
            }
            ledger.merge(span);
        }
    }

    /// `further`: a further naming of the bytes by a record of the same give site, which releases only a share the
    /// instance still holds.
    pub(super) fn occurrence_give(&self, instance: u64, occurrence: u64, kind: PermKind, spans: &SpanSet, label: &str, further: bool) -> Result<(), String> {
        let _cost = super::prof::scope(super::prof::Term::Ledger);
        // Every give of a handoff reaches the ledger when the handoff finalizes, under its lock, before any take of
        // it does (`finalize_if_ready`; a take before that is pending until `settle_takes`), so the first take's
        // batch is the handoff's every give in each delivery order (`occurrence_take`).
        if self.voucher_stripe(occurrence).contains_key(&occurrence) {
            return Err(format!("give of {label} ({}): handoff {occurrence} was already taken (internal: a give after its batch)", kind_name(kind)));
        }
        for span in self.blocks(spans) {
            let span = &span;
            let mut ledger = self.shard(span);
            ledger.split(span);
            for (start, end, exists) in ledger.segments(span) {
                let run = exists.then(|| ledger.runs.get_mut(&span.storage).and_then(|r| r.get_mut(&start))).flatten();
                let Some(run) = run else {
                    return Err(format!("give of {label} ({}): the Tile does not hold {}#{}[{start}, {end}) (no usable covering permission segment, G1)", kind_name(kind), span.storage.0, span.storage.1));
                };
                // A further naming releases only shares the instance held before this give.
                let after = run.held_after.iter().filter(|(i, o)| *i == instance && *o == occurrence).count();
                if further && run.shares.held.get(&instance).copied().unwrap_or(0) as usize <= after {
                    continue;
                }
                match run.shares.remove_held(instance) {
                    true => {
                        run.shares.add_pending(occurrence);
                        release_launcher_held(run, instance);
                    }
                    false if further => {}
                    false => return Err(format!(
                        "give of {label} ({}): the Tile does not hold {}#{}[{start}, {end}) (no usable covering permission segment, G1; the bytes are {} with {} held, {} pending, {} returned to the Launcher)",
                        kind_name(kind), span.storage.0, span.storage.1, kind_name(run.mode), run.shares.held_count, run.shares.pending_count, run.shares.deposits.len()
                    )),
                }
            }
            ledger.merge(span);
        }
        Ok(())
    }

    pub(super) fn occurrence_take(
        &self,
        instance: u64,
        occurrences: &[u64],
        kind: PermKind,
        spans: &SpanSet,
        label: &str,
        site: u64,
    ) -> Result<u32, String> {
        let _cost = super::prof::scope(super::prof::Term::Ledger);
        let mut epoch = 0;
        for span in self.blocks(spans) {
            let span = &span;
            let mut ledger = self.shard(span);
            Self::residual_conflict(&ledger, kind, span, label)?;
            ledger.split(span);
            let mut new_epochs = Vec::new();
            for (start, end, exists) in ledger.segments(span) {
                let fail = |what: String| Err(format!(
                    "take of {label} ({}) from its link: bytes {}#{}[{start}, {end}) {what}",
                    kind_name(kind), span.storage.0, span.storage.1
                ));
                if !exists {
                    return fail("which hold neither a released input nor a current-epoch share voucher".into());
                }
                let run = ledger.runs.get_mut(&span.storage).and_then(|r| r.get_mut(&start)).expect("run");
                if shared(kind) && run.mode == kind {
                    // The first take of the kind consumes the whole batch of inputs the handoff holds and creates one
                    // share; further takes use its voucher (design §3.3). The count after k takes is the same
                    // whichever take is first.
                    if run.shares.remove_pending(occurrences) {
                        while run.shares.remove_pending(occurrences) {}
                        run.shares.add_held(instance);
                        self.vouch(occurrences, span.storage, start, end, run.epoch, kind);
                        self.note_taker(occurrences, instance, span.storage, start, end, run.epoch, site);
                        continue;
                    }
                    if self.vouched(occurrences, span.storage, start, end, run.epoch, kind) || run.root == Some(kind) {
                        if !self.taken_by_other_site(occurrences, instance, span.storage, start, end, run.epoch, site) {
                            run.shares.add_held(instance);
                            self.note_taker(occurrences, instance, span.storage, start, end, run.epoch, site);
                        }
                        continue;
                    }
                    return fail("have no given share or voucher in it".into());
                }
                // A W take collects every live share: the ones given to it, and the ones the taking instance holds
                // itself (its own earlier takes, in its program order). At least one comes through the handoff.
                let given = run.shares.pending_in(occurrences);
                let own = if kind == PermKind::Write { run.shares.held.get(&instance).copied().unwrap_or(0) as usize } else { 0 };
                if given == 0 || given + own != run.shares.len() {
                    let holders = run.shares.holders().into_iter().map(|i| format!("{{tile {i}}}")).collect::<Vec<_>>();
                    let (held, deposited) = (run.shares.held_count, run.shares.deposits.len());
                    return fail(format!(
                        "have {} live {} shares of which {given} are given to it ({held} held by Tiles [{}], {own} of them by the taker, {deposited} returned to the Launcher, {} given to other links); {} needs every share",
                        run.shares.len(), kind_name(run.mode), holders.join(", "), run.shares.len() - given - held - deposited, kind_name(kind)
                    ));
                }
                run.epoch += 1;
                run.mode = kind;
                run.root = None;
                if shared(kind) {
                    self.vouch(occurrences, span.storage, start, end, run.epoch, kind);
                    self.note_taker(occurrences, instance, span.storage, start, end, run.epoch, site);
                }
                new_epochs.push((start, end));
                run.launcher_voucher.clear();
                run.launcher_held.clear();
                run.held_after.clear();
                run.shares = Shares::held_by(instance);
            }
            ledger.clear_appended(span.storage, &new_epochs);
            ledger.merge(span);
            epoch = epoch.max(latest_epoch(&ledger, span));
        }
        Ok(epoch)
    }
}

#[cfg(test)]
mod tests {
    use super::Appended;

    #[test]
    fn appended_matches_a_list() {
        let mut seed = 7_u64;
        let mut next = |m: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) % m) as usize
        };
        for _ in 0..300 {
            let mut index = Appended::default();
            let mut list: Vec<(usize, usize, u64)> = Vec::new();
            for _ in 0..60 {
                let lo = next(200);
                let hi = lo + 1 + next(24);
                match next(3) {
                    0 => {
                        let mut kept = Vec::new();
                        for &(s, e, i) in &list {
                            if s < lo {
                                kept.push((s, e.min(lo), i));
                            }
                            if e > hi {
                                kept.push((s.max(hi), e, i));
                            }
                            if e <= lo || s >= hi {
                                kept.pop();
                                kept.push((s, e, i));
                            }
                        }
                        list = kept;
                        index.clear(lo, hi);
                    }
                    _ => {
                        let instance = next(3) as u64;
                        list.push((lo, hi, instance));
                        index.insert(lo, hi, instance);
                    }
                }
                let (qlo, qhi, me) = (next(200), 0, next(3) as u64);
                let qhi = qlo + 1 + qhi + next(30);
                let want = list.iter().any(|&(s, e, i)| i != me && s < qhi && qlo < e);
                let got = index.overlapping(qlo, qhi).any(|(_, i, _)| i != me);
                assert_eq!(got, want, "{list:?} {qlo} {qhi} {me}");
            }
        }
    }
}

#[cfg(test)]
mod deposit_tests {
    use super::*;

    #[test]
    fn covering_is_the_first_covering_deposit() {
        let mut seed = 11_u64;
        let mut next = |m: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % m
        };
        for _ in 0..300 {
            let mut deposits = Deposits::default();
            let mut returns: Vec<Givers> = Vec::new();
            for _ in 0..60 {
                match next(5) {
                    0 | 1 => {
                        let givers: Givers = Arc::new(Mutex::new(
                            (0..1 + next(3)).map(|_| (next(2) as usize, next(4) as u8)).collect(),
                        ));
                        returns.push(Arc::clone(&givers));
                        deposits.push(givers);
                    }
                    2 if !returns.is_empty() => {
                        let givers = Arc::clone(&returns[next(returns.len() as u64) as usize]);
                        deposits.push(givers);
                    }
                    3 if !returns.is_empty() => {
                        let givers = Arc::clone(&returns[next(returns.len() as u64) as usize]);
                        let thread = (next(2) as usize, next(4) as u8);
                        givers.lock().unwrap().insert(thread);
                        deposits.joined(&givers, &[thread]);
                    }
                    _ if deposits.len() > 0 => {
                        let index = next(deposits.len() as u64) as usize;
                        deposits.swap_remove(index);
                    }
                    _ => {}
                }
                let takers = (0..1 + next(2)).map(|_| (next(2) as usize, next(4) as u8)).collect::<Vec<_>>();
                let covers = |g: &Givers| {
                    let g = g.lock().unwrap();
                    takers.iter().all(|t| g.contains(t))
                };
                assert_eq!(deposits.covering(&takers, covers), deposits.iter().position(covers));
            }
        }
    }
}

#[cfg(test)]
mod matching_tests {
    use super::*;
    use crate::PhysicalAccessSpace;

    fn spans() -> SpanSet {
        SpanSet::from_spans([Span { storage: (PhysicalAccessSpace::Shared, 0), start: 0, end: 8 }])
    }

    fn left(inter: &Inter) -> (usize, usize) {
        let s = spans();
        let span = inter.blocks(&s).next().unwrap();
        let ledger = inter.shard(&span);
        let run = ledger.runs[&span.storage].values().next().unwrap();
        (run.shares.len(), run.shares.deposits.len())
    }

    #[derive(Clone, Debug)]
    enum Event {
        Join(usize, usize),
        Retake(usize, usize),
    }

    /// Returns of R bytes by thread sets (some threads joining a return late), then single-thread retakes (some later
    /// participants): the returns left over, the shares and a W take's check are the same in every causal order, and
    /// the returns left are those no retaking thread returned.
    #[test]
    fn retakes_match_returns_in_every_order() {
        retakes_match_returns(false);
    }

    /// The same from the root (bytes no take wrote): returns only bound the share count.
    #[test]
    fn root_retakes_match_returns_in_every_order() {
        retakes_match_returns(true);
    }

    fn retakes_match_returns(root: bool) {
        let mut seed = 7_u64;
        let mut next = |m: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % m
        };
        let mut failures = Vec::new();
        for case in 0..400 {
            let threads = 2 + next(4) as usize;
            let k = 1 + next(4) as usize;
            // Each return: a first giver, its threads at the give, and threads joining later.
            let mut returns: Vec<(usize, BTreeSet<usize>, Vec<usize>)> = Vec::new();
            for _ in 0..k {
                let first = next(threads as u64) as usize;
                let mut at_give = BTreeSet::from([first]);
                let mut late = Vec::new();
                for t in 0..threads {
                    if t != first {
                        match next(3) {
                            0 => {
                                at_give.insert(t);
                            }
                            1 => late.push(t),
                            _ => {}
                        }
                    }
                }
                returns.push((first, at_give, late));
            }
            let retakers: Vec<usize> = (0..1 + next(4)).map(|_| next(threads as u64) as usize).collect();
            // Some take backs are later participants of a take (they join its share: no new share).
            let joins: Vec<bool> = retakers.iter().map(|_| next(3) == 0).collect();
            let finals: Vec<BTreeSet<usize>> =
                returns.iter().map(|(_, at, late)| at.iter().chain(late).copied().collect()).collect();
            // Absorbed: every return one of the retaking threads returned (C4).
            let left_returns: Vec<&BTreeSet<usize>> = finals.iter().filter(|f| !retakers.iter().any(|t| f.contains(t))).collect();
            let want = left_returns.len();
            let mut seen = BTreeSet::new();
            for _ in 0..12 {
                // A causal order: a thread's join precedes its own retakes.
                let mut pending: Vec<Event> = returns
                    .iter()
                    .enumerate()
                    .flat_map(|(r, (_, _, late))| late.iter().map(move |&t| Event::Join(r, t)))
                    .chain(retakers.iter().enumerate().map(|(j, &t)| Event::Retake(j, t)))
                    .collect();
                let mut order = Vec::new();
                while !pending.is_empty() {
                    let ready: Vec<usize> = (0..pending.len())
                        .filter(|&i| match pending[i] {
                            Event::Join(..) => true,
                            Event::Retake(_, t) => !pending.iter().any(|e| matches!(e, Event::Join(_, u) if *u == t)),
                        })
                        .collect();
                    let pick = ready[next(ready.len() as u64) as usize];
                    order.push(pending.remove(pick));
                }
                let inter = Inter::new([((PhysicalAccessSpace::Shared, 0), 64)]);
                let s = spans();
                let all: Givers = Arc::new(Mutex::new((0..threads).map(|t| (t, 0u8)).collect()));
                if !root {
                    inter.launcher_take(1, &[(0, 0)], PermKind::Write, &s, "d", 0, &[]).unwrap();
                    inter.launcher_give(1, PermKind::Write, &s, &all, "d").unwrap();
                }
                // Every returning instance takes before any returns (each a further share), then each returns.
                for (r, (first, _, _)) in returns.iter().enumerate() {
                    inter.launcher_take(10 + r as u64, &[(*first, 0)], PermKind::Read, &s, "d", 0, &[]).unwrap();
                }
                let mut givers = Vec::new();
                for (r, (_, at, _)) in returns.iter().enumerate() {
                    let g: Givers = Arc::new(Mutex::new(at.iter().map(|&t| (t, 0u8)).collect()));
                    inter.launcher_give(10 + r as u64, PermKind::Read, &s, &g, "d").unwrap();
                    givers.push(g);
                }
                for (i, event) in order.iter().enumerate() {
                    match *event {
                        Event::Join(r, t) => {
                            givers[r].lock().unwrap().insert((t, 0));
                            inter.deposit_joined(&s, &givers[r], &[(t, 0)]);
                        }
                        Event::Retake(j, t) if joins[j] => {
                            inter.launcher_join(&[(t, 0)], &[(t, 0)], PermKind::Read, &s, "d").unwrap();
                        }
                        Event::Retake(_, t) => {
                            inter.launcher_take(100 + i as u64, &[(t, 0)], PermKind::Read, &s, "d", 0, &[]).unwrap();
                        }
                    }
                }
                let (shares, deposits) = left(&inter);
                // A W take by thread set T: some maximum matching leaves only returns of every thread of T.
                let covered: Vec<bool> = (0..threads)
                    .map(|t| {
                        let span = inter.blocks(&s).next().unwrap();
                        let ledger = inter.shard(&span);
                        let run = ledger.runs[&span.storage].values().next().unwrap();
                        run.shares.deposits.iter().all(|g| g.waited().contains(&(t, 0)))
                    })
                    .collect();
                for (t, &got) in covered.iter().enumerate() {
                    let can = left_returns.iter().all(|f| f.contains(&t));
                    if got != can {
                        failures.push(format!("case {case}: cover of thread {t}: {got}, want {can} at order {order:?}: returns {returns:?} retakers {retakers:?}"));
                    }
                }
                seen.insert((shares, deposits, covered));
                if deposits != want {
                    failures.push(format!("case {case}: deposits left {deposits}, want {want} at order {order:?}: returns {returns:?} retakers {retakers:?}"));
                    break;
                }
                if seen.len() > 1 {
                    failures.push(format!("case {case}: order-dependent {seen:?} at order {order:?}: returns {returns:?} retakers {retakers:?}"));
                    break;
                }
            }
        }
        assert!(failures.is_empty(), "{} failures, first: {:?}", failures.len(), &failures[..failures.len().min(4)]);
    }
}
