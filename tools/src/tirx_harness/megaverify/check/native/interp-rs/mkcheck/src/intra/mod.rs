//! An instance's clocks, race shadow and access records never leave this
//! module: nothing of them is read by another instance or put into a token.
//!
//! TCGEN order of Tensor Memory is not generic happens-before: a lane's TCGEN
//! view is extended by a direct wait, or by
//! `tcgen05.fence::before_thread_sync` in the observing lane, a
//! synchronization, and `tcgen05.fence::after_thread_sync` in the receiving
//! lane (PTX 9.7.18.6.3). A conflicting pair of a generic and an async-proxy
//! access needs a `fence.proxy.async` after the earlier access in its lane,
//! or in the later lane after it observed the earlier access.

mod access;
mod attribution;
mod clock;
mod give;
mod holds;
mod issue;
mod proxy;
mod replay;
mod shadow;
mod sync;
mod take;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::fasthash::{self, HashMap, HashSet};
use super::pipeline;
use super::prof::{self, Waited};

use crate::{MemoryScope, PermKind, PhysicalAccessKind, PhysicalAccessSpace, PhysicalBarrierId, TcgenOp, WarpMask};

use super::cert::SyncObject;
use super::inter::Givers;
use super::region::{kind_name, Run, Span, SpanSet, StorageKey};

use attribution::*;
use clock::*;
use holds::*;
use proxy::*;
use shadow::*;

pub(super) use clock::FenceSpace;
pub(super) use holds::{Appends, HoldIndex, NewHold};
pub(super) use issue::READ_HELD;
pub(super) use proxy::{tm_thread, FenceFact, Owers, Pending, ProxyTag, ProxyTags, ThreadFences, TmThreads};
pub(super) use replay::{Origin, SyncLog, SyncOp};
pub(super) use shadow::TCGEN_EXEMPT;

type Participant = u32;

pub(super) const WARP_ACTOR: u8 = u8::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) enum Family {
    Payload,
    BulkRead,
    BulkWrite,
    CpAsync,
    TcgenCommit,
    TcgenLd,
    TcgenSt,
}

impl Family {
    pub(super) fn ptx(self) -> &'static str {
        match self {
            Family::Payload => "TMA/bulk-async payload",
            Family::BulkRead => "bulk-async source read",
            Family::BulkWrite => "bulk-async destination write",
            Family::CpAsync => "cp.async",
            Family::TcgenCommit => "tcgen05.mma/cp/shift",
            Family::TcgenLd => "tcgen05.ld",
            Family::TcgenSt => "tcgen05.st",
        }
    }

    /// Whether completion of this family orders its accesses with later
    /// generic accesses without a proxy fence (bulk-copy completion,
    /// PTX 9.7.10.28.2); TCGEN completion does not (PTX 9.7.18.6.5).
    fn implicit_generic_visibility(self) -> bool {
        matches!(self, Family::Payload | Family::BulkRead | Family::BulkWrite | Family::CpAsync)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct ActorKey {
    pub(super) family: Family,
    pub(super) warp: usize,
    pub(super) lane: u8,
    pub(super) stream: Stream,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) enum Stream {
    Main,
    Writes,
    Barrier(PhysicalBarrierId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Owner {
    Lane(usize, u8),
    Actor(ActorKey),
}

impl Owner {
    fn is_lane_of(&self, warp: usize, lanes: WarpMask) -> bool {
        matches!(*self, Owner::Lane(w, l) if w == warp && lanes.contains(l as usize))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GiveCompletion {
    Thread,
    Target,
    Commit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp {
    p: Participant,
    e: u32,
    s: u64,
    op: Option<TcgenOp>,
    operand: u8,
}

const NO_OPERAND: u8 = u8::MAX;

/// A lane's position in its instance at a Counter word event (C-reset-order).
#[derive(Clone, Copy, Debug)]
pub(crate) struct WordStamp(Stamp);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AccessClass {
    Read,
    Write,
    Atomic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Proxy {
    Generic,
    Async,
    TensorMap,
}

impl Proxy {
    pub(super) fn of(proxy: numsim_core::program::Proxy) -> Self {
        use numsim_core::program::Proxy as P;
        match proxy {
            P::Generic | P::ReadOnly => Proxy::Generic,
            P::Async | P::Tcgen => Proxy::Async,
            P::TensorMap => Proxy::TensorMap,
        }
    }
}

/// `wide`: cluster scope or wider, which includes every thread of an instance (an instance lives in one cluster).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Strong {
    pub(super) wide: bool,
    pub(super) cta: u16,
}

#[derive(Clone, Debug)]
pub(super) enum Coverage {
    Thread,
    Commit { actor: ActorKey, epoch: u32 },
    Target(Vec<(ActorKey, u32)>),
}

pub(super) const TENSORMAP_IN_FLIGHT: &str =
    "a TensorMap descriptor is given or modified before a TMA that reads it is observed complete (PTX ISA 9.7.9.26.1: undefined behavior; accepted)";

/// W-scope (user, 2026-11-21): an mbarrier arrive and the wait observing it in different CTAs of a cluster, one of them
/// at `.cta` scope: accepted as synchronization.
pub(super) const SCOPE_CTA: &str =
    "an mbarrier arrive and wait in different CTAs of a cluster synchronize at .cta scope (accepted: W-scope)";

/// W-tcgen (user, 2026-11-21/23): tcgen05 work whose completion reaches a thread through synchronization (a commit's
/// barrier, `tcgen05.wait::ld/st`) without `tcgen05.fence::before_thread_sync` / `after_thread_sync`. A missing
/// wait stays an error.
pub(super) const TCGEN_UNFENCED: &str =
    "tcgen05 work synchronized without tcgen05.fence::before_thread_sync / after_thread_sync (PTX ISA 9.7.17.6.4; accepted: W-tcgen)";

pub(super) enum Fault {
    Error(String),
    Incomplete(String),
}

/// One take or give event of an instance: lanes of the instance at the same marker, handoff and round take part in
/// the same event. The round is a property of each lane's own program (`Instance::round_parts`) or of the take's
/// wait, never of which participant was delivered first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct EventKey {
    pub(super) site: u64,
    pub(super) link: u64,
    pub(super) handoff: i64,
    pub(super) lanes: Option<WarpMask>,
    pub(super) round: u64,
    /// A link take's wait: its round is the generation this barrier completed.
    pub(super) waited: Option<SyncObject>,
    /// Of the takes at one site behind one wait, the n-th (`Instance::waited_take`).
    pub(super) nth: u32,
}

impl EventKey {
    pub(super) fn new(marker: &crate::MkMarkerEffect, handoff: i64) -> Self {
        Self { site: marker.marker_site().unwrap_or(0), link: marker.link().unwrap_or(0), handoff, lanes: None, round: 0, waited: None, nth: 0 }
    }

    pub(super) fn waited(self, barrier: SyncObject, generation: u64) -> Self {
        Self { round: generation, waited: Some(barrier), ..self }
    }
}

pub(super) type AsyncAccess = (PhysicalAccessKind, Proxy, SpanSet);

/// The Launcher returns `Instance::launcher_returns` keeps, indexed by their bytes and by their event.
#[derive(Default)]
pub(super) struct Returns {
    slots: Vec<Option<(EventKey, SpanSet, Vec<(Participant, u32)>)>>,
    free: Vec<usize>,
    index: HoldIndex,
    by_event: HashMap<EventKey, Vec<usize>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct SyncKey {
    pub(super) object: SyncObject,
    pub(super) class: u64,
    pub(super) generation: u64,
}

/// A lane's exit from the instance: its position in its warp's program, and its clock, exports and sequence then.
struct Exit {
    at: u64,
    clock: LaneClock,
    exports: usize,
    seq: u64,
}

pub(super) struct Instance {
    pub(super) label: Arc<str>,
    residual: bool,
    lanes: HashMap<(usize, u8), Participant>,
    actors: HashMap<ActorKey, Participant>,
    owners: Vec<Owner>,
    clocks: Vec<LaneClock>,
    states: Vec<LaneState>,
    actor_states: HashMap<Participant, ActorState>,
    inside: Vec<bool>,
    holds: Holds,
    pub(super) tally: [u64; 4],
    /// Bytes some take seeded a requirement into (never shrinks): their reads take the per-byte path, whose cells
    /// carry it.
    seeded_index: HoldIndex,
    seeded_count: usize,
    shadow: Shadow,
    dry: bool,
    pub(super) warnings: Vec<(&'static str, String)>,
    /// Sites per warning kind (`warnings` keeps the first of each).
    pub(super) warning_counts: HashMap<&'static str, usize>,
    tcgen_issues: HashMap<(Participant, u32), Box<[Participant]>>,
    /// The epochs of `tcgen_issues` per actor.
    tcgen_issued: HashMap<Participant, BTreeSet<u32>>,
    /// W-tcgen: (tcgen05.ld/st actor, lane) -> the prefix of the lane's last `tcgen05.wait::ld/st`, and (completed
    /// prefix, the lane's clock epoch) at each of its waits that is the first to complete an issue of `tcgen_issues`,
    /// oldest first (`observe_actor_upto`). A wait completes only the lane's own part of a warp-collective operation
    /// (H7).
    tcgen_waited: HashMap<(Participant, Participant), (u32, Vec<(u32, u32)>)>,
    /// W-tcgen: carried tcgen05 work (actor, epoch) whose completion a giver observed without
    /// `fence::before_thread_sync` (`Pending::unfenced`).
    tcgen_unfenced: HashSet<(Participant, u32)>,
    tm: Arc<TmThreads>,
    fences: Arc<ThreadFences>,
    /// Per take set (`seed_sets`), who pays its requirements on the giving side (`ProxyTags::3`).
    debts: HashMap<usize, Vec<(SpanSet, Option<Owers>)>>,
    given: HashMap<EventKey, Vec<GivenRecord>>,
    pipelines: super::pipeline::Pipelines,
    takes: HashMap<EventKey, (Vec<u64>, Vec<Participant>, usize, usize, SpanSet)>,
    /// Per take, the bytes it holds a share of for each naming (`NewHold::copy`).
    take_copies: HashMap<EventKey, Vec<SpanSet>>,
    unsettled: HashMap<u64, SpanSet>,
    /// The holds of each pending take, which learn their epoch when it settles.
    unsettled_holds: HashMap<u64, Vec<u64>>,
    /// A pending take's takers (`seed_sets` index), for what it inherits when it settles (`settle_inherited`).
    pending_takers: HashMap<u64, usize>,
    /// Shares a give released here whose ledger give is not placed yet: (occurrence, hold id, whether a root share,
    /// kind, bytes, the give's lanes). The ledger counts them as held until then (`giving_root_shares`,
    /// `inter::launcher_take`, `check_collected`).
    committed: Vec<(u64, u64, bool, PermKind, SpanSet, Vec<Participant>)>,
    /// Per pending take: the handoff it takes, and the accesses ordered after it (`note_under`).
    pending_handoffs: HashMap<u64, (u64, Vec<(Participant, u32, u64)>)>,
    give_after: HashMap<u64, Vec<(SpanSet, Vec<u64>)>>,
    moved: HashMap<u64, Vec<u64>>,
    released_givers: HashMap<u64, Vec<Arc<Snapshot>>>,
    /// Per hold id, what link gives released of its share: the bytes and the givers (`retook`).
    link_gives: HashMap<u64, Vec<(SpanSet, Arc<Vec<Arc<Snapshot>>>)>>,
    /// Every exit of a lane, in delivery order of its warp (`exit_snapshot`).
    exits: HashMap<Participant, Vec<Exit>>,
    /// Per handoff, the bytes a link give named that the instance did not hold yet (`note_uncovered`).
    give_uncovered: HashMap<u64, SpanSet>,
    /// A commit's completion follows the lane's last commit-tracked TCGEN
    /// issue, so it releases what the lane did before it (the acquisitions
    /// the work carries), not later.
    last_commit_issue: HashMap<Participant, (LaneClock, u64)>,
    last_payload_issue: HashMap<Participant, (LaneClock, u64)>,
    target_claimed: HashMap<ActorKey, u32>,
    unclaimed_writes: HashMap<ActorKey, SpanSet>,
    relaxed_epochs: HashMap<ActorKey, Vec<u32>>,
    /// Relaxed explicit complete_tx payloads no target give claimed yet, in issue order.
    relaxed_unclaimed: Vec<(ActorKey, u32)>,
    unsettled_accesses: Vec<Deferred>,
    unsettled_races: Vec<UnsettledRace>,
    next_hold: u64,
    seed_sets: Vec<Vec<Stamp>>,
    seeds: std::cell::RefCell<SeedGroups>,
    observed: Vec<Vec<(Pending, SpanSet)>>,
    syncs: HashMap<SyncKey, PendingSync>,
    sync_caches: SyncCaches,
    /// APPEND writes and atomics: (bytes, the access's record key, `Record::holds`), so a release takes only those
    /// under the holds it releases (`attribution`).
    append_written: Vec<AppendUse>,
    append_atomic: Vec<AppendUse>,
    attribution: Attribution,
    /// The parts the last `release` released (`take_append_writes`).
    last_released: Vec<ReleasedPart>,
    /// Per warp and (site, link, handoff): how many of its own events each lane has made there, lanes grouped by count.
    rounds: HashMap<(usize, u64, u64, i64), Vec<(WarpMask, u64)>>,
    pub(super) runs_visited: u64,
    /// E1 (`replay`): the cluster's synchronization log, the next entry to apply, and the warps of the lanes.
    log: Option<Arc<SyncLog>>,
    cursor: u64,
    created: u64,
    warps: Vec<usize>,
    /// Per lane not yet a participant: the clock and tcgen05 exports of the last rendezvous it joined with
    /// participants (`replay::join_history`).
    prejoin: HashMap<(usize, u8), (Arc<Vec<u32>>, View)>,
    /// Returns to the Launcher: the event, its bytes and each giver's point (`launcher_retake_ordered`).
    launcher_returns: Returns,
    /// Per lane: the holds on Tensor Memory it took whose next tcgen05 issues are recorded (`tcgen_after`).
    tcgen_waiting: HashMap<Participant, Vec<u64>>,
}

fn describe(class: AccessClass) -> &'static str {
    match class {
        AccessClass::Read => "read",
        AccessClass::Write => "write",
        AccessClass::Atomic => "atomic",
    }
}

fn class_of(kind: PhysicalAccessKind) -> AccessClass {
    match kind {
        PhysicalAccessKind::Read => AccessClass::Read,
        PhysicalAccessKind::Write => AccessClass::Write,
        PhysicalAccessKind::AtomicReadModifyWrite => AccessClass::Atomic,
    }
}

struct Order<'a> {
    owners: &'a [Owner],
    clocks: &'a [LaneClock],
    states: &'a [LaneState],
}

impl Order<'_> {
    #[inline]
    fn ordered(&self, earlier: Stamp, later: Participant) -> bool {
        earlier.p == later || self.clocks[later as usize].get(earlier.p, later) >= earlier.e
    }

    #[inline]
    fn tcgen_ordered(&self, earlier: Stamp, later: Participant) -> bool {
        match self.owners[earlier.p as usize] {
            Owner::Lane(..) => self.ordered(earlier, later),
            Owner::Actor(_) => self.states[later as usize].tcgen.get(&earlier.p).copied().unwrap_or(0) >= earlier.e,
        }
    }

    #[inline]
    fn fenced_in_epoch(&self, stamp: Stamp, storage: StorageKey) -> bool {
        self.fenced_until(stamp, stamp.e, storage)
    }

    #[inline]
    fn fenced_before(&self, stamp: Stamp, later: Participant, storage: StorageKey) -> bool {
        self.fenced_until(stamp, self.clocks[later as usize].get(stamp.p, later), storage)
    }

    /// A fence of `stamp`'s lane after `stamp`, in an epoch up to `last`, covering `storage`. The fences are in epoch
    /// order; one entry per (epoch, space) holds its last seq, so within `stamp`'s own epoch the seq decides.
    fn fenced_until(&self, stamp: Stamp, last: u32, storage: StorageKey) -> bool {
        if !matches!(self.owners[stamp.p as usize], Owner::Lane(..)) || last < stamp.e {
            return false;
        }
        let fences = &self.states[stamp.p as usize].fences;
        let from = fences.partition_point(|(epoch, _, _)| *epoch < stamp.e);
        fences[from..]
            .iter()
            .take_while(|(epoch, _, _)| *epoch <= last)
            .any(|(epoch, seq, space)| (*epoch > stamp.e || *seq > stamp.s) && space.covers(storage))
    }

    fn name(&self, p: Participant) -> String {
        match self.owners[p as usize] {
            Owner::Lane(warp, lane) => format!("warp {warp} lane {lane}"),
            Owner::Actor(actor) if actor.lane == WARP_ACTOR => format!("{} work issued by warp {}", actor.family.ptx(), actor.warp),
            Owner::Actor(actor) => format!("{} work issued by warp {} lane {}", actor.family.ptx(), actor.warp, actor.lane),
        }
    }
}

impl Instance {
    #[inline]
    fn view(&self) -> Order<'_> {
        Order { owners: &self.owners, clocks: &self.clocks, states: &self.states }
    }

    pub(super) fn new(label: Arc<str>, residual: bool, tm: Arc<TmThreads>, fences: Arc<ThreadFences>) -> Self {
        Self {
            label,
            residual,
            lanes: HashMap::default(),
            actors: HashMap::default(),
            owners: Vec::new(),
            clocks: Vec::new(),
            states: Vec::new(),
            actor_states: HashMap::default(),
            inside: Vec::new(),
            holds: Holds::default(),
            tally: [0; 4],
            seeded_index: HoldIndex::default(),
            seeded_count: 0,
            shadow: Shadow::default(),
            dry: false,
            warnings: Vec::new(),
            warning_counts: HashMap::default(),
            tcgen_issues: HashMap::default(),
            tcgen_issued: HashMap::default(),
            tcgen_waited: HashMap::default(),
            tcgen_unfenced: HashSet::default(),
            tm,
            fences,
            debts: HashMap::default(),
            given: HashMap::default(),
            pipelines: Default::default(),
            takes: HashMap::default(),
            take_copies: HashMap::default(),
            unsettled: HashMap::default(),
            unsettled_holds: HashMap::default(),
            pending_takers: HashMap::default(),
            committed: Vec::new(),
            pending_handoffs: HashMap::default(),
            give_after: HashMap::default(),
            moved: HashMap::default(),
            released_givers: HashMap::default(),
            exits: HashMap::default(),
            give_uncovered: HashMap::default(),
            last_commit_issue: HashMap::default(),
            last_payload_issue: HashMap::default(),
            target_claimed: HashMap::default(),
            unclaimed_writes: HashMap::default(),
            relaxed_epochs: HashMap::default(),
            relaxed_unclaimed: Vec::new(),
            unsettled_accesses: Vec::new(),
            unsettled_races: Vec::new(),
            seed_sets: Vec::new(),
            seeds: Default::default(),
            observed: Vec::new(),
            next_hold: 0,
            syncs: HashMap::default(),
            sync_caches: SyncCaches::default(),
            append_written: Vec::new(),
            append_atomic: Vec::new(),
            last_released: Vec::new(),
            attribution: Attribution::default(),
            rounds: HashMap::default(),
            runs_visited: 0,
            log: None,
            cursor: 0,
            created: 0,
            warps: Vec::new(),
            prejoin: HashMap::default(),
            launcher_returns: Returns::default(),
            link_gives: HashMap::default(),
            tcgen_waiting: HashMap::default(),
        }
    }

    /// The lanes of `mask` grouped by their own count of events at `key`'s marker and handoff, in each lane's
    /// program order: the n-th event of every lane is one event, whichever lane is delivered first.
    pub(super) fn round_parts(&mut self, key: EventKey, warp: usize, mask: WarpMask) -> Vec<(WarpMask, EventKey)> {
        for lane in mask {
            self.lane(warp, lane);
        }
        // The warp's lanes grouped by their count (lanes of a warp usually count alike); a lane in no group has none.
        let groups = self.rounds.entry((warp, key.site, key.link, key.handoff)).or_default();
        let mut parts: Vec<(WarpMask, EventKey)> = Vec::new();
        let mut next: Vec<(WarpMask, u64)> = Vec::with_capacity(groups.len() + 1);
        let add = |next: &mut Vec<(WarpMask, u64)>, lanes: WarpMask, count: u64| match next.iter_mut().find(|(_, c)| *c == count) {
            Some((m, _)) => *m = m.or(lanes),
            None => next.push((lanes, count)),
        };
        let mut fresh = mask;
        for &(lanes, count) in groups.iter() {
            let hit = lanes.and(mask);
            add(&mut next, lanes.and_not(mask), count);
            if !hit.is_empty() {
                parts.push((hit, EventKey { round: count, ..key }));
                add(&mut next, hit, count + 1);
            }
            fresh = fresh.and_not(lanes);
        }
        if !fresh.is_empty() {
            parts.push((fresh, EventKey { round: 0, ..key }));
            add(&mut next, fresh, 1);
        }
        next.retain(|(lanes, _)| !lanes.is_empty());
        *groups = next;
        // In the order of each part's first lane.
        parts.sort_by_key(|(lanes, _)| lanes.first());
        parts
    }

    fn name(&self, p: Participant) -> String {
        self.view().name(p)
    }

    fn add(&mut self, owner: Owner) -> Participant {
        let p = self.owners.len() as Participant;
        // Instances are kept to the end of the launch: per-participant vectors grow by an eighth, not double.
        if self.owners.len() == self.owners.capacity() {
            let more = (self.owners.len() / 8).max(4);
            self.owners.reserve_exact(more);
            self.clocks.reserve_exact(more);
            self.states.reserve_exact(more);
            self.inside.reserve_exact(more);
        }
        self.owners.push(owner);
        self.clocks.push(LaneClock::new());
        self.states.push(LaneState::default());
        self.inside.push(false);
        p
    }

    fn lane(&mut self, warp: usize, lane: usize) -> Participant {
        if let Some(p) = self.lanes.get(&(warp, lane as u8)) {
            return *p;
        }
        let p = self.add(Owner::Lane(warp, lane as u8));
        self.lanes.insert((warp, lane as u8), p);
        if !self.warps.contains(&warp) {
            self.warps.push(warp);
        }
        p
    }

    fn actor(&mut self, key: ActorKey) -> Participant {
        if let Some(p) = self.actors.get(&key) {
            return *p;
        }
        let p = self.add(Owner::Actor(key));
        self.actors.insert(key, p);
        self.actor_states.insert(p, ActorState::default());
        p
    }

    #[inline]
    fn participant(&self, warp: usize, lane: usize) -> Option<Participant> {
        self.lanes.get(&(warp, lane as u8)).copied()
    }

    fn participants(&self, warp: usize, mask: WarpMask) -> Vec<Participant> {
        mask.into_iter().filter_map(|lane| self.participant(warp, lane)).collect()
    }

    fn stamp(&mut self, p: Participant, op: Option<TcgenOp>) -> Stamp {
        let state = &mut self.states[p as usize];
        state.seq += 1;
        Stamp { p, e: self.clocks[p as usize].own, s: state.seq, op, operand: NO_OPERAND }
    }

    #[inline]
    fn ordered(&self, earlier: Stamp, later: Participant) -> bool {
        self.view().ordered(earlier, later)
    }

    /// The APPEND uses a release of `spans` answers for: on its bytes and under a hold it released (the last
    /// `release`); with no `spans` (launch end), all of them.
    pub(super) fn take_append_writes(&mut self, spans: Option<&SpanSet>) -> Appends {
        let parts = std::mem::take(&mut self.last_released);
        let written = std::mem::take(&mut self.append_written);
        let atomic = std::mem::take(&mut self.append_atomic);
        let take = |list: Vec<AppendUse>| -> (SpanSet, Vec<AppendUse>) {
            let Some(spans) = spans else {
                return (SpanSet::from_spans(list.into_iter().map(|(span, ..)| span)), Vec::new());
            };
            let (mut taken, mut kept) = (Vec::new(), Vec::new());
            for (span, key, holds) in list {
                let ids = parts.iter().filter(|(_, bytes, ..)| bytes.overlaps(&span)).map(|(id, ..)| *id).collect::<Vec<_>>();
                if !spans.overlaps(&span) || !self.attributed_key(key, holds, &ids) {
                    kept.push((span, key, holds));
                    continue;
                }
                let one = SpanSet::from_spans([span]);
                taken.extend(one.intersection(spans).iter());
                kept.extend(one.difference(spans).iter().map(|rest| (rest, key, holds)));
            }
            (SpanSet::from_spans(taken), kept)
        };
        let (writes, written) = take(written);
        let (atomics, atomic) = take(atomic);
        self.append_written = written;
        self.append_atomic = atomic;
        Appends { writes, atomics }
    }

    pub(super) fn census(&self) -> [u64; 10] {
        let runs: usize = self.shadow.classes.values().map(|c| c.live().count()).sum();
        let records: usize = self.shadow.classes.values().flat_map(|c| c.live()).map(|c| c.cell.reads.len() + usize::from(c.cell.write.is_some())).sum();
        let stamps: usize = self.seed_sets.iter().map(|s| s.len()).sum();
        let clock: usize = self.clocks.iter().map(|c| c.base.len()).sum();
        [
            self.owners.len() as u64,
            runs as u64,
            records as u64,
            self.seed_sets.len() as u64,
            stamps as u64,
            self.holds.len() as u64,
            self.takes.len() as u64,
            self.given.len() as u64,
            self.syncs.len() as u64,
            clock as u64,
        ]
    }

    pub(super) fn growth(&self) -> [u64; 12] {
        let classes = self.shadow.classes.values().flat_map(|c| c.live());
        let (mut n, mut runs, mut records) = (0, 0, 0);
        for c in classes {
            n += 1;
            runs += c.spans.runs().len();
            records += c.cell.reads.len() + usize::from(c.cell.write.is_some());
        }
        [
            n as u64,
            runs as u64,
            records as u64,
            self.holds.len() as u64,
            self.holds.iter().map(|h| h.spans.runs().len()).sum::<usize>() as u64,
            self.actor_states.values().map(|a| a.in_flight.len()).sum::<usize>() as u64,
            self.seed_sets.len() as u64,
            self.syncs.len() as u64,
            self.given.values().map(Vec::len).sum::<usize>() as u64,
            self.takes.len() as u64,
            self.unsettled.len() as u64,
            self.owners.len() as u64,
        ]
    }

    pub(super) fn hold_count(&self) -> usize {
        self.holds.len()
    }

    pub(super) fn register(&mut self, warp: usize, mask: WarpMask) {
        let _cost = super::prof::scope(super::prof::Term::IntraEnter);
        for lane in mask {
            self.lane(warp, lane);
        }
    }

    pub(super) fn enter(&mut self, warp: usize, mask: WarpMask) {
        let _cost = super::prof::scope(super::prof::Term::IntraEnter);
        let fresh = WarpMask(mask.into_iter().filter(|&lane| self.participant(warp, lane).is_none()).fold(0, |m, lane| m | 1 << lane));
        for lane in fresh {
            self.lane(warp, lane);
        }
        if !fresh.is_empty() {
            self.join_history(warp, fresh);
        }
        for lane in mask {
            let p = self.lane(warp, lane);
            self.inside[p as usize] = true;
            let count = self.tm_count(tm_thread(warp, lane as u8));
            let state = &mut self.states[p as usize];
            state.tm_marks.push((state.seq, count));
        }
    }

    /// `at`: the exit's position in the warp's program order (`exits`).
    /// `arrivals`: each lane's latest arrival on a handoff before this exit. A lane's previous exit is the answer to
    /// `exit_snapshot` only for an arrival after it: with none since, it gives way to this one (the lane's own steps are
    /// delivered in program order, so its arrivals before this exit are known).
    pub(super) fn exit(&mut self, warp: usize, mask: WarpMask, at: u64, arrivals: &[u64; crate::WARP_SIZE]) {
        let _cost = super::prof::scope(super::prof::Term::IntraEnter);
        for p in self.participants(warp, mask) {
            self.inside[p as usize] = false;
            let state = &self.states[p as usize];
            let exit = Exit { at, clock: self.clocks[p as usize].clone(), exports: state.tcgen_exports.len(), seq: state.seq };
            let lane = match self.owners[p as usize] {
                Owner::Lane(_, lane) => lane as usize,
                Owner::Actor(_) => continue,
            };
            let list = self.exits.entry(p).or_default();
            if list.last().is_some_and(|previous| arrivals[lane] <= previous.at) {
                list.pop();
            }
            list.push(exit);
        }
    }

    /// The lane `p`'s state at its last exit before position `before` of its warp's program, as a releasing giver:
    /// everything it did here precedes its arrival there.
    fn exit_snapshot(&self, p: Participant, before: u64) -> Option<Snapshot> {
        let exit = self.exits.get(&p)?.iter().rev().find(|exit| exit.at < before)?;
        Some(Snapshot {
            me: p,
            clock: exit.clock.clone(),
            exports: exit.exports,
            proxy_fence: Default::default(),
            fence_count: 0,
            releases: true,
            seq: exit.seq,
            captured: false,
        })
    }
}

impl Instance {
    /// Count warnings per kind, keeping the first site of each.
    pub(super) fn note_warnings(&mut self, found: impl IntoIterator<Item = (&'static str, String)>) {
        note_into(&mut self.warnings, &mut self.warning_counts, found);
    }

    /// W-tcgen: every issuing lane of the warp-collective tcgen05.ld/st `access` waited for its part
    /// (`tcgen05.wait::ld/st`) and `reaches(lane, clock epoch at that wait)`.
    fn waited_reaches(&self, access: Stamp, reaches: impl Fn(Participant, u32) -> bool) -> bool {
        self.tcgen_issues.get(&(access.p, access.e)).is_some_and(|lanes| {
            lanes.iter().all(|&lane| {
                // Prefixes ascending: the first that completes the access is the earliest.
                self.tcgen_waited
                    .get(&(access.p, lane))
                    .and_then(|(_, waits)| waits.get(waits.partition_point(|(prefix, _)| *prefix < access.e)))
                    .is_some_and(|&(_, own)| reaches(lane, own))
            })
        })
    }
}

/// Count warnings per kind into `counts`, keeping the first site of each in `warnings`.
pub(super) fn note_into(
    warnings: &mut Vec<(&'static str, String)>,
    counts: &mut HashMap<&'static str, usize>,
    found: impl IntoIterator<Item = (&'static str, String)>,
) {
    for (kind, site) in found {
        let count = counts.entry(kind).or_insert(0);
        if *count == 0 {
            warnings.push((kind, site));
        }
        *count += 1;
    }
}
