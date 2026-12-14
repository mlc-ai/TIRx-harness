//! Each Tile instance checks itself with private clocks (`intra`); between
//! instances only shares move (`inter`), never those clocks or accesses.
//! Constructs not implemented yet are reported incomplete, never clean.


pub(crate) use crate::prof::{timed, Waited, WaitedRw, GENERATION_LOCK_WAIT_US, GLOBAL_LOCK_WAIT_US, STRIPED_LOCK_WAIT_US, UNCLAIMED_LOCK_WAIT_US};
pub(crate) use std::collections::{BTreeMap, BTreeSet};
pub(crate) use crate::fasthash::{HashMap, HashSet};
pub(crate) use std::sync::{Arc, Mutex};

use crate::{AsyncGroupDomain, AsyncTokenId, ClusterBarrierId, DeclaredWordWaitPlan, Domain, CheckFailure, LaunchTopology, MkMarkerEffect, PhysicalAccessSpace, PhysicalBarrierId, PhysicalByteSpan, PhysicalCompletionActionId, WarpMask};

pub(crate) use crate::cert::{Binding, Occurrence, OccurrenceKey, PendingTarget, Release, ScopeCheck, SyncObject};
pub(crate) use crate::events::{lock, lock_final, Entry, Router};
pub(crate) use crate::generation::{GenerationOrder, Issue};
pub(crate) use crate::inter::{Givers, Inter};
pub(crate) use crate::intra::{ActorKey, AsyncAccess, WARP_ACTOR, Coverage, EventKey, Family, Fault, NewHold, Proxy, Stream, SyncKey, SyncOp};
pub(crate) use crate::launcher::{DeferredDeposit, DeferredTake, LaneOwedSet};
pub(crate) use crate::payload::{PayloadRecord, Unclaimed};
pub(crate) use crate::region::{Piece, Resolver, Span, SpanSet};
pub(crate) use crate::report::StateReport;
pub(crate) use crate::report::{Counters, Diagnostics};

/// Striped by key so workers handling different keys do not share a lock.
pub(crate) struct Striped<K, V>(Vec<Mutex<HashMap<K, V>>>);

impl<K: std::hash::Hash + Eq, V> Striped<K, V> {
    pub(crate) fn new() -> Self {
        Self((0..256).map(|_| Mutex::new(HashMap::default())).collect())
    }

    pub(crate) fn stripe(&self, key: &K) -> std::sync::MutexGuard<'_, HashMap<K, V>> {
        timed(&self.0[crate::fasthash::fast_hash(key) as usize % self.0.len()], &STRIPED_LOCK_WAIT_US)
    }

    pub(crate) fn contains(&self, key: &K) -> bool {
        self.stripe(key).contains_key(key)
    }

    pub(crate) fn stripes(&self) -> impl Iterator<Item = std::sync::MutexGuard<'_, HashMap<K, V>>> {
        self.0.iter().map(guard)
    }
}

impl<K: std::hash::Hash + Eq> Striped<K, ()> {
    pub(crate) fn insert(&self, key: K) {
        let mut stripe = self.stripe(&key);
        stripe.insert(key, ());
    }
}

pub(crate) fn tracing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MKCHECK_TRACE").is_some())
}

pub(crate) fn tile_stats() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MKCHECK_TILE_STATS").is_some())
}

/// One slot per warp: only that warp's events touch it.
pub(crate) struct Scopes(Vec<Mutex<Option<Scope>>>);

impl Scopes {
    pub(crate) fn new(warps: usize) -> Self {
        Self((0..warps).map(|_| Mutex::new(None)).collect())
    }

    pub(crate) fn slot(&self, warp: usize) -> std::sync::MutexGuard<'_, Option<Scope>> {
        guard(&self.0[warp])
    }

    pub(crate) fn first_open(&self) -> Option<(usize, Option<String>)> {
        self.0.iter().enumerate().find_map(|(warp, slot)| {
            guard(slot).as_ref().map(|scope| (warp, scope.marker.contract_name().map(str::to_owned)))
        })
    }
}

pub(crate) struct Scope {
    pub(crate) marker: MkMarkerEffect,
    pub(crate) mask: WarpMask,
    pub(crate) give: Option<GiveScope>,
    pub(crate) wait: Option<crate::cert::Wait>,
    pub(crate) word_wait: Option<(crate::PhysicalByteSpan, DeclaredWordWaitPlan)>,
    pub(crate) fence: Option<bool>,
    pub(crate) resets: Vec<(usize, crate::PhysicalByteSpan)>,
    pub(crate) lamport: crate::lamport::LamportScope,
}

pub(crate) struct GiveScope {
    pub(crate) id: u64,
    pub(crate) site: u64,
    /// The give marker's position in the warp's program (`Give::arrival`).
    pub(crate) seq: u64,
    pub(crate) occurrence: Arc<Mutex<Occurrence>>,
    pub(crate) groups: Vec<(Entry, WarpMask, Vec<Piece>)>,
    pub(crate) bound: bool,
}

pub(crate) struct CommitRecord {
    pub(crate) entry: Entry,
    pub(crate) actors: Vec<(ActorKey, u32)>,
    pub(crate) lifetime: Vec<(ActorKey, u32)>,
}

pub(crate) struct BulkRecord {
    /// Per lane: its instance, its read and write actors, and the bytes it writes (as far as resolved).
    pub(crate) lanes: Vec<(usize, Entry, (ActorKey, u32), (ActorKey, u32), SpanSet)>,
}

#[derive(Default)]
pub(crate) struct InitPublication {
    pub(crate) fenced: HashMap<usize, Vec<PhysicalBarrierId>>,
    pub(crate) by_generation: HashMap<(ClusterBarrierId, u64), Vec<PhysicalBarrierId>>,
    pub(crate) published: HashMap<PhysicalBarrierId, Vec<(usize, crate::generation::SyncStamp)>>,
}

#[derive(Clone)]
pub(crate) struct GroupGive {
    pub(crate) occurrence: Arc<Mutex<Occurrence>>,
    pub(crate) entry: Entry,
    pub(crate) pieces: Vec<Piece>,
    pub(crate) reads: Vec<(ActorKey, u32)>,
    pub(crate) writes: Vec<(ActorKey, u32)>,
    /// The bytes the group's copies write (as far as resolved): complete only at its full wait.
    pub(crate) written: SpanSet,
    pub(crate) cta: usize,
    pub(crate) binding: Binding,
    pub(crate) domain: AsyncGroupDomain,
}

pub struct LaunchState {
    pub(crate) topology: LaunchTopology,
    pub(crate) resolver: Resolver,
    pub(crate) router: Router,
    pub(crate) inter: Inter,
    pub(crate) generation: Vec<Mutex<GenerationOrder>>,
    /// Lanes (named barriers) or warps (cluster barriers) recorded per generation.
    pub(crate) contributions: Striped<Binding, u64>,
    pub(crate) pdl: crate::pdl::Pdl,
    pub(crate) deposits: Striped<(u64, EventKey), Vec<(SpanSet, Givers)>>,
    pub(crate) take_sources: Striped<(u64, EventKey), Vec<(SpanSet, Givers)>>,
    /// The bytes the first participant of a Launcher take got from the root (shared: any participant may read them).
    pub(crate) root_supplied: Striped<(u64, EventKey), SpanSet>,
    /// Per tcgen05 actor (issuing warp or lane): how many operations it issued, in its program order across tasks.
    /// Its work is numbered by this in every instance, so a commit or `wait::ld/st` completes what precedes it in
    /// the thread's program whichever instance the work is carried into, and whenever.
    pub(crate) tcgen_issued: Striped<ActorKey, u32>,
    pub(crate) scopes: Scopes,
    /// Pending rendezvous gives: occurrence, give, instance, lanes, pieces, and the give's (site, position in the warp's
    /// program).
    pub(crate) warp_rendezvous: Vec<Mutex<Vec<(Arc<Mutex<Occurrence>>, u64, Entry, WarpMask, Vec<Piece>, (u64, u64))>>>,
    /// Per warp and lane, the sense word and round of its last sense give: what a sense take compares with is the
    /// value that give read (the contract keeps it in a register; S-take).
    pub(crate) sense_last: Vec<Mutex<HashMap<usize, (crate::PhysicalByteSpan, i64)>>>,
    pub(crate) warp_syncs: Vec<std::sync::atomic::AtomicU64>,
    pub(crate) warp_last_sync: Vec<Mutex<[u64; 32]>>,
    pub(crate) occurrences: Striped<OccurrenceKey, Vec<Arc<Mutex<Occurrence>>>>,
    pub(crate) give_events: Striped<(OccurrenceKey, u64, EventKey), (Arc<Mutex<Occurrence>>, BTreeSet<(usize, u8)>)>,
    pub(crate) give_homes: Striped<u64, Arc<Mutex<Occurrence>>>,
    pub(crate) placing: Striped<OccurrenceKey, ()>,
    pub(crate) next_give: std::sync::atomic::AtomicU64,
    pub(crate) tcgen_group: std::sync::atomic::AtomicU32,
    pub(crate) by_generation: Striped<Binding, Vec<Arc<Mutex<Occurrence>>>>,
    pub(crate) awaiting_target: Striped<(u64, usize), Vec<Arc<Mutex<Occurrence>>>>,
    pub(crate) completed_payloads: Striped<(u64, usize), Vec<(ActorKey, u32, Binding)>>,
    pub(crate) completed_generations: Striped<Binding, ()>,
    /// `None` once an `arrive_drop` changed the expected count.
    pub(crate) barrier_expected: Striped<SyncObject, Option<u64>>,
    /// M-init within the CTA: each mbarrier's initializing warp, the initialization's number and its stamp.
    pub(crate) barrier_inits: Striped<PhysicalBarrierId, (usize, u64, crate::generation::SyncStamp)>,
    /// (warp, barrier, initialization number) found ordered after the initialization: later uses of the warp are too.
    pub(crate) init_seen: Striped<(usize, PhysicalBarrierId, u64), ()>,
    pub(crate) next_init: std::sync::atomic::AtomicU64,
    /// A generation's gives are all known when its recorded arrivals reach the
    /// expected count.
    pub(crate) arrivals: Striped<Binding, u64>,
    pub(crate) arrivals_done: Striped<Binding, ()>,
    pub(crate) raw_phases: Striped<Binding, ()>,
    pub(crate) barrier_bytes: Striped<u64, BTreeSet<usize>>,
    pub(crate) blocked_gives: Mutex<HashMap<u64, Vec<Arc<Mutex<Occurrence>>>>>,
    pub(crate) deferred_deposits: Mutex<HashMap<u64, Vec<DeferredDeposit>>>,
    /// Launcher takes waiting for a deferred deposit (`DeferredTake`); changed under `deferred_deposits`' lock.
    pub(crate) deferred_takes: Mutex<Vec<DeferredTake>>,
    pub(crate) deferred_takes_count: std::sync::atomic::AtomicUsize,
    /// Keyed by the deposit's `Givers` address, which the entry keeps alive so
    /// the address is not reused.
    pub(crate) deposit_tags: Mutex<HashMap<usize, (Givers, crate::intra::ProxyTags)>>,
    /// The bytes of each return that threads accessed before it (`Instance::carry`).
    pub(crate) deposit_accessed: Mutex<HashMap<usize, (Givers, SpanSet)>>,
    /// A cross-proxy fence is per thread and per location, so a retake
    /// inherits only its own lanes' requirements.
    pub(crate) lane_tags: Striped<usize, HashMap<u8, LaneOwedSet>>,
    /// The launch has no async-proxy, tensor-map or Tensor Memory access: what a
    /// lane owes for bytes it returned (`lane_tags`) cannot fail and is not kept.
    pub(crate) generic_only: bool,
    /// The payload records `bind_targets` takes out and puts back must not be
    /// missed by a concurrent run (a completion hook and the give that claims
    /// it).
    pub(crate) binding_targets: Striped<(u64, usize), Arc<Mutex<()>>>,
    pub(crate) tma_descriptors: Striped<usize, Option<(crate::DynamicOpId, Span)>>,
    pub(crate) deferred_count: std::sync::atomic::AtomicUsize,
    pub(crate) collections: Mutex<HashMap<(usize, u64), Vec<Collected>>>,
    pub(crate) settled: Striped<Binding, ()>,
    /// The giving warp may reach its give marker after a payload completed;
    /// until it claims the payload or leaves its Tile, the generation's gives
    /// are not all known.
    pub(crate) unclaimed: Mutex<Unclaimed>,
    pub(crate) link_barriers: Striped<SyncObject, u64>,
    pub(crate) rendezvous: Mutex<HashMap<usize, Vec<(Arc<Mutex<Occurrence>>, u64, Entry, WarpMask, Vec<Piece>, SyncObject, (u64, u64))>>>,
    pub(crate) init_fences: Mutex<HashMap<PhysicalBarrierId, crate::generation::SyncStamp>>,
    /// M-init by a cluster barrier (`init_published`): per warp the barriers it fenced since its last cluster
    /// arrival; per cluster barrier generation those its arrivals published; per barrier each warp's stamp after a
    /// wait of such a generation (what follows it, through any synchronization, sees the init).
    pub(crate) init_publication: Mutex<InitPublication>,
    pub(crate) payloads: Striped<AsyncTokenId, PayloadRecord>,
    pub(crate) commits: Striped<PhysicalCompletionActionId, CommitRecord>,
    pub(crate) explicit_tx: Striped<PhysicalCompletionActionId, PayloadRecord>,
    pub(crate) bulk: Striped<AsyncTokenId, BulkRecord>,
    pub(crate) group_gives: Mutex<HashMap<(usize, usize, u64), GroupGive>>,
    pub(crate) lifetime: Vec<Mutex<crate::lifetime::Lifetime>>,
    pub(crate) remote_arrivals: Mutex<Vec<(usize, usize, crate::generation::SyncStamp)>>,
    /// Accepted findings outside an instance (W-scope, W-tcgen deallocations): (kind, count, first site).
    pub(crate) noted: Mutex<Vec<(&'static str, usize, String)>>,
    pub(crate) peer_shared: Mutex<HashMap<(usize, usize), (usize, u64)>>,
    pub(crate) words: Vec<Mutex<crate::counter::Words>>,
    pub(crate) word_ids: std::sync::RwLock<HashMap<(u64, i64), PhysicalByteSpan>>,
    /// For the check every global access makes, without taking a shard.
    pub(crate) counter_resources: HashSet<usize>,
    /// C-excl, checked at whichever comes second: the words a protocol operation registered, and the Counter-link
    /// resource words accessed outside the protocol before (the first such warp), under one lock.
    pub(crate) counter_words: Mutex<(HashSet<PhysicalByteSpan>, HashMap<PhysicalByteSpan, usize>)>,
    /// Lamport records (impl-contracts §9): their events, what each held at the launch's start, and whether any
    /// exists (L-excl).
    pub(crate) lamport: Mutex<crate::lamport::Records>,
    pub(crate) lamport_start: HashMap<PhysicalByteSpan, crate::lamport::Start>,
    pub(crate) lamport_any: std::sync::atomic::AtomicBool,
    pub(crate) counter_clocks: Striped<(crate::PhysicalByteSpan, usize), Vec<(usize, crate::generation::SyncStamp)>>,
    /// Per warp, its Counter word events so far (resets and successful takes), and the lanes that made one.
    pub(crate) word_pos: Vec<std::sync::atomic::AtomicU32>,
    pub(crate) word_lanes: Vec<std::sync::atomic::AtomicU32>,
    /// Per lane, the word events of other lanes of its cluster it is ordered after through a handoff it took: per
    /// releasing lane, the highest count of its warp's word events (`Occurrence::word_facts`).
    pub(crate) word_known: Striped<(usize, u8), HashMap<(usize, u8), u32>>,
    pub(crate) launch_words: Mutex<HashMap<PhysicalByteSpan, u64>>,
    pub(crate) declared_launch: Mutex<HashMap<(u64, i64), u64>>,
    /// Guarded by the key's `occurrences` stripe.
    pub(crate) undeclared_init: Mutex<HashMap<OccurrenceKey, String>>,
    pub(crate) next_occurrence: std::sync::atomic::AtomicU64,
    pub(crate) diagnostics: Diagnostics,
}

pub(crate) fn lane_mask(lane: usize) -> WarpMask {
    WarpMask(1 << lane)
}

pub(crate) fn guard<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.waited()
}

impl LaunchState {
    /// `counter_resources`: the resources the launch's Counter links declare (their words, C-excl).
    pub(crate) fn new(
        topology: LaunchTopology,
        global: impl IntoIterator<Item = (u64, usize)>,
        generic_only: bool,
        counter_resources: impl IntoIterator<Item = usize>,
    ) -> Self {
        crate::prof::reset();
        Self {
            counter_resources: counter_resources.into_iter().collect(),
            counter_words: Mutex::new(Default::default()),
            lamport: Mutex::new(Default::default()),
            lamport_start: HashMap::default(),
            lamport_any: std::sync::atomic::AtomicBool::new(false),
            topology,
            generic_only,
            resolver: Resolver::new(topology),
            router: Router::new(topology),
            inter: Inter::new(global.into_iter().map(|(key, size)| ((PhysicalAccessSpace::Global, key), size))),
            generation: (0..topology.clusters())
                .map(|cluster| {
                    Mutex::new(GenerationOrder::new(
                        topology.cluster_warp_range(cluster).expect("cluster in topology"),
                    ))
                })
                .collect(),
            contributions: Striped::new(),
            pdl: crate::pdl::Pdl::new(topology.warp_count()),
            deposits: Striped::new(),
            take_sources: Striped::new(),
            root_supplied: Striped::new(),
            tcgen_issued: Striped::new(),
            scopes: Scopes::new(topology.warp_count()),
            warp_rendezvous: (0..topology.warp_count()).map(|_| Mutex::new(Vec::new())).collect(),
            sense_last: (0..topology.warp_count()).map(|_| Mutex::new(HashMap::default())).collect(),
            warp_syncs: (0..topology.warp_count()).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            word_pos: (0..topology.warp_count()).map(|_| std::sync::atomic::AtomicU32::new(0)).collect(),
            word_lanes: (0..topology.warp_count()).map(|_| std::sync::atomic::AtomicU32::new(0)).collect(),
            word_known: Striped::new(),
            warp_last_sync: (0..topology.warp_count()).map(|_| Mutex::new([u64::MAX; 32])).collect(),
            occurrences: Striped::new(),
            give_events: Striped::new(),
            give_homes: Striped::new(),
            placing: Striped::new(),
            next_give: std::sync::atomic::AtomicU64::new(0),
            tcgen_group: std::sync::atomic::AtomicU32::new(0),
            by_generation: Striped::new(),
            awaiting_target: Striped::new(),
            completed_payloads: Striped::new(),
            completed_generations: Striped::new(),
            settled: Striped::new(),
            collections: Mutex::new(HashMap::default()),
            blocked_gives: Mutex::new(HashMap::default()),
            deferred_deposits: Mutex::new(HashMap::default()),
            deferred_takes: Mutex::new(Vec::new()),
            deferred_takes_count: std::sync::atomic::AtomicUsize::new(0),
            deposit_tags: Mutex::new(HashMap::default()),
            deposit_accessed: Mutex::new(HashMap::default()),
            lane_tags: Striped::new(),
            binding_targets: Striped::new(),
            tma_descriptors: Striped::new(),
            deferred_count: std::sync::atomic::AtomicUsize::new(0),
            barrier_bytes: Striped::new(),
            raw_phases: Striped::new(),
            barrier_expected: Striped::new(),
            barrier_inits: Striped::new(),
            init_seen: Striped::new(),
            next_init: std::sync::atomic::AtomicU64::new(0),
            arrivals: Striped::new(),
            arrivals_done: Striped::new(),
            unclaimed: Mutex::new(Unclaimed::default()),
            link_barriers: Striped::new(),
            rendezvous: Mutex::new(HashMap::default()),
            init_fences: Mutex::new(HashMap::default()),
            init_publication: Mutex::new(InitPublication::default()),
            payloads: Striped::new(),
            commits: Striped::new(),
            explicit_tx: Striped::new(),
            bulk: Striped::new(),
            group_gives: Mutex::new(HashMap::default()),
            lifetime: (0..topology.clusters().max(1)).map(|_| Mutex::default()).collect(),
            remote_arrivals: Mutex::new(Vec::new()),
            noted: Mutex::new(Vec::new()),
            peer_shared: Mutex::new(HashMap::default()),
            words: (0..64).map(|_| Mutex::new(crate::counter::Words::default())).collect(),
            word_ids: std::sync::RwLock::new(HashMap::default()),
            counter_clocks: Striped::new(),
            declared_launch: Mutex::new(HashMap::default()),
            undeclared_init: Mutex::new(HashMap::default()),
            launch_words: Mutex::new(HashMap::default()),
            next_occurrence: std::sync::atomic::AtomicU64::new(1),
            diagnostics: Diagnostics::default(),
        }
    }

    pub(crate) fn words_of(&self, span: &PhysicalByteSpan) -> std::sync::MutexGuard<'_, crate::counter::Words> {
        timed(&self.words[crate::fasthash::fast_hash(span) as usize % self.words.len()], &GLOBAL_LOCK_WAIT_US)
    }

    pub(crate) fn counters(&self) -> &Counters {
        &self.diagnostics.counters
    }

    pub(crate) fn declare_word(&self, span: PhysicalByteSpan, value: u64) {
        guard(&self.launch_words).insert(span, value);
    }

    pub(crate) fn launch_word(&self, span: &PhysicalByteSpan) -> Option<u64> {
        guard(&self.launch_words).get(span).copied()
    }

    /// Count an accepted finding of `kind` outside an instance, keeping its first site.
    pub(super) fn note(&self, kind: &'static str, site: impl FnOnce() -> String) {
        let mut noted = timed(&self.noted, &GLOBAL_LOCK_WAIT_US);
        match noted.iter_mut().find(|(k, ..)| *k == kind) {
            Some(entry) => entry.1 += 1,
            None => noted.push((kind, 1, site())),
        }
    }

    pub(super) fn cluster_ctas(&self, cta: usize) -> std::ops::Range<usize> {
        let base = cta - cta % self.topology.ctas_per_cluster();
        base..base + self.topology.ctas_per_cluster()
    }

    pub(crate) fn finish(&self, execution: Option<&CheckFailure>) -> StateReport {
        let mut warned: Vec<(&'static str, usize, String)> = Vec::new();
        for (_, instance) in self.router.instances().into_iter().chain(self.router.residual_instances()) {
            let mut instance = lock_final(&instance);
            let counts = std::mem::take(&mut instance.warning_counts);
            for (kind, site) in std::mem::take(&mut instance.warnings) {
                let count = counts.get(kind).copied().unwrap_or(1);
                match warned.iter_mut().find(|(k, ..)| *k == kind) {
                    Some(entry) => entry.1 += count,
                    None => warned.push((kind, count, site)),
                }
            }
        }
        for (kind, count, first) in std::mem::take(&mut *timed(&self.noted, &GLOBAL_LOCK_WAIT_US)) {
            match warned.iter_mut().find(|(k, ..)| *k == kind) {
                Some(entry) => entry.1 += count,
                None => warned.push((kind, count, first)),
            }
        }
        for (kind, count, first) in warned {
            self.diagnostics.warning(format!("{kind}: {count} site(s), first: {first}"));
        }
        if execution.is_none() {
            if let Some(message) = self.unresumed_take() {
                self.diagnostics.late_incomplete(message);
            }
            let undeclared = std::mem::take(&mut *timed(&self.undeclared_init, &GLOBAL_LOCK_WAIT_US));
            if let Some(label) = undeclared.values().min() {
                self.diagnostics.late_error(format!("{label}: no give of this handoff reached the take (C-count)"));
            }
            let warps = self.topology.warps_per_cta();
            for (target, warp, stamp) in timed(&self.remote_arrivals, &GLOBAL_LOCK_WAIT_US).iter() {
                let observed = self.generation_for_cta(*target).observed_by_any(stamp, target * warps..(target + 1) * warps);
                if !observed {
                    self.diagnostics.late_error(format!(
                        "Tensor Memory and barrier lifetime: warp {warp}'s arrival on an mbarrier of CTA {target} does not happen before any synchronization of CTA {target}, which may have exited (M-life)"
                    ));
                    break;
                }
            }
            for (&(target, warp), &(slot, position)) in self.peer_shared.waited().iter() {
                if !self.generation_for_cta(target).ordered_after_position(slot, position, target * warps..(target + 1) * warps) {
                    self.diagnostics.late_error(format!(
                        "Peer shared-memory lifetime: warp {warp}'s access to the shared memory of CTA {target} is not ordered before any synchronization of CTA {target}, which may have exited first (PTX 2.2.2, M-life)"
                    ));
                    break;
                }
            }
            let mut census = [0_u64; 10];
            let instances = self.router.instances();
            if tile_stats() {
                let mut by_tile: HashMap<String, [u64; 5]> = HashMap::default();
                let mut growth: HashMap<String, [u64; 12]> = HashMap::default();
                for (_, instance) in &instances {
                    let i = lock_final(instance);
                    let name = i.label.split('"').nth(1).unwrap_or(&i.label).to_string();
                    for (most, now) in growth.entry(name.clone()).or_default().iter_mut().zip(i.growth()) {
                        *most = (*most).max(now);
                    }
                    let row = by_tile.entry(name).or_default();
                    row[0] += 1;
                    for k in 0..4 {
                        row[k + 1] += i.tally[k];
                    }
                }
                let mut rows = by_tile.into_iter().collect::<Vec<_>>();
                rows.sort_by(|a, b| (b.1[2] + b.1[1]).cmp(&(a.1[2] + a.1[1])));
                for (name, row) in rows.iter().take(40) {
                    eprintln!("TILESTAT {name} instances {} accesses {} async_spans {} takes {} gives {}", row[0], row[1], row[2], row[3], row[4]);
                }
                for (name, g) in &growth {
                    if g.iter().any(|v| *v > 64) {
                        eprintln!("GROWTH {name} classes {} class_runs {} records {} holds {} hold_runs {} in_flight {} seed_sets {} syncs {} given {} takes {} unsettled {} participants {}", g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], g[9], g[10], g[11]);
                    }
                }
            }
            for (_, instance) in &instances {
                for (total, value) in census.iter_mut().zip(lock_final(instance).census()) {
                    *total += value;
                }
            }
            let bound: usize = self.by_generation.stripes().map(|s| s.values().map(|l| l.len()).sum::<usize>()).sum();
            let names = ["c_participants", "c_shadow_runs", "c_shadow_records", "c_seed_sets", "c_seed_stamps", "c_holds", "c_takes", "c_given", "c_syncs", "c_clock_entries"];
            let mut out = names.iter().copied().zip(census).collect::<Vec<_>>();
            out.push(("c_instances", instances.len() as u64));
            out.push(("c_bound_occurrences", bound as u64));
            out.push(("c_ledger_runs", self.inter.run_count() as u64));
            let (logged, replayed) = self.router.log_counts();
            out.push(("c_sync_logged", logged));
            out.push(("c_sync_replayed", replayed));
            *guard(&self.counters().census) = out;
            drop(instances);
            for (id, instance) in self.router.instances() {
                let appended = lock_final(&instance).take_append_writes(None);
                if let Err(error) = self.inter.append_written(id, &appended) {
                    self.diagnostics.late_error(error);
                }
            }
            // C-excl: a Residual access to a Counter word before its first protocol operation registered it.
            let words = self.words.iter().flat_map(|shard| timed(shard, &GLOBAL_LOCK_WAIT_US).logs.keys().copied().collect::<Vec<_>>()).collect::<Vec<_>>();
            if let Some(span) = words.iter().find(|span| self.inter.residual_touched(&Span::new(PhysicalAccessSpace::Global, **span))) {
                self.diagnostics.late_error(format!(
                    "Residual code accesses the Counter word global#{}[{}, {}) outside its protocol (C-excl)",
                    span.allocation().get(),
                    span.byte_offset(),
                    span.byte_end()
                ));
            }
            for shard in &self.words {
                for (span, log) in timed(shard, &GLOBAL_LOCK_WAIT_US).logs.iter() {
                    if let Err(error) = log.finish(&format!("Counter word {span}")).and_then(|_| log.sense_finish(&format!("Counter word {span}"))) {
                        self.diagnostics.late_error(error);
                    }
                }
            }
            let all = self.all_occurrences();
            let unreleased = all.iter().find_map(|r| {
                let o = guard(r);
                (!o.pending_takes.is_empty()).then(|| self.describe_unreleased(r, &o, &all))
            });
            if let Some(label) = unreleased {
                self.diagnostics.late_error(format!(
                    "take of {label}: the gives never reached their release point (the take's wait completed without them); {}",
                    self.unfinalized_reasons(&all)
                ));
            }
            if let Some(warp) = self.warp_rendezvous.iter().position(|pending| !guard(pending).is_empty()) {
                self.diagnostics.late_error(format!(
                    "warp {warp} gave to a WarpSync link and reached no `__syncwarp` of its lanes before the launch ended"
                ));
            }

            if let Some((warp, contract)) = self.scopes.first_open() {
                self.diagnostics.late_incomplete(format!(
                    "warp {warp} ended inside a {:?} link operation",
                    contract.as_deref().unwrap_or("?")
                ));
            }
        }
        self.diagnostics.finish(execution)
    }

    pub(crate) fn all_occurrences(&self) -> Vec<Arc<Mutex<Occurrence>>> {
        self.occurrences.stripes().flat_map(|stripe| stripe.values().flatten().cloned().collect::<Vec<_>>()).collect()
    }

    pub(crate) fn describe_unreleased(&self, r: &Arc<Mutex<Occurrence>>, o: &Occurrence, all: &[Arc<Mutex<Occurrence>>]) -> String {
        let blocked = timed(&self.blocked_gives, &GLOBAL_LOCK_WAIT_US)
            .iter()
            .filter(|(_, list)| list.iter().any(|x| Arc::ptr_eq(x, r)))
            .map(|(instance, _)| *instance)
            .collect::<Vec<_>>();
        let mut waits = Vec::new();
        for give in &o.gives {
            if !blocked.contains(&give.entry.id) {
                continue;
            }
            let ids = lock(&give.entry.instance).unsettled_ids();
            for id in ids {
                let own = o.pending_takes.iter().any(|t| t.pending == id).then(|| "itself".to_owned());
                let from = own.or_else(|| {
                    all.iter().filter(|x| !Arc::ptr_eq(x, r)).find_map(|x| {
                        let x = guard(x);
                        x.pending_takes.iter().any(|t| t.pending == id).then(|| {
                            format!("{} (finalized {}, ready {}, gives {} released {})", x.label, x.finalized, x.ready(), x.gives.len(), x.gives.iter().filter(|g| g.released).count())
                        })
                    })
                });
                waits.push(format!("{} waits for take {id} from {}", self.router.label_of(give.entry.id).unwrap_or_default(), from.unwrap_or_else(|| "?".into())));
            }
        }
        let unclaimed = timed(&self.unclaimed, &UNCLAIMED_LOCK_WAIT_US);
        format!(
            "{} [arrivals {:?} expected {:?}, blocked on {:?} {:?}, finalized {}, ready {}, bindings {:?}, completed {:?}, recorded {:?}, unclaimed {:?}, gives {} released {}, pending targets {}]",
            o.label,
            o.bindings.iter().map(|b| self.arrivals.stripe(b).get(b).copied()).collect::<Vec<_>>(),
            o.bindings.iter().map(|b| self.barrier_expected.stripe(&b.0).get(&b.0).copied()).collect::<Vec<_>>(),
            blocked,
            waits,
            o.finalized,
            o.ready(),
            o.bindings,
            o.completed,
            o.bindings.iter().map(|b| self.completed_generations.contains(b)).collect::<Vec<_>>(),
            o.bindings.iter().map(|b| unclaimed.pending(b)).collect::<Vec<_>>(),
            o.gives.len(),
            o.gives.iter().filter(|g| g.released).count(),
            o.pending_targets.len()
        )
    }

    pub(crate) fn unfinalized_reasons(&self, all: &[Arc<Mutex<Occurrence>>]) -> String {
        let blocked = timed(&self.blocked_gives, &GLOBAL_LOCK_WAIT_US).iter().map(|(i, l)| (*i, l.clone())).collect::<Vec<_>>();
        let mut reasons: BTreeMap<String, (usize, Vec<String>)> = BTreeMap::new();
        for r in all {
            let o = guard(r);
            if o.finalized || o.init {
                continue;
            }
            let on = blocked.iter().filter(|(_, l)| l.iter().any(|x| Arc::ptr_eq(x, r))).map(|(i, _)| *i).collect::<Vec<_>>();
            let reason = if !o.ready() {
                "not ready".to_owned()
            } else if o.bindings.iter().any(|b| timed(&self.unclaimed, &UNCLAIMED_LOCK_WAIT_US).pending(b)) {
                "unclaimed payload".to_owned()
            } else if !o.bindings.iter().all(|b| self.arrivals_recorded(b)) {
                "arrivals".to_owned()
            } else if !on.is_empty() {
                "blocked".to_owned()
            } else {
                "none".to_owned()
            };
            let entry = reasons.entry(reason).or_default();
            entry.0 += 1;
            if entry.1.len() < 3 {
                let gives = o.gives.iter().map(|g| (self.router.label_of(g.entry.id).unwrap_or_default().to_string(), g.released)).collect::<Vec<_>>();
                entry.1.push(format!("{} gives {:?} blocked on {:?} takes {}", o.label, gives, on, o.pending_takes.len()));
            }
        }
        format!("unreleased occurrences by reason: {reasons:?}")
    }

    pub(crate) fn fault(&self, fault: Fault) -> CheckFailure {
        match fault {
            Fault::Error(message) => self.diagnostics.error(message),
            Fault::Incomplete(message) => self.diagnostics.incomplete(message),
        }
    }

    pub(crate) fn cta(&self, warp: usize) -> usize {
        warp / self.topology.warps_per_cta()
    }

    pub(crate) fn generation(&self, warp: usize) -> std::sync::MutexGuard<'_, GenerationOrder> {
        let cluster = self.topology.cluster_id_for_warp(warp).unwrap_or(0);
        timed(&self.generation[cluster], &GENERATION_LOCK_WAIT_US)
    }

    pub(crate) fn lifetime(&self, warp: usize) -> std::sync::MutexGuard<'_, crate::lifetime::Lifetime> {
        guard(&self.lifetime[self.topology.cluster_id_for_warp(warp).unwrap_or(0)])
    }

    pub(crate) fn lifetime_for_cta(&self, cta: usize) -> std::sync::MutexGuard<'_, crate::lifetime::Lifetime> {
        guard(&self.lifetime[cta / self.topology.ctas_per_cluster()])
    }

    pub(crate) fn generation_for_cta(&self, cta: usize) -> std::sync::MutexGuard<'_, GenerationOrder> {
        timed(&self.generation[cta / self.topology.ctas_per_cluster()], &GENERATION_LOCK_WAIT_US)
    }

    pub(crate) fn domain_instance(&self, domain: Domain, warp: usize) -> u64 {
        match domain {
            Domain::Cta => self.cta(warp) as u64,
            Domain::Cluster => self.topology.cluster_id_for_warp(warp).unwrap_or(0) as u64,
            Domain::Warp => warp as u64,
            Domain::Grid => 0,
        }
    }
}

pub(crate) struct Collected {
    pub(crate) warp: usize,
    pub(crate) slot: usize,
    pub(crate) after: u64,
    pub(crate) pieces: Vec<crate::MkPermission>,
}
