use super::*;

#[derive(Clone)]
pub(super) struct LaneClock {
    pub(super) base: Arc<Vec<u32>>,
    pub(super) own: u32,
}

impl LaneClock {
    pub(super) fn new() -> Self {
        Self { base: Arc::new(Vec::new()), own: 1 }
    }

    #[inline]
    pub(super) fn get(&self, index: Participant, me: Participant) -> u32 {
        if index == me {
            self.own
        } else {
            self.base.get(index as usize).copied().unwrap_or(0)
        }
    }

    #[inline]
    pub(super) fn raise(&mut self, index: Participant, value: u32) {
        if self.base.get(index as usize).copied().unwrap_or(0) < value {
            let base = Arc::make_mut(&mut self.base);
            if base.len() <= index as usize {
                base.resize(index as usize + 1, 0);
            }
            base[index as usize] = value;
        }
    }
}

/// A tcgen05 view: per actor the work known complete, sorted by actor. Views are joined and copied on every
/// synchronization, and a warp-collective ld/st has an actor per lane: a sorted array is merged in one pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct View(Vec<(Participant, u32)>);

impl View {
    pub(super) fn new() -> Self {
        Self(Vec::new())
    }

    #[inline]
    pub(super) fn get(&self, p: &Participant) -> Option<&u32> {
        self.0.binary_search_by_key(p, |e| e.0).ok().map(|i| &self.0[i].1)
    }

    /// Raises `p`'s entry to `e`.
    #[inline]
    pub(super) fn raise(&mut self, p: Participant, e: u32) {
        match self.0.binary_search_by_key(&p, |entry| entry.0) {
            Ok(i) => self.0[i].1 = self.0[i].1.max(e),
            Err(i) => self.0.insert(i, (p, e)),
        }
    }

}

#[inline]
pub(super) fn merge_view(into: &mut View, from: &View) {
    if from.0.is_empty() {
        return;
    }
    if into.0.is_empty() {
        into.0.clone_from(&from.0);
        return;
    }
    // Usually every actor of `from` is in `into` already: raise in place.
    let mut i = 0;
    let mut subset = true;
    for &(p, _) in &from.0 {
        while i < into.0.len() && into.0[i].0 < p {
            i += 1;
        }
        if i == into.0.len() || into.0[i].0 != p {
            subset = false;
            break;
        }
    }
    if subset {
        let mut i = 0;
        for &(p, e) in &from.0 {
            while into.0[i].0 < p {
                i += 1;
            }
            into.0[i].1 = into.0[i].1.max(e);
        }
        return;
    }
    let mut out = Vec::with_capacity(into.0.len() + from.0.len());
    let (mut a, mut b) = (into.0.iter().peekable(), from.0.iter().peekable());
    loop {
        match (a.peek(), b.peek()) {
            (Some(&&(pa, ea)), Some(&&(pb, eb))) => {
                if pa < pb {
                    out.push((pa, ea));
                    a.next();
                } else if pb < pa {
                    out.push((pb, eb));
                    b.next();
                } else {
                    out.push((pa, ea.max(eb)));
                    a.next();
                    b.next();
                }
            }
            (Some(&&x), None) => {
                out.push(x);
                a.next();
            }
            (None, Some(&&y)) => {
                out.push(y);
                b.next();
            }
            (None, None) => break,
        }
    }
    into.0 = out;
}

/// The state space a `fence.proxy.async` orders (PTX 9.7.13.8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FenceSpace {
    All,
    SharedCta(u64),
    SharedCluster(u64, u64),
    Global,
}

impl FenceSpace {
    pub(crate) fn covers(self, storage: StorageKey) -> bool {
        match (self, storage.0) {
            (FenceSpace::All, _) | (_, PhysicalAccessSpace::Tmem) => true,
            (FenceSpace::Global, PhysicalAccessSpace::Global) => true,
            (FenceSpace::SharedCta(cta), PhysicalAccessSpace::Shared) => storage.1 == cta,
            (FenceSpace::SharedCluster(first, end), PhysicalAccessSpace::Shared) => (first..end).contains(&storage.1),
            _ => false,
        }
    }
}

type ProxyFences = Arc<Vec<(FenceSpace, u64, FenceClock)>>;

/// A fencing lane's clock at its fence: the shared base with its own component (no copy per fence).
#[derive(Clone)]
pub(super) struct FenceClock {
    base: Arc<Vec<u32>>,
    me: usize,
    own: u32,
}

impl FenceClock {
    pub(super) fn new(clock: &LaneClock, me: Participant) -> Self {
        Self { base: Arc::clone(&clock.base), me: me as usize, own: clock.own }
    }

    #[inline]
    pub(super) fn at(&self, participant: usize) -> u32 {
        if participant == self.me { self.own } else { self.base.get(participant).copied().unwrap_or(0) }
    }
}

#[derive(Clone, Default)]
pub(super) struct LaneState {
    pub(super) seq: u64,
    pub(super) proxy_fence: ProxyFences,
    /// Every proxy fence of the lane, in its program order (own epoch = the clock's own component): another lane
    /// uses the last one it knows of, not the lane's current one.
    pub(super) proxy_fence_log: Vec<(FenceSpace, u64, FenceClock)>,
    /// A fence in the epoch of an access and after it precedes every later
    /// release of the lane. Every one is kept, in epoch order.
    pub(super) fences: Vec<(u32, u64, FenceSpace)>,
    pub(super) tcgen: View,
    pub(super) tcgen_pending: View,
    /// Every `tcgen05.fence::before_thread_sync` of the lane, in its program order (lanes exporting the same view
    /// at one fence share it).
    pub(super) tcgen_exports: Vec<(u32, Arc<View>)>,
    pub(super) after_fence_seq: u64,
    pub(super) last_join_seq: u64,
    pub(super) tm_release: Vec<(u32, u64, MemoryScope)>,
    /// The thread's GPU-scope tensormap release count from each seq on: set at each entry and each release here, so
    /// it is exact for any access made in this instance.
    pub(super) tm_marks: Vec<(u64, u32)>,
    pub(super) tm_acquire: Vec<(StorageKey, usize, Arc<Snapshot>, MemoryScope, u32)>,
}

#[derive(Default)]
pub(super) struct ActorState {
    pub(super) next: u32,
    /// tcgen05: every number up to this is complete (a commit's or wait's bound in the thread's program order).
    pub(super) completed: u32,
    pub(super) in_flight: BTreeSet<u32>,
}

impl ActorState {
    pub(super) fn prefix(&self) -> u32 {
        match self.in_flight.iter().next() {
            Some(first) => first - 1,
            None => self.next,
        }
    }
}

#[derive(Clone)]
pub(super) struct Snapshot {
    pub(super) me: Participant,
    pub(super) clock: LaneClock,
    /// How many of the lane's `tcgen_exports` precede the snapshot (the list only grows).
    pub(super) exports: usize,
    pub(super) proxy_fence: ProxyFences,
    /// The lane's launch-wide `fence.proxy.async` count then (`ThreadFences`).
    pub(super) fence_count: u32,
    pub(super) releases: bool,
    pub(super) seq: u64,
    pub(super) captured: bool,
}

#[inline]
pub(super) fn fence_after(fences: &ProxyFences, me: Participant, access: Stamp, storage: StorageKey) -> bool {
    fences.iter().any(|(space, seq, clock)| {
        space.covers(storage)
            && if access.p == me { *seq > access.s } else { clock.at(access.p as usize) >= access.e }
    })
}

/// `fence_after` over all of `fencers`, from maxima cached per (storage, participant): a give asks this of every
/// stamp it carries, and its fencers grow with the stages it gathers.
pub(super) struct FencedAfter<'a> {
    fencers: &'a [&'a Arc<Snapshot>],
    maxima: std::cell::RefCell<HashMap<(StorageKey, Participant), (Option<u64>, Option<u32>)>>,
}

impl<'a> FencedAfter<'a> {
    pub(super) fn new(fencers: &'a [&'a Arc<Snapshot>]) -> Self {
        Self { fencers, maxima: Default::default() }
    }

    pub(super) fn fenced(&self, access: Stamp, storage: StorageKey) -> bool {
        if self.fencers.is_empty() {
            return false;
        }
        let (own, other) = *self.maxima.borrow_mut().entry((storage, access.p)).or_insert_with(|| {
            let (mut own, mut other) = (None::<u64>, None::<u32>);
            for giver in self.fencers {
                for (space, seq, clock) in giver.proxy_fence.iter() {
                    if !space.covers(storage) {
                        continue;
                    }
                    if giver.me == access.p {
                        own = own.max(Some(*seq));
                    } else {
                        other = other.max(Some(clock.at(access.p as usize)));
                    }
                }
            }
            (own, other)
        });
        own.is_some_and(|seq| seq > access.s) || other.is_some_and(|clock| clock >= access.e)
    }
}

impl Snapshot {
    #[inline]
    pub(super) fn after(&self, stamp: Stamp) -> bool {
        if stamp.p == self.me {
            stamp.s <= self.seq
        } else {
            self.clock.get(stamp.p, self.me) >= stamp.e
        }
    }
}

/// `Instance::covered` of a lane's access. A counted give's release can have
/// tens of thousands of giver snapshots (each arrival of each lane), mostly
/// repeats sharing a clock, and an access is usually released by its own lane.
pub(super) struct ReleasingGivers<'a> {
    seq: HashMap<Participant, u64>,
    distinct: Vec<&'a Snapshot>,
}

impl<'a> ReleasingGivers<'a> {
    pub(super) fn new(givers: &'a [Arc<Snapshot>]) -> Self {
        let mut seq: HashMap<Participant, u64> = HashMap::default();
        let mut seen: fasthash::HashSet<(Participant, *const Vec<u32>, u32)> = Default::default();
        let mut distinct = Vec::new();
        for g in givers.iter().filter(|g| g.releases) {
            let latest = seq.entry(g.me).or_insert(g.seq);
            *latest = (*latest).max(g.seq);
            if seen.insert((g.me, Arc::as_ptr(&g.clock.base), g.clock.own)) {
                distinct.push(&**g);
            }
        }
        Self { seq, distinct }
    }

    pub(super) fn after(&self, stamp: Stamp) -> bool {
        self.seq.get(&stamp.p).is_some_and(|&seq| stamp.s <= seq)
            || self.distinct.iter().any(|g| g.me != stamp.p && g.clock.get(stamp.p, g.me) >= stamp.e)
    }
}

pub(super) struct PendingSync {
    pub(super) accumulated: Vec<u32>,
    /// The asynchronous actors that completed on the generation, each with the latest epoch it landed with
    /// (`contribute_async`): a few per generation, so kept beside `accumulated` rather than as wide as it.
    pub(super) landed: Vec<(Participant, u32)>,
    /// The contributed bases by address. A `Weak` keeps the address from being reused and the content from being
    /// mutated in place (`Arc::make_mut` moves it to a new allocation), so the address stands for the content; the
    /// content itself is freed with the last clock that holds it.
    pub(super) bases: HashMap<usize, std::sync::Weak<Vec<u32>>>,
    pub(super) covered: Option<Arc<Vec<u32>>>,
    pub(super) tcgen: View,
    /// A resumed base (by address, as `bases`) and its merge with `accumulated`.
    pub(super) merged: Vec<(std::sync::Weak<Vec<u32>>, Arc<Vec<u32>>)>,
    /// `bases`, `merged` or `covered` is set, and the key is in `Instance::sync_caches`.
    pub(super) cached: bool,
}

impl PendingSync {
    pub(super) fn new() -> Self {
        Self { accumulated: Vec::new(), landed: Vec::new(), bases: HashMap::default(), covered: None, tcgen: View::new(), merged: Vec::new(), cached: false }
    }
}

/// `bases`, `merged` and `covered` only save work: `contribute` and `resume` compute the same `accumulated` and the
/// same clocks without them. They are dropped from an object's generations two or more before the one a participant
/// contributes to or resumes from; the entries stay (`join_history` replays them).
#[derive(Default)]
pub(super) struct SyncCaches(HashMap<SyncObject, Vec<SyncKey>>);

impl SyncCaches {
    pub(super) fn note(&mut self, key: SyncKey, pending: &mut PendingSync) {
        if !pending.cached && (!pending.bases.is_empty() || !pending.merged.is_empty() || pending.covered.is_some()) {
            pending.cached = true;
            self.0.entry(key.object).or_default().push(key);
        }
    }

    pub(super) fn drop_before(&mut self, syncs: &mut HashMap<SyncKey, PendingSync>, object: SyncObject, generation: u64) {
        let Some(keys) = self.0.get_mut(&object) else { return };
        keys.retain(|key| {
            if key.generation + 1 >= generation {
                return true;
            }
            if let Some(pending) = syncs.get_mut(key) {
                pending.bases = HashMap::default();
                pending.merged = Vec::new();
                pending.covered = None;
                pending.cached = false;
            }
            false
        });
    }
}
