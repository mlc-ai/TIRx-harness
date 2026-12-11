use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct ProxyTag {
    pub(crate) generic: bool,
    pub(crate) generic_read: bool,
    /// Async-proxy writes only: a generic write after an async-proxy read needs no fence (user, 2026-11-23).
    pub(crate) asynchronous: bool,
    pub(crate) tm_written: bool,
    /// The writer is in `TmThreads::writer`, not here: a tag per writer would
    /// split the shadow's classes.
    pub(crate) tm_unreleased: bool,
    pub(crate) tm_narrow: bool,
    pub(crate) tm_acquired: u32,
}

/// Per thread of the launch: a thread's write, a later release of its own and a later acquire of the descriptor by
/// it make the write visible to its own TensorMap reads (PTX proxies), whatever Tasks they were in.
pub(crate) struct TmThreads {
    counts: Vec<std::sync::atomic::AtomicU32>,
    acquired: Vec<std::sync::Mutex<Vec<(StorageKey, usize, u32)>>>,
    writers: Vec<std::sync::Mutex<HashMap<(StorageKey, usize), (u32, u32)>>>,
}

const TM_BLOCK: usize = 64;

const TM_STRIPES: usize = 64;

impl TmThreads {
    pub(crate) fn new(threads: usize) -> Self {
        Self {
            counts: (0..threads).map(|_| std::sync::atomic::AtomicU32::new(0)).collect(),
            acquired: (0..threads).map(|_| std::sync::Mutex::new(Vec::new())).collect(),
            writers: (0..TM_STRIPES).map(|_| std::sync::Mutex::new(HashMap::default())).collect(),
        }
    }

    fn stripe(&self, block: usize) -> std::sync::MutexGuard<'_, HashMap<(StorageKey, usize), (u32, u32)>> {
        self.writers[block % TM_STRIPES].waited()
    }

    pub(super) fn note_unreleased(&self, bytes: &SpanSet, thread: u32, mark: u32) {
        for run in bytes.iter() {
            for block in run.start / TM_BLOCK..run.end.div_ceil(TM_BLOCK) {
                let whole = run.start <= block * TM_BLOCK && (block + 1) * TM_BLOCK <= run.end;
                let mut stripe = self.stripe(block);
                let entry = stripe.entry((run.storage, block)).or_insert((thread, mark));
                if entry.0 == thread {
                    entry.1 = entry.1.max(mark);
                } else if whole {
                    *entry = (thread, mark);
                } else {
                    *entry = (TM_SEVERAL, 0);
                }
            }
        }
    }

    pub(super) fn writer(&self, span: &Span) -> Option<(u32, u32)> {
        let mut found: Option<(u32, u32)> = None;
        for block in span.start / TM_BLOCK..span.end.div_ceil(TM_BLOCK) {
            let Some(&(thread, mark)) = self.stripe(block).get(&(span.storage, block)) else { continue };
            match found {
                _ if thread == TM_SEVERAL => return None,
                Some((t, _)) if t != thread => return None,
                Some((_, m)) => found = Some((thread, m.max(mark))),
                None => found = Some((thread, mark)),
            }
        }
        found
    }

    pub(crate) fn release(&self, warp: usize, lane: usize) {
        self.counts[warp * crate::WARP_SIZE + lane].fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }

    pub(crate) fn acquire(&self, warp: usize, lane: usize, descriptor: &Span) {
        let index = warp * crate::WARP_SIZE + lane;
        let count = self.counts[index].load(std::sync::atomic::Ordering::SeqCst);
        let mut list = self.acquired[index].waited();
        match list.iter_mut().find(|(storage, start, _)| *storage == descriptor.storage && *start == descriptor.start) {
            Some(entry) => entry.2 = count,
            None => list.push((descriptor.storage, descriptor.start, count)),
        }
    }

    pub(crate) fn count(&self, thread: u32) -> u32 {
        self.counts[thread as usize - 1].load(std::sync::atomic::Ordering::SeqCst)
    }

    pub(super) fn acquired(&self, thread: u32, descriptor: &Span) -> Option<u32> {
        let list = self.acquired[thread as usize - 1].waited();
        list.iter().find(|(storage, start, _)| *storage == descriptor.storage && *start == descriptor.start).map(|e| e.2)
    }
}

/// Per thread of the launch: its `fence.proxy.async` fences, numbered from 1, with the number of its last one of each
/// state space; and, per lane, the last numbers of other threads of its cluster it is ordered after through one
/// handoff it took (the other thread released it after the fence). A requirement a giving thread owes is paid by a
/// fence of it numbered past its give (`ProxyTags::3`).
pub(crate) struct ThreadFences {
    counts: Vec<std::sync::atomic::AtomicU32>,
    /// Per warp.
    last: Vec<std::sync::Mutex<Vec<(FenceSpace, [u32; crate::WARP_SIZE])>>>,
    /// Per thread.
    known: Vec<std::sync::Mutex<Known>>,
}

/// Lanes `1` of warp `0` whose last fence of space `2` is numbered `3`.
pub(crate) type FenceFact = (u32, WarpMask, FenceSpace, u32);

pub(crate) type Known = Arc<Vec<FenceFact>>;

/// Per thread (`warp * 32 + lane`) of a requirement's accesses, its fence count at its give (`ProxyTags::3`).
pub(crate) type Owers = Arc<[(u32, u32)]>;

impl ThreadFences {
    pub(crate) fn new(warps: usize) -> Self {
        Self {
            counts: (0..warps * crate::WARP_SIZE).map(|_| std::sync::atomic::AtomicU32::new(0)).collect(),
            last: (0..warps).map(|_| std::sync::Mutex::new(Vec::new())).collect(),
            known: (0..warps * crate::WARP_SIZE).map(|_| std::sync::Mutex::new(Arc::default())).collect(),
        }
    }

    pub(crate) fn fence(&self, warp: usize, mask: WarpMask, space: FenceSpace) {
        let mut last = self.last[warp].waited();
        let index = match last.iter().position(|(s, _)| *s == space) {
            Some(index) => index,
            None => {
                last.push((space, [0; crate::WARP_SIZE]));
                last.len() - 1
            }
        };
        for lane in mask {
            let count = self.counts[warp * crate::WARP_SIZE + lane].fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            last[index].1[lane] = count;
        }
    }

    pub(crate) fn count(&self, warp: usize, lane: u8) -> u32 {
        self.counts[warp * crate::WARP_SIZE + lane as usize].load(std::sync::atomic::Ordering::SeqCst)
    }

    /// What a release by the lanes `mask` carries: their last fence of each space, lanes of one number together.
    pub(crate) fn facts(&self, warp: usize, mask: WarpMask) -> Vec<FenceFact> {
        let mut out: Vec<FenceFact> = Vec::new();
        for (space, counts) in self.last[warp].waited().iter() {
            for lane in mask {
                let count = counts[lane];
                if count == 0 {
                    continue;
                }
                match out.iter_mut().find(|(_, _, s, c)| s == space && *c == count) {
                    Some((_, lanes, _, _)) => *lanes = lanes.or(WarpMask::lane(lane)),
                    None => out.push((warp as u32, WarpMask::lane(lane), *space, count)),
                }
            }
        }
        out
    }

    pub(crate) fn learn(&self, warp: usize, mask: WarpMask, facts: &[FenceFact]) {
        if facts.is_empty() {
            return;
        }
        // Lanes that knew the same learn the same.
        let mut merged: Vec<(Known, Known)> = Vec::new();
        for lane in mask {
            let mut known = self.known[warp * crate::WARP_SIZE + lane].waited();
            let old = Arc::clone(&known);
            if let Some((_, new)) = merged.iter().find(|(was, _)| Arc::ptr_eq(was, &old)) {
                *known = Arc::clone(new);
                continue;
            }
            let mut next = (**known).clone();
            for &(w, lanes, space, count) in facts {
                let same = |e: &&FenceFact| e.0 == w && e.2 == space;
                if next.iter().filter(same).any(|e| e.3 >= count && lanes.and_not(e.1).is_empty()) {
                    continue;
                }
                next.retain(|e| !(e.0 == w && e.2 == space && e.3 <= count && e.1.and_not(lanes).is_empty()));
                next.push((w, lanes, space, count));
            }
            let next = Arc::new(next);
            merged.push((old, Arc::clone(&next)));
            *known = next;
        }
    }

    pub(crate) fn known(&self, warp: usize, lane: u8) -> Known {
        Arc::clone(&self.known[warp * crate::WARP_SIZE + lane as usize].waited())
    }
}

/// Every requirement on `bytes` names its giving threads, and `known` holds a fence of each covering `storage`
/// numbered past its give.
pub(super) fn debts_paid(debts: &[(SpanSet, Option<Owers>)], bytes: &SpanSet, known: &[FenceFact], storage: StorageKey) -> bool {
    let mut covered = Vec::new();
    for (spans, owers) in debts.iter().filter(|(spans, _)| spans.overlaps_set(bytes)) {
        let Some(owers) = owers else { return false };
        let paid = owers.iter().all(|&(thread, at)| {
            let (warp, lane) = (thread / crate::WARP_SIZE as u32, thread as usize % crate::WARP_SIZE);
            known.iter().any(|&(w, lanes, space, count)| w == warp && lanes.contains(lane) && count > at && space.covers(storage))
        });
        if !paid {
            return false;
        }
        covered.push(spans);
    }
    SpanSet::union_all(covered).covers_set(bytes)
}

pub(super) const TM_SEVERAL: u32 = u32::MAX;

/// 1-based: 0 is no thread (`ProxyTag::tm_acquired`).
pub(crate) fn tm_thread(warp: usize, lane: u8) -> u32 {
    (warp * crate::WARP_SIZE + lane as usize) as u32 + 1
}

pub(super) fn tm_writer_releases<'a>(owners: &'a [Owner], states: &'a [LaneState], thread: u32, takes: &'a [Stamp]) -> impl Iterator<Item = (Stamp, MemoryScope)> + 'a {
    takes
        .iter()
        .filter(move |t| thread != 0 && matches!(owners[t.p as usize], Owner::Lane(w, l) if tm_thread(w, l) == thread))
        .flat_map(move |t| {
            states[t.p as usize]
                .tm_release
                .iter()
                .filter(move |(_, s, _)| *s > t.s)
                .map(move |&(e, s, scope)| (Stamp { p: t.p, e, s, op: None, operand: NO_OPERAND }, scope))
        })
}

impl ProxyTag {
    pub(crate) fn union(self, other: Self) -> Self {
        Self {
            generic: self.generic || other.generic,
            generic_read: self.generic_read || other.generic_read,
            asynchronous: self.asynchronous || other.asynchronous,
            tm_written: self.tm_written || other.tm_written,
            tm_unreleased: self.tm_unreleased || other.tm_unreleased,
            tm_narrow: self.tm_narrow || other.tm_narrow,
            tm_acquired: if self.tm_acquired == other.tm_acquired { self.tm_acquired } else { 0 },
        }
    }

    pub(super) fn tensormap(self) -> Self {
        Self { tm_written: self.tm_written, tm_unreleased: self.tm_unreleased, tm_narrow: self.tm_narrow, tm_acquired: self.tm_acquired, ..Self::default() }
    }

    #[inline]
    pub(super) fn needs_fence(self, proxy: Proxy, class: AccessClass) -> bool {
        let write = class != AccessClass::Read;
        match proxy {
            Proxy::Async => self.generic || (self.generic_read && write),
            Proxy::Generic => self.asynchronous && write,
            // Checked by its own rule (`ShadowAccess::record`).
            Proxy::TensorMap => false,
        }
    }
}

/// A cross-proxy fence is needed per memory location (PTX memory consistency
/// model, proxies), so bytes with no requirement of their own take none from
/// other bytes of the same handoff.
///
/// `3`: who can pay the fence requirements of `0` on the giving side after the give (B-later-fence). Every byte
/// tagged with one is under an entry: the giving threads whose own accesses are its only source, with their fence
/// counts at the give (`ThreadFences`), or `None` (another source: an inherited requirement, an async-proxy write).
#[derive(Clone, Debug, Default)]
pub(crate) struct ProxyTags(
    pub(super) Vec<(ProxyTag, SpanSet)>,
    pub(super) Vec<(Pending, SpanSet)>,
    pub(super) Vec<(Pending, SpanSet)>,
    pub(super) Vec<(SpanSet, Option<Owers>)>,
);

/// A TCGEN access handed over with Tensor Memory. While it is incomplete, the
/// taker's first TCGEN access to the bytes must be pipelined after it (issued
/// by the same warp, a pair of the PTX 9.7.18.6.2 table) or follow its
/// completion.
#[derive(Clone, Debug)]
pub(crate) struct Pending {
    pub(super) actor: ActorKey,
    /// The work's number in its actor's program order (`LaunchState::tcgen_issued`).
    pub(super) epoch: u32,
    pub(super) info: Arc<pipeline::PipeInfo>,
    pub(super) operand: u8,
    pub(super) class: AccessClass,
    pub(super) proxy: Proxy,
    pub(super) op: Option<TcgenOp>,
    /// W-tcgen: a giver observed the work's completion (its wait::ld/st, a commit's barrier) without
    /// `fence::before_thread_sync`; the taker's conflicting access is a warning, not an error.
    pub(super) unfenced: bool,
}

impl Pending {
    fn same(&self, other: &Pending) -> bool {
        self.actor == other.actor && self.epoch == other.epoch && *self.info == *other.info && self.operand == other.operand && self.class == other.class && self.proxy == other.proxy
            && self.unfenced == other.unfenced
    }
}

/// Whether a TCGEN access needs no `tcgen05.fence::after_thread_sync` after
/// the take of Tensor Memory whose earlier TCGEN accesses are `observed`.
/// PTX 9.7.18.6.4.1: a pipelined pair of the same thread needs "no
/// explicit ordering mechanism"; 9.7.18.6.2: "Instructions issued by
/// different warps are always non-pipelined". So every earlier access to
/// these bytes that conflicts with this one must be of the same thread and
/// pair with it, directly or through a later access `between` of the same
/// thread to these bytes that it pairs with and that conflicts with this
/// one (the race check orders this access after that one; pairs compose,
/// 9.7.18.6.2). Without a known earlier access the fence stays required.
#[allow(clippy::too_many_arguments)]
pub(super) fn tcgen_exempt(
    observed: &[(Pending, SpanSet)],
    between: &[(ActorKey, &pipeline::PipeInfo, u8, AccessClass)],
    bytes: &SpanSet,
    actor: ActorKey,
    info: &pipeline::PipeInfo,
    operand: u8,
    class: AccessClass,
) -> bool {
    let Some(later) = info.operands.get(operand as usize) else { return false };
    let same = |a: ActorKey, b: ActorKey| a.warp == b.warp && a.lane == b.lane;
    let mut any = false;
    for (earlier, spans) in observed {
        if !spans.overlaps_set(bytes) {
            continue;
        }
        any = true;
        if earlier.class == AccessClass::Read && class == AccessClass::Read {
            continue;
        }
        let Some(first) = earlier.info.operands.get(earlier.operand as usize) else { return false };
        if !same(earlier.actor, actor) {
            return false;
        }
        let direct = pipeline::pairs(&earlier.info, *first, info, *later);
        let chained = || {
            between.iter().any(|(by, middle, o, c)| {
                same(*by, actor)
                    && !(*c == AccessClass::Read && class == AccessClass::Read)
                    && middle.operands.get(*o as usize).is_some_and(|m| pipeline::pairs(&earlier.info, *first, middle, *m))
            })
        };
        if !(direct || chained()) {
            return false;
        }
    }
    any
}

pub(super) fn tcgen_between<'p>(owners: &[Owner], pipelines: &'p pipeline::Pipelines, cell: &Cell) -> Vec<(ActorKey, &'p pipeline::PipeInfo, u8, AccessClass)> {
    cell.write
        .iter()
        .chain(cell.reads.iter())
        .filter_map(|record| match owners[record.stamp.p as usize] {
            Owner::Actor(actor) => pipelines.info(record.stamp.p, record.stamp.e).map(|info| (actor, info, record.stamp.operand, record.class)),
            Owner::Lane(..) => None,
        })
        .collect()
}

impl ProxyTags {
    pub(super) fn add_observed(&mut self, observed: Pending, spans: &SpanSet) {
        if spans.is_empty() {
            return;
        }
        match self.2.iter_mut().find(|(p, _)| p.same(&observed)) {
            Some((_, all)) => *all = all.union(spans),
            None => self.2.push((observed, spans.clone())),
        }
    }

    pub(crate) fn observed_at(&self, spans: &SpanSet) -> Vec<(Pending, SpanSet)> {
        self.2
            .iter()
            .map(|(p, bytes)| (p.clone(), bytes.intersection(spans)))
            .filter(|(_, bytes)| !bytes.is_empty())
            .collect()
    }

    pub(super) fn add_pending(&mut self, pending: Pending, spans: &SpanSet) {
        if spans.is_empty() {
            return;
        }
        match self.1.iter_mut().find(|(p, _)| p.same(&pending)) {
            Some((_, all)) => *all = all.union(spans),
            None => self.1.push((pending, spans.clone())),
        }
    }

    pub(crate) fn pending_at(&self, spans: &SpanSet) -> Vec<(Pending, SpanSet)> {
        self.1
            .iter()
            .map(|(p, bytes)| (p.clone(), bytes.intersection(spans)))
            .filter(|(_, bytes)| !bytes.is_empty())
            .collect()
    }

    /// `owers`: who pays the requirement on the giving side, `None` if no giving thread can alone.
    pub(super) fn add_owed(&mut self, tag: ProxyTag, spans: &SpanSet, owers: Option<Owers>) {
        if tag == ProxyTag::default() || spans.is_empty() {
            return;
        }
        self.add_tag(tag, spans);
        if tag.generic || tag.generic_read || tag.asynchronous {
            self.owe(spans, owers);
        }
    }

    fn add_tag(&mut self, tag: ProxyTag, spans: &SpanSet) {
        match self.0.iter_mut().find(|(t, _)| *t == tag) {
            Some((_, all)) => *all = all.union(spans),
            None => self.0.push((tag, spans.clone())),
        }
    }

    fn owe(&mut self, spans: &SpanSet, owers: Option<Owers>) {
        if spans.is_empty() {
            return;
        }
        let same = |o: &Option<Owers>| match (o, &owers) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || **a == **b,
            _ => false,
        };
        match self.3.iter_mut().find(|(_, o)| same(o)) {
            Some((all, _)) => *all = all.union(spans),
            None => self.3.push((spans.clone(), owers)),
        }
    }

    pub(crate) fn merge(&mut self, other: &ProxyTags) {
        for (tag, spans) in &other.0 {
            if *tag != ProxyTag::default() && !spans.is_empty() {
                self.add_tag(*tag, spans);
            }
        }
        for (spans, owers) in &other.3 {
            self.owe(spans, owers.clone());
        }
        for (pending, spans) in &other.1 {
            self.add_pending(pending.clone(), spans);
        }
        for (observed, spans) in &other.2 {
            self.add_observed(observed.clone(), spans);
        }
    }

    pub(crate) fn at(&self, spans: &SpanSet) -> ProxyTag {
        self.0.iter().filter(|(_, tagged)| tagged.overlaps_set(spans)).fold(ProxyTag::default(), |all, (tag, _)| all.union(*tag))
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty() && self.1.is_empty()
    }

    pub(crate) fn overlaps(&self, spans: &SpanSet) -> bool {
        self.0.iter().any(|(_, s)| s.overlaps_set(spans))
            || self.1.iter().any(|(_, s)| s.overlaps_set(spans))
            || self.2.iter().any(|(_, s)| s.overlaps_set(spans))
    }

    pub(crate) fn spans(&self) -> SpanSet {
        SpanSet::union_all(self.0.iter().map(|(_, s)| s).chain(self.1.iter().map(|(_, s)| s)))
    }

    pub(crate) fn clear(&mut self, spans: &SpanSet) {
        for (_, tagged) in &mut self.0 {
            if tagged.overlaps_set(spans) {
                *tagged = tagged.difference(spans);
            }
        }
        self.0.retain(|(_, tagged)| !tagged.is_empty());
        for (owed, _) in &mut self.3 {
            if owed.overlaps_set(spans) {
                *owed = owed.difference(spans);
            }
        }
        self.3.retain(|(owed, _)| !owed.is_empty());
        for (_, bytes) in self.1.iter_mut().chain(self.2.iter_mut()) {
            if bytes.overlaps_set(spans) {
                *bytes = bytes.difference(spans);
            }
        }
        self.1.retain(|(_, bytes)| !bytes.is_empty());
        self.2.retain(|(_, bytes)| !bytes.is_empty());
    }

    pub(crate) fn covered(&self, covered: impl Fn(StorageKey) -> bool) -> ProxyTags {
        let keep = |set: &SpanSet| SpanSet::union_all(set.by_storage().iter().filter(|part| part.storage().is_some_and(&covered)));
        let mut out = ProxyTags::default();
        for (tag, tagged) in &self.0 {
            out.add_tag(*tag, &keep(tagged));
        }
        for (owed, owers) in &self.3 {
            out.owe(&keep(owed), owers.clone());
        }
        out.0.retain(|(_, tagged)| !tagged.is_empty());
        for (pending, bytes) in &self.1 {
            out.add_pending(pending.clone(), &keep(bytes));
        }
        out
    }

    pub(crate) fn drop_covered(&mut self, covered: impl Fn(StorageKey) -> bool) {
        let keep = |set: &SpanSet| SpanSet::union_all(set.by_storage().iter().filter(|part| part.storage().is_some_and(|s| !covered(s))));
        for (_, tagged) in &mut self.0 {
            *tagged = keep(tagged);
        }
        self.0.retain(|(_, tagged)| !tagged.is_empty());
        for (owed, _) in &mut self.3 {
            *owed = keep(owed);
        }
        self.3.retain(|(owed, _)| !owed.is_empty());
        for (_, bytes) in &mut self.1 {
            *bytes = keep(bytes);
        }
        self.1.retain(|(_, bytes)| !bytes.is_empty());
    }

    pub(crate) fn tags_within(&self, spans: &SpanSet) -> ProxyTags {
        let mut out = ProxyTags::default();
        for (tag, tagged) in &self.0 {
            let tagged = tagged.intersection(spans);
            if !tagged.is_empty() {
                out.add_tag(*tag, &tagged);
            }
        }
        for (owed, owers) in &self.3 {
            out.owe(&owed.intersection(spans), owers.clone());
        }
        out
    }

    pub(crate) fn within(&self, spans: &SpanSet) -> ProxyTags {
        let mut out = self.tags_within(spans);
        for (pending, bytes) in &self.1 {
            out.add_pending(pending.clone(), &bytes.intersection(spans));
        }
        for (observed, bytes) in &self.2 {
            out.add_observed(observed.clone(), &bytes.intersection(spans));
        }
        out
    }
}
