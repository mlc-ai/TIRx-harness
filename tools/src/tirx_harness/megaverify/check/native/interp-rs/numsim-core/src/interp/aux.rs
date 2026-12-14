//! Engine bookkeeping that is *not* protocol state (that lives in
//! [`crate::sync::SyncTable`]).
//!
//! Everything here is deterministic (ordered maps where iteration order is
//! observable).

use crate::arena::{AllocId, Arena, ByteSpan};
use crate::observe::{AsyncClass, CtaId, WarpId, WordWriter};
use crate::program::Proxy;
use crate::sync::{AsyncId, Completion, FxBuild, ResourceId};
use crate::value::WarpMask;
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsyncMeta {
    pub lane: u8,
    pub class: AsyncClass,
    pub proxy: Proxy,
    pub phases: Vec<(ResourceId, u64)>,
    pub fill_pattern: Vec<u8>,
    pub tf32_round: bool,
    pub report: Option<crate::program::ReportMode>,
    pub lut_b: Option<u32>,
    /// `st.async` / `red.async` (PTX §9.7.10.12, §9.7.15.7): the landing
    /// is performed in the generic proxy as a strong release write at this
    /// scope.
    pub strong: Option<crate::program::Scope>,
    pub bit_frags: Vec<BitFrag>,
    pub a_reads: Vec<(AllocId, ByteSpan)>,
    pub is_a_read: bool,
    /// `cp.async.bulk .ignore_oob` dead destination bytes: written as zero
    /// and left *uninitialized*, so a later read reports.
    pub dead: Vec<(AllocId, ByteSpan)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitFrag {
    pub global: (AllocId, u64),
    pub smem: (AllocId, u64),
    pub src_shift: u8,
    pub tgt_shift: u8,
    pub mask: u8,
}

pub type LayoutRegion = (crate::program::PredId, AllocId, u64, u64, u64, Vec<i64>);

pub type MmaFootprint = Vec<(crate::observe::TcgenRole, Vec<(AllocId, crate::arena::ByteSpan)>)>;

#[derive(Clone, Debug, Default)]
pub struct GroupTracker {
    pub open: HashMap<ResourceId, Vec<AsyncId>, FxBuild>,
    open_ops: HashSet<AsyncId, FxBuild>,
    pub members: HashMap<(ResourceId, u64), Vec<AsyncId>, FxBuild>,
    pub pending: HashMap<(ResourceId, u64), u32, FxBuild>,
    pub op_groups: HashMap<AsyncId, Vec<(ResourceId, u64)>, FxBuild>,
    pub landed_open: HashSet<AsyncId, FxBuild>,
    pub arrivals: HashMap<(ResourceId, u64), Vec<Completion>, FxBuild>,
}

impl GroupTracker {
    pub fn issue(&mut self, res: ResourceId, op: AsyncId) {
        self.open.entry(res).or_default().push(op);
        self.open_ops.insert(op);
    }

    pub fn commit(&mut self, res: ResourceId, ordinal: u64) -> Vec<Completion> {
        let ops = self.open.remove(&res).unwrap_or_default();
        for op in &ops {
            self.open_ops.remove(op);
        }
        if ops.is_empty() {
            // An empty group is born complete in the protocol state
            // (`async_group::close`): a milestone completion would never be
            // enabled and would sit in the queue forever.
            self.members.insert((res, ordinal), ops);
            return Vec::new();
        }
        let mut pending = 0u32;
        for &op in &ops {
            if self.landed_open.remove(&op) {
                continue;
            }
            pending += 1;
            self.op_groups.entry(op).or_default().push((res, ordinal));
        }
        self.members.insert((res, ordinal), ops);
        if pending == 0 {
            milestones(res, ordinal)
        } else {
            self.pending.insert((res, ordinal), pending);
            Vec::new()
        }
    }

    pub fn landed(&mut self, op: AsyncId, still_open: bool) -> Vec<Completion> {
        let mut out = Vec::new();
        if let Some(groups) = self.op_groups.remove(&op) {
            for key in groups {
                if let Some(n) = self.pending.get_mut(&key) {
                    *n -= 1;
                    if *n == 0 {
                        self.pending.remove(&key);
                        out.extend(milestones(key.0, key.1));
                    }
                }
            }
        }
        if still_open {
            self.landed_open.insert(op);
        }
        out
    }

    pub fn is_open(&self, op: AsyncId) -> bool {
        self.open_ops.contains(&op)
    }
}

fn milestones(res: ResourceId, ordinal: u64) -> Vec<Completion> {
    use crate::sync::async_group::Milestone;
    vec![
        Completion::GroupMilestone { res, ordinal, milestone: Milestone::ReadsDone },
        Completion::GroupMilestone { res, ordinal, milestone: Milestone::FullyDone },
    ]
}

#[derive(Clone, Debug)]
pub struct WordRegion {
    pub span: ByteSpan,
    pub init: Vec<u8>,
    pub log: Vec<(Vec<ByteSpan>, Vec<u8>, WordWriter)>,
    pub count: usize,
    pub overflow: bool,
}

/// A region with more writes is marked `overflow` and its `wait_until`
/// verdicts fail closed, never computed on a truncated history.
pub const MAX_WORD_HISTORY: usize = 1 << 16;

#[derive(Clone, Debug, Default)]
pub struct WordTable {
    pub regions: HashMap<AllocId, Vec<WordRegion>>,
    max_len: HashMap<AllocId, u64>,
    dirty: Vec<(AllocId, ByteSpan)>,
    dirty_set: HashSet<(AllocId, u64, u64)>,
    pub images: bool,
    /// Lazily declared words (count-only mode): a word's region is created
    /// on its first write or wait, so a kernel declaring 10^5+ words pays
    /// only for the words it touches.
    arrays: HashMap<AllocId, Vec<(u64, u64, u64)>>,
}

impl WordTable {
    pub fn is_empty(&self) -> bool {
        self.regions.is_empty() && self.arrays.is_empty()
    }

    #[inline]
    pub fn tracks(&self, alloc: AllocId) -> bool {
        !self.is_empty() && (self.regions.contains_key(&alloc) || self.arrays.contains_key(&alloc))
    }

    pub fn declare_words(&mut self, arena: &Arena, alloc: AllocId, spans: &[ByteSpan]) {
        if self.images {
            for &s in spans {
                self.declare(arena, alloc, s);
            }
            return;
        }
        let mut i = 0;
        while i < spans.len() {
            let (base, w) = (spans[i].start, spans[i].len);
            let mut j = i + 1;
            while j < spans.len() && spans[j].len == w && spans[j].start == base + (j - i) as u64 * w {
                j += 1;
            }
            if w > 0 {
                self.arrays.entry(alloc).or_default().push((base, w, (j - i) as u64));
            }
            i = j;
        }
    }

    pub fn declare_array(&mut self, alloc: AllocId, base: u64, w: u64, n: u64) {
        debug_assert!(!self.images, "lazy words have no declaration image");
        if w > 0 && n > 0 {
            self.arrays.entry(alloc).or_default().push((base, w, n));
        }
    }

    pub fn materialize(&mut self, alloc: AllocId, span: ByteSpan) {
        let Some(arrays) = self.arrays.get(&alloc) else { return };
        let mut new: Vec<ByteSpan> = Vec::new();
        for &(base, w, n) in arrays {
            let end = base + w * n;
            let (lo, hi) = (span.start.max(base), span.end().max(span.start + 1).min(end));
            if lo >= hi {
                continue;
            }
            for k in (lo - base) / w..(hi - base).div_ceil(w) {
                new.push(ByteSpan::new(base + k * w, w));
            }
        }
        for s in new {
            if self.position(alloc, s).is_none() {
                self.insert(alloc, WordRegion { span: s, init: Vec::new(), log: Vec::new(), count: 0, overflow: false });
            }
        }
    }

    fn arrays_overlap(&self, alloc: AllocId, span: ByteSpan) -> bool {
        self.arrays.get(&alloc).is_some_and(|v| v.iter().any(|&(base, w, n)| span.start < base + w * n && base < span.end()))
    }

    fn mark(&mut self, alloc: AllocId, span: ByteSpan) {
        if self.dirty_set.insert((alloc, span.start, span.len)) {
            self.dirty.push((alloc, span));
        }
    }

    pub fn dirty(&self) -> Vec<(AllocId, ByteSpan)> {
        let mut v = self.dirty.clone();
        v.sort_by_key(|&(a, s)| (a, s.start, s.len));
        v
    }

    pub fn clear_dirty(&mut self) {
        self.dirty.clear();
        self.dirty_set.clear();
    }

    pub fn has(&self, alloc: AllocId) -> bool {
        self.regions.get(&alloc).is_some_and(|rs| !rs.is_empty()) || self.arrays.contains_key(&alloc)
    }

    fn window(&self, alloc: AllocId, span: ByteSpan) -> std::ops::Range<usize> {
        let Some(rs) = self.regions.get(&alloc) else { return 0..0 };
        let ml = self.max_len.get(&alloc).copied().unwrap_or(0);
        let lo_start = span.start.saturating_sub(ml);
        let lo = rs.partition_point(|r| r.span.start < lo_start);
        let hi = rs.partition_point(|r| r.span.start < span.end().max(span.start + 1));
        lo..hi.max(lo)
    }

    pub fn position(&self, alloc: AllocId, span: ByteSpan) -> Option<usize> {
        self.regions.get(&alloc)?.binary_search_by_key(&(span.start, span.len), |r| (r.span.start, r.span.len)).ok()
    }

    pub fn exact(&self, alloc: AllocId, span: ByteSpan) -> Option<&WordRegion> {
        let i = self.position(alloc, span)?;
        self.regions.get(&alloc).map(|rs| &rs[i])
    }

    pub fn exact_mut(&mut self, alloc: AllocId, span: ByteSpan) -> Option<&mut WordRegion> {
        let i = self.position(alloc, span)?;
        self.regions.get_mut(&alloc).map(|rs| &mut rs[i])
    }

    pub fn insert(&mut self, alloc: AllocId, r: WordRegion) -> usize {
        let ml = self.max_len.entry(alloc).or_insert(0);
        *ml = (*ml).max(r.span.len);
        let rs = self.regions.entry(alloc).or_default();
        match rs.binary_search_by_key(&(r.span.start, r.span.len), |t| (t.span.start, t.span.len)) {
            Ok(i) => i,
            Err(i) => {
                rs.insert(i, r);
                i
            }
        }
    }

    pub fn overlaps(&self, alloc: AllocId, spans: impl Iterator<Item = ByteSpan> + Clone) -> bool {
        if spans.clone().any(|s| self.arrays_overlap(alloc, s)) {
            return true;
        }
        let Some(rs) = self.regions.get(&alloc) else { return false };
        spans.into_iter().any(|s| rs[self.window(alloc, s)].iter().any(|r| s.overlaps(r.span)))
    }

    pub fn region(&self, alloc: AllocId, span: ByteSpan) -> Option<&WordRegion> {
        let rs = self.regions.get(&alloc)?;
        rs[self.window(alloc, span)].iter().find(|r| r.span.start <= span.start && span.end() <= r.span.end())
    }

    pub fn region_at(&self, alloc: AllocId, at: u64) -> Option<&WordRegion> {
        self.region(alloc, ByteSpan::new(at, 1))
    }

    pub fn declare(&mut self, arena: &Arena, alloc: AllocId, span: ByteSpan) {
        if self.position(alloc, span).is_some() {
            return;
        }
        let init = snapshot(arena, alloc, span);
        self.insert(alloc, WordRegion { span, init, log: Vec::new(), count: 0, overflow: false });
        self.mark(alloc, span);
    }

    /// Entries are (write `Access`, lane) pairs in delivery order, lanes
    /// ascending. Returns the writer of the entry this write follows in the
    /// first region it touches (coherence order): `None` without a history.
    pub fn log_lane(&mut self, alloc: AllocId, span: ByteSpan, bytes: &[u8], writer: WordWriter) -> Option<WordWriter> {
        if self.arrays.contains_key(&alloc) {
            self.materialize(alloc, span);
        }
        let images = self.images;
        let w = self.window(alloc, span);
        let Some(rs) = self.regions.get_mut(&alloc) else { return None };
        let mut touched: Vec<ByteSpan> = Vec::new();
        let mut previous = None;
        for r in rs[w].iter_mut() {
            if !span.overlaps(r.span) {
                continue;
            }
            touched.push(r.span);
            if r.count >= MAX_WORD_HISTORY {
                r.overflow = true;
                continue;
            }
            r.count += 1;
            if !images {
                continue;
            }
            if touched.len() == 1 {
                previous = Some(r.log.iter().rev().find(|e| e.0.iter().any(|s| s.overlaps(span))).map_or(WordWriter::Init, |e| e.2));
            }
            let mut img = r.log.last().map(|e| e.1.clone()).unwrap_or_else(|| r.init.clone());
            let lo = span.start.max(r.span.start);
            let hi = span.end().min(r.span.end());
            for x in lo..hi {
                img[(x - r.span.start) as usize] = bytes[(x - span.start) as usize];
            }
            r.log.push((vec![span], img, writer));
        }
        for t in touched {
            self.mark(alloc, t);
        }
        previous
    }

    /// Only for the single writer of `span` (e.g. an async landing).
    pub fn log_from_arena(&mut self, arena: &Arena, alloc: AllocId, span: ByteSpan) {
        if !self.overlaps(alloc, std::iter::once(span)) {
            return;
        }
        let bytes = snapshot(arena, alloc, span);
        self.log_lane(alloc, span, &bytes, WordWriter::Other);
    }

    pub fn overflowed(&self, alloc: AllocId, span: ByteSpan) -> bool {
        self.region(alloc, span).is_some_and(|r| r.overflow)
    }

    /// Each entry's value and writer, entry 0 the initial value.
    pub fn history(&self, alloc: AllocId, span: ByteSpan) -> Option<Vec<(u64, WordWriter)>> {
        let r = self.region(alloc, span)?;
        let lo = (span.start - r.span.start) as usize;
        let hi = lo + span.len as usize;
        let val = |img: &[u8]| {
            let mut b = [0u8; 8];
            b[..hi - lo].copy_from_slice(&img[lo..hi]);
            u64::from_le_bytes(b)
        };
        let mut out = vec![(val(&r.init), WordWriter::Init)];
        for (hit, img, writer) in &r.log {
            if hit.iter().any(|s| s.overlaps(span)) {
                out.push((val(img), *writer));
            }
        }
        Some(out)
    }
}

fn snapshot(arena: &Arena, alloc: AllocId, span: ByteSpan) -> Vec<u8> {
    arena.read_raw(alloc, span)
}

#[derive(Clone, Debug, Default)]
pub struct VerdictCache {
    pub evaluated: [usize; 32],
    pub bits: Vec<Vec<u64>>,
    pub captures: Vec<Vec<u64>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RedAcc {
    pub popc: u64,
    pub all: bool,
    pub any: bool,
    pub started: bool,
}

/// A warp's partial-mask arrival at a non-`.aligned` named barrier: the
/// executing lanes wait for the rest of the warp (PTX §9.7.15.1); one
/// warp arrival happens when the arrived lanes cover the non-exited ones.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamedPartial {
    pub id: u8,
    pub flavor: u8,
    pub count: u64,
    pub lanes: crate::value::WarpMask,
    pub waiting: crate::value::WarpMask,
    pub gen: Option<u64>,
    pub red: RedAcc,
}

#[derive(Clone, Debug)]
pub struct ClusterPartial {
    pub gather: crate::sync::cluster::Gather,
    pub pass: [Option<ClusterPass>; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct ClusterPass {
    pub lanes: crate::value::WarpMask,
    pub waiting: crate::value::WarpMask,
    pub passed: bool,
}

#[derive(Clone, Debug, Default)]
pub struct SetmaxRendezvous {
    pub arrived: Vec<u32>,
    pub inc: bool,
    pub count: u32,
    pub epoch: u64,
}

#[derive(Clone, Debug, Default)]
pub struct PairRendezvous {
    pub first: Option<(CtaId, WarpId)>,
    pub epoch: u64,
    pub results: BTreeMap<u64, u32>,
    pub participants: BTreeMap<u64, Vec<WarpId>>,
}

#[derive(Clone, Debug, Default)]
pub struct GridBarrier {
    pub gen: u64,
    pub arrived: HashSet<WarpId>,
}

/// A latched `mbarrier` wait: (target, command, lanes, observed generation).
pub type LatchedWait = (ResourceId, crate::sync::SyncCmd, WarpMask, Option<u64>);
pub type DeferredPublish = (ResourceId, u64, Vec<AsyncId>);

/// Claims are made only on the main arena (the serial phase, or a single
/// partition), so their order is deterministic.
#[derive(Debug, Default)]
pub struct ClcTasks {
    cancelled: std::sync::atomic::AtomicU64,
    start: std::sync::Mutex<std::collections::VecDeque<u32>>,
    claim: Option<std::sync::Mutex<std::collections::VecDeque<u32>>>,
}

impl ClcTasks {
    pub fn new(clusters: u32, subset: Option<Vec<u32>>) -> Self {
        let (start, claim) = match subset {
            Some(subset) => (
                (0..clusters).filter(|c| subset.contains(c)).collect(),
                Some(std::sync::Mutex::new((0..clusters).filter(|c| !subset.contains(c)).collect())),
            ),
            None => ((0..clusters).collect(), None),
        };
        ClcTasks { cancelled: Default::default(), start: std::sync::Mutex::new(start), claim }
    }

    fn claims(&self) -> std::sync::MutexGuard<'_, std::collections::VecDeque<u32>> {
        let queue = self.claim.as_ref().unwrap_or(&self.start);
        queue.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn claimable(&self) -> bool {
        !self.claims().is_empty()
    }

    pub fn try_cancel(&self) -> Option<u32> {
        let claimed = self.claims().pop_front();
        if claimed.is_some() {
            self.cancelled.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        claimed
    }

    pub fn cancelled(&self) -> u64 {
        self.cancelled.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn next_start(&self) -> Option<u32> {
        self.start.lock().unwrap_or_else(|e| e.into_inner()).front().copied()
    }

    pub fn started(&self) {
        self.start.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
    }

    pub fn unstarted(&self) -> usize {
        self.start.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

#[derive(Clone, Debug, Default)]
pub struct LaunchAux {
    pub clc: std::sync::Arc<ClcTasks>,
    /// Set when a Task declares a reference.
    pub numerics: Option<crate::numerics::Shared>,
    pub numerics_local: crate::numerics::Local,
    pub kernel: u32,
    pub diagnostics: Vec<crate::report::Finding>,
    pub uninit_seen: HashSet<(crate::site::SiteId, AllocId, ByteSpan)>,
    pub reg_allocs: Vec<AllocId>,
    pub groups: GroupTracker,
    pub async_meta: HashMap<AsyncId, AsyncMeta>,
    pub words: WordTable,
    pub wants_history: bool,
    pub capture_reads: Option<Vec<(AllocId, ByteSpan)>>,
    pub bar_red: HashMap<(CtaId, u8, u64), RedAcc>,
    pub verdicts: HashMap<(WarpId, crate::program::Pc, AllocId, u64), VerdictCache>,
    pub bar_aligned: HashMap<(CtaId, u8, u64), u64>,
    pub wg_credited: HashSet<(CtaId, u8, u64, u32)>,
    pub setmax: HashMap<(CtaId, u32), SetmaxRendezvous>,
    pub tcgen_pairs: HashMap<(CtaId, u8), PairRendezvous>,
    pub tcgen_last: HashMap<CtaId, AsyncId>,
    pub tcgen_last_thread: HashMap<(WarpId, u8), AsyncId>,
    pub tcgen_collectors: HashMap<(WarpId, u8), u8>,
    pub tcgen_uncommitted: HashMap<(WarpId, u8), Vec<AsyncId>>,
    pub tcgen_ldst: HashMap<WarpId, Vec<(AsyncId, WarpMask, bool)>>,
    pub grid: GridBarrier,
    pub mbar_reports: HashMap<(ResourceId, u64), bool>,
    pub warp_sync: HashMap<WarpId, (WarpMask, u64)>,
    pub exited_warps: u32,
    pub tmap_dirty: HashMap<(AllocId, u64), WarpId>,
    pub tmap_published: HashMap<(AllocId, u64), u64>,
    pub tmap_acquired: HashMap<(CtaId, AllocId, u64), u64>,
    pub mbar_latch: HashMap<(WarpId, crate::program::Pc), Vec<LatchedWait>>,
    pub cta_exited: HashMap<CtaId, u64>,
    pub named_implicit: HashMap<(CtaId, u8), u64>,
    /// Thread count a blocked `bar.sync`/`bar.red` registered with (its
    /// Protocol event, logged at completion, carries that contribution even
    /// if exits shrank the count-less barrier meanwhile).
    pub named_registered: HashMap<WarpId, u64>,
    pub named_partial: HashMap<WarpId, NamedPartial>,
    pub cluster_partial: HashMap<WarpId, ClusterPartial>,
    pub tcgen_shared_reads: HashMap<(WarpId, u8), Vec<AsyncId>>,
    pub tcgen_inflight: HashMap<(WarpId, u8), Vec<AsyncId>>,
    pub tcgen_inflight_shared: HashMap<(WarpId, u8), Vec<AsyncId>>,
    pub tcgen_commits: HashMap<(WarpId, u8), Vec<AsyncId>>,
    /// A pure function of the key, and a pipeline reissues the same few.
    pub mma_footprints: HashMap<(crate::sync::completion::TcgenMmaPayload, Option<u32>), MmaFootprint, FxBuild>,
    /// The layout is a pure function of the key.
    pub layout_spans: HashMap<LayoutRegion, Option<Vec<(AllocId, crate::arena::ByteSpan)>>, FxBuild>,
    pub cp_async_unpublished: HashMap<(WarpId, u8), Vec<AsyncId>>,
    pub cp_arrive_publish: HashMap<(ResourceId, u64), Vec<DeferredPublish>, FxBuild>,
    pub next_async: u64,
    pub serial_request: bool,
}

impl LaunchAux {
    pub fn next_async_id(&mut self) -> AsyncId {
        let id = AsyncId(self.next_async);
        self.next_async += 1;
        id
    }

}
