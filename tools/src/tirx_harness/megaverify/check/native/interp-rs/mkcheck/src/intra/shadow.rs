use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Record {
    pub(super) stamp: Stamp,
    pub(super) class: AccessClass,
    pub(super) proxy: Proxy,
    /// Exact bytes (low offset bits, length) and scope: two strong accesses of
    /// the same bytes whose scopes each include the other's thread are morally
    /// strong and do not race (PTX memory model).
    pub(super) strong: Option<(u32, u16, Strong)>,
    /// The instance's holds with ids up to this existed when the access was made (`attribution`).
    pub(super) holds: u64,
}

fn morally_strong(a: Option<(u32, u16, Strong)>, b: Option<(u32, u16, Strong)>) -> bool {
    match (a, b) {
        (Some((ao, al, a)), Some((bo, bl, b))) => {
            ao == bo && al == bl && (a.wide || a.cta == b.cta) && (b.wide || b.cta == a.cta)
        }
        _ => false,
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Cell {
    pub(super) write: Option<Record>,
    pub(super) reads: Vec<Record>,
    /// The handoff requirements the bytes owe (`SeedGroups`), one per take.
    pub(super) seed: Option<usize>,
    /// A Launcher retake's requirement some taking lanes already bridged by a
    /// proxy fence after returning the bytes: an access ordered after one of
    /// their takes needs nothing more.
    pub(super) preseed: Option<(ProxyTag, usize)>,
    pub(super) pending_seed: Option<(u64, usize)>,
    pub(super) tcgen_seed: Option<(usize, u32)>,
}

pub(super) const NO_OBSERVED: u32 = u32::MAX;

/// The handoff requirements a cell owes: one (tag, the take's stamps as a seed set) per take of the bytes, so two
/// takes of the same bytes keep their own whichever was delivered last (I6). A requirement binds the accesses ordered
/// after its take. Cells name a group: equal requirements keep one class.
#[derive(Default)]
pub(super) struct SeedGroups {
    groups: Vec<Vec<(ProxyTag, usize)>>,
    ids: HashMap<Vec<(ProxyTag, usize)>, usize>,
}

impl SeedGroups {
    pub(super) fn get(&self, group: Option<usize>) -> &[(ProxyTag, usize)] {
        group.map_or(&[], |g| &self.groups[g])
    }

    fn id(&mut self, entries: Vec<(ProxyTag, usize)>) -> Option<usize> {
        if entries.is_empty() {
            return None;
        }
        if let Some(&g) = self.ids.get(&entries) {
            return Some(g);
        }
        self.groups.push(entries.clone());
        self.ids.insert(entries, self.groups.len() - 1);
        Some(self.groups.len() - 1)
    }

    /// `group` with `tag` added to the requirement of the take `set`.
    pub(super) fn with(&mut self, group: Option<usize>, set: usize, tag: ProxyTag) -> Option<usize> {
        let mut entries = self.get(group).to_vec();
        match entries.iter_mut().find(|(_, s)| *s == set) {
            Some((t, _)) => *t = t.union(tag),
            None => entries.push((tag, set)),
        }
        self.id(entries)
    }

    pub(super) fn map(&mut self, group: Option<usize>, f: impl Fn(ProxyTag) -> ProxyTag) -> Option<usize> {
        let entries = self.get(group).iter().map(|(t, s)| (f(*t), *s)).filter(|(t, _)| *t != ProxyTag::default()).collect();
        self.id(entries)
    }
}

/// Equal cells must have equal buckets (`Classes::merge`).
type CellBucket = (Option<(Participant, u32, u64)>, usize, Option<(Participant, u32, u64)>, Option<usize>, Option<usize>, Option<(u64, usize)>, Option<(usize, u32)>);

impl Cell {
    fn bucket(&self) -> CellBucket {
        let stamp = |record: &Record| (record.stamp.p, record.stamp.e, record.stamp.s);
        (
            self.write.as_ref().map(stamp),
            self.reads.len(),
            self.reads.last().map(stamp),
            self.seed,
            self.preseed.map(|(_, set)| set),
            self.pending_seed,
            self.tcgen_seed,
        )
    }
}

/// The shadow keeps one cell per class rather than per contiguous run: an
/// access costs the classes it touches, however its bytes lie in memory
/// (padding, strides, swizzles), and each byte sees exactly the cell it would
/// have in a per-byte shadow.
pub(super) struct Class {
    pub(super) spans: SpanSet,
    pub(super) cell: Cell,
    pages: Option<Vec<usize>>,
}

impl Class {
    pub(super) fn new(spans: SpanSet, cell: Cell) -> Self {
        Class { spans, cell, pages: None }
    }
}

const SMALL_CLASS: usize = 4;

const PAGE: usize = 1 << 10;

fn extent(spans: &SpanSet) -> (usize, usize) {
    spans.extent()
}

/// Plain runs only: the small-class index lists each class's hulls, which
/// must be disjoint across classes.
fn small(spans: &SpanSet) -> bool {
    spans.runs().len() <= SMALL_CLASS && spans.runs().iter().all(|r| r.is_plain())
}

/// A class and a query that share a byte share a page of these ranges.
fn index_ranges(spans: &SpanSet) -> impl Iterator<Item = (usize, usize)> + '_ {
    spans.runs().iter().flat_map(run_index_ranges)
}

fn run_index_ranges(run: &Run) -> impl Iterator<Item = (usize, usize)> + '_ {
    // By element whenever the elements' pages are far fewer than the hull's: a column of a large row-major buffer
    // (4 bytes in each of 56 rows 816 KB apart) is 56 ranges, not the 44,000 pages between them.
    let by_element = run.count > 1 && {
        let hull_pages = (run.end() - 1) / PAGE - run.start / PAGE + 1;
        run.count * (run.len / PAGE + 2) * 4 < hull_pages
    };
    let (count, step, len) = if by_element { (run.count, run.stride, run.len) } else { (1, 0, run.end() - run.start) };
    (0..count).map(move |k| (run.start + k * step, run.start + k * step + len))
}

fn pages(spans: &SpanSet) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    let mut sorted = true;
    for (start, end) in index_ranges(spans) {
        for page in start / PAGE..=(end - 1) / PAGE {
            match out.last() {
                Some(&last) if last == page => {}
                Some(&last) => {
                    sorted &= last < page;
                    out.push(page);
                }
                None => out.push(page),
            }
        }
    }
    if !sorted {
        out.sort_unstable();
        out.dedup();
    }
    out
}

#[derive(Default)]
pub(super) struct Classes {
    pub(super) slots: Vec<Option<Class>>,
    free: Vec<usize>,
    small: BTreeMap<usize, (usize, usize)>,
    large: HashMap<usize, Vec<usize>>,
    seen: std::cell::RefCell<Vec<u32>>,
    query: std::cell::Cell<u32>,
    /// `Shadow::exact`'s candidate buffer, kept to avoid an allocation per access.
    scratch: std::cell::RefCell<Vec<usize>>,
}

impl Classes {
    pub(super) fn insert(&mut self, mut class: Class) -> usize {
        let id = match self.free.pop() {
            Some(id) => id,
            None => {
                self.slots.push(None);
                self.slots.len() - 1
            }
        };
        if small(&class.spans) {
            class.pages = None;
            for span in class.spans.hulls() {
                self.small.insert(span.start, (span.end, id));
            }
        } else {
            let indexed = pages(&class.spans);
            for page in &indexed {
                self.large.entry(*page).or_default().push(id);
            }
            class.pages = Some(indexed);
        }
        self.slots[id] = Some(class);
        id
    }

    pub(super) fn remove(&mut self, id: usize) -> Class {
        let class = self.slots[id].take().expect("live class");
        match &class.pages {
            None => {
                for span in class.spans.hulls() {
                    self.small.remove(&span.start);
                }
            }
            Some(indexed) => {
                for page in indexed {
                    let ids = self.large.get_mut(page).expect("indexed page");
                    ids.retain(|other| *other != id);
                    if ids.is_empty() {
                        self.large.remove(page);
                    }
                }
            }
        }
        self.free.push(id);
        class
    }

    /// A large class keeps its pages (a superset is a correct index); a small
    /// one is indexed anew.
    fn shrink(&mut self, id: usize, rest: SpanSet) {
        if self.class(id).pages.is_some() {
            self.slots[id].as_mut().expect("live class").spans = rest;
        } else {
            let class = self.remove(id);
            let kept = self.insert(Class::new(rest, class.cell));
            debug_assert_eq!(kept, id);
        }
    }

    #[inline]
    pub(super) fn class(&self, id: usize) -> &Class {
        self.slots[id].as_ref().expect("live class")
    }

    /// A superset of the classes with bytes of `spans`.
    pub(super) fn candidates(&self, spans: &SpanSet) -> Vec<usize> {
        let mut out = Vec::new();
        self.candidates_into(spans, &mut out);
        out
    }

    /// `candidates` into `out` (cleared first).
    pub(super) fn candidates_into(&self, spans: &SpanSet, out: &mut Vec<usize>) {
        let (lo, hi) = extent(spans);
        out.clear();
        let query = match self.query.get().wrapping_add(1) {
            0 => {
                self.seen.borrow_mut().fill(0);
                1
            }
            next => next,
        };
        self.query.set(query);
        let mut seen = self.seen.borrow_mut();
        if seen.len() < self.slots.len() {
            seen.resize(self.slots.len(), 0);
        }
        let mut add = |id: usize| {
            if seen[id] != query {
                seen[id] = query;
                out.push(id);
            }
        };
        if !self.small.is_empty() {
            let mut scan = |start: usize, end: usize| {
                for (from, (to, id)) in self.small.range(..end).rev() {
                    if *from < start {
                        if *to > start {
                            add(*id);
                        }
                        break;
                    }
                    add(*id);
                }
            };
            if spans.runs().len() <= SMALL_CLASS {
                for span in spans.hulls() {
                    scan(span.start, span.end);
                }
            } else {
                if let Some((_, (to, id))) = self.small.range(..lo).next_back() {
                    if *to > lo {
                        add(*id);
                    }
                }
                for (_, (_, id)) in self.small.range(lo..hi) {
                    add(*id);
                }
            }
        }
        if !self.large.is_empty() {
            let mut last = None;
            for (start, end) in index_ranges(spans) {
                for page in start / PAGE..=(end - 1) / PAGE {
                    if last == Some(page) {
                        continue;
                    }
                    last = Some(page);
                    if let Some(ids) = self.large.get(&page) {
                        for id in ids {
                            add(*id);
                        }
                    }
                }
            }
        }
        drop(seen);
        out.sort_unstable();
    }

    pub(super) fn live(&self) -> impl Iterator<Item = &Class> {
        self.slots.iter().flatten()
    }

    pub(super) fn merge(&mut self, ids: Vec<usize>) -> Vec<usize> {
        if ids.len() < 2 {
            return ids;
        }
        let mut groups: Vec<Vec<usize>> = Vec::new();
        if ids.len() <= 64 {
            for id in ids {
                match groups.iter_mut().find(|group| self.class(group[0]).cell == self.class(id).cell) {
                    Some(group) => group.push(id),
                    None => groups.push(vec![id]),
                }
            }
        } else {
            let mut buckets: HashMap<CellBucket, Vec<usize>> = HashMap::default();
            for id in ids {
                let cell = &self.class(id).cell;
                let bucket = buckets.entry(cell.bucket()).or_default();
                match bucket.iter().find(|&&group| self.class(groups[group][0]).cell == *cell) {
                    Some(&group) => groups[group].push(id),
                    None => {
                        bucket.push(groups.len());
                        groups.push(vec![id]);
                    }
                }
            }
        }
        let mut out = Vec::with_capacity(groups.len());
        for group in groups {
            if group.len() == 1 {
                out.push(group[0]);
                continue;
            }
            let mut spans = SpanSet::default();
            let mut cell = None;
            for id in group {
                let class = self.remove(id);
                spans = spans.union(&class.spans);
                cell.get_or_insert(class.cell);
            }
            out.push(self.insert(Class::new(spans, cell.expect("a class"))));
        }
        out
    }
}

pub(super) fn by_storage(spans: &SpanSet) -> Vec<SpanSet> {
    spans.by_storage()
}

#[derive(Default)]
pub(super) struct Shadow {
    pub(super) classes: HashMap<StorageKey, Classes>,
}

impl Shadow {
    /// The one class whose bytes are exactly `spans`, if there is one (what `cover` returns then, without allocating).
    pub(super) fn exact(&self, spans: &SpanSet) -> Option<usize> {
        let classes = self.classes.get(&spans.storage()?)?;
        let mut ids = classes.scratch.borrow_mut();
        classes.candidates_into(spans, &mut ids);
        match ids.as_slice() {
            [id] if classes.class(*id).spans == *spans => Some(*id),
            _ => None,
        }
    }

    pub(super) fn split(&mut self, spans: &SpanSet, gaps: bool) -> (Vec<usize>, SpanSet) {
        let Some(storage) = spans.storage() else { return (Vec::new(), SpanSet::default()) };
        let classes = self.classes.entry(storage).or_default();
        let candidates = classes.candidates(spans);
        if let [id] = candidates.as_slice() {
            if classes.class(*id).spans == *spans {
                return (vec![*id], SpanSet::default());
            }
        }
        let mut inside = Vec::new();
        let mut parts: Vec<SpanSet> = Vec::new();
        let mut held_bytes = 0;
        let plain = match spans.runs() {
            [run] if run.is_plain() => Some(run.hull()),
            _ => None,
        };
        for id in candidates {
            let (lo, hi) = extent(&classes.class(id).spans);
            if plain.is_some_and(|range| range.start <= lo && hi <= range.end) {
                held_bytes += classes.class(id).spans.bytes();
                if gaps {
                    parts.push(classes.class(id).spans.clone());
                }
                inside.push(id);
                continue;
            }
            let local = spans.window(storage, lo, hi);
            let part = classes.class(id).spans.intersection(&local);
            if part.is_empty() {
                continue;
            }
            held_bytes += part.bytes();
            if gaps {
                parts.push(part.clone());
            }
            if part == classes.class(id).spans {
                inside.push(id);
                continue;
            }
            let rest = classes.class(id).spans.difference(&local);
            if rest.is_empty() {
                inside.push(id);
                continue;
            }
            let cell = classes.class(id).cell.clone();
            classes.shrink(id, rest);
            inside.push(classes.insert(Class::new(part, cell)));
        }
        let gap = if !gaps || held_bytes == spans.bytes() {
            SpanSet::default()
        } else {
            spans.difference(&SpanSet::union_all(parts.iter()))
        };
        inside.sort_by_key(|id| extent(&classes.class(*id).spans).0);
        (inside, gap)
    }

    pub(super) fn cover(&mut self, spans: &SpanSet) -> Vec<usize> {
        let (mut ids, gap) = self.split(spans, true);
        if !gap.is_empty() {
            let classes = self.classes.get_mut(&gap.storage().expect("bytes")).expect("split made it");
            ids.push(classes.insert(Class::new(gap, Cell::default())));
            ids.sort_by_key(|id| extent(&classes.class(*id).spans).0);
        }
        ids
    }

    pub(super) fn visit(&mut self, spans: &SpanSet, mut f: impl FnMut(&mut Cell)) {
        for part in by_storage(spans) {
            let ids = self.cover(&part);
            let classes = self.classes.get_mut(&part.storage().expect("bytes")).expect("covered");
            for &id in &ids {
                f(&mut classes.slots[id].as_mut().expect("live class").cell);
            }
            classes.merge(ids);
        }
    }

    /// The cells of `spans`, each left in place as `keep` leaves it.
    pub(super) fn retain(&mut self, spans: &SpanSet, mut keep: impl FnMut(&SpanSet, &mut Cell)) -> Vec<(SpanSet, Cell)> {
        let mut out = Vec::new();
        for part in by_storage(spans) {
            let (ids, _) = self.split(&part, false);
            let classes = self.classes.get_mut(&part.storage().expect("bytes")).expect("split made it");
            for &id in &ids {
                let class = classes.slots[id].as_mut().expect("live class");
                out.push((class.spans.clone(), class.cell.clone()));
                keep(&class.spans, &mut class.cell);
            }
            classes.merge(ids);
        }
        out
    }

    pub(super) fn take(&mut self, spans: &SpanSet) -> Vec<(SpanSet, Cell)> {
        let mut out = Vec::new();
        for part in by_storage(spans) {
            let (ids, _) = self.split(&part, false);
            let classes = self.classes.get_mut(&part.storage().expect("bytes")).expect("split made it");
            for id in ids {
                let class = classes.remove(id);
                out.push((class.spans, class.cell));
            }
        }
        out
    }
}

/// An access under a take whose handoff has not settled: (the take, bytes, proxy, class, what, unbridged, known).
/// `unbridged`: no proxy fence lies on its path from the take (the immediate take's rule, judged at the access); the
/// settling handoff's requirement decides, or the giving threads' fences `known` to the issuer then pay it
/// (`ThreadFences`). Tensor Memory accesses are listed whatever their fences.
pub(super) type Deferred = (u64, SpanSet, Proxy, AccessClass, String, bool, Option<Known>);

/// `span` is the access's own span (a strong access) or extent.
pub(super) struct ShadowAccess<'a> {
    pub(super) owners: &'a [Owner],
    pub(super) clocks: &'a [LaneClock],
    pub(super) states: &'a [LaneState],
    pub(super) seed_sets: &'a [Vec<Stamp>],
    pub(super) seeds: &'a std::cell::RefCell<SeedGroups>,
    pub(super) observed: &'a [Vec<(Pending, SpanSet)>],
    pub(super) label: &'a str,
    pub(super) pipelines: &'a pipeline::Pipelines,
    pub(super) holds: &'a Holds,
    pub(super) hold_ids: u64,
    pub(super) tm: &'a TmThreads,
    pub(super) fences: &'a ThreadFences,
    pub(super) debts: &'a HashMap<usize, Vec<(SpanSet, Option<Owers>)>>,
    pub(super) tcgen_unfenced: &'a HashSet<(Participant, u32)>,
    pub(super) issuer: Participant,
    pub(super) stamp: Stamp,
    pub(super) span: Span,
    pub(super) class: AccessClass,
    pub(super) proxy: Proxy,
    pub(super) tcgen: Option<TcgenOp>,
    pub(super) strong: Option<Strong>,
    pub(super) what: &'a str,
    pub(super) check_only: bool,
    pub(super) warnings: std::cell::RefCell<Vec<(&'static str, String)>>,
    pub(super) attribution: &'a Attribution,
    /// The conflicts judged when a take settles (`UnsettledRace`).
    pub(super) races: std::cell::RefCell<Vec<UnsettledRace>>,
}

/// An access ordered after a take that has not settled, and an earlier record it is not ordered after that is under
/// other holds of the instance: (the take, those holds, the bytes, the error). The take's share of the bytes comes
/// through the handoffs from those holds' gives (C4), which order the record before the access once they released
/// before the take settles; a hold still there then is a conflict.
pub(super) type UnsettledRace = (u64, Vec<u64>, SpanSet, String);

impl ShadowAccess<'_> {
    pub(super) fn record<'c>(&self, cells: impl Iterator<Item = (&'c SpanSet, &'c mut Cell)>) -> Result<(u64, Vec<Deferred>), Fault> {
        let (issuer, stamp, span, class, proxy, tcgen, strong, what) =
            (self.issuer, self.stamp, &self.span, self.class, self.proxy, self.tcgen, self.strong, self.what);
        let tmem = span.storage.0 == PhysicalAccessSpace::Tmem;
        let view = Order { owners: self.owners, clocks: self.clocks, states: self.states };
        let seed_sets = self.seed_sets;
        let label = self.label;
        let pipelines = self.pipelines;
        let fences = &view.states[issuer as usize].proxy_fence;
        let fenced_after = |earlier: Stamp| -> bool { fence_after(fences, issuer, earlier, span.storage) };
        let fenced_on_path_any = |set: &[Stamp]| -> bool {
            if set.iter().any(|t| fenced_after(*t)) {
                return true;
            }
            let mut own: HashMap<Participant, Stamp> = HashMap::default();
            for t in set {
                let first = own.entry(t.p).or_insert(*t);
                if t.s < first.s {
                    *first = *t;
                }
            }
            view.owners.iter().enumerate().any(|(index, owner)| {
                let lane = index as Participant;
                if !matches!(owner, Owner::Lane(..)) || lane == issuer {
                    return false;
                }
                let mine = own.get(&lane).copied();
                let known = view.clocks[issuer as usize].get(lane, issuer);
                // The lane's fences in its program order: of a covering space, the last one this issuer knows of
                // decides (a later fence follows more, and whatever the issuer knows of the lane includes the earlier
                // ones), never the lane's current fence.
                let log = &view.states[index].proxy_fence_log;
                let known_fences = &log[..log.partition_point(|(_, _, clock)| clock.at(index) <= known)];
                known_fences.iter().rev().find(|(space, _, _)| space.covers(span.storage)).is_some_and(|(_, seq, clock)| {
                    mine.is_some_and(|t| *seq > t.s)
                        || set.iter().any(|t| t.p != lane && clock.at(t.p as usize) >= t.e)
                }) || mine.is_some_and(|t| view.fenced_until(t, known, span.storage))
            })
        };
        // B-later-fence: each giving thread of the take's handoff fenced after its give, and released a handoff
        // after that fence which the issuer took before this access (PTX 8.9.5: a proxy fence "along the base
        // causality path").
        let known_cell = std::cell::OnceCell::new();
        let known = || {
            known_cell
                .get_or_init(|| match view.owners[issuer as usize] {
                    Owner::Lane(warp, lane) => Some(self.fences.known(warp, lane)),
                    Owner::Actor(_) => None,
                })
                .clone()
        };
        let giver_fenced = |set: usize, bytes: &SpanSet| -> bool {
            self.debts.contains_key(&set) && known().is_some_and(|known| {
                self.debts.get(&set).is_some_and(|debts| debts_paid(debts, bytes, &known, span.storage))
            })
        };
        // PTX pipeline order (9.7.18.6.2).
        let pipelined = |earlier: Stamp| -> bool {
            tcgen.is_some() && pipelines.before_current(earlier.p, earlier.e, earlier.operand, stamp.operand)
        };
        let pair = |earlier: &Record| pipelined(earlier.stamp);
        let ordered = |earlier: Stamp| -> bool {
            (if tmem && tcgen.is_some() { view.tcgen_ordered(earlier, issuer) } else { view.ordered(earlier, issuer) })
                || pipelined(earlier)
        };
        let issuer_state = &view.states[issuer as usize];
        let after_fence_ok = |takes: &[Stamp]| match takes.iter().find(|t| t.p == issuer) {
            Some(take) => issuer_state.after_fence_seq > take.s,
            None => issuer_state.after_fence_seq > issuer_state.last_join_seq,
        };
        // The TensorMap rules apply to the lane issuing a TMA (`tensormap_check`); the TMA's own asynchronous read
        // of its descriptor is ordered like any access of its actor.
        let tm_rules = proxy == Proxy::TensorMap && matches!(view.owners[issuer as usize], Owner::Lane(..));
        let tm_acquired = |earlier: Stamp, scope: MemoryScope| -> bool {
            issuer_state.tm_acquire.iter().any(|(storage, start, at, acquired, _)| {
                *storage == span.storage && *start == span.start && *acquired >= scope && at.after(earlier)
            })
        };
        let same_warp = |a: Participant, b: Participant| match (view.owners[a as usize], view.owners[b as usize]) {
            (Owner::Lane(wa, _), Owner::Lane(wb, _)) => wa == wb,
            _ => false,
        };
        let tm_bridged = |prior: &Record| -> Option<bool> {
            let writer = prior.stamp.p;
            let need = if same_warp(writer, issuer) { MemoryScope::Cta } else { MemoryScope::Cluster };
            let mut narrow = false;
            for &(e, s, released) in &view.states[writer as usize].tm_release {
                if s <= prior.stamp.s {
                    continue;
                }
                let release = Stamp { p: writer, e, s, op: None, operand: NO_OPERAND };
                if tm_acquired(release, need) && released >= need {
                    return Some(true);
                }
                narrow |= tm_acquired(release, MemoryScope::Cta);
            }
            narrow.then_some(false)
        };
        let bridged = |prior: &Record| -> bool {
            prior.proxy == proxy
                || match prior.proxy {
                    Proxy::Generic => view.fenced_before(prior.stamp, issuer, span.storage) || fenced_after(prior.stamp),
                    Proxy::Async => {
                        matches!(view.owners[prior.stamp.p as usize], Owner::Actor(a) if a.family.implicit_generic_visibility())
                            || fenced_after(prior.stamp)
                    }
                    Proxy::TensorMap => true,
                }
        };
        let proxy_name = |proxy: Proxy| match proxy {
            Proxy::Async => "async-proxy",
            Proxy::Generic => "generic",
            Proxy::TensorMap => "tensormap-proxy",
        };
        let holds = self.holds;
        let holders = || holds.iter().filter(|h| h.spans.overlaps(span)).map(|h| h.label.to_string()).collect::<Vec<_>>().join(", ");
        let record = Record { stamp, class, proxy, strong: strong.map(|scope| (span.start as u32, (span.end - span.start) as u16, scope)), holds: self.hold_ids };
        let mut visited = 0_u64;
        let mut deferred = Vec::new();
        for (bytes, cell) in cells {
            visited += 1;
            let first = bytes.iter().next().expect("bytes");
            let at = || format!("{}#{}[{}, {})", span.storage.0, span.storage.1, first.start, first.end);
            let mut exempted = false;
            if let (Some(_), Some((set, observed))) = (tcgen, cell.tcgen_seed) {
                if !after_fence_ok(&seed_sets[set]) {
                    let actor = match view.owners[stamp.p as usize] {
                        Owner::Actor(actor) => Some(actor),
                        Owner::Lane(..) => None,
                    };
                    exempted = observed != NO_OBSERVED
                        && actor.zip(pipelines.info(stamp.p, stamp.e)).is_some_and(|(actor, info)| {
                            let between = tcgen_between(view.owners, pipelines, cell);
                            tcgen_exempt(&self.observed[observed as usize], &between, bytes, actor, info, stamp.operand, class)
                        });
                }
            }
            if exempted {
                TCGEN_EXEMPT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if tcgen.is_some() && cell.tcgen_seed.is_some_and(|(set, _)| !after_fence_ok(&seed_sets[set])) && !exempted {
                // W-tcgen (user, 2026-11-21): no tcgen05.fence::after_thread_sync after the take; the take orders it.
                self.warnings.borrow_mut().push((
                    TCGEN_UNFENCED,
                    format!("{what} of {} by {} in {label}: no tcgen05.fence::after_thread_sync after the take", at(), view.name(issuer)),
                ));
            }
            if tm_rules {
                let writer = self.tm.writer(span);
                let seeds = self.seeds.borrow();
                let owed = seeds.get(cell.seed).iter().filter(|(_, set)| seed_sets[*set].iter().any(|t| ordered(*t)));
                for (tag, set) in owed.chain(cell.preseed.iter()) {
                    let released_here = || {
                        let thread = writer.map_or(0, |(thread, _)| thread);
                        tm_writer_releases(view.owners, view.states, thread, &seed_sets[*set]).any(|(release, scope)| {
                            let need = if same_warp(release.p, issuer) { MemoryScope::Cta } else { MemoryScope::Cluster };
                            scope >= need && tm_acquired(release, need)
                        })
                    };
                    let own = match view.owners[issuer as usize] {
                        Owner::Lane(w, l) => tm_thread(w, l),
                        Owner::Actor(_) => 0,
                    };
                    let own_released = || {
                        own != 0
                            && writer.is_some_and(|(thread, mark)| {
                                thread == own && self.tm.acquired(own, span).is_some_and(|count| count > mark)
                            })
                    };
                    if tag.tm_unreleased && !released_here() && !own_released() {
                        return Err(Fault::Error(format!(
                            "{what} of {} by {} in {label}: its descriptor was written without a fence.proxy.tensormap::generic.release by the writer before the handoff",
                            at(), view.name(issuer)
                        )));
                    }
                    if tag.tm_narrow {
                        return Err(Fault::Incomplete(format!(
                            "{what} of {}: a descriptor write released below GPU scope, or not by a generic write, reaches it through a handoff (not supported yet)",
                            at()
                        )));
                    }
                    let earlier = matches!(view.owners[issuer as usize], Owner::Lane(w, l) if tag.tm_acquired == tm_thread(w, l));
                    if tag.tm_written && !earlier && !own_released() && !seed_sets[*set].iter().any(|t| tm_acquired(*t, MemoryScope::Gpu)) {
                        return Err(Fault::Error(format!(
                            "{what} of {} by {} in {label}: no fence.proxy.tensormap::generic.acquire.gpu of the descriptor by this lane after it took the bytes",
                            at(), view.name(issuer)
                        )));
                    }
                }
            }
            if let Some((pending, set)) = cell.pending_seed {
                let takes = &seed_sets[set];
                let unbridged = takes.iter().any(|t| ordered(*t)) && !fenced_on_path_any(takes);
                if unbridged || tmem {
                    deferred.push((pending, bytes.clone(), proxy, class, format!("{what} of {} by {}", at(), view.name(issuer)), unbridged, if unbridged { known() } else { None }));
                }
            }
            if let Some((tag, set)) = &cell.preseed {
                if tag.needs_fence(proxy, class) && !seed_sets[*set].iter().any(|t| ordered(*t) || fenced_after(*t)) {
                    return Err(Fault::Error(format!(
                        "{what} of {} through the {} proxy by {} in {label}: cross-proxy handoff without a proxy fence after the take or after the return (held as {}; the lanes that fenced: {})",
                        at(), if proxy == Proxy::Async { "async" } else { "generic" }, view.name(issuer), holders(),
                        seed_sets[*set].iter().map(|t| view.name(t.p)).collect::<Vec<_>>().join(", ")
                    )));
                }
            }
            // A take's requirement binds the accesses ordered after that take (under its share), not another
            // take's of the same bytes.
            for (tag, set) in self.seeds.borrow().get(cell.seed) {
                if tag.needs_fence(proxy, class) && seed_sets[*set].iter().any(|t| ordered(*t)) && !fenced_on_path_any(&seed_sets[*set]) && !giver_fenced(*set, bytes) {
                    return Err(Fault::Error(format!(
                        "{what} of {} through the {} proxy by {} in {label}: cross-proxy handoff without a proxy fence after the take (held as {}; the take's lanes: {})",
                        at(), if proxy == Proxy::Async { "async" } else { "generic" }, view.name(issuer), holders(),
                        seed_sets[*set].iter().map(|t| view.name(t.p)).collect::<Vec<_>>().join(", ")
                    )));
                }
            }
            // Records passed as W-tcgen (ordered but for the fences): treated as ordered, as if fenced.
            let mut unfenced: Vec<Stamp> = Vec::new();
            let priors = cell.write.iter().chain(cell.reads.iter().filter(|r| class != AccessClass::Read || r.class != AccessClass::Read));
            for prior in priors {
                if prior.stamp.p == stamp.p && prior.stamp.e == stamp.e && prior.stamp.s == stamp.s {
                    continue;
                }
                let compatible = (prior.class == AccessClass::Atomic && class == AccessClass::Atomic)
                    || morally_strong(prior.strong, record.strong);
                let through_read = || {
                    cell.write.as_ref() == Some(prior)
                        && cell.reads.iter().any(|read| {
                            view.ordered(prior.stamp, read.stamp.p) && (ordered(read.stamp) || pair(read))
                        })
                };
                if !compatible && !ordered(prior.stamp) && !pair(prior) && !(class != AccessClass::Read && through_read()) {
                    // W-tcgen (user, 2026-11-21/23): the earlier tcgen05 work's completion reaches this lane (a
                    // commit's barrier, its issuing lanes' wait::ld/st, carried as `tcgen_unfenced`), but no
                    // fence::before/after_thread_sync orders it in the TCGEN order. A missing wait stays an error.
                    let synced = tcgen.is_some()
                        && matches!(view.owners[prior.stamp.p as usize], Owner::Actor(_))
                        && (self.tcgen_unfenced.contains(&(prior.stamp.p, prior.stamp.e)) || view.ordered(prior.stamp, issuer));
                    if tmem && synced {
                        unfenced.push(prior.stamp);
                        self.warnings.borrow_mut().push((
                            TCGEN_UNFENCED,
                            format!("{what} of {} by {} in {label}, after {} with no tcgen05.fence::before/after_thread_sync", at(), view.name(issuer), view.name(prior.stamp.p)),
                        ));
                        continue;
                    }
                    if prior.proxy == Proxy::TensorMap && class != AccessClass::Read {
                        self.warnings.borrow_mut().push((
                            TENSORMAP_IN_FLIGHT,
                            format!("{what} of {} by {} in {label}, {} not observed complete", at(), view.name(issuer), view.name(prior.stamp.p)),
                        ));
                        continue;
                    }
                    // The access follows a take that has not settled, and the record is under holds the take's share
                    // comes through: judged when the take settles.
                    let key = (prior.stamp.p, prior.stamp.e, prior.stamp.s);
                    let under = cell
                        .pending_seed
                        .filter(|(_, set)| seed_sets[*set].iter().any(|t| ordered(*t)))
                        .map(|(pending, _)| {
                            let ids = holds
                                .overlapping_set(bytes)
                                .into_iter()
                                .map(|slot| holds.get(slot).id)
                                .filter(|&id| self.attribution.attributed(key, prior.holds, &[id]))
                                .collect::<Vec<_>>();
                            (pending, ids)
                        })
                        .filter(|(_, ids)| !ids.is_empty());
                    let instruction = |st: Stamp| {
                        pipelines
                            .info(st.p, st.e)
                            .and_then(|i| i.operands.get(st.operand as usize).map(|(operand, columns)| format!(" ({:?} {:?} columns {:?})", i.op, operand, columns.map(|c| (c.1, c.2)))))
                            .unwrap_or_default()
                    };
                    let message = format!(
                        "unordered {}/{} on {} in {label}: {} by {}{} is not ordered before this {what}{} by {}{}{}",
                        describe(prior.class), describe(class), at(), describe(prior.class),
                        view.name(prior.stamp.p), instruction(prior.stamp), instruction(stamp), view.name(issuer),
                        if cell.reads.is_empty() {
                            String::new()
                        } else {
                            format!(
                                " (reads since: {})",
                                cell.reads.iter().take(4).map(|r| format!("{} epoch {}{}", view.name(r.stamp.p), r.stamp.e, instruction(r.stamp))).collect::<Vec<_>>().join(", ")
                            )
                        },
                        format!(
                            " (strong: earlier {:?}, this {:?}; earlier epoch {} seq {}, this epoch {} seq {}, known epoch of earlier lane {})",
                            prior.strong, record.strong, prior.stamp.e, prior.stamp.s, stamp.e, stamp.s,
                            view.clocks[issuer as usize].get(prior.stamp.p, issuer)
                        )
                    );
                    match under {
                        Some((pending, ids)) => {
                            self.races.borrow_mut().push((pending, ids, bytes.clone(), message));
                            continue;
                        }
                        None => return Err(Fault::Error(message)),
                    }
                }
                if proxy == Proxy::TensorMap && prior.proxy != Proxy::TensorMap {
                    if !tm_rules {
                        continue;
                    }
                    match (prior.proxy, tm_bridged(prior)) {
                        (Proxy::Generic, Some(true)) => continue,
                        (Proxy::Generic, Some(false)) => {
                            return Err(Fault::Incomplete(format!(
                                "{what} of {}: the descriptor's tensormap release or acquire between different warps is below cluster scope (not supported yet)",
                                at()
                            )))
                        }
                        (Proxy::Generic, None) => {
                            return Err(Fault::Error(format!(
                                "{what} of {} by {} in {label}: the descriptor written by {} needs that writer's fence.proxy.tensormap::generic.release after the write and this lane's acquire of it after observing the release",
                                at(), view.name(issuer), view.name(prior.stamp.p)
                            )))
                        }
                        _ => {
                            return Err(Fault::Incomplete(format!(
                                "{what} of {}: a descriptor written through the async proxy is read through the tensormap proxy (not supported yet)",
                                at()
                            )))
                        }
                    }
                }
                if prior.proxy == Proxy::TensorMap && class != AccessClass::Read {
                    // Ordered after the TMA's completion: PTX 9.7.9.26.1 makes only a modification before it undefined.
                    continue;
                }
                // User, 2026-11-23: a generic write after an async-proxy read needs no proxy fence.
                if !bridged(prior) && !(prior.class == AccessClass::Read && prior.proxy == Proxy::Async && proxy == Proxy::Generic) {
                    return Err(Fault::Error(format!(
                        "unordered {}/{} on {} in {label}: no proxy fence between the {} access by {} and this {} access by {} (cross-proxy without a proxy fence)",
                        describe(prior.class), describe(class), at(), proxy_name(prior.proxy),
                        view.name(prior.stamp.p), proxy_name(proxy), view.name(issuer)
                    )));
                }
            }
            if self.check_only {
                continue;
            }
            if class == AccessClass::Write {
                // The write replaces only what it is ordered after. A record it passed as morally strong or exempt
                // stays beside it (a replaced write among the reads), so a later access is checked against it too,
                // whichever of the two was delivered first.
                let after = |st: Stamp| ordered(st) || unfenced.contains(&st);
                let replaced = cell.write.replace(record);
                cell.reads.retain(|r| !after(r.stamp));
                if let Some(prior) = replaced.filter(|w| !after(w.stamp)) {
                    cell.reads.push(prior);
                }
                // A bulk/TMA write overwrites the bytes through the async proxy, ordered after the earlier async
                // accesses (same proxy), and its completion has the implicit async-to-generic fence: an inherited
                // requirement from earlier async accesses no longer applies.
                if proxy == Proxy::Async
                    && matches!(self.owners[stamp.p as usize], Owner::Actor(a) if a.family.implicit_generic_visibility())
                {
                    cell.seed = self.seeds.borrow_mut().map(cell.seed, |tag| ProxyTag { asynchronous: false, ..tag });
                    if let Some((tag, _)) = cell.preseed.as_mut() {
                        tag.asynchronous = false;
                    }
                    if cell.preseed.is_some_and(|(tag, _)| tag == ProxyTag::default()) {
                        cell.preseed = None;
                    }
                }
            } else {
                // Atomics stay beside the last write, like reads: a later
                // access must be ordered after that write too. An earlier
                // record of the same participant outside Tensor Memory is
                // subsumed: what orders a later access after this one (program
                // order, or completion of a prefix of the actor's epochs)
                // orders it after the earlier one.
                cell.reads.retain(|r| {
                    !((ordered(r.stamp) || (!tmem && r.stamp.p == stamp.p)) && r.proxy == proxy && r.class == class && r.strong == record.strong)
                });
                cell.reads.push(record);
            }
            // The seed stays for every lane: a tcgen05 fence orders only its own thread (PTX 9.7.18.6.3), so another
            // lane's access does not discharge it, whichever was delivered first.
        }
        Ok((visited, deferred))
    }
}

pub(crate) static TCGEN_EXEMPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Every ordering a release checks is monotone in the epoch, so each
/// participant's latest access, in Tensor Memory or elsewhere, stands for the
/// rest.
pub(super) fn latest_records(cells: &[(SpanSet, Cell)]) -> Vec<(Record, Span)> {
    let mut latest: HashMap<(Participant, bool), (Record, Span)> = HashMap::default();
    for (bytes, cell) in cells {
        let span = &bytes.iter().next().expect("bytes");
        for record in cell.write.iter().chain(cell.reads.iter()) {
            let key = (record.stamp.p, span.storage.0 == PhysicalAccessSpace::Tmem);
            match latest.get(&key) {
                Some((known, _)) if (known.stamp.e, known.stamp.s) >= (record.stamp.e, record.stamp.s) => {}
                _ => {
                    latest.insert(key, (*record, *span));
                }
            }
        }
    }
    latest.into_values().collect()
}
