use super::*;

/// A take a release must follow: its stamps, its event, whether from the Launcher, and the return it took back
/// (`Hold::retakes`), if it answers for one.
pub(super) type TakeGroup = (Vec<Stamp>, Option<EventKey>, bool, Option<Givers>);

/// A return a Launcher take took back: the stamps of its lanes among the returning ones, the bytes, the returning
/// threads.
pub(super) type Retake = (Vec<Stamp>, SpanSet, Givers);

pub(crate) struct NewHold {
    pub(crate) kind: PermKind,
    pub(crate) spans: SpanSet,
    pub(crate) label: Arc<str>,
    pub(crate) from_root: bool,
    pub(crate) proxy: ProxyTags,
    pub(crate) tcgen: bool,
    pub(crate) lanes: Option<WarpMask>,
    pub(crate) pending: Option<u64>,
    pub(crate) pipe: Vec<(Pending, SpanSet)>,
    pub(crate) prefenced: Option<(ProxyTag, WarpMask)>,
    pub(crate) observed: Vec<(Pending, SpanSet)>,
    pub(crate) tcgen_owed: Option<(SpanSet, WarpMask)>,
    /// The ledger epoch of the shares the take received (0 until a pending take settles).
    pub(crate) epoch: u32,
    /// A root take that minted nothing (`LauncherGrant::repeated`): it joins the instance's root hold of the bytes.
    pub(crate) repeated: bool,
    /// Which naming of its bytes by a lane of the take this is (`Piece::copy`): a lane's repeated namings are distinct
    /// shares, the same naming by different lanes one collective share.
    pub(crate) copy: usize,
}

#[derive(Default)]
pub(crate) struct HoldIndex(HashMap<StorageKey, (BTreeMap<(usize, usize), usize>, usize)>);

impl HoldIndex {
    pub(crate) fn insert(&mut self, position: usize, spans: &SpanSet) {
        for span in spans.hulls() {
            let (starts, max_len) = self.0.entry(span.storage).or_default();
            starts.insert((span.start, position), span.end);
            *max_len = (*max_len).max(span.end - span.start);
        }
    }

    pub(crate) fn remove(&mut self, position: usize, spans: &SpanSet) {
        for span in spans.hulls() {
            if let Some((starts, _)) = self.0.get_mut(&span.storage) {
                starts.remove(&(span.start, position));
            }
        }
    }

    /// Whether two different holds may have bytes in `span` (a superset test, as `overlapping`), without collecting.
    pub(crate) fn several(&self, span: &Span) -> bool {
        let Some((starts, max_len)) = self.0.get(&span.storage) else { return false };
        let from = span.start.saturating_sub(*max_len);
        let mut first = None;
        for ((start, position), end) in starts.range((from, 0)..(span.end, 0)) {
            if *end > span.start && *start < span.end {
                match first {
                    None => first = Some(*position),
                    Some(other) if other != *position => return true,
                    Some(_) => {}
                }
            }
        }
        false
    }

    /// A superset of the holds with bytes in `span`: each run is indexed by
    /// its extent.
    pub(crate) fn overlapping(&self, span: &Span) -> Vec<usize> {
        let Some((starts, max_len)) = self.0.get(&span.storage) else { return Vec::new() };
        let from = span.start.saturating_sub(*max_len);
        let mut out = starts
            .range((from, 0)..(span.end, 0))
            .filter(|((start, _), end)| **end > span.start && *start < span.end)
            .map(|((_, position), _)| *position)
            .collect::<Vec<_>>();
        out.sort_unstable();
        out.dedup();
        out
    }
}

#[derive(Default)]
pub(super) struct Holds {
    pub(super) slots: Vec<Option<Hold>>,
    free: Vec<usize>,
    count: usize,
    index: HoldIndex,
    by_id: HashMap<u64, Vec<usize>>,
}

impl Holds {
    pub(super) fn len(&self) -> usize {
        self.count
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &Hold> {
        self.slots.iter().flatten()
    }

    #[inline]
    pub(super) fn get(&self, slot: usize) -> &Hold {
        self.slots[slot].as_ref().expect("live hold")
    }

    #[inline]
    pub(super) fn get_mut(&mut self, slot: usize) -> &mut Hold {
        self.slots[slot].as_mut().expect("live hold")
    }

    pub(super) fn push(&mut self, hold: Hold) -> usize {
        let slot = match self.free.pop() {
            Some(slot) => slot,
            None => {
                self.slots.push(None);
                self.slots.len() - 1
            }
        };
        self.index.insert(slot, &hold.spans);
        self.by_id.entry(hold.id).or_default().push(slot);
        self.slots[slot] = Some(hold);
        self.count += 1;
        slot
    }

    pub(super) fn with_ids(&self, ids: &[u64]) -> Vec<usize> {
        ids.iter().flat_map(|id| self.by_id.get(id).into_iter().flatten().copied()).collect()
    }

    pub(super) fn set_spans(&mut self, slot: usize, spans: SpanSet) {
        let hold = self.slots[slot].as_mut().expect("live hold");
        self.index.remove(slot, &hold.spans);
        if spans.is_empty() {
            let id = hold.id;
            self.slots[slot] = None;
            self.free.push(slot);
            self.count -= 1;
            if let Some(slots) = self.by_id.get_mut(&id) {
                slots.retain(|s| *s != slot);
                if slots.is_empty() {
                    self.by_id.remove(&id);
                }
            }
        } else {
            self.index.insert(slot, &spans);
            hold.spans = spans;
        }
    }

    /// Whether two different holds may be on `span` (a superset test: a `false` is exact).
    pub(super) fn several(&self, span: &Span) -> bool {
        self.index.several(span)
    }

    pub(super) fn overlapping(&self, span: &Span) -> Vec<usize> {
        let mut slots = self.index.overlapping(span);
        slots.retain(|&slot| self.get(slot).spans.overlaps(span));
        slots
    }

    pub(super) fn overlapping_set(&self, spans: &SpanSet) -> Vec<usize> {
        let mut slots = spans.hulls().flat_map(|span| self.index.overlapping(&span)).collect::<Vec<_>>();
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| self.get(slot).spans.overlaps_set(spans));
        slots.sort_by_key(|&slot| (self.get(slot).id, slot));
        slots
    }

    pub(super) fn covered_within(&self, spans: &SpanSet) -> SpanSet {
        let mut covered = SpanSet::default();
        for slot in self.overlapping_set(spans) {
            covered = covered.union(&self.get(slot).spans.intersection(spans));
        }
        covered
    }
}

pub(super) struct Hold {
    /// Both parts of a split hold keep it.
    pub(super) id: u64,
    pub(super) kind: PermKind,
    pub(super) spans: SpanSet,
    pub(super) label: Arc<str>,
    pub(super) take: Option<Vec<Stamp>>,
    /// A root take's lanes (`take` is `None` for it): which accesses answer to the hold (`attribution`).
    pub(super) root: Option<Vec<Stamp>>,
    pub(super) restricted: bool,
    pub(super) take_key: Option<EventKey>,
    /// The ledger epoch of its shares (`NewHold::epoch`).
    pub(super) epoch: u32,
    pub(super) giving: Option<(u64, Vec<Arc<Snapshot>>)>,
    pub(super) reads: Vec<Record>,
    pub(super) seeded: bool,
    /// Root takes that joined its share (`Instance::join_root_share`), each with its event: its release follows
    /// each of them (C3).
    pub(super) joins: Vec<(Vec<Stamp>, EventKey)>,
    /// Tensor Memory: each tcgen05 actor of a taking lane and its first work issued after the take. A tcgen05
    /// access that observed it follows the take in tcgen05 order (C1, `Instance::tcgen_after_take`).
    pub(super) tcgen_after: Vec<(Participant, u32)>,
    /// The lanes with a stamp in `root`, per warp.
    pub(super) root_lanes: Vec<(usize, WarpMask)>,
    /// The instance's own holds a W take collected on these bytes (the ledger's held shares it counted, C4): accesses
    /// under them answer to this hold and leave with its give.
    pub(super) absorbed: Vec<Absorbed>,
    /// The returns the Launcher takes of its share took back (`Instance::retook`).
    pub(super) retakes: Vec<Retake>,
    /// The bytes threads accessed before a return to the Launcher its take took back (`Instance::carry`).
    pub(super) carried: SpanSet,
}

/// A hold a W take collected (`Hold::absorbed`): what its release part needs.
#[derive(Clone)]
pub(super) struct Absorbed {
    pub(super) id: u64,
    pub(super) take: Option<Vec<Stamp>>,
    pub(super) label: Arc<str>,
    pub(super) kind: PermKind,
    pub(super) take_key: Option<EventKey>,
    pub(super) epoch: u32,
}

impl Hold {
    pub(super) fn root_has(&self, warp: usize, lanes: WarpMask) -> bool {
        self.root_lanes.iter().any(|(w, mask)| *w == warp && lanes.and_not(*mask).is_empty())
    }

    pub(super) fn note_root_lanes(&mut self, warp: usize, lanes: WarpMask) {
        match self.root_lanes.iter_mut().find(|(w, _)| *w == warp) {
            Some((_, mask)) => *mask = mask.or(lanes),
            None => self.root_lanes.push((warp, lanes)),
        }
    }
}

pub(super) fn allows(kind: PermKind, access: AccessClass) -> bool {
    match kind {
        PermKind::Write => true,
        PermKind::Read => access == AccessClass::Read,
        PermKind::Add => access == AccessClass::Atomic,
        PermKind::Append => matches!(access, AccessClass::Write | AccessClass::Atomic),
    }
}

#[derive(Default)]
pub(crate) struct Appends {
    pub(crate) writes: SpanSet,
    pub(crate) atomics: SpanSet,
}

pub(super) struct GivenRecord {
    pub(super) spans: SpanSet,
    pub(super) latest: Vec<(Record, Span)>,
    /// Each take with the bytes released from it.
    pub(super) takes: Vec<(TakeGroup, SpanSet)>,
    pub(super) givers: Vec<Participant>,
    /// Its parts in `Attribution`'s released holds: later participants of the give join them.
    pub(super) released: Vec<ReleasedRef>,
    /// The parts the give released.
    pub(super) parts: Vec<ReleasedPart>,
    /// The released bytes' tcgen05 seeds (bytes, seed set): what each participant's lanes owe (`tcgen_owed`).
    pub(super) owed: Vec<(SpanSet, usize)>,
    /// How many shares of each byte the return released: layer k holds the bytes released at least k + 1 times.
    pub(super) returned: Vec<SpanSet>,
}
