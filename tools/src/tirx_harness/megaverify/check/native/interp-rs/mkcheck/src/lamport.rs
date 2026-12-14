//! The Lamport link (impl-contracts §9): records whose values carry their own readiness. No permission travels;
//! each record's gives, takes and inits are checked against L-excl, L-order, L-once, L-launch, L-id, L-scope and
//! L-value.

use super::*;
use crate::counter::WordEvent;

/// A record of a copy take (`.per_16bytes`): 16 aligned bytes. Other records are 4, 8 or 16 aligned bytes.
const COPIED: usize = 16;

/// What a record holds when a launch starts, by the earlier launches of the sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Start {
    /// No launch of the sequence wrote it: its value is not known to be the sentinel.
    Unknown,
    Sentinel,
    /// The value of a give with this id, not reset since.
    Given(i64),
}

/// A Lamport link operation in progress: `give` is the id of a give (its marker precedes its body); each access is
/// (lane, record, write, a generic-to-async proxy fence of the lane followed it).
#[derive(Default)]
pub(crate) struct LamportScope {
    pub(crate) give: Option<i64>,
    pub(crate) accesses: Vec<(usize, PhysicalByteSpan, bool, bool)>,
}

/// An event of a record: a give (`give: Some(id)`) or init, or a take.
pub(crate) enum Event {
    Write { give: Option<i64>, fenced: bool },
    Take { id: i64, report: bool },
}

struct Write {
    /// The id of a give; `None`: an init.
    give: Option<i64>,
    event: WordEvent,
    /// A proxy fence of the writer followed the generic write (a copy take reads it through the async proxy).
    fenced: bool,
}

struct Take {
    id: i64,
    /// The inits delivered before it: every one is ordered before it (L-order), every later one after it.
    segment: usize,
    event: WordEvent,
    /// A validity-reporting copy: it reads through the async proxy.
    report: bool,
}

#[derive(Default)]
struct Log {
    writes: Vec<Write>,
    takes: Vec<Take>,
    inits: usize,
}

#[derive(Default)]
pub(crate) struct Records {
    logs: HashMap<PhysicalByteSpan, Log>,
    /// The records' offsets and widths by allocation, for L-excl.
    offsets: HashMap<PhysicalAllocationId, BTreeMap<usize, usize>>,
}

fn who(event: &WordEvent) -> String {
    format!("warp {} lane {}", event.warp, event.mask.first().unwrap_or(0))
}

fn record(span: &PhysicalByteSpan) -> Result<(), String> {
    if ![4, 8, 16].contains(&span.byte_len()) || span.byte_offset() % span.byte_len() != 0 {
        return Err(format!("a Lamport record is 4, 8 or 16 aligned bytes, but the operation accesses {span}"));
    }
    Ok(())
}

impl LaunchState {
    pub(crate) fn lamport_scope(&self, warp: usize) -> bool {
        self.scopes.slot(warp).as_ref().is_some_and(|scope| scope.marker.contract() == Some(Contract::Lamport))
    }

    /// A global access: a Lamport operation's (`Ok(true)`: checked here only), or another one, which must not touch
    /// a record (L-excl).
    pub(crate) fn lamport_access(&self, batch: &PhysicalAccessBatch) -> Result<bool, CheckFailure> {
        let warp = batch.operation().id().global_warp_id();
        let descriptor = batch.descriptor();
        if !self.lamport_scope(warp) {
            if self.lamport_any.load(std::sync::atomic::Ordering::Acquire) {
                let records = guard(&self.lamport);
                for access in batch.lanes() {
                    for span in access.footprint().spans() {
                        if let Some(at) = records.overlapping(span) {
                            return Err(self.diagnostics.error(format!(
                                "warp {warp} accesses the Lamport record {at} outside the link's give, take and init (L-excl)"
                            )));
                        }
                    }
                }
            }
            return Ok(false);
        }
        let write = descriptor.kind() != PhysicalAccessKind::Read;
        if descriptor.kind() == PhysicalAccessKind::AtomicReadModifyWrite {
            return Err(self.diagnostics.error("a Lamport operation makes no atomic access"));
        }
        let semantics = descriptor.memory_semantics();
        let strong = semantics.order().is_strong() && semantics.scope().is_some_and(|scope| scope >= MemoryScope::Gpu);
        let mut slot = self.scopes.slot(warp);
        let scope = slot.as_mut().expect("in a Lamport scope");
        let giving = scope.lamport.give.is_some();
        let what = match (write, giving) {
            (false, false) => "take",
            (true, true) => "give",
            (true, false) => "init",
            (false, true) => return Err(self.diagnostics.error(format!("a Lamport give by warp {warp} reads global memory"))),
        };
        if what != "init" && !strong {
            return Err(self.diagnostics.error(format!(
                "a Lamport {what} by warp {warp} accesses its record with a weak or narrower-than-GPU access (L-scope)"
            )));
        }
        for access in batch.lanes() {
            let lane = access.provenance().lane();
            let [span] = access.footprint().spans() else {
                return Err(self.diagnostics.error(format!("a Lamport {what} accesses one record per lane")));
            };
            record(span).map_err(|e| self.diagnostics.error(e))?;
            scope.lamport.accesses.push((lane, *span, write, false));
        }
        drop(slot);
        for access in batch.lanes() {
            for span in access.footprint().spans() {
                self.lamport_register(span)?;
            }
        }
        Ok(true)
    }

    /// A copy issued inside a Lamport take: its global reads are the take's.
    pub(crate) fn lamport_issue(&self, issue: &mut AsyncIssueEffect) -> Result<(), CheckFailure> {
        let warp = issue.operation.id().global_warp_id();
        if !self.lamport_scope(warp) {
            return Ok(());
        }
        let mut spans = Vec::new();
        issue.reads.retain(|batch| {
            if batch.descriptor().space() != PhysicalAccessSpace::Global {
                return true;
            }
            for access in batch.lanes() {
                for span in access.footprint().spans() {
                    spans.push((access.provenance().lane(), *span));
                }
            }
            false
        });
        if issue.writes.iter().any(|batch| batch.descriptor().space() == PhysicalAccessSpace::Global) {
            return Err(self.diagnostics.error(format!("a copy in a Lamport take by warp {warp} writes global memory")));
        }
        for (lane, span) in spans {
            if span.byte_offset() % COPIED != 0 || span.byte_len() % COPIED != 0 {
                return Err(self.diagnostics.error(format!("a Lamport take copies whole 16-byte records, but its copy reads {span}")));
            }
            for k in 0..span.byte_len() / COPIED {
                let one = PhysicalByteSpan::new(span.allocation(), span.byte_offset() + k * COPIED, COPIED).expect("non-empty");
                self.lamport_register(&one)?;
                if let Some(scope) = self.scopes.slot(warp).as_mut() {
                    scope.lamport.accesses.push((lane, one, false, false));
                }
            }
        }
        Ok(())
    }

    /// L-excl: a record's bytes were never used by a Tile or the Residual.
    fn lamport_register(&self, span: &PhysicalByteSpan) -> Result<(), CheckFailure> {
        let bytes = Span::new(PhysicalAccessSpace::Global, *span);
        if self.inter.residual_touched(&bytes) || self.inter.tile_touched(&bytes) {
            return Err(self.diagnostics.error(format!(
                "the Lamport record {span} is also accessed outside the link's give, take and init (L-excl)"
            )));
        }
        let mut records = guard(&self.lamport);
        if let Some(at) = records.overlapping(span).filter(|at| at != span) {
            return Err(self.diagnostics.error(format!("the Lamport record {at} is also accessed as the record {span}")));
        }
        records.offsets.entry(span.allocation()).or_default().insert(span.byte_offset(), span.byte_len());
        self.lamport_any.store(true, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    /// A `fence.proxy.async` (whole or global window) of the warp: it follows the lanes' writes so far.
    pub(crate) fn lamport_fence(&self, operation: &OperationContext, scope: ProxyAsyncFenceScope) {
        if !matches!(scope, ProxyAsyncFenceScope::All | ProxyAsyncFenceScope::Global) {
            return;
        }
        let warp = operation.id().global_warp_id();
        let mask = operation.active_mask();
        if let Some(scope) = self.scopes.slot(warp).as_mut().filter(|s| s.marker.contract() == Some(Contract::Lamport)) {
            for access in scope.lamport.accesses.iter_mut().filter(|a| a.2 && mask.contains(a.0)) {
                access.3 = true;
            }
        }
    }

    /// The give's marker: its body follows.
    pub(crate) fn lamport_give(&self, operation: &OperationContext, marker: &MkMarkerEffect) -> Result<(), CheckFailure> {
        let warp = operation.id().global_warp_id();
        let lane = operation.active_mask().first().unwrap_or(0);
        let id = marker.values().first().map_or(0, |v| v[lane]);
        // L-value: a give never stores the sentinel; its record would never be taken.
        if let Some(Protocol::Lamport { element, sentinel, .. }) = marker.protocol() {
            let (bits, mask) = (8 * u32::from(element), u64::MAX >> (64 - 8 * u32::from(element)));
            for lane in operation.active_mask().lanes() {
                for (w, word) in marker.values().iter().skip(1).enumerate() {
                    for k in 0..32 / bits {
                        if (word[lane] as u64 >> (bits * k)) & mask == u64::from(sentinel) {
                            return Err(self.diagnostics.error(format!(
                                "the give {id} by warp {warp} lane {lane} stores the sentinel {sentinel:#x} in element {} of its record; no take accepts it (L-value)",
                                w as u32 * (32 / bits) + k
                            )));
                        }
                    }
                }
            }
        }
        match self.scopes.slot(warp).as_mut() {
            Some(scope) => scope.lamport.give = Some(id),
            None => return Err(self.diagnostics.error(format!("warp {warp} gives outside its link operation"))),
        }
        Ok(())
    }

    /// The end of a give, take or init: its records' events.
    pub(crate) fn lamport_close(&self, operation: &OperationContext, marker: &MkMarkerEffect, scope: Scope, take: bool) -> Result<(), CheckFailure> {
        let warp = operation.id().global_warp_id();
        let mask = operation.active_mask();
        let first = mask.first().unwrap_or(0);
        let id = marker.values().first().map_or(0, |v| v[first]);
        let give = scope.lamport.give;
        let what = if take { "take" } else if give.is_some() { "give" } else { "init" };
        // One event per lane and record; a copy issued by one lane is the take of every lane of the warp.
        let mut by_lane: BTreeMap<usize, BTreeSet<PhysicalByteSpan>> = BTreeMap::new();
        let mut unfenced = BTreeSet::new();
        for &(lane, span, write, fenced) in &scope.lamport.accesses {
            if write == take {
                return Err(self.diagnostics.error(format!("a Lamport {what} by warp {warp} also {}", if write { "writes" } else { "reads" })));
            }
            by_lane.entry(lane).or_default().insert(span);
            if !fenced {
                unfenced.insert(lane);
            }
        }
        let report = matches!(marker.protocol(), Some(Protocol::Lamport { report: true, .. }));
        if report && take {
            let spans = by_lane.values().flatten().copied().collect::<BTreeSet<_>>();
            by_lane = mask.lanes().map(|lane| (lane, spans.clone())).collect();
        }
        for lane in mask.lanes() {
            let spans = by_lane.remove(&lane).unwrap_or_default();
            if spans.is_empty() {
                return Err(self.diagnostics.error(format!("a Lamport {what} by warp {warp} lane {lane} accesses no record")));
            }
            if !take && spans.len() != 1 {
                return Err(self.diagnostics.error(format!("a Lamport {what} by warp {warp} lane {lane} writes one record")));
            }
            let entry = self.instance_of(warp, lane);
            let event = WordEvent {
                warp,
                mask: lane_mask(lane),
                pos: self.word_event_pos(warp, lane_mask(lane)),
                instance: entry.id,
                intra: lock(&entry.instance).word_stamp(warp, lane),
            };
            for span in spans {
                let what = if take { Event::Take { id, report } } else { Event::Write { give, fenced: !unfenced.contains(&lane) } };
                self.lamport_event(span, event, &entry, what)?;
            }
        }
        Ok(())
    }

    /// L-order, checked by the event
    /// delivered second: a give and a take follow the last init; an init follows the last write, by happens-before
    /// or, after a give, through the takes of its segment (each observed the give and happens before the init), and
    /// follows every take of its segment. A take observes only writes delivered before it.
    fn lamport_event(&self, span: PhysicalByteSpan, event: WordEvent, entry: &Entry, what: Event) -> Result<(), CheckFailure> {
        // `write`: `Some(Some(id))` a give, `Some(None)` an init, `None` a take.
        let (write, id, fenced, report) = match what {
            Event::Write { give, fenced } => (Some(give), 0, fenced, false),
            Event::Take { id, report } => (None, id, false, report),
        };
        let mut records = guard(&self.lamport);
        let log = records.logs.entry(span).or_default();
        let lane = event.mask.first().unwrap_or(0);
        let after = |earlier: &WordEvent| self.word_ordered_after(event.warp, lane, entry, earlier);
        let what = match write {
            Some(Some(_)) => "give",
            Some(None) => "init",
            None => "take",
        };
        let unordered = |other: &str, by: &WordEvent| {
            self.diagnostics.error(format!(
                "the {what} of Lamport record {span} by {} is not ordered after its {other} by {} (L-order)",
                who(&event),
                who(by)
            ))
        };
        if write != Some(None) {
            if let Some(init) = log.writes.iter().rev().find(|w| w.give.is_none()) {
                if !after(&init.event) {
                    return Err(unordered("init", &init.event));
                }
            }
        }
        match write {
            Some(give) => {
                if give.is_none() {
                    let segment = log.takes.iter().filter(|t| t.segment == log.inits).collect::<Vec<_>>();
                    if let Some(t) = segment.iter().find(|t| !after(&t.event)) {
                        return Err(unordered("take", &t.event));
                    }
                    if let Some(last) = log.writes.last() {
                        if !after(&last.event) && (last.give.is_none() || segment.is_empty()) {
                            return Err(unordered(if last.give.is_some() { "give" } else { "init" }, &last.event));
                        }
                    }
                    log.inits += 1;
                }
                log.writes.push(Write { give, event, fenced });
            }
            None => log.takes.push(Take { id, segment: log.inits, event, report }),
        }
        Ok(())
    }

    /// At the launch's end: L-once, L-launch and L-id for each record, and what each record holds for the next
    /// launch.
    pub(crate) fn lamport_finish(&self) -> HashMap<PhysicalByteSpan, Start> {
        let records = guard(&self.lamport);
        let mut out = self.lamport_start.clone();
        for (span, log) in &records.logs {
            let mut state = self.lamport_start.get(span).copied().unwrap_or(Start::Unknown);
            // Segments: from the launch's start or an init to the next init.
            // Each with the init that starts it in this launch.
            let mut segments: Vec<(Start, Vec<&Write>)> = vec![(state, Vec::new())];
            let mut inits: Vec<Option<&Write>> = vec![None];
            for write in &log.writes {
                match write.give {
                    Some(_) => segments.last_mut().expect("one").1.push(write),
                    None => {
                        segments.push((Start::Sentinel, Vec::new()));
                        inits.push(Some(write));
                    }
                }
            }
            // A copy take reads, through the async proxy, the init that starts its segment and the segment's give:
            // each generic write of this launch needs its writer's proxy fence after it (PTX 9.7.10.28.2).
            for take in log.takes.iter().filter(|t| t.report) {
                let read = inits[take.segment].into_iter().chain(segments[take.segment].1.first().copied());
                if let Some(write) = read.into_iter().find(|w| !w.fenced) {
                    self.diagnostics.late_error(format!(
                        "the copy take of Lamport record {span} by {} reads through the async proxy the {} by {}, a generic write with no proxy fence after it (cross-proxy RAW)",
                        who(&take.event),
                        if write.give.is_some() { "give" } else { "init" },
                        who(&write.event)
                    ));
                }
            }
            for (start, gives) in &segments {
                match (gives.as_slice(), start) {
                    ([], _) | ([_], Start::Sentinel) => {}
                    ([give, ..], Start::Given(id)) => self.diagnostics.late_error(format!(
                        "the give of Lamport record {span} by {} writes over the value of give {id} of an earlier launch, not reset since (L-once)",
                        who(&give.event)
                    )),
                    ([give, ..], Start::Unknown) => self.diagnostics.late_error(format!(
                        "the give of Lamport record {span} by {}: the record is not known to hold the sentinel before it; an init (the host's fill, as a launch) resets it (L-launch)",
                        who(&give.event)
                    )),
                    ([_, second, ..], Start::Sentinel) => self.diagnostics.late_error(format!(
                        "Lamport record {span} is given twice between resets, again by {} (L-once)",
                        who(&second.event)
                    )),
                }
            }
            for take in &log.takes {
                let (start, gives) = &segments[take.segment];
                let given = match (gives.first(), start) {
                    (Some(give), _) => give.give,
                    (None, Start::Given(id)) => Some(*id),
                    (None, Start::Sentinel) => {
                        self.diagnostics.late_error(format!(
                            "the take of Lamport record {span} by {}: no give of the record precedes its next reset (L-launch)",
                            who(&take.event)
                        ));
                        continue;
                    }
                    (None, Start::Unknown) => {
                        self.diagnostics.late_error(format!(
                            "the take of Lamport record {span} by {} may accept the value the record held before the sequence (L-launch)",
                            who(&take.event)
                        ));
                        continue;
                    }
                };
                if given != Some(take.id) {
                    self.diagnostics.late_error(format!(
                        "the take {} of Lamport record {span} by {} accepts the give {} (L-id)",
                        take.id,
                        who(&take.event),
                        given.unwrap_or(-1)
                    ));
                }
            }
            let (start, gives) = segments.last().expect("one");
            state = gives.first().map_or(*start, |give| Start::Given(give.give.expect("a give")));
            out.insert(*span, state);
        }
        out
    }
}

impl Records {
    fn overlapping(&self, span: &PhysicalByteSpan) -> Option<PhysicalByteSpan> {
        let offsets = self.offsets.get(&span.allocation())?;
        let lo = span.byte_offset().saturating_sub(15);
        let (at, len) = offsets.range(lo..span.byte_end()).find(|(at, len)| *at + *len > span.byte_offset())?;
        PhysicalByteSpan::new(span.allocation(), *at, *len).ok()
    }
}
