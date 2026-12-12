use super::*;

pub(super) struct DeferredDeposit {
    after: Vec<u64>,
    pieces: Vec<Piece>,
    givers: Givers,
}

/// A Launcher take of bytes whose return still waits behind an unsettled take (`DeferredDeposit`): its hold waits
/// (`pending`, as a link take's for a give not yet placed) and its ledger take follows that deposit, whichever of
/// the two is delivered first. `piece.lanes` are its taking lanes; `joiners` the later participants of its event.
pub(super) struct DeferredTake {
    entry: Entry,
    key: EventKey,
    pending: u64,
    warp: usize,
    piece: Piece,
    committed: Vec<u64>,
    joiners: Vec<(usize, WarpMask, Vec<Piece>, Vec<(usize, u8)>)>,
    /// What its lanes returned of its bytes, read when it was deferred (as the immediate take reads it): inherited
    /// at resume if the grant inherits. Read later, the lanes may have fenced, given or retaken since.
    inherited: Inherited,
}

#[derive(Default)]
struct Inherited {
    proxy: intra::ProxyTags,
    prefenced: Option<(intra::ProxyTag, WarpMask)>,
    pipe: Vec<(intra::Pending, SpanSet)>,
    tcgen_owed: Option<(SpanSet, WarpMask)>,
    observed: Vec<(intra::Pending, SpanSet)>,
}

#[derive(Clone, Default)]
struct LaneOwed {
    deposit: usize,
    owed: intra::ProxyTags,
    fenced: intra::ProxyTags,
    tcgen: SpanSet,
}

/// Indexed by bytes and by deposit: a return, retake or settlement touches
/// only the entries of its bytes, not every return the lane made.
#[derive(Default)]
pub(super) struct LaneOwedSet {
    slots: Vec<Option<LaneOwed>>,
    /// Per slot, the bytes `index` lists it under (a superset of its bytes).
    indexed: Vec<SpanSet>,
    tcgen_entries: usize,
    free: Vec<usize>,
    index: Option<intra::HoldIndex>,
    live: usize,
    by_deposit: HashMap<usize, Vec<usize>>,
}

/// A lane usually owes for a few returns: below this, a scan costs less than
/// an index.
const LANE_OWED_SCAN: usize = 16;

impl LaneOwedSet {
    fn bytes(entry: &LaneOwed) -> SpanSet {
        entry.owed.spans().union(&entry.fenced.spans()).union(&entry.tcgen)
    }

    fn is_empty(&self) -> bool {
        self.by_deposit.is_empty()
    }

    /// A superset of the slots whose bytes overlap `spans`.
    fn overlapping(&self, spans: &SpanSet) -> Vec<usize> {
        let Some(index) = &self.index else {
            return (0..self.slots.len()).filter(|&slot| self.slots[slot].is_some() && self.indexed[slot].overlaps_set(spans)).collect();
        };
        let mut slots = spans.hulls().flat_map(|span| index.overlapping(&span)).collect::<Vec<_>>();
        slots.sort_unstable();
        slots.dedup();
        slots
    }

    fn overlapping_entries<'a>(&'a self, spans: &SpanSet) -> impl Iterator<Item = &'a LaneOwed> + 'a {
        self.overlapping(spans).into_iter().filter_map(|slot| self.slots[slot].as_ref())
    }

    fn iter_mut(&mut self) -> impl Iterator<Item = &mut LaneOwed> {
        self.slots.iter_mut().flatten()
    }

    fn slot_of(&self, deposit: usize) -> Option<usize> {
        self.by_deposit.get(&deposit).and_then(|slots| slots.first().copied())
    }

    fn push(&mut self, entry: LaneOwed) {
        let slot = self.free.pop().unwrap_or_else(|| {
            self.slots.push(None);
            self.indexed.push(SpanSet::default());
            self.slots.len() - 1
        });
        let bytes = Self::bytes(&entry);
        self.live += 1;
        match &mut self.index {
            Some(index) => index.insert(slot, &bytes),
            None if self.live > LANE_OWED_SCAN => {
                let mut index = intra::HoldIndex::default();
                for (other, indexed) in self.indexed.iter().enumerate() {
                    if self.slots[other].is_some() {
                        index.insert(other, indexed);
                    }
                }
                index.insert(slot, &bytes);
                self.index = Some(index);
            }
            None => {}
        }
        self.indexed[slot] = bytes;
        self.tcgen_entries += usize::from(!entry.tcgen.is_empty());
        self.by_deposit.entry(entry.deposit).or_default().push(slot);
        self.slots[slot] = Some(entry);
    }

    fn update(&mut self, slot: usize, change: impl FnOnce(&mut LaneOwed)) {
        let entry = self.slots[slot].as_mut().expect("live entry");
        let owed_tcgen = !entry.tcgen.is_empty();
        change(entry);
        self.tcgen_entries = self.tcgen_entries + usize::from(!entry.tcgen.is_empty()) - usize::from(owed_tcgen);
        let entry = self.slots[slot].as_ref().expect("live entry");
        let after = Self::bytes(entry);
        if after == self.indexed[slot] {
            return;
        }
        if Self::owes_nothing(entry) {
            self.release(slot);
        } else {
            if let Some(index) = &mut self.index {
                index.remove(slot, &self.indexed[slot]);
                index.insert(slot, &after);
            }
            self.indexed[slot] = after;
        }
    }

    /// `change` only clears: the entry stays listed under its bytes from before
    /// (a superset) until it owes nothing.
    fn shrink(&mut self, slot: usize, change: impl FnOnce(&mut LaneOwed)) {
        let entry = self.slots[slot].as_mut().expect("live entry");
        let owed_tcgen = !entry.tcgen.is_empty();
        change(entry);
        self.tcgen_entries = self.tcgen_entries + usize::from(!entry.tcgen.is_empty()) - usize::from(owed_tcgen);
        let entry = self.slots[slot].as_ref().expect("live entry");
        if Self::owes_nothing(entry) {
            self.release(slot);
        }
    }

    fn owes_nothing(entry: &LaneOwed) -> bool {
        entry.owed.is_empty() && entry.fenced.is_empty() && entry.tcgen.is_empty()
    }

    fn release(&mut self, slot: usize) {
        let entry = self.slots[slot].take().expect("live entry");
        self.tcgen_entries -= usize::from(!entry.tcgen.is_empty());
        let indexed = std::mem::take(&mut self.indexed[slot]);
        if let Some(index) = &mut self.index {
            index.remove(slot, &indexed);
        }
        self.live -= 1;
        self.free.push(slot);
        if let Some(slots) = self.by_deposit.get_mut(&entry.deposit) {
            slots.retain(|s| *s != slot);
            if slots.is_empty() {
                self.by_deposit.remove(&entry.deposit);
            }
        }
    }
}

impl LaunchState {
    pub(super) fn launcher_take(&self, operation: &OperationContext, marker: &MkMarkerEffect) -> Result<(), CheckFailure> {
        let _cost = prof::scope(prof::Term::Launcher);
        let warp = operation.id().global_warp_id();
        let (groups, residual) = self.router.current(warp, operation.active_mask());
        if !residual.is_empty() {
            return Err(self.diagnostics.error(format!("Launcher take by warp {warp} outside a Task")));
        }
        Counters::add(&self.counters().takes, 1);
        for group in groups {
            let rounds = {
                let mut instance = lock(&group.entry.instance);
                Self::by_handoff(marker, group.mask)
                    .into_iter()
                    .flat_map(|(id, mask)| instance.round_parts(EventKey::new(marker, id), warp, mask))
                    .collect::<Vec<_>>()
            };
            for (mask, key) in rounds {
                let mut pieces = self.pieces(operation, marker, mask)?;
                let mut instance = lock(&group.entry.instance);
                let joined = instance.joins_take(key, warp, mask);
                if joined {
                    // A later participant is supplied as the first one is: a shared kind by its own return, a
                    // voucher of one, or the root (the ledger's `launcher_join`); W by the returns the first took,
                    // which must be its own too.
                    let mut event = instance.take_threads(key);
                    event.extend(mask.into_iter().map(|lane| (warp, lane as u8)));
                    // A naming the take holds a share of already joins it; a further naming (a lane's repeated entry
                    // past the take's) is a share of its own, taken below as the first participant's are.
                    let (covered, further): (Vec<_>, Vec<_>) =
                        pieces.into_iter().partition(|piece| instance.take_covers_copy(key, piece.copy, &piece.spans));
                    // The first participant's take still waits for a deposit: so does this one's part in the ledger.
                    let deferred = self.deferred_takes_count.load(std::sync::atomic::Ordering::Relaxed) > 0 && {
                        let mut takes = timed(&self.deferred_takes, &GLOBAL_LOCK_WAIT_US);
                        match takes.iter_mut().find(|t| t.entry.id == group.entry.id && t.key == key) {
                            Some(take) => {
                                take.joiners.push((warp, mask, covered.clone(), event.clone()));
                                true
                            }
                            None => false,
                        }
                    };
                    let absorbed = match deferred {
                        true => Vec::new(),
                        false => self.join_ledger(group.entry.id, key, warp, mask, &event, &covered, &instance.label)?,
                    };
                    let named = covered.iter().chain(&further).map(|piece| (piece.spans.clone(), piece.lanes.and(mask))).collect::<Vec<_>>();
                    instance.join_take(key, warp, mask, &named).map_err(|fault| self.fault(fault))?;
                    instance.retook(key, warp, mask, &absorbed).map_err(|fault| self.fault(fault))?;
                    instance.carry(key, &self.accessed_before(&absorbed));
                    for piece in &covered {
                        let lanes = piece.lanes.and(mask);
                        let (owed, prefenced) = self.lane_tag(warp, lanes, &piece.spans);
                        let (tcgen_owed, observed) = self.lane_tcgen(warp, lanes, &piece.spans);
                        // What the first taker carries in (`pipe`), a joining lane carries in too.
                        let pipe = self.lane_pending(warp, lanes, &piece.spans);
                        self.consume_lane_tags(warp, lanes, &piece.spans);
                        if tcgen_owed.is_some() {
                            Counters::add(&self.counters().launcher_tcgen_owed, 1);
                        }
                        if !owed.is_empty() || prefenced.is_some() || tcgen_owed.is_some() || !pipe.is_empty() {
                            instance.join_inherit(key, warp, lanes, &piece.spans, &owed, prefenced, tcgen_owed, observed, pipe);
                        }
                    }
                    pieces = further;
                    if pieces.is_empty() {
                        continue;
                    }
                }
                let mut holds = Vec::new();
                let mut consumed = Vec::new();
                let mut absorbed = Vec::new();
                let mut from_root = SpanSet::default();
                let mut waiting = Vec::new();
                // The bytes the instance holds a share of join it, the others are a share of their own (C4).
                let pieces = pieces
                    .into_iter()
                    .flat_map(|piece| {
                        let held = instance.held(piece.kind, &piece.spans);
                        let fresh = piece.spans.difference(&held);
                        match held.is_empty() || fresh.is_empty() {
                            true => vec![piece],
                            false => vec![Piece { spans: held, ..piece.clone() }, Piece { spans: fresh, ..piece }],
                        }
                    })
                    .collect::<Vec<_>>();
                for piece in pieces {
                    let lanes = piece.lanes.and(mask);
                    let takers = lanes.into_iter().map(|lane| (warp, lane as u8)).collect::<Vec<_>>();
                    // A new take event (a later participant joins one that began before). A later participant's further
                    // naming is a share of the take it joins, not a retake.
                    if piece.kind != crate::PermKind::Write && !joined {
                        instance.launcher_retake_ordered(warp, lanes, &piece.spans).map_err(|fault| self.fault(fault))?;
                    }
                    let committed = instance.giving_root_shares(piece.kind, &piece.spans, warp, lanes);
                    // Checked and registered under the deposits' lock, so that a deposit landing in between hands the
                    // take over (`land_deposits`).
                    {
                        let deposits = timed(&self.deferred_deposits, &GLOBAL_LOCK_WAIT_US);
                        if Self::awaits_in(&deposits, self.deferred_count.load(std::sync::atomic::Ordering::Relaxed), &piece.spans, None) {
                            let pending = self.next_occurrence.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            holds.push(NewHold {
                                kind: piece.kind,
                                spans: piece.spans.clone(),
                                label: piece.label.clone(),
                                from_root: false,
                                proxy: Default::default(),
                                tcgen: false,
                                lanes: Some(lanes),
                                pending: Some(pending),
                                pipe: Vec::new(),
                                prefenced: None,
                                observed: Default::default(),
                                tcgen_owed: None,
                                epoch: 0,
                                repeated: false,
                                copy: piece.copy,
                            });
                            let (proxy, prefenced) = self.lane_tag(warp, lanes, &piece.spans);
                            let pipe = self.lane_pending(warp, lanes, &piece.spans);
                            let (tcgen_owed, observed) = self.lane_tcgen(warp, lanes, &piece.spans);
                            self.consume_lane_tags(warp, lanes, &piece.spans);
                            waiting.push(DeferredTake {
                                entry: group.entry.clone(),
                                key,
                                pending,
                                warp,
                                piece: Piece { lanes, ..piece },
                                committed,
                                joiners: Vec::new(),
                                inherited: Inherited { proxy, prefenced, pipe, tcgen_owed, observed },
                            });
                            continue;
                        }
                    }
                    let grant = self
                        .inter
                        .launcher_take(group.entry.id, &takers, piece.kind, &piece.spans, &piece.label, piece.copy, &committed)
                        .map_err(|error| {
                            if self.awaits_deposit(&piece.spans) {
                                self.diagnostics.incomplete(format!(
                                    "Launcher take of {} in {}: its bytes were returned before their take from a link settled, and that return has not reached the Launcher yet (not supported yet)",
                                    piece.label, instance.label
                                ))
                            } else {
                                self.diagnostics.error(format!("{} in {}", self.name_tiles(error), instance.label))
                            }
                        })?;
                    Counters::add(
                        if grant.from_root { &self.counters().launcher_root_takes } else { &self.counters().launcher_same_thread_takes },
                        1,
                    );
                    // A take that joins the instance's share (`repeated`) brings its lanes' own returns and fences, as a
                    // later participant of a take does; a fresh root share supersedes them.
                    let inherit = !grant.from_root || grant.repeated;
                    let (proxy, prefenced) =
                        if inherit { self.lane_tag(warp, piece.lanes.and(mask), &piece.spans) } else { Default::default() };
                    if grant.root_settled {
                        from_root = from_root.union(&piece.spans);
                    }
                    consumed.extend(grant.deposits);
                    absorbed.extend(grant.absorbed);
                    let pipe = if inherit { self.lane_pending(warp, piece.lanes.and(mask), &piece.spans) } else { Vec::new() };
                    let (tcgen_owed, observed) =
                        if inherit { self.lane_tcgen(warp, piece.lanes.and(mask), &piece.spans) } else { Default::default() };
                    // Whatever these lanes returned of these bytes is superseded by this take (inherited above,
                    // or, from the root, not theirs any more).
                    self.consume_lane_tags(warp, piece.lanes.and(mask), &piece.spans);
                    if tcgen_owed.is_some() {
                        Counters::add(&self.counters().launcher_tcgen_owed, 1);
                    }
                    let epoch = grant.epoch;
                    holds.push(NewHold {
                        kind: piece.kind,
                        spans: piece.spans,
                        label: piece.label,
                        from_root: grant.from_root,
                        proxy,
                        tcgen: false,
                        lanes: Some(lanes),
                        pending: None,
                        pipe,
                        prefenced,
                        observed,
                        tcgen_owed,
                        epoch,
                        repeated: grant.repeated,
                        copy: piece.copy,
                    });
                }
                instance.take(key, warp, mask, holds, joined).map_err(|fault| self.fault(fault))?;
                instance.retook(key, warp, mask, &absorbed).map_err(|fault| self.fault(fault))?;
                instance.carry(key, &self.accessed_before(&[&absorbed[..], &consumed[..]].concat()));
                if !waiting.is_empty() {
                    // Under the deposits' lock (see above): a deposit lands either before this or hands these over.
                    let _deposits = timed(&self.deferred_deposits, &GLOBAL_LOCK_WAIT_US);
                    self.deferred_takes_count.fetch_add(waiting.len(), std::sync::atomic::Ordering::Relaxed);
                    timed(&self.deferred_takes, &GLOBAL_LOCK_WAIT_US).extend(waiting);
                }
                self.take_sources.stripe(&(group.entry.id, key)).entry((group.entry.id, key)).or_default().extend(consumed);
                if !from_root.is_empty() {
                    let mut root = self.root_supplied.stripe(&(group.entry.id, key));
                    let bytes = root.entry((group.entry.id, key)).or_default();
                    *bytes = bytes.union(&from_root);
                }
            }
        }
        Ok(())
    }

    pub(super) fn launcher_give(&self, operation: &OperationContext, marker: &MkMarkerEffect) -> Result<(), CheckFailure> {
        let _cost = prof::scope(prof::Term::Launcher);
        let warp = operation.id().global_warp_id();
        let (groups, residual) = self.router.current(warp, operation.active_mask());
        if !residual.is_empty() {
            return Err(self.diagnostics.error(format!("Launcher give by warp {warp} outside a Task")));
        }
        Counters::add(&self.counters().gives, 1);
        for group in groups {
            let rounds = {
                let mut instance = lock(&group.entry.instance);
                Self::by_handoff(marker, group.mask)
                    .into_iter()
                    .flat_map(|(id, mask)| instance.round_parts(EventKey::new(marker, id), warp, mask))
                    .collect::<Vec<_>>()
            };
            for (handoff_mask, handoff_key) in rounds {
                let all = self.pieces(operation, marker, handoff_mask)?;
                for (mask, pieces, key) in Self::lane_parts(all, handoff_mask, handoff_key) {
                let mut instance = lock(&group.entry.instance);
                let spans = Piece::spans_of(&pieces);
                let exclusive = Piece::spans_of(pieces.iter().filter(|piece| piece.kind == crate::PermKind::Write));
                let late = instance.launcher_give_joins(key, warp, mask, &spans).is_some();
                if !late {
                    for piece in &pieces {
                        if !instance.holds_cover(&piece.spans) {
                            return Err(self.diagnostics.error(format!(
                                "give of {} ({}) to the launch in {}: the Tile does not hold it (no usable covering permission segment, G1)",
                                piece.label,
                                region::kind_name(piece.kind),
                                instance.label
                            )));
                        }
                    }
                }
                let label = pieces.iter().map(|p| p.label.as_ref()).collect::<Vec<_>>().join(", ");
                // A take of these bytes that has not settled: the shares reach
                // the Launcher when it does (registered under the instance lock).
                let after = instance.unsettled_overlapping(&spans);
                // Bytes named again (a further entry of the same bytes): each naming is a share.
                let mut seen = SpanSet::default();
                let mut again = Vec::new();
                for piece in &pieces {
                    let twice = piece.spans.intersection(&seen);
                    if !twice.is_empty() {
                        again.push(twice);
                    }
                    seen = seen.union(&piece.spans);
                }
                let (_, tags, tcgen_owed, fresh, layers, accessed) = instance.launcher_give(key, warp, mask, &spans, &again, &label).map_err(|fault| self.fault(fault))?;
                let appended = instance.take_append_writes(Some(&spans));
                self.inter.append_written(group.entry.id, &appended).map_err(|e| self.diagnostics.error(e))?;
                let lanes = mask.into_iter().map(|lane| (warp, lane as u8)).collect::<BTreeSet<_>>();
                let mut deposits = self.deposits.stripe(&(group.entry.id, key));
                let records = deposits.entry((group.entry.id, key)).or_default();
                if late {
                    // One return event (marker, handoff, round), each piece returned by the lanes that named it
                    // (design §3.2): bytes an earlier participant named too become a return of both, bytes only
                    // this one names a return of its own.
                    let mut regiven = Vec::new();
                    let mut joined_whole = Vec::new();
                    let mut kept = Vec::new();
                    // A participant is a returner of every earlier return's bytes it names; bytes it released
                    // (`fresh`: bytes no one named, or a further share) are besides a return of its own.
                    for (given, givers) in std::mem::take(records) {
                        let both = given.intersection(&spans);
                        if both.is_empty() {
                            kept.push((given, givers));
                            continue;
                        }
                        let rest = given.difference(&spans);
                        if rest.is_empty() {
                            // All of that return's bytes: its threads grow in place, so a deposit still deferred
                            // behind an unsettled take (`deferred_deposits`) lands with them too.
                            guard(&givers).extend(lanes.iter().copied());
                            let threads = lanes.iter().copied().collect::<Vec<_>>();
                            self.inter.deposit_joined(&given, &givers, &threads);
                            joined_whole.push(Arc::clone(&givers));
                            kept.push((given, givers));
                            continue;
                        }
                        let union: Givers = Arc::new(Mutex::new(guard(&givers).iter().copied().chain(lanes.iter().copied()).collect()));
                        kept.push((rest, Arc::clone(&givers)));
                        kept.push((both.clone(), Arc::clone(&union)));
                        regiven.push((both, givers, union));
                    }
                    let own: Givers = Arc::new(Mutex::new(lanes.clone()));
                    if !fresh.is_empty() {
                        kept.push((fresh.clone(), Arc::clone(&own)));
                    }
                    *records = kept;
                    drop(deposits);
                    let mut owed = intra::ProxyTags::default();
                    // What the return this participant joins requires, it owes too (as its first participant does).
                    for givers in &joined_whole {
                        if let Some((_, tags)) = timed(&self.deposit_tags, &GLOBAL_LOCK_WAIT_US).get(&(Arc::as_ptr(givers) as usize)) {
                            owed.merge(tags);
                        }
                    }
                    for (both, old, new) in &regiven {
                        self.inter.deposit_regiven(both, old, new);
                        let old_tags = timed(&self.deposit_tags, &GLOBAL_LOCK_WAIT_US).get(&(Arc::as_ptr(old) as usize)).map(|(_, tags)| tags.clone()).unwrap_or_default();
                        self.tag_deposit(new, &old_tags);
                        owed.merge(&old_tags);
                        self.deposit_accessed(new, &self.accessed_before(&[(both.clone(), Arc::clone(old))]));
                    }
                    self.tag_deposit(&own, &tags);
                    self.deposit_accessed(&own, &accessed);
                    owed.merge(&tags);
                    let deposit = joined_whole
                        .first()
                        .map(|givers| Arc::as_ptr(givers) as usize)
                        .or_else(|| regiven.first().map(|(_, _, new)| Arc::as_ptr(new) as usize))
                        .unwrap_or(Arc::as_ptr(&own) as usize);
                    self.set_lane_tags(warp, mask, &spans, &exclusive, &owed, deposit);
                    self.set_lane_tcgen(warp, &tcgen_owed, deposit);
                    let released = Self::by_naming(&pieces, &layers);
                    // As the first participant's: bytes a take that has not settled holds reach the Launcher when it
                    // settles, whichever of the two is delivered first.
                    let after = instance.unsettled_overlapping(&fresh);
                    if !after.is_empty() {
                        timed(&self.deferred_deposits, &GLOBAL_LOCK_WAIT_US)
                            .entry(group.entry.id)
                            .or_default()
                            .push(DeferredDeposit { after, pieces: released, givers: own });
                        self.deferred_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        continue;
                    }
                    for piece in &released {
                        self.inter
                            .launcher_give(group.entry.id, piece.kind, &piece.spans, &own, &piece.label)
                            .map_err(|error| self.diagnostics.error(format!("{error} in {}", instance.label)))?;
                    }
                    continue;
                }
                let givers: Givers = Arc::new(Mutex::new(lanes));
                self.tag_deposit(&givers, &tags);
                self.deposit_accessed(&givers, &accessed);
                self.set_lane_tags(warp, mask, &spans, &exclusive, &tags, Arc::as_ptr(&givers) as usize);
                self.set_lane_tcgen(warp, &tcgen_owed, Arc::as_ptr(&givers) as usize);
                records.push((spans.clone(), Arc::clone(&givers)));
                drop(deposits);
                if !after.is_empty() {
                    timed(&self.deferred_deposits, &GLOBAL_LOCK_WAIT_US)
                        .entry(group.entry.id)
                        .or_default()
                        .push(DeferredDeposit { after, pieces, givers });
                    self.deferred_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    continue;
                }
                for piece in &pieces {
                    self.inter
                        .launcher_give(group.entry.id, piece.kind, &piece.spans, &givers, &piece.label)
                        .map_err(|error| self.diagnostics.error(format!("{error} in {}", instance.label)))?;
                }
                }
            }
        }
        Ok(())
    }

    /// Each lane returns what it named; the other lanes need not follow its accesses.
    fn lane_parts(pieces: Vec<region::Piece>, mask: WarpMask, key: EventKey) -> Vec<(WarpMask, Vec<region::Piece>, EventKey)> {
        if pieces.iter().all(|piece| piece.lanes == mask) {
            return vec![(mask, pieces, key)];
        }
        let mut parts: Vec<(WarpMask, Vec<region::Piece>, EventKey)> = Vec::new();
        for piece in pieces {
            let lanes = piece.lanes;
            match parts.iter_mut().find(|(m, ..)| *m == lanes) {
                Some((_, list, _)) => list.push(piece),
                None => {
                    let key = if lanes == mask { key } else { EventKey { lanes: Some(lanes), ..key } };
                    parts.push((lanes, vec![piece], key));
                }
            }
        }
        parts
    }

    fn tag_deposit(&self, givers: &Givers, tags: &intra::ProxyTags) {
        if tags.is_empty() {
            return;
        }
        let mut all = timed(&self.deposit_tags, &GLOBAL_LOCK_WAIT_US);
        all.entry(Arc::as_ptr(givers) as usize).or_insert_with(|| (Arc::clone(givers), intra::ProxyTags::default())).1.merge(tags);
    }

    fn deposit_accessed(&self, givers: &Givers, bytes: &SpanSet) {
        if self.generic_only || bytes.is_empty() {
            return;
        }
        let mut all = timed(&self.deposit_accessed, &GLOBAL_LOCK_WAIT_US);
        let (_, accessed) = all.entry(Arc::as_ptr(givers) as usize).or_insert_with(|| (Arc::clone(givers), SpanSet::default()));
        *accessed = accessed.union(bytes);
    }

    /// The bytes of `returns` that threads accessed before them.
    fn accessed_before(&self, returns: &[(SpanSet, Givers)]) -> SpanSet {
        let all = timed(&self.deposit_accessed, &GLOBAL_LOCK_WAIT_US);
        let accessed = returns
            .iter()
            .filter_map(|(bytes, givers)| all.get(&(Arc::as_ptr(givers) as usize)).map(|(_, accessed)| accessed.intersection(bytes)))
            .collect::<Vec<_>>();
        SpanSet::union_all(accessed.iter())
    }

    /// A return replaces what the lanes owed for the `exclusive` bytes (W
    /// returns: every earlier share of them came back and was retaken); another
    /// read share's return keeps its own requirement until a retake inherits it.
    fn set_lane_tags(&self, warp: usize, mask: WarpMask, spans: &SpanSet, exclusive: &SpanSet, tags: &intra::ProxyTags, deposit: usize) {
        if self.generic_only {
            return;
        }
        let mut stripe = self.lane_tags.stripe(&warp);
        if tags.is_empty() && !stripe.contains_key(&warp) {
            return;
        }
        let lanes = stripe.entry(warp).or_default();
        let within = tags.within(spans);
        for lane in mask {
            let lane = lane as u8;
            if within.is_empty() && !lanes.contains_key(&lane) {
                continue;
            }
            let owed = lanes.entry(lane).or_default();
            if !exclusive.is_empty() {
                Self::consume_lane_owed(owed, exclusive);
            }
            let shared = spans.difference(exclusive);
            if !shared.is_empty() && owed.overlapping_entries(&shared).any(|entry| !entry.owed.is_empty() || !entry.fenced.is_empty()) {
                Counters::add(&self.counters().launcher_read_shares_kept, 1);
            }
            if !within.is_empty() {
                owed.push(LaneOwed { deposit, owed: within.clone(), fenced: Default::default(), tcgen: SpanSet::default() });
            }
        }
    }

    /// Tensor Memory returned before the `tcgen05.fence::after_thread_sync` its
    /// take from a handoff needs: the retake owes the fence (PTX 9.7.18.6.3: it
    /// orders the lane's later tcgen05 operations after its prior
    /// synchronization; returns and retakes are no instructions).
    fn set_lane_tcgen(&self, warp: usize, owing: &[(u8, SpanSet)], deposit: usize) {
        if owing.is_empty() {
            return;
        }
        let mut stripe = self.lane_tags.stripe(&warp);
        let lanes = stripe.entry(warp).or_default();
        for (lane, bytes) in owing {
            let owed = lanes.entry(*lane).or_default();
            match owed.slot_of(deposit) {
                Some(slot) => owed.update(slot, |entry| entry.tcgen = entry.tcgen.union(bytes)),
                None => owed.push(LaneOwed { deposit, owed: Default::default(), fenced: Default::default(), tcgen: bytes.clone() }),
            }
        }
    }

    pub(super) fn fence_lane_tcgen(&self, warp: usize, mask: WarpMask) {
        let mut stripe = self.lane_tags.stripe(&warp);
        let Some(lanes) = stripe.get_mut(&warp) else { return };
        for lane in mask {
            let Some(owed) = lanes.get_mut(&(lane as u8)) else { continue };
            let slots = (0..owed.slots.len()).filter(|slot| owed.slots[*slot].as_ref().is_some_and(|e| !e.tcgen.is_empty())).collect::<Vec<_>>();
            for slot in slots {
                owed.update(slot, |entry| entry.tcgen = SpanSet::default());
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn lane_tcgen(&self, warp: usize, mask: WarpMask, spans: &SpanSet) -> (Option<(SpanSet, WarpMask)>, Vec<(intra::Pending, SpanSet)>) {
        let stripe = self.lane_tags.stripe(&warp);
        let Some(lanes) = stripe.get(&warp) else { return Default::default() };
        if mask.into_iter().all(|lane| lanes.get(&(lane as u8)).is_none_or(|owed| owed.tcgen_entries == 0)) {
            return Default::default();
        }
        let mut bytes = Vec::new();
        let mut owing = WarpMask::NONE;
        let mut observed = intra::ProxyTags::default();
        for lane in mask {
            for entry in lanes.get(&(lane as u8)).into_iter().flat_map(|set| set.overlapping_entries(spans)) {
                let owed = entry.tcgen.intersection(spans);
                if !owed.is_empty() {
                    owing = owing.or(lane_mask(lane));
                    bytes.push(owed);
                    observed.merge(&entry.owed.within(spans));
                }
            }
        }
        if owing.is_empty() {
            return Default::default();
        }
        (Some((SpanSet::union_all(bytes.iter()), owing)), observed.observed_at(spans))
    }

    /// A retake inherited these entries (`lane_tag`, `lane_pending`); the
    /// retaking instance's next return owes what of them it did not discharge.
    fn consume_lane_owed(owed: &mut LaneOwedSet, spans: &SpanSet) {
        for slot in owed.overlapping(spans) {
            // The index is a superset: an entry with none of these bytes is left as it is.
            let touched = owed.slots[slot]
                .as_ref()
                .is_some_and(|entry| entry.owed.overlaps(spans) || entry.fenced.overlaps(spans) || entry.tcgen.overlaps_set(spans));
            if !touched {
                continue;
            }
            owed.shrink(slot, |entry| {
                entry.owed.clear(spans);
                entry.fenced.clear(spans);
                entry.tcgen = entry.tcgen.difference(spans);
            });
        }
    }

    fn consume_lane_tags(&self, warp: usize, mask: WarpMask, spans: &SpanSet) {
        let mut stripe = self.lane_tags.stripe(&warp);
        let Some(lanes) = stripe.get_mut(&warp) else { return };
        for lane in mask {
            if let Some(owed) = lanes.get_mut(&(lane as u8)) {
                Self::consume_lane_owed(owed, spans);
            }
        }
    }

    /// The fence follows the return, which follows every access of the
    /// returning instance by quiescence: it bridges what the lanes owe for an
    /// access after their own retake.
    pub(super) fn fence_lane_tags(&self, warp: usize, mask: WarpMask, space: intra::FenceSpace) {
        let mut stripe = self.lane_tags.stripe(&warp);
        let Some(lanes) = stripe.get_mut(&warp) else { return };
        for lane in mask {
            // Bytes move from owed to fenced: an entry's bytes, and the index, stay.
            for entry in lanes.get_mut(&(lane as u8)).into_iter().flat_map(LaneOwedSet::iter_mut) {
                if entry.owed.is_empty() {
                    continue;
                }
                let covered = entry.owed.covered(|storage| space.covers(storage));
                entry.owed.drop_covered(|storage| space.covers(storage));
                entry.fenced.merge(&covered);
            }
        }
    }

    fn lane_tag(&self, warp: usize, mask: WarpMask, spans: &SpanSet) -> (intra::ProxyTags, Option<(intra::ProxyTag, WarpMask)>) {
        let stripe = self.lane_tags.stripe(&warp);
        let Some(lanes) = stripe.get(&warp) else { return Default::default() };
        if mask.into_iter().all(|lane| lanes.get(&(lane as u8)).is_none_or(|owed| owed.is_empty())) {
            return Default::default();
        }
        let mut by_deposit: BTreeMap<usize, (intra::ProxyTags, intra::ProxyTag, WarpMask)> = BTreeMap::new();
        for lane in mask {
            for entry in lanes.get(&(lane as u8)).into_iter().flat_map(|set| set.overlapping_entries(spans)) {
                let (owed, fenced, fencers) = by_deposit.entry(entry.deposit).or_default();
                owed.merge(&entry.owed.tags_within(spans));
                let bridged = entry.fenced.at(spans);
                if bridged != intra::ProxyTag::default() {
                    *fenced = fenced.union(bridged);
                    *fencers = fencers.or(lane_mask(lane));
                }
            }
        }
        let mut owed_all = intra::ProxyTags::default();
        let mut prefenced: Option<(intra::ProxyTag, WarpMask)> = None;
        for (owed, fenced, fencers) in by_deposit.into_values() {
            if fencers.is_empty() {
                owed_all.merge(&owed);
            } else {
                let (tag, lanes) = prefenced.get_or_insert_default();
                *tag = tag.union(owed.at(spans)).union(fenced);
                *lanes = lanes.or(fencers);
            }
        }
        (owed_all, prefenced.filter(|(tag, _)| *tag != intra::ProxyTag::default()))
    }

    fn lane_pending(&self, warp: usize, mask: WarpMask, spans: &SpanSet) -> Vec<(intra::Pending, SpanSet)> {
        let stripe = self.lane_tags.stripe(&warp);
        let Some(lanes) = stripe.get(&warp) else { return Vec::new() };
        let mut out = intra::ProxyTags::default();
        for lane in mask {
            for entry in lanes.get(&(lane as u8)).into_iter().flat_map(|set| set.overlapping_entries(spans)) {
                out.merge(&entry.owed.within(spans));
            }
        }
        out.pending_at(spans)
    }

    /// The caller holds the instance lock, as the give that deferred them did.
    /// Returns the deferred Launcher takes no deposit holds back any more (for `resume_takes`, with no instance locked).
    pub(super) fn land_deposits(&self, id: u64, instance: &intra::Instance, tags: &intra::ProxyTags) -> Result<Vec<DeferredTake>, CheckFailure> {
        let _cost = prof::scope(prof::Term::Occurrence);
        if self.deferred_count.load(std::sync::atomic::Ordering::Relaxed) == 0 {
            return Ok(Vec::new());
        }
        // A ready return reaches the Launcher before it leaves the deferred list, under its lock.
        let mut deferred = timed(&self.deferred_deposits, &GLOBAL_LOCK_WAIT_US);
        let Some(list) = deferred.get_mut(&id) else { return Ok(Vec::new()) };
        let (ready, waiting): (Vec<_>, Vec<_>) =
            std::mem::take(list).into_iter().partition(|d| d.after.iter().all(|p| !instance.is_unsettled(*p)));
        *list = waiting;
        let emptied = list.is_empty();
        let mut result = Ok(());
        for deposit in &ready {
            let lanes = guard(&deposit.givers).iter().copied().collect::<Vec<_>>();
            for piece in &deposit.pieces {
                let within = tags.within(&piece.spans);
                self.tag_deposit(&deposit.givers, &within);
                if !within.is_empty() {
                    for &(warp, lane) in &lanes {
                        let mut stripe = self.lane_tags.stripe(&warp);
                        let owed = stripe.entry(warp).or_default().entry(lane).or_default();
                        let ptr = Arc::as_ptr(&deposit.givers) as usize;
                        match owed.slot_of(ptr) {
                            Some(slot) => owed.update(slot, |entry| entry.owed.merge(&within)),
                            None => {
                                owed.push(LaneOwed { deposit: ptr, owed: within.clone(), fenced: Default::default(), tcgen: SpanSet::default() });
                            }
                        }
                    }
                }
            }
            for piece in &deposit.pieces {
                if let Err(error) = self.inter.launcher_give(id, piece.kind, &piece.spans, &deposit.givers, &piece.label) {
                    result = Err(self.diagnostics.error(format!("{error} in {}", instance.label)));
                }
            }
        }
        if emptied {
            deferred.remove(&id);
        }
        self.deferred_count.fetch_sub(ready.len(), std::sync::atomic::Ordering::Relaxed);
        let mut resumed = Vec::new();
        if !ready.is_empty() && self.deferred_takes_count.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            let count = self.deferred_count.load(std::sync::atomic::Ordering::Relaxed);
            let mut takes = timed(&self.deferred_takes, &GLOBAL_LOCK_WAIT_US);
            let (free, still): (Vec<_>, Vec<_>) =
                std::mem::take(&mut *takes).into_iter().partition(|take| !Self::awaits_in(&deferred, count, &take.piece.spans, Some(take.pending)));
            *takes = still;
            self.deferred_takes_count.fetch_sub(free.len(), std::sync::atomic::Ordering::Relaxed);
            resumed = free;
        }
        drop(deferred);
        result.map(|()| resumed)
    }

    /// The parts of `pieces` the give released, one per share: a piece's bytes are its k-th naming of them (in piece
    /// order), released when layer k of `layers` holds them.
    fn by_naming(pieces: &[Piece], layers: &[SpanSet]) -> Vec<Piece> {
        let mut seen: Vec<SpanSet> = Vec::new();
        let mut out = Vec::new();
        for piece in pieces {
            let mut rest = piece.spans.clone();
            let mut k = 0;
            while !rest.is_empty() {
                if k == seen.len() {
                    seen.push(SpanSet::default());
                }
                let first = rest.difference(&seen[k]);
                seen[k] = seen[k].union(&first);
                let released = first.intersection(layers.get(k).unwrap_or(&SpanSet::default()));
                if !released.is_empty() {
                    out.push(Piece { spans: released, ..piece.clone() });
                }
                rest = rest.difference(&first);
                k += 1;
            }
        }
        out
    }

    /// A deferred deposit of `spans` that waits for no take `after` (a take's own later returns wait for it).
    fn awaits_in(deposits: &HashMap<u64, Vec<DeferredDeposit>>, count: usize, spans: &SpanSet, after: Option<u64>) -> bool {
        count > 0
            && deposits
                .values()
                .flatten()
                .any(|d| after.is_none_or(|take| !d.after.contains(&take)) && d.pieces.iter().any(|p| p.spans.overlaps_set(spans)))
    }

    fn awaits_deposit(&self, spans: &SpanSet) -> bool {
        self.deferred_count.load(std::sync::atomic::Ordering::Relaxed) > 0
            && timed(&self.deferred_deposits, &GLOBAL_LOCK_WAIT_US)
                .values()
                .flatten()
                .any(|d| d.pieces.iter().any(|p| p.spans.overlaps_set(spans)))
    }

    /// A later participant of a Launcher take in the ledger: supplied as the first one was (L1 for W). The returns it
    /// absorbed.
    #[allow(clippy::too_many_arguments)]
    fn join_ledger(&self, entry: u64, key: EventKey, warp: usize, mask: WarpMask, event: &[(usize, u8)], pieces: &[Piece], label: &str) -> Result<Vec<(SpanSet, Givers)>, CheckFailure> {
        let mut absorbed = Vec::new();
        // What the first participant got: from the root (a shared kind: any participant may have it too), or
        // returns (`take_sources`) of which this one is a returning thread (its own, now a voucher). Bytes
        // supplied so are not walked in the ledger again.
        let first_supplied = |takers: &[(usize, u8)], spans: &SpanSet| {
            let mut covered = self.root_supplied.stripe(&(entry, key)).get(&(entry, key)).cloned().unwrap_or_default();
            if covered.covers_set(spans) {
                return true;
            }
            let sources = self.take_sources.stripe(&(entry, key));
            for (bytes, givers) in sources.get(&(entry, key)).into_iter().flatten() {
                if bytes.overlaps_set(spans) && takers.iter().all(|t| guard(givers).contains(t)) {
                    covered = covered.union(bytes);
                }
            }
            covered.covers_set(spans)
        };
        for piece in pieces.iter().filter(|piece| piece.kind != crate::PermKind::Write) {
            let takers = piece.lanes.and(mask).into_iter().map(|lane| (warp, lane as u8)).collect::<Vec<_>>();
            if first_supplied(&takers, &piece.spans) {
                absorbed.extend(self.inter.launcher_absorb(&takers, piece.kind, &piece.spans, &piece.label));
                continue;
            }
            let returns = self
                .inter
                .launcher_join(&takers, event, piece.kind, &piece.spans, &piece.label)
                .map_err(|error| self.diagnostics.error(format!("{error} in {}", label)))?;
            absorbed.extend(returns);
        }
        // W: the returns the first participant took, each with the bytes it returned: a later participant must
        // be a returning thread of every return of each of its bytes (L1).
        let sources = self.take_sources.stripe(&(entry, key));
        let supplied = sources.get(&(entry, key)).into_iter().flatten().collect::<Vec<_>>();
        for piece in pieces.iter().filter(|piece| piece.kind == crate::PermKind::Write) {
            let returners = supplied.iter().filter(|(bytes, _)| piece.spans.overlaps_set(bytes)).map(|(_, givers)| givers).collect::<Vec<_>>();
            if returners.is_empty() {
                continue;
            }
            if let Some(lane) = piece.lanes.and(mask).into_iter().find(|lane| !returners.iter().all(|givers| guard(givers).contains(&(warp, *lane as u8)))) {
                return Err(self.diagnostics.error(format!(
                    "Launcher take in {} by warp {warp} lane {lane} reuses bytes other threads returned to the Launcher; declare the synchronization between them as a link",
                    label
                )));
            }
        }
        drop(sources);
        Ok(absorbed)
    }

    /// The deferred Launcher takes `land_deposits` handed over: their ledger take, then their holds settle, which may
    /// land the deposits of their own returns in turn. Called with no instance locked.
    pub(super) fn resume_takes(&self, ready: Vec<DeferredTake>) -> Result<(), CheckFailure> {
        let mut ready = std::collections::VecDeque::from(ready);
        let mut settled = Vec::new();
        while let Some(mut take) = ready.pop_front() {
            let instance = lock(&take.entry.instance);
            let lanes = take.piece.lanes;
            let takers = lanes.into_iter().map(|lane| (take.warp, lane as u8)).collect::<Vec<_>>();
            let piece = &take.piece;
            let grant = self
                .inter
                .launcher_take(take.entry.id, &takers, piece.kind, &piece.spans, &piece.label, piece.copy, &take.committed)
                .map_err(|error| self.diagnostics.error(format!("{} in {}", self.name_tiles(error), instance.label)))?;
            Counters::add(
                if grant.from_root { &self.counters().launcher_root_takes } else { &self.counters().launcher_same_thread_takes },
                1,
            );
            // A fresh root share supersedes what the lanes returned (`launcher_take`'s immediate path).
            let inherit = !grant.from_root || grant.repeated;
            let Inherited { proxy, prefenced, pipe, tcgen_owed, observed } =
                if inherit { std::mem::take(&mut take.inherited) } else { Inherited::default() };
            let mut instance = instance;
            instance.settle_epoch(take.pending, grant.epoch);
            instance
                .settle_inherited(take.pending, take.warp, &pipe, prefenced, tcgen_owed, observed)
                .map_err(|fault| self.fault(fault))?;
            instance.settle_take(take.pending, &proxy).map_err(|fault| self.fault(fault))?;
            instance.retook(take.key, take.warp, lanes, &grant.absorbed).map_err(|fault| self.fault(fault))?;
            instance.carry(take.key, &self.accessed_before(&[&grant.absorbed[..], &grant.deposits[..]].concat()));
            self.take_sources.stripe(&(take.entry.id, take.key)).entry((take.entry.id, take.key)).or_default().extend(grant.deposits);
            if grant.root_settled {
                let mut root = self.root_supplied.stripe(&(take.entry.id, take.key));
                let bytes = root.entry((take.entry.id, take.key)).or_default();
                *bytes = bytes.union(&piece.spans);
            }
            for (warp, mask, pieces, event) in &take.joiners {
                let absorbed = self.join_ledger(take.entry.id, take.key, *warp, *mask, event, pieces, &instance.label)?;
                instance.retook(take.key, *warp, *mask, &absorbed).map_err(|fault| self.fault(fault))?;
                instance.carry(take.key, &self.accessed_before(&absorbed));
            }
            ready.extend(self.land_deposits(take.entry.id, &instance, &proxy)?);
            settled.push(take.entry.id);
        }
        self.retry_blocked(settled)
    }

    /// At the end of the run: a deferred Launcher take whose deposit never landed.
    pub(super) fn unresumed_take(&self) -> Option<String> {
        timed(&self.deferred_takes, &GLOBAL_LOCK_WAIT_US).first().map(|take| {
            format!(
                "Launcher take of {} in {}: its bytes were returned before their take from a link settled, and that take never settled",
                take.piece.label,
                lock(&take.entry.instance).label
            )
        })
    }
}
