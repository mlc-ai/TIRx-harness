use super::*;

impl Instance {
    pub(crate) fn unsettled_overlapping(&self, spans: &SpanSet) -> Vec<u64> {
        self.unsettled.iter().filter(|(_, taken)| taken.overlaps_set(spans)).map(|(id, _)| *id).collect()
    }

    pub(crate) fn is_unsettled(&self, pending: u64) -> bool {
        self.unsettled.contains_key(&pending)
    }

    pub(crate) fn unsettled_ids(&self) -> Vec<u64> {
        self.unsettled.keys().copied().collect()
    }

    pub(super) fn unsettled_overlaps(&self, spans: &SpanSet) -> bool {
        self.unsettled.values().any(|taken| taken.overlaps_set(spans))
    }

    /// The ledger epoch a pending take's shares came from, known when it settles.
    pub(crate) fn settle_epoch(&mut self, pending: u64, epoch: u32) {
        for id in self.unsettled_holds.remove(&pending).unwrap_or_default() {
            for slot in self.holds.with_ids(&[id]) {
                self.holds.get_mut(slot).epoch = epoch;
            }
        }
    }

    pub(crate) fn settle_take(&mut self, pending: u64, tags: &ProxyTags) -> Result<(), Fault> {
        let _cost = prof::scope(prof::Term::IntraSync);
        self.pending_handoffs.remove(&pending);
        self.pending_takers.remove(&pending);
        if self.unsettled_races.iter().any(|(id, ..)| *id == pending) {
            let (now, later): (Vec<_>, Vec<_>) = std::mem::take(&mut self.unsettled_races).into_iter().partition(|(id, ..)| *id == pending);
            self.unsettled_races = later;
            for (_, ids, bytes, message) in now {
                if self.holds.overlapping_set(&bytes).into_iter().any(|slot| ids.contains(&self.holds.get(slot).id)) {
                    return Err(Fault::Error(message));
                }
            }
        }
        let Some(spans) = self.unsettled.remove(&pending) else { return Ok(()) };
        let label = self.label.clone();
        // As the immediate take does (`take`, the hold's `pipe`), the handoff's work still in flight is carried in
        // now. Not supported: an access to that Tensor Memory before the handoff settled (its order with the work
        // would need the access's view at the time).
        let carried = tags.pending_at(&spans);
        let touched = |bytes: &SpanSet| carried.iter().any(|(_, work)| work.overlaps_set(bytes));
        if self.unsettled_accesses.iter().any(|(id, bytes, ..)| *id == pending && touched(bytes)) {
            return Err(Fault::Incomplete(format!(
                "a take in {label} settled after its first accesses, and its handoff carries TCGEN work on Tensor Memory still in flight: \
                 pipeline order across an unsettled take is not supported yet"
            )));
        }
        let mut failure = None;
        self.unsettled_accesses.retain(|(id, bytes, proxy, class, what, unbridged, known)| {
            if *id != pending {
                return true;
            }
            let tag = tags.at(bytes);
            // The giving threads' fences the issuer knew of at the access (B-later-fence).
            let paid = || {
                known.as_ref().is_some_and(|known| {
                    by_storage(bytes).iter().all(|part| debts_paid(&tags.3, part, known, part.storage().expect("bytes")))
                })
            };
            if *unbridged && tag.needs_fence(*proxy, *class) && failure.is_none() && !paid() {
                failure = Some(format!(
                    "{what} in {label}: cross-proxy handoff without a proxy fence after the take"
                ));
            }
            false
        });
        let mut takers = None;
        for part in by_storage(&spans) {
            let (ids, _) = self.shadow.split(&part, false);
            let classes = self.shadow.classes.get_mut(&part.storage().expect("bytes")).expect("split made it");
            for id in ids {
                let Some((seeded, set)) = classes.class(id).cell.pending_seed else { continue };
                if seeded != pending {
                    continue;
                }
                takers = Some(set);
                let class = classes.remove(id);
                let mut regions = vec![(class.spans, ProxyTag::default())];
                for (tag, tagged) in &tags.0 {
                    regions = regions
                        .into_iter()
                        .flat_map(|(bytes, has)| [(bytes.intersection(tagged), has.union(*tag)), (bytes.difference(tagged), has)])
                        .filter(|(bytes, _)| !bytes.is_empty())
                        .collect();
                }
                for (bytes, tag) in regions {
                    let mut cell = class.cell.clone();
                    cell.pending_seed = None;
                    if tag != ProxyTag::default() {
                        cell.seed = self.seeds.get_mut().with(cell.seed, set, tag);
                    }
                    // The observations the immediate take gets from the handoff (W-tcgen exemptions).
                    if let Some((acquired, NO_OBSERVED)) = cell.tcgen_seed {
                        let observed = tags.observed_at(&bytes);
                        if !observed.is_empty() {
                            self.observed.push(observed);
                            cell.tcgen_seed = Some((acquired, (self.observed.len() - 1) as u32));
                        }
                    }
                    classes.insert(Class::new(bytes, cell));
                }
            }
        }
        if let Some(set) = takers {
            let debts = tags.tags_within(&spans).3;
            if !debts.is_empty() {
                self.debts.entry(set).or_default().extend(debts);
            }
            let takers = self.seed_sets[set].clone();
            for (work, bytes) in &carried {
                self.inject_pending(work, bytes, &takers);
            }
        }
        failure.map_or(Ok(()), |f| Err(Fault::Error(f)))
    }

    /// A deferred Launcher take settles what its lanes returned with the bytes, as the immediate take does (`take`, a
    /// hold's `pipe`, `prefenced` and `tcgen_owed`): their work in flight, their fences, their tcgen05 work owed.
    /// Accesses before it settled answer to the tcgen05 debt only by a warning (W-tcgen) and are not revisited; work
    /// in flight or fences on bytes accessed before it settled would need the access's view at the time.
    pub(crate) fn settle_inherited(
        &mut self,
        pending: u64,
        warp: usize,
        pipe: &[(Pending, SpanSet)],
        prefenced: Option<(ProxyTag, WarpMask)>,
        tcgen_owed: Option<(SpanSet, WarpMask)>,
        observed: Vec<(Pending, SpanSet)>,
    ) -> Result<(), Fault> {
        let Some(set) = self.pending_takers.remove(&pending) else { return Ok(()) };
        if pipe.is_empty() && prefenced.is_none() && tcgen_owed.is_none() {
            return Ok(());
        }
        let spans = self.unsettled.get(&pending).cloned().unwrap_or_default();
        let soundness = pipe.iter().fold(SpanSet::default(), |all, (_, bytes)| all.union(bytes))
            .union(&if prefenced.is_some() { spans.clone() } else { SpanSet::default() });
        if self.unsettled_accesses.iter().any(|(id, bytes, ..)| *id == pending && bytes.overlaps_set(&soundness)) {
            return Err(Fault::Incomplete(format!(
                "a Launcher take in {} settled after its first accesses, and inherits fences or work in flight from the return \
                 it waited for: their order with those accesses is not supported yet",
                self.label
            )));
        }
        let stamps = self.seed_sets[set].clone();
        for (work, bytes) in pipe {
            self.inject_pending(work, bytes, &stamps);
        }
        if let Some((tag, lanes)) = prefenced {
            let fencers = self.lane_stamps(&stamps, warp, lanes);
            self.seed_sets.push(fencers);
            let index = self.seed_sets.len() - 1;
            self.add_preseed(&spans, (tag, index));
        }
        if let Some((bytes, lanes)) = tcgen_owed {
            let owing = self.lane_stamps(&stamps, warp, lanes);
            self.seed_sets.push(owing);
            let index = self.seed_sets.len() - 1;
            let observed = if observed.is_empty() {
                NO_OBSERVED
            } else {
                self.observed.push(observed);
                (self.observed.len() - 1) as u32
            };
            let bytes = bytes.intersection(&spans);
            self.shadow.visit(&bytes, |cell| cell.tcgen_seed = Some((index, observed)));
        }
        Ok(())
    }

    /// The threads that took part in take `key` so far.
    pub(crate) fn take_threads(&self, key: EventKey) -> Vec<(usize, u8)> {
        self.takes
            .get(&key)
            .map(|record| {
                record.1.iter().filter_map(|&p| match self.owners[p as usize] {
                    Owner::Lane(warp, lane) => Some((warp, lane)),
                    Owner::Actor(_) => None,
                }).collect()
            })
            .unwrap_or_default()
    }

    /// The take a link take that waited on `key`'s generation at `key`'s site takes part in: the earliest there none of
    /// these lanes took part in (I4: a lane's retake behind the same wait is a take of its own). Each lane's n-th take
    /// there is the n-th, whichever lane is delivered first.
    pub(crate) fn waited_take(&self, key: EventKey, warp: usize, mask: WarpMask) -> EventKey {
        let members = self.participants(warp, mask);
        (0..)
            .map(|nth| EventKey { nth, ..key })
            .find(|at| self.takes.get(at).is_none_or(|record| !members.iter().any(|p| record.1.contains(p))))
            .expect("a free take")
    }

    pub(crate) fn joins_take(&self, key: EventKey, warp: usize, mask: WarpMask) -> bool {
        let _cost = prof::scope(prof::Term::IntraTake);
        let members = self.participants(warp, mask);
        self.takes
            .get(&key)
            .is_some_and(|record| !members.iter().any(|p| record.1.contains(p)))
    }

    /// The take holds a share of `spans` for this naming already (a later participant's naming `copy` joins it; one
    /// past the take's namings is a share of its own, whichever participant is delivered first).
    pub(crate) fn take_covers_copy(&self, key: EventKey, copy: usize, spans: &SpanSet) -> bool {
        let _cost = prof::scope(prof::Term::IntraTake);
        self.take_copies.get(&key).and_then(|copies| copies.get(copy)).is_some_and(|held| spans.difference(held).is_empty())
    }

    /// Lanes of `warp` that joined take `key` retook from the Launcher bytes
    /// they had returned: what they owe for them reaches the take's bytes as
    /// it would a take of their own (`NewHold`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn join_inherit(
        &mut self,
        key: EventKey,
        warp: usize,
        joining: WarpMask,
        named: &SpanSet,
        owed: &ProxyTags,
        prefenced: Option<(ProxyTag, WarpMask)>,
        tcgen: Option<(SpanSet, WarpMask)>,
        observed: Vec<(Pending, SpanSet)>,
        pipe: Vec<(Pending, SpanSet)>,
    ) {
        let Some(record) = self.takes.get(&key) else { return };
        let (ids, shared, taken) = (record.0.clone(), record.2, record.4.clone());
        let lanes_of = |this: &Self, lanes: WarpMask| this.lane_stamps(&this.seed_sets[shared], warp, lanes);
        let takers = lanes_of(self, joining);
        for (pending, bytes) in &pipe {
            let bytes = bytes.intersection(&taken);
            if !bytes.is_empty() {
                self.inject_pending(pending, &bytes, &takers);
            }
        }
        let mut seeded = SpanSet::default();
        for (tag, bytes) in &owed.0 {
            let bytes = bytes.intersection(&taken);
            if bytes.is_empty() {
                continue;
            }
            let seeds = self.seeds.get_mut();
            self.shadow.visit(&bytes, |cell| cell.seed = seeds.with(cell.seed, shared, *tag));
            seeded = seeded.union(&bytes);
        }
        if let Some((tag, lanes)) = prefenced {
            let bytes = named.intersection(&taken);
            let fencers = lanes_of(self, lanes);
            // Bytes another lane group already bridged: one requirement with both groups' fencers, as `lane_tag`
            // merges the lanes of one warp (an access after any fencer's take needs nothing more).
            let mut prior = Vec::new();
            self.shadow.visit(&bytes, |cell| {
                if let Some(seed) = cell.preseed {
                    if !prior.contains(&seed) {
                        prior.push(seed);
                    }
                }
            });
            let mut merged = Vec::new();
            for seed in prior.into_iter().map(Some).chain(std::iter::once(None)) {
                let mut stamps = fencers.clone();
                let mut union = tag;
                if let Some((prior_tag, prior_set)) = seed {
                    stamps.extend(self.seed_sets[prior_set].iter().copied());
                    union = union.union(prior_tag);
                }
                self.seed_sets.push(stamps);
                merged.push((seed.map(|(_, set)| set), (union, self.seed_sets.len() - 1)));
            }
            self.shadow.visit(&bytes, |cell| {
                let from = cell.preseed.map(|(_, set)| set);
                if let Some((_, to)) = merged.iter().find(|(key, _)| *key == from) {
                    cell.preseed = Some(*to);
                }
            });
            seeded = seeded.union(&bytes);
        }
        if let Some((bytes, lanes)) = tcgen {
            let bytes = bytes.intersection(&taken);
            if !bytes.is_empty() {
                let owing = lanes_of(self, lanes);
                let mut prior = Vec::new();
                self.shadow.visit(&bytes, |cell| {
                    if let Some(seed) = cell.tcgen_seed {
                        if !prior.contains(&seed) {
                            prior.push(seed);
                        }
                    }
                });
                let mut merged = Vec::new();
                for set in prior.into_iter().map(Some).chain(std::iter::once(None)) {
                    let (stamps, lists) = match set {
                        Some((set, observed_index)) => {
                            let mut stamps = self.seed_sets[set].clone();
                            stamps.extend(owing.iter().copied());
                            (stamps, (observed_index != NO_OBSERVED).then(|| self.observed[observed_index as usize].clone()))
                        }
                        None => (owing.clone(), Some(Vec::new())),
                    };
                    self.seed_sets.push(stamps);
                    let new_set = self.seed_sets.len() - 1;
                    let new_observed = match lists {
                        Some(mut list) if !observed.is_empty() => {
                            list.extend(observed.iter().cloned());
                            self.observed.push(list);
                            (self.observed.len() - 1) as u32
                        }
                        _ => NO_OBSERVED,
                    };
                    merged.push((set, (new_set, new_observed)));
                }
                self.shadow.visit(&bytes, |cell| {
                    let key = cell.tcgen_seed;
                    if let Some((_, seed)) = merged.iter().find(|(from, _)| *from == key) {
                        cell.tcgen_seed = Some(*seed);
                    }
                });
                seeded = seeded.union(&bytes);
            }
        }
        if !seeded.is_empty() {
            self.seeded_index.insert(self.seeded_count, &seeded);
            self.seeded_count += 1;
            for slot in self.holds.with_ids(&ids) {
                let hold = self.holds.get_mut(slot);
                if hold.spans.overlaps_set(&seeded) {
                    hold.seeded = true;
                }
            }
        }
    }

    /// A take's acquire is its wait, the participant's last join.
    fn take_stamps(&mut self, warp: usize, mask: WarpMask) -> (Vec<Participant>, Vec<Stamp>, Vec<Stamp>) {
        let members = self.participants(warp, mask);
        let acquires = members
            .iter()
            .map(|&p| Stamp { p, e: self.clocks[p as usize].own, s: self.states[p as usize].last_join_seq, op: None, operand: NO_OPERAND })
            .collect();
        let stamps = members.iter().map(|&p| self.stamp(p, None)).collect();
        (members, acquires, stamps)
    }

    fn lane_stamps(&self, stamps: &[Stamp], warp: usize, lanes: WarpMask) -> Vec<Stamp> {
        stamps.iter().filter(|s| self.owners[s.p as usize].is_lane_of(warp, lanes)).copied().collect()
    }

    /// C4: a W take collects the shares the instance holds itself, so its lanes are ordered after the take of each:
    /// `takers`, of `label`, after the take at `stamps` of `held`.
    fn collects(&self, takers: &[Participant], label: &str, stamps: &[Stamp], held: &str) -> Result<(), Fault> {
        match takers.iter().find(|&&p| !self.take_ordered(stamps, p)) {
            None => Ok(()),
            Some(&p) => Err(Fault::Error(format!(
                "take of {label} by {} in {} is not ordered after the instance's take of {held} by {}: a W take needs every share, those the instance holds too (C4)",
                self.name(p),
                self.label,
                stamps.first().map_or_else(String::new, |t| self.name(t.p))
            ))),
        }
    }

    /// As `collects`, for the returns the collected takes took back.
    fn collects_retakes(&self, takers: &[Participant], label: &str, retakes: &[Retake], spans: &SpanSet) -> Result<(), Fault> {
        for (stamps, bytes, givers) in retakes.iter().filter(|(_, bytes, _)| bytes.overlaps_set(spans)) {
            let others = takers.iter().filter(|&&p| !self.returned(givers, p)).copied().collect::<Vec<_>>();
            self.collects(&others, label, stamps, &bytes.to_string())?;
        }
        Ok(())
    }

    pub(crate) fn join_take(&mut self, key: EventKey, warp: usize, mask: WarpMask, named: &[(SpanSet, WarpMask)]) -> Result<(), Fault> {
        let _cost = prof::scope(prof::Term::IntraTake);
        let (members, acquires, stamps) = self.take_stamps(warp, mask);
        if let Some(record) = self.takes.get(&key) {
            for slot in self.holds.with_ids(&record.0) {
                let hold = self.holds.get(slot);
                for collected in &hold.absorbed {
                    self.collects(&members, &hold.label, collected.take.as_deref().unwrap_or_default(), &collected.label)?;
                }
                if hold.kind == PermKind::Write {
                    self.collects_retakes(&members, &hold.label, &hold.retakes, &hold.spans)?;
                }
            }
        }
        let Some(record) = self.takes.get_mut(&key) else { return Ok(()) };
        record.1.extend(&members);
        self.seed_sets[record.2].extend(&stamps);
        self.seed_sets[record.3].extend(&acquires);
        let owners = &self.owners;
        for slot in self.holds.with_ids(&record.0) {
            let hold = self.holds.get_mut(slot);
            let restricted = hold.restricted;
            let spans = &hold.spans;
            // A root hold keeps each lane's earliest stamp: lanes already there gain nothing.
            if hold.take.is_none() && hold.root_has(warp, mask) {
                continue;
            }
            // The lanes whose named pieces overlap the hold, once per hold.
            let naming = if restricted {
                named.iter().filter(|(piece, _)| piece.overlaps_set(spans)).fold(WarpMask::NONE, |all, (_, lanes)| all.or(*lanes))
            } else {
                WarpMask::ALL
            };
            if naming.is_empty() {
                continue;
            }
            let joining = stamps.iter().filter(|s| owners[s.p as usize].is_lane_of(warp, naming));
            if let Some(takes) = hold.take.as_mut() {
                takes.extend(joining);
            } else if let Some(root) = hold.root.as_mut() {
                add_earliest(root, &joining.copied().collect::<Vec<_>>());
                hold.note_root_lanes(warp, naming.and(mask));
            }
        }
        Ok(())
    }

    pub(crate) fn take(&mut self, key: EventKey, warp: usize, mask: WarpMask, holds: Vec<NewHold>, joined: bool) -> Result<(), Fault> {
        let _cost = prof::scope(prof::Term::IntraTake);
        self.tally[2] += 1;
        let (members, acquires, stamps) = self.take_stamps(warp, mask);
        // Joiners seed their pieces with the take's sets: every lane of the take is a taker of every piece it seeds.
        let (shared, acquired) = match self.takes.get(&key).filter(|_| joined) {
            Some(record) => (record.2, record.3),
            None => {
                let shared = self.seed_sets.len();
                self.seed_sets.push(stamps.clone());
                let acquired = self.seed_sets.len();
                self.seed_sets.push(acquires);
                (shared, acquired)
            }
        };
        let mut indices = Vec::new();
        let taken = holds.iter().fold(SpanSet::default(), |all, h| all.union(&h.spans));
        let copies = self.take_copies.entry(key).or_default();
        if !joined {
            copies.clear();
        }
        for hold in &holds {
            if copies.len() <= hold.copy {
                copies.resize(hold.copy + 1, SpanSet::default());
            }
            copies[hold.copy] = copies[hold.copy].union(&hold.spans);
        }
        for hold in holds {
            if hold.repeated && self.join_root_share(&hold, &stamps, warp, key, &mut indices) {
                continue;
            }
            if let Some(pending) = hold.pending {
                self.pending_takers.insert(pending, shared);
                let spans = self.unsettled.entry(pending).or_default();
                *spans = spans.union(&hold.spans);
                self.unsettled_holds.entry(pending).or_default().push(self.next_hold + 1);
            }
            for (pending, bytes) in &hold.pipe {
                self.inject_pending(pending, bytes, &stamps);
            }
            let prefenced = hold.prefenced.map(|(tag, lanes)| {
                let fencers = self.lane_stamps(&stamps, warp, lanes);
                self.seed_sets.push(fencers);
                (tag, self.seed_sets.len() - 1)
            });
            let tagged = !hold.proxy.0.is_empty();
            let owed = hold.tcgen_owed.as_ref().map(|(bytes, lanes)| {
                let owing = self.lane_stamps(&stamps, warp, *lanes);
                self.seed_sets.push(owing);
                (bytes.intersection(&hold.spans), self.seed_sets.len() - 1)
            });
            let observed = if (hold.tcgen || owed.is_some()) && !hold.observed.is_empty() {
                self.observed.push(hold.observed.clone());
                (self.observed.len() - 1) as u32
            } else {
                NO_OBSERVED
            };
            let tcgen = hold.tcgen || owed.is_some();
            let seeded = tagged || tcgen || hold.pending.is_some() || prefenced.is_some();
            if seeded {
                self.seeded_index.insert(self.seeded_count, &hold.spans);
                self.seeded_count += 1;
                // Entries of different tags may name the same bytes (two gives of read shares, two returns a
                // retake inherits): a byte owes every requirement naming it. This take's seeds add up; another
                // take's stay beside them.
                if !hold.proxy.3.is_empty() {
                    let debts = hold.proxy.tags_within(&hold.spans).3;
                    self.debts.entry(shared).or_default().extend(debts);
                }
                for (tag, bytes) in &hold.proxy.0 {
                    let bytes = bytes.intersection(&hold.spans);
                    if !bytes.is_empty() {
                        let seeds = self.seeds.get_mut();
                        self.shadow.visit(&bytes, |cell| cell.seed = seeds.with(cell.seed, shared, *tag));
                    }
                }
                {
                    if let Some(preseed) = prefenced {
                        self.add_preseed(&hold.spans, preseed);
                    }
                    self.shadow.visit(&hold.spans, |cell| {
                        if let Some(pending) = hold.pending {
                            cell.pending_seed = Some((pending, shared));
                        }
                        if hold.tcgen {
                            cell.tcgen_seed = Some((acquired, observed));
                        }
                    });
                    if let Some((bytes, set)) = &owed {
                        self.shadow.visit(bytes, |cell| cell.tcgen_seed = Some((*set, observed)));
                    }
                }
            }
            // C4: a W take through a handoff collects the shares this instance holds of its bytes (the ledger counts
            // them, `inter`): their holds end here, and what answered to them answers to this one.
            let (mut absorbed, mut joins, mut reads, mut retakes) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let collecting = hold.kind == PermKind::Write && !hold.from_root;
            if collecting || !self.unsettled_holds.is_empty() {
                for slot in self.holds.overlapping_set(&hold.spans) {
                    let old = self.holds.get(slot);
                    if old.giving.is_some() || old.take_key == Some(key) {
                        continue;
                    }
                    // A W take still to settle counts the shares the instance holds then, this one's too.
                    if collecting || (old.kind == PermKind::Write && self.unsettled_holds.values().any(|ids| ids.contains(&old.id))) {
                        let stamps = old.take.as_deref().or(old.root.as_deref()).unwrap_or_default();
                        self.collects(&members, &hold.label, stamps, &old.label)?;
                        self.collects_retakes(&members, &hold.label, &old.retakes, &hold.spans)?;
                    }
                    if !collecting {
                        continue;
                    }
                    absorbed.push(Absorbed {
                        id: old.id,
                        take: old.take.clone().or_else(|| old.root.clone()),
                        label: old.label.clone(),
                        kind: old.kind,
                        take_key: old.take_key,
                        epoch: old.epoch,
                    });
                    absorbed.extend(old.absorbed.iter().cloned());
                    if let (Some(stamps), Some(k)) = (old.take.clone().or_else(|| old.root.clone()), old.take_key) {
                        joins.push((stamps, k));
                    }
                    joins.extend(old.joins.iter().cloned());
                    retakes.extend(old.retakes.iter().cloned());
                    reads.extend(old.reads.iter().cloned());
                    let rest = old.spans.difference(&hold.spans);
                    self.holds.set_spans(slot, rest);
                }
            }
            self.next_hold += 1;
            indices.push(self.next_hold);
            self.holds.push(Hold {
                id: self.next_hold,
                kind: hold.kind,
                spans: hold.spans,
                label: hold.label,
                take: (!hold.from_root).then(|| match hold.lanes {
                    Some(lanes) => self.lane_stamps(&stamps, warp, lanes),
                    None => stamps.clone(),
                }),
                root: hold.from_root.then(|| {
                    let mut root = match hold.lanes {
                        Some(lanes) => self.lane_stamps(&stamps, warp, lanes),
                        None => stamps.clone(),
                    };
                    root.sort_by_key(|t| (t.p, t.e, t.s));
                    root.dedup_by_key(|t| t.p);
                    root
                }),
                restricted: hold.lanes.is_some(),
                take_key: Some(key),
                epoch: hold.epoch,
                giving: None,
                reads,
                seeded,
                joins,
                tcgen_after: Vec::new(),
                root_lanes: if hold.from_root {
                    let lanes = hold.lanes.unwrap_or(WarpMask::ALL);
                    let present = stamps.iter().fold(WarpMask::NONE, |all, t| match self.owners[t.p as usize] {
                        Owner::Lane(_, lane) if lanes.contains(lane as usize) => all.or(WarpMask(1 << lane)),
                        _ => all,
                    });
                    vec![(warp, present)]
                } else {
                    Vec::new()
                },
                absorbed,
                retakes,
                carried: SpanSet::default(),
            });
        }
        self.await_tcgen_issue(&indices, &stamps);
        match self.takes.get_mut(&key) {
            Some(record) if joined => {
                record.0.extend(indices);
                record.4 = record.4.union(&taken);
            }
            _ => {
                self.takes.insert(key, (indices, members, shared, acquired, taken));
            }
        }
        Ok(())
    }

    /// The Launcher take `key` took `returns` back, which some of its `lanes` had made (C4): the share answers for them
    /// too, so whoever releases it made that return itself or is ordered after the take of a lane that did (C3). The
    /// take's other lanes are not, by taking part in it.
    pub(crate) fn retook(&mut self, key: EventKey, warp: usize, lanes: WarpMask, returns: &[(SpanSet, Givers)]) -> Result<(), Fault> {
        for (bytes, givers) in returns {
            let Some((ids, _, shared, ..)) = self.takes.get(&key) else { return Ok(()) };
            let slots = self.holds.with_ids(ids);
            let mut stamps = self.lane_stamps(&self.seed_sets[*shared], warp, lanes);
            stamps.retain(|t| self.returned(givers, t.p));
            let early = |released: &SpanSet, g: Option<Participant>| {
                Fault::Error(format!(
                    "the give of {} in {} by {} does not happen after its take by {}, which took a return of its own back (C3)",
                    released.intersection(bytes),
                    self.label,
                    g.map_or_else(String::new, |g| self.name(g)),
                    self.name(stamps[0].p)
                ))
            };
            // The take's shares link gives released already, judged as the release does (`check_release`).
            let retake = (stamps.clone(), None, true, Some(Arc::clone(givers)));
            for (released, giving) in ids.iter().filter_map(|id| self.link_gives.get(id)).flatten() {
                if released.overlaps_set(bytes) && !giving.iter().any(|g| self.follows_take(g, &retake)) {
                    return Err(early(released, giving.first().map(|g| g.me)));
                }
            }
            // The instance's returns delivered already and not before these lanes' take: not after it either.
            let after = |points: &[(Participant, u32)], t: &Stamp| points.iter().any(|&(g, own)| g == t.p || self.clocks[t.p as usize].get(g, t.p) >= own);
            for slot in bytes.hulls().flat_map(|span| self.launcher_returns.index.overlapping(&span)) {
                let Some((_, released, points)) = self.launcher_returns.slots[slot].as_ref() else { continue };
                if !released.overlaps_set(bytes) || stamps.iter().all(|t| after(points, t)) {
                    continue;
                }
                if let Some(&(g, _)) = points.iter().find(|&&(g, _)| !self.returned(givers, g)) {
                    return Err(early(released, Some(g)));
                }
            }
            for slot in slots {
                let hold = self.holds.get_mut(slot);
                if hold.spans.overlaps_set(bytes) {
                    hold.retakes.push((stamps.clone(), bytes.clone(), Arc::clone(givers)));
                }
            }
        }
        Ok(())
    }

    /// The Launcher take `key` retook `bytes`, which threads accessed before their return: as the take's own accesses,
    /// a target completion does not release them.
    pub(crate) fn carry(&mut self, key: EventKey, bytes: &SpanSet) {
        let Some(record) = self.takes.get(&key) else { return };
        for slot in self.holds.with_ids(&record.0) {
            let hold = self.holds.get_mut(slot);
            hold.carried = hold.carried.union(&bytes.intersection(&hold.spans));
        }
    }

    /// The taking lanes of the holds `ids` on Tensor Memory wait for their next tcgen05 issues (`note_tcgen_issue`).
    fn await_tcgen_issue(&mut self, ids: &[u64], stamps: &[Stamp]) {
        let tmem = self
            .holds
            .with_ids(ids)
            .into_iter()
            .filter(|&slot| self.holds.get(slot).spans.storage().is_some_and(|storage| storage.0 == PhysicalAccessSpace::Tmem))
            .map(|slot| self.holds.get(slot).id)
            .collect::<Vec<_>>();
        if tmem.is_empty() {
            return;
        }
        for t in stamps {
            let waiting = self.tcgen_waiting.entry(t.p).or_default();
            for &id in &tmem {
                if !waiting.contains(&id) {
                    waiting.push(id);
                }
            }
        }
    }

    /// Lane `issuer` issued work `epoch` of tcgen05 actor `a`: the first after the take of each hold it waits for.
    pub(super) fn note_tcgen_issue(&mut self, issuer: Participant, a: Participant, epoch: u32) {
        let Some(ids) = self.tcgen_waiting.get(&issuer) else { return };
        let ids = ids.clone();
        let mut live = Vec::new();
        for slot in self.holds.with_ids(&ids) {
            let hold = self.holds.get_mut(slot);
            if !hold.tcgen_after.iter().any(|(actor, _)| *actor == a) {
                hold.tcgen_after.push((a, epoch));
            }
            if !live.contains(&hold.id) {
                live.push(hold.id);
            }
        }
        // Released holds wait for nothing.
        self.tcgen_waiting.insert(issuer, live);
    }

    /// C1 in tcgen05 order: lane `p` observed tcgen05 work a taking lane issued after the take (a fence after the
    /// observation is W-tcgen's: checked, and warned of, where the work's own accesses are).
    pub(super) fn tcgen_after_take(&self, hold: &Hold, p: Participant) -> bool {
        let state = &self.states[p as usize];
        hold.tcgen_after.iter().any(|(a, e)| {
            state.tcgen.get(a).copied().unwrap_or(0).max(state.tcgen_pending.get(a).copied().unwrap_or(0)) >= *e
        })
    }

    /// The bytes of `spans` the instance holds a share of, of the shared `kind`.
    pub(crate) fn held(&self, kind: PermKind, spans: &SpanSet) -> SpanSet {
        if kind == PermKind::Write {
            return SpanSet::default();
        }
        let holds = self.holds.overlapping_set(spans).into_iter().map(|slot| self.holds.get(slot)).filter(|hold| hold.kind == kind);
        SpanSet::union_all(holds.map(|hold| hold.spans.intersection(spans)).collect::<Vec<_>>().iter())
    }

    /// C4: a take that minted nothing joins the instance's share of its bytes (one share however many of its threads
    /// take it), whether the root or returns supplied it: its release then answers for this take too (C3), and the
    /// joining lanes' own requirements (`NewHold::proxy`, `prefenced`) bind their accesses. False when the instance's
    /// holds do not cover it, or it carries pending or tcgen05 work (a hold of its own).
    fn join_root_share(&mut self, hold: &NewHold, stamps: &[Stamp], warp: usize, key: EventKey, indices: &mut Vec<u64>) -> bool {
        if hold.pending.is_some() || !hold.pipe.is_empty() || hold.tcgen_owed.is_some() || hold.tcgen {
            return false;
        }
        let slots = self
            .holds
            .overlapping_set(&hold.spans)
            .into_iter()
            .filter(|&slot| {
                let h = self.holds.get(slot);
                let gave = h.giving.as_ref().is_some_and(|(_, givers)| stamps.iter().any(|t| self.after_give(givers, t.p)));
                (h.root.is_some() || h.take.is_some()) && h.kind == hold.kind && !gave && h.spans.overlaps_set(&hold.spans)
            })
            .collect::<Vec<_>>();
        let covered = SpanSet::union_all(slots.iter().map(|&slot| &self.holds.get(slot).spans));
        if !covered.covers_set(&hold.spans) {
            return false;
        }
        let lanes_of = |lanes: Option<WarpMask>| match lanes {
            Some(lanes) => self.lane_stamps(stamps, warp, lanes),
            None => stamps.to_vec(),
        };
        let joining = lanes_of(hold.lanes);
        let fencers = hold.prefenced.map(|(tag, lanes)| (tag, self.lane_stamps(stamps, warp, lanes)));
        let lanes = |stamps: &[Stamp]| stamps.iter().map(|t| t.p).collect::<Vec<_>>();
        let joined = joining.iter().fold(WarpMask::NONE, |all, t| match self.owners[t.p as usize] {
            Owner::Lane(_, lane) => all.or(WarpMask(1 << lane)),
            Owner::Actor(_) => all,
        });
        let seeding = !hold.proxy.0.is_empty() || fencers.is_some();
        for slot in slots {
            let h = self.holds.get_mut(slot);
            if let Some(take) = h.take.as_mut() {
                take.extend(joining.iter().copied());
            } else {
                add_earliest(h.root.as_mut().expect("root hold"), &joining);
                h.note_root_lanes(warp, joined);
            }
            // The same lanes' later join is the stronger requirement on the release.
            match h.joins.iter_mut().find(|(group, _)| lanes(group) == lanes(&joining)) {
                Some(group) => *group = (joining.clone(), key),
                None => h.joins.push((joining.clone(), key)),
            }
            h.seeded |= seeding;
            indices.push(h.id);
        }
        if seeding {
            self.seeded_index.insert(self.seeded_count, &hold.spans);
            self.seeded_count += 1;
            let set = self.seed_sets.len();
            self.seed_sets.push(joining);
            for (tag, bytes) in &hold.proxy.0 {
                let bytes = bytes.intersection(&hold.spans);
                if !bytes.is_empty() {
                    let seeds = self.seeds.get_mut();
                    self.shadow.visit(&bytes, |cell| cell.seed = seeds.with(cell.seed, set, *tag));
                }
            }
            if let Some((tag, fencers)) = fencers {
                self.seed_sets.push(fencers);
                self.add_preseed(&hold.spans, (tag, self.seed_sets.len() - 1));
            }
        }
        true
    }

    /// A retake's requirement its fencing lanes bridged (`Cell::preseed`). Two retakes of the same returned bytes, each
    /// bridged by its own fencing lanes: the cell owes the join of both (the same return's bytes; after any fencing
    /// lane's take there is a fence on the path), whichever retake was delivered last.
    fn add_preseed(&mut self, spans: &SpanSet, (tag, set): (ProxyTag, usize)) {
        let seed_sets = &mut self.seed_sets;
        let mut joined: HashMap<usize, usize> = HashMap::default();
        self.shadow.visit(spans, |cell| {
            cell.preseed = Some(match cell.preseed {
                Some((old_tag, old)) if old != set => {
                    let union = *joined.entry(old).or_insert_with(|| {
                        let mut both = seed_sets[old].clone();
                        both.extend(seed_sets[set].iter().copied());
                        seed_sets.push(both);
                        seed_sets.len() - 1
                    });
                    (old_tag.union(tag), union)
                }
                _ => (tag, set),
            });
        });
    }

    /// Recorded as the issuing actor's next epoch: a later commit of the same
    /// lane covers it, as PTX's commit tracks every prior operation of the
    /// thread. It was issued before the take, so its issue point is the take
    /// of its lane (or of the first taker).
    fn inject_pending(&mut self, pending: &Pending, bytes: &SpanSet, takers: &[Stamp]) {
        let a = self.actor(pending.actor);
        let state = self.actor_states.get_mut(&a).expect("actor state");
        // Its number in the issuing thread's program order: a completion of the thread already delivered here
        // covers it if the thread issued it before.
        let epoch = pending.epoch;
        state.next = state.next.max(epoch);
        if epoch > state.completed {
            state.in_flight.insert(epoch);
        }
        self.clocks[a as usize].own = self.clocks[a as usize].own.max(epoch);
        let lane = |st: &&Stamp| matches!(self.owners[st.p as usize], Owner::Lane(w, l) if w == pending.actor.warp && l == pending.actor.lane);
        let Some(issue) = takers.iter().find(lane).or(takers.first()) else { return };
        let mut info = (*pending.info).clone();
        info.issuer = (issue.p, issue.e);
        self.pipelines.insert(a, epoch, pending.actor.warp, pending.actor.lane == WARP_ACTOR, info, pending.operand);
        let record = Record {
            stamp: Stamp { p: a, e: epoch, s: 0, op: pending.op, operand: pending.operand },
            class: pending.class,
            proxy: pending.proxy,
            strong: None,
            // Carried work answers to the holds of the take that carried it in, and to any later one.
            holds: u64::MAX,
        };
        if pending.unfenced {
            self.tcgen_unfenced.insert((a, epoch));
        }
        self.shadow.visit(bytes, |cell| {
            if record.class == AccessClass::Write {
                cell.write = Some(record);
                cell.reads.clear();
            } else {
                cell.reads.push(record);
            }
        });
    }
}

/// Adds `joining` to stamps kept sorted by lane, one per lane: a lane's earliest. A lane ordered after a later point of
/// a taking lane is ordered after its earlier ones (`take_ordered`), so the earliest is the whole requirement.
fn add_earliest(stamps: &mut Vec<Stamp>, joining: &[Stamp]) {
    for t in joining {
        match stamps.binary_search_by_key(&t.p, |s| s.p) {
            Ok(i) => {
                if (t.e, t.s) < (stamps[i].e, stamps[i].s) {
                    stamps[i] = *t;
                }
            }
            Err(i) => stamps.insert(i, *t),
        }
    }
}
