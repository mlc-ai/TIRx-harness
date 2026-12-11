use super::*;

impl Instance {
    /// The give event (marker, handoff, round) these lanes take part in, if another participant already gave: each
    /// participant returns what it names, whichever bytes the others named (design §3.2).
    pub(crate) fn launcher_give_joins(&self, key: EventKey, warp: usize, mask: WarpMask, _spans: &SpanSet) -> Option<usize> {
        let givers = self.participants(warp, mask);
        self.given.get(&key)?.iter().position(|record| !givers.iter().any(|g| record.givers.contains(g)))
    }

    /// Shares in a give that has not finalized: the ledger still counts them
    /// as held, but they are committed, so a new root take issues another
    /// share.
    /// The occurrence of each (the ledger counts it as held until that give is placed, `Inter::launcher_take`).
    /// The occurrences of the instance's root shares of `spans` in a give that the taking lanes (`warp`, `lanes`)
    /// all took part in: the take follows that give in each of their programs. A lane that has not given yet takes
    /// the share before its own give.
    pub(crate) fn giving_root_shares(&self, kind: PermKind, spans: &SpanSet, warp: usize, lanes: WarpMask) -> Vec<u64> {
        let takers = self.participants(warp, lanes);
        let after = |givers: &mut dyn Iterator<Item = Participant>| {
            let givers = givers.collect::<Vec<_>>();
            !takers.is_empty() && takers.iter().all(|t| givers.contains(t))
        };
        let mut ids = spans
            .hulls()
            .flat_map(|span| self.holds.overlapping(&span))
            .map(|i| self.holds.get(i))
            .filter(|h| h.take.is_none() && h.kind == kind && h.spans.overlaps_set(spans))
            .filter_map(|h| h.giving.as_ref().map(|(occurrence, givers)| (h.id, *occurrence, givers)))
            .filter(|(_, _, givers)| after(&mut givers.iter().map(|g| g.me)))
            .map(|(id, occurrence, _)| (id, occurrence))
            // Released here but not placed in the ledger yet: still committed to that give, whichever is delivered
            // first.
            .chain(
                self.committed
                    .iter()
                    .filter(|(_, _, root, k, bytes, givers)| {
                        *root && *k == kind && bytes.overlaps_set(spans) && after(&mut givers.iter().copied())
                    })
                    .map(|(occurrence, id, ..)| (*id, *occurrence)),
            )
            .collect::<Vec<_>>();
        ids.sort_unstable();
        ids.dedup_by_key(|(id, _)| *id);
        ids.into_iter().map(|(_, occurrence)| occurrence).collect()
    }

    /// C4: the ledger counts a share in a give as held by the instance until that give is placed; a W take does not
    /// collect it. (A hold of a take still to settle is not counted yet: its give follows the W take.)
    pub(crate) fn check_collected(&self, kind: PermKind, spans: &SpanSet, label: &str) -> Result<(), String> {
        let settled = |id: &u64| !self.unsettled_holds.values().any(|ids| ids.contains(id));
        let holds = || self.holds.overlapping_set(spans).into_iter().map(|slot| self.holds.get(slot));
        if kind == PermKind::Write
            && (self.committed.iter().any(|(_, id, _, _, bytes, _)| bytes.overlaps_set(spans) && settled(id))
                || holds().any(|hold| hold.giving.is_some() && settled(&hold.id)))
        {
            return Err(format!("take of {label} (W) from its link: the instance gave a share of its own of these bytes to another link; W needs every share"));
        }
        Ok(())
    }

    /// The ledger placed `occurrence`'s gives: its shares are pending there now, no longer counted as held.
    pub(crate) fn give_placed(&mut self, occurrence: u64) {
        self.committed.retain(|(o, ..)| *o != occurrence);
    }

    pub(crate) fn give_waits(&mut self, occurrence: u64) -> bool {
        let _cost = prof::scope(prof::Term::IntraGive);
        let Some(entries) = self.give_after.get_mut(&occurrence) else { return false };
        let unsettled = &self.unsettled;
        for (_, ids) in entries.iter_mut() {
            ids.retain(|id| unsettled.contains_key(id));
        }
        entries.retain(|(_, ids)| !ids.is_empty());
        if entries.is_empty() {
            self.give_after.remove(&occurrence);
            return false;
        }
        true
    }

    /// Part of a give into `from` releases separately into `to`: a bulk group's `.read` milestone releases its source
    /// reads before its writes.
    pub(crate) fn split_give(&mut self, from: u64, to: u64, spans: &SpanSet) {
        let _cost = prof::scope(prof::Term::IntraGive);
        for slot in self.holds.overlapping_set(spans) {
            let hold = self.holds.get_mut(slot);
            if let Some((occ, _)) = hold.giving.as_mut() {
                if *occ == from && spans.covers_set(&hold.spans) {
                    *occ = to;
                }
            }
        }
        if let Some(entries) = self.give_after.get(&from) {
            let moving = entries.iter().filter(|(given, _)| given.overlaps_set(spans)).cloned().collect::<Vec<_>>();
            if !moving.is_empty() {
                self.give_after.entry(to).or_default().extend(moving);
            }
        }
        if let Some(released) = self.released_givers.get(&from).cloned() {
            self.released_givers.entry(to).or_default().extend(released);
        }
        self.move_uncovered(from, to, spans, false);
    }

    /// A take of handoff `occurrence` waits for its release (`pending`).
    pub(crate) fn note_pending(&mut self, pending: u64, occurrence: u64) {
        self.pending_handoffs.insert(pending, (occurrence, Vec::new()));
    }

    pub(crate) fn retarget_pending(&mut self, from: u64, to: u64) {
        for (of, _) in self.pending_handoffs.values_mut() {
            if *of == from {
                *of = to;
            }
        }
    }

    pub(crate) fn retarget_give(&mut self, from: u64, to: u64, spans: &SpanSet) {
        let _cost = prof::scope(prof::Term::IntraGive);
        for slot in self.holds.overlapping_set(spans) {
            let hold = self.holds.get_mut(slot);
            if let Some((occ, _)) = hold.giving.as_mut() {
                if *occ == from {
                    *occ = to;
                }
            }
        }
        if let Some(entries) = self.give_after.get_mut(&from) {
            let (moving, staying): (Vec<_>, Vec<_>) = std::mem::take(entries).into_iter().partition(|(given, _)| given.overlaps_set(spans));
            *entries = staying;
            if entries.is_empty() {
                self.give_after.remove(&from);
            }
            if !moving.is_empty() {
                self.give_after.entry(to).or_default().extend(moving);
            }
        }
        for (occurrence, .., bytes, _) in &mut self.committed {
            if *occurrence == from && bytes.overlaps_set(spans) {
                *occurrence = to;
            }
        }
        if let Some(released) = self.released_givers.remove(&from) {
            self.released_givers.entry(to).or_default().extend(released);
        }
        self.move_uncovered(from, to, spans, false);
        let targets = self.moved.entry(from).or_default();
        if !targets.contains(&to) {
            targets.push(to);
        }
    }

    /// A share of any kind counts: a give returns the shares it holds, whatever
    /// kind it names; recovering W later needs them all.
    /// G1 of a link give is judged at its handoff's release (`finish_give`): a joint give's participants each name
    /// the instance's bytes, held by the takes each is ordered after, and which of those takes another participant
    /// sees delivered first decides nothing.
    /// Bytes these lanes took out of a give of other lanes, which they had not joined: that give owes them at its
    /// release, as bytes it named unheld.
    fn owe(&mut self, occurrence: u64, spans: &SpanSet) {
        if !spans.is_empty() {
            let owed = self.give_uncovered.entry(occurrence).or_default();
            *owed = owed.union(spans);
        }
    }

    /// `release` of what these lanes hold, also out of holds other lanes are giving (`gave`); those gives owe the
    /// bytes it takes.
    #[allow(clippy::type_complexity)]
    fn release_held(&mut self, spans: &SpanSet, givers: &[Participant]) -> (Vec<(SpanSet, Cell)>, Vec<(TakeGroup, SpanSet)>, SpanSet, Vec<ReleasedPart>) {
        self.release_matching(spans, givers, None)
    }

    /// `release_held` of the holds `ids` only.
    #[allow(clippy::type_complexity)]
    fn release_ids(&mut self, spans: &SpanSet, givers: &[Participant], ids: &[u64]) -> (Vec<(SpanSet, Cell)>, Vec<(TakeGroup, SpanSet)>, SpanSet, Vec<ReleasedPart>) {
        self.release_matching(spans, givers, Some(ids))
    }

    #[allow(clippy::type_complexity)]
    fn release_matching(&mut self, spans: &SpanSet, givers: &[Participant], ids: Option<&[u64]>) -> (Vec<(SpanSet, Cell)>, Vec<(TakeGroup, SpanSet)>, SpanSet, Vec<ReleasedPart>) {
        let chosen = |hold: &Hold| ids.is_none_or(|ids| ids.contains(&hold.id));
        let others = self
            .holds
            .overlapping_set(spans)
            .into_iter()
            .filter(|&slot| chosen(self.holds.get(slot)))
            .filter_map(|slot| {
                let hold = self.holds.get(slot);
                let occurrence = hold.giving.as_ref().filter(|_| self.takes_over(hold, givers)).map(|(occurrence, _)| *occurrence)?;
                Some((slot, occurrence, hold.spans.intersection(spans)))
            })
            .collect::<Vec<_>>();
        let over = others.iter().map(|(slot, _, _)| self.holds.get(*slot).id).collect::<Vec<_>>();
        let out = self.release(spans, givers, &|hold| (hold.giving.is_none() || over.contains(&hold.id)) && chosen(hold));
        for (slot, occurrence, had) in others {
            let still = self.holds.slots[slot].as_ref().map_or_else(SpanSet::default, |hold| hold.spans.intersection(spans));
            self.owe(occurrence, &had.difference(&still));
        }
        out
    }

    pub(crate) fn note_uncovered(&mut self, occurrence: u64, spans: &SpanSet) {
        let missing = spans.difference(&self.holds.covered_within(spans));
        if !missing.is_empty() {
            let owed = self.give_uncovered.entry(occurrence).or_default();
            *owed = owed.union(&missing);
        }
    }

    fn move_uncovered(&mut self, from: u64, to: u64, spans: &SpanSet, keep: bool) {
        let Some(owed) = self.give_uncovered.get_mut(&from) else { return };
        let moving = owed.intersection(spans);
        if moving.is_empty() {
            return;
        }
        if !keep {
            *owed = owed.difference(spans);
            if owed.is_empty() {
                self.give_uncovered.remove(&from);
            }
        }
        let to = self.give_uncovered.entry(to).or_default();
        *to = to.union(&moving);
    }

    pub(crate) fn holds_cover(&self, spans: &SpanSet) -> bool {
        let _cost = prof::scope(prof::Term::IntraTake);
        self.holds.covered_within(spans).covers_set(spans)
    }

    /// The cells are the records under the released holds only (`attribution`).
    #[allow(clippy::type_complexity)]
    /// The takes come with the bytes released from each (a participant of a joint return answers for its own).
    fn release(&mut self, spans: &SpanSet, givers: &[Participant], pick: &dyn Fn(&Hold) -> bool) -> (Vec<(SpanSet, Cell)>, Vec<(TakeGroup, SpanSet)>, SpanSet, Vec<ReleasedPart>) {
        let mut takes: Vec<(TakeGroup, SpanSet)> = Vec::new();
        let mut remaining = spans.clone();
        let mut summarized = Vec::new();
        let mut released = Vec::new();
        let mut slots = self.holds.overlapping_set(spans);
        self.by_giver(&mut slots, givers);
        for &slot in &slots {
            if remaining.is_empty() {
                break;
            }
            let hold = self.holds.get(slot);
            if !pick(hold) {
                continue;
            }
            let part = hold.spans.intersection(&remaining);
            if part.is_empty() {
                continue;
            }
            if !hold.reads.is_empty() {
                summarized.push((part.clone(), Cell { reads: hold.reads.clone(), ..Cell::default() }));
            }
            released.push((hold.id, part.clone(), hold.take.clone().or_else(|| hold.root.clone()), hold.label.clone(), hold.kind, hold.take_key, hold.epoch));
            if let Some((occurrence, givers)) = &hold.giving {
                let givers = givers.iter().map(|g| g.me).collect();
                self.committed.push((*occurrence, hold.id, hold.take.is_none(), hold.kind, part.clone(), givers));
            }
            for a in &hold.absorbed {
                released.push((a.id, part.clone(), a.take.clone(), a.label.clone(), a.kind, a.take_key, a.epoch));
            }
            if let Some(stamps) = &hold.take {
                if !stamps.is_empty() {
                    takes.push(((stamps.clone(), hold.take_key, hold.restricted, None), part.clone()));
                }
            }
            // C3: each root take that joined the share precedes the release.
            for (stamps, key) in &hold.joins {
                takes.push(((stamps.clone(), Some(*key), true, None), part.clone()));
            }
            for (stamps, bytes, givers) in &hold.retakes {
                let both = bytes.intersection(&part);
                if !both.is_empty() {
                    takes.push(((stamps.clone(), None, true, Some(Arc::clone(givers))), both));
                }
            }
            let rest = hold.spans.difference(&part);
            remaining = remaining.difference(&part);
            self.holds.set_spans(slot, rest);
        }
        // `covered_within`: the holds only shrank (none was added), so those still on `spans` are among `slots`.
        let still = SpanSet::union_all(slots.iter().filter_map(|&slot| self.holds.slots[slot].as_ref()).map(|hold| hold.spans.intersection(spans)).collect::<Vec<_>>().iter());
        let mut cells = self.shadow.take(&spans.difference(&still));
        // Bytes another hold still covers keep the records under it; a record only under the released parts leaves
        // with them (an access answers to the holds that existed then, `attribution`): a take of these bytes still
        // to settle, made after this give, is not among them.
        let ids = released.iter().map(|part| part.0).collect::<Vec<_>>();
        let (holds, attribution) = (&self.holds, &self.attribution);
        cells.extend(self.shadow.retain(&spans.intersection(&still), |bytes, cell| {
            let staying = holds
                .overlapping_set(bytes)
                .into_iter()
                .flat_map(|slot| {
                    let hold = holds.get(slot);
                    std::iter::once(hold.id).chain(hold.absorbed.iter().map(|a| a.id))
                })
                .collect::<Vec<_>>();
            let leaves = |record: &Record| {
                let key = (record.stamp.p, record.stamp.e, record.stamp.s);
                attribution.attributed(key, record.holds, &ids) && !attribution.attributed(key, record.holds, &staying)
            };
            cell.reads.retain(|record| !leaves(record));
            if cell.write.as_ref().is_some_and(|record| leaves(record)) {
                cell.write = None;
            }
        }));
        let mut cells = self.under(cells, &released);
        cells.extend(summarized);
        self.last_released = released.clone();
        (cells, takes, remaining, released)
    }

    /// `p`'s thread made the return `givers`.
    pub(super) fn returned(&self, givers: &Givers, p: Participant) -> bool {
        matches!(self.owners[p as usize], Owner::Lane(warp, lane) if givers.waited().contains(&(warp, lane as u8)))
    }

    fn took(&self, keys: &[EventKey], p: Participant) -> bool {
        keys.iter().any(|key| self.takes.get(key).is_some_and(|record| record.1.contains(&p)))
    }

    pub(super) fn snapshot(&self, p: Participant) -> Snapshot {
        Snapshot {
            me: p,
            clock: self.clocks[p as usize].clone(),
            exports: self.states[p as usize].tcgen_exports.len(),
            proxy_fence: self.states[p as usize].proxy_fence.clone(),
            fence_count: match self.owners[p as usize] {
                Owner::Lane(warp, lane) => self.fences.count(warp, lane),
                Owner::Actor(_) => 0,
            },
            releases: true,
            seq: self.states[p as usize].seq,
            captured: false,
        }
    }

    fn proxy_tag(&self, cells: &[(SpanSet, Cell)], givers: &[Arc<Snapshot>], coverage: &Coverage) -> ProxyTags {
        // The bool: the bytes' fence requirement comes only from unbridged generic accesses of giving lanes
        // (`owers`), which a fence of each after its give pays (B-later-fence).
        let mut buckets: Vec<(ProxyTag, bool, Vec<&SpanSet>)> = Vec::new();
        let mut owers: BTreeSet<Participant> = BTreeSet::new();
        // Each giving lane's fence count at its give, the highest of its snapshots: every fence after it follows
        // the lane's accesses in the given bytes.
        let mut giving: HashMap<Participant, u32> = HashMap::default();
        for g in givers {
            let mark = giving.entry(g.me).or_insert(g.fence_count);
            *mark = (*mark).max(g.fence_count);
        }
        let fencers = givers.iter().filter(|g| !g.proxy_fence.is_empty()).collect::<Vec<_>>();
        let fenced_after = FencedAfter::new(&fencers);
        let mut seed_bridged: HashMap<(usize, StorageKey), bool> = HashMap::default();
        for (bytes, cell) in cells {
            let storage = bytes.storage().expect("one storage per cell");
            let fenced = |stamp: Stamp| fenced_after.fenced(stamp, storage);
            let bridged = |stamp: Stamp| self.fenced_in_epoch(stamp, storage) || fenced(stamp);
            let mut tag = ProxyTag::default();
            let mut own = true;
            let mut owing = Vec::new();
            // A write the last write did not replace (`ShadowAccess::record`) is kept among the reads.
            let writes = || cell.write.iter().chain(cell.reads.iter().filter(|r| r.class == AccessClass::Write));
            for write in writes().filter(|write| write.proxy == Proxy::Generic && !bridged(write.stamp)) {
                tag.generic = true;
                owing.push(write.stamp.p);
            }
            for read in cell.reads.iter().filter(|read| read.class != AccessClass::Write && read.proxy == Proxy::Generic && !bridged(read.stamp)) {
                tag.generic_read = true;
                owing.push(read.stamp.p);
            }
            for p in owing {
                if matches!(self.owners[p as usize], Owner::Lane(..)) && giving.contains_key(&p) {
                    owers.insert(p);
                } else {
                    own = false;
                }
            }
            let fencing = |tag: &ProxyTag| tag.generic || tag.generic_read || tag.asynchronous;
            for record in writes() {
                if record.proxy == Proxy::Async {
                    let implicit = matches!(self.owners[record.stamp.p as usize], Owner::Actor(a) if a.family.implicit_generic_visibility());
                    if !implicit && !fenced(record.stamp) {
                        tag.asynchronous = true;
                        own = false;
                    }
                }
            }
            for (seed, set) in self.seeds.borrow().get(cell.seed) {
                let bridged = *seed_bridged
                    .entry((*set, storage))
                    .or_insert_with(|| !fencers.is_empty() && self.seed_sets[*set].iter().any(|t| fenced(*t)));
                if !bridged {
                    tag = tag.union(*seed);
                    own &= !fencing(seed);
                }
            }
            if let Some((seed, set)) = &cell.preseed {
                if !self.seed_sets[*set].iter().any(|t| givers.iter().any(|g| g.after(*t)) || fenced(*t)) {
                    tag = tag.union(*seed);
                    own &= !fencing(seed);
                }
            }
            // TensorMap requirements, for global bytes (where descriptors live).
            if storage.0 == PhysicalAccessSpace::Global {
                let tm = match &cell.write {
                    Some(write) if write.proxy == Proxy::Generic => {
                        let writer = write.stamp.p;
                        let mut released = None;
                        for &(e, s, scope) in &self.states[writer as usize].tm_release {
                            let release = Stamp { p: writer, e, s, op: None, operand: NO_OPERAND };
                            if s > write.stamp.s && givers.iter().any(|g| g.after(release)) {
                                released = released.max(Some(scope));
                            }
                        }
                        if let (None, Owner::Lane(warp, lane)) = (released, self.owners[writer as usize]) {
                            let thread = tm_thread(warp, lane);
                            let mark = self.states[writer as usize]
                                .tm_marks
                                .iter()
                                .rev()
                                .find(|(seq, _)| *seq < write.stamp.s)
                                .map_or_else(|| self.tm_count(thread), |(_, count)| *count);
                            self.tm.note_unreleased(bytes, thread, mark);
                        }
                        ProxyTag {
                            tm_written: true,
                            tm_unreleased: released.is_none(),
                            tm_narrow: released.is_some_and(|scope| scope < MemoryScope::Gpu),
                            ..ProxyTag::default()
                        }
                    }
                    Some(_) => ProxyTag { tm_written: true, tm_narrow: true, ..ProxyTag::default() },
                    None => self.seeds.borrow().get(cell.seed).iter().chain(cell.preseed.iter()).fold(ProxyTag::default(), |all, (seed, set)| {
                        let mut seed = seed.tensormap();
                        if seed.tm_unreleased {
                            let thread = self.tm.writer(&bytes.iter().next().expect("bytes")).map_or(0, |(thread, _)| thread);
                            let release = tm_writer_releases(&self.owners, &self.states, thread, &self.seed_sets[*set])
                                .filter(|(release, _)| givers.iter().any(|g| g.after(*release)))
                                .map(|(_, scope)| scope)
                                .max();
                            if let Some(scope) = release {
                                seed.tm_unreleased = false;
                                seed.tm_narrow |= scope < MemoryScope::Gpu;
                            }
                        }
                        all.union(seed)
                    }),
                };
                let mut tm = tm;
                // Every write was released before the handoff, or by the acquiring thread itself before its acquire
                // (not a writer's release in this instance: an acquire before it would not see the write).
                let unreleased = self.seeds.borrow().get(cell.seed).iter().chain(cell.preseed.iter()).any(|(seed, _)| seed.tm_unreleased);
                let sees = |thread: u32, count: u32| {
                    !unreleased
                        || self.tm.writer(&bytes.iter().next().expect("bytes")).is_some_and(|(writer, mark)| writer == thread && count > mark)
                };
                if cell.write.is_none() && tm.tm_written && !tm.tm_narrow {
                    let first = bytes.iter().next().expect("bytes").start;
                    let seeds = self.seeds.borrow();
                    let mut acquirers = seeds.get(cell.seed).iter().chain(cell.preseed.iter()).flat_map(|(_, set)| self.seed_sets[*set].iter()).filter_map(|t| {
                        let Owner::Lane(warp, lane) = self.owners[t.p as usize] else { return None };
                        self.states[t.p as usize]
                            .tm_acquire
                            .iter()
                            .any(|(at_storage, start, at, scope, count)| {
                                // After the lane's take and before the give (C3): an acquire concurrent with the give is not
                                // the give's to pass on, whichever was delivered first.
                                let acquire = Stamp { p: at.me, e: at.clock.own, s: at.seq, op: None, operand: NO_OPERAND };
                                *at_storage == storage && *start <= first && first < *start + 128 && *scope >= MemoryScope::Gpu && at.after(*t)
                                    && givers.iter().any(|g| g.after(acquire))
                                    && sees(tm_thread(warp, lane), *count)
                            })
                            .then(|| tm_thread(warp, lane))
                    });
                    if let Some(thread) = acquirers.next() {
                        if acquirers.all(|other| other == thread) {
                            tm.tm_acquired = thread;
                        }
                    }
                }
                tag = ProxyTag { tm_written: tm.tm_written, tm_unreleased: tm.tm_unreleased, tm_narrow: tm.tm_narrow, tm_acquired: tm.tm_acquired, ..tag };
            }
            if tag != ProxyTag::default() {
                match buckets.iter_mut().find(|(t, o, _)| *t == tag && *o == own) {
                    Some((_, _, spans)) => spans.push(bytes),
                    None => buckets.push((tag, own, vec![bytes])),
                }
            }
        }
        // One list for the give: every owing lane fences for every such byte.
        let owers: Option<Owers> = owers
            .iter()
            .map(|&p| match self.owners[p as usize] {
                Owner::Lane(warp, lane) => Some(((warp * crate::WARP_SIZE + lane as usize) as u32, giving[&p])),
                Owner::Actor(_) => None,
            })
            .collect::<Option<Vec<_>>>()
            .map(Into::into);
        let mut tags = ProxyTags::default();
        for (tag, own, spans) in buckets {
            tags.add_owed(tag, &SpanSet::union_all(spans), if own { owers.clone() } else { None });
        }
        for (bytes, cell) in cells {
            let span = bytes.iter().next().expect("bytes");
            for record in cell.write.iter().chain(cell.reads.iter()) {
                if let Some(pending) = self.pending(record, &span, givers, coverage) {
                    tags.add_pending(pending, bytes);
                } else if let Some(observed) = self.tcgen_record(record, &span) {
                    tags.add_observed(observed, bytes);
                }
            }
            // The take's observed work goes on with the bytes until a TCGEN access of the instance: that access's
            // record goes on instead (as when the first access discharged the seed). The seed itself stays, for every
            // lane's fence (S2).
            let accessed = cell.write.iter().chain(cell.reads.iter()).any(|record| record.stamp.op.is_some());
            if let Some((_, observed)) = cell.tcgen_seed.filter(|(_, observed)| *observed != NO_OBSERVED && !accessed) {
                for (earlier, spans) in &self.observed[observed as usize] {
                    tags.add_observed(earlier.clone(), &spans.intersection(bytes));
                }
            }
        }
        tags
    }

    fn tcgen_record(&self, record: &Record, span: &Span) -> Option<Pending> {
        if span.storage.0 != PhysicalAccessSpace::Tmem {
            return None;
        }
        let Owner::Actor(actor) = self.owners[record.stamp.p as usize] else { return None };
        if !matches!(actor.family, Family::TcgenCommit | Family::TcgenLd | Family::TcgenSt) {
            return None;
        }
        let info = self.pipelines.info(record.stamp.p, record.stamp.e)?;
        Some(Pending { actor, epoch: record.stamp.e, info: Arc::new(info.clone()), operand: record.stamp.operand, class: record.class, proxy: record.proxy, op: record.stamp.op, unfenced: false })
    }

    fn carried(&self, record: &Record, span: &Span) -> bool {
        span.storage.0 == PhysicalAccessSpace::Tmem
            && matches!(self.owners[record.stamp.p as usize], Owner::Actor(a) if matches!(a.family, Family::TcgenCommit | Family::TcgenLd | Family::TcgenSt))
            && self.pipelines.info(record.stamp.p, record.stamp.e).is_some()
    }

    fn pending(&self, record: &Record, span: &Span, givers: &[Arc<Snapshot>], coverage: &Coverage) -> Option<Pending> {
        if span.storage.0 != PhysicalAccessSpace::Tmem {
            return None;
        }
        let Owner::Actor(actor) = self.owners[record.stamp.p as usize] else { return None };
        if !matches!(actor.family, Family::TcgenCommit | Family::TcgenLd | Family::TcgenSt) || self.covered(record, span, givers, coverage) {
            return None;
        }
        let info = self.pipelines.info(record.stamp.p, record.stamp.e)?;
        // W-tcgen (user, 2026-11-21/23): a giver observed the completion (each issuing lane's wait::ld/st, or a
        // commit's barrier) but no fence::before_thread_sync orders it; a mark it carried in stays with it. Work
        // no giver observed complete (a missing wait) stays an obligation whose violation is an error.
        let unfenced = self.tcgen_unfenced.contains(&(record.stamp.p, record.stamp.e))
            || if matches!(actor.family, Family::TcgenLd | Family::TcgenSt) {
                self.waited_reaches(record.stamp, |lane, own| givers.iter().any(|g| g.clock.get(lane, g.me) >= own))
            } else {
                givers.iter().any(|g| g.clock.get(record.stamp.p, g.me) >= record.stamp.e)
            };
        Some(Pending { actor, epoch: record.stamp.e, info: Arc::new(info.clone()), operand: record.stamp.operand, class: record.class, proxy: record.proxy, op: record.stamp.op, unfenced })
    }

    fn covered(&self, access: &Record, span: &Span, givers: &[Arc<Snapshot>], coverage: &Coverage) -> bool {
        match self.owners[access.stamp.p as usize] {
            Owner::Lane(..) => givers.iter().any(|g| g.releases && g.after(access.stamp)),
            Owner::Actor(actor) => {
                match coverage {
                    Coverage::Commit { actor: committed, epoch } if *committed == actor && access.stamp.e <= *epoch => return true,
                    Coverage::Target(actors) if actors.iter().any(|(a, e)| *a == actor && access.stamp.e <= *e) => return true,
                    _ => {}
                }
                if span.storage.0 == PhysicalAccessSpace::Tmem {
                    // A lane's exports are kept in its program order and their views only grow: of those a reader
                    // knows, the last decides.
                    let fenced = |exports: &[(u32, Arc<View>)]| {
                        exports.last().is_some_and(|(_, view)| view.get(&access.stamp.p).copied().unwrap_or(0) >= access.stamp.e)
                    };
                    let own_exports = |g: &Arc<Snapshot>| &self.states[g.me as usize].tcgen_exports[..g.exports];
                    let known_exports = |index: usize| {
                        let exports = &self.states[index].tcgen_exports;
                        match givers.iter().map(|g| g.clock.get(index as Participant, g.me)).max() {
                            Some(known) => &exports[..exports.partition_point(|(own, _)| *own <= known)],
                            None => &exports[..0],
                        }
                    };
                    let lane_fenced = |index: usize| {
                        givers.iter().any(|g| g.me as usize == index && fenced(own_exports(g))) || fenced(known_exports(index))
                    };
                    // A fence orders only its own thread's part of a warp-collective ld/st (H7): every lane that issued
                    // this operation fences, not the lanes of the actor's other operations. (Work carried in from
                    // another instance has no issuing lane here.)
                    if let Some(lanes) = self.tcgen_issues.get(&(access.stamp.p, access.stamp.e)).filter(|_| actor.lane == WARP_ACTOR) {
                        return lanes.iter().all(|&index| lane_fenced(index as usize));
                    }
                    givers.iter().any(|g| fenced(own_exports(g)))
                        || self.owners.iter().enumerate().any(|(index, owner)| matches!(owner, Owner::Lane(..)) && lane_fenced(index))
                } else {
                    givers.iter().any(|g| g.clock.get(access.stamp.p, g.me) >= access.stamp.e)
                }
            }
        }
    }

    fn check_release(&self, latest: &[(Record, Span)], takes: &[TakeGroup], givers: &[Arc<Snapshot>], coverage: &Coverage, label: &str, every: bool) -> Result<Vec<(&'static str, String)>, Fault> {
        let mut warnings = Vec::new();
        let releasing = std::cell::OnceCell::new();
        let ok = |record: &Record, span: &Span| {
            if every {
                givers.iter().all(|g| self.covered(record, span, std::slice::from_ref(g), coverage))
            } else if givers.len() >= 64 && matches!(self.owners[record.stamp.p as usize], Owner::Lane(..)) {
                releasing.get_or_init(|| ReleasingGivers::new(givers)).after(record.stamp)
            } else {
                self.covered(record, span, givers, coverage)
            }
        };
        for (record, span) in latest {
            // An incomplete TCGEN access goes with the bytes (`proxy_tag`).
            if !ok(record, span) && !self.carried(record, span) {
                if record.proxy == Proxy::TensorMap && matches!(self.owners[record.stamp.p as usize], Owner::Actor(_)) {
                    warnings.push((TENSORMAP_IN_FLIGHT, format!("the give of {label} in {}, {} not observed complete", self.label, self.name(record.stamp.p))));
                    continue;
                }
                let what = match self.owners[record.stamp.p as usize] {
                    Owner::Actor(_) => format!("asynchronous {}", describe(record.class)),
                    Owner::Lane(..) => describe(record.class).to_owned(),
                };
                let mut names = givers.iter().map(|g| self.name(g.me)).collect::<Vec<_>>();
                names.dedup();
                return Err(Fault::Error(format!(
                    "the give of {label} in {} does not happen after the {what} of {span} by {}: give releases an access not ordered before it (givers: {})",
                    self.label,
                    self.name(record.stamp.p),
                    names.join(", ")
                )));
            }
        }
        // Every released hold's take precedes the release in some giver (in every giver for a Launcher return): the
        // chain of holders stays ordered through a holder that never accessed the bytes. A giver's own take
        // precedes its give in program order; a commit's completion follows only its last tracked issue, and a
        // target completion releases nothing of the giver.
        // A take's holds (pieces, entries, split parts) each bring it: check each take once.
        let mut unique: Vec<&TakeGroup> = Vec::new();
        for take in takes {
            let returned = |take: &TakeGroup| take.3.as_ref().map(Arc::as_ptr);
            if !unique.iter().any(|seen| seen.1 == take.1 && seen.2 == take.2 && returned(seen) == returned(take) && seen.0 == take.0) {
                unique.push(take);
            }
        }
        for take in unique {
            let follows = |g: &Arc<Snapshot>| self.follows_take(g, take);
            let ok = if every { givers.iter().all(follows) } else { givers.iter().any(follows) };
            if !ok {
                let (stamps, ..) = take;
                let mut names = givers.iter().map(|g| self.name(g.me)).collect::<Vec<_>>();
                names.dedup();
                return Err(Fault::Error(format!(
                    "the give of {label} in {} does not happen after its take by {} ({} givers: {}{})",
                    self.label,
                    self.name(stamps[0].p),
                    if every { "every one of the" } else { "some of the" },
                    names.iter().take(4).cloned().collect::<Vec<_>>().join(", "),
                    if names.len() > 4 { format!(" and {} more", names.len() - 4) } else { String::new() }
                )));
            }
        }
        Ok(warnings)
    }

    /// The give of `g` follows `take`.
    pub(super) fn follows_take(&self, g: &Snapshot, (stamps, key, launcher, returned): &TakeGroup) -> bool {
        // A same-thread Launcher retake acquires nothing from another thread: the bytes' history travels with
        // them, so a completion captured at an earlier issue still follows it.
        returned.as_ref().is_some_and(|givers| self.returned(givers, g.me))
            || (g.releases || g.captured)
                && (((!g.captured || *launcher) && key.is_some_and(|key| self.took(&[key], g.me))) || stamps.iter().any(|t| g.after(*t)))
    }

    /// A give to the launch releases at once, so every access and take of the
    /// bytes happens before every giving lane.
    #[allow(clippy::type_complexity)]
    /// Returns whether it began the event, the proxy tags and tcgen05 fences owed for the bytes it released, the
    /// fences its own lanes owe, the bytes it released, and how many shares of each (layer k: the bytes it released at
    /// least k + 1 times).
    #[allow(clippy::type_complexity)]
    /// `again`: bytes the give names more than once (each naming returns a share, as the Launcher counts them).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launcher_give(&mut self, key: EventKey, warp: usize, mask: WarpMask, spans: &SpanSet, again: &[SpanSet], label: &str) -> Result<(bool, ProxyTags, Vec<(u8, SpanSet)>, SpanSet, Vec<SpanSet>, SpanSet), Fault> {
        let _cost = prof::scope(prof::Term::IntraGive);
        let carried = self.carried_in(spans, |_| true);
        self.tally[3] += 1;
        let joined = self.launcher_give_joins(key, warp, mask, spans);
        let givers = self.participants(warp, mask);
        let snapshots = givers.iter().map(|&g| Arc::new(self.snapshot(g))).collect::<Vec<_>>();
        let mut tags = ProxyTags::default();
        // How often this participant names each byte: layer k holds the bytes it names at least k + 1 times.
        let mut named = vec![spans.clone()];
        for bytes in again {
            add_count(&mut named, bytes, 1);
        }
        // Each naming returns a share the instance still holds, else joins a share the return released before (one
        // per naming: a lane's repeated namings are distinct shares). The shares returned are as many as the instance
        // holds of the namings' bytes, up to the namings, whichever participant is delivered first; a naming with
        // neither is G1.
        let before = joined.map(|index| self.given[&key][index].returned.clone()).unwrap_or_default();
        let earlier = joined.map(|index| self.given[&key][index].spans.clone()).unwrap_or_default();
        let parts_before = joined.map(|index| self.given[&key][index].parts.clone()).unwrap_or_default();
        let mut released_layers = Vec::new();
        let mut unheld_layers: Vec<SpanSet> = Vec::new();
        let (mut cells, mut takes, mut parts) = (Vec::new(), Vec::new(), Vec::new());
        for bytes in &named {
            // Bytes the return released before: a further share only of the take a released share came from and of
            // its kind, which these lanes hold (C1: they took part in its take or are ordered after it).
            let seen = bytes.intersection(&earlier);
            let (mut more_cells, mut more_takes, mut unheld, mut more_parts) = self.release_held(&bytes.difference(&seen), &givers);
            if !seen.is_empty() {
                let further = |this: &Self, hold: &Hold| {
                    parts_before.iter().any(|part| part.1.overlaps_set(&hold.spans) && part.4 == hold.kind && part.5.is_some() && part.5 == hold.take_key)
                        && (hold.take_key.is_some_and(|take| givers.iter().any(|&g| this.took(&[take], g)))
                            || hold.take.as_ref().or(hold.root.as_ref()).is_some_and(|stamps| givers.iter().any(|&g| this.take_ordered(stamps, g))))
                };
                let picked = self
                    .holds
                    .overlapping_set(&seen)
                    .into_iter()
                    .filter(|&slot| {
                        let hold = self.holds.get(slot);
                        !gave(hold, &givers) && further(self, hold)
                    })
                    .map(|slot| self.holds.get(slot).id)
                    .collect::<Vec<_>>();
                let (c, t, u, p) = self.release_ids(&seen, &givers, &picked);
                more_cells.extend(c);
                more_takes.extend(t);
                unheld = unheld.union(&u);
                more_parts.extend(p);
            }
            released_layers.push(bytes.difference(&unheld));
            add_count(&mut unheld_layers, &unheld, 0);
            cells.extend(more_cells);
            takes.extend(more_takes);
            parts.extend(more_parts);
        }
        // The namings no share was left for join earlier releases: at most as many as the return released before.
        for (k, unheld) in unheld_layers.iter().enumerate() {
            let missing = unheld.difference(before.get(k).unwrap_or(&SpanSet::default()));
            if !missing.is_empty() {
                return Err(Fault::Error(if joined.is_none() && k == 0 {
                    format!(
                        "give of {label} to the launch in {}: {missing} is held only by shares being given elsewhere (no usable covering permission segment, G1)",
                        self.label
                    )
                } else if k == 0 {
                    format!(
                        "give of {label} to the launch in {}: the Tile does not hold {missing}, and the return released no share of it before (no usable covering permission segment, G1)",
                        self.label
                    )
                } else {
                    format!(
                        "give of {label} to the launch in {}: {missing} is named more often than the Tile holds shares of it and the return released before (no usable covering permission segment, G1)",
                        self.label
                    )
                }));
            }
        }
        let fresh = SpanSet::union_all(released_layers.iter());
        let overwritten = SpanSet::union_all(cells.iter().filter(|(_, cell)| cell.write.is_some()).map(|(bytes, _)| bytes));
        let accessed = self.thread_accessed(&cells).union(&carried.intersection(&fresh).difference(&overwritten));
        let mut new_parts = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        if !fresh.is_empty() {
            let event_parts = parts.clone();
            let released = self.released(parts, &snapshots, &Coverage::Thread);
            tags = self.proxy_tag(&cells, &snapshots, &Coverage::Thread);
            let owed = cells.iter().filter_map(|(bytes, cell)| cell.tcgen_seed.map(|(set, _)| (bytes.clone(), set))).collect::<Vec<_>>();
            new_parts = (latest_records(&cells), takes, released, event_parts, owed);
        }
        let index = match joined {
            Some(index) => {
                let record = &mut self.given.get_mut(&key).expect("joined")[index];
                record.spans = record.spans.union(&fresh);
                for layer in &released_layers {
                    add_count(&mut record.returned, layer, 0);
                }
                record.latest.extend(new_parts.0);
                record.takes.extend(new_parts.1);
                record.released.extend(new_parts.2);
                record.parts.extend(new_parts.3);
                record.owed.extend(new_parts.4);
                index
            }
            None => {
                let (latest, takes, released, parts, owed) = new_parts;
                let records = self.given.entry(key).or_default();
                let mut returned = Vec::new();
                for layer in &released_layers {
                    add_count(&mut returned, layer, 0);
                }
                records.push(GivenRecord { spans: spans.clone(), latest, takes, givers: Vec::new(), released, parts, owed, returned });
                records.len() - 1
            }
        };
        let record = &self.given[&key][index];
        // Each lane returns what it names: only the accesses of those bytes precede its return (design §3.2).
        let latest = record.latest.iter().filter(|(_, span)| spans.overlaps(span)).copied().collect::<Vec<_>>();
        let named = record.owed.iter().map(|(bytes, set)| (bytes.intersection(spans), *set)).filter(|(bytes, _)| !bytes.is_empty()).collect::<Vec<_>>();
        let tcgen_owed = self.tcgen_owed(&named, &givers);
        let takes = record.takes.iter().filter(|(_, bytes)| bytes.overlaps_set(spans)).map(|(take, _)| take.clone()).collect::<Vec<_>>();
        let warnings = self.check_release(&latest, &takes, &snapshots, &Coverage::Thread, label, true)?;
        self.note_warnings(warnings);
        self.given.get_mut(&key).expect("recorded above")[index].givers.extend(givers.iter().copied());
        if joined.is_some() {
            // A later participant of the give: its APPEND uses go with the parts the give released.
            self.last_released = self.given[&key][index].parts.clone();
            let slots = self.given[&key][index].released.clone();
            self.released_join(&slots, &snapshots);
        }
        self.note_return(key, &fresh, &snapshots);
        for &g in &givers {
            self.clocks[g as usize].own += 1;
        }
        Ok((joined.is_none(), tags, tcgen_owed, fresh, released_layers, accessed))
    }

    /// A participant `givers` of return event `key` to the Launcher, releasing `fresh` (`launcher_retake_ordered`):
    /// it is a returner of every byte of the event, and of `fresh`. A later event's return by the same lanes
    /// supersedes an earlier one on its bytes: a lane after the later one is after the earlier.
    fn note_return(&mut self, key: EventKey, fresh: &SpanSet, givers: &[Arc<Snapshot>]) {
        let returns = &mut self.launcher_returns;
        let points = givers.iter().map(|g| (g.me, g.clock.own)).collect::<Vec<_>>();
        for &slot in returns.by_event.get(&key).into_iter().flatten() {
            let (_, _, earlier) = returns.slots[slot].as_mut().expect("live return");
            for &point in &points {
                if let Err(at) = earlier.binary_search_by_key(&point.0, |e| e.0) {
                    earlier.insert(at, point);
                }
            }
        }
        if fresh.is_empty() {
            return;
        }
        let mut points = points;
        points.sort_unstable();
        points.dedup_by_key(|g| g.0);
        let mut candidates = fresh.hulls().flat_map(|span| returns.index.overlapping(&span)).collect::<Vec<_>>();
        candidates.sort_unstable();
        candidates.dedup();
        for slot in candidates {
            let Some((event, bytes, earlier)) = returns.slots[slot].as_ref() else { continue };
            let same = *event != key && earlier.len() == points.len() && earlier.iter().zip(&points).all(|(a, b)| a.0 == b.0);
            if !same || !bytes.overlaps_set(fresh) {
                continue;
            }
            let (event, old, earlier) = returns.slots[slot].take().expect("live return");
            returns.index.remove(slot, &old);
            let rest = old.difference(fresh);
            if rest.is_empty() {
                returns.free.push(slot);
                if let Some(slots) = returns.by_event.get_mut(&event) {
                    slots.retain(|&s| s != slot);
                }
            } else {
                returns.index.insert(slot, &rest);
                returns.slots[slot] = Some((event, rest, earlier));
            }
        }
        let slot = returns.free.pop().unwrap_or_else(|| {
            returns.slots.push(None);
            returns.slots.len() - 1
        });
        returns.index.insert(slot, fresh);
        returns.slots[slot] = Some((key, fresh.clone(), points));
        returns.by_event.entry(key).or_default().push(slot);
    }

    /// C4: the instance holds one share of a shared piece however many of its threads take it, so a Launcher take of
    /// bytes it returned must be ordered after that return: otherwise, delivered before it, the take joins the share
    /// that return releases (`join_root_share`).
    pub(crate) fn launcher_retake_ordered(&self, warp: usize, mask: WarpMask, spans: &SpanSet) -> Result<(), Fault> {
        let returns = &self.launcher_returns;
        let mut candidates = spans.hulls().flat_map(|span| returns.index.overlapping(&span)).collect::<Vec<_>>();
        if candidates.is_empty() {
            return Ok(());
        }
        candidates.sort_unstable();
        candidates.dedup();
        let takers = self.participants(warp, mask);
        for slot in candidates {
            let Some((_, bytes, points)) = returns.slots[slot].as_ref() else { continue };
            // The order first (usually the taker returned the bytes itself), the bytes only when it fails.
            for &p in &takers {
                let clock = &self.clocks[p as usize];
                if !points.iter().any(|&(g, own)| g == p || clock.get(g, p) >= own) && bytes.overlaps_set(spans) {
                    let names = points.iter().take(4).map(|&(g, _)| self.name(g)).collect::<Vec<_>>().join(", ");
                    return Err(Fault::Error(format!(
                        "Launcher take of {} by {} in {} is not ordered after the instance's return of those bytes by {names}: the instance holds one share of them however many of its threads take it, so that return may release this take (C4)",
                        bytes.intersection(spans),
                        self.name(p),
                        self.label
                    )));
                }
            }
        }
        Ok(())
    }

    /// The tcgen05 fences the lanes of `givers` owe for the released bytes (`seeds`: bytes and their take's set).
    fn tcgen_owed(&self, seeds: &[(SpanSet, usize)], givers: &[Participant]) -> Vec<(u8, SpanSet)> {
        let mut owed: Vec<(u8, Vec<&SpanSet>)> = Vec::new();
        for (bytes, set) in seeds {
            let set = *set;
            for &p in givers {
                let Owner::Lane(_, lane) = self.owners[p as usize] else { continue };
                let state = &self.states[p as usize];
                let fenced = match self.seed_sets[set].iter().find(|t| t.p == p) {
                    Some(take) => state.after_fence_seq > take.s,
                    None => state.after_fence_seq > state.last_join_seq,
                };
                if !fenced {
                    match owed.iter_mut().find(|(l, _)| *l == lane as u8) {
                        Some((_, all)) => all.push(bytes),
                        None => owed.push((lane as u8, vec![bytes])),
                    }
                }
            }
        }
        owed.into_iter().map(|(lane, bytes)| (lane, SpanSet::union_all(bytes))).collect()
    }

    pub(crate) fn give_conflict(&self, occurrence: u64, warp: usize, mask: WarpMask, spans: &SpanSet) -> Option<String> {
        let _cost = prof::scope(prof::Term::IntraGive);
        let givers = self.participants(warp, mask);
        let mut usable = SpanSet::default();
        let mut held = SpanSet::default();
        let mut reason = None;
        for slot in self.holds.overlapping_set(spans) {
            let hold = self.holds.get(slot);
            held = held.union(&hold.spans.intersection(spans));
            match &hold.giving {
                None => usable = usable.union(&hold.spans),
                Some((given_to, snapshots)) if self.same_give(*given_to, occurrence) => {
                    match snapshots.iter().find(|s| givers.contains(&s.me)) {
                        Some(s) => {
                            reason.get_or_insert_with(|| format!("{} gives {} twice", self.name(s.me), hold.label));
                        }
                        None => usable = usable.union(&hold.spans),
                    }
                }
                Some(_) if self.takes_over(hold, &givers) => usable = usable.union(&hold.spans),
                Some(_) => {
                    reason.get_or_insert_with(|| format!("{} is already given into another handoff", hold.label));
                }
            }
        }
        // Bytes held by none is G1 at the handoff's release (`note_uncovered`); here, held bytes another give has.
        if usable.covers_set(&held) {
            None
        } else {
            Some(reason.unwrap_or_else(|| format!("{held} is not held")))
        }
    }

    fn same_give(&self, held: u64, occurrence: u64) -> bool {
        held == occurrence || self.moved.get(&occurrence).is_some_and(|to| to.contains(&held))
    }

    pub(crate) fn give_released(&mut self, occurrence: u64, warp: usize, mask: WarpMask) {
        let givers = self.participants(warp, mask);
        let fresh = givers.iter().map(|&g| Arc::new(self.snapshot(g))).collect::<Vec<_>>();
        // A release check accepts an access some releasing giver follows, so the give's own non-releasing snapshots
        // need no update.
        self.released_givers.entry(occurrence).or_default().extend(fresh);
    }

    pub(crate) fn begin_give(&mut self, occurrence: u64, warp: usize, mask: WarpMask, spans: &SpanSet, completion: GiveCompletion) {
        let _cost = prof::scope(prof::Term::IntraGive);
        self.tally[3] += 1;
        let givers = self.participants(warp, mask);
        // The share accounting of the give waits for the unsettled takes of these bytes that some giver is ordered
        // after: only their holds can be what it releases (C3). Whether another take was delivered first decides
        // nothing (a pair's other CTA may take the very handoff this give joins before the give is delivered).
        let view = self.view();
        let ordered = |id: &u64| {
            self.unsettled_holds.get(id).is_some_and(|ids| {
                self.holds.with_ids(ids).into_iter().any(|slot| {
                    self.holds.get(slot).take.as_ref().is_some_and(|stamps| stamps.iter().any(|t| givers.iter().any(|&g| view.ordered(*t, g))))
                })
            })
        };
        let after = self
            .unsettled
            .iter()
            .filter(|(id, taken)| taken.overlaps_set(spans) && ordered(id))
            .map(|(id, _)| *id)
            .collect::<Vec<_>>();
        if !after.is_empty() {
            self.give_after.entry(occurrence).or_default().push((spans.clone(), after));
        }
        let snapshots = givers
            .iter()
            .map(|&g| Arc::new(match completion {
                GiveCompletion::Thread => self.snapshot(g),
                // The payload's completion follows its issue: it carries what the lane took before (the
                // permission chain), not the lane's own accesses.
                GiveCompletion::Target => match self.last_payload_issue.get(&g) {
                    Some((clock, seq)) => Snapshot { clock: clock.clone(), seq: *seq, captured: true, releases: false, ..self.snapshot(g) },
                    None => Snapshot { releases: false, ..self.snapshot(g) },
                },
                GiveCompletion::Commit => match self.last_commit_issue.get(&g) {
                    Some((clock, seq)) => Snapshot { clock: clock.clone(), seq: *seq, captured: true, ..self.snapshot(g) },
                    // The tracked work was issued before this instance (another task of the thread): nothing the
                    // lane did here precedes it.
                    None => Snapshot { clock: LaneClock::new(), seq: 0, captured: true, ..self.snapshot(g) },
                },
            }))
            .collect::<Vec<_>>();
        let mut remaining = spans.clone();
        let moved = self.moved.get(&occurrence).cloned().unwrap_or_default();
        let mut candidates = self.holds.overlapping_set(spans);
        self.by_giver(&mut candidates, &givers);
        for &slot in &candidates {
            if remaining.is_empty() {
                break;
            }
            let hold = self.holds.get_mut(slot);
            let Some((occ, held)) = hold.giving.as_mut() else { continue };
            if *occ != occurrence && !moved.contains(occ) {
                continue;
            }
            if held.iter().any(|s| givers.contains(&s.me)) {
                continue;
            }
            let given = hold.spans.intersection(&remaining);
            if !given.is_empty() {
                held.extend(snapshots.iter().cloned());
                remaining = remaining.difference(&given);
            }
        }
        for slot in candidates {
            if remaining.is_empty() {
                break;
            }
            let hold = self.holds.get(slot);
            if hold.giving.as_ref().is_some_and(|(occ, _)| *occ == occurrence || moved.contains(occ)) || (hold.giving.is_some() && !self.takes_over(hold, &givers)) {
                continue;
            }
            let given = hold.spans.intersection(&remaining);
            if given.is_empty() {
                continue;
            }
            // Other lanes' give that these lanes had not joined owes what they give here.
            let from = hold.giving.as_ref().map(|(occ, _)| *occ);
            remaining = remaining.difference(&given);
            let rest = hold.spans.difference(&given);
            if !rest.is_empty() {
                let split = Hold {
                    id: hold.id,
                    kind: hold.kind,
                    spans: rest,
                    label: hold.label.clone(),
                    take: hold.take.clone(),
                    root: hold.root.clone(),
                    restricted: hold.restricted,
                    take_key: hold.take_key,
                    epoch: hold.epoch,
                    giving: hold.giving.clone(),
                    reads: hold.reads.clone(),
                    seeded: hold.seeded,
                    joins: hold.joins.clone(),
                    tcgen_after: hold.tcgen_after.clone(),
                    root_lanes: hold.root_lanes.clone(),
                    absorbed: hold.absorbed.clone(),
                    retakes: hold.retakes.clone(),
                    carried: hold.carried.clone(),
                };
                self.holds.push(split);
            }
            if let Some(from) = from {
                self.owe(from, &given);
            }
            self.holds.set_spans(slot, given);
            self.holds.get_mut(slot).giving = Some((occurrence, snapshots.clone()));
        }
        for &g in &givers {
            self.clocks[g as usize].own += 1;
            self.states[g as usize].seq += 1;
        }
    }

    /// `others`: the handoff's thread arrivals from other instances (warp, lanes, the give's position in the warp's
    /// program).
    pub(crate) fn finish_give(&mut self, occurrence: u64, spans: &SpanSet, coverage: &Coverage, label: &str, others: &[(usize, WarpMask, u64)]) -> Result<(ProxyTags, SpanSet), Fault> {
        let _cost = prof::scope(prof::Term::IntraGive);
        // Every arrival of the handoff precedes its release point, so each
        // participant of the instance that gave into it is a giver of these
        // bytes too, whatever bytes it named.
        let mut givers = self.released_givers.remove(&occurrence).unwrap_or_default();
        // So is a lane of this instance that arrives from another one: what it did here precedes its last exit before
        // that arrival.
        for &(warp, mask, at) in others {
            for lane in mask {
                if let Some(snapshot) = self.participant(warp, lane).and_then(|p| self.exit_snapshot(p, at)) {
                    givers.push(Arc::new(snapshot));
                }
            }
        }
        for hold in self.holds.iter() {
            if let Some((occ, snapshots)) = &hold.giving {
                if *occ == occurrence {
                    givers.extend(snapshots.iter().cloned());
                }
            }
        }
        let carried = match coverage {
            Coverage::Target(_) => self.carried_in(spans, |hold| hold.giving.as_ref().is_some_and(|(occ, _)| *occ == occurrence)),
            _ => SpanSet::default(),
        };
        let (mut cells, takes, remaining, parts) = self.release(spans, &[], &|hold| hold.giving.as_ref().is_some_and(|(occ, _)| *occ == occurrence));
        // An access ordered after a take of this handoff follows its release (C1), also while that take has not
        // settled: it is not one the release releases.
        let after_take = self
            .pending_handoffs
            .values()
            .filter(|(of, _)| *of == occurrence)
            .flat_map(|(_, keys)| keys.iter().copied())
            .collect::<HashSet<_>>();
        if !after_take.is_empty() {
            let later = |record: &Record| after_take.contains(&(record.stamp.p, record.stamp.e, record.stamp.s));
            for (_, cell) in cells.iter_mut() {
                cell.reads.retain(|record| !later(record));
                if cell.write.as_ref().is_some_and(|record| later(record)) {
                    cell.write = None;
                }
            }
        }
        if let Some(owed) = self.give_uncovered.remove(&occurrence) {
            let missing = owed.intersection(spans).intersection(&remaining);
            if !missing.is_empty() {
                return Err(Fault::Error(format!(
                    "give of {label} in {}: the Tile does not hold {missing} at its handoff's release (no usable covering permission segment, G1)",
                    self.label
                )));
            }
            let rest = owed.difference(spans);
            if !rest.is_empty() {
                self.give_uncovered.insert(occurrence, rest);
            }
        }
        let takes = takes.into_iter().map(|(take, _)| take).collect::<Vec<_>>();
        let giving = Arc::new(givers.clone());
        for (id, bytes, ..) in parts.iter().filter(|part| part.4 != PermKind::Write) {
            self.link_gives.entry(*id).or_default().push((bytes.clone(), Arc::clone(&giving)));
        }
        self.released(parts, &givers, coverage);
        // The handoff's givers are its own: a give of it whose giving warp reaches it later still has every one
        // (whether that warp's give was delivered before this release decides nothing).
        self.released_givers.insert(occurrence, givers.clone());
        if givers.is_empty() && matches!(coverage, Coverage::Thread) {
            let holds = self
                .holds
                .iter()
                .filter(|h| h.spans.overlaps_set(spans))
                .map(|h| format!("{} giving {:?}", h.label, h.giving.as_ref().map(|(occ, s)| (*occ, s.len()))))
                .collect::<Vec<_>>();
            return Err(Fault::Error(format!(
                "the give of {label} in {} has no giving lane (handoff {occurrence}; holds over the bytes: {})",
                self.label,
                if holds.is_empty() { "none".to_string() } else { holds.join(", ") }
            )));
        }
        // Bytes the instance still holds through another share (duplicate read shares): the committing thread's
        // work issued after this commit belongs to that share, which its own later give releases.
        let still = self.holds.covered_within(spans);
        let checked;
        let cells_checked = match coverage {
            Coverage::Commit { actor, epoch } if !still.is_empty() => {
                let later = |record: &Record| {
                    matches!(self.owners[record.stamp.p as usize], Owner::Actor(a) if a == *actor) && record.stamp.e > *epoch
                };
                checked = cells
                    .iter()
                    .map(|(bytes, cell)| {
                        if !bytes.difference(&still).is_empty() {
                            return (bytes.clone(), cell.clone());
                        }
                        let mut cell = cell.clone();
                        cell.reads.retain(|record| !later(record));
                        if cell.write.as_ref().is_some_and(|record| later(record)) {
                            cell.write = None;
                        }
                        (bytes.clone(), cell)
                    })
                    .collect::<Vec<_>>();
                &checked
            }
            _ => &cells,
        };
        let warnings = self.check_release(&latest_records(cells_checked), &takes, &givers, coverage, label, false)?;
        self.note_warnings(warnings);
        // Bytes the asynchronous operation accesses itself: after the threads' accesses, which its issue follows.
        let used = SpanSet::union_all(cells.iter().filter(|(_, cell)| cell.write.is_some() || !cell.reads.is_empty()).map(|(bytes, _)| bytes));
        let carried = carried.difference(&used);
        if !carried.is_empty() && !givers.iter().any(|g| g.releases) {
            return Err(Fault::Error(format!(
                "the give of {label} in {} does not happen after a thread's access of {carried} before its return to the launch: a target completion releases the asynchronous operation's accesses only",
                self.label
            )));
        }
        // Only the instance's thread arrivals release what its threads accessed.
        let thread = self.thread_accessed(&cells);
        Ok((self.proxy_tag(&cells, &givers, coverage), thread))
    }

    /// The bytes of `cells` the instance's threads accessed.
    fn thread_accessed(&self, cells: &[(SpanSet, Cell)]) -> SpanSet {
        let lane = |record: &Record| matches!(self.owners[record.stamp.p as usize], Owner::Lane(..));
        SpanSet::union_all(cells.iter().filter(|(_, cell)| cell.write.iter().chain(cell.reads.iter()).any(lane)).map(|(bytes, _)| bytes))
    }

    /// `Hold::carried` of the `chosen` holds, within `spans`.
    fn carried_in(&self, spans: &SpanSet, chosen: impl Fn(&Hold) -> bool) -> SpanSet {
        let mut carried = SpanSet::default();
        for hold in self.holds.overlapping_set(spans).into_iter().map(|slot| self.holds.get(slot)) {
            if !hold.carried.is_empty() && chosen(hold) {
                carried = carried.union(&hold.carried.intersection(&hold.spans).intersection(spans));
            }
        }
        carried
    }
}

/// The lanes `givers` joined the give `hold` is in.
fn gave(hold: &Hold, givers: &[Participant]) -> bool {
    hold.giving.as_ref().is_some_and(|(_, held)| held.iter().any(|s| givers.contains(&s.me)))
}

impl Instance {
    /// C1: a hold other lanes of the instance are giving is still these lanes' share, whether or not the other lanes'
    /// give was delivered first, while they have not joined that give and took part in the hold's take. A share only
    /// other lanes took is not theirs to take over (they give from a hold of their own).
    fn takes_over(&self, hold: &Hold, givers: &[Participant]) -> bool {
        let took = hold.take_key.is_some_and(|take| givers.iter().any(|&g| self.took(&[take], g)))
            || hold.take.as_ref().or(hold.root.as_ref()).is_some_and(|stamps| stamps.iter().any(|s| givers.contains(&s.p)));
        !gave(hold, givers) && took
    }
}

/// Adds one to the count of each byte of `bytes` in `layers` (layer k: the bytes counted at least k + 1 times), from
/// layer `from` (the bytes below it are counted already).
fn add_count(layers: &mut Vec<SpanSet>, bytes: &SpanSet, from: usize) {
    let mut carry = bytes.clone();
    let mut at = from;
    while !carry.is_empty() {
        if at == layers.len() {
            layers.push(SpanSet::default());
        }
        let both = carry.intersection(&layers[at]);
        layers[at] = layers[at].union(&carry);
        carry = both;
        at += 1;
    }
}
