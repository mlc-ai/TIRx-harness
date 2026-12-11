use super::*;

const PARALLEL_RELEASE_INSTANCES: usize = 8;

const PARALLEL_RELEASE_BYTES: usize = 16 << 20;

impl LaunchState {
    pub(super) fn giving_occurrence(&self, key: OccurrenceKey, label: String, event: (u64, EventKey), lanes: &[(usize, u8)]) -> Arc<Mutex<Occurrence>> {
        // An occurrence is one handoff: a Tile event joins only gives of the same key (a cluster Tile's CTAs give on
        // their own CTA's handoffs at one event).
        let event = (key, event.0, event.1);
        let mut events = self.give_events.stripe(&event);
        if let Some((occurrence, givers)) = events.get_mut(&event) {
            let open = !guard(occurrence).finalized;
            if open && lanes.iter().all(|lane| !givers.contains(lane)) {
                givers.extend(lanes.iter().copied());
                return Arc::clone(occurrence);
            }
        }
        let occurrence = self.new_occurrence(key, label);
        events.insert(event, (Arc::clone(&occurrence), lanes.iter().copied().collect()));
        occurrence
    }

    /// Listed for the late diagnostics only: a take finds its occurrence by
    /// binding, so released ones other than the init occurrence leave the list.
    pub(super) fn new_occurrence(&self, key: OccurrenceKey, label: String) -> Arc<Mutex<Occurrence>> {
        let _cost = prof::scope(prof::Term::Occurrence);
        Counters::add(&self.counters().occurrences, 1);
        let id = self.next_occurrence.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let occurrence = Arc::new(Mutex::new(Occurrence::new(id, key, label)));
        let mut occurrences = self.occurrences.stripe(&key);
        let list = occurrences.entry(key).or_default();
        // Finalized occurrences are dropped at doubling lengths: amortized
        // constant work per new occurrence however many stay unfinalized.
        if list.len().is_power_of_two() {
            list.retain(|o| { let o = guard(o); o.init || !o.finalized });
        }
        list.push(Arc::clone(&occurrence));
        occurrence
    }

    pub(super) fn root(&self, occurrence: &Arc<Mutex<Occurrence>>) -> Arc<Mutex<Occurrence>> {
        let mut current = Arc::clone(occurrence);
        loop {
            let next = guard(&current).forward.clone();
            match next {
                Some(next) => current = next,
                None => return current,
            }
        }
    }

    /// M-pos: a take needs every give that arrived on its generation. The
    /// caller holds the key's `placing` stripe.
    pub(super) fn bind_place(&self, begun: &Arc<Mutex<Occurrence>>, give: u64, binding: Binding) -> Result<(Arc<Mutex<Occurrence>>, bool), CheckFailure> {
        let _cost = prof::scope(prof::Term::Occurrence);
        let begun = self.root(begun);
        let begun_id = guard(&begun).id;
        let (key, label, accepts) = {
            let o = guard(&begun);
            (o.key, o.label.clone(), o.accepts(binding))
        };
        let home = self.give_homes.stripe(&give).get(&give).cloned().map(|home| self.root(&home));
        // The list is copied out so no occurrence lock is taken under the stripe (a take holds its occurrence while
        // it updates the taker's shadow).
        let list = self.by_generation.stripe(&binding).get(&binding).cloned().unwrap_or_default();
        let existing = list.iter().find(|o| guard(o).key == key).cloned().map(|o| self.root(&o));
        let (target, placed) = match (home, existing) {
            (Some(home), Some(other)) if !Arc::ptr_eq(&home, &other) => {
                self.merge(&home, &other)?;
                (home, false)
            }
            (Some(home), _) => (home, false),
            (None, Some(other)) => (other, true),
            (None, None) => (if accepts { begun } else { self.new_occurrence(key, label) }, true),
        };
        {
            let o = guard(&target);
            if o.finalized {
                return Err(self.diagnostics.error(format!(
                    "a give binds generation {binding:?} of {} after that handoff released (give {give}, handoff {}, gives {:?})",
                    o.label,
                    o.id,
                    o.gives.iter().map(|g| (g.entry.id, g.pieces.len())).collect::<Vec<_>>()
                )));
            }
        }
        if placed {
            self.give_homes.stripe(&give).insert(give, Arc::clone(&target));
            guard(&target).placed.insert(give);
        }
        let mut index = self.by_generation.stripe(&binding);
        let list = index.entry(binding).or_default();
        if !list.iter().any(|o| Arc::ptr_eq(o, &target)) {
            list.push(Arc::clone(&target));
        }
        {
            let mut o = guard(&target);
            o.note(|| format!("bind_place give {give} gen {} begun {begun_id} placed {placed}", binding.1));
        }
        Ok((target, placed))
    }

    pub(super) fn adopt<'a>(&self, begun: &Arc<Mutex<Occurrence>>, home: &Arc<Mutex<Occurrence>>, give: u64, groups: impl Iterator<Item = (&'a Entry, &'a [Piece])>) {
        if Arc::ptr_eq(begun, home) {
            return;
        }
        let from = guard(begun).id;
        let to = guard(home).id;
        for (entry, pieces) in groups {
            let spans = Piece::spans_of(pieces);
            lock(&entry.instance).retarget_give(from, to, &spans);
        }
        let moving = {
            let mut o = guard(begun);
            let (moving, staying): (Vec<_>, Vec<_>) = std::mem::take(&mut o.pending_targets).into_iter().partition(|t| t.give == give);
            o.pending_targets = staying;
            moving
        };
        for target in &moving {
            let spans = Piece::spans_of(&target.pieces);
            lock(&target.entry.instance).retarget_give(from, to, &spans);
            let mut index = self.awaiting_target.stripe(&(target.entry.id, target.warp));
            let list = index.entry((target.entry.id, target.warp)).or_default();
            if !list.iter().any(|o| Arc::ptr_eq(o, home)) {
                list.push(Arc::clone(home));
            }
        }
        guard(home).pending_targets.extend(moving);
    }

    /// Both must be unreleased. The caller holds the key's `placing` stripe.
    pub(super) fn merge(&self, into: &Arc<Mutex<Occurrence>>, from: &Arc<Mutex<Occurrence>>) -> Result<(), CheckFailure> {
        let (mut a, mut b) = if (Arc::as_ptr(into) as usize) < (Arc::as_ptr(from) as usize) {
            let a = guard(into);
            let b = guard(from);
            (a, b)
        } else {
            let b = guard(from);
            let a = guard(into);
            (a, b)
        };
        if a.finalized || b.finalized {
            return Err(self.diagnostics.incomplete(format!(
                "a give binds the generations of {} and {}, one of which already released (not supported yet)",
                a.label, b.label
            )));
        }
        let (from_id, to_id) = (b.id, a.id);
        // Under `into`'s lock, so its release finds the moved holds.
        for give in &b.gives {
            let spans = Piece::spans_of(&give.pieces);
            lock(&give.entry.instance).retarget_give(from_id, to_id, &spans);
        }
        for take in &b.pending_takes {
            lock(&take.entry.instance).retarget_pending(from_id, to_id);
        }
        let mut awaiting = Vec::new();
        for target in &b.pending_targets {
            let spans = Piece::spans_of(&target.pieces);
            lock(&target.entry.instance).retarget_give(from_id, to_id, &spans);
            awaiting.push((target.entry.id, target.warp));
        }
        let bindings = b.bindings.clone();
        a.absorb(&mut b);
        b.forward = Some(Arc::clone(into));
        drop(a);
        drop(b);
        for binding in bindings {
            let mut index = self.by_generation.stripe(&binding);
            let list = index.entry(binding).or_default();
            list.retain(|o| !Arc::ptr_eq(o, from));
            if !list.iter().any(|o| Arc::ptr_eq(o, into)) {
                list.push(Arc::clone(into));
            }
        }
        for key in awaiting {
            let mut index = self.awaiting_target.stripe(&key);
            let list = index.entry(key).or_default();
            if !list.iter().any(|o| Arc::ptr_eq(o, into)) {
                list.push(Arc::clone(into));
            }
        }
        Ok(())
    }

    pub(super) fn bound_occurrence(&self, key: OccurrenceKey, binding: Binding) -> Option<Arc<Mutex<Occurrence>>> {
        let list = self.by_generation.stripe(&binding).get(&binding)?.clone();
        list.iter().find(|o| guard(o).key == key).cloned().map(|o| self.root(&o))
    }

    /// The init occurrence is always first in its list.
    pub(super) fn init_occurrence(&self, key: OccurrenceKey) -> Option<Arc<Mutex<Occurrence>>> {
        let occurrences = self.occurrences.stripe(&key);
        occurrences.get(&key)?.first().filter(|o| guard(o).init).cloned()
    }

    /// The launch's init give is an event at the launch's start that emits no
    /// instruction, so a take may reach it before the thread that declares it:
    /// `taker` names such a take, and `finish` reports the occurrence unless an
    /// init give declares it.
    pub(super) fn init_root(&self, key: OccurrenceKey, label: &str, taker: Option<&str>) -> Arc<Mutex<Occurrence>> {
        let mut occurrences = self.occurrences.stripe(&key);
        let list = occurrences.entry(key).or_default();
        let occurrence = match list.iter().find(|o| guard(o).init) {
            Some(existing) => Arc::clone(existing),
            None => {
                Counters::add(&self.counters().occurrences, 1);
                let id = self.next_occurrence.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let mut occurrence = Occurrence::new(id, key, label.to_string());
                occurrence.init = true;
                occurrence.finalized = true;
                let occurrence = Arc::new(Mutex::new(occurrence));
                list.insert(0, Arc::clone(&occurrence));
                if let Some(taker) = taker {
                    timed(&self.undeclared_init, &GLOBAL_LOCK_WAIT_US).insert(key, taker.to_string());
                }
                return occurrence;
            }
        };
        if taker.is_none() {
            timed(&self.undeclared_init, &GLOBAL_LOCK_WAIT_US).remove(&key);
        }
        occurrence
    }

    /// Instances are independent, so a large release runs its instances on
    /// several threads; one instance's gives stay in the order of `released`
    /// on one thread.
    #[allow(clippy::type_complexity)]
    /// `arrivals`: every thread give of the handoff, by instance (its release follows them all).
    fn finish_gives(
        &self,
        occurrence: u64,
        released: &[(cert::Give, SpanSet, String)],
        arrivals: &[(u64, (usize, WarpMask, u64))],
    ) -> Vec<Result<(intra::ProxyTags, intra::Appends, SpanSet), CheckFailure>> {
        let finish = |(give, spans, label): &(cert::Give, SpanSet, String)| {
            let others = arrivals.iter().filter(|(id, _)| *id != give.entry.id).map(|(_, arrival)| *arrival).collect::<Vec<_>>();
            let mut instance = lock(&give.entry.instance);
            let (tag, thread) = instance.finish_give(occurrence, spans, &give.coverage, label, &others).map_err(|fault| self.fault(fault))?;
            Ok((tag, instance.take_append_writes(Some(spans)), thread))
        };
        let mut groups: Vec<(u64, Vec<usize>)> = Vec::new();
        for (index, (give, _, _)) in released.iter().enumerate() {
            match groups.iter_mut().find(|(id, _)| *id == give.entry.id) {
                Some((_, members)) => members.push(index),
                None => groups.push((give.entry.id, vec![index])),
            }
        }
        let bytes: usize = released.iter().map(|(_, spans, _)| spans.bytes()).sum();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16).min(groups.len());
        if groups.len() < PARALLEL_RELEASE_INSTANCES || bytes < PARALLEL_RELEASE_BYTES || threads < 2 {
            return released.iter().map(finish).collect();
        }
        let slots = released.iter().map(|_| Mutex::new(None)).collect::<Vec<_>>();
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| loop {
                    let group = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((_, members)) = groups.get(group) else { break };
                    for &index in members {
                        *guard(&slots[index]) = Some(finish(&released[index]));
                    }
                });
            }
        });
        slots.into_iter().map(|slot| slot.into_inner().unwrap_or_else(|p| p.into_inner()).expect("released")).collect()
    }

    pub(super) fn finalize_if_ready(&self, occurrence_ref: &Arc<Mutex<Occurrence>>) -> Result<(), CheckFailure> {
        let _cost = prof::scope(prof::Term::Occurrence);
        let mut occurrence = guard(occurrence_ref);
        if let Some(next) = occurrence.forward.clone() {
            drop(occurrence);
            return self.finalize_if_ready(&next);
        }
        for binding in occurrence.bindings.clone() {
            if self.completed_generations.contains(&binding) {
                occurrence.completed.insert(binding);
            }
        }
        if occurrence.finalized || !occurrence.ready() {
            return Ok(());
        }
        let occurrence_id = occurrence.id;
        // Deduplicated by bytes, not by the pieces' labels: a cluster-scope instance gives the same buffer of each
        // CTA under one label.
        let mut done = BTreeSet::new();
        let unique = occurrence
            .gives
            .iter()
            .enumerate()
            .filter(|(_, give)| {
                !give.pieces.is_empty()
                    && done.insert((give.entry.id, give.pieces.iter().map(|p| p.spans.clone()).collect::<Vec<_>>()))
            })
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        // A give whose giving warp reaches it later releases when it joins.
        let mut released = Vec::new();
        for &index in &unique {
            if occurrence.gives[index].released {
                continue;
            }
            occurrence.gives[index].released = true;
            let give = occurrence.gives[index].clone();
            let spans = Piece::spans_of(&give.pieces);
            let label = give.pieces.iter().map(|p| p.label.as_ref()).collect::<Vec<_>>().join(", ");
            // An instance's thread gives into one handoff release together: their lists may differ per lane yet
            // share pieces, and one release ends the instance's history of all their bytes.
            let merged = matches!(give.coverage, intra::Coverage::Thread).then(|| {
                released.iter_mut().find(|(g, _, _): &&mut (cert::Give, SpanSet, String)| {
                    g.entry.id == give.entry.id && matches!(g.coverage, intra::Coverage::Thread)
                })
            }).flatten();
            match merged {
                Some((_, all, labels)) => {
                    *all = all.union(&spans);
                    labels.push_str(", ");
                    labels.push_str(&label);
                }
                None => released.push((give, spans, label)),
            }
        }
        // A give and its take belong to different Tile occurrences: a give whose release comes after its own
        // instance's take of the bytes (a target completion, say) is checked here.
        for (give, _, label) in &released {
            if let Some((_, _, taken)) = occurrence.takes.iter().find(|(i, _, _)| *i == give.entry.id) {
                let instance = lock(&give.entry.instance).label.clone();
                return Err(self.diagnostics.error(super::link::self_handoff(taken, &occurrence.label, label, &instance)));
            }
        }
        let arrivals = occurrence.gives.iter().filter_map(|give| give.arrival.map(|arrival| (give.entry.id, arrival))).collect::<Vec<_>>();
        for (result, (give, _, _)) in self.finish_gives(occurrence_id, &released, &arrivals).into_iter().zip(&released) {
            let (tag, appended, thread) = result?;
            self.inter.append_written(give.entry.id, &appended).map_err(|e| self.diagnostics.error(e))?;
            occurrence.tag.merge(&tag);
            if !thread.is_empty() {
                occurrence.thread_bytes.push((give.entry.id, thread));
            }
        }
        // The takers need every give: wait for payloads no give claimed yet,
        // and for arrivals whose hooks have not recorded them yet.
        {
            let unclaimed = timed(&self.unclaimed, &UNCLAIMED_LOCK_WAIT_US);
            if occurrence.bindings.iter().any(|binding| unclaimed.pending(binding)) {
                return Ok(());
            }
        }
        if !occurrence.bindings.iter().all(|binding| self.arrivals_recorded(binding)) {
            return Ok(());
        }
        let gives = unique.iter().map(|&index| occurrence.gives[index].clone()).collect::<Vec<_>>();
        // The share accounting of a give follows its instance's own takes of
        // those bytes, which may still be settling.
        for give in &gives {
            // Check and register under the instance lock: `settle_take` clears
            // the take under it before the waiting gives are retried.
            let mut instance = lock(&give.entry.instance);
            if instance.give_waits(occurrence_id) {
                let mut blocked = timed(&self.blocked_gives, &GLOBAL_LOCK_WAIT_US);
                let list = blocked.entry(give.entry.id).or_default();
                if !list.iter().any(|o| Arc::ptr_eq(o, occurrence_ref)) {
                    list.push(Arc::clone(occurrence_ref));
                }
                return Ok(());
            }
        }
        occurrence.finalized = true;
        {
            let completed = occurrence.completed.len();
            let gives = occurrence.gives.len();
            occurrence.note(|| format!("finalize with {gives} gives, {completed} completed"));
        }
        for give in std::mem::take(&mut occurrence.placed) {
            self.give_homes.stripe(&give).remove(&give);
        }
        // A give record (one per warp) counts its pieces per lane: bytes named by different lanes are one claim,
        // repeated entries of one lane are distinct shares. The records of one give site release each of their
        // bytes as often as the record naming it most often does, and their further namings while the instance
        // still holds a share: one collective take gave the instance one share, separate takes a share each.
        let mut releases: Vec<(u64, Piece, usize, usize)> = Vec::new();
        let mut site_slots: BTreeMap<(u64, u64, u8, String), usize> = BTreeMap::new();
        for give in &gives {
            let mut record: BTreeMap<(u8, String), (usize, usize)> = BTreeMap::new();
            for (index, piece) in give.pieces.iter().enumerate() {
                let bytes = piece.spans.iter().map(|span| span.to_string()).collect::<Vec<_>>().join(",");
                record.entry((piece.kind as u8, bytes)).or_insert((0, index)).0 += 1;
            }
            for ((kind, bytes), (count, index)) in record {
                if give.site == 0 {
                    releases.push((give.entry.id, give.pieces[index].clone(), count, count));
                    continue;
                }
                match site_slots.get(&(give.entry.id, give.site, kind, bytes.clone())) {
                    Some(&slot) => {
                        let (_, _, most, total) = &mut releases[slot];
                        *most = (*most).max(count);
                        *total += count;
                    }
                    None => {
                        site_slots.insert((give.entry.id, give.site, kind, bytes), releases.len());
                        releases.push((give.entry.id, give.pieces[index].clone(), count, count));
                    }
                }
            }
        }
        for (instance, piece, most, total) in &releases {
            for round in 0..*total {
                self.inter
                    .occurrence_give(*instance, occurrence_id, piece.kind, &piece.spans, &piece.label, round >= *most)
                    .map_err(|e| {
                        let label = self.router.label_of(*instance).map(|l| l.to_string()).unwrap_or_default();
                        self.diagnostics.error(format!("{e} in {label} ({})", occurrence.label))
                    })?;
            }
        }
        for (_, piece, _, _) in &releases {
            self.inter.occurrence_placed(occurrence_id, &piece.spans);
        }
        for give in &gives {
            lock(&give.entry.instance).give_placed(occurrence_id);
        }
        let (settled, resumed) = self.settle_takes(&mut occurrence)?;
        drop(occurrence);
        self.resume_takes(resumed)?;
        self.retry_blocked(settled)
    }

    /// Takes of these instances settled: the gives that waited for them (`give_waits`) try again, whichever kind of
    /// take settled (a handoff's, or a Launcher take behind a deferred return).
    pub(super) fn retry_blocked(&self, instances: Vec<u64>) -> Result<(), CheckFailure> {
        for instance in instances {
            let waiting = timed(&self.blocked_gives, &GLOBAL_LOCK_WAIT_US).remove(&instance).unwrap_or_default();
            for blocked in waiting {
                self.finalize_if_ready(&blocked)?;
            }
        }
        Ok(())
    }

    /// Also returns the deferred Launcher takes the settled takes' deposits freed (`resume_takes`).
    fn settle_takes(&self, occurrence: &mut Occurrence) -> Result<(Vec<u64>, Vec<DeferredTake>), CheckFailure> {
        let _cost = prof::scope(prof::Term::Occurrence);
        let mut settled = Vec::new();
        let mut resumed = Vec::new();
        for take in std::mem::take(&mut occurrence.pending_takes) {
            let mut instance = lock(&take.entry.instance);
            for warning in occurrence
                .check_take(&ScopeCheck { taker_cta: take.taker_cta, wait: &take.wait, pieces: &take.pieces })
                .map_err(|e| self.diagnostics.error(format!("{e} in {}", instance.label)))?
            {
                self.note(intra::SCOPE_CTA, || format!("{warning} in {}", instance.label));
            }
            let mut epoch = 0;
            for piece in &take.pieces {
                let taken = instance
                    .check_collected(piece.kind, &piece.spans, &piece.label)
                    .and_then(|()| self.inter.occurrence_take(take.entry.id, &[occurrence.id], piece.kind, &piece.spans, &piece.label, take.site))
                    .map_err(|e| self.diagnostics.error(format!("{} in {}", self.name_tiles(e), instance.label)))?;
                epoch = epoch.max(taken);
            }
            instance.settle_epoch(take.pending, epoch);
            instance.settle_take(take.pending, &occurrence.tag).map_err(|fault| self.fault(fault))?;
            resumed.extend(self.land_deposits(take.entry.id, &instance, &occurrence.tag)?);
            settled.push(take.entry.id);
        }
        Ok((settled, resumed))
    }
}
