//! The Counter link protocol: impl-contracts §2, §5 and §8.

use super::*;

fn publication_value(raw: u64, bytes: usize, unsigned: bool) -> Result<i64, String> {
    match (unsigned, bytes) {
        (true, 4) => Ok(raw as u32 as i64),
        (true, _) => Err("unsigned EQ publication requires one uint32 word".into()),
        (false, 4) => Ok(raw as u32 as i32 as i64),
        (false, 8) => Ok(raw as i64),
        _ => Err("publication Counter requires one signed 32- or 64-bit word".into()),
    }
}

impl LaunchState {
    pub(super) fn counter_access(&self, batch: &PhysicalAccessBatch) -> Result<bool, CheckFailure> {
        let _cost = prof::scope(prof::Term::Counter);
        let warp = batch.operation().id().global_warp_id();
        let scope_info = self.scopes.slot(warp).as_ref().and_then(|scope| {
            (scope.marker.contract() == Some(Contract::Counter)).then(|| {
                (scope.marker.clone(), scope.give.as_ref().map(|g| Arc::clone(&g.occurrence)))
            })
        });
        let Some((marker, occurrence)) = scope_info else {
            // C-excl: a word of a Counter link's resource that a protocol operation uses. Its operations may be
            // delivered after this access: the access is kept and checked when one registers the word.
            if batch.logical_access().is_some_and(|logical| self.counter_resources.contains(&logical.resource())) {
                let mut words = guard(&self.counter_words);
                for span in batch.lanes().iter().flat_map(|l| l.footprint().spans().iter().copied()) {
                    if words.0.contains(&span) {
                        return Err(self.diagnostics.error(format!("warp {warp} accesses a Counter word outside its protocol (C-excl)")));
                    }
                    words.1.entry(span).or_insert(warp);
                }
            }
            return Ok(false);
        };
        let kind = batch.descriptor().kind();
        let link = marker.link().unwrap_or(0);
        for access in batch.lanes() {
            let lane = access.provenance().lane();
            let [span] = access.footprint().spans() else {
                return Err(self.diagnostics.error("a Counter word access must be one aligned word"));
            };
            let word = marker.values().get(1).map_or(0, |v| v[lane]);
            let value = batch.declared_value_for_lane(lane);
            let label = format!("Counter link {link} word {word}");
            let addressed = batch.logical_access().is_some_and(|logical| {
                logical.coordinates().len() == 1
                    && marker.resources().contains(&logical.resource())
                    && logical.coordinates()[0][lane] == word
            });
            if !addressed {
                return Err(self.diagnostics.error(format!(
                    "{label}: the operation does not address the link's declared Counter word"
                )));
            }
            let mut words = self.words_of(span);
            let registered = self.word_ids.waited_read().get(&(link, word)).copied();
            if registered.is_some_and(|known| known != *span) {
                return Err(self.diagnostics.error(format!("{label}: the operation addresses another word")));
            }
            if registered.is_none() {
                let mut known = guard(&self.counter_words);
                known.0.insert(*span);
                if let Some(other) = known.1.get(span) {
                    return Err(self.diagnostics.error(format!("warp {other} accesses a Counter word outside its protocol (C-excl)")));
                }
                drop(known);
                let log = self.register_word(&mut words, link, word, *span);
                log.launch = self.launch_word(span);
            }
            let log = words.logs.get_mut(span).expect("registered");
            match (marker.kind(), kind, marker.counter_kind()) {
                (MarkerKind::ContractEnter, crate::PhysicalAccessKind::Write, Some(CounterKind::Publication { ge, unsigned })) => {
                    let Some(occurrence) = &occurrence else {
                        return Err(self.diagnostics.error(format!("{label}: a publication store outside a give (P-excl)")));
                    };
                    let semantics = batch.descriptor().memory_semantics();
                    if !semantics.order().has_release() || semantics.scope().is_none_or(|s| s < MemoryScope::Gpu) {
                        return Err(self.diagnostics.error(format!("{label}: a publication give must be a GPU-scope release store")));
                    }
                    if batch.lanes().len() != 1 {
                        return Err(self.diagnostics.error(format!("{label}: P-writer: a publication give is one thread's store")));
                    }
                    let raw = value.ok_or_else(|| self.diagnostics.error(format!("{label}: the publication store has no observed value")))?;
                    let published = publication_value(raw, span.byte_len(), unsigned).map_err(|e| self.diagnostics.error(format!("{label}: {e}")))?;
                    let target = marker.values().get(2).map_or(0, |v| v[lane]);
                    if published != target {
                        return Err(self.diagnostics.error(format!("{label}: the publication store wrote {published}, but its declared value is {target}")));
                    }
                    let occurrence_id = guard(occurrence).id;
                    let index = log
                        .publish(raw, published, ge, occurrence_id, warp, lane)
                        .map_err(|e| self.diagnostics.error(format!("{label}: {e}")))?;
                    words.observe(*span, warp, lane, index);
                    drop(words);
                    let b = SyncObject::Word(*span);
                    // The store is the release: its handoff completes at once.
                    self.bind_give(warp, b, target as u64, Release::Generic { scope: MemoryScope::Gpu }, &[], lane_mask(lane))?;
                    self.complete((b, target as u64))?;
                    return Ok(true);
                }
                (MarkerKind::ContractEnter, crate::PhysicalAccessKind::Write, _) if marker.completion() == Some(Completion::Thread) && marker.values().len() == 2 => {
                    // init(at=word): the reset store.
                    let value = value.ok_or_else(|| self.diagnostics.error(format!("{label}: the reset store has no observed value")))?;
                    if !batch.descriptor().memory_semantics().order().is_strong()
                        || batch.descriptor().memory_semantics().scope().is_none_or(|s| s < MemoryScope::Gpu)
                    {
                        return Err(self.diagnostics.error(format!("{label}: Counter init requires a GPU-scope strong zero store (C-reset)")));
                    }
                    let begins = log.begins_segment();
                    drop(words);
                    let word = Span::new(PhysicalAccessSpace::Global, *span);
                    let entry = self.instance_of(warp, lane);
                    let pos = self.word_event_pos(warp, lane_mask(lane));
                    // A W on the word is the reset's evidence for the shares after it (C-reset-order); a reset
                    // beginning its segment under one is a write under it.
                    let (intra, epoch) = {
                        let mut instance = lock(&entry.instance);
                        let cta = self.cta(warp) as u16;
                        if begins && instance.holds_write(&word) {
                            let stamp = instance
                                .word_event(warp, lane, &word, true, "Counter reset", cta)
                                .map_err(|fault| self.fault(fault))?;
                            drop(instance);
                            let epoch = self.inter.epoch(&word).ok_or_else(|| {
                                self.diagnostics.error(format!("C-reset-order: the reset of {label} beginning its counting segment is not under a W permission on the word"))
                            })?;
                            (Some(stamp), Some(epoch))
                        } else {
                            match (!begins).then(|| instance.word_event(warp, lane, &word, true, "Counter reset", cta).ok()).flatten() {
                                Some(stamp) => {
                                    drop(instance);
                                    (Some(stamp), self.inter.epoch(&word))
                                }
                                None => (instance.word_stamp(warp, lane), None),
                            }
                        }
                    };
                    let event = counter::WordEvent { warp, mask: lane_mask(lane), pos, instance: entry.id, intra };
                    let again = self.scopes.slot(warp).as_mut().is_some_and(|scope| {
                        let again = scope.resets.contains(&(lane, *span));
                        scope.resets.push((lane, *span));
                        again
                    });
                    if again {
                        return Err(self.diagnostics.error(format!(
                            "{label}: a Counter reset makes exactly one zero store per declared lane; warp {warp} lane {lane} stores the word twice (C-reset)"
                        )));
                    }
                    // Whether the resetting lane is ordered after each take of the segment, looked up outside the
                    // word's lock; a take delivered since counts as unordered.
                    let takes = self.words_of(span).logs.get(span).map(|log| log.ending_takes().to_vec()).unwrap_or_default();
                    let known = takes.iter().map(|take| self.word_ordered_after(warp, lane, &entry, &take.event)).collect::<Vec<_>>();
                    let mut words = self.words_of(span);
                    let log = words.logs.get_mut(span).expect("registered");
                    log.reset(value, lane, &label, counter::Reset { event, epoch }, &known).map_err(|e| self.diagnostics.error(e))?;
                }
                (MarkerKind::ContractEnter, crate::PhysicalAccessKind::AtomicReadModifyWrite, Some(CounterKind::Sense)) => {
                    let Some(occurrence) = &occurrence else {
                        return Err(self.diagnostics.error(format!("{label}: an RMW outside a give (S-excl)")));
                    };
                    let semantics = batch.descriptor().memory_semantics();
                    if !semantics.order().has_release() || semantics.scope().is_none_or(|s| s < MemoryScope::Gpu) {
                        return Err(self.diagnostics.error(format!("{label}: a sense give must be a GPU-scope release RMW")));
                    }
                    let value = value.ok_or_else(|| self.diagnostics.error(format!("{label}: the give's RMW has no observed value")))?;
                    let round = marker.values()[0][lane];
                    let givers = marker.values().get(2).map_or(1, |v| v[lane]) as u64;
                    let occurrence_id = guard(occurrence).id;
                    let completes = log
                        .sense_give(value, round, givers, occurrence_id, warp, lane)
                        .map_err(|e| self.diagnostics.error(format!("{label}: {e}")))?;
                    guard(&self.sense_last[warp]).insert(lane, (*span, round));
                    let index = log.writes.len() - 1;
                    let start = log.segment_start();
                    words.observe(*span, warp, lane, index);
                    drop(words);
                    self.counter_release(*span, warp, index, start)?;
                    let b = SyncObject::Word(*span);
                    self.bind_give(warp, b, round as u64, Release::Generic { scope: MemoryScope::Gpu }, &[], lane_mask(lane))?;
                    if completes {
                        self.complete((b, round as u64))?;
                    }
                }
                (MarkerKind::ContractEnter, crate::PhysicalAccessKind::AtomicReadModifyWrite, _) => {
                    let Some(occurrence) = &occurrence else {
                        return Err(self.diagnostics.error(format!("{label}: an RMW outside a give (C-excl)")));
                    };
                    let semantics = batch.descriptor().memory_semantics();
                    if !semantics.order().has_release() || semantics.scope().is_none_or(|s| s < MemoryScope::Gpu) {
                        return Err(self.diagnostics.error(format!("{label}: a Counter give must be a GPU-scope release RMW")));
                    }
                    let value = value.ok_or_else(|| self.diagnostics.error(format!("{label}: the give's RMW has no observed value")))?;
                    let target = marker.values().get(2).map_or(0, |v| v[lane]) as u64;
                    let weight = marker.values().get(3).map_or(1, |v| v[lane]) as u64;
                    let occurrence_id = guard(occurrence).id;
                    if !log.segment_resets.is_empty() {
                        // The lane's own give or acquired give of the segment is ordered after the reset.
                        let start = log.segment_start();
                        let resets = log.segment_resets.clone();
                        let observed = words.observed.get(&(*span, warp, lane)).is_some_and(|&index| index >= start);
                        drop(words);
                        for reset in &resets {
                            self.after_reset(warp, lane, span, reset, observed, &format!("the give to {label}"))?;
                        }
                        words = self.words_of(span);
                    }
                    let log = words.logs.get_mut(span).expect("registered");
                    let index = log.give(value, weight, occurrence_id, warp, lane).map_err(|e| self.diagnostics.error(format!("{label}: {e} (warp {warp} lane {lane})")))?;
                    let start = log.segment_start();
                    words.observe(*span, warp, lane, index);
                    let b = SyncObject::Word(*span);
                    words.wait_for(*span, target, occurrence_id);
                    let reached = words.reached(*span, value);
                    drop(words);
                    self.counter_release(*span, warp, index, start)?;
                    // A share of the word this give hands over covers its RMW too: the RMW is the give's release.
                    let share = self.word_share(warp, lane, span, false).or_else(|| self.gives_word(warp, lane, span));
                    if let Some(log) = self.words_of(span).logs.get_mut(span) {
                        log.note_share(share);
                    }
                    self.bind_give(warp, b, target, Release::Generic { scope: MemoryScope::Gpu }, &[], lane_mask(lane))?;
                    for target in reached {
                        self.complete((b, target))?;
                    }
                }
                _ => {
                    return Err(self.diagnostics.error(format!(
                        "{label}: {kind} inside a Counter {:?} is not part of its protocol (C-excl)",
                        marker.kind()
                    )));
                }
            }
        }
        Ok(true)
    }

    fn register_word<'w>(&self, words: &'w mut counter::Words, link: u64, word: i64, span: PhysicalByteSpan) -> &'w mut counter::WordLog {
        words.register(span);
        self.word_ids.waited_write().insert((link, word), span);
        let log = words.logs.get_mut(&span).expect("registered");
        if let Some(value) = timed(&self.declared_launch, &GLOBAL_LOCK_WAIT_US).get(&(link, word)) {
            log.declared = Some(*value);
        }
        log
    }

    /// C-reset-order: an event of `warp`'s `lane` on the word follows the reset that began its counting segment.
    /// `observed`: the lane observed a write of the segment, its own give or one an earlier take of it acquired, which
    /// follows the reset. Otherwise the lane is ordered after the reset (`word_ordered_after`), or holds a share of the word
    /// from a later epoch than the reset's W, which exists only after the reset returned it.
    fn after_reset(&self, warp: usize, lane: usize, span: &crate::PhysicalByteSpan, reset: &counter::Reset, observed: bool, what: &str) -> Result<(), CheckFailure> {
        let entry = self.instance_of(warp, lane);
        if observed || self.word_ordered_after(warp, lane, &entry, &reset.event) {
            return Ok(());
        }
        let word = Span::new(PhysicalAccessSpace::Global, *span);
        lock(&entry.instance).word_event(warp, lane, &word, false, "Counter use", self.cta(warp) as u16).map_err(|fault| {
            self.fault(match fault {
                Fault::Error(e) => Fault::Error(format!("C-reset-order: {what} by warp {warp} lane {lane} needs a share of the word taken after its reset: {e}")),
                other => other,
            })
        })?;
        if reset.epoch.is_none_or(|epoch| self.inter.epoch(&word).is_none_or(|now| now <= epoch)) {
            return Err(self.diagnostics.error(format!(
                "C-reset-order: {what} by warp {warp} lane {lane} holds a share of the word from no later epoch than the reset that began its counting segment"
            )));
        }
        Ok(())
    }

    /// `warp`'s `lane`, in `entry`, is ordered after the word event `event`: it is one of the event's threads,
    /// follows it in their instance, or took a handoff that one of them released after it.
    pub(super) fn word_ordered_after(&self, warp: usize, lane: usize, entry: &Entry, event: &counter::WordEvent) -> bool {
        (event.warp == warp && event.mask.contains(lane))
            || self.knows(warp, lane, event)
            || (entry.id == event.instance && event.intra.is_some_and(|stamp| lock(&entry.instance).word_ordered(stamp, warp, lane)))
    }

    fn knows(&self, warp: usize, lane: usize, event: &counter::WordEvent) -> bool {
        let key = (warp, lane as u8);
        let known = self.word_known.stripe(&key);
        known.get(&key).is_some_and(|facts| {
            event.mask.into_iter().any(|of| facts.get(&(event.warp, of as u8)).is_some_and(|&pos| pos >= event.pos))
        })
    }

    /// A word event of the lanes `mask` of `warp`: its position among the warp's word events.
    pub(super) fn word_event_pos(&self, warp: usize, mask: WarpMask) -> u32 {
        use std::sync::atomic::Ordering::SeqCst;
        self.word_lanes[warp].fetch_or(mask.bits(), SeqCst);
        self.word_pos[warp].fetch_add(1, SeqCst) + 1
    }

    /// What a release by the lanes `lanes` of `warp` carries: each lane that made a word event, with its warp's
    /// count of word events so far.
    pub(super) fn word_facts(&self, warp: usize, lanes: WarpMask) -> Vec<(usize, u8, u32)> {
        use std::sync::atomic::Ordering::SeqCst;
        let lanes = lanes.and(WarpMask(self.word_lanes[warp].load(SeqCst)));
        if lanes.is_empty() {
            return Vec::new();
        }
        let pos = self.word_pos[warp].load(SeqCst);
        lanes.into_iter().map(|lane| (warp, lane as u8, pos)).collect()
    }

    /// A take's acquire orders the releasing lanes' earlier word events before its lanes, within one cluster: the
    /// launch's order across clusters is the shares'.
    pub(super) fn learn_word_facts(&self, warp: usize, mask: WarpMask, facts: &[(usize, u8, u32)]) {
        let cluster = self.topology.cluster_id_for_warp(warp);
        let facts = facts.iter().filter(|(of, _, _)| self.topology.cluster_id_for_warp(*of) == cluster).collect::<Vec<_>>();
        if facts.is_empty() {
            return;
        }
        for lane in mask {
            let key = (warp, lane as u8);
            let mut known = self.word_known.stripe(&key);
            let known = known.entry(key).or_default();
            for &&(of, of_lane, pos) in &facts {
                let slot = known.entry((of, of_lane)).or_insert(pos);
                *slot = (*slot).max(pos);
            }
        }
    }

    /// As `learn_word_facts`: a take's acquire orders the releasing lanes' earlier proxy fences before its lanes,
    /// within one cluster (B-later-fence).
    pub(super) fn learn_fence_facts(&self, warp: usize, mask: WarpMask, facts: &[intra::FenceFact]) {
        let cluster = self.topology.cluster_id_for_warp(warp);
        let facts = facts
            .iter()
            .filter(|(of, _, _, _)| self.topology.cluster_id_for_warp(*of as usize) == cluster)
            .copied()
            .collect::<Vec<_>>();
        self.router.fences.learn(warp, mask, &facts);
    }

    fn word_share(&self, warp: usize, lane: usize, span: &crate::PhysicalByteSpan, reset: bool) -> Option<u32> {
        let word = Span::new(PhysicalAccessSpace::Global, *span);
        let (groups, _) = self.router.current(warp, lane_mask(lane));
        let entry = groups.into_iter().next()?.entry;
        let held = lock(&entry.instance).word_event(warp, lane, &word, reset, "Counter use", self.cta(warp) as u16).is_ok();
        held.then(|| self.inter.epoch(&word)).flatten()
    }

    /// The epoch of a share of the word that the give in progress by `warp`'s `lane` hands over.
    fn gives_word(&self, warp: usize, lane: usize, span: &crate::PhysicalByteSpan) -> Option<u32> {
        let word = Span::new(PhysicalAccessSpace::Global, *span);
        let gives = self.scopes.slot(warp).as_ref().and_then(|scope| scope.give.as_ref()).is_some_and(|give| {
            give.groups.iter().any(|(_, mask, pieces)| mask.contains(lane) && pieces.iter().any(|piece| piece.spans.covers(&word)))
        });
        gives.then(|| self.inter.epoch(&word)).flatten()
    }

    /// Each entry joins the previous one: the gives' RMWs extend a release
    /// sequence on the word (PTX memory model).
    fn counter_release(&self, span: crate::PhysicalByteSpan, warp: usize, index: usize, start: usize) -> Result<(), CheckFailure> {
        let _cost = prof::scope(prof::Term::Counter);
        let cluster = self.topology.cluster_id_for_warp(warp).unwrap_or(0);
        let mut stamp = self.generation(warp).stamp(warp).map_err(|e| self.diagnostics.error(e))?;
        let mut clocks = self.counter_clocks.stripe(&(span, cluster));
        let entries = clocks.entry((span, cluster)).or_default();
        if entries.last().is_some_and(|(last, _)| *last < start) {
            entries.clear();
        }
        if let Some((_, previous)) = entries.last() {
            stamp.merge(previous);
        }
        entries.push((index, stamp));
        Ok(())
    }

    /// M-gen and M-life read execution order from the generation clocks.
    fn counter_acquire(&self, span: crate::PhysicalByteSpan, warp: usize, index: usize) -> Result<(), CheckFailure> {
        let _cost = prof::scope(prof::Term::Counter);
        let cluster = self.topology.cluster_id_for_warp(warp).unwrap_or(0);
        let stamp = {
            let clocks = self.counter_clocks.stripe(&(span, cluster));
            let Some(entries) = clocks.get(&(span, cluster)) else { return Ok(()) };
            let at = entries.partition_point(|(i, _)| *i <= index);
            match at.checked_sub(1) {
                Some(position) => entries[position].1.clone(),
                None => return Ok(()),
            }
        };
        self.generation(warp).acquire_stamp(warp, &stamp).map_err(|e| self.diagnostics.error(e))
    }

    pub(super) fn counter_take(&self, operation: &OperationContext, marker: &MkMarkerEffect, scope: Scope) -> Result<(), CheckFailure> {
        let _cost = prof::scope(prof::Term::Counter);
        let warp = operation.id().global_warp_id();
        let mask = operation.active_mask();
        let lane = mask.first().unwrap_or(0);
        let Some((span, plan)) = scope.word_wait else {
            return Err(self.diagnostics.error(format!("Counter take by warp {warp} did not execute its wait")));
        };
        let link = marker.link().unwrap_or(0);
        let word = marker.values().get(1).map_or(0, |v| v[lane]);
        let target = marker.values().get(2).map_or(0, |v| v[lane]);
        let label = format!("Counter link {link} word {word} target {target}");
        {
            let mut words = self.words_of(&span);
            let registered = self.word_ids.waited_read().get(&(link, word)).copied();
            match registered {
                Some(known) if known != span => {
                    return Err(self.diagnostics.error(format!("{label}: the take waits on another word")));
                }
                Some(_) => {}
                None => {
                    self.register_word(&mut words, link, word, span);
                }
            }
            let log = words.logs.get_mut(&span).expect("registered");
            log.launch = log.launch.or(plan.launch_value());
            if let (Some(declared), Some(launch)) = (log.declared, plan.launch_value()) {
                if declared != launch {
                    return Err(self.diagnostics.error(format!(
                        "{label}: the word's launch value is {launch}, but the protocol declares {declared} (C-launch)"
                    )));
                }
            }
        }
        match marker.counter_kind() {
            Some(CounterKind::Sense) => return self.sense_take(operation, marker, span, plan),
            Some(CounterKind::Publication { ge, unsigned }) => return self.publication_take(operation, marker, span, plan, ge, unsigned),
            _ => {}
        }
        if !matches!(plan.comparison(), Some((0 | 3, threshold)) if threshold == target) {
            return Err(self.diagnostics.error(format!(
                "{label}: the take's wait does not compare the word >= its target ({:?})",
                plan.comparison()
            )));
        }
        let semantics = plan.semantics();
        if !semantics.order().has_acquire() || semantics.scope().is_none_or(|s| s < MemoryScope::Gpu) {
            return Err(self.diagnostics.error(format!("{label}: the take's wait is not a GPU-scope acquire")));
        }
        let ids = Self::by_handoff(marker, mask);
        let key = self.occurrence_key(marker, warp, ids[0].0);
        let b = SyncObject::Word(span);
        let accepted = plan.accepted();
        let occurrence = match self.bound_occurrence(key, (b, target as u64)).or_else(|| self.init_occurrence(key)) {
            Some(occurrence) => occurrence,
            // The wait accepted no give, only the launch value: the launch's init give roots the handoff,
            // whichever thread declares it and whenever.
            None if accepted.is_none() => {
                let root = format!("Counter link {link} handoff {}", ids[0].0);
                self.init_root(key, &root, Some(&label))
            }
            None => return Err(self.diagnostics.error(format!("{label}: no give of this handoff reached the take (C-count)"))),
        };
        let (occurrence_id, init) = {
            let o = guard(&occurrence);
            (o.id, o.init)
        };
        // After a reset the take's accepted write is a give of the reset's segment (`WordLog::take`). Its polls follow
        // the reset too (C-reset-order): one before it could read a value of the segment it ends.
        let (resets, observed) = {
            let words = self.words_of(&span);
            let log = &words.logs[&span];
            (log.segment_resets.clone(), words.observed.get(&(span, warp, lane)).is_some_and(|&index| index >= log.segment_start()))
        };
        for reset in &resets {
            self.after_reset(warp, lane, &span, reset, observed, &format!("the take of {label}"))?;
        }
        let event = {
            let entry = self.instance_of(warp, lane);
            let pos = self.word_event_pos(warp, mask);
            let intra = lock(&entry.instance).word_stamp(warp, lane);
            counter::WordEvent { warp, mask, pos, instance: entry.id, intra }
        };
        {
            let mut words = self.words_of(&span);
            let log = words.logs.get_mut(&span).expect("registered");
            log.take(event, accepted, occurrence_id, init, &label).map_err(|e| self.diagnostics.error(e))?;
            if let Some(index) = accepted {
                words.observe(span, warp, lane, index);
            }
        }
        if let Some(index) = accepted {
            self.counter_acquire(span, warp, index)?;
        }
        let wait = cert::Wait { barrier: b, generation: target as u64, acquire: true, scope: MemoryScope::Gpu };
        self.take_from(operation, marker, key, occurrence, wait)?;
        // A share of the word the take itself acquired counts too: the instance returns it only after the take.
        let share = self.word_share(warp, lane, &span, false);
        if let Some(log) = self.words_of(&span).logs.get_mut(&span) {
            log.note_share(share);
        }
        Ok(())
    }

    fn publication_take(
        &self,
        operation: &OperationContext,
        marker: &MkMarkerEffect,
        span: crate::PhysicalByteSpan,
        plan: DeclaredWordWaitPlan,
        ge: bool,
        unsigned: bool,
    ) -> Result<(), CheckFailure> {
        let _cost = prof::scope(prof::Term::Counter);
        let warp = operation.id().global_warp_id();
        let mask = operation.active_mask();
        let lane = mask.first().unwrap_or(0);
        let target = marker.values().get(2).map_or(0, |v| v[lane]);
        let label = format!("publication Counter link {} value {target}", marker.link().unwrap_or(0));
        let semantics = plan.semantics();
        if !semantics.order().has_acquire() || semantics.scope().is_none_or(|s| s < MemoryScope::Gpu) {
            return Err(self.diagnostics.error(format!("{label}: P-acquire: the take's wait is not a GPU-scope acquire")));
        }
        let code = if unsigned { 4 } else if ge { 0 } else { 1 };
        if plan.comparison() != Some((code, target)) {
            return Err(self.diagnostics.error(format!(
                "{label}: P-acquire: the publication wait predicate is not the declared comparison, signedness and value ({:?})",
                plan.comparison()
            )));
        }
        let accepts = |value: i64| if ge { value >= target } else { value == target };
        let launch = plan
            .launch_value()
            .ok_or_else(|| self.diagnostics.incomplete(format!("{label}: the word's launch value is unavailable")))?;
        let initial = publication_value(launch, span.byte_len(), unsigned).map_err(|e| self.diagnostics.error(format!("{label}: {e}")))?;
        if accepts(initial) || plan.satisfied_by_launch_value() == Some(true) {
            return Err(self.diagnostics.error(format!(
                "{label}: P-launch: the stale launch value {initial} satisfies the wait"
            )));
        }
        let ids = Self::by_handoff(marker, mask);
        let key = self.occurrence_key(marker, warp, ids[0].0);
        let b = SyncObject::Word(span);
        let occurrence = self
            .bound_occurrence(key, (b, target as u64))
            .ok_or_else(|| self.diagnostics.error(format!("{label}: P-acquire: the wait has no matching give on its declared word and value")))?;
        let occurrence_id = guard(&occurrence).id;
        {
            let mut words = self.words_of(&span);
            let accepted = match plan.accepted() {
                Some(index) => index,
                None if plan.satisfied_on_entry() => words.observed.get(&(span, warp, lane)).copied().ok_or_else(|| {
                    self.diagnostics.error(format!("{label}: P-acquire: the wait acquired no recorded publication"))
                })?,
                None => return Err(self.diagnostics.error(format!("{label}: P-acquire: the wait did not acquire a recorded release store"))),
            };
            let log = words.logs.get(&span).ok_or_else(|| self.diagnostics.error(format!("{label}: the take waits on a word no give used")))?;
            log.publication_take(accepted, occurrence_id, accepts).map_err(|e| self.diagnostics.error(format!("{label}: {e}")))?;
            words.observe(span, warp, lane, accepted);
        }
        let wait = cert::Wait { barrier: b, generation: target as u64, acquire: true, scope: MemoryScope::Gpu };
        self.take_from(operation, marker, key, occurrence, wait)
    }

    fn sense_take(
        &self,
        operation: &OperationContext,
        marker: &MkMarkerEffect,
        span: crate::PhysicalByteSpan,
        plan: DeclaredWordWaitPlan,
    ) -> Result<(), CheckFailure> {
        let _cost = prof::scope(prof::Term::Counter);
        let warp = operation.id().global_warp_id();
        let mask = operation.active_mask();
        let lane = mask.first().unwrap_or(0);
        let round = marker.values()[0][lane];
        let old = marker.values().get(3).map_or(-1, |v| v[lane]) as u64 & 0xFFFF_FFFF;
        let label = format!("sense Counter link {} round {round}", marker.link().unwrap_or(0));
        if !matches!(plan.comparison(), Some((6, threshold)) if threshold as u64 & 0xFFFF_FFFF == old) {
            return Err(self.diagnostics.error(format!(
                "S-take: {label}: the wait does not compare bit 31 against the give's old value ({:?})",
                plan.comparison()
            )));
        }
        let semantics = plan.semantics();
        if !semantics.order().has_acquire() || semantics.scope().is_none_or(|s| s < MemoryScope::Gpu) {
            return Err(self.diagnostics.error(format!("S-take: {label}: the wait is not a GPU-scope acquire")));
        }
        // S-take: the value compared is what this thread's last sense give read; that give is this word's give to the
        // take's round.
        if guard(&self.sense_last[warp]).get(&lane) != Some(&(span, round)) {
            return Err(self.diagnostics.error(format!(
                "S-take: {label}: the thread's last sense give is not its give to this word's round {round}, so the take compares with another value"
            )));
        }
        {
            let words = self.words_of(&span);
            let log = words.logs.get(&span).ok_or_else(|| self.diagnostics.error(format!("{label}: the take waits on a word no give used")))?;
            log.sense_take(warp, lane, round, old, plan.accepted(), &label).map_err(|e| self.diagnostics.error(e))?;
        }
        if let Some(index) = plan.accepted() {
            self.words_of(&span).observe(span, warp, lane, index);
            self.counter_acquire(span, warp, index)?;
        }
        let ids = Self::by_handoff(marker, mask);
        let key = self.occurrence_key(marker, warp, ids[0].0);
        let b = SyncObject::Word(span);
        let occurrence = self
            .bound_occurrence(key, (b, round as u64))
            .ok_or_else(|| self.diagnostics.error(format!("{label}: no give of this round reached the take")))?;
        let wait = cert::Wait { barrier: b, generation: round as u64, acquire: true, scope: MemoryScope::Gpu };
        self.take_from(operation, marker, key, occurrence, wait)
    }
}
