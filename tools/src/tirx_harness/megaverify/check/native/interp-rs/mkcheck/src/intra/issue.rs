use super::*;

pub(crate) static READ_HELD: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

impl Instance {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn async_issue_collective(
        &mut self,
        warp: usize,
        mask: WarpMask,
        actor: ActorKey,
        accesses: &[AsyncAccess],
        tcgen: Option<TcgenOp>,
        what: &str,
        pipe: pipeline::PipeInfo,
        number: u32,
    ) -> Result<u32, Fault> {
        let _cost = prof::scope(prof::Term::IntraAsync);
        let Some(first) = mask.first() else { return Ok(0) };
        for lane in mask.into_iter().filter(|lane| *lane != first) {
            let Some(p) = self.participant(warp, lane) else {
                return Err(Fault::Error(format!(
                    "warp {warp} lane {lane} issues asynchronous work on {} memory without entering it",
                    self.label
                )));
            };
            let who = || format!("{} (issued by warp {warp} lane {lane})", what);
            for (index, (kind, _, spans)) in accesses.iter().enumerate() {
                let class = class_of(*kind);
                for span in spans.iter() {
                    let span = &span;
                    self.authorize(p, span, class, what, &who)?;
                    if tcgen.is_some() && !self.tcgen_seed_ok(p, span, actor, &pipe, index as u8, class) {
                        // W-tcgen (user, 2026-11-21): no tcgen05.fence::after_thread_sync after the take.
                        let site = format!("{what} of {span} by warp {warp} lane {lane} in {}: no tcgen05.fence::after_thread_sync after the take", self.label);
                        self.note_warnings([(TCGEN_UNFENCED, site)]);
                    }
                }
            }
        }
        let epoch = self.issue(warp, first, actor, accesses, tcgen, what, Some(pipe), Some(number))?;
        if matches!(actor.family, Family::TcgenLd | Family::TcgenSt) {
            let a = self.actor(actor);
            let lanes = mask.into_iter().filter_map(|lane| self.participant(warp, lane)).collect::<Box<[_]>>();
            self.tcgen_issues.insert((a, epoch), lanes);
            self.tcgen_issued.entry(a).or_default().insert(epoch);
        }
        Ok(epoch)
    }

    /// The TCGEN seed check `ShadowAccess::record` makes for its issuer, made
    /// for another lane `p` of the operation.
    fn tcgen_seed_ok(&self, p: Participant, span: &Span, actor: ActorKey, info: &pipeline::PipeInfo, operand: u8, class: AccessClass) -> bool {
        let Some(classes) = self.shadow.classes.get(&span.storage) else { return true };
        let state = &self.states[p as usize];
        let overlapping = classes.candidates(&SpanSet::from_spans([*span])).into_iter().map(|id| classes.class(id)).filter(|c| c.spans.overlaps(span));
        overlapping.into_iter().all(|c| {
            c.cell.tcgen_seed.is_none_or(|(set, observed)| {
                (match self.seed_sets[set].iter().find(|t| t.p == p) {
                    Some(take) => state.after_fence_seq > take.s,
                    None => state.after_fence_seq > state.last_join_seq,
                }) || (observed != NO_OBSERVED
                    && tcgen_exempt(
                        &self.observed[observed as usize],
                        &tcgen_between(&self.owners, &self.pipelines, &c.cell),
                        &c.spans.intersection(&SpanSet::from_spans([*span])),
                        actor,
                        info,
                        operand,
                        class,
                    ))
            })
        })
    }

    pub(crate) fn async_issue(
        &mut self,
        warp: usize,
        lane: usize,
        actor: ActorKey,
        accesses: &[AsyncAccess],
        tcgen: Option<TcgenOp>,
        what: &str,
    ) -> Result<u32, Fault> {
        let epoch = self.issue(warp, lane, actor, accesses, tcgen, what, None, None)?;
        if actor.family == Family::Payload {
            let writes = SpanSet::union_all(accesses.iter().filter(|(kind, _, _)| *kind != PhysicalAccessKind::Read).map(|(_, _, spans)| spans));
            let pending = self.unclaimed_writes.entry(actor).or_default();
            *pending = pending.union(&writes);
        }
        Ok(epoch)
    }

    #[allow(clippy::too_many_arguments)]
    fn issue(
        &mut self,
        warp: usize,
        lane: usize,
        actor: ActorKey,
        accesses: &[AsyncAccess],
        tcgen: Option<TcgenOp>,
        what: &str,
        pipe: Option<pipeline::PipeInfo>,
        number: Option<u32>,
    ) -> Result<u32, Fault> {
        let _cost = prof::scope(prof::Term::IntraAsync);
        self.tally[1] += accesses.iter().map(|(_, _, spans)| spans.runs().len() as u64).sum::<u64>();
        let Some(issuer) = self.participant(warp, lane) else {
            return Err(Fault::Error(format!(
                "warp {warp} lane {lane} issues asynchronous work on {} memory without entering it",
                self.label
            )));
        };
        let a = self.actor(actor);
        let state = self.actor_states.get_mut(&a).expect("actor state");
        // tcgen05 work carries its actor's program-order number (`LaunchState::tcgen_issued`).
        let epoch = number.unwrap_or(state.next + 1);
        state.next = state.next.max(epoch);
        state.in_flight.insert(epoch);
        self.clocks[a as usize].own = self.clocks[a as usize].own.max(epoch);
        if matches!(actor.family, Family::TcgenCommit | Family::TcgenLd | Family::TcgenSt) {
            self.note_tcgen_issue(issuer, a, epoch);
        }
        self.states[issuer as usize].seq += 1;
        match actor.family {
            Family::TcgenCommit => {
                self.last_commit_issue.insert(issuer, (self.clocks[issuer as usize].clone(), self.states[issuer as usize].seq));
            }
            Family::Payload => {
                self.last_payload_issue.insert(issuer, (self.clocks[issuer as usize].clone(), self.states[issuer as usize].seq));
            }
            _ => {}
        }
        if let Some(mut pipe) = pipe {
            debug_assert_eq!(pipe.operands.len(), accesses.len());
            pipe.issuer = (issuer, self.clocks[issuer as usize].own);
            let clocks = &self.clocks;
            let known = |lane: Participant, at: u32| lane == issuer || clocks[issuer as usize].get(lane, issuer) >= at;
            self.pipelines.issue(a, epoch, warp, actor.lane == WARP_ACTOR, pipe, known);
        }
        let base = Stamp { p: a, e: epoch, s: 0, op: tcgen, operand: NO_OPERAND };
        let who = || format!("{} (issued by warp {warp} lane {lane})", what);
        for (index, (kind, proxy, spans)) in accesses.iter().enumerate() {
            let stamp = Stamp { operand: index.min(NO_OPERAND as usize - 1) as u8, ..base };
            let class = class_of(*kind);
            let parts = by_storage(spans);
            if !parts.iter().all(|part| self.authorized_set(issuer, part, class)) {
                for span in spans.iter() {
                    let span = &span;
                    self.authorize(issuer, span, class, what, &who)?;
                    self.released_conflict(issuer, span, what, &who)?;
                    self.note_under(issuer, stamp, span);
                    self.shadow_access(issuer, stamp, span, class, *proxy, tcgen, None, what)?;
                }
                continue;
            }
            for part in parts {
                let (start, end) = part.extent();
                let extent = Span { storage: part.storage().expect("bytes"), start, end };
                self.released_conflict(issuer, &extent, what, &who)?;
                self.note_under(issuer, stamp, &extent);
                if class == AccessClass::Read
                    && tcgen.is_none()
                    && self.read_held(&part, issuer, Record { stamp, class, proxy: *proxy, strong: None, holds: self.next_hold })
                {
                    continue;
                }
                self.shadow_access_set(issuer, stamp, &extent, &part, class, *proxy, tcgen, None, what)?;
            }
        }
        self.pipelines.done();
        Ok(epoch)
    }

    /// Permissions exclude writers while bytes are held only as R, so such a read races with nothing; a give checks
    /// it as a read of every byte of its hold.
    fn read_held(&mut self, part: &SpanSet, issuer: Participant, record: Record) -> bool {
        let miss = |i: usize| {
            READ_HELD[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            false
        };
        if self.residual {
            return miss(1);
        }
        let Some(storage) = part.storage() else { return true };
        if storage.0 == PhysicalAccessSpace::Tmem {
            return miss(2);
        }
        if self.unsettled_overlaps(part) {
            return miss(3);
        }
        if part.hulls().any(|span| !self.seeded_index.overlapping(&span).is_empty()) {
            return miss(4);
        }
        let slots = self.holds.overlapping_set(part);
        if slots.is_empty() {
            return miss(5);
        }
        for &slot in &slots {
            let hold = self.holds.get(slot);
            if hold.kind != PermKind::Read {
                return miss(6);
            }
            if hold.seeded {
                return miss(7);
            }
            if hold.giving.is_some() {
                return miss(8);
            }
        }
        if !self.holds.covered_within(part).covers_set(part) {
            return miss(9);
        }
        // The read is recorded as a read of every byte of each hold, so it must read every byte of each.
        if slots.iter().any(|&slot| !part.covers_set(&self.holds.get(slot).spans)) {
            return miss(10);
        }
        READ_HELD[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // Recorded in the holds the read is under (C1: ordered after their take).
        let under = slots.into_iter().filter(|&slot| { let hold = self.holds.get(slot); hold.take.as_ref().or(hold.root.as_ref()).is_none_or(|stamps| self.take_ordered(stamps, issuer)) }).collect::<Vec<_>>();
        for slot in under {
            let reads = &mut self.holds.get_mut(slot).reads;
            match reads.iter_mut().find(|r| r.stamp.p == record.stamp.p && r.proxy == record.proxy) {
                Some(latest) => {
                    if (latest.stamp.e, latest.stamp.s) < (record.stamp.e, record.stamp.s) {
                        *latest = record;
                    }
                }
                None => reads.push(record),
            }
        }
        true
    }

    pub(crate) fn async_complete(&mut self, actor: ActorKey, upto: Option<u32>, only: Option<u32>) {
        let _cost = prof::scope(prof::Term::IntraSync);
        let tcgen = matches!(actor.family, Family::TcgenCommit | Family::TcgenLd | Family::TcgenSt);
        // A tcgen05 completion covers the thread's work up to `upto` in its program order, including work carried
        // into this instance only later (`inject_pending`): the bound is kept even before any of it is here.
        let p = match self.actors.get(&actor) {
            Some(&p) => p,
            None if tcgen && upto.is_some() => self.actor(actor),
            None => return,
        };
        let state = self.actor_states.get_mut(&p).expect("actor state");
        if let Some(upto) = upto {
            state.in_flight.retain(|e| *e > upto);
            if tcgen {
                state.completed = state.completed.max(upto);
                state.next = state.next.max(upto);
            }
        }
        if let Some(only) = only {
            state.in_flight.remove(&only);
        }
    }

    pub(crate) fn payload_actors(&self, warp: usize, lane: usize) -> Vec<(ActorKey, u32)> {
        self.actors
            .iter()
            .filter(|(key, _)| key.family == Family::Payload && key.warp == warp && key.lane as usize == lane)
            .map(|(key, p)| (*key, self.actor_states[p].next))
            .collect()
    }

    /// A target give releases the bytes its asynchronous target writes, so
    /// each payload completion belongs to the first target give after its
    /// issue that names bytes it writes.
    pub(crate) fn claim_payloads(&mut self, warp: usize, lane: usize, given: &SpanSet) -> Vec<(ActorKey, u32, u32)> {
        let _cost = prof::scope(prof::Term::IntraSync);
        let mut out = Vec::new();
        for (key, p) in &self.actors {
            if key.family == Family::Payload && key.warp == warp && key.lane as usize == lane {
                let latest = self.actor_states[p].next;
                let claimed = self.target_claimed.get(key).copied().unwrap_or(0);
                let writes = self.unclaimed_writes.get(key);
                if latest > claimed && writes.is_none_or(|w| w.is_empty() || w.overlaps_set(given)) {
                    out.push((*key, claimed, latest));
                }
            }
        }
        for (key, _, latest) in &out {
            self.target_claimed.insert(*key, *latest);
            self.unclaimed_writes.remove(key);
        }
        out
    }

    /// The lane's earliest relaxed explicit complete_tx no give claimed yet: it belongs to the lane's next target
    /// give, also one naming no bytes (a payload that accesses nothing places that give, which releases nothing).
    /// The lane's payloads of that barrier issued before it must have been claimed.
    pub(crate) fn claim_relaxed(&mut self, warp: usize, lane: usize) -> Vec<(ActorKey, u32, u32)> {
        let claimed = &self.target_claimed;
        self.relaxed_unclaimed.retain(|(actor, epoch)| claimed.get(actor).copied().unwrap_or(0) < *epoch);
        let Some(at) = self.relaxed_unclaimed.iter().position(|(actor, _)| actor.warp == warp && actor.lane as usize == lane) else {
            return Vec::new();
        };
        let (actor, epoch) = self.relaxed_unclaimed[at];
        let after = self.target_claimed.get(&actor).copied().unwrap_or(0);
        if after + 1 != epoch {
            return Vec::new();
        }
        self.relaxed_unclaimed.remove(at);
        self.target_claimed.insert(actor, epoch);
        vec![(actor, after, epoch)]
    }

    /// `epoch` of `actor` is a relaxed explicit complete_tx: it orders nothing.
    pub(crate) fn mark_relaxed(&mut self, actor: ActorKey, epoch: u32) {
        self.relaxed_epochs.entry(actor).or_default().push(epoch);
        self.relaxed_unclaimed.push((actor, epoch));
    }

    pub(crate) fn claims_relaxed(&self, actor: ActorKey, after: u32, through: u32) -> bool {
        self.relaxed_epochs.get(&actor).is_some_and(|epochs| epochs.iter().any(|e| after < *e && *e <= through))
    }

    pub(crate) fn actor_prefix(&self, actor: ActorKey) -> u32 {
        self.actors.get(&actor).map_or(0, |p| self.actor_states[p].prefix())
    }

    pub(crate) fn actor_epoch(&self, actor: ActorKey) -> u32 {
        self.actors.get(&actor).map_or(0, |p| self.actor_states[p].next)
    }
}
