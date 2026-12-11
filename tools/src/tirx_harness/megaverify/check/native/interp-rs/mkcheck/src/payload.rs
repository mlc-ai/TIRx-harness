use super::*;

/// Indexed by generation and by issuer so each update touches only its own
/// entries.
#[derive(Default)]
pub(super) struct Unclaimed {
    by_generation: HashMap<Binding, Vec<(u64, usize)>>,
    by_issuer: HashMap<(u64, usize), Vec<Binding>>,
    /// Completions begun (`unclaim`) whose hook has not run yet: a give may
    /// still claim them, whatever the issuer does.
    inflight: HashMap<(Binding, (u64, usize)), u32>,
    left: HashSet<(u64, usize)>,
    log: HashMap<Binding, Vec<String>>,
    issuer_log: HashMap<(u64, usize), Vec<String>>,
}

impl Unclaimed {
    fn note(&mut self, key: Binding, line: impl FnOnce() -> String) {
        if tracing() {
            self.log.entry(key).or_default().push(line());
        }
    }

    pub(super) fn note_issuer(&mut self, issuer: (u64, usize), line: impl FnOnce() -> String) {
        if tracing() {
            self.issuer_log.entry(issuer).or_default().push(line());
        }
    }

    fn add(&mut self, key: Binding, issuer: (u64, usize)) {
        self.note(key, || format!("add {issuer:?}"));
        self.by_generation.entry(key).or_default().push(issuer);
        self.by_issuer.entry(issuer).or_default().push(key);
        *self.inflight.entry((key, issuer)).or_default() += 1;
    }

    fn entered(&mut self, issuer: (u64, usize)) {
        self.note_issuer(issuer, || "issue".to_string());
        self.left.remove(&issuer);
    }

    fn drop_entries(&mut self, key: Binding, issuer: (u64, usize), mut count: usize) -> bool {
        if count == 0 {
            return false;
        }
        let left = self.left.contains(&issuer);
        self.note(key, || format!("drop {count} of {issuer:?} (left {left})"));
        self.note_issuer(issuer, || format!("drop {count} on {key:?}"));
        if let Some(keys) = self.by_issuer.get_mut(&issuer) {
            let mut left = count;
            keys.retain(|k| {
                if left > 0 && *k == key {
                    left -= 1;
                    false
                } else {
                    true
                }
            });
            if keys.is_empty() {
                self.by_issuer.remove(&issuer);
            }
        }
        let Some(list) = self.by_generation.get_mut(&key) else { return false };
        list.retain(|claim| {
            if count > 0 && *claim == issuer {
                count -= 1;
                false
            } else {
                true
            }
        });
        let emptied = list.is_empty();
        if emptied {
            self.by_generation.remove(&key);
        }
        emptied
    }

    fn landed(&mut self, key: Binding, issuer: (u64, usize)) -> bool {
        self.note(key, || format!("landed {issuer:?}"));
        let inflight = match self.inflight.get_mut(&(key, issuer)) {
            Some(count) => {
                *count -= 1;
                let left = *count;
                if left == 0 {
                    self.inflight.remove(&(key, issuer));
                }
                left
            }
            None => 0,
        };
        if !self.left.contains(&issuer) {
            return false;
        }
        let present = self.by_generation.get(&key).map_or(0, |list| list.iter().filter(|c| **c == issuer).count());
        self.drop_entries(key, issuer, present.saturating_sub(inflight as usize))
    }

    pub(super) fn pending(&self, key: &Binding) -> bool {
        self.by_generation.contains_key(key)
    }

    fn claim(&mut self, key: Binding, issuer: (u64, usize)) -> bool {
        self.note(key, || format!("claim {issuer:?}"));
        if let Some(keys) = self.by_issuer.get_mut(&issuer) {
            if let Some(index) = keys.iter().position(|k| *k == key) {
                keys.swap_remove(index);
            }
            if keys.is_empty() {
                self.by_issuer.remove(&issuer);
            }
        }
        let Some(list) = self.by_generation.get_mut(&key) else { return false };
        if let Some(index) = list.iter().position(|claim| *claim == issuer) {
            list.swap_remove(index);
        }
        let emptied = list.is_empty();
        if emptied {
            self.by_generation.remove(&key);
        }
        emptied
    }

    pub(super) fn history(&self, key: &Binding) -> (String, String) {
        let key_log = self.log.get(key).cloned().unwrap_or_default();
        let issuers = self.by_issuer.keys().copied().chain(self.issuer_log.keys().copied()).filter(|i| key_log.iter().any(|l| l.contains(&format!("{i:?}")))).collect::<BTreeSet<_>>();
        let issuer_logs = issuers.iter().map(|i| format!("{i:?}: {}", self.issuer_log.get(i).map(|l| l.join(" | ")).unwrap_or_default())).collect::<Vec<_>>();
        (key_log.join(" | "), issuer_logs.join(" ;; "))
    }

    /// Entries whose completion is still in flight stay: their hook may yet
    /// bind them to a give (`landed` drops them if not).
    fn abandon(&mut self, issuer: (u64, usize)) -> Vec<Binding> {
        self.note_issuer(issuer, || "abandon".to_string());
        self.left.insert(issuer);
        for key in self.by_issuer.get(&issuer).cloned().unwrap_or_default() {
            self.note(key, || format!("abandon {issuer:?}"));
        }
        let mut keys = self.by_issuer.get(&issuer).cloned().unwrap_or_default();
        keys.sort_unstable();
        keys.dedup();
        let mut emptied = Vec::new();
        for key in keys {
            let present = self.by_generation.get(&key).map_or(0, |list| list.iter().filter(|c| **c == issuer).count());
            let inflight = self.inflight.get(&(key, issuer)).copied().unwrap_or(0) as usize;
            if self.drop_entries(key, issuer, present.saturating_sub(inflight)) {
                emptied.push(key);
            }
        }
        emptied
    }
}

pub(super) struct PayloadRecord {
    lanes: Vec<(Entry, ActorKey, u32)>,
    warp: usize,
}

#[derive(Clone, Copy)]
struct Landing {
    barrier: PhysicalBarrierId,
    generation: u64,
    completed: bool,
}

impl Landing {
    fn binding(&self) -> Binding {
        (SyncObject::Mbarrier(self.barrier), self.generation)
    }
}

impl LaunchState {
    pub(crate) fn async_payload(&self, payload: &AsyncIssueEffect, completions: &[PhysicalBarrierId]) -> Result<(), CheckFailure> {
        let operation = payload.operation();
        let warp = operation.id().global_warp_id();
        let mask = operation.active_mask();
        if mask.is_empty() {
            return Ok(());
        }
        // The payload's completion signals each barrier: one of another CTA must be initialized there first.
        for barrier in completions {
            self.check_remote_init(warp, *barrier, "issues an asynchronous payload completing")?;
        }
        let stream = completions.first().map_or(Stream::Main, |barrier| Stream::Barrier(*barrier));
        let accesses = payload.accesses();
        for batch in &accesses {
            self.pdl.check(batch, "asynchronous payload").map_err(|e| self.diagnostics.error(e))?;
        }
        let several = mask.count() > 1;
        // `tensormap_consume` recorded it for the same instruction, observed just before.
        let descriptor = self
            .tma_descriptors
            .stripe(&warp)
            .get_mut(&warp)
            .and_then(Option::take)
            .and_then(|(op, span)| op.same_static_instruction(operation.id()).then_some(span));
        let mut lanes = Vec::new();
        for lane in mask {
            let actor = ActorKey { family: Family::Payload, warp, lane: lane as u8, stream };
            let entry = self.instance_of(warp, lane);
            let mut accesses = self.lane_spans(&accesses, several.then(|| lane_mask(lane)))?;
            if let Some(descriptor) = descriptor {
                accesses.push((PhysicalAccessKind::Read, Proxy::TensorMap, SpanSet::from_spans([descriptor])));
            }
            let mut instance = lock(&entry.instance);
            let epoch = instance
                .async_issue(warp, lane, actor, &accesses, None, "asynchronous payload")
                .map_err(|fault| self.fault(fault))?;
            Counters::add(&self.counters().async_runs, std::mem::take(&mut instance.runs_visited));
            drop(instance);
            lanes.push((entry, actor, epoch));
        }
        self.generation(warp)
            .completion_issue(Issue::Payload(*payload.token()), warp, None)
            .map_err(|e| self.diagnostics.error(e))?;
        {
            let mut unclaimed = timed(&self.unclaimed, &UNCLAIMED_LOCK_WAIT_US);
            for (entry, _, _) in &lanes {
                unclaimed.entered((entry.id, warp));
            }
        }
        self.payloads.stripe(payload.token()).insert(*payload.token(), PayloadRecord { lanes, warp });
        Ok(())
    }

    /// Called before the completion takes effect (no waiter can pass it yet),
    /// so no occurrence on its generations releases without the give that will
    /// claim it.
    pub(crate) fn payload_unclaimed(&self, token: &AsyncTokenId, targets: &[(PhysicalBarrierId, u64)]) {
        let records = self.payloads.stripe(token);
        if let Some(record) = records.get(token) {
            self.unclaim(record, targets);
        }
    }

    fn unclaim(&self, record: &PayloadRecord, targets: &[(PhysicalBarrierId, u64)]) {
        let mut unclaimed = timed(&self.unclaimed, &UNCLAIMED_LOCK_WAIT_US);
        for (entry, _, _) in &record.lanes {
            if self.router.is_residual(entry.id) {
                continue;
            }
            for (barrier, generation) in targets {
                unclaimed.add((SyncObject::Mbarrier(*barrier), *generation), (entry.id, record.warp));
            }
        }
    }

    /// The payload landed on one of its targets: a contribution to that generation, which may close before the other
    /// targets' landings are delivered.
    pub(crate) fn payload_contribution(&self, token: &AsyncTokenId, barrier: PhysicalBarrierId, generation: u64) -> Result<(), CheckFailure> {
        self.generation_for_cta(barrier.target_global_cta_id())
            .mbarrier_completion(&Issue::Payload(*token), [(barrier, generation)], false)
            .map_err(|e| self.diagnostics.error(e))
    }

    pub(crate) fn payload_completion(&self, token: &AsyncTokenId, landed: &[(PhysicalBarrierId, u64, bool)]) -> Result<(), CheckFailure> {
        let Some(record) = self.payloads.stripe(token).remove(token) else {
            return Err(self.diagnostics.incomplete("completion of an unobserved asynchronous payload"));
        };
        let landed = landed
            .iter()
            .map(|&(barrier, generation, completed)| Landing { barrier, generation, completed })
            .collect::<Vec<_>>();
        self.generation(record.warp).completion_landed(&Issue::Payload(*token));
        self.land_payload(&record, &landed)?;
        for landing in &landed {
            if landing.completed {
                self.complete(landing.binding())?;
            }
        }
        Ok(())
    }

    fn land_payload(&self, record: &PayloadRecord, landed: &[Landing]) -> Result<(), CheckFailure> {
        for (entry, actor, epoch) in &record.lanes {
            let mut instance = events::lock_completion(&entry.instance);
            instance.async_complete(*actor, None, Some(*epoch));
            for landing in landed {
                let class = Self::mbarrier_class(landing.barrier.target_global_cta_id(), MemoryScope::Cluster);
                instance.contribute_async(SyncKey { object: SyncObject::Mbarrier(landing.barrier), class, generation: landing.generation }, *actor, *epoch);
            }
        }
        // The payload is unclaimed before its generation counts as complete:
        // otherwise a release of the generation's occurrence in between would
        // miss the give this payload belongs to.
        let mut entries: Vec<u64> = Vec::new();
        for (entry, actor, epoch) in &record.lanes {
            {
                let mut records = self.completed_payloads.stripe(&(entry.id, record.warp));
                let list = records.entry((entry.id, record.warp)).or_default();
                for landing in landed {
                    list.push((*actor, *epoch, landing.binding()));
                }
            }
            if !entries.contains(&entry.id) {
                entries.push(entry.id);
            }
        }
        for landing in landed {
            if landing.completed {
                self.completed_generations.insert(landing.binding());
            }
        }
        for instance in entries {
            self.bind_targets(instance, record.warp)?;
        }
        let emptied = {
            let mut unclaimed = timed(&self.unclaimed, &UNCLAIMED_LOCK_WAIT_US);
            let mut emptied = Vec::new();
            for (entry, _, _) in &record.lanes {
                if self.router.is_residual(entry.id) {
                    continue;
                }
                for landing in landed {
                    let key = landing.binding();
                    if unclaimed.landed(key, (entry.id, record.warp)) {
                        emptied.push(key);
                    }
                }
            }
            emptied
        };
        self.settle(&emptied)
    }

    /// `mbarrier.complete_tx` is a payload that accesses nothing: it belongs
    /// to the lane's next target give, which it places and which releases no
    /// access of the giver (the instruction is relaxed).
    pub(crate) fn explicit_complete_tx(
        &self,
        operation: &OperationContext,
        completions: &[(PhysicalBarrierId, PhysicalCompletionActionId)],
    ) -> Result<(), CheckFailure> {
        let warp = operation.id().global_warp_id();
        let mask = operation.active_mask();
        let Some(lane) = mask.first() else { return Ok(()) };
        if mask.count() != 1 {
            return Err(self.diagnostics.incomplete("mbarrier.complete_tx by several lanes is not supported yet"));
        }
        let entry = self.instance_of(warp, lane);
        for (barrier, id) in completions {
            let actor = ActorKey { family: Family::Payload, warp, lane: lane as u8, stream: Stream::Barrier(*barrier) };
            let epoch = {
                let mut instance = lock(&entry.instance);
                let epoch = instance
                    .async_issue(warp, lane, actor, &[], None, "mbarrier.complete_tx")
                    .map_err(|fault| self.fault(fault))?;
                instance.mark_relaxed(actor, epoch);
                epoch
            };
            self.generation(warp)
                .completion_issue(Issue::Action(*id), warp, None)
                .map_err(|e| self.diagnostics.error(e))?;
            timed(&self.unclaimed, &UNCLAIMED_LOCK_WAIT_US).entered((entry.id, warp));
            self.explicit_tx.stripe(id).insert(*id, PayloadRecord { lanes: vec![(entry.clone(), actor, epoch)], warp });
        }
        Ok(())
    }

    pub(crate) fn explicit_tx_unclaimed(&self, action: &PhysicalCompletionAction) {
        let records = self.explicit_tx.stripe(&action.id());
        if let Some(record) = records.get(&action.id()) {
            self.unclaim(record, &[(action.barrier_id(), action.generation())]);
        }
    }

    fn action_contribution(&self, action: &PhysicalCompletionAction) -> Result<(), CheckFailure> {
        let issue = Issue::Action(action.id());
        let mut order = self.generation_for_cta(action.barrier_id().target_global_cta_id());
        order
            .mbarrier_completion(&issue, [(action.barrier_id(), action.generation())], action.arrivals > 0)
            .map_err(|e| self.diagnostics.error(e))?;
        order.completion_landed(&issue);
        Ok(())
    }

    pub(crate) fn physical_completion(&self, action: &PhysicalCompletionAction, completes: bool) -> Result<(), CheckFailure> {
        let barrier = action.barrier_id();
        let b = SyncObject::Mbarrier(barrier);
        let generation = action.generation();
        let explicit = self.explicit_tx.stripe(&action.id()).remove(&action.id());
        if let Some(record) = explicit {
            self.action_contribution(action)?;
            self.land_payload(&record, &[Landing { barrier, generation, completed: completes }])?;
        }
        if let Some(record) = self.commits.stripe(&action.id()).remove(&action.id()) {
            self.action_contribution(action)?;
            for &(actor, through) in &record.lifetime {
                self.lifetime_for_cta(barrier.target_global_cta_id()).completed(barrier, generation, actor, through);
            }
            let mut instance = events::lock_completion(&record.entry.instance);
            let class = Self::mbarrier_class(barrier.target_global_cta_id(), MemoryScope::Cluster);
            for &(actor, epoch) in &record.actors {
                instance.async_complete(actor, Some(epoch), None);
                instance.contribute_async(SyncKey { object: b, class, generation }, actor, epoch);
            }
        }
        self.record_arrivals(b, generation, action.arrivals, completes)?;
        if completes {
            self.phase_completed(barrier, generation)?;
        }
        Ok(())
    }

    pub(super) fn bind_targets(&self, instance: u64, warp: usize) -> Result<(), CheckFailure> {
        // One run per (instance, warp) at a time: a lock of that key alone, so
        // other keys of its stripe do not wait for this run.
        let key = (instance, warp);
        let serial = Arc::clone(self.binding_targets.stripe(&key).entry(key).or_default());
        let result = {
            let _serial = timed(&serial, &STRIPED_LOCK_WAIT_US);
            self.bind_targets_serial(instance, warp)
        };
        // The key's lock leaves the map when no other run holds or waits for it.
        let mut stripe = self.binding_targets.stripe(&key);
        if Arc::strong_count(&serial) == 2 {
            stripe.remove(&key);
        }
        result
    }

    fn bind_targets_serial(&self, instance: u64, warp: usize) -> Result<(), CheckFailure> {
        let _cost = prof::scope(prof::Term::Occurrence);
        let mut awaiting = self.awaiting_target.stripe(&(instance, warp)).get(&(instance, warp)).cloned().unwrap_or_default();
        let records = self.completed_payloads.stripe(&(instance, warp)).remove(&(instance, warp)).unwrap_or_default();
        if tracing() {
            let n = (records.len(), awaiting.len());
            timed(&self.unclaimed, &UNCLAIMED_LOCK_WAIT_US).note_issuer((instance, warp), || format!("bind_targets records {} awaiting {}", n.0, n.1));
        }
        let mut unbound = Vec::new();
        let mut touched = Vec::new();
        let mut claimed = Vec::new();
        for (actor, epoch, binding) in records {
            let barrier_link = self.link_barriers.stripe(&binding.0).get(&binding.0).copied();
            let covers = |t: &PendingTarget| {
                t.entry.id == instance
                    && t.warp == warp
                    && barrier_link.is_none_or(|link| link == t.link)
                    && t.owns.iter().any(|(a, after, through)| *a == actor && *after < epoch && epoch <= *through)
            };
            // The earliest target give covering the payload (give ids follow
            // each warp's program order; a later give's actors include it too).
            let owner = awaiting
                .iter()
                .filter_map(|occurrence| {
                    let o = guard(occurrence);
                    o.pending_targets
                        .iter()
                        .filter(|t| covers(t))
                        .map(|t| t.give)
                        .min()
                        .map(|give| (Arc::clone(occurrence), give))
                })
                .min_by_key(|(_, give)| *give);
            if tracing() {
                let seen = awaiting
                    .iter()
                    .map(|occurrence| {
                        let o = guard(occurrence);
                        let targets = o
                            .pending_targets
                            .iter()
                            .map(|t| format!("give {} link {} owns {:?}", t.give, t.link, t.owns.iter().filter(|(a, _, _)| *a == actor).map(|(_, x, y)| (*x, *y)).collect::<Vec<_>>()))
                            .collect::<Vec<_>>();
                        format!("occ {} fwd {} [{}]", o.id, o.forward.is_some(), targets.join("; "))
                    })
                    .collect::<Vec<_>>();
                let found = owner.as_ref().map(|(_, give)| *give);
                timed(&self.unclaimed, &UNCLAIMED_LOCK_WAIT_US).note(binding, || {
                    format!("bind_targets epoch {epoch} link {barrier_link:?} owner {found:?} awaiting {}", seen.join(", "))
                });
            }
            let Some((occurrence, give)) = owner else {
                unbound.push((actor, epoch, binding));
                continue;
            };
            claimed.push(binding);
            let key = guard(&occurrence).key;
            let placing = self.placing.stripe(&key);
            let (home, first) = self.bind_place(&occurrence, give, binding)?;
            if first {
                self.adopt(&occurrence, &home, give, std::iter::empty());
                if !awaiting.iter().any(|o| Arc::ptr_eq(o, &home)) {
                    awaiting.push(Arc::clone(&home));
                }
            }
            {
                let mut h = guard(&home);
                h.bind(binding.0, binding.1);
                if let Some(target) = h.pending_targets.iter_mut().find(|t| t.give == give) {
                    target.claimed += 1;
                }
            }
            drop(placing);
            touched.push(home);
        }
        if !unbound.is_empty() {
            self.completed_payloads.stripe(&(instance, warp)).entry((instance, warp)).or_default().extend(unbound);
        }
        for occurrence in &awaiting {
            let mut o = guard(occurrence);
            let pending = std::mem::take(&mut o.pending_targets);
            for target in pending {
                let done = target.entry.id == instance && target.warp == warp && target.all_claimed() && {
                    let instance = lock(&target.entry.instance);
                    target.actors.iter().all(|(actor, epoch)| instance.actor_prefix(*actor) >= *epoch)
                };
                if done {
                    o.add_give(target.entry, target.pieces, Coverage::Target(target.actors), self.cta(warp), Release::Async, None);
                } else {
                    o.pending_targets.push(target);
                }
            }
            touched.push(Arc::clone(occurrence));
        }
        self.awaiting_target
            .stripe(&(instance, warp))
            .entry((instance, warp))
            .or_default()
            .retain(|o| !guard(o).pending_targets.is_empty());
        for occurrence in touched {
            self.finalize_if_ready(&occurrence)?;
        }
        let emptied = {
            let mut unclaimed = timed(&self.unclaimed, &UNCLAIMED_LOCK_WAIT_US);
            claimed.into_iter().filter(|key| unclaimed.claim(*key, (instance, warp))).collect::<Vec<_>>()
        };
        self.settle(&emptied)
    }

    pub(super) fn abandon_claims(&self, left: &[u64], warp: usize) -> Result<(), CheckFailure> {
        if left.is_empty() {
            return Ok(());
        }
        let emptied = {
            let mut unclaimed = timed(&self.unclaimed, &UNCLAIMED_LOCK_WAIT_US);
            left.iter().flat_map(|instance| unclaimed.abandon((*instance, warp))).collect::<Vec<_>>()
        };
        self.settle(&emptied)
    }

    /// `keys`: generations with no unclaimed payload left.
    fn settle(&self, keys: &[Binding]) -> Result<(), CheckFailure> {
        let _cost = prof::scope(prof::Term::Occurrence);
        for &binding in keys {
            if self.completed_generations.contains(&binding) {
                self.complete(binding)?;
            }
        }
        Ok(())
    }
}
