use super::*;

impl LaunchState {
    /// Every tcgen05 instruction of a kernel that names `.cta_group` names the same one (PTX ISA, tcgen05):
    /// a commit tracks only the work of its own group.
    pub(super) fn tcgen_group(&self, group: u32, what: &str) -> Result<(), CheckFailure> {
        use std::sync::atomic::Ordering;
        match self.tcgen_group.compare_exchange(0, group, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => Ok(()),
            Err(first) if first == group => Ok(()),
            Err(first) => Err(self.diagnostics.error(format!(
                "{what} uses .cta_group::{group}, another tcgen05 instruction of the kernel .cta_group::{first}: all of them must use one value (PTX ISA, tcgen05)"
            ))),
        }
    }

    pub(crate) fn tcgen_issue(&self, issue: &crate::TcgenWorkIssue) -> Result<(), CheckFailure> {
        use crate::TcgenOp as Op;
        let operation = issue.operation();
        let warp = operation.id().global_warp_id();
        if !matches!(issue.pipeline_operation(), Op::Load | Op::Store) {
            self.tcgen_group(issue.cta_group(), "a tcgen05 mma/cp/shift")?;
        }
        let op = issue.pipeline_operation();
        let family = match op {
            Op::Mma | Op::MmaSharedARead | Op::Copy | Op::Copy4x256b => Family::TcgenCommit,
            Op::Load => Family::TcgenLd,
            Op::Store => Family::TcgenSt,
            Op::Commit => unreachable!("a tcgen05.commit issues no work (`tcgen_commit_issue`)"),
        };
        // tcgen05.ld/st are warp-collective (.sync.aligned); the commit-tracked
        // ones are issued by one lane.
        let collective = matches!(family, Family::TcgenLd | Family::TcgenSt);
        let mask = operation.active_mask();
        if !collective && mask.count() != 1 {
            return Err(self.diagnostics.incomplete("a TCGEN operation issued by several lanes is not supported yet"));
        }
        let (mut groups, residual) = self.router.current(warp, mask);
        if !residual.is_empty() {
            groups.push(events::Group { entry: self.router.wake_residual(warp).clone(), mask: residual });
        }
        for group in groups {
            let Some(first) = group.mask.first() else { continue };
            let actor = ActorKey { family, warp, lane: if collective { WARP_ACTOR } else { first as u8 }, stream: Stream::Main };
            let mut accesses = Vec::new();
            let mut operands = Vec::new();
            for (operand, batch) in issue.operands().iter().zip(issue.accesses()) {
                let columns = self.tmem_columns(batch, Some(group.mask));
                for (kind, proxy, spans) in self.lane_spans(std::slice::from_ref(batch), Some(group.mask))? {
                    // A cta_group::2 operand reaches both CTAs' Tensor Memory, at columns of its own in each.
                    for part in if columns.len() > 1 { spans.by_storage() } else { vec![spans] } {
                        let at = part.storage().filter(|s| s.0 == PhysicalAccessSpace::Tmem).map(|s| s.1);
                        let own = match at {
                            Some(allocation) => columns.get(&allocation).map(|&(first, end)| (allocation, first, end)),
                            None => None,
                        };
                        accesses.push((kind, proxy, part));
                        operands.push((*operand, own));
                    }
                }
            }
            let pipe = pipeline::PipeInfo {
                op: issue.pipeline_operation(),
                cta_group: issue.cta_group(),
                class: issue.mma_pipeline_class(),
                operands: operands.into(),
                issuer: (0, 0),
            };
            let entry = group.entry;
            let epoch = {
                let mut issued = self.tcgen_issued.stripe(&actor);
                let count = issued.entry(actor).or_insert(0);
                *count += 1;
                *count
            };
            let mut instance = lock(&entry.instance);
            let issued = instance
                .async_issue_collective(warp, group.mask, actor, &accesses, Some(op), "tcgen05 operation", pipe, epoch)
                .map_err(|fault| self.fault(fault))?;
            Counters::add(&self.counters().async_runs, std::mem::take(&mut instance.runs_visited));
            drop(instance);
            debug_assert_eq!(issued, epoch);
            let ctas = accesses
                .iter()
                .flat_map(|(_, _, spans)| spans.runs())
                .filter(|span| span.storage.0 == PhysicalAccessSpace::Tmem)
                .map(|span| span.storage.1 as usize)
                .collect::<BTreeSet<_>>();
            if !ctas.is_empty() {
                let generation = self.generation(warp);
                let mut lifetime = self.lifetime(warp);
                let on = ctas.iter().copied().collect::<Vec<_>>();
                if let Some((cta, by)) = lifetime.unordered_deallocation(&on, |stamp| generation.ordered_by_any(stamp, warp..warp + 1)) {
                    return Err(self.diagnostics.error(format!(
                        "Tensor Memory lifetime: warp {warp} issues tcgen05 work on the Tensor Memory of CTA {cta} not ordered after its deallocation in warp {by} (M-life)"
                    )));
                }
                drop(generation);
                // M-life per issuing thread: each lane of a warp-collective ld/st issued its own part (H7).
                if collective {
                    for lane in group.mask {
                        lifetime.issue(ActorKey { lane: lane as u8, ..actor }, ctas.iter().copied());
                    }
                } else {
                    lifetime.issue(actor, ctas);
                }
            }
        }
        Ok(())
    }

    pub(super) fn tmem_columns(&self, batch: &PhysicalAccessBatch, lanes: Option<WarpMask>) -> BTreeMap<u64, (usize, usize)> {
        let mut ranges = BTreeMap::new();
        if batch.descriptor().space() != PhysicalAccessSpace::Tmem {
            return ranges;
        }
        for access in batch.lanes().iter().filter(|l| lanes.is_none_or(|lanes| lanes.contains(l.provenance().lane()))) {
            for span in access.footprint().spans() {
                let allocation = span.allocation().get();
                let Some((_, columns)) = self.resolver.geometry(allocation) else { continue };
                let first = span.byte_offset() / 4 % columns;
                let end = (span.byte_end() - 1) / 4 % columns + 1;
                ranges.entry(allocation).and_modify(|(f, e): &mut (usize, usize)| {
                    *f = (*f).min(first);
                    *e = (*e).max(end);
                }).or_insert((first, end));
            }
        }
        ranges
    }

    pub(crate) fn tcgen_commit(&self, operation: &OperationContext, actions: &[PhysicalCompletionAction]) -> Result<(), CheckFailure> {
        let warp = operation.id().global_warp_id();
        let Some(lane) = operation.active_mask().first() else { return Ok(()) };
        if operation.active_mask().count() != 1 {
            return Err(self.diagnostics.incomplete("tcgen05.commit by several lanes is not supported yet"));
        }
        if !actions.is_empty() {
            self.check_mbarrier_in_link(warp, operation.active_mask(), "tcgen05.commit")?;
        }
        let actor = ActorKey { family: Family::TcgenCommit, warp, lane: lane as u8, stream: Stream::Main };
        let entry = self.instance_of(warp, lane);
        // PTX: a commit tracks every prior tcgen05 operation of its thread, in whatever task it was issued.
        let epoch = self.tcgen_issued.stripe(&actor).get(&actor).copied().unwrap_or(0);
        for action in actions {
            let b = SyncObject::Mbarrier(action.barrier_id());
            self.check_link_barrier_use(warp, action.barrier_id(), "tcgen05.commit")?;
            self.generation(warp)
                .completion_issue(Issue::Action(action.id()), warp, Some(lane as u8))
                .map_err(|e| self.diagnostics.error(e))?;
            let through = self.lifetime(warp).current(actor);
            self.commits.stripe(&action.id()).insert(action.id(), CommitRecord { entry: entry.clone(), actors: vec![(actor, epoch)], lifetime: vec![(actor, through)] });
            self.bind_give(warp, b, action.generation(), Release::Async, &[(actor, epoch)], WarpMask::NONE)?;
        }
        Ok(())
    }

    /// `cp.async.mbarrier.arrive`: the barrier tracks the completion of the
    /// arriving lane's prior cp.async copies.
    pub(crate) fn cp_async_arrive(&self, warp: usize, actions: &[(usize, PhysicalCompletionAction)]) -> Result<(), CheckFailure> {
        for &(lane, _) in actions {
            self.check_mbarrier_in_link(warp, WarpMask(1 << lane), "cp.async.mbarrier.arrive")?;
        }
        for &(lane, ref action) in actions {
            let read = ActorKey { family: Family::CpAsync, warp, lane: lane as u8, stream: Stream::Main };
            let write = ActorKey { family: Family::CpAsync, warp, lane: lane as u8, stream: Stream::Writes };
            let entry = self.instance_of(warp, lane);
            let actors = {
                let instance = lock(&entry.instance);
                vec![(read, instance.actor_epoch(read)), (write, instance.actor_epoch(write))]
            };
            let b = SyncObject::Mbarrier(action.barrier_id());
            self.check_link_barrier_use(warp, action.barrier_id(), "cp.async.mbarrier.arrive")?;
            self.generation(warp)
                .completion_issue(Issue::Action(action.id()), warp, None)
                .map_err(|e| self.diagnostics.error(e))?;
            self.commits.stripe(&action.id()).insert(action.id(), CommitRecord { entry, actors: actors.clone(), lifetime: Vec::new() });
            self.bind_give(warp, b, action.generation(), Release::Async, &actors, WarpMask::NONE)?;
        }
        Ok(())
    }

    /// A hook can run after its generation completed: it then releases what
    /// waited for its give.
    pub(super) fn record_arrivals(&self, b: SyncObject, generation: u64, count: u64, completing: bool) -> Result<(), CheckFailure> {
        let recorded = {
            let mut arrivals = self.arrivals.stripe(&(b, generation));
            let slot = arrivals.entry((b, generation)).or_default();
            *slot += count;
            *slot
        };
        let expected = self.barrier_expected.stripe(&b).get(&b).copied().flatten();
        if expected.is_some_and(|expected| recorded >= expected) {
            self.arrivals_done.insert((b, generation));
        }
        // A generation two back is past every arrival unless its hooks lag:
        // its count goes once it reached the expected one.
        if let Some(old) = generation.checked_sub(2) {
            if expected.is_none() || self.arrivals_done.contains(&(b, old)) {
                self.arrivals.stripe(&(b, old)).remove(&(b, old));
            }
        }
        if !completing && self.completed_generations.contains(&(b, generation)) {
            self.complete((b, generation))?;
        }
        Ok(())
    }

    pub(super) fn arrivals_recorded(&self, binding: &Binding) -> bool {
        let expected = self.barrier_expected.stripe(&binding.0).get(&binding.0).copied().flatten();
        match expected {
            Some(expected) => {
                self.arrivals_done.contains(binding) || self.arrivals.stripe(binding).get(binding).copied().unwrap_or(0) >= expected
            }
            None => true,
        }
    }

    pub(crate) fn tcgen_wait(&self, operation: &OperationContext, kind: TcgenWorkKind) -> Result<(), CheckFailure> {
        use TcgenWorkKind as Kind;
        let family = match kind {
            Kind::Load => Family::TcgenLd,
            Kind::Store => Family::TcgenSt,
        };
        let warp = operation.id().global_warp_id();
        let actor = ActorKey { family, warp, lane: WARP_ACTOR, stream: Stream::Main };
        // PTX: the wait covers every prior ld/st of its warp, in whatever task it was issued.
        let epoch = self.tcgen_issued.stripe(&actor).get(&actor).copied().unwrap_or(0);
        self.router.sync(warp, operation.active_mask(), SyncOp::TcgenWait { actor, epoch });
        if epoch > 0 {
            // G5: the wait covers every prior ld/st of its warp, and each
            // lane of a warp-collective ld/st issued its own part.
            let position = self.generation(warp).position(warp).map_err(|e| self.diagnostics.error(e))?;
            let mut lifetime = self.lifetime(warp);
            for lane in operation.active_mask() {
                for issuer in 0..WARP_SIZE {
                    lifetime.observed_own(warp, lane, ActorKey { lane: issuer as u8, ..actor }, position);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn group_issue(&self, issue: &AsyncIssueEffect, domain: AsyncGroupDomain) -> Result<(), CheckFailure> {
        let operation = issue.operation();
        let warp = operation.id().global_warp_id();
        for batch in issue.reads.iter().chain(&issue.writes) {
            self.pdl.check(batch, "asynchronous copy").map_err(|e| self.diagnostics.error(e))?;
        }
        let (read_family, write_family) = match domain {
            AsyncGroupDomain::Bulk => (Family::BulkRead, Family::BulkWrite),
            _ => (Family::CpAsync, Family::CpAsync),
        };
        // A bulk tensor copy reads its descriptor until its group's `.read` milestone (PTX 9.7.9.26.6.2).
        let descriptor = self
            .tma_descriptors
            .stripe(&warp)
            .get_mut(&warp)
            .and_then(Option::take)
            .and_then(|(op, span)| op.same_static_instruction(operation.id()).then_some(span));
        let mut lanes = Vec::new();
        for lane in operation.active_mask() {
            let read = ActorKey { family: read_family, warp, lane: lane as u8, stream: Stream::Main };
            let write = ActorKey { family: write_family, warp, lane: lane as u8, stream: Stream::Writes };
            let entry = self.instance_of(warp, lane);
            let mut instance = lock(&entry.instance);
            let mut sources = self.lane_spans(&issue.reads, Some(lane_mask(lane)))?;
            if let Some(descriptor) = descriptor {
                sources.push((PhysicalAccessKind::Read, Proxy::TensorMap, SpanSet::from_spans([descriptor])));
            }
            let destinations = self.lane_spans(&issue.writes, Some(lane_mask(lane)))?;
            let read_epoch = instance.async_issue(warp, lane, read, &sources, None, "async-group source read").map_err(|f| self.fault(f))?;
            let write_epoch = instance.async_issue(warp, lane, write, &destinations, None, "async-group destination write").map_err(|f| self.fault(f))?;
            drop(instance);
            let written = SpanSet::union_all(destinations.iter().map(|(_, _, spans)| spans));
            lanes.push((lane, entry, (read, read_epoch), (write, write_epoch), written));
        }
        self.bulk.stripe(issue.token()).insert(*issue.token(), BulkRecord { lanes });
        Ok(())
    }

    pub(crate) fn group_commit(&self, warp: usize, committed_groups: &[CommittedGroup]) -> Result<(), CheckFailure> {
        let mut slot = self.scopes.slot(warp);
        let Some(scope) = slot.as_mut() else { return Ok(()) };
        if !matches!(scope.marker.contract(), Some(Contract::BulkGroup | Contract::CpAsyncGroup)) {
            return Ok(());
        }
        let contract = scope.marker.contract_name().unwrap_or("?").to_owned();
        let Some(give) = scope.give.as_mut() else { return Ok(()) };
        give.bound = true;
        let give_id = give.id;
        let begun = Arc::clone(&give.occurrence);
        let groups = give.groups.clone();
        drop(slot);
        if committed_groups.is_empty() && groups.iter().any(|(_, _, pieces)| !pieces.is_empty()) {
            return Err(self.diagnostics.error(format!(
                "a {contract} give by warp {warp}: its commit_group committed no asynchronous operation"
            )));
        }
        for committed in committed_groups {
            let lane = committed.lane;
            let Some((entry, _, pieces)) = groups.iter().find(|(_, mask, _)| mask.contains(lane)) else { continue };
            if committed.members.is_empty() && !pieces.is_empty() {
                return Err(self.diagnostics.error(format!(
                    "a {contract} give by warp {warp} lane {lane}: its commit_group committed no asynchronous operation"
                )));
            }
            let (mut reads, mut writes, mut written) = (Vec::new(), Vec::new(), SpanSet::default());
            for member in &committed.members {
                let records = self.bulk.stripe(member);
                let Some(record) = records.get(member) else { continue };
                for (record_lane, _, read, write, destination) in &record.lanes {
                    if *record_lane == lane {
                        reads.push(*read);
                        writes.push(*write);
                        written = written.union(destination);
                    }
                }
            }
            let binding = (SyncObject::AsyncGroup { warp, lane, domain: committed.domain, read: false }, committed.ordinal);
            let key = guard(&begun).key;
            let placing = self.placing.stripe(&key);
            let (home, first) = self.bind_place(&begun, give_id, binding)?;
            if first {
                self.adopt(&self.root(&begun), &home, give_id, std::iter::once((entry, pieces.as_slice())));
            }
            guard(&home).bind(binding.0, binding.1);
            drop(placing);
            timed(&self.group_gives, &GLOBAL_LOCK_WAIT_US).insert(
                (warp, lane, committed.ordinal),
                GroupGive { occurrence: home, entry: entry.clone(), pieces: pieces.clone(), reads, writes, written, cta: self.cta(warp), binding, domain: committed.domain },
            );
        }
        Ok(())
    }

    pub(super) fn split_read_milestone(&self, part: GroupGive, binding: Binding) -> (Arc<Mutex<Occurrence>>, Binding) {
        let home = self.root(&part.occurrence);
        let (key, label, home_id) = {
            let o = guard(&home);
            (o.key, o.label.clone(), o.id)
        };
        let occurrence = self.bound_occurrence(key, binding).unwrap_or_else(|| {
            let occurrence = self.new_occurrence(key, label);
            guard(&occurrence).bind(binding.0, binding.1);
            self.by_generation.stripe(&binding).entry(binding).or_default().push(Arc::clone(&occurrence));
            occurrence
        });
        let id = guard(&occurrence).id;
        let spans = Piece::spans_of(&part.pieces);
        lock(&part.entry.instance).split_give(home_id, id, &spans);
        guard(&occurrence).add_give(part.entry, part.pieces, Coverage::Target(part.reads), part.cta, Release::Async, None);
        (occurrence, binding)
    }

    pub(super) fn group_gives_complete(&self, warp: usize, plan: &AsyncGroupWait) -> Result<(), CheckFailure> {
        let mut released = Vec::new();
        let mut completed = plan.groups.iter().map(|group| (group.lane, group.ordinal, group.full)).collect::<Vec<_>>();
        if !plan.read_only {
            // A full wait completes every group of the lane older than its `pending` most recent, in commit order
            // (PTX 9.7.9.26.1.1), also those an earlier `.read` wait already listed: their gives of written bytes
            // were left for it.
            let gives = timed(&self.group_gives, &GLOBAL_LOCK_WAIT_US);
            for &lane in &plan.lanes {
                let listed = completed.iter().filter(|(l, ..)| *l == lane).map(|(_, ordinal, _)| *ordinal).max();
                let bound = if plan.pending == 0 { Some(u64::MAX) } else { listed };
                let Some(bound) = bound else { continue };
                for (&(w, l, ordinal), give) in gives.iter() {
                    if w == warp && l == lane && ordinal <= bound && give.domain == plan.domain
                        && !completed.iter().any(|(cl, co, _)| *cl == lane && *co == ordinal)
                    {
                        completed.push((lane, ordinal, true));
                    }
                }
            }
        }
        let take_key = {
            let slot = self.scopes.slot(warp);
            slot.as_ref()
                .filter(|scope| matches!(scope.marker.contract(), Some(Contract::BulkGroup | Contract::CpAsyncGroup)) && scope.give.is_none())
                .map(|scope| {
                    let id = Self::by_handoff(&scope.marker, scope.mask).first().map_or(0, |(id, _)| *id);
                    self.occurrence_key(&scope.marker, warp, id)
                })
        };
        for (lane, ordinal, full) in completed {
            let give = {
                let mut gives = timed(&self.group_gives, &GLOBAL_LOCK_WAIT_US);
                let key = (warp, lane, ordinal);
                // A `.read` wait completes the group's source reads only (PTX 9.7.9.26.1.1). A bulk async-group
                // copies shared memory to global memory (its sources are shared, its destinations global): the wait
                // releases the shared pieces, whatever their permission (a source stage given back as W may be
                // rewritten), and keeps the global ones, and any of bytes a copy is known to write, for the full wait.
                let at_read = |give: &GroupGive, piece: &Piece| {
                    give.domain == AsyncGroupDomain::Bulk
                        && piece.spans.runs().iter().all(|run| run.storage.0 == PhysicalAccessSpace::Shared)
                        && !piece.spans.overlaps_set(&give.written)
                };
                if !full && gives.get(&key).is_some_and(|give| give.pieces.iter().any(|piece| !at_read(give, piece))) {
                    let give = gives.get_mut(&key).expect("checked above");
                    let snapshot = GroupGive { pieces: Vec::new(), ..give.clone() };
                    let (reads, writes): (Vec<Piece>, Vec<Piece>) =
                        std::mem::take(&mut give.pieces).into_iter().partition(|piece| at_read(&snapshot, piece));
                    give.pieces = writes;
                    let part = GroupGive { pieces: reads, ..give.clone() };
                    drop(gives);
                    if !part.pieces.is_empty() {
                        let milestone = (SyncObject::AsyncGroup { warp, lane, domain: part.domain, read: true }, ordinal);
                        released.push(self.split_read_milestone(part, milestone));
                    }
                    continue;
                }
                gives.remove(&key)
            };
            let Some(give) = give else { continue };
            let mut actors = give.reads.clone();
            if full {
                actors.extend(give.writes.iter().copied());
            }
            let home = self.root(&give.occurrence);
            guard(&home).add_give(give.entry, give.pieces, Coverage::Target(actors), give.cta, Release::Async, None);
            released.push((home, give.binding));
        }
        if let Some(key) = take_key {
            let mine = released.iter().filter(|(home, _)| guard(home).key == key).cloned().collect::<Vec<_>>();
            if let Some((first, binding)) = mine.first().cloned() {
                if mine.len() > 1 {
                    let placing = self.placing.stripe(&key);
                    for (other, _) in &mine[1..] {
                        let (into, from) = (self.root(&first), self.root(other));
                        if !Arc::ptr_eq(&into, &from) {
                            self.merge(&into, &from)?;
                        }
                    }
                    drop(placing);
                }
                if let Some(scope) = self.scopes.slot(warp).as_mut() {
                    scope.wait = Some(cert::Wait { barrier: binding.0, generation: binding.1, acquire: true, scope: MemoryScope::Cta });
                }
            }
        }
        for (_, binding) in released {
            self.complete(binding)?;
        }
        Ok(())
    }

    pub(crate) fn group_wait(&self, operation: &OperationContext, outcome: &AsyncGroupWait) -> Result<(), CheckFailure> {
        let warp = operation.id().global_warp_id();
        let mask = operation.active_mask();
        let mut observed: Vec<(Entry, ActorKey, usize)> = Vec::new();
        for group in &outcome.groups {
            let full = group.full;
            for member in &group.members {
                let mut bulk = self.bulk.stripe(member);
                let Some(record) = bulk.get(member) else { continue };
                for (lane, entry, read, write, _) in &record.lanes {
                    if !mask.contains(*lane) {
                        continue;
                    }
                    let mut instance = lock(&entry.instance);
                    instance.async_complete(read.0, None, Some(read.1));
                    observed.push((entry.clone(), read.0, *lane));
                    if full {
                        instance.async_complete(write.0, None, Some(write.1));
                        observed.push((entry.clone(), write.0, *lane));
                    }
                }
                if full {
                    bulk.remove(member);
                }
            }
        }
        // A lane's wait observes its own copies only.
        for (entry, actor, lane) in observed {
            lock(&entry.instance).observe_actor(warp, lane_mask(lane), actor, false);
        }
        self.group_gives_complete(warp, outcome)
    }
}
