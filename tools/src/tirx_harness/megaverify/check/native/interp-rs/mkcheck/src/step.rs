//! One step's effects, checked. A warp step is one instruction: its effects are checked in the order
//! listed, with the few that are checked as one call (a run of `BarrierInit`, `ExpectTx`, `CompleteTx` or
//! `ArriveOn` targets) grouped.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use numsim_core::arena::{AllocId, ByteSpan};
use numsim_core::effect::{CompletionTarget, Effect, ObjId, PermStatus, Permission, Step, TcgenLifecycle};
use numsim_core::observe::{AccessKind, AsyncClass, FenceEvent, IssueAccess, LaneValues, Side, TcgenIssue, Window};
use numsim_core::program::{MarkerId, Proxy, Sem};
use numsim_core::sync::completion::AsyncId;
use numsim_core::sync::{async_group, AsyncKind};
use numsim_core::value::LaneMask;

use super::launch::{group_domain, lane_accesses, operation, semantics, Delta, Shared, Tables, DESCRIPTOR_BYTES};
use crate::{
    AsyncGroupDomain, AsyncGroupWait, AsyncIssueEffect, AsyncTokenId, CheckFailure, ClusterBarrierId, CommittedGroup,
    CompletedGroup, MbarrierArrival, MemoryAccessSemantics, MemoryOrder, MemoryScope, MkMarkerEffect, MkPermission,
    NamedBarrierId, OperationContext, PhysicalAccessBatch, PhysicalAccessDescriptor, PhysicalAccessKind,
    PhysicalAccessSpace, PhysicalBarrierId, PhysicalByteSpan, PhysicalCompletionAction, PhysicalCompletionActionId,
    ProxyAsyncFenceScope, TcgenWorkKind, TensorMapObservation, WarpMask,
};

/// What one cluster's steps leave for its later steps. A forked stream holds its cluster's.
#[derive(Default)]
pub(super) struct Cluster {
    /// Per copy without a group, its target count and the targets landed so far: a multicast lands on every
    /// CTA's barrier.
    payloads: HashMap<u64, (usize, Vec<(PhysicalBarrierId, u64)>)>,
    /// Completion actions (arrive-on, tcgen05.commit) that land when their generation closes.
    deferred: HashMap<(PhysicalBarrierId, u64), Vec<PhysicalCompletionAction>>,
    /// Per (warp, lane, domain), the committed async groups not yet waited on fully.
    groups: HashMap<(usize, usize, AsyncGroupDomain), Vec<(u64, Vec<AsyncTokenId>)>>,
    /// Per warp, the barriers it initialized since its last `fence.mbarrier_init`.
    inits: HashMap<usize, Vec<PhysicalBarrierId>>,
    named_expected: HashMap<(NamedBarrierId, u64), u64>,
    /// Per warp, the completion actions it created (their ids).
    actions: HashMap<usize, u64>,
    acquired_cta: HashSet<(usize, AllocId, u64)>,
    acquired_thread: HashSet<(usize, usize, AllocId, u64)>,
}

/// An `Effect::Access`'s fields.
struct Access<'e> {
    site: u32,
    kind: AccessKind,
    alloc: AllocId,
    spans: &'e [(u8, ByteSpan)],
    proxy: Proxy,
    sem: Sem,
    scope: MemoryScope,
    atomic: bool,
    operand: u8,
    written: &'e [(u8, ByteSpan, u64)],
}

impl<'e> Access<'e> {
    fn of(e: &'e Effect, site: u32) -> Option<Self> {
        let Effect::Access { kind, alloc, spans, proxy, sem, scope, atomic, operand, written, .. } = e else { return None };
        Some(Access {
            site,
            kind: *kind,
            alloc: *alloc,
            spans,
            proxy: *proxy,
            sem: *sem,
            scope: *scope,
            atomic: *atomic,
            operand: *operand,
            written,
        })
    }
}

fn mask(lanes: LaneMask) -> WarpMask {
    WarpMask(lanes.bits())
}

/// The state one step is checked against.
pub(super) struct Check<'a> {
    pub(super) shared: &'a Shared,
    pub(super) tables: &'a Tables,
    pub(super) delta: &'a mut Delta,
    pub(super) cluster: &'a mut Cluster,
    pub(super) failed: &'a mut Option<CheckFailure>,
}

impl Check<'_> {
    pub(super) fn check(&mut self, result: Result<(), CheckFailure>) {
        if let Err(error) = result {
            self.failed.get_or_insert(error);
        }
    }

    fn barrier(&self, obj: ObjId) -> Option<PhysicalBarrierId> {
        let ObjId::Mbarrier { cta, alloc, offset } = obj else { return None };
        let cta = self.shared.order.cta(cta.0);
        let key = self.tables.storage(alloc).map_or(u64::from(cta), |(_, key)| key);
        Some(PhysicalBarrierId::new(key, offset as usize, cta as usize))
    }

    /// Ids are per warp, so they do not depend on how clusters' steps
    /// interleave.
    fn action(&mut self, warp: usize, barrier: PhysicalBarrierId, generation: u64, arrivals: u64) -> PhysicalCompletionAction {
        let n = self.cluster.actions.entry(warp).or_default();
        *n += 1;
        let id = ((warp as u64 + 1) << 32) | *n;
        PhysicalCompletionAction { id: PhysicalCompletionActionId(id), barrier, generation, arrivals }
    }

    fn defer(&mut self, action: PhysicalCompletionAction) {
        self.cluster.deferred.entry((action.barrier, action.generation)).or_default().push(action);
    }

    fn land_deferred(&mut self, barrier: PhysicalBarrierId, generation: u64) -> Result<(), CheckFailure> {
        for action in self.cluster.deferred.remove(&(barrier, generation)).unwrap_or_default() {
            self.shared.state.physical_completion(&action, false)?;
        }
        Ok(())
    }

    /// One warp instruction (`warp` in the checker's numbering). `verdicts`: per `WordWait` of the step, per lane
    /// group, the accepted writes as bits of the word's history.
    pub(super) fn warp_step(&mut self, warp: usize, step: &Step, verdicts: &[Vec<(LaneMask, Vec<u64>)>]) -> Result<(), CheckFailure> {
        let epoch = step.id.seq;
        let site = step.site.0;
        let effects = &step.effects;
        let op = |lanes: LaneMask| operation(warp, site, epoch, mask(lanes));
        // A TMA consumes its descriptor when it is issued: the descriptor read first.
        for a in effects.iter().filter_map(|e| Access::of(e, site)) {
            if a.proxy == Proxy::TensorMap {
                self.descriptor_read(warp, epoch, &a)?;
            }
        }
        let completions: Vec<(AsyncTokenId, Side, WarpMask)> = effects
            .iter()
            .filter_map(|e| match e {
                Effect::AsyncObserved { op, side, lanes } => Some((AsyncTokenId(op.0), *side, mask(*lanes))),
                _ => None,
            })
            .collect();
        // A wait_until's exiting load is the wait itself (its verdicts), not an access.
        let waited: Vec<(AllocId, ByteSpan)> = effects
            .iter()
            .filter_map(|e| match e {
                Effect::WordWait { alloc, span, .. } => Some((*alloc, *span)),
                _ => None,
            })
            .collect();
        let mut word_waits = verdicts.iter();
        let mut i = 0;
        while i < effects.len() {
            let e = &effects[i];
            i += 1;
            match e {
                Effect::Access { proxy: Proxy::TensorMap, .. } => {}
                Effect::Access { kind: AccessKind::Read, alloc, spans, .. }
                    if spans.iter().all(|&(_, s)| waited.contains(&(*alloc, s))) && !waited.is_empty() => {}
                Effect::Access { .. } => {
                    let a = Access::of(e, site).expect("an access");
                    self.access(warp, epoch, &a)?
                }
                Effect::TaskEnter { task, item } | Effect::TaskExit { task, item } => {
                    let marker = self.marker(*task, item.clone(), &[], &[])?;
                    self.shared.state.observe_marker(&op(step.lanes), &marker)?
                }
                Effect::LinkOpBegin { marker, handoff, at, resources } => {
                    let values = std::iter::once(&**handoff).chain(at).copied().collect();
                    let marker = self.marker(*marker, values, &[], resources)?;
                    self.shared.state.observe_marker(&op(step.lanes), &marker)?
                }
                Effect::LinkOp(link) => {
                    let values = std::iter::once(&link.handoff).chain(&link.at).copied().collect();
                    let marker = self.marker(link.marker, values, &link.owns, &link.resources)?;
                    self.shared.state.observe_marker(&op(step.lanes), &marker)?
                }
                Effect::LinkOpEnd { marker } => {
                    // Its values are its operation's (the begin's); the checker reads them there.
                    let marker = self.marker(*marker, Vec::new(), &[], &[])?;
                    self.shared.state.observe_marker(&op(step.lanes), &marker)?
                }
                Effect::WarpSync { mask: m, collective } => {
                    let m = mask(*m);
                    if *collective {
                        self.shared.state.collective_rendezvous(warp, m);
                    } else {
                        self.shared.state.warp_sync(warp, m)?
                    }
                }
                Effect::GridDependency { wait: true } => self.shared.state.grid_dependency(&op(step.lanes), true),
                // `launch_dependents` only lets dependent grids start.
                Effect::GridDependency { wait: false } => {}
                Effect::Fence { fence, lanes } => self.fence(warp, &op(*lanes), *fence)?,
                Effect::Arrive { obj, gen, lanes, release, scope, count, drop, expected } => {
                    let m = mask(*lanes);
                    match *obj {
                        ObjId::Named { cta, id } => {
                            let barrier = NamedBarrierId::new(self.shared.order.cta(cta.0) as usize, u32::from(id));
                            let expected = expected.unwrap_or(0);
                            self.cluster.named_expected.insert((barrier, *gen), expected);
                            self.shared.state.named_arrive(warp, barrier, *gen, m, expected, true)?
                        }
                        ObjId::Cluster { cluster } => {
                            self.shared.state.cluster_arrive(warp, ClusterBarrierId(cluster as usize), *gen, m, release.unwrap_or(true))?
                        }
                        ObjId::Grid => self.shared.state.grid_arrive(warp, *gen, m),
                        ObjId::Mbarrier { .. } => {
                            let Some(barrier) = self.barrier(*obj) else { continue };
                            // The arrival completed its generation: `GenClosed` follows it.
                            let completed = matches!(effects.get(i), Some(Effect::GenClosed { obj: o, gen: g }) if o == obj && g == gen);
                            if completed {
                                self.land_deferred(barrier, *gen)?;
                            }
                            let arrival = MbarrierArrival {
                                barrier,
                                scope: scope.unwrap_or(MemoryScope::Cta),
                                release: release.unwrap_or(true),
                                drop: *drop,
                                count: *count,
                                generation: *gen,
                                completed,
                            };
                            self.shared.state.mbarrier_arrivals(&op(*lanes), &[(m, arrival)])?
                        }
                    }
                }
                Effect::Wait { obj, gen, lanes, acquire, scope } => {
                    let m = mask(*lanes);
                    match (*obj, *gen) {
                        (ObjId::Named { cta, id }, Some(gen)) => {
                            let barrier = NamedBarrierId::new(self.shared.order.cta(cta.0) as usize, u32::from(id));
                            let expected = self.cluster.named_expected.get(&(barrier, gen)).copied().unwrap_or(0);
                            self.shared.state.named_resume(warp, barrier, gen, expected, m)?
                        }
                        (ObjId::Cluster { cluster }, Some(gen)) => {
                            let participants = (self.shared.topology.ctas_per_cluster() * self.shared.topology.warps_per_cta()) as u64;
                            self.shared.state.cluster_resume(warp, ClusterBarrierId(cluster as usize), gen, participants, m)?
                        }
                        (ObjId::Grid, Some(gen)) => {
                            let participants = (self.shared.topology.ctas_per_cluster() * self.shared.topology.warps_per_cta()) as u64;
                            self.shared.state.grid_resume(warp, gen, participants, m)?
                        }
                        (ObjId::Mbarrier { .. }, gen) => {
                            let Some(barrier) = self.barrier(*obj) else { continue };
                            let (acquire, scope) = (acquire.unwrap_or(true), scope.unwrap_or(MemoryScope::Cta));
                            self.shared.state.mbarrier_wait(&op(*lanes), barrier, gen, acquire, scope)?
                        }
                        _ => {}
                    }
                }
                Effect::BarrierInit { count, .. } => {
                    let mut barriers = Vec::new();
                    let mut j = i - 1;
                    while let Some(Effect::BarrierInit { obj, .. }) = effects.get(j) {
                        barriers.extend(self.barrier(*obj));
                        j += 1;
                    }
                    i = j;
                    self.cluster.inits.entry(warp).or_default().extend(barriers.iter().copied());
                    self.shared.state.mbarrier_init(warp, mask(step.lanes), &barriers, *count)?;
                }
                Effect::ExpectTx { .. } => {
                    let mut targets = Vec::new();
                    let mut j = i - 1;
                    while let Some(Effect::ExpectTx { obj, gen, .. }) = effects.get(j) {
                        targets.extend(self.barrier(*obj).map(|b| (b, *gen)));
                        j += 1;
                    }
                    i = j;
                    self.shared.state.mbarrier_expect_tx(warp, mask(step.lanes), &targets)?
                }
                Effect::CompleteTx { .. } => {
                    // mbarrier.complete_tx: an issue and its landing, per target.
                    let operation = op(step.lanes);
                    let mut completions = Vec::new();
                    let mut landed = Vec::new();
                    let mut j = i - 1;
                    while let Some(Effect::CompleteTx { obj, gen, .. }) = effects.get(j) {
                        j += 1;
                        let completed = matches!(effects.get(j), Some(Effect::GenClosed { obj: o, .. }) if o == obj);
                        if completed {
                            j += 1;
                        }
                        let Some(barrier) = self.barrier(*obj) else { continue };
                        let action = self.action(operation.id().global_warp_id(), barrier, *gen, 0);
                        completions.push((barrier, action.id));
                        landed.push((action, completed));
                    }
                    i = j;
                    self.shared.state.explicit_complete_tx(&operation, &completions)?;
                    for (action, completed) in landed {
                        self.shared.state.explicit_tx_unclaimed(&action);
                        self.shared.state.physical_completion(&action, completed)?;
                    }
                }
                Effect::ArriveOn { .. } => {
                    // One target per arriving lane.
                    let mut actions = Vec::new();
                    let mut j = i - 1;
                    while let Some(&Effect::ArriveOn { obj, gen, lane, arrivals }) = effects.get(j) {
                        j += 1;
                        let Some(barrier) = self.barrier(obj) else { continue };
                        let action = self.action(warp, barrier, gen, arrivals);
                        self.defer(action);
                        actions.push((usize::from(lane), action));
                    }
                    i = j;
                    self.shared.state.cp_async_arrive(warp, &actions)?
                }
                Effect::GroupCommit { lane, domain, ordinal, ops } => {
                    let domain = group_domain(*domain);
                    let members = ops.iter().map(|o| AsyncTokenId(o.0)).collect::<Vec<_>>();
                    let queue = self.cluster.groups.entry((warp, usize::from(*lane), domain)).or_default();
                    queue.push((*ordinal, members.clone()));
                    let committed = CommittedGroup { lane: usize::from(*lane), ordinal: *ordinal, domain, members };
                    self.shared.state.group_commit(warp, &[committed])?
                }
                Effect::GroupWait { domain, pending, read } => {
                    self.group_wait(warp, &op(step.lanes), group_domain(*domain), *pending, *read, &completions)?
                }
                Effect::TcgenWait { store } => {
                    let kind = if *store { TcgenWorkKind::Store } else { TcgenWorkKind::Load };
                    self.shared.state.tcgen_wait(&op(step.lanes), kind)?
                }
                Effect::TcgenLifecycle { op: what, cta_group } => {
                    self.shared.state.tcgen_lifecycle(&op(step.lanes), *cta_group, *what == TcgenLifecycle::Dealloc)?
                }
                Effect::DeclareWord { alloc, span, value } => self.shared.declare_word(self.tables, *alloc, *span, *value),
                Effect::WordWait { alloc, span, scope, initial, comparison, .. } => {
                    let groups = word_waits.next().map(Vec::as_slice).unwrap_or_default();
                    let Some((_, bytes)) = self.tables.span(*alloc, *span) else { continue };
                    let semantics = MemoryAccessSemantics { order: MemoryOrder::Acquire, scope: Some(*scope), proxy: Proxy::Generic, mmio: false };
                    for (lanes, accepted) in groups {
                        for lane in lanes.lanes() {
                            let comparison = comparison.as_ref().map(|(code, threshold)| (*code, threshold[lane]));
                            self.shared.state.word_wait_verdict(warp, lane, bytes, accepted, *initial, comparison, semantics)?;
                        }
                    }
                }
                Effect::AsyncIssue(issue) => match &issue.tcgen {
                    Some(tcgen) => self.tcgen_issue(&op(issue.lanes), tcgen, &issue.completes, &issue.delivered)?,
                    None => {
                        let i = &**issue;
                        self.async_issue(&op(i.lanes), AsyncTokenId(i.op.0), i.kind, i.class, i.proxy, i.group, &i.accesses, &i.completes)?
                    }
                },
                _ => {}
            }
        }
        Ok(())
    }

    /// A warp's memory access.
    fn access(&mut self, warp: usize, epoch: u64, a: &Access<'_>) -> Result<(), CheckFailure> {
        let Some((space, _)) = self.tables.storage(a.alloc) else { return Ok(()) };
        if a.kind != AccessKind::Read && a.proxy == Proxy::Generic && space == PhysicalAccessSpace::Global {
            for &(_, span) in a.spans {
                self.descriptor_write(a.alloc, span);
            }
        }
        let kind = match a.kind {
            AccessKind::Read => PhysicalAccessKind::Read,
            AccessKind::Write => PhysicalAccessKind::Write,
            AccessKind::Rmw => PhysicalAccessKind::AtomicReadModifyWrite,
        };
        let (order, scope) = semantics(a.sem, a.scope, a.atomic);
        let mut spans: Vec<(usize, PhysicalByteSpan)> = Vec::with_capacity(a.spans.len());
        for &(lane, span) in a.spans {
            let lane = if lane == numsim_core::observe::ALL_LANES { 0 } else { lane as usize };
            if let Some((_, bytes)) = self.tables.span(a.alloc, span) {
                spans.push((lane, bytes));
            }
        }
        let (lanes, lane_mask) = lane_accesses(spans);
        if lanes.is_empty() {
            return Ok(());
        }
        let buffer = self.shared.site_buffer(a.site, a.operand);
        let mut batch = PhysicalAccessBatch {
            operation: operation(warp, a.site, epoch, lane_mask),
            descriptor: PhysicalAccessDescriptor {
                kind,
                space,
                semantics: MemoryAccessSemantics { order, scope, proxy: a.proxy, mmio: a.sem == Sem::Mmio },
            },
            lanes,
            logical_buffer: buffer.map(|(name, _)| Arc::clone(name)),
            logical_access: None,
            values: [None; 32],
        };
        for &(lane, span) in a.spans {
            if let Some(&(_, _, value)) = a.written.iter().find(|w| w.1 == span && w.0 == lane) {
                batch.values[lane as usize] = Some(value);
            }
        }
        batch.logical_access = buffer.and_then(|&(_, resource)| resource).and_then(|resource| self.logical_access(a, resource));
        self.shared.state.observe_access(&batch)
    }

    /// The access's element coordinates in the link resource `resource`, from where the resource starts.
    fn logical_access(&self, a: &Access<'_>, resource: usize) -> Option<crate::LogicalAccess> {
        let &(alloc, base, itemsize) = self.delta.resource_at.get(&resource).or_else(|| self.tables.resource_at.get(&resource))?;
        if alloc != a.alloc || itemsize == 0 {
            return None;
        }
        let mut coordinates = numsim_core::value::splat(-1_i64);
        for &(lane, span) in a.spans {
            if (lane as usize) < 32 && span.start >= base {
                coordinates[lane as usize] = ((span.start - base) / itemsize) as i64;
            }
        }
        Some(crate::LogicalAccess::new(resource, vec![coordinates]))
    }

    fn descriptor_write(&mut self, alloc: AllocId, span: ByteSpan) {
        if span.len == 0 {
            return;
        }
        for block in span.start / DESCRIPTOR_BYTES..=(span.end() - 1) / DESCRIPTOR_BYTES {
            self.delta.written.insert((alloc, block));
        }
    }

    fn descriptor_acquire(&mut self, cta: usize, warp: usize, lanes: WarpMask, alloc: AllocId, offset: u64, gpu: bool) {
        let block = offset / DESCRIPTOR_BYTES;
        self.cluster.acquired_cta.insert((cta, alloc, block));
        if gpu {
            for lane in lanes {
                self.cluster.acquired_thread.insert((warp, lane, alloc, block));
            }
        }
    }

    fn descriptor_check(&self, cta: usize, warp: usize, lane: usize, alloc: AllocId, offset: u64) -> Result<(), CheckFailure> {
        let block = offset / DESCRIPTOR_BYTES;
        let current = self.shared.descriptor_launch;
        let written = if self.delta.written.contains(&(alloc, block)) { Some(current) } else { self.tables.written.get(&(alloc, block)).copied() };
        let Some(launch) = written else { return Ok(()) };
        if !self.cluster.acquired_cta.contains(&(cta, alloc, block)) {
            return Err(CheckFailure::message(
                "TensorMap descriptor latest published generation is not acquired within this CTA (no fence.proxy.tensormap::generic.acquire of it)",
            ));
        }
        if launch < current && !self.cluster.acquired_thread.contains(&(warp, lane, alloc, block)) {
            return Err(CheckFailure::message(
                "TensorMap image contains prior-launch writes without exact acquire by the issuing thread",
            ));
        }
        Ok(())
    }

    fn descriptor_read(&mut self, warp: usize, epoch: u64, a: &Access<'_>) -> Result<(), CheckFailure> {
        // A descriptor in a kernel parameter is the host's: nothing to hold.
        if self.tables.parameters.contains(&a.alloc) {
            return Ok(());
        }
        let Some((PhysicalAccessSpace::Global, span)) = a.spans.first().and_then(|&(_, s)| self.tables.span(a.alloc, s)) else {
            return Ok(());
        };
        let lanes = a.spans.iter().fold(WarpMask::NONE, |m, &(lane, _)| m.or(WarpMask(1 << lane)));
        let cta = warp / self.shared.topology.warps_per_cta().max(1);
        for &(lane, s) in a.spans {
            self.descriptor_check(cta, warp, usize::from(lane), a.alloc, s.start)?;
        }
        self.shared.state.tensormap_consume(&operation(warp, a.site, epoch, lanes), span)
    }

    fn fence(&mut self, warp: usize, operation: &OperationContext, fence: FenceEvent) -> Result<(), CheckFailure> {
        match fence {
            FenceEvent::AcqRel(scope) => self.shared.state.memory_fence(warp, MemoryOrder::AcqRel, scope, false),
            FenceEvent::Sc(scope) => self.shared.state.memory_fence(warp, MemoryOrder::Sc, scope, false),
            FenceEvent::ReleaseSharedCta => self.shared.state.memory_fence(warp, MemoryOrder::Release, MemoryScope::Cluster, true),
            FenceEvent::ProxyAsync(window) => {
                let scope = match window {
                    None => ProxyAsyncFenceScope::All,
                    Some(Window::Global) => ProxyAsyncFenceScope::Global,
                    Some(Window::SharedCta) => ProxyAsyncFenceScope::SharedCta,
                    Some(Window::SharedCluster) => ProxyAsyncFenceScope::SharedCluster,
                };
                self.shared.state.proxy_async_fence(operation, scope);
                self.shared.state.lamport_fence(operation, scope);
                Ok(())
            }
            FenceEvent::TcgenBefore => self.shared.state.tcgen_fence(operation, true),
            FenceEvent::TcgenAfter => self.shared.state.tcgen_fence(operation, false),
            FenceEvent::MbarrierInit => {
                let barriers = self.cluster.inits.remove(&warp).unwrap_or_default();
                self.shared.state.mbarrier_init_fence(warp, &barriers)
            }
            FenceEvent::ProxyAlias => Ok(()),
            FenceEvent::TensormapRelease { scope } => self.shared.state.tensormap(operation, TensorMapObservation::Release { scope }),
            FenceEvent::TensormapAcquire { scope, alloc, span } => {
                let cta = warp / self.shared.topology.warps_per_cta().max(1);
                self.descriptor_acquire(cta, warp, operation.active_mask(), alloc, span.start, scope >= MemoryScope::Gpu);
                let Some((_, descriptor)) = self.tables.span(alloc, span) else { return Ok(()) };
                let lane = operation.active_mask().first().unwrap_or(0);
                self.shared.state.tensormap(operation, TensorMapObservation::Acquire { descriptor, lane, scope })
            }
        }
    }

    /// `completions`: the operations the step observed complete.
    fn group_wait(
        &mut self,
        warp: usize,
        operation: &OperationContext,
        domain: AsyncGroupDomain,
        pending: u64,
        read: bool,
        completions: &[(AsyncTokenId, Side, WarpMask)],
    ) -> Result<(), CheckFailure> {
        let lanes = operation.active_mask().into_iter().collect::<Vec<_>>();
        let mut groups = Vec::new();
        for &lane in &lanes {
            let Some(queue) = self.cluster.groups.get_mut(&(warp, lane, domain)) else { continue };
            let done = |op: &AsyncTokenId| completions.iter().any(|(o, _, m)| o == op && m.contains(lane));
            let covered = queue.iter().filter(|(_, members)| members.iter().any(done) || (members.is_empty())).cloned().collect::<Vec<_>>();
            let keep = queue.len().saturating_sub(pending as usize);
            for (index, (ordinal, members)) in queue.iter().enumerate() {
                if index < keep && (covered.iter().any(|(o, _)| o == ordinal) || members.is_empty()) {
                    groups.push(CompletedGroup { lane, ordinal: *ordinal, full: !read, members: members.clone() });
                }
            }
            if !read {
                queue.drain(..keep);
            }
        }
        let wait = AsyncGroupWait { domain, read_only: read, pending, lanes, groups };
        self.shared.state.group_wait(operation, &wait)
    }

    /// A marker effect as the checker takes it (`values`: Task item values, or the handoff id followed by the link's
    /// positions).
    fn marker(
        &mut self,
        marker: MarkerId,
        mut values: Vec<LaneValues>,
        owns: &[Permission],
        resources: &[Option<(AllocId, u64)>],
    ) -> Result<MkMarkerEffect, CheckFailure> {
        let shared = self.shared;
        let setup = &shared.markers[marker.0 as usize];
        if setup.info.task.is_some() {
            return Ok(MkMarkerEffect::new(Arc::clone(&setup.info), values, []));
        }
        let mut permissions = Vec::with_capacity(owns.len());
        for p in owns {
            // Kernel-parameter bytes (a `__grid_constant__` descriptor) and
            // thread-private memory: as their accesses, permissions on them
            // are not observed.
            if p.status == PermStatus::Ok && self.only_unobserved_bytes(p) {
                continue;
            }
            permissions.push(self.permission(p)?);
        }
        // Where the link's resources live, for the accesses that name them.
        for (&(resource, itemsize), position) in setup.resources.iter().zip(resources) {
            if let (Some(itemsize), Some((alloc, base))) = (itemsize, position) {
                self.delta.resource_at.insert(resource, (*alloc, *base, itemsize));
            }
        }
        if values.is_empty() {
            values.push(numsim_core::value::splat(0));
        }
        Ok(MkMarkerEffect::new(Arc::clone(&setup.info), values, permissions))
    }

    /// `p` names bytes, all of them in storage the checker does not observe (thread-private memory).
    fn only_unobserved_bytes(&self, p: &Permission) -> bool {
        let mut allocs = p.bytes.iter().flat_map(|(_, spans)| spans.iter().map(|&(alloc, _)| alloc)).peekable();
        allocs.peek().is_some() && allocs.all(|alloc| !self.tables.storage.contains_key(&alloc))
    }

    fn permission(&mut self, p: &Permission) -> Result<MkPermission, CheckFailure> {
        let shared = self.shared;
        let decl = &shared.permissions[p.perm.0 as usize];
        match &p.status {
            PermStatus::Error(error) => return Err(CheckFailure::message(error.clone())),
            PermStatus::Unresolved(reason) => {
                return Err(CheckFailure::incomplete(format!("permission on {}: {reason}", decl.buffer)))
            }
            PermStatus::Ok => {}
        }
        if let Some(id) = decl.collection {
            return Ok(MkPermission::collection_reference(id));
        }
        let name = p.name.as_deref().map_or_else(|| Arc::clone(&decl.buffer), Arc::from);
        let mut global = Vec::new();
        for (lanes, spans) in &p.bytes {
            let spans = spans.iter().filter_map(|&(alloc, span)| self.tables.span(alloc, span).map(|(_, b)| b)).collect::<Box<[_]>>();
            global.push((mask(*lanes), spans));
        }
        let mut view = Vec::new();
        for &(lanes, alloc, span) in &p.view {
            if let Some((_, bytes)) = self.tables.span(alloc, span) {
                view.push((mask(lanes), bytes));
            }
        }
        Ok(MkPermission::new(
            decl.kind,
            decl.resource,
            name,
            Arc::clone(&decl.scope),
            Arc::clone(&decl.dtype),
            p.shape.iter().copied(),
            p.ranges.iter().copied(),
            p.ctas,
        )
        .with_global_spans(global)
        .with_view_spans(view))
    }

    /// A copy (TMA, bulk copy, cp.async, st.async) issued: its bytes, and where it completes.
    #[allow(clippy::too_many_arguments)]
    fn async_issue(
        &mut self,
        operation: &OperationContext,
        token: AsyncTokenId,
        kind: AsyncKind,
        class: AsyncClass,
        proxy: Proxy,
        group: Option<async_group::Domain>,
        accesses: &[IssueAccess],
        completes: &[CompletionTarget],
    ) -> Result<(), CheckFailure> {
        match class {
            AsyncClass::Copy => {
                let mut issue = self.issue_effect(operation, token, proxy, kind, accesses);
                self.shared.state.lamport_issue(&mut issue)?;
                match group {
                    // Its group's members come with the commit (`GroupCommit`).
                    Some(domain) => self.shared.state.group_issue(&issue, group_domain(domain)),
                    None => {
                        let barriers = completes.iter().filter_map(|t| self.barrier(t.obj)).collect::<Vec<_>>();
                        self.cluster.payloads.insert(token.0, (barriers.len(), Vec::new()));
                        self.shared.state.async_payload(&issue, &barriers)
                    }
                }
            }
            AsyncClass::TcgenCommit | AsyncClass::TcgenPipelined | AsyncClass::TcgenLd | AsyncClass::TcgenSt => {
                Err(CheckFailure::incomplete("a tcgen05 operation without its issue facts"))
            }
        }
    }

    fn issue_effect(&self, operation: &OperationContext, token: AsyncTokenId, proxy: Proxy, kind: AsyncKind, accesses: &[IssueAccess]) -> AsyncIssueEffect {
        // st.async and cp.async land in the generic proxy.
        let proxy = match kind {
            AsyncKind::StAsync | AsyncKind::CpAsync => Proxy::Generic,
            _ => proxy,
        };
        let mut reads: HashMap<PhysicalAccessSpace, Vec<(usize, PhysicalByteSpan)>> = HashMap::new();
        let mut writes: HashMap<PhysicalAccessSpace, Vec<(usize, PhysicalByteSpan)>> = HashMap::new();
        // A reduction's destination is read-modify-write (what ADD covers).
        let reduce = accesses.iter().any(|a| a.reduce);
        for access in accesses {
            let Some((space, bytes)) = self.tables.span(access.alloc, access.span) else { continue };
            let side = if access.write { &mut writes } else { &mut reads };
            side.entry(space).or_default().push((access.lane as usize, bytes));
        }
        let batches = |by: HashMap<PhysicalAccessSpace, Vec<(usize, PhysicalByteSpan)>>, kind: PhysicalAccessKind| {
            let mut out = by
                .into_iter()
                .map(|(space, spans)| PhysicalAccessBatch::weak(operation.clone(), kind, space, proxy, lane_accesses(spans).0))
                .collect::<Vec<_>>();
            out.sort_by_key(|b| b.descriptor.space);
            out
        };
        AsyncIssueEffect {
            operation: operation.clone(),
            token,
            reads: batches(reads, PhysicalAccessKind::Read),
            writes: batches(writes, if reduce { PhysicalAccessKind::AtomicReadModifyWrite } else { PhysicalAccessKind::Write }),
        }
    }

    /// A tcgen05 operation issued (`delivered`: the accesses tcgen05.ld/st made within the instruction).
    fn tcgen_issue(
        &mut self,
        operation: &OperationContext,
        tcgen: &TcgenIssue,
        completes: &[CompletionTarget],
        delivered: &[Effect],
    ) -> Result<(), CheckFailure> {
        use numsim_core::observe::TcgenOp;
        let cta_group = u32::from(tcgen.cta_group.max(1));
        if tcgen.op == TcgenOp::Commit {
            let mut actions = Vec::new();
            for target in completes {
                let Some(barrier) = self.barrier(target.obj) else { continue };
                let action = self.action(operation.id().global_warp_id(), barrier, target.gen, target.arrivals);
                self.defer(action);
                actions.push(action);
            }
            return self.shared.state.tcgen_commit_issue(operation, cta_group, &actions);
        }
        let lane = operation.active_mask().first().unwrap_or(0);
        let mut accesses = Vec::new();
        let mut operands = Vec::new();
        let batch = |tables: &Tables, kind: PhysicalAccessKind, spans: Vec<(usize, AllocId, ByteSpan)>| -> Option<PhysicalAccessBatch> {
            let mut space = None;
            let mut bytes = Vec::with_capacity(spans.len());
            for (lane, alloc, span) in spans {
                let Some((s, b)) = tables.span(alloc, span) else { continue };
                space = Some(s);
                bytes.push((lane, b));
            }
            let space = space?;
            // Commit-tracked work (mma, cp) reads shared memory through the async proxy; tensor-memory accesses are
            // generic.
            let commit_tracked = !matches!(tcgen.op, TcgenOp::Load | TcgenOp::Store);
            let proxy = if commit_tracked && space == PhysicalAccessSpace::Shared { Proxy::Async } else { Proxy::Generic };
            Some(PhysicalAccessBatch::weak(operation.clone(), kind, space, proxy, lane_accesses(bytes).0))
        };
        match tcgen.op {
            TcgenOp::Load | TcgenOp::Store => {
                let (kind, operand) = if tcgen.op == TcgenOp::Load {
                    (PhysicalAccessKind::Read, crate::TcgenOperand::LoadRead)
                } else {
                    (PhysicalAccessKind::Write, crate::TcgenOperand::StoreWrite)
                };
                let spans = delivered
                    .iter()
                    .filter_map(|e| match e {
                        Effect::Access { alloc, spans, .. } => Some(spans.iter().map(move |&(l, s)| (l as usize, *alloc, s))),
                        _ => None,
                    })
                    .flatten()
                    .collect::<Vec<_>>();
                if let Some(b) = batch(self.tables, kind, spans) {
                    accesses.push(b);
                    operands.push(operand);
                }
            }
            _ => {
                for (role, spans) in &tcgen.operands {
                    let operand = crate::TcgenOperand::from(*role);
                    let kind = if role.writes() { PhysicalAccessKind::Write } else { PhysicalAccessKind::Read };
                    let spans = spans.iter().map(|&(alloc, span)| (lane, alloc, span)).collect();
                    if let Some(b) = batch(self.tables, kind, spans) {
                        accesses.push(b);
                        operands.push(operand);
                    }
                }
            }
        }
        let class = tcgen.class.map(|(m, n, kind, accumulator)| {
            let dtype = match accumulator {
                1 => crate::TcgenAccumulatorDtype::F16,
                2 => crate::TcgenAccumulatorDtype::I32,
                _ => crate::TcgenAccumulatorDtype::F32,
            };
            crate::TcgenMmaPipelineClass::new(m as usize, n as usize, kind as usize, dtype)
        });
        let issue = crate::TcgenWorkIssue {
            operation: operation.clone(),
            cta_group,
            pipeline_operation: tcgen.op,
            mma_pipeline_class: class,
            accesses,
            operands,
        };
        self.shared.state.tcgen_issue(&issue)
    }

    /// `AsyncDone` of a copy's write side on one of its completion targets (`obj`, `phase`).
    pub(super) fn payload_landed(&mut self, op: AsyncId, obj: ObjId, phase: u64) -> Result<(), CheckFailure> {
        let Some(barrier) = self.barrier(obj) else { return Ok(()) };
        let Some((expected, landed)) = self.cluster.payloads.get_mut(&op.0) else { return Ok(()) };
        landed.push((barrier, phase));
        let complete = landed.len() >= *expected;
        self.shared.state.payload_contribution(&AsyncTokenId(op.0), barrier, phase)?;
        if !complete {
            return Ok(());
        }
        let (_, landed) = self.cluster.payloads.remove(&op.0).expect("present");
        let token = AsyncTokenId(op.0);
        self.shared.state.payload_unclaimed(&token, &landed);
        let landed = landed.into_iter().map(|(barrier, generation)| (barrier, generation, false)).collect::<Vec<_>>();
        self.shared.state.payload_completion(&token, &landed)
    }

    /// `GenClosed` of an mbarrier generation an asynchronous completion closed.
    pub(super) fn generation_closed(&mut self, obj: ObjId, gen: u64) -> Result<(), CheckFailure> {
        let Some(barrier) = self.barrier(obj) else { return Ok(()) };
        self.land_deferred(barrier, gen)?;
        self.shared.state.phase_completed(barrier, gen)
    }
}
