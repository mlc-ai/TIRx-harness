use super::*;

impl LaunchState {
    pub(super) fn fence_space(&self, scope: ProxyAsyncFenceScope, cta: usize) -> intra::FenceSpace {
        use ProxyAsyncFenceScope as Scope;
        let cta = cta as u64;
        let per_cluster = self.topology.ctas_per_cluster() as u64;
        match scope {
            Scope::All => intra::FenceSpace::All,
            Scope::Global => intra::FenceSpace::Global,
            Scope::SharedCta => intra::FenceSpace::SharedCta(cta),
            Scope::SharedCluster => intra::FenceSpace::SharedCluster(cta - cta % per_cluster, cta - cta % per_cluster + per_cluster),
        }
    }

    pub(crate) fn observe_access(&self, batch: &PhysicalAccessBatch) -> Result<(), CheckFailure> {
        let descriptor = batch.descriptor();
        let space = descriptor.space();
        if !matches!(space, PhysicalAccessSpace::Global | PhysicalAccessSpace::Shared | PhysicalAccessSpace::Tmem) {
            return Ok(());
        }
        let proxy = self.proxy(descriptor.memory_semantics())?;
        let operation = batch.operation();
        let warp = operation.id().global_warp_id();
        if space == PhysicalAccessSpace::Shared {
            self.barrier_storage_untouched(batch)?;
            self.peer_shared_access(batch, warp)?;
        }
        self.pdl.check(batch, "global access").map_err(|e| self.diagnostics.error(e))?;
        if space == PhysicalAccessSpace::Global && self.lamport_access(batch)? {
            return Ok(());
        }
        if space == PhysicalAccessSpace::Global && self.counter_access(batch)? {
            return Ok(());
        }
        let mask = batch
            .lanes()
            .iter()
            .fold(WarpMask::NONE, |mask, l| mask.or(lane_mask(l.provenance().lane())));
        let (mut groups, residual) = self.router.current(warp, mask);
        // Morally strong with a strong access of the same bytes whose scope includes this thread, when this one's
        // includes that thread.
        let strong = {
            let semantics = descriptor.memory_semantics();
            // PTX atom/red are never weak: without .sem they are .relaxed, without a scope .gpu.
            let atomic = descriptor.kind() == crate::PhysicalAccessKind::AtomicReadModifyWrite;
            let scope = semantics.scope().or(atomic.then_some(MemoryScope::Gpu));
            (semantics.order().is_strong() || atomic).then_some(()).and(scope).map(|scope| self.strong(warp, scope))
        };
        let what = match descriptor.kind() {
            crate::PhysicalAccessKind::Read => "read",
            crate::PhysicalAccessKind::Write => "write",
            crate::PhysicalAccessKind::AtomicReadModifyWrite => "atomic",
        };
        if !residual.is_empty() {
            Counters::add(&self.counters().residual_lane_accesses, residual.count() as u64);
            let cluster = self.topology.cluster_id_for_warp(warp).unwrap_or(0);
            let write = descriptor.kind() != crate::PhysicalAccessKind::Read;
            // Strong at GPU scope: morally strong with the same access of another cluster.
            let semantics = descriptor.memory_semantics();
            let atomic = descriptor.kind() == crate::PhysicalAccessKind::AtomicReadModifyWrite;
            let strong = (semantics.order().is_strong() || atomic)
                && semantics.scope().map_or(atomic, |scope| scope >= MemoryScope::Gpu);
            for access in batch.lanes().iter().filter(|l| residual.contains(l.provenance().lane())) {
                for span in access.footprint().spans() {
                    let unmodeled = self
                        .inter
                        .residual_access(&Span::new(space, *span), write, strong, cluster)
                        .map_err(|fault| self.fault(fault))?;
                    if let Some(note) = unmodeled {
                        self.diagnostics.late_incomplete(note);
                    }
                }
            }
            groups.push(events::Group { entry: self.router.wake_residual(warp).clone(), mask: residual });
        }
        for group in groups {
            let mut instance = lock(&group.entry.instance);
            for access in batch.lanes().iter().filter(|l| group.mask.contains(l.provenance().lane())) {
                let mut spans = access.footprint().spans().iter().map(|s| Span::new(space, *s)).collect::<Vec<_>>();
                if space == PhysicalAccessSpace::Tmem {
                    spans = self.resolver.tmem_cells(SpanSet::from_spans(spans)).iter().collect();
                }
                instance
                    .access(warp, access.provenance().lane(), descriptor.kind(), proxy, strong, &spans, what)
                    .map_err(|fault| {
                        let site = format!(" [buffer {}, {}]", batch.logical_buffer().unwrap_or("?"), batch.operation().id());
                        self.fault(match fault {
                            Fault::Error(m) => Fault::Error(m + &site),
                            Fault::Incomplete(m) => Fault::Incomplete(m + &site),
                        })
                    })?;
            }
            Counters::add(&self.counters().lane_accesses, group.mask.count() as u64);
            Counters::add(&self.counters().holds_scanned, (instance.hold_count() * group.mask.count() as usize) as u64);
            Counters::add(&self.counters().runs_visited, std::mem::take(&mut instance.runs_visited));
        }
        Ok(())
    }

    /// A write of the descriptor this launch reaches the TMA only through its writer's tensormap release and the
    /// issuing lane's acquire (PTX proxies); a descriptor from before the launch counts as acquired.
    pub(crate) fn tensormap_consume(&self, operation: &OperationContext, descriptor: crate::PhysicalByteSpan) -> Result<(), CheckFailure> {
        let warp = operation.id().global_warp_id();
        let mask = operation.active_mask();
        let (groups, residual) = self.router.current(warp, mask);
        if !residual.is_empty() {
            return Err(self.diagnostics.incomplete(format!(
                "a TMA by warp {warp} outside a Task reads its TensorMap descriptor (not supported yet)"
            )));
        }
        let span = Span::new(PhysicalAccessSpace::Global, descriptor);
        for group in groups {
            let mut instance = lock(&group.entry.instance);
            for lane in group.mask {
                instance.tensormap_check(warp, lane, &span).map_err(|fault| self.fault(fault))?;
            }
        }
        self.tma_descriptors.stripe(&warp).insert(warp, Some((operation.id().clone(), span)));
        Ok(())
    }

    pub(super) fn tensormap_fence(&self, operation: &OperationContext, observation: TensorMapObservation) -> Result<(), CheckFailure> {
        let warp = operation.id().global_warp_id();
        match observation {
            TensorMapObservation::Release { scope } => {
                if scope >= MemoryScope::Gpu {
                    for lane in operation.active_mask() {
                        self.router.tm.release(warp, lane);
                    }
                }
                let mut counts = [0_u32; crate::WARP_SIZE];
                for lane in operation.active_mask() {
                    counts[lane] = self.router.tm.count(super::intra::tm_thread(warp, lane as u8));
                }
                self.router.sync(warp, operation.active_mask(), SyncOp::TmRelease { scope, counts: Arc::new(counts) });
            }
            TensorMapObservation::Acquire { descriptor, lane, scope, .. } => {
                let span = Span::new(PhysicalAccessSpace::Global, descriptor);
                if scope >= MemoryScope::Gpu {
                    self.router.tm.acquire(warp, lane, &span);
                }
                let count = self.router.tm.count(super::intra::tm_thread(warp, lane as u8));
                self.router.sync(warp, lane_mask(lane), SyncOp::TmAcquire { lane: lane as u8, descriptor: span, scope, count });
            }
        }
        Ok(())
    }

    pub(super) fn proxy(&self, semantics: MemoryAccessSemantics) -> Result<Proxy, CheckFailure> {
        if semantics.mmio() {
            return Err(self.diagnostics.incomplete("MMIO accesses are not supported"));
        }
        Ok(Proxy::of(semantics.proxy()))
    }

    pub(super) fn strong(&self, warp: usize, scope: MemoryScope) -> intra::Strong {
        intra::Strong { wide: scope >= MemoryScope::Cluster, cta: self.cta(warp) as u16 }
    }

    pub(super) fn word_wait_read(&self, warp: usize, plan: &DeclaredWordWaitPlan) -> Result<(), CheckFailure> {
        let lane = plan.lane();
        let semantics = plan.semantics();
        let scope = semantics.scope().filter(|_| semantics.order().is_strong());
        let span = Span::new(PhysicalAccessSpace::Global, plan.span());
        let (mut groups, residual) = self.router.current(warp, lane_mask(lane));
        if !residual.is_empty() {
            let cluster = self.topology.cluster_id_for_warp(warp).unwrap_or(0);
            let gpu = scope.is_some_and(|scope| scope >= MemoryScope::Gpu);
            if let Some(note) = self.inter.residual_access(&span, false, gpu, cluster).map_err(|fault| self.fault(fault))? {
                self.diagnostics.late_incomplete(note);
            }
            groups.push(events::Group { entry: self.router.wake_residual(warp).clone(), mask: residual });
        }
        for group in groups {
            lock(&group.entry.instance)
                .access(warp, lane, crate::PhysicalAccessKind::Read, Proxy::Generic, scope.map(|scope| self.strong(warp, scope)), &[span], "wait_until read")
                .map_err(|fault| self.fault(fault))?;
        }
        Ok(())
    }

    /// Shared storages are keyed by their CTA.
    pub(super) fn shared_owner(&self, allocation: u64) -> Option<usize> {
        ((allocation as usize) < self.topology.cta_count()).then_some(allocation as usize)
    }

    /// PTX 2.2.2. `finish` checks the other half: a release after the warp's
    /// latest such access is ordered before a synchronization of that CTA (it
    /// had not exited).
    pub(super) fn peer_shared_access(&self, batch: &PhysicalAccessBatch, warp: usize) -> Result<(), CheckFailure> {
        let own = self.cta(warp);
        let mut targets: Vec<usize> = Vec::new();
        let mut last = None;
        for access in batch.lanes() {
            for span in access.footprint().spans() {
                let allocation = span.allocation().get();
                if last == Some(allocation) {
                    continue;
                }
                last = Some(allocation);
                if let Some(cta) = self.shared_owner(allocation).filter(|cta| *cta != own) {
                    if !targets.contains(&cta) {
                        targets.push(cta);
                    }
                }
            }
        }
        if targets.is_empty() {
            return Ok(());
        }
        let warps = self.topology.warps_per_cta();
        for target in targets {
            let (exists, position) = {
                let order = self.generation(warp);
                let exists = order.observed_from_any(warp, target * warps..(target + 1) * warps).map_err(|e| self.diagnostics.error(e))?;
                (exists, order.position(warp).map_err(|e| self.diagnostics.error(e))?)
            };
            let mut peers = self.peer_shared.waited();
            match peers.get_mut(&(target, warp)) {
                Some(latest) => latest.1 = latest.1.max(position.1),
                None if !exists => {
                    return Err(self.diagnostics.error(format!(
                        "Peer shared-memory lifetime: warp {warp} accesses the shared memory of CTA {target} before observing any synchronization of CTA {target}, whose shared memory may not exist yet (PTX 2.2.2, M-life)"
                    )));
                }
                None => {
                    peers.insert((target, warp), position);
                }
            }
        }
        Ok(())
    }

    pub(super) fn barrier_storage_untouched(&self, batch: &PhysicalAccessBatch) -> Result<(), CheckFailure> {
        for access in batch.lanes() {
            for span in access.footprint().spans() {
                let allocation = span.allocation().get();
                let barriers = self.barrier_bytes.stripe(&allocation);
                let Some(offsets) = barriers.get(&allocation) else { continue };
                let start = span.byte_offset().saturating_sub(7);
                if let Some(offset) = offsets.range(start..span.byte_end()).next() {
                    let warp = batch.operation().id().global_warp_id();
                    let (groups, residual) = self.router.current(warp, lane_mask(access.provenance().lane()));
                    let who = if residual.is_empty() {
                        groups.first().map_or("a Tile".to_owned(), |g| lock(&g.entry.instance).label.to_string())
                    } else {
                        "Residual/Scheduler code".to_owned()
                    };
                    return Err(self.diagnostics.error(format!(
                        "storage of the mbarrier at shared#{allocation}[{offset}, {}) was accessed by {who} with an ordinary {:?}; an mbarrier is operated only by its give and take (M-excl)",
                        offset + 8,
                        batch.descriptor().kind()
                    )));
                }
            }
        }
        Ok(())
    }

    pub(super) fn instance_of(&self, warp: usize, lane: usize) -> Entry {
        let (groups, _) = self.router.current(warp, lane_mask(lane));
        groups.into_iter().next().map(|g| g.entry).unwrap_or_else(|| self.router.wake_residual(warp).clone())
    }

    pub(super) fn name_tiles(&self, message: String) -> String {
        let mut out = String::new();
        let mut rest = message.as_str();
        while let Some(start) = rest.find("{tile ") {
            out.push_str(&rest[..start]);
            let tail = &rest[start + 6..];
            let Some(end) = tail.find('}') else { break };
            match tail[..end].parse::<u64>().ok().and_then(|id| self.router.label_of(id)) {
                Some(label) => out.push_str(&label),
                None => out.push_str(&rest[start..start + 7 + end]),
            }
            rest = &tail[end + 1..];
        }
        out.push_str(rest);
        out
    }

    pub(super) fn lane_spans(&self, batches: &[PhysicalAccessBatch], lanes: Option<WarpMask>) -> Result<Vec<AsyncAccess>, CheckFailure> {
        let _cost = prof::scope(prof::Term::Fragments);
        batches
            .iter()
            .map(|batch| {
                let proxy = self.proxy(batch.descriptor().memory_semantics())?;
                let space = batch.descriptor().space();
                let spans = batch
                    .lanes()
                    .iter()
                    .filter(|l| lanes.is_none_or(|lanes| lanes.contains(l.provenance().lane())))
                    .flat_map(|l| l.footprint().spans().iter());
                let (set, fragments) = SpanSet::from_fragments(space, spans);
                let set = self.resolver.tmem_cells(set);
                Counters::add(&self.counters().async_fragments, fragments);
                Counters::add(&self.counters().async_spans, set.runs().len() as u64);
                Counters::add(&self.counters().async_ops, 1);
                if space == PhysicalAccessSpace::Tmem {
                    Counters::add(&self.counters().async_spans_tmem, set.runs().len() as u64);
                }
                Ok((batch.descriptor().kind(), proxy, set))
            })
            .filter(|access| access.as_ref().map_or(true, |(_, _, spans)| !spans.is_empty()))
            .collect()
    }
}
