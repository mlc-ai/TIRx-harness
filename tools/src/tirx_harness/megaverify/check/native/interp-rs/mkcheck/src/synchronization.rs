use super::*;

impl LaunchState {
    pub(super) fn sync_now(&self, warp: usize, mask: WarpMask, acquire: bool) {
        Counters::add(&self.counters().syncs, 1);
        self.router.sync(warp, mask, SyncOp::Rendezvous { acquire });
    }

    pub(super) fn contribute(&self, key: SyncKey, warp: usize, mask: WarpMask, generic: bool, count: u64) {
        Counters::add(&self.counters().syncs, 1);
        let origin = self.link_origin(warp, mask);
        self.router.sync(warp, mask, SyncOp::Contribute { key, generic, origin });
        if count > 0 {
            let counted = (key.object, key.generation);
            *self.contributions.stripe(&counted).entry(counted).or_default() += count;
        }
    }

    /// Inside a link operation, the Tile instances of `mask`'s lanes (M-link: only they take order from it).
    fn link_origin(&self, warp: usize, mask: WarpMask) -> Option<intra::Origin> {
        self.scopes.slot(warp).as_ref()?;
        let (groups, _) = self.router.current(warp, mask);
        if groups.is_empty() {
            return None;
        }
        // The entry's label (the instance's own): no instance lock on this path.
        Some(groups.iter().map(|group| Arc::clone(&group.entry.label)).collect())
    }

    pub(super) fn contributed(&self, key: SyncKey) -> u64 {
        let counted = (key.object, key.generation);
        self.contributions.stripe(&counted).get(&counted).copied().unwrap_or(0)
    }

    /// The contributions to a generation are replayed before the resume, on
    /// this cluster's thread.
    pub(super) fn check_contributions(&self, key: SyncKey, expected: u64, warp: usize) -> Result<(), CheckFailure> {
        if self.contributed(key) < expected {
            return Err(self.diagnostics.incomplete(format!(
                "warp {warp} resumed from a barrier generation whose contributions were never recorded"
            )));
        }
        // Generations two back are past every waiter.
        if let Some(old) = key.generation.checked_sub(2) {
            let counted = (key.object, old);
            self.contributions.stripe(&counted).remove(&counted);
        }
        Ok(())
    }

    pub(super) fn resume(&self, keys: &[SyncKey], warp: usize, mask: WarpMask, generic: bool, raw: bool) {
        let origin = self.link_origin(warp, mask);
        self.router.sync(warp, mask, SyncOp::Resume { keys: keys.into(), generic, raw, origin });
    }

    /// `.cta` releases order only the contributor's CTA.
    pub(super) fn mbarrier_class(cta: usize, scope: MemoryScope) -> u64 {
        (cta * 2 + usize::from(scope >= MemoryScope::Cluster)) as u64
    }

    pub(super) fn mbarrier_wait_keys(&self, barrier: PhysicalBarrierId, generation: u64, cta: usize, scope: MemoryScope) -> Vec<SyncKey> {
        let base = cta - cta % self.topology.ctas_per_cluster();
        let key = |class: usize| SyncKey { object: SyncObject::Mbarrier(barrier), class: class as u64, generation };
        let mut keys = vec![key(cta * 2), key(cta * 2 + 1)];
        if scope >= MemoryScope::Cluster {
            for other in base..base + self.topology.ctas_per_cluster() {
                if other != cta {
                    keys.push(key(other * 2 + 1));
                }
            }
        }
        keys
    }

    /// A link binding the generation, before or after, is an M-excl error.
    pub(super) fn raw_phase(&self, b: SyncObject, generation: u64) -> Result<(), CheckFailure> {
        self.raw_phases.insert((b, generation));
        let bound = self.by_generation.contains(&(b, generation));
        if bound {
            return Err(self.diagnostics.error(format!(
                "a raw mbarrier operation outside every give touched generation {generation} of the barrier a link binds (M-excl)"
            )));
        }
        Ok(())
    }

    /// M-init: an operation of `warp` on an mbarrier of another CTA follows that barrier's `fence.mbarrier_init` and a
    /// cluster barrier.
    /// PTX (membar/fence): `fence.mbarrier_init.release.cluster` releases the thread's prior inits; they reach another CTA's
    /// thread through a release pattern it acquires: the fence and a later cluster arrival of the initializing warp, and
    /// a wait of that generation; or an ordering from the fence (a release and acquire chain). An observation that is
    /// no release (a hardware completion's arrival) publishes nothing.
    pub(super) fn check_remote_init(&self, warp: usize, barrier: PhysicalBarrierId, what: &str) -> Result<(), CheckFailure> {
        if barrier.target_global_cta_id() == self.cta(warp) {
            return self.check_local_init(warp, barrier, what);
        }
        let number = self.barrier_inits.stripe(&barrier).get(&barrier).map(|(_, number, _)| *number);
        let key = number.map(|number| (warp, barrier, number));
        if key.is_some_and(|key| self.init_seen.stripe(&key).contains_key(&key)) {
            return Ok(());
        }
        let fence = timed(&self.init_fences, &GLOBAL_LOCK_WAIT_US).get(&barrier).cloned();
        if !self.init_published(warp, barrier, fence.as_ref()) {
            return Err(self.diagnostics.error(format!(
                "warp {warp} {what} on mbarrier {barrier:?} of CTA {} before its initialization was published to it (M-init): fence.mbarrier_init and a cluster barrier must precede it",
                barrier.target_global_cta_id()
            )));
        }
        if let Some(key) = key {
            self.init_seen.stripe(&key).insert(key, ());
        }
        Ok(())
    }

    /// Whether `warp` follows the init of `barrier`: after a wait of a cluster barrier generation the init's
    /// `fence.mbarrier_init` preceded the arrival of (its stamp there, or a later one of it reaching `warp`), or after
    /// `after` (the init, or its fence) through synchronization.
    fn init_published(&self, warp: usize, barrier: PhysicalBarrierId, after: Option<&generation::SyncStamp>) -> bool {
        let stamps = timed(&self.init_publication, &GLOBAL_LOCK_WAIT_US).published.get(&barrier).cloned().unwrap_or_default();
        let order = self.generation(warp);
        stamps.iter().any(|(by, stamp)| *by == warp || order.ordered_by_any(stamp, warp..warp + 1))
            || after.is_some_and(|stamp| order.ordered_by_any(stamp, warp..warp + 1))
    }

    /// M-init within the CTA (PTX 9.7.15.16: "Performing any mbarrier operation except mbarrier.init on an
    /// uninitialized mbarrier object results in undefined behavior"): a use by
    /// another warp follows the initialization in the CTA's synchronization order.
    fn check_local_init(&self, warp: usize, barrier: PhysicalBarrierId, what: &str) -> Result<(), CheckFailure> {
        let Some((by, number, stamp)) = self.barrier_inits.stripe(&barrier).get(&barrier).cloned() else { return Ok(()) };
        if by == warp {
            return Ok(());
        }
        let key = (warp, barrier, number);
        if self.init_seen.stripe(&key).contains_key(&key) {
            return Ok(());
        }
        // Ordered after the init, or after its `fence.mbarrier_init` and a cluster barrier (`init_published`).
        if !self.init_published(warp, barrier, Some(&stamp)) {
            return Err(self.diagnostics.error(format!(
                "warp {warp} {what} on mbarrier {barrier:?} before its initialization by warp {by} is ordered before it (M-init): synchronize the CTA after mbarrier.init"
            )));
        }
        self.init_seen.stripe(&key).insert(key, ());
        Ok(())
    }

    /// M-link: inside a Task every mbarrier operation is a give or take of a link. A raw arrive, wait, expect_tx or
    /// commit would synchronize the Task's threads with no handoff the checker sees. A relaxed `complete_tx` orders
    /// nothing and belongs to its lane's next target give. The Residual is not restricted. Only the lane's own
    /// position (its Task, its link operation) decides, so no delivery order matters.
    pub(crate) fn check_mbarrier_in_link(&self, warp: usize, mask: WarpMask, what: &str) -> Result<(), CheckFailure> {
        if self.scopes.slot(warp).is_some() {
            return Ok(());
        }
        let (groups, _) = self.router.current(warp, mask);
        let Some(group) = groups.first() else { return Ok(()) };
        let label = lock(&group.entry.instance).label.clone();
        Err(self.diagnostics.error(format!(
            "{what} by warp {warp} in {label} outside any link operation: inside a Task every mbarrier operation is a \
             give or take of a link (M-link)"
        )))
    }

    pub(super) fn check_link_barrier_use(&self, warp: usize, barrier: PhysicalBarrierId, what: &str) -> Result<(), CheckFailure> {
        self.check_remote_init(warp, barrier, what)?;
        let in_scope = self.scopes.slot(warp).is_some();
        if !in_scope && self.link_barriers.contains(&SyncObject::Mbarrier(barrier)) {
            return Err(self.diagnostics.error(format!(
                "warp {warp} executes {what} on mbarrier {barrier:?}, the barrier of a link, outside any give (M-excl)"
            )));
        }
        Ok(())
    }

    pub(crate) fn warp_sync(&self, warp: usize, mask: WarpMask) -> Result<(), CheckFailure> {
        self.sync_now(warp, mask, true);
        self.warp_rendezvous(warp, mask)
    }

    pub(crate) fn collective_rendezvous(&self, warp: usize, mask: WarpMask) {
        self.sync_now(warp, mask, false);
    }

    pub(crate) fn grid_dependency(&self, operation: &OperationContext, wait: bool) {
        let warp = operation.id().global_warp_id();
        if wait {
            self.pdl.wait(warp, operation.active_mask());
            return;
        }
        self.pdl.overlapping(warp, operation.active_mask());
        self.diagnostics.warning(
            "programmatic dependent launch is checked for this kernel alone (tools/docs/megaverify/checker-design.md §3.17): before its \
             griddepcontrol.wait a thread may only read bytes declared with mk.launch_available, which are \
             assumed, not checked, to be written by no grid of the stream; bytes a prerequisite grid publishes \
             before its griddepcontrol.launch_dependents are not supported",
        );
    }

    pub(crate) fn memory_fence(&self, warp: usize, order: MemoryOrder, scope: MemoryScope, shared_cta: bool) -> Result<(), CheckFailure> {
        if order.has_release() && scope >= MemoryScope::Cluster {
            if let Some(slot) = self.scopes.slot(warp).as_mut() {
                slot.fence = Some(shared_cta);
            }
            self.generation(warp).release_fence(warp).map_err(|e| self.diagnostics.error(e))?;
        }
        Ok(())
    }

    pub(crate) fn proxy_async_fence(&self, operation: &OperationContext, space: ProxyAsyncFenceScope) {
        let warp = operation.id().global_warp_id();
        let space = self.fence_space(space, self.cta(warp));
        self.router.sync(warp, operation.active_mask(), SyncOp::ProxyFence(space));
        self.router.fences.fence(warp, operation.active_mask(), space);
        // The fence follows every acquire of bytes these lanes returned to the
        // Launcher so far: their retakes of its state space owe nothing more.
        self.fence_lane_tags(warp, operation.active_mask(), space);
    }

    pub(crate) fn tcgen_fence(&self, operation: &OperationContext, before: bool) -> Result<(), CheckFailure> {
        let warp = operation.id().global_warp_id();
        if before {
            let stamp = self.generation(warp).mark(warp).map_err(|e| self.diagnostics.error(e))?;
            self.lifetime(warp).fenced(warp, operation.active_mask(), &stamp);
        }
        self.router.sync(warp, operation.active_mask(), if before { SyncOp::TcgenBefore } else { SyncOp::TcgenAfter });
        if !before {
            // Tasks or not, the fence follows these lanes' takes of what they returned owing it.
            self.fence_lane_tcgen(warp, operation.active_mask());
        }
        Ok(())
    }

    pub(crate) fn named_arrive(&self, warp: usize, barrier: NamedBarrierId, generation: u64, mask: WarpMask, expected: u64, sync: bool) -> Result<(), CheckFailure> {
        self.bind_named(warp, SyncObject::Named(barrier), generation, mask)?;
        self.named_contribute(barrier, generation, warp, mask, expected, if sync { "bar.sync" } else { "bar.arrive" })
    }

    pub(crate) fn named_resume(&self, warp: usize, barrier: NamedBarrierId, generation: u64, expected: u64, mask: WarpMask) -> Result<(), CheckFailure> {
        let b = SyncObject::Named(barrier);
        let key = SyncKey { object: b, class: 0, generation };
        self.check_contributions(key, expected, warp)?;
        self.resume(&[key], warp, mask, true, false);
        self.generation(warp).named_resume(barrier, generation, warp).map_err(|e| self.diagnostics.error(e))?;
        if let Some(scope) = self.scopes.slot(warp).as_mut() {
            scope.wait = Some(cert::Wait { barrier: b, generation, acquire: true, scope: MemoryScope::Cta });
        }
        self.complete((b, generation))
    }

    pub(crate) fn cluster_arrive(&self, warp: usize, barrier: ClusterBarrierId, generation: u64, mask: WarpMask, release: bool) -> Result<(), CheckFailure> {
        self.generation(warp).cluster_arrive(barrier, generation, warp, release).map_err(|e| self.diagnostics.error(e))?;
        {
            let mut inits = timed(&self.init_publication, &GLOBAL_LOCK_WAIT_US);
            if let Some(fenced) = inits.fenced.remove(&warp) {
                inits.by_generation.entry((barrier, generation)).or_default().extend(fenced);
            }
        }
        if !release {
            // M-life: the tcgen05 fences before it still compose with this execution ordering instruction.
            let order = self.generation(warp);
            self.lifetime(warp).relay(
                barrier,
                generation,
                |stamp| order.ordered_by_any(stamp, warp..warp + 1),
                |slot, position| order.ordered_after_position(slot, position, warp..warp + 1),
            );
        }
        let key = SyncKey { object: SyncObject::Cluster(barrier), class: 0, generation };
        self.contribute(key, warp, mask, release, 1);
        Ok(())
    }

    /// `grid.sync`: a launch-wide barrier, every warp's arrival (release, GPU scope) before every warp's resume
    /// (acquire). Each cluster's instances see the arrivals of the cluster's own warps; what crosses clusters is shares
    /// only, as for every other synchronization.
    pub(crate) fn grid_arrive(&self, warp: usize, generation: u64, mask: WarpMask) {
        let cluster = self.topology.cluster_id_for_warp(warp).unwrap_or(0);
        self.contribute(SyncKey { object: SyncObject::Grid(cluster), class: 0, generation }, warp, mask, true, 1);
    }

    pub(crate) fn grid_resume(&self, warp: usize, generation: u64, participants: u64, mask: WarpMask) -> Result<(), CheckFailure> {
        let cluster = self.topology.cluster_id_for_warp(warp).unwrap_or(0);
        let key = SyncKey { object: SyncObject::Grid(cluster), class: 0, generation };
        self.check_contributions(key, participants, warp)?;
        self.resume(&[key], warp, mask, true, false);
        Ok(())
    }

    pub(crate) fn cluster_resume(&self, warp: usize, barrier: ClusterBarrierId, generation: u64, participants: u64, mask: WarpMask) -> Result<(), CheckFailure> {
        let key = SyncKey { object: SyncObject::Cluster(barrier), class: 0, generation };
        self.check_contributions(key, participants, warp)?;
        self.generation(warp).cluster_resume(barrier, generation, warp).map_err(|e| self.diagnostics.error(e))?;
        let stamp = self.generation(warp).stamp(warp).map_err(|e| self.diagnostics.error(e))?;
        {
            let mut inits = timed(&self.init_publication, &GLOBAL_LOCK_WAIT_US);
            if let Some(published) = inits.by_generation.get(&(barrier, generation)).cloned() {
                for b in published {
                    let stamps = inits.published.entry(b).or_default();
                    if !stamps.iter().any(|(by, _)| *by == warp) {
                        stamps.push((warp, stamp.clone()));
                    }
                }
            }
        }
        self.lifetime(warp).relayed(barrier, generation, &stamp);
        self.resume(&[key], warp, mask, true, false);
        Ok(())
    }

    /// MEM-1: the initialization is a write of the barrier's 8 bytes by its (first) lane, recorded in the
    /// Residual: an ordinary access of them it is unordered with is a race whichever is delivered first (one
    /// after it is M-excl, `barrier_storage_untouched`).
    pub(crate) fn mbarrier_init(&self, warp: usize, mask: WarpMask, barriers: &[PhysicalBarrierId], expected: u64) -> Result<(), CheckFailure> {
        if let Some(lane) = mask.first() {
            self.router.register(warp);
            let entry = self.router.wake_residual(warp).clone();
            let mut residual = lock(&entry.instance);
            for barrier in barriers {
                let bytes = crate::PhysicalByteSpan::new(crate::PhysicalAllocationId::new(barrier.allocation_id()), barrier.byte_offset(), 8)
                    .expect("nonempty");
                residual
                    .access(warp, lane, crate::PhysicalAccessKind::Write, Proxy::Generic, None, &[Span::new(PhysicalAccessSpace::Shared, bytes)], "mbarrier.init")
                    .map_err(|fault| self.fault(match fault {
                        Fault::Error(m) => Fault::Error(format!("{m}: storage of the mbarrier initialized there (M-excl)")),
                        other => other,
                    }))?;
            }
        }
        {
            let mut order = self.generation(warp);
            order.mbarrier_init(barriers);
            let stamp = order.mark(warp).map_err(|e| self.diagnostics.error(e))?;
            for barrier in barriers {
                let number = self.next_init.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.barrier_inits.stripe(barrier).insert(*barrier, (warp, number, stamp.clone()));
            }
        }
        for barrier in barriers {
            self.barrier_bytes.stripe(&barrier.allocation_id()).entry(barrier.allocation_id()).or_default().insert(barrier.byte_offset());
            let b = SyncObject::Mbarrier(*barrier);
            self.barrier_expected.stripe(&b).insert(b, Some(expected));
        }
        Ok(())
    }

    pub(crate) fn mbarrier_init_fence(&self, warp: usize, barriers: &[PhysicalBarrierId]) -> Result<(), CheckFailure> {
        // The fence is an event of its own: only synchronization after it carries it.
        let stamp = self.generation(warp).mark(warp).map_err(|e| self.diagnostics.error(e))?;
        let mut fences = timed(&self.init_fences, &GLOBAL_LOCK_WAIT_US);
        for barrier in barriers {
            fences.insert(*barrier, stamp.clone());
        }
        timed(&self.init_publication, &GLOBAL_LOCK_WAIT_US).fenced.entry(warp).or_default().extend(barriers.iter().copied());
        Ok(())
    }

    pub(crate) fn mbarrier_arrivals(&self, operation: &OperationContext, arrivals: &[(WarpMask, crate::MbarrierArrival)]) -> Result<(), CheckFailure> {
        let warp = operation.id().global_warp_id();
        let cta = self.cta(warp);
        for (mask, _) in arrivals {
            self.check_mbarrier_in_link(warp, *mask, "mbarrier.arrive")?;
        }
        for (mask, arrival) in arrivals {
            self.mbarrier_arrive(warp, cta, *mask, arrival)?;
        }
        Ok(())
    }

    pub(crate) fn mbarrier_expect_tx(&self, warp: usize, mask: WarpMask, targets: &[(PhysicalBarrierId, u64)]) -> Result<(), CheckFailure> {
        self.check_mbarrier_in_link(warp, mask, "mbarrier.expect_tx")?;
        for (barrier, _) in targets {
            self.check_link_barrier_use(warp, *barrier, "mbarrier.expect_tx")?;
        }
        {
            let mut order = self.generation(warp);
            for (barrier, generation) in targets {
                order.mbarrier_expect_tx(*barrier, *generation, warp).map_err(|e| self.diagnostics.error(e))?;
            }
        }
        if self.scopes.slot(warp).is_none() {
            for (barrier, generation) in targets {
                self.raw_phase(SyncObject::Mbarrier(*barrier), *generation)?;
            }
        }
        Ok(())
    }

    pub(crate) fn mbarrier_wait(&self, operation: &OperationContext, barrier: PhysicalBarrierId, generation: Option<u64>, acquire: bool, scope: MemoryScope) -> Result<(), CheckFailure> {
        self.check_mbarrier_in_link(operation.id().global_warp_id(), operation.active_mask(), "mbarrier.wait")?;
        let warp = operation.id().global_warp_id();
        let cta = self.cta(warp);
        let b = SyncObject::Mbarrier(barrier);
        let next = generation.map_or(0, |observed| observed + 1);
        let observed = || self.generation(warp).mbarrier_observed(barrier, next, warp).map_err(|e| self.diagnostics.error(e));
        let Some(generation) = generation else {
            // The wait observed the pre-completed initial phase (H5):
            // only an init give can supply its take (M-first).
            self.check_local_init(warp, barrier, "mbarrier.wait")?;
            if let Some(slot) = self.scopes.slot(warp).as_mut() {
                slot.wait = Some(cert::Wait { barrier: b, generation: cert::INITIAL_PHASE, acquire, scope });
            }
            return observed();
        };
        if barrier.target_global_cta_id() != cta {
            self.check_link_barrier_use(warp, barrier, "mbarrier.wait")?;
        } else {
            self.check_local_init(warp, barrier, "mbarrier.wait")?;
        }
        // What the wait acquires and what it completes for M-gen and M-life: the generation it consumes in every
        // schedule (`parity_floor`). The certificate keeps the one it consumed here.
        let floor = self.generation(warp).parity_floor(barrier, generation, warp).map_err(|e| self.diagnostics.error(e))?;
        // The slot's guard is released before resume (which reads the slot again).
        let raw = self.scopes.slot(warp).is_none();
        if !raw && floor != Some(generation) {
            return Err(self.diagnostics.error(format!(
                "take by warp {warp} waits for generation {generation} of mbarrier {barrier:?}, but nothing orders the wait after the completion of generation {}: a faster wait passes on an earlier generation of the same parity (M-pos)",
                generation - 1
            )));
        }
        let Some(acquired) = floor else {
            self.resume(&[], warp, operation.active_mask(), acquire, raw);
            return observed();
        };
        let classes = self.mbarrier_wait_keys(barrier, acquired, cta, scope).iter().map(|key| key.class).collect::<Vec<_>>();
        let narrow = self.generation(warp).mbarrier_wait(barrier, acquired, warp, &classes).map_err(|e| self.diagnostics.error(e))?;
        if narrow {
            self.note(intra::SCOPE_CTA, || format!(
                "an mbarrier wait at {scope:?} scope in CTA {cta} (warp {warp}) synchronizes with an arrival of another CTA at a scope that does not contain both"
            ));
        }
        // W-scope (user, 2026-11-21): the wait acquires every arrival of the cluster, `.cta` scope included.
        let keys = self.mbarrier_wait_keys(barrier, acquired, cta, MemoryScope::Cluster)
            .into_iter()
            .chain(self.cluster_ctas(cta).filter(|&other| other != cta).map(|other| SyncKey {
                object: SyncObject::Mbarrier(barrier),
                class: (other * 2) as u64,
                generation: acquired,
            }))
            .collect::<Vec<_>>();
        let position = self.generation(warp).position(warp).map_err(|e| self.diagnostics.error(e))?;
        self.lifetime(warp).waited(barrier, acquired, warp, operation.active_mask(), position);
        observed()?;
        self.resume(&keys, warp, operation.active_mask(), acquire, raw);
        if let Some(slot) = self.scopes.slot(warp).as_mut() {
            self.link_barriers.stripe(&b).insert(b, slot.marker.link().unwrap_or(0));
            slot.wait = Some(cert::Wait { barrier: b, generation, acquire, scope });
        }
        Ok(())
    }

    pub(crate) fn declared_word_wait(&self, warp: usize, plan: DeclaredWordWaitPlan) -> Result<(), CheckFailure> {
        if let Some(slot) = self.scopes.slot(warp).as_mut() {
            if slot.marker.contract() == Some(Contract::Counter) {
                slot.word_wait = Some((plan.span(), plan));
                return Ok(());
            }
        }
        self.word_wait_read(warp, &plan)
    }

    /// A `wait_until` on a declared word accepted by `lane`: `accepted` has
    /// bit 0 for the word's value at declaration and bit `i` for its `i`-th
    /// write. The wait accepted the earliest write the lane is not already
    /// causally after.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn word_wait_verdict(
        &self,
        warp: usize,
        lane: usize,
        span: PhysicalByteSpan,
        accepted: &[u64],
        initial: u64,
        comparison: Option<(u8, i64)>,
        semantics: crate::MemoryAccessSemantics,
    ) -> Result<(), CheckFailure> {
        let bit = |i: usize| accepted.get(i / 64).is_some_and(|word| (word >> (i % 64)) & 1 == 1);
        let (skip, values) = self.words_of(&span).candidates(span, warp, lane);
        let first = (skip..values.len()).find(|&index| bit(index + 1));
        let satisfied_on_entry = first.is_none() && (0..skip.min(values.len())).any(|index| bit(index + 1));
        let plan = DeclaredWordWaitPlan {
            span,
            lane,
            semantics,
            comparison,
            accepted: first,
            launch_value: Some(initial),
            satisfied_on_entry,
            satisfied_by_launch_value: Some(bit(0)),
        };
        self.declared_word_wait(warp, plan)
    }

    pub(crate) fn tcgen_commit_issue(&self, operation: &OperationContext, cta_group: u32, actions: &[PhysicalCompletionAction]) -> Result<(), CheckFailure> {
        self.tcgen_group(cta_group, "tcgen05.commit")?;
        self.tcgen_commit(operation, actions)
    }

    pub(crate) fn tcgen_lifecycle(&self, operation: &OperationContext, cta_group: u8, dealloc: bool) -> Result<(), CheckFailure> {
        self.tcgen_group(u32::from(cta_group), "a tcgen05 alloc/dealloc")?;
        if !dealloc {
            return Ok(());
        }
        self.dealloc(operation.id().global_warp_id(), operation.active_mask(), cta_group)
    }

    pub(crate) fn tensormap(&self, operation: &OperationContext, observation: TensorMapObservation) -> Result<(), CheckFailure> {
        self.tensormap_fence(operation, observation)
    }

    pub(super) fn dealloc(&self, warp: usize, mask: WarpMask, cta_group: u8) -> Result<(), CheckFailure> {
        let cta = self.cta(warp);
        let ctas = if cta_group == 2 { vec![cta & !1, cta | 1] } else { vec![cta] };
        let lanes = mask.into_iter().collect::<Vec<_>>();
        let mut generation = self.generation(warp);
        let mut lifetime = self.lifetime(warp);
        let (missing, unfenced) = lifetime.check_dealloc(
            warp,
            &lanes,
            &ctas,
            |stamp| generation.ordered_by_any(stamp, warp..warp + 1),
            |slot, position| generation.ordered_after_position(slot, position, warp..warp + 1),
        );
        let stamp = generation.mark(warp).map_err(|e| self.diagnostics.error(e))?;
        lifetime.deallocated(&ctas, warp, stamp);
        drop(lifetime);
        drop(generation);
        if let Some(actor) = unfenced.first() {
            self.note(intra::TCGEN_UNFENCED, || format!(
                "CTA {cta} deallocates Tensor Memory in warp {warp} after {} work issued by warp {} whose completion was observed with no tcgen05.fence::before_thread_sync before the synchronization",
                actor.family.ptx(), actor.warp
            ));
        }
        match missing {
            None => Ok(()),
            Some(actor) => Err(self.diagnostics.error(format!(
                "Tensor Memory lifetime: CTA {cta} deallocates Tensor Memory in warp {warp} before observing the completion of the {} work issued by warp {}{} (M-life): a lane that observed it must fence with tcgen05.fence::before_thread_sync and synchronize with the deallocating warp",
                actor.family.ptx(), actor.warp,
                if actor.lane == WARP_ACTOR { String::new() } else { format!(" lane {}", actor.lane) }
            ))),
        }
    }

    pub(super) fn named_contribute(&self, barrier: crate::NamedBarrierId, generation: u64, warp: usize, mask: WarpMask, expected: u64, what: &str) -> Result<(), CheckFailure> {
        self.generation(warp)
            .named_join(barrier, generation, warp, || format!("{what} by warp {warp}"))
            .map_err(|e| self.diagnostics.error(e))?;
        let key = SyncKey { object: SyncObject::Named(barrier), class: 0, generation };
        self.contribute(key, warp, mask, true, mask.count() as u64);
        if self.contributed(key) >= expected {
            self.complete((key.object, generation))?;
        }
        Ok(())
    }

    pub(super) fn bind_named(&self, warp: usize, b: SyncObject, generation: u64, mask: WarpMask) -> Result<(), CheckFailure> {
        let pending = timed(&self.rendezvous, &GLOBAL_LOCK_WAIT_US).remove(&warp).unwrap_or_default();
        let mut keep = Vec::new();
        for (occurrence, give, entry, lanes, pieces, barrier, seq) in pending {
            if barrier != b || !lanes.and_not(mask).is_empty() {
                keep.push((occurrence, give, entry, lanes, pieces, barrier, seq));
                continue;
            }
            self.place_rendezvous_give(&occurrence, give, entry, lanes, pieces, (b, generation), warp, seq)?;
        }
        if !keep.is_empty() {
            timed(&self.rendezvous, &GLOBAL_LOCK_WAIT_US).insert(warp, keep);
        }
        let in_give = self.scopes.slot(warp).as_ref().is_some_and(|s| s.give.is_some());
        if in_give {
            self.bind_give(warp, b, generation, Release::Generic { scope: MemoryScope::Cta }, &[], mask)?;
        }
        Ok(())
    }

    /// PTX `bar.warp.sync` orders the participating threads' memory accesses.
    pub(super) fn warp_rendezvous(&self, warp: usize, mask: WarpMask) -> Result<(), CheckFailure> {
        let generation = self.warp_syncs[warp].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        {
            let mut last = guard(&self.warp_last_sync[warp]);
            for lane in mask {
                last[lane] = generation;
            }
        }
        let ready = {
            let mut pending = guard(&self.warp_rendezvous[warp]);
            if pending.is_empty() {
                return Ok(());
            }
            let (ready, waiting): (Vec<_>, Vec<_>) =
                std::mem::take(&mut *pending).into_iter().partition(|(_, _, _, lanes, _, _)| lanes.and_not(mask).is_empty());
            *pending = waiting;
            ready
        };
        if ready.is_empty() {
            return Ok(());
        }
        let binding = (SyncObject::WarpSync(warp), generation);
        for (occurrence, give, entry, lanes, pieces, seq) in ready {
            self.place_rendezvous_give(&occurrence, give, entry, lanes, pieces, binding, warp, seq)?;
        }
        self.complete(binding)
    }

    pub(super) fn place_rendezvous_give(
        &self,
        occurrence: &Arc<Mutex<Occurrence>>,
        give: u64,
        entry: Entry,
        lanes: WarpMask,
        pieces: Vec<Piece>,
        binding: Binding,
        warp: usize,
        (site, seq): (u64, u64),
    ) -> Result<(), CheckFailure> {
        let key = guard(occurrence).key;
        let _placing = self.placing.stripe(&key);
        // One give may span several instances (one per lane): each
        // instance's holds follow the give to its home.
        let (home, _) = self.bind_place(occurrence, give, binding)?;
        self.adopt(&self.root(occurrence), &home, give, std::iter::once((&entry, pieces.as_slice())));
        let mut o = guard(&home);
        o.bind(binding.0, binding.1);
        // Its site: the records of one give site release each byte as often as the record naming it most (bytes named
        // by different lanes are one claim), as a link give's.
        o.add_give_at(site, entry, pieces, Coverage::Thread, self.cta(warp), Release::Generic { scope: MemoryScope::Cta }, Some(binding.0));
        o.gives.last_mut().expect("give").arrival = Some((warp, lanes, seq));
        self.router.note_arrival(warp, lanes, seq);
        o.word_facts.extend(self.word_facts(warp, lanes));
        o.fence_facts.extend(self.router.fences.facts(warp, lanes));
        Ok(())
    }

    pub(super) fn warp_wait(&self, warp: usize, mask: WarpMask) -> Result<cert::Wait, CheckFailure> {
        let last = guard(&self.warp_last_sync[warp]);
        let mut generations = mask.into_iter().map(|lane| last[lane]);
        let first = generations.next().unwrap_or(u64::MAX);
        if first == u64::MAX || generations.any(|g| g != first) {
            return Err(self.diagnostics.error(format!(
                "a WarpSync take by warp {warp} lanes {mask:?} follows no common `__syncwarp` of those lanes"
            )));
        }
        Ok(cert::Wait { barrier: SyncObject::WarpSync(warp), generation: first, acquire: true, scope: MemoryScope::Cta })
    }

    pub(super) fn mbarrier_arrive(
        &self,
        warp: usize,
        cta: usize,
        mask: WarpMask,
        arrival: &crate::MbarrierArrival,
    ) -> Result<(), CheckFailure> {
        let barrier = arrival.barrier;
        let b = SyncObject::Mbarrier(barrier);
        let generation = arrival.generation;
        self.check_link_barrier_use(warp, barrier, "mbarrier.arrive")?;
        {
            let mut order = self.generation(warp);
            order
                .mbarrier_join(barrier, generation, warp, Self::mbarrier_class(cta, arrival.scope), "arrival")
                .map_err(|e| self.diagnostics.error(e))?;
            if barrier.target_global_cta_id() != cta {
                let stamp = order.stamp(warp).map_err(|e| self.diagnostics.error(e))?;
                timed(&self.remote_arrivals, &GLOBAL_LOCK_WAIT_US).push((barrier.target_global_cta_id(), warp, stamp));
            }
        }
        if self.scopes.slot(warp).is_none() {
            self.raw_phase(b, generation)?;
        }
        let key = SyncKey { object: b, class: Self::mbarrier_class(cta, arrival.scope), generation };
        self.contribute(key, warp, mask, arrival.release, 0);
        let fenced = self.scopes.slot(warp).as_ref().and_then(|scope| scope.fence);
        let release = match (arrival.release, fenced) {
            (true, _) => Release::Generic { scope: arrival.scope },
            (false, Some(true)) => Release::SharedCta,
            (false, Some(false)) => Release::Generic { scope: MemoryScope::Cluster },
            (false, None) => Release::Relaxed,
        };
        // A relaxed arrival after a release fence releases only what precedes the fence.
        self.bind_give(warp, b, generation, release, &[], if arrival.release { mask } else { WarpMask::NONE })?;
        if arrival.drop {
            self.barrier_expected.stripe(&b).insert(b, None);
        }
        self.record_arrivals(b, generation, arrival.count, arrival.completed)?;
        if arrival.completed {
            self.phase_completed(barrier, generation)?;
        }
        Ok(())
    }
}
