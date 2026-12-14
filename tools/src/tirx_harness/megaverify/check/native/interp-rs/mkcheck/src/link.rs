use super::*;

impl LaunchState {
    pub(super) fn pieces(&self, operation: &OperationContext, marker: &MkMarkerEffect, mask: WarpMask) -> Result<Vec<Piece>, CheckFailure> {
        let _cost = prof::scope(prof::Term::Pieces);
        match self.resolver.pieces(operation, marker, mask) {
            Err(error) => Err(self.diagnostics.error(error)),
            Ok(Err(reason)) => Err(self.diagnostics.incomplete(reason)),
            Ok(Ok(pieces)) => {
                Counters::add(&self.counters().piece_markers, 1);
                Counters::add(&self.counters().piece_spans, pieces.iter().map(|p| p.spans.runs().len() as u64).sum());
                Ok(pieces)
            }
        }
    }

    pub(crate) fn observe_marker(&self, operation: &OperationContext, marker: &MkMarkerEffect) -> Result<(), CheckFailure> {
        Counters::add(&self.counters().markers, 1);
        let launch = marker.contract() == Some(Contract::Launch);
        if marker.kind() == MarkerKind::Collect {
            return self.collect(operation, marker);
        }
        let expanded;
        let marker = if marker.permissions().iter().any(|p| p.collection().is_some()) {
            expanded = self.expand_collections(operation, marker)?;
            &expanded
        } else {
            marker
        };
        match marker.kind() {
            MarkerKind::TaskEnter => {
                let created = self.router.enter(operation, marker).map_err(|e| self.diagnostics.error(e))?;
                Counters::add(&self.counters().instances, created);
                Ok(())
            }
            MarkerKind::TaskExit => {
                let left = self.router.exit(operation, marker).map_err(|e| self.diagnostics.error(e))?;
                self.abandon_claims(&left, operation.id().global_warp_id())
            }
            MarkerKind::Give if launch && marker.completion() == Some(Completion::Available) => self.declare_available(operation, marker),
            MarkerKind::Give if launch && marker.completion() == Some(Completion::Init) => Err(self.diagnostics.incomplete(
                "a launcher init give (R shares any thread may take) is not supported yet",
            )),
            MarkerKind::Take if launch => self.launcher_take(operation, marker),
            MarkerKind::Give if launch => self.launcher_give(operation, marker),
            MarkerKind::ContractEnter => self.contract_enter(operation, marker),
            MarkerKind::Give if marker.contract() == Some(Contract::Lamport) => self.lamport_give(operation, marker),
            MarkerKind::Give => self.link_give(operation, marker),
            MarkerKind::ContractExit => self.contract_exit(operation),
            MarkerKind::Take => self.link_take(operation, marker),
            MarkerKind::Init => {
                let warp = operation.id().global_warp_id();
                let scope = self.scopes.slot(warp).take();
                match scope {
                    Some(scope) if marker.contract() == Some(Contract::Lamport) => self.lamport_close(operation, marker, scope, false),
                    _ => Ok(()),
                }
            }
            kind => Err(self.diagnostics.incomplete(format!(
                "{kind:?} marker on link contract {:?} is not supported yet",
                marker.contract_name().unwrap_or("none")
            ))),
        }
    }

    pub(super) fn declare_available(&self, operation: &OperationContext, marker: &MkMarkerEffect) -> Result<(), CheckFailure> {
        let warp = operation.id().global_warp_id();
        let (groups, _) = self.router.current(warp, operation.active_mask());
        if !groups.is_empty() {
            return Err(self.diagnostics.error("mk.launch_available is declared inside a Task"));
        }
        for piece in self.pieces(operation, marker, operation.active_mask())? {
            if piece.kind != crate::PermKind::Read
                || piece.spans.runs().iter().any(|run| run.storage.0 != PhysicalAccessSpace::Global)
            {
                return Err(self.diagnostics.error(format!(
                    "mk.launch_available declares {}: only R permissions of global memory",
                    piece.label
                )));
            }
            self.pdl.declare(&piece.spans);
        }
        Ok(())
    }

    /// checker-design §1.7.
    pub(super) fn collect(&self, operation: &OperationContext, marker: &MkMarkerEffect) -> Result<(), CheckFailure> {
        let warp = operation.id().global_warp_id();
        let (_, residual) = self.router.current(warp, operation.active_mask());
        if !residual.is_empty() {
            return Err(self.diagnostics.error("a permission collection's collect occurs outside a Task"));
        }
        if marker.permissions().iter().any(|p| p.collection().is_some()) {
            return Err(self.diagnostics.error("a permission collection collects pieces, not another collection"));
        }
        // A use is ordered after the collect by a release of this warp after its
        // latest event.
        let (slot, after) = self.generation(warp).position(warp).map_err(|e| self.diagnostics.error(e))?;
        let mut collections = timed(&self.collections, &GLOBAL_LOCK_WAIT_US);
        let batches = collections.entry((self.cta(warp), marker.link().unwrap_or(0))).or_default();
        if !batches.last().is_some_and(|last| last.warp == warp && last.after == after) {
            batches.push(Collected { warp, slot, after, pieces: Vec::new() });
        }
        let pieces = &mut batches.last_mut().expect("pushed").pieces;
        let start = pieces.len();
        for permission in marker.permissions() {
            for lane in operation.active_mask() {
                let piece = permission.at_lane(lane);
                if piece.is_empty_fixed()
                    || pieces[start..].contains(&piece)
                    || pieces.last_mut().is_some_and(|last| last.coalesce(&piece))
                {
                    continue;
                }
                pieces.push(piece);
            }
        }
        Ok(())
    }

    /// A collect unordered with the use is not named, whichever runs first, so
    /// the pieces do not depend on the schedule.
    pub(super) fn expand_collections(&self, operation: &OperationContext, marker: &MkMarkerEffect) -> Result<MkMarkerEffect, CheckFailure> {
        let warp = operation.id().global_warp_id();
        let cta = self.cta(warp);
        let now = self.generation(warp).stamp(warp).map_err(|e| self.diagnostics.error(e))?;
        let collections = timed(&self.collections, &GLOBAL_LOCK_WAIT_US);
        let mut permissions = Vec::new();
        for permission in marker.permissions() {
            match permission.collection() {
                Some(id) => permissions.extend(
                    collections
                        .get(&(cta, id))
                        .into_iter()
                        .flatten()
                        .filter(|batch| batch.warp == warp || now.ordered_component(batch.slot) > batch.after)
                        .flat_map(|batch| batch.pieces.iter().cloned()),
                ),
                None => permissions.push(permission.clone()),
            }
        }
        Ok(marker.clone().with_permissions(permissions))
    }

    pub(super) fn by_handoff(marker: &MkMarkerEffect, mask: WarpMask) -> Vec<(i64, WarpMask)> {
        let mut out: Vec<(i64, WarpMask)> = Vec::new();
        let ids = marker.values().first();
        for lane in mask {
            let id = ids.map_or(0, |values| values[lane]);
            match out.iter_mut().find(|(known, _)| *known == id) {
                Some((_, lanes)) => *lanes = lanes.or(lane_mask(lane)),
                None => out.push((id, lane_mask(lane))),
            }
        }
        out
    }

    pub(super) fn contract_enter(&self, operation: &OperationContext, marker: &MkMarkerEffect) -> Result<(), CheckFailure> {
        let _cost = prof::scope(prof::Term::Occurrence);
        let supported = match marker.contract() {
            Some(Contract::Mbarrier | Contract::NamedBarrier | Contract::WarpSync | Contract::BulkGroup | Contract::CpAsyncGroup) => true,
            Some(Contract::Counter) => marker.counter_kind().is_some(),
            Some(Contract::Lamport) => true,
            _ => false,
        };
        if !supported {
            let (contract, protocol) = marker.link_info().map_or(("", ""), |link| (&*link.contract_name, &*link.protocol_name));
            return Err(self.diagnostics.incomplete(format!("{contract} links ({protocol}) are not supported yet")));
        }
        let warp = operation.id().global_warp_id();
        let mut slot = self.scopes.slot(warp);
        if slot.is_some() {
            return Err(self.diagnostics.error(format!("warp {warp} nests link operations")));
        }
        *slot = Some(Scope { marker: marker.clone(), mask: operation.active_mask(), give: None, wait: None, word_wait: None, fence: None, resets: Vec::new(), lamport: Default::default() });
        Ok(())
    }

    pub(super) fn occurrence_key(&self, marker: &MkMarkerEffect, warp: usize, id: i64) -> OccurrenceKey {
        (marker.link().unwrap_or(0), self.domain_instance(marker.domain().unwrap_or(Domain::Cta), warp), id)
    }

    pub(super) fn link_give(&self, operation: &OperationContext, marker: &MkMarkerEffect) -> Result<(), CheckFailure> {
        let _cost = prof::scope(prof::Term::Occurrence);
        let warp = operation.id().global_warp_id();
        let mask = operation.active_mask();
        // Mbarrier `pred=`, the marker's value after the stage: the arrive or commit is predicated the same way.
        let mask = match (marker.contract(), marker.values().get(2)) {
            (Some(Contract::Mbarrier), Some(pred)) => mask.lanes().filter(|&lane| pred[lane] != 0).fold(WarpMask::NONE, |m, lane| m.or(WarpMask::lane(lane))),
            _ => mask,
        };
        if mask.is_empty() {
            return Ok(());
        }
        Counters::add(&self.counters().gives, 1);
        let ids = Self::by_handoff(marker, mask);
        if ids.len() != 1 {
            return Err(self.diagnostics.error("a device link give must name one handoff id"));
        }
        let id = ids[0].0;
        let key = self.occurrence_key(marker, warp, id);
        let label = format!("{} link {} handoff {id}", marker.contract_name().unwrap_or("?"), key.0);
        let completion = marker.completion().unwrap_or(Completion::Thread);
        if completion == Completion::Init {
            let occurrence = self.init_root(key, &label, None);
            if marker.contract() == Some(Contract::Counter) {
                let lane = mask.first().unwrap_or(0);
                let link = marker.link().unwrap_or(0);
                let word = marker.values().get(1).map_or(0, |v| v[lane]);
                let value = marker.values().get(2).map_or(0, |v| v[lane]) as u64;
                timed(&self.declared_launch, &GLOBAL_LOCK_WAIT_US).insert((link, word), value);
                // A take or give that reached the word first registered it without this value.
                let registered = self.word_ids.waited_read().get(&(link, word)).copied();
                if let Some(span) = registered {
                    let mut words = self.words_of(&span);
                    let log = words.logs.get_mut(&span).expect("registered");
                    log.declared = Some(value);
                    if let Some(launch) = log.launch.filter(|launch| *launch != value) {
                        return Err(self.diagnostics.error(format!(
                            "Counter link {link} word {word}: the word's launch value is {launch}, but the protocol declares {value} (C-launch)"
                        )));
                    }
                }
            }
            let pieces = self.pieces(operation, marker, mask)?;
            {
                // Each thread executes the init give; the first issues the bytes, possibly long before
                // another thread reaches it (the bytes may have moved on by then).
                let mut o = guard(&occurrence);
                let occurrence_id = o.id;
                for piece in pieces {
                    if o.rooted.iter().any(|done| done.covers_set(&piece.spans)) {
                        continue;
                    }
                    self.inter
                        .root_give(occurrence_id, piece.kind, &piece.spans, &piece.label)
                        .map_err(|e| self.diagnostics.error(e))?;
                    o.rooted.push(piece.spans.clone());
                }
            }
            if let Some(scope) = self.scopes.slot(warp).as_mut() {
                let id = self.next_give.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                scope.give = Some(GiveScope { id, site: 0, seq: operation.id().sequence(), occurrence, groups: Vec::new(), bound: true });
            }
            return Ok(());
        }
        if !matches!(completion, Completion::Thread | Completion::Target | Completion::Tcgen05 | Completion::CpAsync) {
            let name = marker.link_info().map_or("", |link| &*link.completion_name);
            return Err(self.diagnostics.incomplete(format!("Mbarrier {name} completion is not supported yet")));
        }
        let (groups, residual) = self.router.current(warp, mask);
        if !residual.is_empty() {
            return Err(self.diagnostics.error(format!("link give by warp {warp} outside a Task")));
        }
        let event = (groups.first().map_or(0, |g| g.entry.id), EventKey::new(marker, id));
        let lanes = mask.into_iter().map(|lane| (warp, lane as u8)).collect::<Vec<_>>();
        let occurrence = self.root(&self.giving_occurrence(key, label, event, &lanes));
        let occurrence_id = guard(&occurrence).id;
        let mut scope_groups = Vec::new();
        for group in groups {
            let pieces = self.pieces(operation, marker, group.mask)?;
            let spans = Piece::spans_of(&pieces);
            let taken = guard(&occurrence).takes.iter().find(|(i, _, _)| *i == group.entry.id).map(|(_, _, l)| l.clone());
            if let Some(taken) = taken {
                let label = guard(&occurrence).label.clone();
                return Err(self.diagnostics.error(self_handoff(&taken, &label, &labels(&pieces), &lock(&group.entry.instance).label)));
            }
            let mut instance = lock(&group.entry.instance);
            instance.note_uncovered(occurrence_id, &spans);
            if let Some(conflict) = instance.give_conflict(occurrence_id, warp, group.mask, &spans) {
                return Err(self.diagnostics.error(format!(
                    "give in {}: {conflict}; the give has no usable covering permission segment (G1)",
                    instance.label
                )));
            }
            let release = match completion {
                Completion::Target => intra::GiveCompletion::Target,
                Completion::Tcgen05 => intra::GiveCompletion::Commit,
                _ => intra::GiveCompletion::Thread,
            };
            instance.begin_give(occurrence_id, warp, group.mask, &spans, release);
            drop(instance);
            scope_groups.push((group.entry, group.mask, pieces));
        }
        let mut slot = self.scopes.slot(warp);
        let Some(scope) = slot.as_mut() else {
            return Err(self.diagnostics.error("link give outside its link operation"));
        };
        let targets = (completion == Completion::Target).then(|| scope_groups.clone());
        let give_id = self.next_give.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        scope.give = Some(GiveScope { id: give_id, site: marker.marker_site().unwrap_or(0), seq: operation.id().sequence(), occurrence: Arc::clone(&occurrence), groups: scope_groups, bound: false });
        drop(slot);
        for (entry, mask, pieces) in targets.into_iter().flatten() {
            let (actors, owns) = {
                let mut instance = lock(&entry.instance);
                // A target give that names no bytes (an arm) releases nothing at a payload's
                // completion: the payloads stay for the next target give that names bytes, except the lane's relaxed
                // complete_tx payloads, which access nothing and place this give.
                let owns = if pieces.is_empty() {
                    mask.into_iter().flat_map(|lane| instance.claim_relaxed(warp, lane)).collect::<Vec<_>>()
                } else {
                    let given = Piece::spans_of(&pieces);
                    let owns = mask.into_iter().flat_map(|lane| instance.claim_payloads(warp, lane, &given)).collect::<Vec<_>>();
                    // A relaxed complete_tx orders no access before the taker. Whether the taker is ordered
                    // after the bytes' accesses some other way is not modeled: incomplete, not a defect PTX names.
                    if owns.iter().any(|(actor, after, through)| instance.claims_relaxed(*actor, *after, *through)) {
                        return Err(self.diagnostics.incomplete(format!(
                            "target give in {}: relaxed complete_tx cannot release permissions; a give it completes names no bytes",
                            instance.label
                        )));
                    }
                    owns
                };
                // The release covers every earlier payload of the lane (`Coverage::Target`); when it binds decides only
                // whether a take finds the handoff settled, and a pending take is checked as an immediate one.
                let actors = mask.into_iter().flat_map(|lane| instance.payload_actors(warp, lane)).collect::<Vec<_>>();
                (actors, owns)
            };
            guard(&occurrence).pending_targets.push(PendingTarget {
                entry: entry.clone(),
                warp,
                pieces,
                actors,
                owns,
                give: give_id,
                link: marker.link().unwrap_or(0),
                claimed: 0,
            });
            self.awaiting_target.stripe(&(entry.id, warp)).entry((entry.id, warp)).or_default().push(Arc::clone(&occurrence));
            if tracing() {
                let occ = guard(&occurrence).id;
                let owned = guard(&occurrence).pending_targets.last().map(|t| format!("{:?}", t.owns)).unwrap_or_default();
                timed(&self.unclaimed, &UNCLAIMED_LOCK_WAIT_US).note_issuer((entry.id, warp), || format!("target give {give_id} in occ {occ} owns {owned}"));
            }
            self.bind_targets(entry.id, warp)?;
        }
        Ok(())
    }

    /// `releasing`: the lanes whose instruction is the release (C-reset-order carries their Counter word events).
    pub(super) fn bind_give(&self, warp: usize, b: SyncObject, generation: u64, release: Release, covered: &[(ActorKey, u32)], releasing: WarpMask) -> Result<(), CheckFailure> {
        let _cost = prof::scope(prof::Term::Occurrence);
        if !matches!(release, Release::Async) {
            // A thread arrival releases the giving lanes' accesses, also in a give whose completion is a target's
            // (the only gives whose snapshots do not release).
            let giving = self.scopes.slot(warp).as_ref().filter(|scope| scope.marker.completion() == Some(Completion::Target)).and_then(|scope| scope.give.as_ref()).map(|give| {
                (guard(&give.occurrence).id, give.groups.iter().map(|(entry, mask, _)| (entry.clone(), *mask)).collect::<Vec<_>>())
            });
            if let Some((id, groups)) = giving {
                for (entry, mask) in groups {
                    lock(&entry.instance).give_released(id, warp, mask);
                }
            }
        }
        let mut slot = self.scopes.slot(warp);
        let Some(scope) = slot.as_mut() else { return Ok(()) };
        let Some(give) = scope.give.as_mut() else { return Ok(()) };
        self.link_barriers.stripe(&b).insert(b, scope.marker.link().unwrap_or(0));
        give.bound = true;
        let completion = scope.marker.completion().unwrap_or(Completion::Thread);
        let link = scope.marker.link().unwrap_or(0);
        if self.raw_phases.contains(&(b, generation)) {
            return Err(self.diagnostics.error(format!(
                "a raw mbarrier operation outside every give touched generation {generation} of the barrier this link binds (M-excl)"
            )));
        }
        let commit = match (release, covered.first()) {
            (Release::Async, Some(commit)) => Some(*commit),
            _ => None,
        };
        let key = guard(&give.occurrence).key;
        let placing = self.placing.stripe(&key);
        let (home, first) = self.bind_place(&give.occurrence, give.id, (b, generation))?;
        if first {
            self.adopt(&give.occurrence, &home, give.id, give.groups.iter().map(|(entry, _, pieces)| (entry, pieces.as_slice())));
        }
        give.occurrence = home;
        let mut occurrence = guard(&give.occurrence);
        match commit {
            Some(commit) => occurrence.bind_commit(b, generation, commit),
            None => occurrence.bind(b, generation),
        }
        if matches!(release, Release::Generic { .. }) {
            occurrence.word_facts.extend(self.word_facts(warp, releasing));
            occurrence.fence_facts.extend(self.router.fences.facts(warp, releasing));
        }
        for (entry, mask, pieces) in &give.groups {
            let coverage = match completion {
                Completion::Tcgen05 => match covered.first() {
                    Some(&(actor, epoch)) => Coverage::Commit { actor, epoch },
                    None => Coverage::Thread,
                },
                // Each giving lane's arrive tracks its own prior copies: the give is covered by every lane's.
                Completion::CpAsync => {
                    let instance = lock(&entry.instance);
                    Coverage::Target(
                        mask.into_iter()
                            .flat_map(|lane| {
                                [Stream::Main, Stream::Writes].map(|stream| {
                                    let actor = ActorKey { family: Family::CpAsync, warp, lane: lane as u8, stream };
                                    (actor, instance.actor_epoch(actor))
                                })
                            })
                            .chain(covered.iter().copied())
                            .collect(),
                    )
                }
                Completion::Target => {
                    // A multicast payload is keyed by its first barrier, possibly another CTA's copy.
                    let instance = lock(&entry.instance);
                    Coverage::Target(
                        mask.into_iter()
                            .flat_map(|lane| instance.payload_actors(warp, lane))
                            .filter(|(actor, _)| match actor.stream {
                                Stream::Barrier(barrier) => {
                                    let object = SyncObject::Mbarrier(barrier);
                                    object == b || self.link_barriers.stripe(&object).get(&object).is_none_or(|l| *l == link)
                                }
                                _ => true,
                            })
                            .collect(),
                    )
                }
                _ => Coverage::Thread,
            };
            let thread = matches!(coverage, Coverage::Thread);
            occurrence.add_give_at(give.site, entry.clone(), pieces.clone(), coverage, self.cta(warp), release, Some(b));
            if thread {
                occurrence.gives.last_mut().expect("give").arrival = Some((warp, *mask, give.seq));
                self.router.note_arrival(warp, *mask, give.seq);
            }
        }
        let occurrence_ref = Arc::clone(&give.occurrence);
        drop(occurrence);
        drop(placing);
        drop(slot);
        let mut index = self.by_generation.stripe(&(b, generation));
        let list = index.entry((b, generation)).or_default();
        if !list.iter().any(|o| Arc::ptr_eq(o, &occurrence_ref)) {
            list.push(occurrence_ref);
        }
        Ok(())
    }

    pub(super) fn contract_exit(&self, operation: &OperationContext) -> Result<(), CheckFailure> {
        let _cost = prof::scope(prof::Term::Occurrence);
        let warp = operation.id().global_warp_id();
        let Some(scope) = self.scopes.slot(warp).take() else {
            return Err(self.diagnostics.error(format!("warp {warp} ends a link operation it did not start")));
        };
        if scope.marker.contract() == Some(Contract::Lamport) {
            let marker = scope.marker.clone();
            return self.lamport_close(operation, &marker, scope, false);
        }
        if let Some(give) = &scope.give {
            let target = scope.marker.completion() == Some(Completion::Target);
            if !give.bound && scope.marker.protocol() == Some(Protocol::WarpRendezvous) {
                let mut pending = guard(&self.warp_rendezvous[warp]);
                for (entry, mask, pieces) in &give.groups {
                    pending.push((Arc::clone(&give.occurrence), give.id, entry.clone(), *mask, pieces.clone(), (give.site, give.seq)));
                }
                return Ok(());
            }
            if !give.bound && scope.marker.protocol() == Some(Protocol::NamedRendezvous) {
                let name = scope.marker.values().get(1).map_or(-1, |v| v[scope.mask.first().unwrap_or(0)]);
                let barrier = SyncObject::Named(NamedBarrierId::new(self.cta(warp), name as u32));
                let mut pending = timed(&self.rendezvous, &GLOBAL_LOCK_WAIT_US);
                let list = pending.entry(warp).or_default();
                for (entry, mask, pieces) in &give.groups {
                    list.push((Arc::clone(&give.occurrence), give.id, entry.clone(), *mask, pieces.clone(), barrier, (give.site, give.seq)));
                }
                return Ok(());
            }
            if !give.bound && !target {
                return Err(self.diagnostics.error(format!(
                    "{} give by warp {warp} executed no arrival, commit or completion",
                    scope.marker.contract_name().unwrap_or("?")
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn phase_completed(&self, barrier: PhysicalBarrierId, generation: u64) -> Result<(), CheckFailure> {
        self.generation_for_cta(barrier.target_global_cta_id()).mbarrier_closed(barrier, generation).map_err(|e| self.diagnostics.error(e))?;
        self.complete((SyncObject::Mbarrier(barrier), generation))
    }

    pub(super) fn complete(&self, binding: Binding) -> Result<(), CheckFailure> {
        let _cost = prof::scope(prof::Term::Occurrence);
        self.completed_generations.insert(binding);
        let occurrences = self.by_generation.stripe(&binding).get(&binding).cloned().unwrap_or_default();
        for occurrence in occurrences {
            self.finalize_if_ready(&occurrence)?;
        }
        if !timed(&self.unclaimed, &UNCLAIMED_LOCK_WAIT_US).pending(&binding) {
            self.settled.insert(binding);
        }
        Ok(())
    }

    pub(super) fn link_take(&self, operation: &OperationContext, marker: &MkMarkerEffect) -> Result<(), CheckFailure> {
        let _cost = prof::scope(prof::Term::Occurrence);
        let warp = operation.id().global_warp_id();
        let mask = operation.active_mask();
        Counters::add(&self.counters().takes, 1);
        let Some(scope) = self.scopes.slot(warp).take() else {
            return Err(self.diagnostics.error(format!("warp {warp} takes outside its link operation")));
        };
        if marker.contract() == Some(Contract::Counter) {
            return self.counter_take(operation, marker, scope);
        }
        if marker.contract() == Some(Contract::Lamport) {
            return self.lamport_close(operation, marker, scope, true);
        }
        let wait = if marker.protocol() == Some(Protocol::WarpRendezvous) {
            self.warp_wait(warp, mask)?
        } else {
            let Some(wait) = scope.wait else {
                let contract = marker.contract_name().unwrap_or("?");
                if matches!(marker.contract(), Some(Contract::BulkGroup | Contract::CpAsyncGroup)) {
                    let writes = self.pieces(operation, marker, mask)?.iter().any(|piece| piece.kind != crate::PermKind::Read);
                    return Err(self.diagnostics.error(if writes {
                        format!(
                            "{contract} take by warp {warp} of bytes the group writes: its wait leaves them pending at FullComplete \
                             (a `.read` wait completes the group's source reads only)"
                        )
                    } else {
                        format!(
                            "{contract} take by warp {warp} did not execute its wait: no wait in the take completed a group \
                             of its handoff (a wait before the take leaves the given group without a take, its handoff pending)"
                        )
                    }));
                }
                return Err(self.diagnostics.error(format!("{contract} take by warp {warp} did not execute its wait")));
            };
            wait
        };
        let ids = Self::by_handoff(marker, mask);
        if ids.len() != 1 {
            return Err(self.diagnostics.error("a device link take must name one handoff id"));
        }
        let key = self.occurrence_key(marker, warp, ids[0].0);
        let found = if wait.generation == cert::INITIAL_PHASE {
            self.init_occurrence(key)
        } else {
            self.bound_occurrence(key, (wait.barrier, wait.generation))
        };
        if found.is_none()
            && marker.protocol() == Some(Protocol::WarpRendezvous)
            && self.pieces(operation, marker, mask)?.iter().all(|piece| piece.spans.is_empty())
        {
            return Ok(());
        }
        let occurrence = found
        .ok_or_else(|| {
                self.diagnostics.error(format!(
                    "take of link {} handoff {} by warp {warp}: no give arrived on the generation its wait completed (M-pos/M-first)",
                    key.0, key.2
                ))
            })?;
        self.take_from(operation, marker, key, occurrence, wait)
    }

    /// The caller matched `occurrence`'s certificate to the take's wait.
    pub(super) fn take_from(
        &self,
        operation: &OperationContext,
        marker: &MkMarkerEffect,
        key: OccurrenceKey,
        occurrence_ref: Arc<Mutex<Occurrence>>,
        wait: cert::Wait,
    ) -> Result<(), CheckFailure> {
        let _cost = prof::scope(prof::Term::Occurrence);
        let warp = operation.id().global_warp_id();
        let mask = operation.active_mask();
        let (groups, residual) = self.router.current(warp, mask);
        if !residual.is_empty() {
            return Err(self.diagnostics.error(format!("link take by warp {warp} outside a Task")));
        }
        // An occurrence that has not released waits for a giving warp that has
        // not reached its give yet (an unclaimed payload): the take's holds
        // exist now and the rest settles when the occurrence releases.
        let binding = (wait.barrier, wait.generation);
        let mut occurrence_ref = occurrence_ref;
        let mut occurrence = guard(&occurrence_ref);
        while let Some(next) = occurrence.forward.clone() {
            drop(occurrence);
            occurrence_ref = next;
            occurrence = guard(&occurrence_ref);
        }
        let word_facts = if wait.acquire { occurrence.word_facts.clone() } else { Vec::new() };
        let fence_facts = if wait.acquire { occurrence.fence_facts.clone() } else { Vec::new() };
        let pending = (!occurrence.finalized).then(|| self.next_occurrence.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
        {
            let finalized = occurrence.finalized;
            occurrence.note(|| format!("take by warp {warp} gen {} finalized {finalized}", binding.1));
        }
        if pending.is_some() {
            Counters::add(&self.counters().take_waits, 1);
        }
        let taker_cta = self.cta(warp);
        for group in groups {
            let mut instance = lock(&group.entry.instance);
            let mut pieces = self.pieces(operation, marker, group.mask)?;
            let event = instance.waited_take(EventKey::new(marker, key.2).waited(wait.barrier, wait.generation), warp, group.mask);
            let joined = instance.joins_take(event, warp, group.mask);
            if joined {
                instance.join_take(event, warp, group.mask, &[]).map_err(|fault| self.fault(fault))?;
                pieces.retain(|piece| !instance.take_covers_copy(event, piece.copy, &piece.spans));
                if pieces.is_empty() {
                    continue;
                }
            }
            // A give and its take belong to different Tile occurrences (decomposition.md §1.3): checked here against
            // the gives delivered so far, and at each later give against the takes recorded here.
            let taken = Piece::spans_of(&pieces);
            let own_give = occurrence.gives.iter().map(|g| (&g.entry, &g.pieces))
                .chain(occurrence.pending_targets.iter().map(|t| (&t.entry, &t.pieces)))
                .find(|(entry, _)| entry.id == group.entry.id);
            if let Some((_, given)) = own_give {
                return Err(self.diagnostics.error(self_handoff(&labels(&pieces), &occurrence.label, &labels(given), &instance.label)));
            }
            occurrence.takes.push((group.entry.id, taken, labels(&pieces)));
            let mut holds = pieces
                .iter()
                .map(|piece| NewHold {
                    kind: piece.kind,
                    spans: piece.spans.clone(),
                    label: piece.label.clone(),
                    from_root: false,
                    proxy: if pending.is_some() { Default::default() } else { occurrence.tag.tags_within(&piece.spans) },
                    tcgen: piece.spans.runs().iter().any(|s| s.storage.0 == PhysicalAccessSpace::Tmem),
                    lanes: None,
                    pending,
                    pipe: if pending.is_some() { Vec::new() } else { occurrence.tag.pending_at(&piece.spans) },
                    prefenced: None,
                    observed: if pending.is_some() { Vec::new() } else { occurrence.tag.observed_at(&piece.spans) },
                    tcgen_owed: None,
                    epoch: 0,
                    repeated: false,
                    copy: piece.copy,
                })
                .collect::<Vec<_>>();
            match pending {
                Some(pending) => {
                    instance.note_pending(pending, occurrence.id);
                    occurrence.pending_takes.push(cert::PendingTake {
                        site: event.site,
                        entry: group.entry.clone(),
                        pending,
                        pieces,
                        taker_cta,
                        wait,
                    });
                }
                None => {
                    for warning in occurrence
                        .check_take(&ScopeCheck { taker_cta, wait: &wait, pieces: &pieces })
                        .map_err(|e| self.diagnostics.error(format!("{e} in {}", instance.label)))?
                    {
                        self.note(intra::SCOPE_CTA, || format!("{warning} in {}", instance.label));
                    }
                    let mut epochs = Vec::new();
                    for piece in &pieces {
                        let epoch = instance
                            .check_collected(piece.kind, &piece.spans, &piece.label)
                            .and_then(|()| self.inter.occurrence_take(group.entry.id, &[occurrence.id], piece.kind, &piece.spans, &piece.label, event.site))
                            .map_err(|e| {
                                let history = if tracing() {
                                    let (unclaimed, issuers) = timed(&self.unclaimed, &UNCLAIMED_LOCK_WAIT_US).history(&binding);
                                    format!("; history: {} || unclaimed: {unclaimed} || issuer: {issuers}", occurrence.log.join(" | "))
                                } else {
                                    String::new()
                                };
                                self.diagnostics.error(format!(
                                    "{} in {} (handoff {} of {}: wait {:?}, bindings {:?}, gives {:?}, pending targets {:?}{history})",
                                    self.name_tiles(e),
                                    instance.label,
                                    occurrence.id,
                                    occurrence.label,
                                    binding,
                                    occurrence.bindings,
                                    occurrence.gives.iter().map(|g| (g.entry.id, self.router.label_of(g.entry.id).unwrap_or_default(), g.pieces.iter().map(|p| p.label.to_string()).collect::<Vec<_>>())).collect::<Vec<_>>(),
                                    occurrence.pending_targets.iter().map(|t| t.entry.id).collect::<Vec<_>>(),
                                ))
                            })?;
                        epochs.push(epoch);
                    }
                    for (hold, epoch) in holds.iter_mut().zip(epochs) {
                        hold.epoch = epoch;
                    }
                }
            }
            instance.take(event, warp, group.mask, holds, joined).map_err(|fault| self.fault(fault))?;
        }
        drop(occurrence);
        self.learn_word_facts(warp, mask, &word_facts);
        self.learn_fence_facts(warp, mask, &fence_facts);
        Ok(())
    }
}

fn labels(pieces: &[Piece]) -> String {
    pieces.iter().map(|p| p.label.to_string()).collect::<Vec<_>>().join(", ")
}

pub(super) fn self_handoff(taken: &str, occurrence: &str, given: &str, instance: &str) -> String {
    format!(
        "the take ({}) from {occurrence} is in the Tile occurrence that gave to it ({}): a give and its take belong to different Tile occurrences, in {instance}",
        if taken.is_empty() { "no memory" } else { taken },
        if given.is_empty() { "no memory" } else { given }
    )
}
