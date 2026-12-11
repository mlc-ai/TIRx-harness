use super::*;

impl Instance {
    /// `counts`: each lane's tensormap count at the release.
    pub(super) fn tm_release_at(&mut self, warp: usize, mask: WarpMask, scope: MemoryScope, counts: &[u32; crate::WARP_SIZE]) {
        for p in self.participants(warp, mask) {
            let state = &mut self.states[p as usize];
            state.seq += 1;
            let mark = (self.clocks[p as usize].own, state.seq, scope);
            state.tm_release.push(mark);
            if let Owner::Lane(_, l) = self.owners[p as usize] {
                let state = &mut self.states[p as usize];
                state.tm_marks.push((state.seq, counts[l as usize]));
            }
        }
    }

    pub(super) fn tm_count(&self, thread: u32) -> u32 {
        self.tm.count(thread)
    }

    /// `count`: the lane's tensormap count at the acquire.
    pub(super) fn tm_acquire_at(&mut self, warp: usize, lane: usize, descriptor: &Span, scope: MemoryScope, count: u32) {
        let Some(p) = self.participant(warp, lane) else { return };
        self.states[p as usize].seq += 1;
        let at = Arc::new(self.snapshot(p));
        self.states[p as usize].tm_acquire.push((descriptor.storage, descriptor.start, at, scope, count));
    }

    fn exports(&self, p: Participant) -> Option<&View> {
        self.states[p as usize].tcgen_exports.last().map(|(_, view)| &**view)
    }

    fn joined(&mut self, members: &[Participant], base: Arc<Vec<u32>>, tcgen: &View) {
        for &p in members {
            let clock = &mut self.clocks[p as usize];
            clock.base = Arc::clone(&base);
            clock.own += 1;
            let state = &mut self.states[p as usize];
            merge_view(&mut state.tcgen_pending, tcgen);
            state.seq += 1;
            state.last_join_seq = state.seq;
        }
    }

    /// `acquire` is false for a warp-collective instruction's `.sync`
    /// rendezvous, which is not a point an `after_thread_sync` must follow.
    pub(crate) fn sync_now(&mut self, warp: usize, mask: WarpMask, acquire: bool) {
        let _cost = prof::scope(prof::Term::IntraSync);
        let members = self.participants(warp, mask);
        if members.len() < 2 {
            for &p in &members {
                self.clocks[p as usize].own += 1;
            }
            return;
        }
        let width = self.owners.len();
        let mut merged = vec![0_u32; width];
        let mut seen: Vec<*const Vec<u32>> = Vec::new();
        let mut tcgen = View::new();
        for &p in &members {
            let clock = &self.clocks[p as usize];
            if !seen.contains(&Arc::as_ptr(&clock.base)) {
                seen.push(Arc::as_ptr(&clock.base));
                for (slot, value) in merged.iter_mut().zip(clock.base.iter()) {
                    *slot = (*slot).max(*value);
                }
            }
            merged[p as usize] = merged[p as usize].max(clock.own);
            if let Some(view) = self.exports(p) {
                merge_view(&mut tcgen, view);
            }
        }
        let marks = members.iter().map(|&p| self.states[p as usize].last_join_seq).collect::<Vec<_>>();
        self.joined(&members, Arc::new(merged), &tcgen);
        if !acquire {
            for (&p, mark) in members.iter().zip(marks) {
                self.states[p as usize].last_join_seq = mark;
            }
        }
    }

    pub(crate) fn contribute(&mut self, key: SyncKey, warp: usize, mask: WarpMask, generic: bool) {
        let _cost = prof::scope(prof::Term::IntraSync);
        let members = self.participants(warp, mask);
        if members.is_empty() {
            return;
        }
        // The members' last exports, joined once.
        let mut exports = View::new();
        for &p in &members {
            if let Some(view) = self.exports(p) {
                merge_view(&mut exports, view);
            }
        }
        let width = self.owners.len();
        let pending = self.syncs.entry(key).or_insert_with(PendingSync::new);
        if pending.accumulated.len() < width {
            pending.accumulated.resize(width, 0);
        }
        for &p in &members {
            if generic {
                let clock = &self.clocks[p as usize];
                let address = Arc::as_ptr(&clock.base) as usize;
                if !pending.bases.contains_key(&address) {
                    for (slot, value) in pending.accumulated.iter_mut().zip(clock.base.iter()) {
                        *slot = (*slot).max(*value);
                    }
                    pending.bases.insert(address, Arc::downgrade(&clock.base));
                }
                pending.accumulated[p as usize] = pending.accumulated[p as usize].max(clock.own);
            }
        }
        merge_view(&mut pending.tcgen, &exports);
        pending.merged.clear();
        pending.covered = None;
        self.sync_caches.note(key, pending);
        self.sync_caches.drop_before(&mut self.syncs, key.object, key.generation);
        for &p in &members {
            self.clocks[p as usize].own += 1;
            self.states[p as usize].seq += 1;
        }
    }

    /// A completion of the actor's work through `upto` in its program order: it publishes what is complete of that,
    /// never later work another completion (delivered before it, in some order) already completed.
    pub(crate) fn contribute_async(&mut self, key: SyncKey, actor: ActorKey, upto: u32) {
        let _cost = prof::scope(prof::Term::IntraSync);
        let Some(&p) = self.actors.get(&actor) else { return };
        let completed = self.actor_states[&p].prefix();
        let width = self.owners.len();
        let pending = self.syncs.entry(key).or_insert_with(PendingSync::new);
        if pending.accumulated.len() < width {
            pending.accumulated.resize(width, 0);
        }

        // The generation carries the actor's completed epochs up to the latest that landed on it, whichever of its
        // completions is delivered first (one landing before an earlier epoch completed contributes on that one's).
        let latest = match pending.landed.iter_mut().find(|(q, _)| *q == p) {
            Some((_, at)) => {
                *at = (*at).max(upto);
                *at
            }
            None => {
                pending.landed.push((p, upto));
                upto
            }
        };
        let prefix = completed.min(latest);
        pending.accumulated[p as usize] = pending.accumulated[p as usize].max(prefix);
        pending.tcgen.raise(p, prefix);
        pending.merged.clear();
        pending.covered = None;
    }

    pub(crate) fn resume(&mut self, keys: &[SyncKey], warp: usize, mask: WarpMask, generic: bool) {
        let _cost = prof::scope(prof::Term::IntraSync);
        let members = self.participants(warp, mask);
        for &p in &members {
            self.clocks[p as usize].own += 1;
            let state = &mut self.states[p as usize];
            state.seq += 1;
            state.last_join_seq = state.seq;
        }
        for key in keys {
            let Some(pending) = self.syncs.get_mut(key) else { continue };
            for &p in &members {
                merge_view(&mut self.states[p as usize].tcgen_pending, &pending.tcgen);
                if !generic {
                    continue;
                }
                let clock = &mut self.clocks[p as usize];
                let cached = pending
                    .merged
                    .iter()
                    .find(|(from, _)| std::ptr::eq(from.as_ptr(), Arc::as_ptr(&clock.base)))
                    .map(|(_, to)| Arc::clone(to));
                clock.base = cached.unwrap_or_else(|| {
                    if clock.base.len() <= pending.accumulated.len()
                        && pending.bases.contains_key(&(Arc::as_ptr(&clock.base) as usize))
                    {
                        let whole = pending.covered.get_or_insert_with(|| Arc::new(pending.accumulated.clone()));
                        return Arc::clone(whole);
                    }
                    let mut merged = pending.accumulated.clone();
                    if merged.len() < clock.base.len() {
                        merged.resize(clock.base.len(), 0);
                    }
                    for (slot, value) in merged.iter_mut().zip(clock.base.iter()) {
                        *slot = (*slot).max(*value);
                    }
                    let merged = Arc::new(merged);
                    pending.merged.push((Arc::downgrade(&clock.base), Arc::clone(&merged)));
                    merged
                });
            }
            self.sync_caches.note(*key, pending);
        }
        if let Some(key) = keys.first() {
            self.sync_caches.drop_before(&mut self.syncs, key.object, key.generation);
        }
    }

    pub(crate) fn retire_syncs(&mut self, object: SyncObject, generation: u64) {
        let _cost = prof::scope(prof::Term::IntraSync);
        self.sync_caches.drop_before(&mut self.syncs, object, generation);
        self.syncs.retain(|key, _| !(key.object == object && key.generation + 1 < generation));
    }

    pub(super) fn fenced_in_epoch(&self, stamp: Stamp, storage: StorageKey) -> bool {
        self.view().fenced_in_epoch(stamp, storage)
    }

    pub(crate) fn proxy_fence(&mut self, warp: usize, mask: WarpMask, space: FenceSpace) {
        let _cost = prof::scope(prof::Term::IntraSync);
        for p in self.participants(warp, mask) {
            let own = self.clocks[p as usize].own;
            let state = &mut self.states[p as usize];
            state.seq += 1;
            let seq = state.seq;
            match state.fences.iter_mut().rev().take_while(|(epoch, _, _)| *epoch == own).find(|(_, _, kind)| *kind == space) {
                Some((_, last, _)) => *last = seq,
                None => state.fences.push((own, seq, space)),
            }
            let snapshot = FenceClock::new(&self.clocks[p as usize], p);
            state.proxy_fence_log.push((space, seq, snapshot.clone()));
            let fences = Arc::make_mut(&mut state.proxy_fence);
            match fences.iter_mut().find(|(kind, _, _)| *kind == space) {
                Some(entry) => *entry = (space, seq, snapshot),
                None => fences.push((space, seq, snapshot)),
            }
        }
    }

    pub(crate) fn tcgen_fence_before(&mut self, warp: usize, mask: WarpMask) {
        let _cost = prof::scope(prof::Term::IntraSync);
        let mut shared: Vec<Arc<View>> = Vec::new();
        for p in self.participants(warp, mask) {
            let own = self.clocks[p as usize].own;
            let state = &mut self.states[p as usize];
            state.seq += 1;
            let view = match shared.iter().find(|view| ***view == state.tcgen) {
                Some(view) => Arc::clone(view),
                None => {
                    let view = Arc::new(state.tcgen.clone());
                    shared.push(Arc::clone(&view));
                    view
                }
            };
            state.tcgen_exports.push((own, view));
        }
    }

    pub(crate) fn tcgen_fence_after(&mut self, warp: usize, mask: WarpMask) {
        let _cost = prof::scope(prof::Term::IntraSync);
        for p in self.participants(warp, mask) {
            let state = &mut self.states[p as usize];
            state.seq += 1;
            state.after_fence_seq = state.seq;
            let pending = std::mem::take(&mut state.tcgen_pending);
            merge_view(&mut state.tcgen, &pending);
        }
    }

    pub(crate) fn observe_actor(&mut self, warp: usize, mask: WarpMask, actor: ActorKey, tcgen: bool) {
        self.observe_actor_upto(warp, mask, actor, tcgen, u32::MAX);
    }

    /// `upto`: the work the observation covers (a replayed wait: what was issued at it, though completions of later
    /// work may have been applied since).
    pub(crate) fn observe_actor_upto(&mut self, warp: usize, mask: WarpMask, actor: ActorKey, tcgen: bool, upto: u32) {
        let _cost = prof::scope(prof::Term::IntraSync);
        let Some(&a) = self.actors.get(&actor) else { return };
        let prefix = self.actor_states[&a].prefix().min(upto);
        let own_work = matches!(actor.family, Family::TcgenLd | Family::TcgenSt);
        // Lanes that shared a clock base share the raised one too (a copy per lane would be kept by every
        // generation they contribute to).
        let mut raised: Vec<(Arc<Vec<u32>>, Arc<Vec<u32>>)> = Vec::new();
        for p in self.participants(warp, mask) {
            // Only `waited_reaches` reads a wait: for an issue of `tcgen_issues`, the first wait whose prefix reaches
            // it. An issue delivered later is later in the warp's program than this wait, so its number is above every
            // prefix waited for so far: a wait that is the first to reach none of the issues already here (none at
            // all: nothing is kept) is never read.
            if let Some(issued) = self.tcgen_issued.get(&a).filter(|_| own_work) {
                let (last, waits) = self.tcgen_waited.entry((a, p)).or_default();
                if prefix > *last {
                    if issued.range(*last + 1..=prefix).next().is_some() {
                        waits.push((prefix, self.clocks[p as usize].own));
                    }
                    *last = prefix;
                }
            }
            let clock = &mut self.clocks[p as usize];
            if clock.get(a, p) < prefix {
                match raised.iter().find(|(from, _)| Arc::ptr_eq(from, &clock.base)) {
                    Some((_, to)) => clock.base = Arc::clone(to),
                    None => {
                        let from = Arc::clone(&clock.base);
                        clock.raise(a, prefix);
                        raised.push((from, Arc::clone(&clock.base)));
                    }
                }
            }
            if tcgen {
                self.states[p as usize].tcgen.raise(a, prefix);
            }
        }
    }
}
