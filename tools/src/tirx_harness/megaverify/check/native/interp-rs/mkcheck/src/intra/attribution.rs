//! Which holds an access answers to (C1, C3, notes §3.2). An access by lane `p` is under hold H when `p` is ordered
//! after H's take and not after H's give; H's give must then be ordered after the access. Both are judged at the
//! access, in `p`'s own order:
//! - a hold taken after the access was delivered is not one the access is ordered after (delivery respects
//!   happens-before), so each record keeps the hold ids that existed then (`Record::holds`);
//! - an existing hold the access is not under (not after its take, or after its give) can only lie beside another
//!   hold that authorizes the access: these exceptions are kept per record (`unattributed`).
//!
//! A hold released before an access under it was delivered stays (`released`), so the access is checked against
//! that give as well, whichever of the two was delivered first. Such an access is authorized by another hold on the
//! bytes, so a W hold released while no other hold lies on its bytes is not kept: the W share is the only one (C4),
//! and any later hold of these bytes in the instance is taken through a chain of handoffs from this give, so an
//! access under it is ordered after the give. A kept hold leaves once every lane ordered after its take is ordered
//! after its give: a lane that learns of the take later learns it from one of them, with the give.

use super::*;

struct ReleasedHold {
    id: u64,
    /// Its shares' ledger epoch (0: not known).
    epoch: u32,
    spans: SpanSet,
    /// Shared by the parts of one release with the same take.
    take: Option<Arc<[Stamp]>>,
    /// Each giver and its own epoch at the give (shared by the parts of one release).
    givers: Arc<Vec<(Participant, u32)>>,
    /// An asynchronous completion form's release point: (actor, epoch) a lane has observed once it is after it.
    completes: Arc<[(Participant, u32)]>,
    label: Arc<str>,
}

/// After a released give: after one of its givers, or (commit, target completion) after observing the work whose
/// completion is the release point.
fn released_before(clocks: &[LaneClock], entry: &ReleasedHold, p: Participant) -> bool {
    let clock = &clocks[p as usize];
    entry.givers.iter().any(|&(g, own)| g == p || clock.get(g, p) >= own) || entry.completes.iter().any(|&(a, e)| clock.get(a, p) >= e)
}

impl Attribution {
    pub(super) fn attributed(&self, key: (Participant, u32, u64), holds: u64, ids: &[u64]) -> bool {
        let skip = self.unattributed.get(&key);
        ids.iter().any(|&id| id <= holds && !skip.is_some_and(|skip| skip.contains(&id)))
    }
}

#[derive(Default)]
pub(super) struct Attribution {
    unattributed: HashMap<(Participant, u32, u64), Vec<u64>>,
    released: Vec<Option<ReleasedHold>>,
    index: HoldIndex,
    free: Vec<usize>,
    live: usize,
    next: u64,
    /// Live entries after the last sweep (`retire_released`).
    swept: usize,
}

/// A released part of a hold: (hold id, bytes, its take, label, kind).
/// (hold id, bytes, its take's stamps, label, kind, its take's event, its shares' ledger epoch).
pub(super) type ReleasedPart = (u64, SpanSet, Option<Vec<Stamp>>, Arc<str>, PermKind, Option<EventKey>, u32);

/// An APPEND write or atomic: (bytes, its record key, the hold ids that existed at it).
pub(super) type AppendUse = (Span, (Participant, u32, u64), u64);

/// A kept released hold: its slot and id (a Launcher give's later participants join it).
pub(super) type ReleasedRef = (usize, u64);

impl Instance {
    fn after_take(&self, take: Option<&[Stamp]>, p: Participant) -> bool {
        take.is_none_or(|stamps| self.take_ordered(stamps, p))
    }

    pub(super) fn after_give(&self, givers: &[Arc<Snapshot>], p: Participant) -> bool {
        givers.iter().any(|g| g.me == p || self.clocks[p as usize].get(g.me, p) >= g.clock.own)
    }

    /// The order in which a give by `givers` takes shares of its bytes: first the holds every giver is ordered
    /// after the take of (the givers' own shares, C3), then by the take's identity (marker, handoff, round, and the
    /// first taking lane's thread and program point), never by which take was delivered first.
    pub(super) fn by_giver(&self, slots: &mut [usize], givers: &[Participant]) {
        // The order matters only where two holds share bytes.
        if slots.len() < 2 || !self.share_bytes(slots) {
            return;
        }
        let key = |slot: &usize| {
            let hold = self.holds.get(*slot);
            let theirs = !givers.is_empty() && givers.iter().all(|&g| self.after_take(hold.take.as_deref(), g));
            let event = hold.take_key.map(|k| (k.site, k.link, k.handoff, k.round));
            let first = hold.take.as_ref().and_then(|stamps| {
                stamps
                    .iter()
                    .filter_map(|t| match self.owners[t.p as usize] {
                        Owner::Lane(warp, lane) => Some((warp, lane, t.s)),
                        Owner::Actor(_) => None,
                    })
                    .min()
            });
            (!theirs, event, first)
        };
        slots.sort_by_cached_key(key);
    }

    /// Whether two of `slots` may have bytes in common (their extents overlap).
    fn share_bytes(&self, slots: &[usize]) -> bool {
        let mut extents = slots
            .iter()
            .flat_map(|&slot| self.holds.get(slot).spans.hulls().map(move |hull| (hull.storage, hull.start, hull.end, slot)))
            .collect::<Vec<_>>();
        extents.sort_unstable_by_key(|&(storage, start, ..)| (storage, start));
        let mut reach: Option<(StorageKey, usize, usize)> = None;
        for (storage, start, end, slot) in extents {
            match reach {
                Some((at, far, owner)) if at == storage && start < far && owner != slot => return true,
                Some((at, far, _)) if at == storage && far >= end => {}
                _ => reach = Some((storage, end, slot)),
            }
        }
        false
    }

    /// After `p`'s access of `span` (recorded as `stamp`) was authorized: the existing holds on the bytes it is not
    /// under.
    pub(super) fn note_under(&mut self, p: Participant, stamp: Stamp, span: &Span) {
        // Most accesses are under one hold: nothing to note.
        if !self.holds.several(span) {
            return;
        }
        let slots = self.holds.overlapping(span);
        if slots.len() < 2 {
            return;
        }
        // A root take is a take by its lanes too (C1); an access ordered after no take on the bytes is the root
        // holds' (user, 2026-11-24: the launch's initial bytes are covered by the root take).
        let holds = slots.iter().map(|&slot| self.holds.get(slot)).collect::<Vec<_>>();
        if !self.pending_handoffs.is_empty() {
            let pending = self
                .unsettled_holds
                .iter()
                .filter(|(id, ids)| {
                    self.pending_handoffs.contains_key(id)
                        && holds.iter().any(|h| ids.contains(&h.id) && h.take.as_ref().is_some_and(|stamps| self.take_ordered(stamps, p)))
                })
                .map(|(id, _)| *id)
                .collect::<Vec<_>>();
            for id in pending {
                self.pending_handoffs.get_mut(&id).expect("pending").1.push((stamp.p, stamp.e, stamp.s));
            }
        }
        let after = |h: &Hold| h.take.as_ref().or(h.root.as_ref()).is_none_or(|stamps| self.take_ordered(stamps, p));
        let any = holds.iter().any(|h| after(h));
        let skip = holds
            .iter()
            .filter(|h| {
                let under = after(h) || (h.root.is_some() && !any);
                !under || h.giving.as_ref().is_some_and(|(_, givers)| self.after_give(givers, p))
            })
            .map(|h| h.id)
            .collect::<Vec<_>>();
        if skip.is_empty() {
            return;
        }
        let entry = self.attribution.unattributed.entry((stamp.p, stamp.e, stamp.s)).or_default();
        for id in skip {
            if !entry.contains(&id) {
                entry.push(id);
            }
        }
    }

    fn attributed(&self, record: &Record, ids: &[u64]) -> bool {
        self.attributed_key((record.stamp.p, record.stamp.e, record.stamp.s), record.holds, ids)
    }

    pub(super) fn attributed_key(&self, key: (Participant, u32, u64), holds: u64, ids: &[u64]) -> bool {
        self.attribution.attributed(key, holds, ids)
    }

    /// The records of `cells` under one of the released `parts` on their bytes.
    pub(super) fn under(&self, cells: Vec<(SpanSet, Cell)>, parts: &[ReleasedPart]) -> Vec<(SpanSet, Cell)> {
        // Many parts (a give of many small holds) are looked up by extent, not scanned per cell.
        let index = (parts.len() > 8 && cells.len() > 8).then(|| {
            let mut index = HoldIndex::default();
            for (position, (_, spans, ..)) in parts.iter().enumerate() {
                index.insert(position, spans);
            }
            index
        });
        cells
            .into_iter()
            .map(|(bytes, mut cell)| {
                let ids = match &index {
                    Some(index) => {
                        let mut near = bytes.hulls().flat_map(|hull| index.overlapping(&hull)).collect::<Vec<_>>();
                        near.sort_unstable();
                        near.dedup();
                        near.into_iter().filter(|&i| parts[i].1.overlaps_set(&bytes)).map(|i| parts[i].0).collect::<Vec<_>>()
                    }
                    None => parts.iter().filter(|(_, spans, ..)| spans.overlaps_set(&bytes)).map(|(id, ..)| *id).collect::<Vec<_>>(),
                };
                let ids = &ids[..];
                if cell.write.as_ref().is_some_and(|write| !self.attributed(write, ids)) {
                    cell.write = None;
                }
                cell.reads.retain(|read| self.attributed(read, ids));
                (bytes, cell)
            })
            .collect()
    }

    /// The parts `parts` were released by `givers` at the release point of `coverage`; returns their slots (a
    /// Launcher give's later participants join them).
    pub(super) fn released(&mut self, parts: Vec<ReleasedPart>, givers: &[Arc<Snapshot>], coverage: &Coverage) -> Vec<ReleasedRef> {
        // After any giver: of one giver's points the earliest is the weakest requirement.
        let mut givers = givers.iter().map(|g| (g.me, g.clock.own)).collect::<Vec<_>>();
        givers.sort_unstable();
        givers.dedup_by_key(|g| g.0);
        let completes: Arc<[(Participant, u32)]> = match coverage {
            Coverage::Thread => Arc::new([]),
            Coverage::Commit { actor, epoch } => self.actors.get(actor).map(|&a| (a, *epoch)).into_iter().collect(),
            Coverage::Target(actors) => actors.iter().filter_map(|(actor, epoch)| self.actors.get(actor).map(|&a| (a, *epoch))).collect(),
        };
        let givers = Arc::new(givers);
        let mut last_take: Option<Arc<[Stamp]>> = None;
        let mut slots = Vec::new();
        for (_, spans, take, label, kind, _, epoch) in parts {
            if kind == PermKind::Write && self.holds.overlapping_set(&spans).is_empty() {
                continue;
            }
            // A lane ordered after a later point of a taking lane is ordered after its earlier ones.
            let take = take.map(|mut stamps| {
                if !stamps.is_sorted_by_key(|t| (t.p, t.e, t.s)) {
                    stamps.sort_by_key(|t| (t.p, t.e, t.s));
                }
                stamps.dedup_by_key(|t| t.p);
                match &last_take {
                    Some(last) if **last == stamps[..] => Arc::clone(last),
                    _ => {
                        let shared: Arc<[Stamp]> = stamps.into();
                        last_take = Some(Arc::clone(&shared));
                        shared
                    }
                }
            });
            let slot = self.attribution.free.pop().unwrap_or_else(|| {
                self.attribution.released.push(None);
                self.attribution.released.len() - 1
            });
            self.attribution.index.insert(slot, &spans);
            self.attribution.next += 1;
            let id = self.attribution.next;
            self.attribution.released[slot] = Some(ReleasedHold { id, epoch, spans, take, givers: Arc::clone(&givers), completes: Arc::clone(&completes), label });
            self.attribution.live += 1;
            slots.push((slot, id));
        }
        // Retiring changes no verdict (the module note), so it runs once the live entries have doubled, over all of
        // them: amortized over the releases.
        if self.attribution.live >= 64.max(2 * self.attribution.swept) {
            let keep = slots.iter().map(|&(slot, _)| slot).collect::<Vec<_>>();
            self.retire_released(&keep);
            self.attribution.swept = self.attribution.live;
        }
        slots
    }

    pub(super) fn released_join(&mut self, slots: &[ReleasedRef], givers: &[Arc<Snapshot>]) {
        // Parts that shared their givers share the joined ones.
        let mut joined: Vec<(Arc<Vec<(Participant, u32)>>, Arc<Vec<(Participant, u32)>>)> = Vec::new();
        for &(slot, id) in slots {
            if let Some(entry) = self.attribution.released[slot].as_mut().filter(|entry| entry.id == id) {
                if let Some((_, to)) = joined.iter().find(|(from, _)| Arc::ptr_eq(from, &entry.givers)) {
                    entry.givers = Arc::clone(to);
                    continue;
                }
                let mut all = (*entry.givers).clone();
                all.extend(givers.iter().map(|g| (g.me, g.clock.own)));
                all.sort_unstable();
                all.dedup_by_key(|g| g.0);
                let to = Arc::new(all);
                joined.push((std::mem::replace(&mut entry.givers, Arc::clone(&to)), to));
            }
        }
    }

    /// Retires every kept release (other than `keep`) every lane ordered after whose take is ordered after whose give.
    fn retire_released(&mut self, keep: &[usize]) {
        let slots = (0..self.attribution.released.len()).filter(|&slot| self.attribution.released[slot].is_some()).collect::<Vec<_>>();
        let lanes = (0..self.owners.len()).filter(|&i| matches!(self.owners[i], Owner::Lane(..))).map(|i| i as Participant).collect::<Vec<_>>();
        for slot in slots {
            if keep.contains(&slot) {
                continue;
            }
            let Some(entry) = &self.attribution.released[slot] else { continue };
            if lanes.iter().all(|&p| released_before(&self.clocks, entry, p) || !self.after_take(entry.take.as_deref(), p)) {
                let entry = self.attribution.released[slot].take().expect("live entry");
                self.attribution.index.remove(slot, &entry.spans);
                self.attribution.free.push(slot);
                self.attribution.live -= 1;
            }
        }
    }

    /// `p`'s access of `span`, delivered after a hold on it was released, is under that hold (after its take) but
    /// not after its give: C3 fails for that give (it does not follow the access either).
    pub(super) fn released_conflict(&self, p: Participant, span: &Span, what: &str, who: &dyn Fn() -> String) -> Result<(), Fault> {
        if self.attribution.live == 0 {
            return Ok(());
        }
        // A released hold `p` took itself, and a later take of the bytes by `p` whose shares are of a later ledger
        // epoch: an exclusive use of the bytes came between, so the earlier share was returned before it (C4), and
        // the access is under the later take. Shares of one epoch can be held at once (two takes, or a take's
        // repeated entries): the access is under both.
        let own = |stamps: Option<&[Stamp]>| stamps.is_some_and(|stamps| stamps.iter().any(|t| t.p == p));
        let retaken = |entry: &ReleasedHold| {
            own(entry.take.as_deref())
                && self.holds.overlapping(span).into_iter().map(|slot| self.holds.get(slot)).any(|h| {
                    entry.epoch > 0
                        && h.epoch > entry.epoch
                        && h.spans.overlaps(span)
                        && own(h.take.as_deref().or(h.root.as_deref()))
                })
        };
        for slot in self.attribution.index.overlapping(span) {
            let Some(entry) = &self.attribution.released[slot] else { continue };
            if entry.spans.overlaps(span) && self.after_take(entry.take.as_deref(), p) && !released_before(&self.clocks, entry, p) && !retaken(entry) {
                let mut names = entry.givers.iter().map(|&(g, _)| self.name(g)).collect::<Vec<_>>();
                names.dedup();
                return Err(Fault::Error(format!(
                    "the give of {} in {} does not happen after the {what} of {span} by {}, which is ordered after its take and not after the give (givers: {})",
                    entry.label,
                    self.label,
                    who(),
                    names.join(", ")
                )));
            }
        }
        Ok(())
    }
}
