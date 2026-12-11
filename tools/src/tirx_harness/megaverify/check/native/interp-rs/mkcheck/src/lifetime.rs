//! Tensor Memory lifetime (M-life). A CTA deallocates Tensor Memory only after
//! the deallocating warp observes the completion of every tcgen05 operation on
//! it (PTX 9.7.18.7.1): a lane observes it, executes
//! `tcgen05.fence::before_thread_sync`, and synchronizes with the warp (PTX
//! 9.7.18.6.3). The deallocation is synchronous, so it needs no
//! `after_thread_sync`.
//!
//! Like M-gen this is about a hardware resource, not memory permissions: it
//! uses the synchronization-only clocks of `generation` and records no memory
//! access.
//!
//! A commit tracks every prior operation of its thread, and a
//! `tcgen05.wait::ld/st` every prior load or store of its warp, whatever task
//! issued them (PTX 9.7.18.6.2.1), so an actor's work is numbered across tasks.

use super::fasthash::HashMap;

use super::generation::SyncStamp;
use super::intra::ActorKey;
use crate::{ClusterBarrierId, PhysicalBarrierId};

#[derive(Default)]
struct Actor {
    ctas: Vec<usize>,
    last: u32,
    observed: Vec<(u32, SyncStamp)>,
    /// W-tcgen: (completed prefix, the observing warp's synchronization slot and component after its wait,
    /// `GenerationOrder::position`): a completion observed and not fenced before a synchronization.
    observed_unfenced: Vec<(u32, (usize, u64))>,
    /// W-tcgen: (completed prefix, stamp of a waiter) for unfenced observed work a relaxed cluster barrier carried.
    relayed_unfenced: Vec<(u32, SyncStamp)>,
}

#[derive(Default)]
pub(super) struct Lifetime {
    actors: HashMap<ActorKey, Actor>,
    completed: HashMap<(PhysicalBarrierId, u64), Vec<(ActorKey, u32)>>,
    pending: HashMap<(usize, usize), Vec<(ActorKey, u32)>>,
    /// The tcgen05 fences compose with any execution ordering instruction, a relaxed `barrier.cluster.arrive`
    /// included (PTX 9.7.18.6.3), though such an arrive releases no memory access. The flag: work observed but
    /// not fenced (W-tcgen).
    relayed: HashMap<(ClusterBarrierId, u64), Vec<(ActorKey, u32, bool)>>,
    /// Each deallocation: its CTAs, its warp and its synchronization stamp. Work issued on a CTA's Tensor Memory
    /// must follow every earlier-delivered deallocation of it, as a deallocation must follow the completion of the
    /// work delivered before it: neither may be unordered with the other (`unordered_deallocation`).
    deallocs: Vec<(Vec<usize>, usize, SyncStamp)>,
}

impl Lifetime {
    pub(super) fn issue(&mut self, actor: ActorKey, ctas: impl IntoIterator<Item = usize>) {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        let entry = self.actors.entry(actor).or_default();
        entry.last += 1;
        let last = entry.last;
        entry.observed.retain(|(prefix, _)| *prefix >= last);
        entry.observed_unfenced.retain(|(prefix, _)| *prefix >= last);
        entry.relayed_unfenced.retain(|(prefix, _)| *prefix >= last);
        for cta in ctas {
            if !entry.ctas.contains(&cta) {
                entry.ctas.push(cta);
            }
        }
    }

    pub(super) fn current(&self, actor: ActorKey) -> u32 {
        self.actors.get(&actor).map_or(0, |a| a.last)
    }

    /// `epoch` is the `current` number at the commit.
    pub(super) fn completed(&mut self, barrier: PhysicalBarrierId, generation: u64, actor: ActorKey, epoch: u32) {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        if self.actors.contains_key(&actor) {
            self.completed.entry((barrier, generation)).or_default().push((actor, epoch));
            // A wait observes the current or the previous phase only.
            if let Some(old) = generation.checked_sub(2) {
                self.completed.remove(&(barrier, old));
            }
        }
    }

    /// `position`: the waiting warp's synchronization position after the wait (`GenerationOrder::position`).
    pub(super) fn waited(&mut self, barrier: PhysicalBarrierId, generation: u64, warp: usize, lanes: impl IntoIterator<Item = usize>, position: (usize, u64)) {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        let Some(work) = self.completed.get(&(barrier, generation)).cloned() else { return };
        for (actor, epoch) in &work {
            if let Some(entry) = self.actors.get_mut(actor) {
                entry.observed_unfenced.push((*epoch, position));
            }
        }
        for lane in lanes {
            self.pending.entry((warp, lane)).or_default().extend(work.iter().copied());
        }
    }

    pub(super) fn observed_own(&mut self, warp: usize, lane: usize, actor: ActorKey, position: (usize, u64)) {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        if let Some(entry) = self.actors.get_mut(&actor) {
            let prefix = entry.last;
            // The lanes of one wait share its position: an observation of the same work from the same slot at an
            // earlier position is the weaker requirement and stands for it.
            if !entry.observed_unfenced.last().is_some_and(|&(p, (slot, at))| p == prefix && slot == position.0 && at <= position.1) {
                entry.observed_unfenced.push((prefix, position));
            }
            // Per lane and actor the greatest observed prefix (it covers the smaller ones).
            let pending = self.pending.entry((warp, lane)).or_default();
            match pending.iter_mut().find(|(a, _)| *a == actor) {
                Some((_, seen)) => *seen = (*seen).max(prefix),
                None => pending.push((actor, prefix)),
            }
        }
    }

    pub(super) fn fenced(&mut self, warp: usize, lanes: impl IntoIterator<Item = usize>, stamp: &SyncStamp) {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        for lane in lanes {
            for (actor, epoch) in self.pending.remove(&(warp, lane)).unwrap_or_default() {
                let Some(entry) = self.actors.get_mut(&actor) else { continue };
                if epoch < entry.last
                    || entry.observed.iter().any(|(prefix, seen)| *prefix >= epoch && seen.ordered_before(stamp))
                {
                    continue;
                }
                entry.observed.retain(|(prefix, seen)| !(*prefix <= epoch && stamp.ordered_before(seen)));
                entry.observed.push((epoch, stamp.clone()));
            }
        }
    }

    pub(super) fn relay(
        &mut self,
        barrier: ClusterBarrierId,
        generation: u64,
        after: impl Fn(&SyncStamp) -> bool,
        after_position: impl Fn(usize, u64) -> bool,
    ) {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        let mut work = Vec::new();
        for (key, entry) in &self.actors {
            if let Some((epoch, _)) = entry.observed.iter().filter(|(_, stamp)| after(stamp)).max_by_key(|(e, _)| *e) {
                work.push((*key, *epoch, false));
            } else if let Some((epoch, _)) =
                entry.observed_unfenced.iter().filter(|(_, (slot, position))| after_position(*slot, *position)).max_by_key(|(e, _)| *e)
            {
                // W-tcgen: a completion observed before the arrive with no fence.
                work.push((*key, *epoch, true));
            }
        }
        if !work.is_empty() {
            self.relayed.entry((barrier, generation)).or_default().extend(work);
        }
        if let Some(old) = generation.checked_sub(2) {
            self.relayed.remove(&(barrier, old));
        }
    }

    pub(super) fn relayed(&mut self, barrier: ClusterBarrierId, generation: u64, stamp: &SyncStamp) {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        for (actor, epoch, unfenced) in self.relayed.get(&(barrier, generation)).cloned().unwrap_or_default() {
            let Some(entry) = self.actors.get_mut(&actor) else { continue };
            if unfenced {
                entry.relayed_unfenced.push((epoch, stamp.clone()));
                continue;
            }
            if epoch < entry.last
                || entry.observed.iter().any(|(prefix, seen)| *prefix >= epoch && seen.ordered_before(stamp))
            {
                continue;
            }
            entry.observed.retain(|(prefix, seen)| !(*prefix <= epoch && stamp.ordered_before(seen)));
            entry.observed.push((epoch, stamp.clone()));
        }
    }

    /// Returns the first unobserved actor, and the actors whose observed completion reaches the warp with no
    /// `before_thread_sync` (W-tcgen).
    pub(super) fn check_dealloc(
        &mut self,
        warp: usize,
        lanes: &[usize],
        ctas: &[usize],
        reached: impl Fn(&SyncStamp) -> bool,
        position_reached: impl Fn(usize, u64) -> bool,
    ) -> (Option<ActorKey>, Vec<ActorKey>) {
        let _cost = super::prof::scope(super::prof::Term::Generation);
        let direct = |actor: &ActorKey, last: u32| {
            lanes.iter().all(|lane| {
                self.pending
                    .get(&(warp, *lane))
                    .is_some_and(|work| work.iter().any(|(a, e)| a == actor && *e >= last))
            })
        };
        // Unobserved work; W-tcgen (user, 2026-11-21/23): work whose observed completion reaches the warp with no
        // fence is a warning. Work no lane observed complete (a missing wait) is missing.
        let mut missing = None;
        let mut unfenced = Vec::new();
        for (key, a) in self.actors.iter().filter(|(_, a)| a.last > 0 && a.ctas.iter().any(|c| ctas.contains(c))) {
            if direct(key, a.last) || a.observed.iter().any(|(epoch, stamp)| *epoch >= a.last && reached(stamp)) {
                continue;
            }
            if a.observed_unfenced.iter().any(|(epoch, (slot, position))| *epoch >= a.last && position_reached(*slot, *position))
                || a.relayed_unfenced.iter().any(|(epoch, stamp)| *epoch >= a.last && reached(stamp))
            {
                unfenced.push(*key);
            } else {
                missing = Some(*key);
                break;
            }
        }
        // The work stays: a later deallocation of the CTA must observe it too (LIFE-4), whichever is delivered first.
        (missing, unfenced)
    }

    pub(super) fn deallocated(&mut self, ctas: &[usize], warp: usize, stamp: SyncStamp) {
        self.deallocs.push((ctas.to_vec(), warp, stamp));
    }

    /// The first deallocation of one of `ctas` that `ordered` does not reach: (CTA, deallocating warp).
    pub(super) fn unordered_deallocation(&self, ctas: &[usize], ordered: impl Fn(&SyncStamp) -> bool) -> Option<(usize, usize)> {
        self.deallocs.iter().find_map(|(of, warp, stamp)| {
            let cta = of.iter().find(|c| ctas.contains(c))?;
            (!ordered(stamp)).then_some((*cta, *warp))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::generation::GenerationOrder;
    use super::super::intra::{Family, Stream};

    /// Observations of older work fenced after the last one do not hide it.
    #[test]
    fn stale_observations_keep_the_last() {
        let mut order = GenerationOrder::new(0..2);
        let mut life = Lifetime::default();
        let actor = ActorKey { family: Family::TcgenCommit, warp: 1, lane: 0, stream: Stream::Main };
        let (first, second) = (PhysicalBarrierId::new(0, 0, 0), PhysicalBarrierId::new(0, 8, 0));
        for _ in 1..=5 {
            life.issue(actor, [0]);
        }
        life.completed(first, 0, actor, 5);
        life.waited(first, 0, 1, [0], (0, 0));
        for generation in 0..10 {
            life.completed(second, generation, actor, 2);
            life.waited(second, generation, 1, [0], (0, 0));
        }
        let stamp = order.mark(1).unwrap();
        life.fenced(1, [0], &stamp);
        order.acquire_stamp(0, &order.stamp(1).unwrap()).unwrap();
        assert_eq!(life.check_dealloc(0, &[0], &[0], |s| order.observed_by_any(s, 0..1), |_, _| false).0, None);
    }
}
