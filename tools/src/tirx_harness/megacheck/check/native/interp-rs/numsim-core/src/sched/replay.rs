use super::{partition, pool, Scheduler};
use crate::observe::{CtaId, Observer, SyncEvent};

impl Scheduler<'_> {
    pub(super) fn defer_replay(&mut self, order: &[usize], parallel: bool) {
        debug_assert!(self.deferred.is_none());
        let mut seq = self.next_seq;
        let mut items = Vec::with_capacity(order.len());
        for &k in order {
            let p = &mut self.partitions[k];
            let start = seq;
            seq += p.events.access_count();
            let key = p.clusters.first().copied().unwrap_or(0);
            let ctas = p.ctas.iter().map(|c| c.ctx.id).collect();
            items.push((p.events.take(), key, ctas, start));
        }
        self.next_seq = seq;
        self.deferred = Some(Deferred { round: self.round, items, parallel: parallel && order.len() > 1, later: Vec::new() });
    }

    pub(super) fn flush_deferred(&mut self, observer: &mut dyn Observer, pool: Option<&pool::Pool>) {
        let Some(d) = self.deferred.take() else { return };
        let mut r = ForkedReplay::fork(d, observer, pool);
        if let Some(pool) = pool.filter(|_| r.forked()) {
            r.run_with(pool, 0, &|_| {});
        }
        self.finish_deferred(r, observer);
    }

    pub(super) fn finish_deferred(&mut self, r: ForkedReplay, observer: &mut dyn Observer) {
        use crate::observe::PartitionInfo;
        let ForkedReplay { d, children, .. } = r;
        for ((mut events, key, ctas, start), child) in d.items.into_iter().zip(children) {
            match child {
                Some(child) => observer.join(&PartitionInfo { key, ctas: &ctas, accesses: events.access_count() }, child),
                None => {
                    let mut s = start;
                    events.replay(observer, &mut s);
                }
            }
        }
        observer.phase_end(d.round);
        for later in d.later {
            match later {
                Later::Events(mut events) => events.replay(observer, &mut self.next_seq),
                Later::Sync(e) => observer.sync(&e),
                Later::PhaseEnd(round) => observer.phase_end(round),
            }
        }
    }
}

/// Held back so that the next round's partitions run on the pool while its
/// children replay. Whatever the observer would receive meanwhile must wait
/// in `later`, so the stream is the one an immediate replay delivers.
pub(super) struct Deferred {
    round: u64,
    items: Vec<(partition::EventBuffer, u32, Vec<CtaId>, u64)>,
    parallel: bool,
    pub(super) later: Vec<Later>,
}

pub(super) enum Later {
    Events(partition::EventBuffer),
    Sync(SyncEvent),
    PhaseEnd(u64),
}

pub(super) struct ForkedReplay {
    d: Deferred,
    children: Vec<Option<Box<dyn crate::observe::ForkedObserver>>>,
}

impl ForkedReplay {
    pub(super) fn fork(d: Deferred, observer: &mut dyn Observer, pool: Option<&pool::Pool>) -> Self {
        use crate::observe::PartitionInfo;
        let children = d
            .items
            .iter()
            .map(|(events, key, ctas, _)| {
                if d.parallel && pool.is_some() {
                    observer.fork(&PartitionInfo { key: *key, ctas, accesses: events.access_count() })
                } else {
                    None
                }
            })
            .collect();
        Self { d, children }
    }

    pub(super) fn forked(&self) -> bool {
        self.children.iter().any(Option::is_some)
    }

    pub(super) fn run_with(&mut self, pool: &pool::Pool, extra_n: usize, extra: &(dyn Fn(usize) + Sync)) {
        use crate::observe::ForkedObserver;
        type Item<'a> = (&'a mut partition::EventBuffer, &'a mut Box<dyn ForkedObserver>, u64, Option<Box<dyn std::any::Any + Send>>);
        let items: Vec<std::cell::UnsafeCell<Item<'_>>> = self
            .d
            .items
            .iter_mut()
            .zip(self.children.iter_mut())
            .filter_map(|((events, _, _, start), child)| child.as_mut().map(|c| std::cell::UnsafeCell::new((events, c, *start, None))))
            .collect();
        let shared = pool::Disjoint(&items);
        let k = items.len();
        let run = |i: usize| {
            if i >= k {
                return extra(i - k);
            }
            // SAFETY: `par_for` hands every index to exactly one thread
            // (`Disjoint`).
            let (ev, child, start, panic) = unsafe { shared.item(i) };
            let mut s = *start;
            let replay = || {
                ev.replay(child.as_mut(), &mut s);
                child.replayed();
            };
            if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(replay)) {
                *panic = Some(payload);
            }
        };
        if k + extra_n > 1 {
            pool.par_for(k + extra_n, &run);
        } else {
            (0..k + extra_n).for_each(run);
        }
        for it in items {
            if let Some(payload) = it.into_inner().3 {
                std::panic::resume_unwind(payload);
            }
        }
    }
}
