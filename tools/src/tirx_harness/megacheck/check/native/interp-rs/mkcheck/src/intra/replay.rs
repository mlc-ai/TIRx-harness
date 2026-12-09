//! E1: an instance's order ≤_i comes from the synchronization of its threads, inside it or not (notes §3.1). A
//! thread's synchronization is logged per warp; an instance applies the entries of its participants when it is next
//! used (`catch_up`, from `events::lock`), in delivery order. That is the delivery to every instance a thread ever
//! entered, whoever is inside at the time; delivery respects happens-before, so the log order does too.
//!
//! Entries are logged and applied on their cluster's thread.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::*;

/// The labels of the Tile instances a link operation's lanes were in.
pub(crate) type Origin = Arc<[Arc<str>]>;

#[derive(Clone)]
pub(crate) enum SyncOp {
    /// `bar.sync`-style rendezvous of the lanes of one warp (`sync_now`).
    Rendezvous { acquire: bool },
    /// `origin`: for a link operation's synchronization, the Tile instances its lanes were in; only those apply it.
    Contribute { key: SyncKey, generic: bool, origin: Option<Origin> },
    /// `raw`: an mbarrier wait outside every link operation. It orders the Residual only: a Tile instance takes no
    /// order from it (M-link), so a Task cannot hand memory between its own threads through a raw mbarrier, even
    /// with the wait outside the Task.
    Resume { keys: Arc<[SyncKey]>, generic: bool, raw: bool, origin: Option<Origin> },
    ProxyFence(FenceSpace),
    TcgenBefore,
    TcgenAfter,
    /// The releasing lanes' tensormap counts at the release.
    TmRelease { scope: MemoryScope, counts: Arc<[u32; crate::WARP_SIZE]> },
    TmAcquire { lane: u8, descriptor: Span, scope: MemoryScope, count: u32 },
    /// `tcgen05.wait::ld/st`: the warp's work issued up to `epoch`.
    TcgenWait { actor: ActorKey, epoch: u32 },
}

struct Logged {
    seq: u64,
    mask: WarpMask,
    op: SyncOp,
}

#[derive(Default)]
struct WarpLog {
    entries: VecDeque<Logged>,
}

/// One cluster's log.
pub(crate) struct SyncLog {
    first_warp: usize,
    next: AtomicU64,
    warps: Vec<Mutex<WarpLog>>,
    /// Per warp: the seq of its last entry + 1 (0: none).
    last: Vec<AtomicU64>,
    pub(crate) logged: AtomicU64,
    pub(crate) replayed: AtomicU64,
}

impl SyncLog {
    pub(crate) fn new(warps: std::ops::Range<usize>) -> Self {
        Self {
            first_warp: warps.start,
            next: AtomicU64::new(0),
            warps: warps.clone().map(|_| Mutex::default()).collect(),
            last: warps.map(|_| AtomicU64::new(0)).collect(),
            logged: AtomicU64::new(0),
            replayed: AtomicU64::new(0),
        }
    }

    pub(crate) fn now(&self) -> u64 {
        self.next.load(Ordering::Acquire)
    }

    pub(crate) fn push(&self, warp: usize, mask: WarpMask, op: SyncOp) {
        let slot = warp - self.first_warp;
        let mut log = self.warps[slot].waited();
        let seq = self.next.fetch_add(1, Ordering::AcqRel);
        log.entries.push_back(Logged { seq, mask, op });
        self.last[slot].store(seq + 1, Ordering::Release);
        self.logged.fetch_add(1, Ordering::Relaxed);
    }
}

impl Instance {
    pub(crate) fn attach_log(&mut self, log: Arc<SyncLog>) {
        self.cursor = log.now();
        self.created = self.cursor;
        self.log = Some(log);
    }

    /// Lanes of `mask` entering for the first time acquire what their synchronization since the instance's creation
    /// received from its participants: the generations they waited on (`syncs`, kept for this), the last warp
    /// rendezvous each joined (`prejoin`), and their `fence::after_thread_sync`. Nothing they did reaches another
    /// participant: that would revise orders already used.
    pub(super) fn join_history(&mut self, warp: usize, mask: WarpMask) {
        let Some(log) = self.log.clone() else { return };
        for lane in mask {
            let Some((base, tcgen)) = self.prejoin.remove(&(warp, lane as u8)) else { continue };
            let Some(p) = self.participant(warp, lane) else { continue };
            let clock = &mut self.clocks[p as usize];
            if clock.base.is_empty() {
                clock.base = base;
            } else {
                let mut merged = (*clock.base).clone();
                if merged.len() < base.len() {
                    merged.resize(base.len(), 0);
                }
                for (slot, value) in merged.iter_mut().zip(base.iter()) {
                    *slot = (*slot).max(*value);
                }
                clock.base = Arc::new(merged);
            }
            merge_view(&mut self.states[p as usize].tcgen_pending, &tcgen);
        }
        let slot = warp - log.first_warp;
        if log.last[slot].load(Ordering::Acquire) <= self.created {
            return;
        }
        let mut batch: Vec<(WarpMask, SyncOp)> = Vec::new();
        {
            let entries = log.warps[slot].waited();
            let start = entries.entries.partition_point(|e| e.seq < self.created);
            for e in entries.entries.range(start..) {
                if e.seq >= self.cursor {
                    break;
                }
                let lanes = e.mask.and(mask);
                if !lanes.is_empty()
                    && matches!(e.op, SyncOp::Resume { raw: false, .. } | SyncOp::TcgenAfter)
                    && self.applies(&e.op)
                {
                    batch.push((lanes, e.op.clone()));
                }
            }
        }
        log.replayed.fetch_add(batch.len() as u64, Ordering::Relaxed);
        for (lanes, op) in batch {
            match &op {
                SyncOp::Resume { keys, generic, .. } => self.resume(keys, warp, lanes, *generic),
                _ => self.tcgen_fence_after(warp, lanes),
            }
        }
    }

    /// A rendezvous with lanes that are not participants yet: what each would acquire, should it enter.
    fn note_prejoin(&mut self, warp: usize, mask: WarpMask) {
        let members = self.participants(warp, mask);
        if members.is_empty() || members.len() == mask.count() as usize {
            return;
        }
        let first = &self.clocks[members[0] as usize];
        let snapshot = if members.len() >= 2 {
            Arc::clone(&first.base)
        } else {
            let mut own = (*first.base).clone();
            let p = members[0] as usize;
            if own.len() <= p {
                own.resize(p + 1, 0);
            }
            own[p] = own[p].max(first.own);
            Arc::new(own)
        };
        let mut tcgen = View::new();
        for &p in &members {
            if let Some((_, view)) = self.states[p as usize].tcgen_exports.last() {
                merge_view(&mut tcgen, view);
            }
        }
        for lane in mask {
            if self.participant(warp, lane).is_none() {
                self.prejoin.insert((warp, lane as u8), (Arc::clone(&snapshot), tcgen.clone()));
            }
        }
    }

    /// Apply the logged synchronization of this instance's participants since the last call.
    pub(crate) fn catch_up(&mut self) {
        let Some(log) = &self.log else { return };
        let now = log.now();
        if self.cursor >= now {
            return;
        }
        let log = Arc::clone(log);
        let from = self.cursor;
        self.cursor = now;
        let mut batch: Vec<(u64, usize, WarpMask, SyncOp)> = Vec::new();
        let mut sources = 0;
        for &warp in &self.warps {
            let slot = warp - log.first_warp;
            if log.last[slot].load(Ordering::Acquire) <= from {
                continue;
            }
            sources += 1;
            let entries = log.warps[slot].waited();
            let start = entries.entries.partition_point(|e| e.seq < from);
            for e in entries.entries.range(start..) {
                if e.seq >= now {
                    break;
                }
                batch.push((e.seq, warp, e.mask, e.op.clone()));
            }
        }
        if sources > 1 {
            batch.sort_unstable_by_key(|e| e.0);
        }
        log.replayed.fetch_add(batch.len() as u64, Ordering::Relaxed);
        for (_, warp, mask, op) in batch {
            self.apply(warp, mask, &op);
        }
    }

    fn apply(&mut self, warp: usize, mask: WarpMask, op: &SyncOp) {
        match op {
            SyncOp::Rendezvous { acquire } => {
                self.sync_now(warp, mask, *acquire);
                self.note_prejoin(warp, mask);
            }
            SyncOp::Contribute { .. } | SyncOp::Resume { .. } if !self.applies(op) => {}
            SyncOp::Contribute { key, generic, .. } => self.contribute(*key, warp, mask, *generic),
            SyncOp::Resume { raw: true, .. } if !self.residual => {}
            SyncOp::Resume { keys, generic, .. } => {
                self.resume(keys, warp, mask, *generic);
                // A Task instance keeps its generations for lanes that enter later (`join_history`).
                if self.residual {
                    if let Some(key) = keys.first() {
                        self.retire_syncs(key.object, key.generation);
                    }
                }
            }
            SyncOp::ProxyFence(space) => self.proxy_fence(warp, mask, *space),
            SyncOp::TcgenBefore => self.tcgen_fence_before(warp, mask),
            SyncOp::TcgenAfter => self.tcgen_fence_after(warp, mask),
            SyncOp::TmRelease { scope, counts } => self.tm_release_at(warp, mask, *scope, counts),
            SyncOp::TmAcquire { lane, descriptor, scope, count } => {
                self.tm_acquire_at(warp, *lane as usize, descriptor, *scope, *count)
            }
            SyncOp::TcgenWait { actor, epoch } => {
                if self.participants(warp, mask).is_empty() {
                    return;
                }
                self.async_complete(*actor, Some(*epoch), None);
                self.observe_actor_upto(warp, mask, *actor, true, *epoch);
            }
        }
    }

    /// M-link: a Tile instance takes no order from a raw mbarrier wait, nor from a link operation that ran in another
    /// Tile instance (its threads' side Task cannot order this instance's accesses: the bytes must travel with the
    /// handoff). The Residual applies everything.
    fn applies(&self, op: &SyncOp) -> bool {
        if self.residual {
            return true;
        }
        match op {
            SyncOp::Resume { raw: true, .. } => false,
            SyncOp::Contribute { origin: Some(origin), .. } | SyncOp::Resume { origin: Some(origin), .. } => {
                origin.iter().any(|label| **label == *self.label)
            }
            _ => true,
        }
    }

    /// Apply `op` now (the Residual: no log).
    pub(crate) fn apply_now(&mut self, warp: usize, mask: WarpMask, op: &SyncOp) {
        self.apply(warp, mask, op);
    }
}
