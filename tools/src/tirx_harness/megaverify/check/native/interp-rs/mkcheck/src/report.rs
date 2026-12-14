use super::prof::Waited;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use crate::CheckFailure;

#[derive(Default)]
pub(crate) struct Counters {
    pub(super) instances: AtomicU64,
    pub(super) lane_accesses: AtomicU64,
    pub(super) residual_lane_accesses: AtomicU64,
    pub(super) syncs: AtomicU64,
    pub(super) sync_instance_updates: AtomicU64,
    pub(super) takes: AtomicU64,
    pub(super) gives: AtomicU64,
    pub(super) launcher_root_takes: AtomicU64,
    pub(super) launcher_same_thread_takes: AtomicU64,
    pub(super) launcher_tcgen_owed: AtomicU64,
    pub(super) launcher_read_shares_kept: AtomicU64,
    pub(super) occurrences: AtomicU64,
    pub(super) runs_visited: AtomicU64,
    pub(super) holds_scanned: AtomicU64,
    pub(super) async_fragments: AtomicU64,
    pub(super) async_spans: AtomicU64,
    pub(super) async_spans_tmem: AtomicU64,
    pub(super) async_ops: AtomicU64,
    pub(super) async_runs: AtomicU64,
    pub(super) take_waits: AtomicU64,
    pub(super) piece_markers: AtomicU64,
    pub(super) piece_spans: AtomicU64,
    pub(super) markers: AtomicU64,
    pub(super) census: Mutex<Vec<(&'static str, u64)>>,
}

impl Counters {
    pub(super) fn add(counter: &AtomicU64, value: u64) {
        counter.fetch_add(value, Ordering::Relaxed);
    }

    pub(crate) fn snapshot(&self) -> Vec<(&'static str, u64)> {
        let get = |c: &AtomicU64| c.load(Ordering::Relaxed);
        let mut out = vec![
            ("instances", get(&self.instances)),
            ("lane_accesses", get(&self.lane_accesses)),
            ("residual_lane_accesses", get(&self.residual_lane_accesses)),
            ("syncs", get(&self.syncs)),
            ("sync_instance_updates", get(&self.sync_instance_updates)),
            ("takes", get(&self.takes)),
            ("gives", get(&self.gives)),
            ("launcher_root_takes", get(&self.launcher_root_takes)),
            ("launcher_same_thread_takes", get(&self.launcher_same_thread_takes)),
            ("launcher_tcgen_owed", get(&self.launcher_tcgen_owed)),
            ("launcher_read_shares_kept", get(&self.launcher_read_shares_kept)),
            ("occurrences", get(&self.occurrences)),
            ("runs_visited", get(&self.runs_visited)),
            ("holds_scanned", get(&self.holds_scanned)),
            ("async_fragments", get(&self.async_fragments)),
            ("async_spans", get(&self.async_spans)),
            ("async_spans_tmem", get(&self.async_spans_tmem)),
            ("async_ops", get(&self.async_ops)),
            ("async_runs", get(&self.async_runs)),
            ("take_waits", get(&self.take_waits)),
            ("piece_markers", get(&self.piece_markers)),
            ("piece_spans", get(&self.piece_spans)),
            ("markers", get(&self.markers)),
            ("instance_lock_wait_us", super::prof::INSTANCE_LOCK_WAIT_US.load(Ordering::Relaxed)),
            ("generation_lock_wait_us", super::prof::GENERATION_LOCK_WAIT_US.load(Ordering::Relaxed)),
            ("unclaimed_lock_wait_us", super::prof::UNCLAIMED_LOCK_WAIT_US.load(Ordering::Relaxed)),
            ("tcgen_exempt", super::intra::TCGEN_EXEMPT.load(Ordering::Relaxed)),
            ("read_held_hit", super::intra::READ_HELD[0].load(Ordering::Relaxed)),
            ("read_held_miss_residual", super::intra::READ_HELD[1].load(Ordering::Relaxed)),
            ("read_held_miss_tmem", super::intra::READ_HELD[2].load(Ordering::Relaxed)),
            ("read_held_miss_unsettled", super::intra::READ_HELD[3].load(Ordering::Relaxed)),
            ("read_held_miss_seeded_bytes", super::intra::READ_HELD[4].load(Ordering::Relaxed)),
            ("read_held_miss_no_hold", super::intra::READ_HELD[5].load(Ordering::Relaxed)),
            ("read_held_miss_kind", super::intra::READ_HELD[6].load(Ordering::Relaxed)),
            ("read_held_miss_seeded_hold", super::intra::READ_HELD[7].load(Ordering::Relaxed)),
            ("read_held_miss_giving", super::intra::READ_HELD[8].load(Ordering::Relaxed)),
            ("read_held_miss_cover", super::intra::READ_HELD[9].load(Ordering::Relaxed)),
            ("read_held_miss_partial", super::intra::READ_HELD[10].load(Ordering::Relaxed)),
            ("global_lock_wait_us", super::prof::GLOBAL_LOCK_WAIT_US.load(Ordering::Relaxed)),
            ("striped_lock_wait_us", super::prof::STRIPED_LOCK_WAIT_US.load(Ordering::Relaxed)),
        ];
        out.extend(self.census.waited().iter().copied());
        out.extend(super::prof::snapshot());
        out
    }
}

#[derive(Default)]
struct Lists {
    errors: Vec<String>,
    incomplete: Vec<String>,
    warnings: Vec<String>,
    raised: BTreeSet<String>,
}

#[derive(Default)]
pub(crate) struct Diagnostics {
    lists: Mutex<Lists>,
    pub(crate) counters: Counters,
}

pub(crate) struct StateReport {
    pub(crate) errors: Vec<String>,
    pub(crate) incomplete: Vec<String>,
    pub(crate) warnings: Vec<String>,
}

impl Diagnostics {
    fn lists(&self) -> std::sync::MutexGuard<'_, Lists> {
        self.lists.waited()
    }

    pub(super) fn error(&self, message: impl Into<String>) -> CheckFailure {
        let message = message.into();
        let mut lists = self.lists();
        if !lists.errors.contains(&message) {
            lists.errors.push(message.clone());
        }
        lists.raised.insert(message.clone());
        CheckFailure::message(message)
    }

    pub(super) fn incomplete(&self, message: impl Into<String>) -> CheckFailure {
        let message = message.into();
        let mut lists = self.lists();
        if !lists.incomplete.contains(&message) {
            lists.incomplete.push(message.clone());
        }
        lists.raised.insert(message.clone());
        CheckFailure::incomplete(message)
    }

    pub(super) fn late_error(&self, message: impl Into<String>) {
        let message = message.into();
        let mut lists = self.lists();
        if !lists.errors.contains(&message) {
            lists.errors.push(message);
        }
    }

    pub(super) fn late_incomplete(&self, message: impl Into<String>) {
        let message = message.into();
        let mut lists = self.lists();
        if !lists.incomplete.contains(&message) {
            lists.incomplete.push(message);
        }
    }

    pub(super) fn warning(&self, message: impl Into<String>) {
        let message = message.into();
        let mut lists = self.lists();
        if !lists.warnings.contains(&message) {
            lists.warnings.push(message);
        }
    }

    pub(super) fn finish(&self, execution: Option<&CheckFailure>) -> StateReport {
        let mut lists = self.lists();
        if let Some(error) = execution {
            let text = error.to_string();
            let ours = lists.raised.iter().any(|raised| text.contains(raised.as_str()));
            if !ours {
                if error.is_incomplete() {
                    lists.incomplete.push(text);
                } else {
                    lists.errors.push(text);
                }
            }
        }
        StateReport {
            errors: lists.errors.clone(),
            incomplete: lists.incomplete.clone(),
            warnings: lists.warnings.clone(),
        }
    }
}
