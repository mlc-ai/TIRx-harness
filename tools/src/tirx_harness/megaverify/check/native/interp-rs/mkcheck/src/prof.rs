//! Exclusive time per cost term (the cost model, docs/development/porting.md §3.6 of the MegaVerify_examples
//! repository), so the terms add up to the checker's time.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, TryLockError};
use std::time::Instant;

#[derive(Clone, Copy)]
pub(super) enum Term {
    Fragments,
    Pieces,
    IntraAccess,
    IntraAsync,
    IntraSync,
    IntraTake,
    IntraGive,
    IntraEnter,
    Launcher,
    Ledger,
    Residual,
    Occurrence,
    Counter,
    Generation,
    Pipeline,
}

const TERMS: usize = 15;

static NS: [AtomicU64; TERMS] = [const { AtomicU64::new(0) }; TERMS];
static WAIT_NS: [AtomicU64; TERMS] = [const { AtomicU64::new(0) }; TERMS];
static CALLS: [AtomicU64; TERMS] = [const { AtomicU64::new(0) }; TERMS];

thread_local! {
    static OPEN: RefCell<Vec<(usize, Instant, u64)>> = const { RefCell::new(Vec::new()) };
    static PENDING: RefCell<Pending> = RefCell::new(Pending::default());
}

const FLUSH_CALLS: u64 = 256;

#[derive(Default)]
struct Pending {
    ns: [u64; TERMS],
    calls: [u64; TERMS],
    count: u64,
}

impl Pending {
    fn flush(&mut self) {
        for term in 0..TERMS {
            if self.calls[term] != 0 {
                NS[term].fetch_add(std::mem::take(&mut self.ns[term]), Ordering::Relaxed);
                CALLS[term].fetch_add(std::mem::take(&mut self.calls[term]), Ordering::Relaxed);
            }
        }
        self.count = 0;
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        self.flush();
    }
}

pub(super) struct Scope;

pub(super) fn scope(term: Term) -> Scope {
    OPEN.with(|open| open.borrow_mut().push((term as usize, Instant::now(), 0)));
    Scope
}

impl Drop for Scope {
    fn drop(&mut self) {
        OPEN.with(|open| {
            let mut open = open.borrow_mut();
            let Some((term, start, enclosed)) = open.pop() else { return };
            let total = start.elapsed().as_nanos() as u64;
            if total > 1_000_000_000 && super::tile_stats() {
                eprintln!("LONGCALL term {term} total_ms {} own_ms {}", total / 1_000_000, total.saturating_sub(enclosed) / 1_000_000);
            }
            PENDING.with(|pending| {
                let mut pending = pending.borrow_mut();
                pending.ns[term] += total.saturating_sub(enclosed);
                pending.calls[term] += 1;
                pending.count += 1;
                if pending.count >= FLUSH_CALLS {
                    pending.flush();
                }
            });
            if let Some(parent) = open.last_mut() {
                parent.2 += total;
            }
        });
    }
}

pub(super) fn reset() {
    PENDING.with(|pending| *pending.borrow_mut() = Pending::default());
    let lock_waits = [
        &INSTANCE_LOCK_WAIT_US,
        &GENERATION_LOCK_WAIT_US,
        &UNCLAIMED_LOCK_WAIT_US,
        &GLOBAL_LOCK_WAIT_US,
        &STRIPED_LOCK_WAIT_US,
        &super::intra::TCGEN_EXEMPT,
    ];
    for counter in NS.iter().chain(&CALLS).chain(&WAIT_NS).chain(lock_waits).chain(&super::intra::READ_HELD) {
        counter.store(0, Ordering::Relaxed);
    }
}

/// A lock wait stays in its term's time too.
fn waited(started: Instant) {
    let ns = started.elapsed().as_nanos() as u64;
    OPEN.with(|open| {
        if let Some(&(term, _, _)) = open.borrow().last() {
            WAIT_NS[term].fetch_add(ns, Ordering::Relaxed);
        }
    });
}

pub(super) trait Waited<T: ?Sized> {
    fn waited(&self) -> std::sync::MutexGuard<'_, T>;
}

impl<T: ?Sized> Waited<T> for std::sync::Mutex<T> {
    fn waited(&self) -> std::sync::MutexGuard<'_, T> {
        match self.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let started = Instant::now();
                let guard = self.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                waited(started);
                guard
            }
        }
    }
}

pub(super) static INSTANCE_LOCK_WAIT_US: AtomicU64 = AtomicU64::new(0);
pub(super) static GENERATION_LOCK_WAIT_US: AtomicU64 = AtomicU64::new(0);
pub(super) static UNCLAIMED_LOCK_WAIT_US: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_LOCK_WAIT_US: AtomicU64 = AtomicU64::new(0);
pub(super) static STRIPED_LOCK_WAIT_US: AtomicU64 = AtomicU64::new(0);

pub(super) fn timed<'a, T>(mutex: &'a Mutex<T>, wait: &AtomicU64) -> MutexGuard<'a, T> {
    match mutex.try_lock() {
        Ok(guard) => guard,
        Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
        Err(TryLockError::WouldBlock) => {
            let started = Instant::now();
            let guard = mutex.waited();
            wait.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            guard
        }
    }
}

pub(super) trait WaitedRw<T: ?Sized> {
    fn waited_read(&self) -> std::sync::RwLockReadGuard<'_, T>;
    fn waited_write(&self) -> std::sync::RwLockWriteGuard<'_, T>;
}

impl<T: ?Sized> WaitedRw<T> for std::sync::RwLock<T> {
    fn waited_read(&self) -> std::sync::RwLockReadGuard<'_, T> {
        match self.try_read() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let started = Instant::now();
                let guard = self.read().unwrap_or_else(|poisoned| poisoned.into_inner());
                waited(started);
                guard
            }
        }
    }

    fn waited_write(&self) -> std::sync::RwLockWriteGuard<'_, T> {
        match self.try_write() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let started = Instant::now();
                let guard = self.write().unwrap_or_else(|poisoned| poisoned.into_inner());
                waited(started);
                guard
            }
        }
    }
}

pub(super) fn snapshot() -> Vec<(&'static str, u64)> {
    PENDING.with(|pending| pending.borrow_mut().flush());
    const T: [&str; TERMS] = [
        "t_fragments_ms", "t_pieces_ms", "t_intra_access_ms", "t_intra_async_ms", "t_intra_sync_ms",
        "t_intra_take_ms", "t_intra_give_ms", "t_intra_enter_ms", "t_launcher_ms", "t_ledger_ms", "t_residual_ms",
        "t_occurrence_ms", "t_counter_ms", "t_generation_ms", "t_pipeline_ms",
    ];
    const N: [&str; TERMS] = [
        "n_fragments", "n_pieces", "n_intra_access", "n_intra_async", "n_intra_sync", "n_intra_take",
        "n_intra_give", "n_intra_enter", "n_launcher", "n_ledger", "n_residual", "n_occurrence", "n_counter",
        "n_generation", "n_pipeline",
    ];
    const W: [&str; TERMS] = [
        "w_fragments_ms", "w_pieces_ms", "w_intra_access_ms", "w_intra_async_ms", "w_intra_sync_ms",
        "w_intra_take_ms", "w_intra_give_ms", "w_intra_enter_ms", "w_launcher_ms", "w_ledger_ms", "w_residual_ms",
        "w_occurrence_ms", "w_counter_ms", "w_generation_ms", "w_pipeline_ms",
    ];
    (0..TERMS)
        .flat_map(|i| {
            [
                (T[i], NS[i].load(Ordering::Relaxed) / 1_000_000),
                (N[i], CALLS[i].load(Ordering::Relaxed)),
                (W[i], WAIT_NS[i].load(Ordering::Relaxed) / 1_000_000),
            ]
        })
        .collect()
}
