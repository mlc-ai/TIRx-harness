//! A Task instance receives its threads' synchronization from the cluster's
//! log when it is next used (`intra::replay`, E1), inside it or not; the
//! Residual, whose threads are every thread, directly once awake.

use super::prof::{timed, Waited, INSTANCE_LOCK_WAIT_US};
use super::fasthash::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::{LaunchTopology, MkMarkerEffect, OperationContext, WarpMask, WARP_SIZE};

use super::intra::{Instance, SyncLog, SyncOp};

pub(super) type InstanceRef = Arc<Mutex<Instance>>;

fn lock_registry(shard: &Mutex<HashMap<InstanceKey, Entry>>) -> MutexGuard<'_, HashMap<InstanceKey, Entry>> {
    shard.waited()
}

pub(super) fn lock(instance: &InstanceRef) -> MutexGuard<'_, Instance> {
    let mut guard = timed(instance, &INSTANCE_LOCK_WAIT_US);
    guard.catch_up();
    guard
}

/// Launch end: warnings and appends only, no order.
pub(super) fn lock_final(instance: &InstanceRef) -> MutexGuard<'_, Instance> {
    timed(instance, &INSTANCE_LOCK_WAIT_US)
}

/// An asynchronous completion: it updates the actor's state and joins generations' accumulators (a max), reading no
/// lane's order, so the log is applied later, where an order is read (`intra::replay`).
pub(super) fn lock_completion(instance: &InstanceRef) -> MutexGuard<'_, Instance> {
    timed(instance, &INSTANCE_LOCK_WAIT_US)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct InstanceKey {
    base_cta: usize,
    cluster: bool,
    name: Arc<str>,
    items: Box<[i64]>,
}

#[derive(Clone)]
pub(super) struct Entry {
    pub(super) id: u64,
    pub(super) instance: InstanceRef,
    name: Arc<str>,
    pub(super) label: Arc<str>,
    awake: Arc<AtomicBool>,
}

struct WarpLanes {
    current: Vec<Option<Entry>>,
    registered: WarpMask,
}

pub(super) struct Router {
    topology: LaunchTopology,
    warps: Vec<Mutex<WarpLanes>>,
    registry: Vec<Mutex<HashMap<InstanceKey, Entry>>>,
    residual: Vec<Entry>,
    logs: Vec<Arc<SyncLog>>,
    next_id: AtomicU64,
    pub(super) tm: Arc<super::intra::TmThreads>,
    pub(super) fences: Arc<super::intra::ThreadFences>,
    /// Per warp, each lane's latest arrival on a handoff (its program position): an instance keeps a lane's exit only
    /// while an arrival may follow it (`Instance::exit`). A leaf lock.
    arrivals: Vec<Mutex<[u64; crate::WARP_SIZE]>>,
}

pub(super) struct Group {
    pub(super) entry: Entry,
    pub(super) mask: WarpMask,
}

impl Router {
    pub(super) fn new(topology: LaunchTopology) -> Self {
        let tm = Arc::new(super::intra::TmThreads::new(topology.warp_count() * WARP_SIZE));
        let fences = Arc::new(super::intra::ThreadFences::new(topology.warp_count()));
        Self {
            topology,
            warps: (0..topology.warp_count())
                .map(|_| {
                    Mutex::new(WarpLanes {
                        current: vec![None; WARP_SIZE],
                        registered: WarpMask::NONE,
                    })
                })
                .collect(),
            registry: (0..topology.cta_count().max(1)).map(|_| Mutex::new(HashMap::default())).collect(),
            residual: (0..topology.clusters())
                .map(|cluster| Entry {
                    id: u64::MAX - cluster as u64,
                    instance: Arc::new(Mutex::new(Instance::new(
                        format!("Residual of cluster {cluster}").into(),
                        true,
                        Arc::clone(&tm),
                        Arc::clone(&fences),
                    ))),
                    name: "Residual".into(),
                    label: format!("Residual of cluster {cluster}").into(),
                    awake: Arc::default(),
                })
                .collect(),
            logs: (0..topology.clusters().max(1))
                .map(|cluster| {
                    let warps = topology.ctas_per_cluster() * topology.warps_per_cta();
                    Arc::new(SyncLog::new(cluster * warps..(cluster + 1) * warps))
                })
                .collect(),
            next_id: AtomicU64::new(1),
            tm,
            fences,
            arrivals: (0..topology.warp_count()).map(|_| Mutex::new([0; crate::WARP_SIZE])).collect(),
        }
    }

    /// The lanes of `mask` arrive on a handoff at program position `seq` of their warp.
    pub(super) fn note_arrival(&self, warp: usize, mask: WarpMask, seq: u64) {
        let mut latest = lock_leaf(&self.arrivals[warp]);
        for lane in mask {
            latest[lane] = latest[lane].max(seq);
        }
    }

    fn log(&self, warp: usize) -> &Arc<SyncLog> {
        &self.logs[self.topology.cluster_id_for_warp(warp).unwrap_or(0)]
    }

    /// Log `op` of `mask`'s lanes for the Task instances (`intra::replay`); the Residual, once awake, applies it now.
    pub(super) fn sync(&self, warp: usize, mask: WarpMask, op: SyncOp) {
        drop(self.warp(warp));
        self.log(warp).push(warp, mask, op.clone());
        let residual = self.residual(warp);
        if residual.awake.load(Ordering::Acquire) {
            lock(&residual.instance).apply_now(warp, mask, &op);
        }
    }

    /// (entries logged, entries applied by instances).
    pub(super) fn log_counts(&self) -> (u64, u64) {
        self.logs.iter().fold((0, 0), |(l, r), log| {
            (l + log.logged.load(Ordering::Relaxed), r + log.replayed.load(Ordering::Relaxed))
        })
    }

    fn warp_touch(&self, warp: usize, mask: WarpMask) -> MutexGuard<'_, WarpLanes> {
        let mut lanes = self.warps[warp].waited();
        let fresh = mask.and_not(lanes.registered);
        if !fresh.is_empty() {
            lock(&self.residual(warp).instance).register(warp, fresh);
            lanes.registered = lanes.registered.or(fresh);
        }
        lanes
    }

    fn warp(&self, warp: usize) -> MutexGuard<'_, WarpLanes> {
        self.warp_touch(warp, WarpMask::ALL)
    }

    /// The warp's lanes are participants of its cluster's Residual.
    pub(super) fn register(&self, warp: usize) {
        drop(self.warp(warp));
    }

    pub(super) fn residual(&self, warp: usize) -> &Entry {
        &self.residual[self.topology.cluster_id_for_warp(warp).unwrap_or(0)]
    }

    pub(super) fn wake_residual(&self, warp: usize) -> &Entry {
        let entry = self.residual(warp);
        entry.awake.store(true, Ordering::Release);
        entry
    }

    pub(super) fn enter(&self, operation: &OperationContext, marker: &MkMarkerEffect) -> Result<u64, String> {
        let warp = operation.id().global_warp_id();
        let name = Arc::clone(marker.name().ok_or("Task marker has no name")?);
        let cluster = marker.task_cluster();
        let cta = warp / self.topology.warps_per_cta();
        let base_cta = if cluster { cta - cta % self.topology.ctas_per_cluster() } else { cta };
        let mut groups = HashMap::<Box<[i64]>, WarpMask>::default();
        for lane in operation.active_mask() {
            let items = marker.values().iter().map(|value| value[lane]).collect::<Box<[i64]>>();
            let mask = groups.entry(items).or_insert(WarpMask::NONE);
            *mask = mask.or(WarpMask(1 << lane));
        }
        let mut created = 0;
        let mut lanes = self.warp(warp);
        for (items, mask) in groups {
            for lane in mask {
                if let Some(inside) = &lanes.current[lane] {
                    return Err(format!(
                        "warp {warp} lane {lane} enters Task {name:?} while inside Task {:?}",
                        inside.name
                    ));
                }
            }
            let label: Arc<str> = format!(
                "Task {name:?} item {:?} of {} {base_cta}",
                items,
                if cluster { "cluster at CTA" } else { "CTA" }
            )
            .into();
            let key = InstanceKey { base_cta, cluster, name: Arc::clone(&name), items };
            let entry = {
                let mut registry = self.registry[base_cta]
                    .waited();
                registry
                    .entry(key)
                    .or_insert_with(|| {
                        created += 1;
                        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
                        let mut instance = Instance::new(Arc::clone(&label), false, Arc::clone(&self.tm), Arc::clone(&self.fences));
                        instance.attach_log(Arc::clone(self.log(warp)));
                        Entry {
                            id,
                            instance: Arc::new(Mutex::new(instance)),
                            name: Arc::clone(&name),
                            label,
                                    awake: Arc::default(),
                        }
                    })
                    .clone()
            };
            lock(&entry.instance).enter(warp, mask);
            for lane in mask {
                lanes.current[lane] = Some(entry.clone());
            }
        }
        Ok(created)
    }

    pub(super) fn exit(&self, operation: &OperationContext, marker: &MkMarkerEffect) -> Result<Vec<u64>, String> {
        let warp = operation.id().global_warp_id();
        let name = marker.name().ok_or("Task marker has no name")?;
        let mut lanes = self.warp(warp);
        let mut exits = HashMap::<u64, (Entry, WarpMask)>::default();
        for lane in operation.active_mask() {
            let Some(entry) = lanes.current[lane].take() else {
                return Err(format!("warp {warp} lane {lane} exits Task {name:?} without entering it"));
            };
            if entry.name != *name {
                return Err(format!(
                    "warp {warp} lane {lane} exits Task {name:?} while inside Task {:?}",
                    entry.name
                ));
            }
            let slot = exits.entry(entry.id).or_insert((entry, WarpMask::NONE));
            slot.1 = slot.1.or(WarpMask(1 << lane));
        }
        let mut left_warp = Vec::new();
        for (id, (entry, mask)) in exits {
            let arrivals = *lock_leaf(&self.arrivals[warp]);
            lock(&entry.instance).exit(warp, mask, operation.id().sequence(), &arrivals);
            if !lanes.current.iter().any(|current| current.as_ref().is_some_and(|c| c.id == id)) {
                left_warp.push(id);
            }
        }
        Ok(left_warp)
    }

    pub(super) fn is_residual(&self, id: u64) -> bool {
        self.residual.iter().any(|entry| entry.id == id)
    }

    /// Diagnostics only: scans the registry.
    pub(super) fn label_of(&self, id: u64) -> Option<Arc<str>> {
        self.residual.iter().chain(self.registry.iter().flat_map(|shard| lock_registry(shard).values().cloned().collect::<Vec<_>>()).collect::<Vec<_>>().iter())
            .find(|e| e.id == id)
            .map(|e| Arc::clone(&e.label))
    }

    pub(super) fn residual_instances(&self) -> Vec<(u64, InstanceRef)> {
        self.residual.iter().map(|e| (e.id, Arc::clone(&e.instance))).collect()
    }

    pub(super) fn instances(&self) -> Vec<(u64, InstanceRef)> {
        self.registry
            .iter()
            .flat_map(|shard| {
                lock_registry(shard).values().map(|e| (e.id, Arc::clone(&e.instance))).collect::<Vec<_>>()
            })
            .collect()
    }

    pub(super) fn current(&self, warp: usize, mask: WarpMask) -> (Vec<Group>, WarpMask) {
        let lanes = self.warp(warp);
        let mut groups: Vec<Group> = Vec::new();
        let mut residual = WarpMask::NONE;
        for lane in mask {
            match &lanes.current[lane] {
                Some(entry) => match groups.iter_mut().find(|g| g.entry.id == entry.id) {
                    Some(group) => group.mask = group.mask.or(WarpMask(1 << lane)),
                    None => groups.push(Group { entry: entry.clone(), mask: WarpMask(1 << lane) }),
                },
                None => residual = residual.or(WarpMask(1 << lane)),
            }
        }
        (groups, residual)
    }
}

fn lock_leaf<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}
