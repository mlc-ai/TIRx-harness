//! Every protocol `step` is transactional (`Err` leaves state unchanged),
//! deterministic and total (never panics). A blocking command returns
//! `Blocked` and the scheduler retries it (no wakers), so retrying must be
//! idempotent. A blocked `step` commits exactly one thing: the mbarrier
//! `armed` flag of a blocked `WaitParity`, which makes the phase count as
//! observed when it completes (strict consumption). [`SyncTable::step_all`]
//! discards all staged state when any command blocks, `armed` included, so
//! lane-varying waits must be issued as one `step` per (barrier, phase)
//! group, not as a batch.
//!
//! Lane aggregation, address resolution, multicast expansion and collective
//! rendezvous (setmaxnreg warpgroups, cta_group::2 pairs) happen *before*
//! `step`, in the handlers.

pub mod async_group;
pub mod cluster;
pub mod completion;
pub mod mbarrier;
pub mod named;
pub mod query;
pub mod setmaxnreg;
pub mod tcgen;

pub use completion::{AsyncId, AsyncKind, AsyncOp, Completion, Payload, ResourceId};

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::fmt;

/// A warp index local to the resource's scope (CTA or cluster).
pub type Warp = u32;
pub type LaneMask = u32;
pub const FULL_MASK: LaneMask = u32::MAX;

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Step<O> {
    Done(O),
    /// Retry after this resource changes.
    Blocked(ResourceId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SyncCmd {
    Mbarrier(mbarrier::Cmd),
    Named(named::Cmd),
    Cluster(cluster::Cmd),
    AsyncGroup(async_group::Cmd),
    Tcgen(tcgen::Cmd),
    TcgenWork(tcgen::WorkCmd),
    /// Kernel-wide `.cta_group` check. `SyncTable` adds it before every
    /// `Tcgen` lifecycle command; handlers must add it to the same
    /// `step_all` batch before mma / cp / shift / commit, whose `WorkCmd`
    /// carries no group.
    TcgenGroup(u8),
    RegPool(setmaxnreg::Cmd),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Outcome {
    Mbarrier(mbarrier::Outcome),
    Named(named::Outcome),
    Cluster(cluster::Outcome),
    AsyncGroup(async_group::Outcome),
    Tcgen(tcgen::Outcome),
    TcgenWork(tcgen::WorkOutcome),
    RegPool(setmaxnreg::Outcome),
}

impl Outcome {
    pub fn is_blocked(&self) -> bool {
        matches!(
            self,
            Outcome::Mbarrier(mbarrier::Outcome::Blocked)
                | Outcome::Named(named::Outcome::Blocked)
                | Outcome::Cluster(cluster::Outcome::Blocked)
                | Outcome::AsyncGroup(async_group::Outcome::Blocked)
                | Outcome::Tcgen(tcgen::Outcome::Blocked)
                | Outcome::RegPool(setmaxnreg::Outcome::Blocked)
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SyncError {
    Mbarrier(mbarrier::Error),
    Named(named::Error),
    Cluster(cluster::Error),
    AsyncGroup(async_group::Error),
    Tcgen(tcgen::Error),
    RegPool(setmaxnreg::Error),
    WrongResource { resource: ResourceId },
}

impl fmt::Display for SyncError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SyncError::Mbarrier(e) => write!(f, "{e}"),
            SyncError::Named(e) => write!(f, "{e}"),
            other => write!(f, "{other:?}"),
        }
    }
}

impl std::error::Error for SyncError {}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Resource {
    Mbarrier(mbarrier::State),
    Named(named::State),
    Cluster(cluster::State),
    AsyncGroup(async_group::State),
    Tcgen(tcgen::State),
    TcgenWork(tcgen::WorkState),
    TcgenKernel(tcgen::KernelState),
    RegPool(setmaxnreg::State),
}

impl SyncError {
    pub fn finding_kind(&self) -> crate::report::FindingKind {
        match self {
            SyncError::Mbarrier(e) => mbarrier::finding_kind(e),
            SyncError::Named(e) => named::finding_kind(e),
            SyncError::Cluster(e) => cluster::finding_kind(e),
            SyncError::AsyncGroup(e) => async_group::finding_kind(e),
            SyncError::Tcgen(e) => tcgen::finding_kind(e),
            SyncError::RegPool(e) => setmaxnreg::finding_kind(e),
            SyncError::WrongResource { .. } => crate::report::FindingKind::RuntimeError,
        }
    }

    pub fn is_infrastructure(&self) -> bool {
        self.finding_kind() == crate::report::FindingKind::RuntimeError
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct ResourceInit {
    pub cluster_warps: u32,
    pub warps_per_cta: u32,
}

/// The Fx multiply-rotate hash: resource lookups are on the per-instruction
/// hot path, where SipHash was ~5% of a GEMM's engine time. Nothing depends
/// on hash iteration order: exit checks sort their output.
#[derive(Clone, Copy, Debug, Default)]
pub struct FxHasher(u64);

impl FxHasher {
    #[inline]
    fn add(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut b = [0u8; 8];
            b[..c.len()].copy_from_slice(c);
            self.add(u64::from_le_bytes(b));
        }
    }
    #[inline]
    fn write_u8(&mut self, x: u8) {
        self.add(x as u64);
    }
    #[inline]
    fn write_u16(&mut self, x: u16) {
        self.add(x as u64);
    }
    #[inline]
    fn write_u32(&mut self, x: u32) {
        self.add(x as u64);
    }
    #[inline]
    fn write_u64(&mut self, x: u64) {
        self.add(x);
    }
    #[inline]
    fn write_usize(&mut self, x: usize) {
        self.add(x as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

pub type FxBuild = BuildHasherDefault<FxHasher>;

#[derive(Clone, Debug, Default)]
pub struct SyncTable {
    pub init: ResourceInit,
    pub resources: HashMap<ResourceId, Resource, FxBuild>,
    completions: VecDeque<(u64, Completion)>,
    next_seq: u64,
    by_resource: HashMap<ResourceId, std::collections::BTreeSet<u64>, FxBuild>,
    /// Insert and remove only through `push_async_op` / `remove_async_op`,
    /// which keep `ops_by_cta` in step.
    pub async_ops: std::collections::BTreeMap<AsyncId, Box<AsyncOp>>,
    pub ops_by_cta: HashMap<crate::observe::CtaId, std::collections::BTreeSet<AsyncId>, FxBuild>,
    next_async: u64,
    /// `apply_completions` rechecks only completions on these resources,
    /// which is sound because [`SyncTable::enabled`] reads a completion's own
    /// resource only.
    pub dirty: HashSet<ResourceId, FxBuild>,
}

impl SyncTable {
    pub fn new(init: ResourceInit) -> SyncTable {
        SyncTable { init, ..SyncTable::default() }
    }

    pub fn get(&self, id: ResourceId) -> Option<&Resource> {
        self.resources.get(&id)
    }

    pub fn queue_completion(&mut self, c: Completion) {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.completions.push_back((seq, c));
        self.by_resource.entry(c.resource()).or_default().insert(seq);
        self.dirty.insert(c.resource());
    }

    pub fn queue_completions(&mut self, cs: impl IntoIterator<Item = Completion>) {
        for c in cs {
            self.queue_completion(c);
        }
    }

    pub fn queued_on(&self, res: ResourceId) -> impl Iterator<Item = u64> + '_ {
        self.by_resource.get(&res).into_iter().flatten().copied()
    }

    pub fn queued(&self, seq: u64) -> Option<Completion> {
        let i = self.completions.binary_search_by_key(&seq, |&(s, _)| s).ok()?;
        Some(self.completions[i].1)
    }

    pub fn unqueue(&mut self, seq: u64) -> Option<Completion> {
        let i = self.completions.binary_search_by_key(&seq, |&(s, _)| s).ok()?;
        let (_, c) = self.completions.remove(i)?;
        if let std::collections::hash_map::Entry::Occupied(mut seqs) = self.by_resource.entry(c.resource()) {
            seqs.get_mut().remove(&seq);
            if seqs.get().is_empty() {
                seqs.remove();
            }
        }
        Some(c)
    }

    pub fn push_async_op(&mut self, op: AsyncOp) {
        self.ops_by_cta.entry(op.source.cta).or_default().insert(op.id);
        self.async_ops.insert(op.id, Box::new(op));
    }

    pub fn remove_async_op(&mut self, id: AsyncId) -> Option<AsyncOp> {
        let op = *self.async_ops.remove(&id)?;
        if let std::collections::hash_map::Entry::Occupied(mut ids) = self.ops_by_cta.entry(op.source.cta) {
            ids.get_mut().remove(&id);
            if ids.get().is_empty() {
                ids.remove();
            }
        }
        Some(op)
    }

    pub fn next_async_id(&mut self) -> AsyncId {
        let id = AsyncId(self.next_async);
        self.next_async += 1;
        id
    }

    pub fn fresh(&self, id: ResourceId) -> Option<Resource> {
        Some(match id {
            ResourceId::Mbarrier { .. } => Resource::Mbarrier(mbarrier::State::default()),
            ResourceId::Named { .. } => Resource::Named(named::State::default()),
            ResourceId::Cluster { .. } => Resource::Cluster(cluster::State::new(self.init.cluster_warps)),
            ResourceId::AsyncGroup { domain, .. } => Resource::AsyncGroup(async_group::State::new(domain)),
            ResourceId::TcgenLifecycle { .. } => Resource::Tcgen(tcgen::State::default()),
            ResourceId::TcgenWork { .. } => Resource::TcgenWork(tcgen::WorkState::default()),
            ResourceId::TcgenKernel => Resource::TcgenKernel(tcgen::KernelState::default()),
            ResourceId::RegPool { .. } => Resource::RegPool(setmaxnreg::State::new(self.init.warps_per_cta)),
            ResourceId::Word { .. } | ResourceId::Grid | ResourceId::WarpSync { .. } => return None,
        })
    }

    fn apply(res: &mut Resource, id: ResourceId, cmd: SyncCmd) -> Result<Outcome, SyncError> {
        match (res, cmd) {
            (Resource::Mbarrier(s), SyncCmd::Mbarrier(c)) => {
                mbarrier::step(s, c).map(Outcome::Mbarrier).map_err(SyncError::Mbarrier)
            }
            (Resource::Named(s), SyncCmd::Named(c)) => named::step(s, c).map(Outcome::Named).map_err(SyncError::Named),
            (Resource::Cluster(s), SyncCmd::Cluster(c)) => {
                cluster::step(s, c).map(Outcome::Cluster).map_err(SyncError::Cluster)
            }
            (Resource::AsyncGroup(s), SyncCmd::AsyncGroup(c)) => {
                async_group::step(s, c).map(Outcome::AsyncGroup).map_err(SyncError::AsyncGroup)
            }
            (Resource::Tcgen(s), SyncCmd::Tcgen(c)) => tcgen::step(s, c).map(Outcome::Tcgen).map_err(SyncError::Tcgen),
            (Resource::TcgenWork(s), SyncCmd::TcgenWork(c)) => {
                Ok(Outcome::TcgenWork(tcgen::work_step(s, c)))
            }
            (Resource::TcgenKernel(k), SyncCmd::TcgenGroup(g)) => tcgen::use_cta_group(k, g)
                .map(|()| Outcome::Tcgen(tcgen::Outcome::Done))
                .map_err(SyncError::Tcgen),
            (Resource::RegPool(s), SyncCmd::RegPool(c)) => {
                setmaxnreg::step(s, c).map(Outcome::RegPool).map_err(SyncError::RegPool)
            }
            _ => Err(SyncError::WrongResource { resource: id }),
        }
    }

    pub fn step(&mut self, id: ResourceId, cmd: SyncCmd) -> Result<Step<Outcome>, SyncError> {
        self.dirty.insert(id);
        if let SyncCmd::Tcgen(_) = cmd {
            return Ok(match self.step_all(&[(id, cmd)])? {
                Step::Done(mut outs) => Step::Done(outs.pop().expect("one command, one outcome")),
                Step::Blocked(b) => Step::Blocked(b),
            });
        }
        let out = match self.resources.get_mut(&id) {
            Some(res) => Self::apply(res, id, cmd)?,
            None => {
                let mut res = self.fresh(id).ok_or(SyncError::WrongResource { resource: id })?;
                let out = Self::apply(&mut res, id, cmd)?;
                if !out.is_blocked() {
                    self.resources.insert(id, res);
                }
                out
            }
        };
        Ok(if out.is_blocked() { Step::Blocked(id) } else { Step::Done(out) })
    }

    pub fn step_all(&mut self, cmds: &[(ResourceId, SyncCmd)]) -> Result<Step<Vec<Outcome>>, SyncError> {
        self.dirty.extend(cmds.iter().map(|&(id, _)| id));
        self.dirty.insert(ResourceId::TcgenKernel);
        // No undo log for one self-transactional command. Not for tcgen05
        // lifecycle commands (two resources) or `WaitParity` (a blocked
        // `step` keeps `armed`, which `step_all` must discard).
        if let [(id, cmd)] = cmds {
            if !matches!(cmd, SyncCmd::Tcgen(_) | SyncCmd::Mbarrier(mbarrier::Cmd::WaitParity { .. })) {
                return Ok(match self.step(*id, *cmd)? {
                    Step::Done(out) => Step::Done(vec![out]),
                    Step::Blocked(b) => Step::Blocked(b),
                });
            }
        }
        let mut undo: Vec<(ResourceId, Option<Resource>)> = Vec::with_capacity(cmds.len() + 1);
        let mut outs = Vec::with_capacity(cmds.len());
        let mut blocked = None;
        let mut result = Ok(());
        for &(id, cmd) in cmds {
            if let SyncCmd::Tcgen(c) = cmd {
                let group = SyncCmd::TcgenGroup(tcgen_cmd_group(c));
                if let Err(e) = self.apply_logged(&mut undo, ResourceId::TcgenKernel, group) {
                    result = Err(e);
                    break;
                }
            }
            match self.apply_logged(&mut undo, id, cmd) {
                Ok(out) if out.is_blocked() => {
                    blocked = Some(id);
                    break;
                }
                Ok(out) => outs.push(out),
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
        }
        if result.is_err() || blocked.is_some() {
            for (id, prior) in undo.into_iter().rev() {
                match prior {
                    Some(r) => {
                        self.resources.insert(id, r);
                    }
                    None => {
                        self.resources.remove(&id);
                    }
                }
            }
        }
        result?;
        Ok(match blocked {
            Some(b) => Step::Blocked(b),
            None => Step::Done(outs),
        })
    }

    fn apply_logged(&mut self, undo: &mut Vec<(ResourceId, Option<Resource>)>, id: ResourceId, cmd: SyncCmd) -> Result<Outcome, SyncError> {
        if let Some(r) = self.resources.get_mut(&id) {
            undo.push((id, Some(r.clone())));
            return Self::apply(r, id, cmd);
        }
        let mut r = self.fresh(id).ok_or(SyncError::WrongResource { resource: id })?;
        undo.push((id, None));
        let out = Self::apply(&mut r, id, cmd)?;
        self.resources.insert(id, r);
        Ok(out)
    }

    /// A completion that can never become applicable (stale generation,
    /// already completed phase, unknown resource) counts as enabled, so
    /// applying it reports the protocol error at landing instead of leaving
    /// it queued until the exit check.
    pub fn enabled(&self, c: &Completion) -> bool {
        let res = self.resources.get(&c.resource());
        match (*c, res) {
            (Completion::MbarTx { gen, .. } | Completion::MbarArrive { gen, .. }, Some(Resource::Mbarrier(s))) => {
                // `Issue` bound `gen` to the then `s.gen + s.complete`.
                !s.live || gen <= s.gen + u64::from(s.complete)
            }
            (Completion::GroupMilestone { ordinal, milestone, .. }, Some(Resource::AsyncGroup(s))) => {
                async_group::milestone_enabled(s, ordinal, milestone)
            }
            (Completion::SetmaxGrant { wg, .. }, Some(Resource::RegPool(s))) => {
                s.pending.get(wg as usize).copied().flatten().is_some_and(|p| p.required <= s.available)
            }
            // FIFO milestones and grants wait for their resource.
            (Completion::GroupMilestone { .. } | Completion::SetmaxGrant { .. }, None) => false,
            _ => true,
        }
    }

    pub fn apply_completion(&mut self, c: Completion) -> Result<Step<Outcome>, SyncError> {
        self.dirty.insert(c.resource());
        let cmd = match c {
            Completion::MbarTx { gen, bytes, .. } => SyncCmd::Mbarrier(mbarrier::Cmd::CompleteTx { gen, bytes }),
            Completion::MbarArrive { gen, count, .. } => {
                SyncCmd::Mbarrier(mbarrier::Cmd::DeferredArrive { gen, count })
            }
            Completion::GroupMilestone { ordinal, milestone, .. } => {
                SyncCmd::AsyncGroup(async_group::Cmd::Complete { ordinal, milestone })
            }
            Completion::SetmaxGrant { wg, .. } => SyncCmd::RegPool(setmaxnreg::Cmd::Grant { wg }),
        };
        self.step(c.resource(), cmd)
    }

    /// Call after the completion queues drained.
    pub fn quiescent(&self) -> Vec<(ResourceId, SyncError)> {
        let mut out: Vec<(ResourceId, SyncError)> = Vec::new();
        for (id, r) in &self.resources {
            let e = match r {
                Resource::Mbarrier(s) => mbarrier::quiescent(s).map_err(SyncError::Mbarrier),
                Resource::Named(s) => named::quiescent(s).map_err(SyncError::Named),
                Resource::Cluster(s) => cluster::quiescent(s).map_err(SyncError::Cluster),
                Resource::AsyncGroup(s) => async_group::quiescent(s).map_err(SyncError::AsyncGroup),
                Resource::Tcgen(s) => tcgen::quiescent(s).map_err(SyncError::Tcgen),
                Resource::TcgenWork(_) | Resource::TcgenKernel(_) => Ok(()),
                Resource::RegPool(s) => setmaxnreg::quiescent(s).map_err(SyncError::RegPool),
            };
            if let Err(e) = e {
                out.push((*id, e));
            }
        }
        out.sort_by_cached_key(|(id, _)| format!("{id:?}"));
        out
    }

    /// Call only when no warp, completion or landing in the launch can make
    /// progress and the async queues are drained.
    pub fn stuck(&self, blocked: &[ResourceId]) -> Vec<(ResourceId, SyncError)> {
        let mut out = Vec::new();
        for id in blocked {
            if let Some(Resource::Mbarrier(s)) = self.resources.get(id) {
                if let Some(e) = mbarrier::stuck(s) {
                    out.push((*id, SyncError::Mbarrier(e)));
                }
            }
        }
        out.sort_by_cached_key(|(id, _)| format!("{id:?}"));
        out.dedup_by(|a, b| a.0 == b.0);
        out
    }
}

/// `left` is every partition's [`SyncTable::quiescent`], sorted by resource.
pub fn exit_error(left: &[(ResourceId, SyncError)]) -> Option<(SyncError, String)> {
    // `quiescent` errs in no other protocol.
    let source = |e: &SyncError| match e {
        SyncError::Mbarrier(_) => (0, "physical-mbarrier"),
        SyncError::AsyncGroup(_) => (1, "async_groups"),
        SyncError::RegPool(_) => (2, "setmaxnreg"),
        SyncError::Named(_) => (3, "named-barrier"),
        _ => (4, "tcgen05-lifecycle"),
    };
    let first = left.iter().min_by_key(|(_, e)| source(e).0)?;
    let (rank, name) = source(&first.1);
    if let SyncError::Tcgen(tcgen::Error::LiveAllocationsAtExit { .. }) = first.1 {
        return Some((first.1.clone(), format!("kernel exited with live TMEM allocations ({:?})", first.0)));
    }
    let same: Vec<_> = left.iter().filter(|(_, e)| source(e).0 == rank).collect();
    let mut details: Vec<String> = same.iter().take(8).map(|(id, e)| exit_detail(id, e)).collect();
    if same.len() > 8 {
        details.push(format!("and {} more", same.len() - 8));
    }
    Some((first.1.clone(), format!("completion source {name} is not quiescent at kernel exit: {}", details.join("; "))))
}

fn exit_detail(id: &ResourceId, e: &SyncError) -> String {
    match (id, e) {
        (ResourceId::AsyncGroup { warp, lane, domain }, SyncError::AsyncGroup(e)) => {
            let domain = match domain {
                async_group::Domain::CpAsync => "cp.async",
                async_group::Domain::Bulk => "cp.async.bulk",
            };
            let state = match e {
                async_group::Error::UncommittedAtExit { open } => format!("has {open} uncommitted issue(s)"),
                async_group::Error::PendingAtExit { groups, issues } => {
                    format!("has {groups} execution batch(es) / {issues} issue(s) pending full completion")
                }
                other => format!("{other:?}"),
            };
            format!("warp {} lane {lane} {domain} {state}", warp.0)
        }
        (ResourceId::Mbarrier { cta, alloc, offset }, e) => format!("mbarrier[allocation#{}+{offset}]@cta[{}]: {e}", alloc.0, cta.0),
        (ResourceId::Named { cta, id }, e) => format!("named_barrier[{id}]@cta[{}]: {e}", cta.0),
        (id, e) => format!("{id:?}: {e}"),
    }
}

fn tcgen_cmd_group(c: tcgen::Cmd) -> u8 {
    match c {
        tcgen::Cmd::Alloc { who, .. } | tcgen::Cmd::Dealloc { who, .. } | tcgen::Cmd::Relinquish { who } => who.group(),
    }
}
