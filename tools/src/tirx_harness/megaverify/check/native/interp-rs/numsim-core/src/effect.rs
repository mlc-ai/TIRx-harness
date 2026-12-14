//! Effects: what one execution did, as the checkers read it (tools/docs/megaverify/effect-contract.md).
//!
//! The engine states facts: which generation an arrive or wait applied to, which write a read observed, when an
//! asynchronous operation completed, which bytes were accessed. Checkers derive every order (happens-before,
//! proxy, tcgen05 pipelines, scope) and every verdict from these facts alone.
//!
//! The unit of delivery is a [`Step`]: one warp instruction, one landing of an asynchronous operation, or one host
//! action. Steps are delivered in a linearization of the causal order (contract section 7); a checker's verdict
//! must not depend on which linearization (contract section 8).


use serde::{Deserialize, Serialize};

use crate::arena::{AllocId, ByteSpan, Space};
use crate::observe::{
    AccessKind, AsyncClass, CtaId, FenceEvent, LaneValues, Side, TcgenIssue, WarpEnd, WarpId, Window,
};
use crate::program::{MarkerId, Proxy, Scope, Sem};
use crate::site::SiteId;
use crate::sync::completion::AsyncId;
use crate::sync::SyncError;
use crate::value::LaneMask;

/// Who performed a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Agent {
    Warp(WarpId),
    /// One asynchronous operation (TMA, bulk copy, cp.async, st.async, tcgen05.*).
    Async(AsyncId),
    /// Initialization before the launch and read-back after it.
    Host,
    /// A barrier generation an asynchronous completion closed (`seq` is the generation).
    Barrier(ObjId),
}

/// A step's identity: its agent and the agent's own sequence number. Determined by the execution, not by the
/// delivery order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct StepId {
    pub agent: Agent,
    pub seq: u64,
}

/// One unit of delivery. For a warp, `seq` is the instruction's epoch and `lanes` the lanes that executed it;
/// program order holds between two steps of one warp with intersecting lanes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Step {
    pub id: StepId,
    pub lanes: LaneMask,
    pub site: SiteId,
    pub effects: Vec<Effect>,
}

/// The write a read observed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WriteRef {
    /// The value before the launch, or at the word's declaration.
    Init,
    /// The `lane`'s write of step `step`.
    Write { step: StepId, lane: u8 },
}

/// A synchronization object with generations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ObjId {
    Mbarrier { cta: CtaId, alloc: AllocId, offset: u32 },
    Named { cta: CtaId, id: u8 },
    Cluster { cluster: u32 },
    /// A cooperative launch's `grid.sync`: every warp of the launch arrives (release, GPU scope) before any resumes
    /// (acquire).
    Grid,
}

/// Where an asynchronous operation's completion arrives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CompletionTarget {
    pub obj: ObjId,
    pub gen: u64,
    pub tx: u64,
    pub arrivals: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Effect {
    // ---- memory ----
    Access {
        kind: AccessKind,
        alloc: AllocId,
        space: Space,
        /// (lane, bytes); for an asynchronous operation the lane that issued it.
        spans: Vec<(u8, ByteSpan)>,
        proxy: Proxy,
        sem: Sem,
        /// Meaningful when `atomic` or `sem` is not weak.
        scope: Scope,
        atomic: bool,
        returns_value: bool,
        window: Option<Window>,
        /// The instruction's pointer operand that produced the access.
        operand: u8,
        /// Per lane, the write it overwrote: for read-modify-writes of declared words.
        reads_from: Vec<(u8, WriteRef)>,
        /// Per lane, the bytes of a declared word a write covered and the value it left there.
        written: Vec<(u8, ByteSpan, u64)>,
    },
    /// `wait_until` on a declared word succeeded: per group of lanes, the writes the predicate accepted and the
    /// one the lanes observed.
    WordWait {
        alloc: AllocId,
        span: ByteSpan,
        scope: Scope,
        verdicts: Vec<(LaneMask, Vec<WriteRef>, WriteRef)>,
        initial: u64,
        /// The comparison code and its per-lane threshold.
        comparison: Option<(u8, Box<LaneValues>)>,
    },

    // ---- synchronization objects ----
    /// `mbarrier.init`.
    BarrierInit { obj: ObjId, count: u64 },
    /// `drop`: `mbarrier.arrive_drop`. `expected`: a named barrier generation's thread count.
    Arrive {
        obj: ObjId,
        gen: u64,
        lanes: LaneMask,
        release: Option<bool>,
        scope: Option<Scope>,
        count: u64,
        drop: bool,
        expected: Option<u64>,
    },
    ExpectTx { obj: ObjId, gen: u64, bytes: u64 },
    /// `mbarrier.complete_tx` by a thread.
    CompleteTx { obj: ObjId, gen: u64, bytes: u64 },
    /// `cp.async.mbarrier.arrive`: `lane`'s arrival on generation `gen`, once its earlier cp.async operations
    /// complete (it lands with that generation's `GenClosed` at the latest).
    ArriveOn { obj: ObjId, gen: u64, lane: u8, arrivals: u64 },
    /// `gen: None`: the pre-completed phase right after `mbarrier.init`.
    Wait { obj: ObjId, gen: Option<u64>, lanes: LaneMask, acquire: Option<bool>, scope: Option<Scope> },
    /// Generation `gen` of `obj` completed: every arrive into it and every completion bound to it precede this.
    GenClosed { obj: ObjId, gen: u64 },
    /// `collective`: the rendezvous of a warp-collective instruction (ldmatrix, stmatrix, tcgen05).
    WarpSync { mask: LaneMask, collective: bool },
    /// A rendezvous of several warps (setmaxnreg's warpgroup, a cta_group::2 tcgen05 instruction): every
    /// participant's step with this `id` precedes every participant's next step.
    Rendezvous { id: u64, participants: Vec<WarpId> },
    Fence { fence: FenceEvent, lanes: LaneMask },

    // ---- asynchronous operations ----
    /// On the issuing warp.
    AsyncIssue(Box<AsyncIssue>),
    /// On the operation: one side completed (every access of that side precedes it). `phase`: the completion
    /// target this landing joins (one landing per target).
    AsyncDone { side: Side, phase: Option<(ObjId, u64)> },
    /// `cp.async(.bulk).commit_group` by `lane`: the group `ordinal` holds `ops`, the lane's operations of
    /// `domain` issued since its previous commit.
    GroupCommit { lane: u8, domain: crate::sync::async_group::Domain, ordinal: u64, ops: Vec<AsyncId> },
    /// `cp.async(.bulk).wait_group(.read) pending`; the operations it observed complete follow as
    /// `AsyncObserved`.
    GroupWait { domain: crate::sync::async_group::Domain, pending: u64, read: bool },
    /// `tcgen05.wait::ld` (`store: false`) or `wait::st`; the operations it observed complete follow as
    /// `AsyncObserved`.
    TcgenWait { store: bool },
    /// The `lanes` observed `side` of `op` complete.
    AsyncObserved { op: AsyncId, side: Side, lanes: LaneMask },
    /// `tcgen05.alloc` / `dealloc` / `relinquish_alloc_permit` of the CTA (pair).
    TcgenLifecycle { op: TcgenLifecycle, cta_group: u8 },

    // ---- lifetime and declarations ----
    AllocBegin { alloc: AllocId, space: Space, size: u64, cta: CtaId },
    /// Every step on the allocation precedes this.
    AllocEnd { alloc: AllocId },
    DeclareWord { alloc: AllocId, span: ByteSpan, value: u64 },

    // ---- others ----
    GridDependency { wait: bool },
    /// The agent's last step.
    AgentEnd { end: WarpEnd },
    /// A protocol error the engine found.
    EngineFault(SyncError),

    // ---- MK ----
    TaskEnter { task: MarkerId, item: Vec<LaneValues> },
    TaskExit { task: MarkerId, item: Vec<LaneValues> },
    /// Opens a link operation; its body is the steps of the same lanes up to the matching `LinkOp` (a take) or
    /// `LinkOpEnd` (a give). `handoff`, `at` and `resources` as in its [`LinkOp`].
    LinkOpBegin { marker: MarkerId, handoff: Box<LaneValues>, at: Vec<LaneValues>, resources: Vec<Option<(AllocId, u64)>> },
    LinkOp(Box<LinkOp>),
    LinkOpEnd { marker: MarkerId },
}

impl Effect {
    /// The allocations this effect names (not `AllocBegin`/`AllocEnd` themselves): each must follow the
    /// allocation's `AllocBegin` in this launch and precede its `AllocEnd` (contract section 7).
    pub fn referenced_allocs(&self, out: &mut Vec<AllocId>) {
        match self {
            Effect::Access { alloc, .. } | Effect::WordWait { alloc, .. } | Effect::DeclareWord { alloc, .. } => out.push(*alloc),
            Effect::AsyncIssue(issue) => {
                out.extend(issue.accesses.iter().map(|a| a.alloc));
                out.extend(issue.footprint.iter().map(|&(a, _)| a));
                for e in &issue.delivered {
                    e.referenced_allocs(out);
                }
                for (_, operand) in issue.tcgen.iter().flat_map(|t| &t.operands) {
                    out.extend(operand.iter().map(|&(a, _)| a));
                }
            }
            Effect::LinkOpBegin { resources, .. } => out.extend(resources.iter().flatten().map(|&(a, _)| a)),
            // The mbarrier's storage: its initialization names the allocation.
            Effect::BarrierInit { obj: ObjId::Mbarrier { alloc, .. }, .. } => out.push(*alloc),
            Effect::LinkOp(link) => {
                out.extend(link.resources.iter().flatten().map(|&(a, _)| a));
                for perm in &link.owns {
                    out.extend(perm.bytes.iter().flat_map(|(_, bytes)| bytes.iter().map(|&(a, _)| a)));
                    out.extend(perm.view.iter().map(|&(_, a, _)| a));
                }
            }
            _ => {}
        }
    }

    /// The generation this effect of a step of `agent` contributes to: generation `g - 1` of the object closed
    /// before it is delivered (contract section 7).
    pub fn contribution(&self, agent: Agent) -> Option<(ObjId, u64)> {
        match *self {
            Effect::Arrive { obj, gen, .. }
            | Effect::ExpectTx { obj, gen, .. }
            | Effect::CompleteTx { obj, gen, .. }
            | Effect::ArriveOn { obj, gen, .. } => Some((obj, gen)),
            Effect::AsyncDone { phase, .. } if matches!(agent, Agent::Async(_)) => phase,
            _ => None,
        }
    }

    /// The generation `g` this wait observed, when it is delivered before `GenClosed{obj, g + 1}` (contract
    /// section 7): an mbarrier or cluster barrier, not a named barrier, not the pre-completed phase.
    pub fn waited_generation(&self) -> Option<(ObjId, u64)> {
        match *self {
            Effect::Wait { obj: obj @ (ObjId::Mbarrier { .. } | ObjId::Cluster { .. }), gen: Some(gen), .. } => Some((obj, gen)),
            _ => None,
        }
    }
}

/// An asynchronous operation issued, on the issuing warp.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncIssue {
    pub op: AsyncId,
    pub kind: crate::sync::AsyncKind,
    pub class: AsyncClass,
    pub proxy: Proxy,
    /// The issuing lane; the warp's lanes for tcgen05.ld/st.
    pub lanes: LaneMask,
    /// The async-group queue it joins (`None`: completes on its mbarrier targets, or a tcgen05 op).
    pub group: Option<crate::sync::async_group::Domain>,
    /// The bytes it reads and writes, known at issue.
    pub accesses: Vec<crate::observe::IssueAccess>,
    /// The allocations whose lifetime it spans.
    pub footprint: Vec<(AllocId, ByteSpan)>,
    /// Accesses it made within the issuing instruction (tcgen05.ld/st), as `Effect::Access`.
    pub delivered: Vec<Effect>,
    /// Pipeline predecessors (PTX); for a commit, the operations it tracks.
    pub preds: Vec<AsyncId>,
    pub tcgen: Option<TcgenIssue>,
    pub completes: Vec<CompletionTarget>,
    /// A `.sync_restrict` commit (tracks only the shared-operand reads in `preds`).
    pub restricted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TcgenLifecycle {
    Alloc,
    Dealloc,
    Relinquish,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LinkWhat {
    Take,
    Give,
    Init,
    Collect,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinkOp {
    pub marker: MarkerId,
    pub what: LinkWhat,
    pub handoff: LaneValues,
    /// The link's `at=` position values, as declared.
    pub at: Vec<LaneValues>,
    pub owns: Vec<Permission>,
    /// Where each of the link's declared resources starts: (allocation, byte offset).
    pub resources: Vec<Option<(AllocId, u64)>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PermKind {
    Write,
    Read,
    Add,
    Append,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PermStatus {
    Ok,
    /// The declaration is wrong as evaluated.
    Error(String),
    /// The bytes cannot be named (the region is unchecked).
    Unresolved(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Permission {
    pub perm: crate::program::PermId,
    pub kind: PermKind,
    /// Per group of lanes naming the same bytes.
    pub bytes: Vec<(LaneMask, Vec<(AllocId, ByteSpan)>)>,
    pub view: Vec<(LaneMask, AllocId, ByteSpan)>,
    pub shape: Vec<LaneValues>,
    /// (lower, extent) per axis.
    pub ranges: Vec<(LaneValues, LaneValues)>,
    pub ctas: Option<(LaneValues, LaneValues)>,
    /// A diagnostic name replacing the declared buffer (TensorMap images).
    pub name: Option<String>,
    pub status: PermStatus,
}

/// A checker of effects.
pub trait EffectSink {
    /// Steps of one launch follow, in a linearization of the causal order. `info` is the launch's static part:
    /// the program (its markers, links, tasks, permissions), the launch shape and the allocations.
    fn begin_launch(&mut self, info: &crate::observe::LaunchInfo<'_>);
    /// Whether the sink reads the steps that are only an asynchronous operation's access (a copy's landing
    /// bytes); without it they are not built. Asked at each launch's begin.
    fn reads_async_accesses(&self) -> bool {
        true
    }
    fn step(&mut self, step: &Step);
    /// Every step of the launch was delivered.
    fn end_launch(&mut self, info: &crate::observe::LaunchInfo<'_>);
    /// After a launch that completed: whether the module goes on to its next launch.
    fn continue_after_launch(&mut self) -> bool {
        true
    }
    /// Whether one partition's steps of the current parallel phase go to a sink of their own (else they come to
    /// this sink, in order, after the forked partitions'). Asked before the stream's open step is delivered.
    fn forks(&mut self, _part: &crate::observe::PartitionInfo<'_>) -> bool {
        false
    }
    /// The partition's sink, once the open step was delivered; asked only when `forks` said so.
    fn fork(&mut self, _part: &crate::observe::PartitionInfo<'_>) -> Option<Box<dyn ForkedSink>> {
        None
    }
    /// Take back a sink `fork` returned for the same partition; called in the partitions' order.
    fn join(&mut self, _part: &crate::observe::PartitionInfo<'_>, _child: Box<dyn ForkedSink>) {}
    /// Every partition of a phase was joined or delivered.
    fn phase_end(&mut self, _round: u64) {}
}

/// The sink of one partition's steps; it may run on another thread.
pub trait ForkedSink: Send {
    fn step(&mut self, step: &Step);
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send>;
}
