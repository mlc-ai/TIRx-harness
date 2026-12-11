//! An observer only reads events; it cannot change what the program
//! computes. [`Access`] (hot, borrowed, built on the stack by memory
//! handlers) and [`SyncEvent`] (cold, owned) are never unified.
//!
//! # Delivery order
//!
//! One total order per run; forked children ([`Observer::fork`]) each
//! receive their partition's part of it.
//!
//! * Per actor, program order. Every *warp instruction* gets a fresh
//!   `epoch` (strictly increasing per warp); its sibling lanes share it and
//!   are simultaneous.
//! * `SyncKind::AsyncIssue{op}` precedes every access by `Actor::Async{op,..}`,
//!   which precede `AsyncComplete{op, milestone: Write}`.
//! * A `Protocol` event is delivered after the transition committed, or
//!   with `ProtocolStatus::Failed` when the step errored. Blocked attempts
//!   are *not* delivered and take no `seq`; a warp still blocked at launch
//!   end gets one final event with `ProtocolStatus::BlockedAtExit`.
//! * Declared-word history: index 0 = value before the launch (or at
//!   declaration); index i >= 1 = the i-th delivered (write `Access`, lane)
//!   pair with `declared_word` overlapping the word, in delivery order with
//!   lanes ascending inside one `Access`; the value is the byte-merged
//!   post-image of that lane's write. Engine and checker number the same
//!   stream, per word.

use crate::arena::{AllocId, Arena, ByteSpan, Space};
use crate::program::{LaunchShape, MarkerId, PermId, Program, Proxy, Scope, Sem};
use crate::site::SiteId;
use crate::sync::completion::{AsyncId, ResourceId};
use crate::sync::{SyncCmd, SyncError};
use crate::value::LaneMask;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Launch-global warp index: `cta * warps_per_cta + warp_in_cta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct WarpId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CtaId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Side {
    Read,
    Write,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Actor {
    Warp { warp: WarpId, epoch: u64 },
    Async { op: AsyncId, side: Side },
    Host,
}

impl fmt::Display for Actor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Actor::Warp { warp, epoch } => write!(f, "warp{}#{epoch}", warp.0),
            Actor::Async { op, side } => write!(f, "async{}.{side:?}", op.0),
            Actor::Host => f.write_str("host"),
        }
    }
}

/// Launch-global delivery index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AccessSeq(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AccessKind {
    Read,
    Write,
    Rmw,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Window {
    Global,
    SharedCta,
    SharedCluster,
}

impl Window {
    pub fn of_space(space: Space) -> Option<Window> {
        match space {
            Space::Global => Some(Window::Global),
            Space::Shared => Some(Window::SharedCta),
            _ => None,
        }
    }
}

/// For async actors `lane` is the ISSUING lane of that per-thread async op
/// (async groups and copies are per thread, PTX ISA §9.7.10.28);
/// [`ALL_LANES`] is permitted only for warp-collective accesses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LaneSpan {
    pub lane: u8,
    pub span: ByteSpan,
}

pub const ALL_LANES: u8 = u8::MAX;

#[derive(Clone, Copy, Debug)]
pub struct Access<'a> {
    pub seq: AccessSeq,
    pub actor: Actor,
    pub site: SiteId,
    pub alloc: AllocId,
    pub space: Space,
    pub kind: AccessKind,
    /// `Sc` = fence.sc + op, `Volatile`/`Mmio` = relaxed.sys.
    pub sem: Sem,
    /// Meaningful when `atomic || sem != Weak`.
    pub scope: Scope,
    pub atomic: bool,
    /// `atom` (true) can form an acquire pattern, `red` (false) never can
    /// (PTX ISA §8.8). Ignored for plain loads and stores.
    pub returns_value: bool,
    pub proxy: Proxy,
    pub window: Option<Window>,
    /// Allocation-relative, sorted by (lane, start); lanes are the active
    /// lanes that touched memory.
    pub spans: &'a [LaneSpan],
    /// False unless the observer `wants_word_history`.
    pub declared_word: bool,
    /// Index into `SiteInfo::buffers`: 0 for loads/stores/atomics; for
    /// copies the destination is 0 and the source 1; MMA TMEM reads carry
    /// their pointer-operand index: d, then the optional a_tmem, lut or
    /// sp_meta, sfa and sfb. Values >= 240 are reserved for operands without
    /// a logical buffer (`sched::MMA_SHARED_A`, `MMA_SHARED_B`).
    pub operand: u8,
}

impl<'a> Access<'a> {
    pub fn writes(&self) -> bool {
        matches!(self.kind, AccessKind::Write | AccessKind::Rmw)
    }
    pub fn per_lane(&self) -> impl Iterator<Item = (u8, ByteSpan)> + 'a {
        self.spans.iter().map(|s| (s.lane, s.span))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LoopFrame {
    pub site: SiteId,
    pub iteration: u64,
}

/// Explicit counts: consumers never derive them from masks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Counts {
    pub arrivals: Option<u64>,
    pub tx_bytes: Option<u64>,
    pub expected_threads: Option<u64>,
    pub contributed_threads: Option<u64>,
    /// Cluster barrier: participant warps per generation.
    pub participants: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProtocolCmd {
    pub res: ResourceId,
    pub cmd: SyncCmd,
    pub counts: Counts,
    /// Failed polls are never logged.
    pub observed_parity: Option<u8>,
    pub outcome: Option<crate::sync::Outcome>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LaneVerdict {
    pub lanes: LaneMask,
    pub accepted: Vec<u64>,
    /// Index of the history entry whose value these lanes observed.
    pub observed: u32,
    /// The writers of the accepted entries, in history order.
    pub accepted_writers: Vec<WordWriter>,
    pub observed_writer: WordWriter,
}

/// Who left an entry of a declared word's history.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WordWriter {
    /// The value before the launch, or at the declaration.
    Init,
    /// `lane`'s store in instruction `epoch` of `warp`, the one its `WordWrite` reports.
    Store { warp: WarpId, epoch: u64, lane: u8 },
    /// A write no `WordWrite` reports: an asynchronous landing, a fill, a discard, a tcgen05.st.
    Other,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Collective {
    /// Launch-unique.
    pub id: u64,
    pub participants: Vec<WarpId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AsyncTarget {
    pub res: ResourceId,
    pub gen: u64,
    pub bytes: u64,
    pub arrivals: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProtocolStatus {
    Committed,
    Failed(SyncError),
    BlockedAtExit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AsyncClass {
    Copy,
    TcgenPipelined,
    TcgenLd,
    TcgenSt,
    TcgenCommit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PublishTarget {
    Phase { obj: ResourceId, phase: u64 },
    Warp { warp: WarpId, lanes: LaneMask },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FenceEvent {
    AcqRel(Scope),
    /// `fence.sc` and `membar`.
    Sc(Scope),
    /// `None` = all windows.
    ProxyAsync(Option<Window>),
    TcgenBefore,
    TcgenAfter,
    MbarrierInit,
    ProxyAlias,
    TensormapRelease { scope: Scope },
    TensormapAcquire { scope: Scope, alloc: AllocId, span: ByteSpan },
    ReleaseSharedCta,
}

/// A tcgen05 operation as the pipeline pairings name it (PTX ISA 9.7.18.6.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TcgenOp {
    Mma,
    /// An MMA's shared-memory A read, completable on its own.
    MmaSharedARead,
    Copy,
    Copy4x256b,
    Load,
    Store,
    Commit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TcgenRole {
    Shared,
    MmaA,
    MmaScale,
    MmaC,
    MmaD,
    MmaAShift,
    CopyWrite,
}

impl TcgenRole {
    pub fn writes(self) -> bool {
        matches!(self, TcgenRole::MmaD | TcgenRole::MmaAShift | TcgenRole::CopyWrite)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TcgenIssue {
    pub op: TcgenOp,
    pub cta_group: u8,
    /// `tcgen05.mma`: (M, N, kind, accumulator: 0 f32, 1 f16, 2 s32) -- the
    /// class two MMAs must share to be pipelined.
    pub class: Option<(u32, u32, u32, u8)>,
    /// tcgen05.ld/st deliver theirs as accesses instead.
    pub operands: Vec<(TcgenRole, Vec<(AllocId, ByteSpan)>)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IssueAccess {
    pub lane: u8,
    pub write: bool,
    pub reduce: bool,
    pub alloc: AllocId,
    pub span: ByteSpan,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SyncKind {
    AllocBegin { alloc: AllocId, space: Space, size: u64, cta: CtaId },
    AllocEnd { alloc: AllocId },
    DeclareWord { alloc: AllocId, span: ByteSpan, value: u64 },
    /// A lane's write of at most 8 bytes into an allocation holding declared
    /// words; precedes the write's `Access`. `previous`: the write it follows
    /// in the word's coherence order (`None` without a history).
    WordWrite { alloc: AllocId, span: ByteSpan, value: u64, previous: Option<WordWriter> },
    /// All targets of an atomic multi-resource instruction in one event.
    Protocol {
        cmds: Vec<ProtocolCmd>,
        collective: Option<Collective>,
        issued: Vec<AsyncTarget>,
        status: ProtocolStatus,
    },
    /// `collective: false` is `__syncwarp(mask)`; `true` the rendezvous of a
    /// warp-collective memory instruction (ldmatrix, stmatrix, tcgen05).
    WarpSync { mask: LaneMask, collective: bool },
    /// `release = Some(false)` for `.relaxed`. Named barriers use
    /// `scope: None`; `expected` is their generation's expected thread count.
    Arrive { obj: ResourceId, phase: u64, release: Option<bool>, scope: Option<Scope>, expected: Option<u64> },
    /// Named barriers use `scope: None`.
    Wait { obj: ResourceId, phase: u64, acquire: Option<bool>, scope: Option<Scope> },
    Fence(FenceEvent),
    AsyncIssue {
        op: AsyncId,
        kind: crate::sync::AsyncKind,
        class: AsyncClass,
        proxy: Proxy,
        /// `None`: completes on its mbarrier targets, or is a tcgen05 op.
        group: Option<crate::sync::async_group::Domain>,
        accesses: Vec<IssueAccess>,
        tcgen: Option<TcgenIssue>,
        /// Architected-pipeline predecessors; for TcgenCommit the tracked ops.
        preds: Vec<AsyncId>,
        footprint: Vec<(AllocId, ByteSpan)>,
        targets: Vec<AsyncTarget>,
        /// A `.sync_restrict` `TcgenCommit` tracks only the shared-operand
        /// read ops in `preds`, not the MMAs, so a checker never implies
        /// completion of earlier tcgen05 work from it.
        restricted: bool,
    },
    AsyncComplete { op: AsyncId, milestone: Side, target: PublishTarget },
    PhaseComplete { obj: ResourceId, phase: u64 },
    /// Verdicts are PER LANE GROUP: lanes that accepted different writes get
    /// separate entries, never a lane-wise conjunction. `accepted` bit i =
    /// entry i of the word's history as of this wait.
    WaitVerdicts {
        alloc: AllocId,
        span: ByteSpan,
        scope: Scope,
        verdicts: Vec<LaneVerdict>,
        pred_reads: Vec<(AllocId, ByteSpan)>,
        initial: u64,
        /// `Instr::WaitUntil::comparison` with its per-lane threshold.
        comparison: Option<(u8, LaneValues)>,
    },
    /// Delivered at `Instr::MarkerEnd`.
    Marker(Box<MarkerEvent>),
    GridDependency { wait: bool },
}

/// Inactive lanes are 0.
pub type LaneValues = [i64; 32];

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MarkerEvent {
    pub marker: MarkerId,
    pub values: Vec<LaneValues>,
    pub permissions: Vec<PermissionEvent>,
    /// Where each `LinkDecl::resources` buffer starts: (allocation, byte offset).
    pub resources: Vec<Option<(AllocId, u64)>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PermissionEvent {
    pub perm: PermId,
    pub lanes: LaneMask,
    pub shape: Vec<LaneValues>,
    /// `(lower, extent)` per axis.
    pub ranges: Vec<(LaneValues, LaneValues)>,
    pub ctas: Option<(LaneValues, LaneValues)>,
    /// Lanes missing from every group name no bytes the engine can resolve.
    pub spans: Vec<(LaneMask, Vec<(AllocId, ByteSpan)>)>,
    pub view: Vec<(LaneMask, AllocId, ByteSpan)>,
    pub name: Option<String>,
    /// The declaration is wrong as evaluated (a checker error).
    pub error: Option<String>,
    /// Memory no binding covers: the region cannot be checked (incomplete).
    pub unresolved: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SyncEvent {
    pub kernel: u32,
    pub actor: Actor,
    /// Per-warp sequence number of `Protocol` events; for other kinds, the
    /// warp's next protocol seq (not incremented).
    pub seq: u32,
    pub site: SiteId,
    /// Outermost first.
    pub frames: Vec<LoopFrame>,
    pub lanes: LaneMask,
    pub kind: SyncKind,
}

impl SyncEvent {
    pub fn host(kernel: u32, kind: SyncKind) -> SyncEvent {
        SyncEvent { kernel, actor: Actor::Host, seq: 0, site: SiteId::NONE, frames: Vec::new(), lanes: LaneMask::NONE, kind }
    }

    pub fn async_write(kernel: u32, op: AsyncId, site: SiteId, kind: SyncKind) -> SyncEvent {
        SyncEvent {
            kernel,
            actor: Actor::Async { op, side: Side::Write },
            seq: 0,
            site,
            frames: Vec::new(),
            lanes: LaneMask::NONE,
            kind,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WarpEnd {
    Exited,
    Trapped,
    Error,
    Deadlocked,
    Budget,
}

#[derive(Clone, Copy)]
pub struct LaunchInfo<'a> {
    pub program: &'a Program,
    pub kernel_index: u32,
    pub shape: LaunchShape,
    pub arena: &'a Arena,
}

/// Object safe: the engine holds `&mut dyn Observer`.
pub trait Observer {
    /// False = handlers skip building events entirely.
    fn enabled(&self) -> bool {
        true
    }
    /// True = engine keeps declared-word histories, sets
    /// `Access::declared_word` and emits `WaitVerdicts`.
    fn wants_word_history(&self) -> bool {
        false
    }
    fn begin_launch(&mut self, _info: &LaunchInfo<'_>) {}
    fn end_launch(&mut self, _info: &LaunchInfo<'_>) {}
    fn continue_after_launch(&mut self) -> bool {
        true
    }
    fn access(&mut self, _a: &Access<'_>) {}
    fn sync(&mut self, _e: &SyncEvent) {}
    fn warp_done(&mut self, _warp: WarpId, _end: WarpEnd) {}
    /// CTA `cta` starts its turn in scheduler round `round`.
    fn round_boundary(&mut self, _cta: CtaId, _round: u64) {}
    /// A child observer for one scheduling partition's replayed events of
    /// the current parallel phase, or `None` (default) for serial replay
    /// into `self`. The scheduler calls `fork` serially in replay order once
    /// `Access::seq` is assigned and verdicts are renumbered, feeds each
    /// child its partition's events (possibly on another thread), then, in
    /// replay order, calls `join` or replays an unforked partition into
    /// `self`. The merged result must not depend on the worker count or on
    /// which thread ran which child.
    fn fork(&mut self, _part: &PartitionInfo<'_>) -> Option<Box<dyn ForkedObserver>> {
        None
    }
    fn join(&mut self, _part: &PartitionInfo<'_>, _child: Box<dyn ForkedObserver>) {}
    /// End of one replay batch of round `round`: the parallel phase, the
    /// serial phase, or the drain. Every child has joined.
    fn phase_end(&mut self, _round: u64) {}
}

pub struct PartitionInfo<'a> {
    /// The partition's first cluster id (`Partition::clusters[0]`): stable
    /// across rounds, unlike its index in the scheduler's partition list.
    pub key: u32,
    pub ctas: &'a [CtaId],
    pub accesses: u64,
}

pub trait ForkedObserver: Observer + Send {
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send>;
    /// Called on the thread that replayed the partition's events of the
    /// phase, after the last of them and before `join`.
    fn replayed(&mut self) {}
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NoopObserver;

impl Observer for NoopObserver {
    fn enabled(&self) -> bool {
        false
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordingObserver {
    pub per_warp: Vec<Vec<SyncEvent>>,
    pub other: Vec<SyncEvent>,
    pub order: Vec<(u32, u32)>,
    pub launches: Vec<(u32, LaunchShape)>,
    /// A warp with no entry, or a `Budget`/`Error`/`Trapped` end, marks a
    /// truncated log (`incomplete`, never deadlock).
    pub warp_ends: Vec<(WarpId, WarpEnd)>,
    /// Fewer ends than `launches` means the recording is truncated.
    pub launches_ended: u32,
}

impl RecordingObserver {
    pub fn new() -> RecordingObserver {
        RecordingObserver::default()
    }
    pub fn total(&self) -> usize {
        self.order.len()
    }
}

impl Observer for RecordingObserver {
    fn begin_launch(&mut self, info: &LaunchInfo<'_>) {
        self.launches.push((info.kernel_index, info.shape));
    }
    fn end_launch(&mut self, _info: &LaunchInfo<'_>) {
        self.launches_ended += 1;
    }
    fn warp_done(&mut self, warp: WarpId, end: WarpEnd) {
        self.warp_ends.push((warp, end));
    }
    fn sync(&mut self, e: &SyncEvent) {
        match e.actor {
            Actor::Warp { warp, .. } => {
                let i = warp.0 as usize;
                if self.per_warp.len() <= i {
                    self.per_warp.resize_with(i + 1, Vec::new);
                }
                self.order.push((warp.0, self.per_warp[i].len() as u32));
                self.per_warp[i].push(e.clone());
            }
            _ => {
                self.order.push((u32::MAX, self.other.len() as u32));
                self.other.push(e.clone());
            }
        }
    }
}

impl<A: Observer, B: Observer> Observer for (A, B) {
    fn enabled(&self) -> bool {
        self.0.enabled() || self.1.enabled()
    }
    fn wants_word_history(&self) -> bool {
        self.0.wants_word_history() || self.1.wants_word_history()
    }
    fn begin_launch(&mut self, i: &LaunchInfo<'_>) {
        self.0.begin_launch(i);
        self.1.begin_launch(i);
    }
    fn end_launch(&mut self, i: &LaunchInfo<'_>) {
        self.0.end_launch(i);
        self.1.end_launch(i);
    }
    fn access(&mut self, a: &Access<'_>) {
        self.0.access(a);
        self.1.access(a);
    }
    fn sync(&mut self, e: &SyncEvent) {
        self.0.sync(e);
        self.1.sync(e);
    }
    fn warp_done(&mut self, w: WarpId, end: WarpEnd) {
        self.0.warp_done(w, end);
        self.1.warp_done(w, end);
    }
    fn round_boundary(&mut self, c: CtaId, r: u64) {
        self.0.round_boundary(c, r);
        self.1.round_boundary(c, r);
    }
    // `fork` stays `None`: a pair replays serially.
    fn phase_end(&mut self, r: u64) {
        self.0.phase_end(r);
        self.1.phase_end(r);
    }
}
