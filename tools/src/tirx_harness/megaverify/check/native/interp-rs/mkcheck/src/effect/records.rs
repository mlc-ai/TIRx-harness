use std::fmt;
use std::sync::Arc;

use numsim_core::program::Proxy;

use super::{
    MemoryOrder, MemoryScope, OperationContext, PhysicalAccessKind, PhysicalAccessSpace, PhysicalByteSpan,
    WarpValue,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryAccessSemantics {
    pub order: MemoryOrder,
    pub scope: Option<MemoryScope>,
    pub proxy: Proxy,
    pub mmio: bool,
}

impl MemoryAccessSemantics {
    pub const fn order(self) -> MemoryOrder {
        self.order
    }

    pub const fn scope(self) -> Option<MemoryScope> {
        self.scope
    }

    pub const fn proxy(self) -> Proxy {
        self.proxy
    }

    pub const fn mmio(self) -> bool {
        self.mmio
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalAccessDescriptor {
    pub kind: PhysicalAccessKind,
    pub space: PhysicalAccessSpace,
    pub semantics: MemoryAccessSemantics,
}

impl PhysicalAccessDescriptor {
    pub const fn kind(self) -> PhysicalAccessKind {
        self.kind
    }

    pub const fn space(self) -> PhysicalAccessSpace {
        self.space
    }

    pub const fn memory_semantics(self) -> MemoryAccessSemantics {
        self.semantics
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LaneProvenance(usize);

impl LaneProvenance {
    pub const fn lane(self) -> usize {
        self.0
    }
}

#[derive(Clone, Debug)]
pub struct LaneFootprint(Spans);

/// `One`, the common case, avoids a heap allocation.
#[derive(Clone, Debug)]
enum Spans {
    One(PhysicalByteSpan),
    Many(Vec<PhysicalByteSpan>),
}

impl LaneFootprint {
    pub fn spans(&self) -> &[PhysicalByteSpan] {
        match &self.0 {
            Spans::One(span) => std::slice::from_ref(span),
            Spans::Many(spans) => spans,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LaneAccess {
    lane: usize,
    footprint: LaneFootprint,
}

impl LaneAccess {
    pub fn new(lane: usize, spans: Vec<PhysicalByteSpan>) -> Self {
        Self { lane, footprint: LaneFootprint(Spans::Many(spans)) }
    }

    pub fn one(lane: usize, span: PhysicalByteSpan) -> Self {
        Self { lane, footprint: LaneFootprint(Spans::One(span)) }
    }

    pub const fn provenance(&self) -> LaneProvenance {
        LaneProvenance(self.lane)
    }

    pub const fn footprint(&self) -> &LaneFootprint {
        &self.footprint
    }
}

#[derive(Clone, Debug)]
pub struct LogicalAccess {
    resource: usize,
    coordinates: Vec<WarpValue<i64>>,
}

impl LogicalAccess {
    pub fn new(resource: usize, coordinates: Vec<WarpValue<i64>>) -> Self {
        Self { resource, coordinates }
    }

    pub const fn resource(&self) -> usize {
        self.resource
    }

    pub fn coordinates(&self) -> &[WarpValue<i64>] {
        &self.coordinates
    }
}

#[derive(Clone, Debug)]
pub struct PhysicalAccessBatch {
    pub operation: OperationContext,
    pub descriptor: PhysicalAccessDescriptor,
    pub lanes: Vec<LaneAccess>,
    pub logical_buffer: Option<Arc<str>>,
    pub logical_access: Option<LogicalAccess>,
    /// Set only for declared synchronization words.
    pub values: [Option<u64>; 32],
}

impl PhysicalAccessBatch {
    pub fn weak(
        operation: OperationContext,
        kind: PhysicalAccessKind,
        space: PhysicalAccessSpace,
        proxy: Proxy,
        lanes: Vec<LaneAccess>,
    ) -> Self {
        Self {
            operation,
            descriptor: PhysicalAccessDescriptor {
                kind,
                space,
                semantics: MemoryAccessSemantics { order: MemoryOrder::Weak, scope: None, proxy, mmio: false },
            },
            lanes,
            logical_buffer: None,
            logical_access: None,
            values: [None; 32],
        }
    }

    pub const fn operation(&self) -> &OperationContext {
        &self.operation
    }

    pub const fn descriptor(&self) -> PhysicalAccessDescriptor {
        self.descriptor
    }

    pub fn lanes(&self) -> &[LaneAccess] {
        &self.lanes
    }

    pub fn logical_buffer(&self) -> Option<&str> {
        self.logical_buffer.as_deref()
    }

    pub const fn logical_access(&self) -> Option<&LogicalAccess> {
        self.logical_access.as_ref()
    }

    pub fn declared_value_for_lane(&self, lane: usize) -> Option<u64> {
        self.values.get(lane).copied().flatten()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PhysicalBarrierId {
    allocation_id: u64,
    byte_offset: usize,
    target_global_cta_id: usize,
}

impl PhysicalBarrierId {
    pub const fn new(allocation_id: u64, byte_offset: usize, target_global_cta_id: usize) -> Self {
        Self { allocation_id, byte_offset, target_global_cta_id }
    }

    pub const fn allocation_id(self) -> u64 {
        self.allocation_id
    }

    pub const fn byte_offset(self) -> usize {
        self.byte_offset
    }

    pub const fn target_global_cta_id(self) -> usize {
        self.target_global_cta_id
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NamedBarrierId {
    global_cta_id: usize,
    barrier_id: u32,
}

impl NamedBarrierId {
    pub const fn new(global_cta_id: usize, barrier_id: u32) -> Self {
        Self { global_cta_id, barrier_id }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClusterBarrierId(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AsyncTokenId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PhysicalCompletionActionId(pub u64);

impl fmt::Display for PhysicalCompletionActionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "completion#{}", self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AsyncGroupDomain {
    CpAsync,
    Bulk,
}

#[derive(Clone, Copy, Debug)]
pub struct DeclaredWordWaitPlan {
    pub span: PhysicalByteSpan,
    pub lane: usize,
    pub semantics: MemoryAccessSemantics,
    /// `(WaitComparison::code, threshold)`.
    pub comparison: Option<(u8, i64)>,
    pub accepted: Option<usize>,
    pub launch_value: Option<u64>,
    pub satisfied_on_entry: bool,
    pub satisfied_by_launch_value: Option<bool>,
}

impl DeclaredWordWaitPlan {
    pub const fn span(&self) -> PhysicalByteSpan {
        self.span
    }
    pub const fn lane(&self) -> usize {
        self.lane
    }
    pub const fn semantics(&self) -> MemoryAccessSemantics {
        self.semantics
    }
    pub const fn comparison(&self) -> Option<(u8, i64)> {
        self.comparison
    }
    pub const fn accepted(&self) -> Option<usize> {
        self.accepted
    }
    pub const fn launch_value(&self) -> Option<u64> {
        self.launch_value
    }
    pub const fn satisfied_on_entry(&self) -> bool {
        self.satisfied_on_entry
    }
    pub const fn satisfied_by_launch_value(&self) -> Option<bool> {
        self.satisfied_by_launch_value
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProxyAsyncFenceScope {
    All,
    Global,
    SharedCta,
    SharedCluster,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorMapObservation {
    Release { scope: MemoryScope },
    Acquire { descriptor: PhysicalByteSpan, lane: usize, scope: MemoryScope },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalCompletionAction {
    pub id: PhysicalCompletionActionId,
    pub barrier: PhysicalBarrierId,
    pub generation: u64,
    pub arrivals: u64,
}

impl PhysicalCompletionAction {
    pub const fn id(&self) -> PhysicalCompletionActionId {
        self.id
    }
    pub const fn barrier_id(&self) -> PhysicalBarrierId {
        self.barrier
    }
    pub const fn generation(&self) -> u64 {
        self.generation
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TcgenWorkKind {
    Load,
    Store,
}

#[derive(Clone, Debug)]
pub struct AsyncIssueEffect {
    pub operation: OperationContext,
    pub token: AsyncTokenId,
    pub reads: Vec<PhysicalAccessBatch>,
    pub writes: Vec<PhysicalAccessBatch>,
}

impl AsyncIssueEffect {
    pub const fn operation(&self) -> &OperationContext {
        &self.operation
    }
    pub const fn token(&self) -> &AsyncTokenId {
        &self.token
    }
    pub fn accesses(&self) -> Vec<PhysicalAccessBatch> {
        self.reads.iter().chain(&self.writes).cloned().collect()
    }
}

#[derive(Clone, Debug)]
pub struct CommittedGroup {
    pub lane: usize,
    pub ordinal: u64,
    pub domain: AsyncGroupDomain,
    pub members: Vec<AsyncTokenId>,
}

#[derive(Clone, Debug)]
pub struct CompletedGroup {
    pub lane: usize,
    pub ordinal: u64,
    pub full: bool,
    pub members: Vec<AsyncTokenId>,
}

#[derive(Clone, Debug)]
pub struct AsyncGroupWait {
    pub domain: AsyncGroupDomain,
    pub read_only: bool,
    pub pending: u64,
    pub lanes: Vec<usize>,
    pub groups: Vec<CompletedGroup>,
}

#[derive(Clone, Debug)]
pub struct TcgenWorkIssue {
    pub operation: OperationContext,
    pub cta_group: u32,
    pub pipeline_operation: super::TcgenOp,
    pub mma_pipeline_class: Option<super::TcgenMmaPipelineClass>,
    pub accesses: Vec<PhysicalAccessBatch>,
    pub operands: Vec<super::TcgenOperand>,
}

impl TcgenWorkIssue {
    pub const fn operation(&self) -> &OperationContext {
        &self.operation
    }
    pub const fn cta_group(&self) -> u32 {
        self.cta_group
    }
    pub const fn pipeline_operation(&self) -> super::TcgenOp {
        self.pipeline_operation
    }
    pub const fn mma_pipeline_class(&self) -> Option<super::TcgenMmaPipelineClass> {
        self.mma_pipeline_class
    }
    pub fn accesses(&self) -> &[PhysicalAccessBatch] {
        &self.accesses
    }
    pub fn operands(&self) -> &[super::TcgenOperand] {
        &self.operands
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MbarrierArrival {
    pub barrier: PhysicalBarrierId,
    pub scope: MemoryScope,
    pub release: bool,
    pub drop: bool,
    pub count: u64,
    pub generation: u64,
    pub completed: bool,
}
