use crate::arena::{AllocId, ByteSpan};
use crate::dtype::Dtype;
use crate::observe::{CtaId, WarpId};
use crate::program::{AtomOp, TcgenMmaArgs};
use crate::site::SiteId;
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AsyncId(pub u64);

/// Remote (cluster-mapped) operations name the *target* CTA's object.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResourceId {
    Mbarrier { cta: CtaId, alloc: AllocId, offset: u32 },
    Named { cta: CtaId, id: u8 },
    Cluster { cluster: u32 },
    AsyncGroup { warp: WarpId, lane: u8, domain: super::async_group::Domain },
    /// PTX 9.4 §9.7.18.5.1 *CTA Pair*: CTAs `2*pair_rank` and
    /// `2*pair_rank + 1` by `%cluster_ctarank`, so a CTA's peer is
    /// `ctarank ^ 1`. `tcgen::Who::One(ctarank & 1)` selects one CTA of it.
    TcgenLifecycle { cluster: u32, pair_rank: u8 },
    TcgenWork { warp: WarpId, lane: u8 },
    /// PTX 9.4 §9.7.18.7.1: every tcgen05 instruction of a kernel uses the
    /// same `.cta_group`.
    TcgenKernel,
    RegPool { cta: CtaId },
    Word { alloc: AllocId, offset: u64 },
    Grid,
    WarpSync { warp: WarpId },
}

impl fmt::Display for ResourceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Completion {
    MbarTx { res: ResourceId, gen: u64, bytes: u64 },
    MbarArrive { res: ResourceId, gen: u64, count: u64 },
    GroupMilestone { res: ResourceId, ordinal: u64, milestone: super::async_group::Milestone },
    SetmaxGrant { res: ResourceId, wg: u32 },
}

impl Completion {
    pub fn resource(&self) -> ResourceId {
        match *self {
            Completion::MbarTx { res, .. }
            | Completion::MbarArrive { res, .. }
            | Completion::GroupMilestone { res, .. }
            | Completion::SetmaxGrant { res, .. } => res,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AsyncKind {
    CpAsync,
    Bulk,
    BulkReduce,
    Tma,
    TmaReduce,
    StAsync,
    TcgenMma,
    TcgenCp,
    TcgenCommit,
    ClcResponse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AsyncSource {
    pub warp: WarpId,
    pub cta: CtaId,
    pub site: SiteId,
    /// `SyncEvent::seq` of the issue command.
    pub seq: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TcgenMmaPayload {
    pub args: TcgenMmaArgs,
    pub d_taddr: u32,
    /// Smem descriptor, or tmem address zero-extended, per `args.a`.
    pub a: u64,
    pub b_desc: u64,
    pub idesc: u32,
    pub enable_input_d: bool,
    pub scale_taddrs: Option<(u32, u32)>,
    pub scale_input_d: Option<u32>,
    pub sparse_meta: Option<u32>,
    pub disable_output_lane: Vec<u32>,
    pub smem: Vec<AllocId>,
    pub tmem: Vec<AllocId>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Payload {
    None,
    /// Concatenated `src` to concatenated `dst` (equal totals), then
    /// zero-fill `zero_fill` (TMA OOB).
    Copy { src: Vec<(AllocId, ByteSpan)>, dst: Vec<(AllocId, ByteSpan)>, zero_fill: Vec<(AllocId, ByteSpan)> },
    Reduce { op: AtomOp, dtype: Dtype, src: Vec<(AllocId, ByteSpan)>, dst: Vec<(AllocId, ByteSpan)> },
    Data { dst: Vec<(AllocId, ByteSpan)>, bytes: Vec<u8> },
    ReduceData { op: AtomOp, dtype: Dtype, dst: Vec<(AllocId, ByteSpan)>, bytes: Vec<u8> },
    TcgenMma(Box<TcgenMmaPayload>),
    TcgenCp { src: Vec<(AllocId, ByteSpan)>, dst: Vec<(AllocId, ByteSpan)>, decompress_bits: u8 },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncOp {
    pub id: AsyncId,
    pub source: AsyncSource,
    pub kind: AsyncKind,
    pub payload: Payload,
    /// Sync completions queued when the payload has landed (read-side
    /// `GroupMilestone{ReadsDone}` may be queued before the write).
    pub signals: Vec<Completion>,
    pub after: Vec<AsyncId>,
}
