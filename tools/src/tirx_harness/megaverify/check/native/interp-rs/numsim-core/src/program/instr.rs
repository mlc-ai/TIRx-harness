use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum AtomOp {
    Add,
    Min,
    Max,
    Inc,
    Dec,
    And,
    Or,
    Xor,
    Exch,
    Cas,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum BulkCompletion {
    Mbarrier { mbar: Operand, space: AddrSpace },
    Group,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BulkCopyArgs {
    pub dst: Operand,
    pub dst_space: AddrSpace,
    pub src: Operand,
    pub src_space: AddrSpace,
    pub size: Operand,
    pub completion: BulkCompletion,
    #[serde(deserialize_with = "required")]
    pub multicast: Option<Operand>,
    #[serde(deserialize_with = "required")]
    pub reduce: Option<(AtomOp, Dtype)>,
    /// `.cp_mask`: byte `i` of every 16-byte chunk is written only if bit `i`
    /// is set.
    #[serde(deserialize_with = "required")]
    pub byte_mask: Option<Operand>,
    #[serde(deserialize_with = "required")]
    pub ignore_oob: Option<IgnoreOob>,
    /// The result is OR-ed into the completion mbarrier's primary-phase
    /// report predicate and read back with `MbarTestWait.report`.
    #[serde(deserialize_with = "required")]
    pub report: Option<ReportMode>,
    pub mods: MemMods,
}

/// The ignored source bytes are not read; their destination bytes become
/// zero with validity cleared, and tx still counts the full size. A `None`
/// count is 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IgnoreOob {
    #[serde(deserialize_with = "required")]
    pub ignore_bytes_left: Option<Operand>,
    #[serde(deserialize_with = "required")]
    pub ignore_bytes_right: Option<Operand>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ReportMode {
    /// `.per_element::ff`: every copied byte is inspected.
    PerElementFf,
    /// `.per_16bytes` without its pattern: unsupported (fails closed).
    Per16Bytes,
    /// `.per_16bytes::<hex>`: the lowest-addressed copied element of
    /// each 16-byte source chunk (16-byte aligned in the source address
    /// space) is compared with `pattern`; any equal element sets the
    /// report bit. `bits` = element width (hex digits x 4); a 4-bit element
    /// is the low nibble of its byte.
    Per16BytesPattern { pattern: u32, bits: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum TmaDir {
    Load,
    Store,
    Reduce(AtomOp),
    /// Ordering only; still validates the map.
    Prefetch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum TmaMode {
    Tile,
    Im2col,
    Im2colW,
    Im2colW128,
    Im2colNoOffs,
    TileGather4,
    TileScatter4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TmapOverride {
    pub field: TmapField,
    #[serde(deserialize_with = "required")]
    pub ord: Option<u8>,
    pub value: Operand,
    /// `_b8`/`_b16` spelling width, 0 = n/a.
    pub elem_bits: u8,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TmaArgs {
    pub dir: TmaDir,
    pub mode: TmaMode,
    pub tmap: Operand,
    pub tmap_space: AddrSpace,
    /// Innermost first, 1..=5.
    pub coords: Vec<Operand>,
    pub im2col_offsets: Vec<Operand>,
    pub smem: Operand,
    pub smem_space: AddrSpace,
    pub completion: BulkCompletion,
    #[serde(deserialize_with = "required")]
    pub multicast: Option<Operand>,
    /// 0 = unspecified.
    pub cta_group: u8,
    pub overrides: Vec<TmapOverride>,
    /// As [`BulkCopyArgs::report`].
    #[serde(deserialize_with = "required")]
    pub report: Option<ReportMode>,
    pub mods: MemMods,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StAsyncArgs {
    pub ty: Ty,
    pub value: Operand,
    pub addr: Operand,
    /// `None` for the `.release` forms without an mbarrier: the write is
    /// then ordered only by `sem`.
    #[serde(deserialize_with = "required")]
    pub mbar: Option<Operand>,
    #[serde(deserialize_with = "required")]
    pub red: Option<AtomOp>,
    pub sem: Sem,
    pub scope: Scope,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum BarRedOp {
    Popc,
    And,
    Or,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum BarKind {
    Sync,
    Arrive,
    Red {
        op: BarRedOp,
        pred: Operand,
        dst: Reg,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum PhaseArg {
    State(Operand),
    Parity(Operand),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum WaitKind {
    Test,
    Try,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum TxOp {
    Expect,
    Complete,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MbarArriveArgs {
    pub mbar: Operand,
    pub space: AddrSpace,
    /// None = 1.
    #[serde(deserialize_with = "required")]
    pub count: Option<Operand>,
    #[serde(deserialize_with = "required")]
    pub expect_tx: Option<Operand>,
    pub drop: bool,
    pub no_complete: bool,
    pub sem: Sem,
    pub scope: Scope,
    #[serde(deserialize_with = "required")]
    pub multicast: Option<Operand>,
    #[serde(deserialize_with = "required")]
    pub state: Option<Reg>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum MbarQueryOp {
    PendingCount {
        state: Operand,
    },
    /// `layout_v1`: the kernel declared `.layout::v1` (511-arrival limit)
    /// for this barrier; the query reports whether the live object matches.
    CheckLayout {
        mbar: Operand,
        space: AddrSpace,
        layout_v1: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum FenceKind {
    Thread,
    MbarrierInit,
    ProxyAsync(Option<AddrSpace>),
    ProxyAlias,
    TensormapRelease,
    TensormapAcquire {
        addr: Operand,
        space: AddrSpace,
    },
    Tcgen05Before,
    Tcgen05After,
    /// PTX 9.7.15.4: a release restricted to the issuing CTA's shared memory,
    /// published by a later cluster-scope mbarrier arrive.
    ReleaseSharedCta,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TcgenLdArgs {
    pub dsts: Vec<Reg>,
    pub taddr: Operand,
    pub row: Operand,
    pub col: Operand,
    pub shape: TcShape,
    pub num: u16,
    pub pack: bool,
    #[serde(deserialize_with = "required")]
    pub red: Option<(ReduxOp, Vec<Reg>)>,
    pub red_abs: bool,
    pub red_nan: bool,
    pub spcompress: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TcgenStArgs {
    pub srcs: Vec<Operand>,
    pub taddr: Operand,
    pub row: Operand,
    pub col: Operand,
    pub shape: TcShape,
    pub num: u16,
    pub unpack: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TcgenCpArgs {
    pub taddr: Operand,
    /// Read in the issuing lane.
    pub row: Operand,
    pub col: Operand,
    pub sdesc: Operand,
    pub rows: u16,
    pub bits: u16,
    /// Multicast code (`warpx2::02_13` etc.), 0 = none.
    pub multicast: u8,
    /// 0 none, 6 = b6x16_p32, 4 = b4x16_p64.
    pub decompress_bits: u8,
    pub cta_group: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum TcA {
    Smem(Operand),
    Tmem(Operand),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum TcMmaKind {
    F16,
    Tf32,
    F8f6f4,
    I8,
    MxF8f6f4,
    MxF4,
    MxF4Nvf4,
    Ti16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub enum CollectorOp {
    #[default]
    None,
    Fill,
    Use,
    LastUse,
    Discard,
}

/// A superset of the PTX tcgen05 shape table; the exact check is on the
/// runtime instruction descriptor.
pub fn declared_mma_shape_legal(kind: TcMmaKind, cta_group: u8, declared: [u16; 3]) -> Result<(), String> {
    let [m, n, k] = declared;
    let ks: &[u16] = match kind {
        TcMmaKind::F16 => &[16, 32],
        TcMmaKind::Tf32 => &[8, 16],
        TcMmaKind::F8f6f4 | TcMmaKind::I8 | TcMmaKind::Ti16 | TcMmaKind::MxF8f6f4 => &[32, 64, 128],
        TcMmaKind::MxF4 | TcMmaKind::MxF4Nvf4 => &[64, 96, 128, 256],
    };
    let ms: &[u16] = if cta_group == 2 { &[128, 256] } else { &[32, 64, 128] };
    if !ks.contains(&k) || !ms.contains(&m) || !(8..=256).contains(&n) || !n.is_multiple_of(8) {
        return Err(format!(
            "M={m} N={n} K={k} is not a legal kind::{kind:?} cta_group::{} shape",
            cta_group.max(1)
        ));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TcgenMmaArgs {
    pub kind: TcMmaKind,
    pub cta_group: u8,
    pub d: Operand,
    pub a: TcA,
    pub b_desc: Operand,
    pub idesc: Operand,
    pub enable_input_d: Operand,
    pub ws: bool,
    pub ws_b_buffer: u8,
    /// (scale_A taddr, scale_B taddr, block size 16/32).
    #[serde(deserialize_with = "required")]
    pub block_scale: Option<(Operand, Operand, u8)>,
    #[serde(deserialize_with = "required")]
    pub scale_input_d: Option<Operand>,
    #[serde(deserialize_with = "required")]
    pub sparse_meta: Option<Operand>,
    pub disable_output_lane: Vec<Operand>,
    pub collector_a: CollectorOp,
    pub collector_b: CollectorOp,
    pub ashift: bool,
    /// Orthogonal to `kind` (block-scaled `lut_b` forms exist).
    pub lut_b: bool,
    /// A *tensor-memory* address (`taddr`).
    #[serde(deserialize_with = "required")]
    pub lut_b_addr: Option<Operand>,
    /// `[M, N, K]` the typed tile op declares: M is the full M (256 for
    /// cta_group::2 M256), K the per-instruction K (doubled when sparse).
    /// Not `required`: raw instructions omit it.
    #[serde(default)]
    pub declared: Option<[u16; 3]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ExecScope {
    Thread,
    Warp,
    Warpgroup,
    Cta,
    Cluster,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum TileOp {
    Add,
    Sub,
    Mul,
    Fdiv,
    Fma,
    Max,
    Min,
    Maximum,
    Exp,
    Exp2,
    Log2,
    Sqrt,
    Reciprocal,
    Silu,
    Cast,
    Copy,
    CopyAsync,
    Fill,
    Zero,
    Sum,
    Gemm,
    GemmAsync,
    PermuteLayout,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum TileArg {
    Region {
        buf: Buf,
        base: Operand,
        map: LayoutId,
    },
    Frag {
        first: Reg,
        map: LayoutId,
    },
    Scalar(Operand),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TileArgs {
    pub op: TileOp,
    pub scope: ExecScope,
    /// Destination first, then sources in TIRx call order.
    pub args: Vec<TileArg>,
    pub axes: Vec<u8>,
    #[serde(deserialize_with = "required")]
    pub completion: Option<BulkCompletion>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TileLayout {
    pub lanes: u32,
    pub slots: u32,
    pub entries: Vec<i64>,
}

/// `If.elect` marks a condition derived from `elect.sync` (checkers
/// attribute the region to the elected lane). The `LoopBegin` site
/// identifies the loop (its iteration budget error, sync event frames).
///
/// A blocking instruction (barrier and mbarrier waits, `wait_until`,
/// `setmaxnreg`, ...) may return `Flow::Blocked` and is re-executed at the
/// same pc, so it is the only effectful work in its instruction.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Instr {
    Nop,
    If {
        cond: Operand,
        else_pc: Pc,
        end_pc: Pc,
        elect: bool,
    },
    Else {
        end_pc: Pc,
    },
    EndIf,
    LoopBegin {
        end_pc: Pc,
    },
    LoopIf {
        cond: Operand,
        end_pc: Pc,
    },
    LoopEnd {
        head_pc: Pc,
    },
    Break,
    Continue,
    Exit,
    Assert {
        cond: Operand,
        #[serde(deserialize_with = "required")]
        msg: Option<StrId>,
    },
    Unsupported {
        reason: StrId,
    },

    Mov {
        dst: Reg,
        src: Operand,
    },
    ReadSpecial {
        dst: Reg,
        sreg: SpecialReg,
    },
    ReadParam {
        dst: Reg,
        slot: ParamId,
    },
    Unary {
        op: UnOp,
        ty: Ty,
        dst: Reg,
        a: Operand,
    },
    Binary {
        op: BinOp,
        ty: Ty,
        dst: Reg,
        a: Operand,
        b: Operand,
    },
    Ternary {
        op: TerOp,
        ty: Ty,
        dst: Reg,
        a: Operand,
        b: Operand,
        c: Operand,
    },
    Compare {
        op: CmpOp,
        ty: Ty,
        dst: Reg,
        a: Operand,
        b: Operand,
    },
    Select {
        ty: Ty,
        dst: Reg,
        cond: Operand,
        a: Operand,
        b: Operand,
    },
    /// C semantics by default; `reinterpret` uses `Mov`.
    Cast {
        from: Ty,
        to: Ty,
        dst: Reg,
        src: Operand,
        rnd: Rounding,
        sat: bool,
    },
    /// Lanes where `pred` is false keep their destinations if `keep_dst`,
    /// else get a zero representative.
    Ptx {
        op: OpId,
        dsts: Vec<Reg>,
        srcs: Vec<Operand>,
        #[serde(deserialize_with = "required")]
        pred: Option<Operand>,
        keep_dst: bool,
    },
    LoadRegIndexed {
        dst: Reg,
        base: Reg,
        len: u32,
        idx: Operand,
    },
    StoreRegIndexed {
        base: Reg,
        len: u32,
        idx: Operand,
        value: Operand,
    },

    Shfl {
        mode: ShflMode,
        ty: Ty,
        dst: Reg,
        #[serde(deserialize_with = "required")]
        dst_pred: Option<Reg>,
        src: Operand,
        lane: Operand,
        clamp: Operand,
        membermask: Operand,
    },
    Vote {
        mode: VoteMode,
        dst: Reg,
        pred: Operand,
        membermask: Operand,
    },
    Redux {
        op: ReduxOp,
        ty: Ty,
        dst: Reg,
        src: Operand,
        membermask: Operand,
    },
    Elect {
        dst_pred: Reg,
        #[serde(deserialize_with = "required")]
        dst_lane: Option<Reg>,
        membermask: Operand,
    },
    WarpSync {
        membermask: Operand,
    },
    LdMatrix {
        dsts: Vec<Reg>,
        addr: Operand,
        space: AddrSpace,
        shape: MatrixShape,
        num: u8,
        trans: bool,
        fmt: MatrixFmt,
    },
    StMatrix {
        srcs: Vec<Operand>,
        addr: Operand,
        space: AddrSpace,
        shape: MatrixShape,
        num: u8,
        trans: bool,
    },

    /// `offset` counts elements of `buffers[buf].dtype.elem`, not of `ty`,
    /// which may differ (reinterpret, vector loads). A sub-byte access must
    /// start byte-aligned and cover whole bytes (no sub-byte
    /// read-modify-write).
    Load {
        ty: Ty,
        dst: Reg,
        buf: Buf,
        offset: Operand,
        sem: Sem,
        scope: Scope,
        mods: MemMods,
    },
    /// Offset rules as `Load`.
    Store {
        ty: Ty,
        buf: Buf,
        offset: Operand,
        value: Operand,
        sem: Sem,
        scope: Scope,
        mods: MemMods,
    },
    LoadAddr {
        ty: Ty,
        dst: Reg,
        addr: Operand,
        space: AddrSpace,
        sem: Sem,
        scope: Scope,
        mods: MemMods,
    },
    StoreAddr {
        ty: Ty,
        addr: Operand,
        space: AddrSpace,
        value: Operand,
        sem: Sem,
        scope: Scope,
        mods: MemMods,
    },
    /// `dst` is a generic (u64) address.
    AddrOf {
        dst: Reg,
        buf: Buf,
        offset: Operand,
    },
    /// `dst: None` is `red`. A vector `ty` is one RMW per element.
    Atom {
        op: AtomOp,
        ty: Ty,
        #[serde(deserialize_with = "required")]
        dst: Option<Reg>,
        addr: Operand,
        space: AddrSpace,
        value: Operand,
        #[serde(deserialize_with = "required")]
        cmp: Option<Operand>,
        sem: Sem,
        scope: Scope,
        ftz: bool,
    },
    StBulk {
        addr: Operand,
        space: AddrSpace,
        size: Operand,
    },
    Discard {
        addr: Operand,
        space: AddrSpace,
        size: u32,
    },
    Cvta {
        dst: Reg,
        src: Operand,
        space: AddrSpace,
        to_generic: bool,
    },
    Isspacep {
        dst: Reg,
        src: Operand,
        space: AddrSpace,
    },
    Mapa {
        dst: Reg,
        src: Operand,
        rank: Operand,
        space: AddrSpace,
    },
    GetCtaRank {
        dst: Reg,
        src: Operand,
        space: AddrSpace,
    },

    CpAsync {
        dst: Operand,
        src: Operand,
        cp_size: u8,
        #[serde(deserialize_with = "required")]
        src_size: Option<Operand>,
        #[serde(deserialize_with = "required")]
        ignore_src: Option<Operand>,
        mods: MemMods,
    },
    AsyncCommit {
        domain: Domain,
    },
    /// `cp.async.wait_all` is commit + wait 0.
    AsyncWait {
        domain: Domain,
        n: u32,
        read: bool,
    },
    CpAsyncMbarArrive {
        mbar: Operand,
        space: AddrSpace,
        noinc: bool,
    },
    BulkCopy(BulkCopyArgs),
    Tma(Box<TmaArgs>),
    StAsync(StAsyncArgs),
    TensorMapReplace {
        tmap: Operand,
        space: AddrSpace,
        field: TmapField,
        #[serde(deserialize_with = "required")]
        ord: Option<u8>,
        value: Operand,
    },
    TensorMapCopyFence {
        dst: Operand,
        src: Operand,
        size: u32,
        scope: Scope,
    },

    Barrier {
        kind: BarKind,
        id: Operand,
        #[serde(deserialize_with = "required")]
        count: Option<Operand>,
        aligned: bool,
    },
    ClusterArrive {
        sem: Sem,
        aligned: bool,
    },
    ClusterWait {
        acquire: bool,
        aligned: bool,
    },
    GridSync,
    MbarInit {
        mbar: Operand,
        space: AddrSpace,
        count: Operand,
        layout_v1: bool,
    },
    MbarInval {
        mbar: Operand,
        space: AddrSpace,
    },
    MbarArrive(MbarArriveArgs),
    MbarTx {
        op: TxOp,
        mbar: Operand,
        space: AddrSpace,
        bytes: Operand,
        #[serde(deserialize_with = "required")]
        multicast: Option<Operand>,
        scope: Scope,
    },
    MbarTestWait {
        kind: WaitKind,
        mbar: Operand,
        space: AddrSpace,
        phase: PhaseArg,
        sem: Sem,
        scope: Scope,
        #[serde(deserialize_with = "required")]
        dst: Option<Reg>,
        /// `report` and `report_value` come from the same snapshot as `dst`.
        #[serde(deserialize_with = "required")]
        report: Option<Reg>,
        #[serde(deserialize_with = "required")]
        report_value: Option<Reg>,
    },
    /// No report forms exist.
    MbarWait {
        mbar: Operand,
        space: AddrSpace,
        phase: PhaseArg,
        sem: Sem,
        scope: Scope,
    },
    MbarQuery {
        dst: Reg,
        op: MbarQueryOp,
    },
    Fence {
        kind: FenceKind,
        sem: Sem,
        scope: Scope,
    },
    SetMaxNReg {
        inc: bool,
        count: u32,
    },
    /// `captures` are snapshotted at issue.
    WaitUntil {
        dst: Reg,
        addr: Operand,
        ty: Ty,
        space: AddrSpace,
        sem: Sem,
        scope: Scope,
        pred: PredId,
        captures: Vec<Reg>,
        /// The predicate as a comparison of the word, when the lowering
        /// proves it is one.
        #[serde(deserialize_with = "required")]
        comparison: Option<WaitComparison>,
    },
    GridDepControl {
        launch_dependents: bool,
    },
    ClcTryCancel {
        resp: Operand,
        mbar: Operand,
        multicast: bool,
    },

    /// Writes the allocated taddr to shared memory at `dst`.
    TcgenAlloc {
        dst: Operand,
        ncols: Operand,
        cta_group: u8,
        exclusive: bool,
    },
    TcgenDealloc {
        taddr: Operand,
        ncols: Operand,
        cta_group: u8,
        exclusive: bool,
    },
    TcgenRelinquish {
        cta_group: u8,
    },
    TcgenCommit {
        mbar: Operand,
        space: AddrSpace,
        cta_group: u8,
        #[serde(deserialize_with = "required")]
        multicast: Option<Operand>,
        /// The arrive is restricted to the issuing CTA's / cluster's shared
        /// memory window.
        sync_restrict: bool,
        #[serde(deserialize_with = "required")]
        multicast_width: Option<u8>,
    },
    TcgenLd(Box<TcgenLdArgs>),
    TcgenSt(Box<TcgenStArgs>),
    TcgenWait {
        st: bool,
    },
    TcgenCp(TcgenCpArgs),
    TcgenMma(Box<TcgenMmaArgs>),

    /// `values`: a task's item, or a link event's handoff id followed by its
    /// positions and, for a predicated give, the predicate.
    MarkerBegin {
        marker: MarkerId,
        values: Vec<Operand>,
    },
    MarkerPermission(Box<MarkerPermissionArgs>),
    MarkerEnd,

    /// Never executed (fails closed): tile ops are lowered through TVM
    /// dispatch to PTX-level IR.
    Tile(Box<TileArgs>),
}

/// `code`: signed 0 `>=`, 1 `==`, 2 `!=`; unsigned 32-bit 3 `>=`, 4 `==`,
/// 5 `!=`; 6 bit 31 differs from `threshold` (a sense-reversing round).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaitComparison {
    pub code: u8,
    pub threshold: Operand,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MarkerPermissionArgs {
    pub perm: PermId,
    pub shape: Vec<Operand>,
    /// `[lower, extent]` per axis.
    pub ranges: Vec<[Operand; 2]>,
    /// `[first, end)` CTA ranks of the cluster.
    #[serde(deserialize_with = "required")]
    pub ctas: Option<[Operand; 2]>,
    /// A generic address: the TensorMap descriptor (`PermSource::TensorMapImage`)
    /// or the view's base (`PermSource::Pointer`).
    #[serde(deserialize_with = "required")]
    pub address: Option<Operand>,
}

impl Instr {
    /// Progress for spin parking: anything that writes memory, commits a
    /// sync transition or issues async work.
    pub fn is_progress(&self) -> bool {
        use Instr::*;
        !matches!(
            self,
            Nop | If { .. }
                | Else { .. }
                | EndIf
                | LoopBegin { .. }
                | LoopIf { .. }
                | LoopEnd { .. }
                | Break
                | Continue
                | Mov { .. }
                | ReadSpecial { .. }
                | ReadParam { .. }
                | Unary { .. }
                | Binary { .. }
                | Ternary { .. }
                | Compare { .. }
                | Select { .. }
                | Cast { .. }
                | Ptx { .. }
                | LoadRegIndexed { .. }
                | StoreRegIndexed { .. }
                | Shfl { .. }
                | Vote { .. }
                | Redux { .. }
                | Elect { .. }
                | Load { .. }
                | LoadAddr { .. }
                | AddrOf { .. }
                | Cvta { .. }
                | Isspacep { .. }
                | Mapa { .. }
                | GetCtaRank { .. }
                | MbarTestWait { .. }
                | MbarQuery { .. }
                | MarkerBegin { .. }
                | MarkerPermission(_)
                | MarkerEnd
        )
    }

    pub fn cta_group(&self) -> Option<u8> {
        match self {
            Instr::TcgenAlloc { cta_group, .. }
            | Instr::TcgenDealloc { cta_group, .. }
            | Instr::TcgenRelinquish { cta_group }
            | Instr::TcgenCommit { cta_group, .. } => Some(*cta_group),
            Instr::TcgenMma(a) => Some(a.cta_group),
            Instr::TcgenCp(a) => Some(a.cta_group),
            _ => None,
        }
    }
}
