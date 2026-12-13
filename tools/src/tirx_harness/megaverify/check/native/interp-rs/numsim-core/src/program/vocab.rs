use super::*;

/// Allocations live in [`Space`]; `Generic` and `SharedCluster` resolve at
/// execution time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum AddrSpace {
    Generic,
    Global,
    Shared,
    SharedCluster,
    Local,
    Param,
    Const,
    Tmem,
}

impl AddrSpace {
    pub const fn name(self) -> &'static str {
        match self {
            AddrSpace::Generic => "generic",
            AddrSpace::Global => "global",
            AddrSpace::Shared => "shared",
            AddrSpace::SharedCluster => "shared::cluster",
            AddrSpace::Local => "local",
            AddrSpace::Param => "param",
            AddrSpace::Const => "const",
            AddrSpace::Tmem => "tmem",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub enum Sem {
    #[default]
    Weak,
    Relaxed,
    Acquire,
    Release,
    AcqRel,
    Sc,
    Volatile,
    Mmio,
}

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Default,
)]
#[serde(deny_unknown_fields)]
pub enum Scope {
    Cta,
    Cluster,
    #[default]
    Gpu,
    Sys,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub enum Proxy {
    #[default]
    Generic,
    Async,
    TensorMap,
    ReadOnly,
    Tcgen,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub enum CacheOp {
    #[default]
    Default,
    Ca,
    Cg,
    Cs,
    Lu,
    Cv,
    Wb,
    Wt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub enum Evict {
    #[default]
    Normal,
    First,
    Last,
    Unchanged,
    NoAllocate,
}

/// Memory-instruction modifiers. Only `nc` (proxy), `uniform` (ldu
/// requires warp-uniform addresses) and `metadata` change engine behaviour.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct MemMods {
    pub cache: CacheOp,
    pub evict: Evict,
    pub l2_prefetch: u16,
    #[serde(deserialize_with = "required")]
    pub policy: Option<Operand>,
    pub nc: bool,
    pub uniform: bool,
    /// A checker marker's read of a launch input (`Load`, `LoadAddr`): not
    /// an access, and the bytes are read-only for the launch, as for `nc`.
    pub metadata: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub enum Rounding {
    /// TIR/C semantics: round-to-nearest-even for float results,
    /// truncation toward zero for float->int.
    #[default]
    Default,
    Rn,
    Rz,
    Rm,
    Rp,
    Rna,
    Rs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum UnOp {
    Neg,
    Abs,
    /// Logical: operand and result are `Pred`.
    Not,
    BitNot,
    Sqrt,
    Rsqrt,
    Exp,
    Exp2,
    Log,
    Log2,
    Sin,
    Cos,
    Tanh,
    Floor,
    Ceil,
    Round,
    Trunc,
    Popcount,
    Clz,
    IsNan,
    IsInf,
    IsFinite,
}

/// TIR binary ops. Integer division/modulo follow TIR (`Div`/`Mod` truncate
/// like C; `FloorDiv`/`FloorMod` floor).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    FloorDiv,
    FloorMod,
    Min,
    Max,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Pow,
    Atan2,
    Copysign,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum TerOp {
    /// Single rounding.
    Fma,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum SpecialReg {
    LaneId,
    WarpInCta,
    WarpgroupInCta,
    ThreadInCta,
    Tid(Axis),
    NTid(Axis),
    CtaId(Axis),
    NCtaId(Axis),
    CtaLinear,
    ClusterId(Axis),
    NClusterId(Axis),
    ClusterLinear,
    ClusterCtaId(Axis),
    ClusterNCtaId(Axis),
    ClusterCtaRank,
    ClusterNCtaRank,
    LaneMaskEq,
    LaneMaskLt,
    LaneMaskLe,
    LaneMaskGt,
    LaneMaskGe,
    ActiveMask,
    SmId,
    NSmId,
    /// `%locality_domain_id`: the representative 0, as `SmId`.
    LocalityDomainId,
    GridId,
    /// Reads the deterministic representative 0, as do `SmId`, `Clock64`,
    /// `GlobalTimer` and `GridId`.
    Clock,
    Clock64,
    GlobalTimer,
    DynamicSmemSize,
    TotalSmemSize,
    /// `%nwarpid`: maximum warps per SM (deterministic representative).
    NWarpId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Axis {
    X,
    Y,
    Z,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ShflMode {
    Idx,
    Up,
    Down,
    Bfly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum VoteMode {
    All,
    Any,
    Uni,
    Ballot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum MatrixShape {
    M8N8,
    M8N16,
    M16N8,
    M16N16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum MatrixFmt {
    B16,
    B8,
    B6x16P32,
    B4x16P64,
    S8S4,
}
