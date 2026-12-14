use super::*;

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegDecl {
    pub ty: Ty,
    #[serde(deserialize_with = "required")]
    pub name: Option<String>,
    /// A hint: engines must be correct when ignoring it.
    pub uniform: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum DimExpr {
    Const(i64),
    Param(ParamId),
    Add(Box<DimExpr>, Box<DimExpr>),
    Sub(Box<DimExpr>, Box<DimExpr>),
    Mul(Box<DimExpr>, Box<DimExpr>),
    FloorDiv(Box<DimExpr>, Box<DimExpr>),
    CeilDiv(Box<DimExpr>, Box<DimExpr>),
    Min(Box<DimExpr>, Box<DimExpr>),
    Max(Box<DimExpr>, Box<DimExpr>),
}

impl DimExpr {
    pub fn eval(&self, param: &dyn Fn(ParamId) -> Option<i64>) -> Option<i64> {
        use DimExpr::*;
        let bin = |a: &DimExpr, b: &DimExpr| Some((a.eval(param)?, b.eval(param)?));
        Some(match self {
            Const(v) => *v,
            Param(p) => param(*p)?,
            Add(a, b) => bin(a, b).map(|(x, y)| x.checked_add(y))??,
            Sub(a, b) => bin(a, b).map(|(x, y)| x.checked_sub(y))??,
            Mul(a, b) => bin(a, b).map(|(x, y)| x.checked_mul(y))??,
            FloorDiv(a, b) => {
                let (x, y) = bin(a, b)?;
                if y == 0 {
                    return None;
                }
                x.div_euclid(y) - if y < 0 && x.rem_euclid(y) != 0 { 1 } else { 0 }
            }
            CeilDiv(a, b) => {
                let (x, y) = bin(a, b)?;
                if y == 0 {
                    return None;
                }
                -((-x).div_euclid(y))
            }
            Min(a, b) => bin(a, b).map(|(x, y)| x.min(y))?,
            Max(a, b) => bin(a, b).map(|(x, y)| x.max(y))?,
        })
    }
}

/// `Load`/`Store` on a `Space::Tmem` buffer execute as the equivalent
/// `tcgen05.ld`/`tcgen05.st` (`32x32b`). `AddrOf` and raw
/// `LoadAddr`/`StoreAddr` on TMEM are not allowed, and a replicated view (a
/// TIR TMEM layout that maps one logical element to several lanes/columns)
/// is not representable.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BufferDecl {
    pub name: String,
    pub space: Space,
    pub dtype: Ty,
    pub shape: Vec<DimExpr>,
    /// Row-major when empty.
    pub strides: Vec<DimExpr>,
    #[serde(deserialize_with = "required")]
    pub param_slot: Option<ParamId>,
    /// Bytes into the shared window or `view_of`; the first column for TMEM.
    pub base: u64,
    /// In the space's address encoding (a TMEM `taddr`), read at each access.
    #[serde(deserialize_with = "required")]
    pub base_reg: Option<Reg>,
    /// `None`: taken from the bound host argument.
    #[serde(deserialize_with = "required")]
    pub byte_len: Option<DimExpr>,
    pub align: u32,
    #[serde(deserialize_with = "required")]
    pub view_of: Option<Buf>,
    /// A `WaitUntil` on a word not declared this way declares it on first
    /// use; checkers must treat earlier writes to it as unknown.
    pub sync_words: bool,
    /// A global buffer with neither a parameter slot nor a parent: the generic address it starts at, a launch-time
    /// expression of scalar parameters (a view over a raw address argument). Bound at launch to the allocation that
    /// holds it, like a pointer parameter.
    #[serde(default)]
    pub address: Option<DimExpr>,
}

/// Modifiers should be spelled `"slot=token"` (TVM PTX-table slot name) so
/// the key does not depend on slot order; bare tokens are assigned to slots
/// in table order.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpKey {
    pub name: String,
    pub mods: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PredProgram {
    pub arg: Reg,
    pub start: Pc,
    pub end: Pc,
    pub result: Reg,
    /// History verdicts then depend on current memory: a checker must not
    /// treat the earliest accepted write as exact.
    pub reads_memory: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Launch {
    pub grid: [DimExpr; 3],
    pub cluster: [u32; 3],
    pub block: [u32; 3],
    pub static_smem_bytes: u32,
    pub dyn_smem_bytes: DimExpr,
    #[serde(deserialize_with = "required")]
    pub min_blocks_per_sm: Option<u32>,
    pub cooperative: bool,
    /// 0 = default.
    pub regs_per_thread: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LaunchShape {
    pub grid: [u32; 3],
    pub cluster: [u32; 3],
    pub block: [u32; 3],
    pub smem_bytes: u32,
}

impl LaunchShape {
    pub fn threads_per_cta(&self) -> u32 {
        self.block[0] * self.block[1] * self.block[2]
    }
    pub fn warps_per_cta(&self) -> u32 {
        self.threads_per_cta().div_ceil(32)
    }
    pub fn num_ctas(&self) -> u32 {
        self.grid[0] * self.grid[1] * self.grid[2]
    }
    pub fn ctas_per_cluster(&self) -> u32 {
        self.cluster[0] * self.cluster[1] * self.cluster[2]
    }
    pub fn num_clusters(&self) -> u32 {
        self.num_ctas() / self.ctas_per_cluster().max(1)
    }
    pub fn num_warps(&self) -> u32 {
        self.num_ctas() * self.warps_per_cta()
    }
    pub fn warp_lanes(&self, w: u32) -> crate::value::WarpMask {
        let t = self.threads_per_cta();
        crate::value::WarpMask::first_n(t.saturating_sub(w * 32).min(32))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ParamKind {
    Buffer,
    Pointer,
    Scalar,
    TensorMap,
    /// `axis` 0 is outermost.
    ImplicitShape {
        buffer: ParamId,
        axis: u8,
    },
}

/// Host-prelude tensor-map encoding facts (`tensormap_encode_tiled`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorMapSpec {
    pub dtype: Dtype,
    pub rank: u8,
    /// Innermost first.
    pub global_dim: Vec<DimExpr>,
    /// Byte strides of dims 1.. .
    pub global_stride: Vec<DimExpr>,
    /// Innermost first.
    pub box_dim: Vec<DimExpr>,
    /// Innermost first.
    pub element_stride: Vec<DimExpr>,
    pub interleave: u8,
    pub swizzle: u8,
    pub l2_promotion: u8,
    pub oob_fill: u8,
    pub base_offset: DimExpr,
    /// Raw `CUtensorMapDataType` when it differs from what `dtype` implies
    /// (e.g. 11 = TFLOAT32, 13 = 16U4_ALIGN8B, 14 = 16U4_ALIGN16B,
    /// 15 = 16U6_ALIGN16B). Lowering passes it through unchanged instead of
    /// guessing; the engine fails closed on values it does not model.
    #[serde(deserialize_with = "required")]
    pub force_cu_dtype: Option<u8>,
}

/// In kernel signature order.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParamSlot {
    /// The binding key, unique within a Module.
    pub name: String,
    pub local_name: String,
    pub aliases: Vec<String>,
    pub kind: ParamKind,
    #[serde(deserialize_with = "required")]
    pub dtype: Option<Ty>,
    pub shape: Vec<DimExpr>,
    /// When set, the host binds no value for this slot: the engine encodes
    /// the map at bind time from `implicit_base`'s allocation.
    #[serde(deserialize_with = "required")]
    pub tensor_map: Option<TensorMapSpec>,
    #[serde(deserialize_with = "required")]
    pub implicit_base: Option<ParamId>,
    #[serde(deserialize_with = "required")]
    pub buf: Option<Buf>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Requirements {
    pub implicit_tmem: bool,
    pub dynamic_tmem_lifecycle: bool,
    pub readonly_proxy: bool,
    pub grid_dependency: bool,
    pub raw_tensor_map_registry: bool,
    /// Launched with programmatic stream serialization (PDL): its threads
    /// may run before the prerequisite grid completes, until each one's
    /// `griddepcontrol.wait`.
    pub overlapping_launch: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Program {
    pub name: String,
    pub code: Vec<Instr>,
    pub code_sites: Vec<SiteId>,
    pub consts: Vec<Const>,
    pub strings: Vec<String>,
    pub sites: Vec<SiteInfo>,
    pub regs: Vec<RegDecl>,
    pub buffers: Vec<BufferDecl>,
    pub ops: Vec<OpKey>,
    pub preds: Vec<PredProgram>,
    pub layouts: Vec<TileLayout>,
    pub markers: Vec<MarkerDecl>,
    pub permissions: Vec<PermDecl>,
    pub topology: Launch,
    pub host_abi: Vec<ParamSlot>,
    #[serde(deserialize_with = "required")]
    pub arch: Option<String>,
    pub requirements: Requirements,
    pub unsupported: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MarkerKind {
    TaskEnter,
    TaskExit,
    ContractEnter,
    /// End of a give's body (the give itself precedes the body).
    ContractExit,
    Init,
    Give,
    Take,
    Collect,
}

/// Markers have no effect on execution.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MarkerDecl {
    pub kind: MarkerKind,
    #[serde(deserialize_with = "required")]
    pub task: Option<TaskDecl>,
    #[serde(deserialize_with = "required")]
    pub link: Option<LinkDecl>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskDecl {
    pub name: String,
    pub reference: String,
    pub rtol: String,
    pub atol: String,
    /// One instance per cluster instead of per CTA.
    pub cluster: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkDecl {
    pub link: u64,
    /// Identifies the event across its markers.
    pub site: u64,
    pub contract: String,
    pub domain: String,
    pub completion: String,
    pub launch: String,
    pub resources: Vec<LinkResource>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkResource {
    pub name: String,
    #[serde(deserialize_with = "required")]
    pub buf: Option<Buf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PermKind {
    Write,
    Read,
    Add,
    Append,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PermSource {
    /// `layout` maps a logical flat element index to a physical one; with
    /// neither it nor `row_major`, only a whole shared buffer has exact
    /// bytes.
    Buffer { buf: Buf, base: u64, itemsize: u32, row_major: bool, layout: Option<PredId> },
    Pointer { space: AddrSpace, itemsize: u32, row_major: bool, layout: Option<PredId> },
    /// In TMA coordinates.
    TensorMap { buf: Buf },
    TensorMapImage,
    Tmem,
    Collection(u64),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PermDecl {
    pub kind: PermKind,
    pub source: PermSource,
    pub buffer: String,
    pub scope: String,
    pub dtype: String,
}

/// Kernels launched in order, sharing host bindings by name.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Module {
    pub format_version: u32,
    pub kernels: Vec<Program>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProgramError {
    Decode(String),
    Version { found: u32, expected: u32 },
    Invalid { pc: Option<u32>, message: String },
}

impl fmt::Display for ProgramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProgramError::Decode(m) => write!(f, "program decode error: {m}"),
            ProgramError::Version { found, expected } => {
                write!(f, "program format version {found}, expected {expected}")
            }
            ProgramError::Invalid {
                pc: Some(pc),
                message,
            } => write!(f, "invalid program at @{pc}: {message}"),
            ProgramError::Invalid { pc: None, message } => write!(f, "invalid program: {message}"),
        }
    }
}

impl std::error::Error for ProgramError {}

impl Module {
    pub fn new(kernels: Vec<Program>) -> Module {
        Module {
            format_version: FORMAT_VERSION,
            kernels,
        }
    }
    pub fn to_bytes(&self) -> Vec<u8> {
        postcard::to_stdvec(self).expect("Module is serializable")
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Module, ProgramError> {
        let m: Module =
            postcard::from_bytes(bytes).map_err(|e| ProgramError::Decode(e.to_string()))?;
        m.check_version()?;
        Ok(m)
    }
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("Module is serializable")
    }
    pub fn from_json(s: &str) -> Result<Module, ProgramError> {
        let m: Module = serde_json::from_str(s).map_err(|e| ProgramError::Decode(e.to_string()))?;
        m.check_version()?;
        Ok(m)
    }
    fn check_version(&self) -> Result<(), ProgramError> {
        if self.format_version != FORMAT_VERSION {
            return Err(ProgramError::Version {
                found: self.format_version,
                expected: FORMAT_VERSION,
            });
        }
        Ok(())
    }
}

impl Program {
    pub fn empty(name: &str, threads: u32) -> Program {
        Program {
            name: name.to_string(),
            code: Vec::new(),
            code_sites: Vec::new(),
            consts: Vec::new(),
            strings: Vec::new(),
            sites: Vec::new(),
            regs: Vec::new(),
            buffers: Vec::new(),
            ops: Vec::new(),
            preds: Vec::new(),
            layouts: Vec::new(),
            markers: Vec::new(),
            permissions: Vec::new(),
            topology: Launch {
                grid: [DimExpr::Const(1), DimExpr::Const(1), DimExpr::Const(1)],
                cluster: [1, 1, 1],
                block: [threads, 1, 1],
                static_smem_bytes: 0,
                dyn_smem_bytes: DimExpr::Const(0),
                min_blocks_per_sm: None,
                cooperative: false,
                regs_per_thread: 0,
            },
            host_abi: Vec::new(),
            arch: None,
            requirements: Requirements::default(),
            unsupported: Vec::new(),
        }
    }

    pub fn site_of(&self, pc: Pc) -> SiteId {
        self.code_sites
            .get(pc.0 as usize)
            .copied()
            .unwrap_or(SiteId::NONE)
    }

    pub fn reg_slot_offsets(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.regs.len() + 1);
        let mut acc = 0u32;
        for r in &self.regs {
            out.push(acc);
            acc += r.ty.slots();
        }
        out.push(acc);
        out
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        postcard::to_stdvec(self).expect("Program is serializable")
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Program, ProgramError> {
        postcard::from_bytes(bytes).map_err(|e| ProgramError::Decode(e.to_string()))
    }
}

impl BufferDecl {
    pub fn bit_offset(&self, offset: i64) -> Option<i64> {
        offset.checked_mul(self.dtype.elem.bits() as i64)
    }
    pub fn byte_offset(&self, offset: i64) -> Option<i64> {
        let bits = self.bit_offset(offset)?;
        (bits % 8 == 0).then_some(bits / 8)
    }
}
