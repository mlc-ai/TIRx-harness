//! Instruction semantics: pure numerics, no engine state.
//!
//! * Outputs are written only for lanes in the mask; other lanes are left
//!   untouched.
//! * Results must match the GPU bit for bit, including NaN payloads,
//!   denormal flushing (`ftz`), saturation and all rounding modes.
//!   Approximate ops (`.approx`, `ex2`, `tanh`) use a documented
//!   deterministic representative.
//! * An `Unsupported` error is valid PTX we do not model (fails closed as
//!   incomplete); `Invalid` is an operand value PTX calls undefined/illegal.

mod ptx;
mod simd;
mod tc;
mod tir;
mod tma;
mod warp;
#[cfg(test)]
mod tests;
#[cfg(test)]
#[path = "atomic_differential_tests.rs"]
mod atomic_differential_tests;

use crate::dtype::{Dtype, Ty};
use crate::program::{BinOp, CmpOp, OpKey, ReduxOp, Rounding, ShflMode, TerOp, TmapField, UnOp};
use crate::value::{WarpMask, WarpValue};
use std::fmt;

pub use numsim_oplib::tcgen05::smem_desc::TcArch;
pub use numsim_oplib::tma::TensorMapIm2col;
pub use numsim_oplib::types::{OpError, OpErrorKind};

pub type OpResult<T = ()> = Result<T, OpError>;

#[inline]
pub fn unary(op: UnOp, ty: Ty, a: &[WarpValue<u64>], out: &mut [WarpValue<u64>], mask: WarpMask) -> OpResult {
    tir::unary(op, ty, a, out, mask)
}

#[inline]
pub fn binary(
    op: BinOp,
    ty: Ty,
    a: &[WarpValue<u64>],
    b: &[WarpValue<u64>],
    out: &mut [WarpValue<u64>],
    mask: WarpMask,
) -> OpResult {
    tir::binary(op, ty, a, b, out, mask)
}

#[inline]
pub fn ternary(
    op: TerOp,
    ty: Ty,
    a: &[WarpValue<u64>],
    b: &[WarpValue<u64>],
    c: &[WarpValue<u64>],
    out: &mut [WarpValue<u64>],
    mask: WarpMask,
) -> OpResult {
    tir::ternary(op, ty, a, b, c, out, mask)
}

#[inline]
pub fn compare(op: CmpOp, ty: Ty, a: &[WarpValue<u64>], b: &[WarpValue<u64>], mask: WarpMask) -> OpResult<WarpMask> {
    tir::compare(op, ty, a, b, mask)
}

#[inline]
pub fn cast(
    from: Ty,
    to: Ty,
    rnd: Rounding,
    sat: bool,
    src: &[WarpValue<u64>],
    out: &mut [WarpValue<u64>],
    mask: WarpMask,
) -> OpResult {
    tir::cast(from, to, rnd, sat, src, out, mask)
}

pub struct PtxIo<'a> {
    pub dsts: &'a mut [WarpValue<u64>],
    pub dst_tys: &'a [Ty],
    pub srcs: &'a [WarpValue<u64>],
    pub src_tys: &'a [Ty],
    /// Warp-collective ops (movmatrix, match) read all lanes of `srcs` but
    /// write only these.
    pub mask: WarpMask,
}

#[derive(Clone, Copy)]
pub struct PtxFn {
    imp: PtxImpl,
}

/// Interned and leaked once per distinct `(OpKey, tys)` per process, so
/// `PtxFn` stays `Copy`.
pub type PtxOp = dyn Fn(&mut PtxIo<'_>) -> OpResult + Send + Sync;

#[derive(Clone, Copy)]
enum PtxImpl {
    Direct(fn(&mut PtxIo<'_>) -> OpResult),
    Data(&'static PtxOp),
}

impl PtxFn {
    pub const fn new(f: fn(&mut PtxIo<'_>) -> OpResult) -> PtxFn {
        PtxFn { imp: PtxImpl::Direct(f) }
    }
    pub const fn from_static(op: &'static PtxOp) -> PtxFn {
        PtxFn { imp: PtxImpl::Data(op) }
    }
    #[inline]
    pub fn call(&self, io: &mut PtxIo<'_>) -> OpResult {
        match self.imp {
            PtxImpl::Direct(f) => f(io),
            PtxImpl::Data(op) => op(io),
        }
    }
    #[cfg(test)]
    pub fn is_direct(&self) -> bool {
        matches!(self.imp, PtxImpl::Direct(_))
    }
    #[cfg(test)]
    pub fn same(&self, other: &PtxFn) -> bool {
        match (self.imp, other.imp) {
            (PtxImpl::Direct(a), PtxImpl::Direct(b)) => a as usize == b as usize,
            (PtxImpl::Data(a), PtxImpl::Data(b)) => std::ptr::addr_eq(a as *const PtxOp, b as *const PtxOp),
            _ => false,
        }
    }
}

impl From<fn(&mut PtxIo<'_>) -> OpResult> for PtxFn {
    fn from(f: fn(&mut PtxIo<'_>) -> OpResult) -> PtxFn {
        PtxFn::new(f)
    }
}

impl fmt::Debug for PtxFn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.imp {
            PtxImpl::Direct(p) => write!(f, "PtxFn::Direct({:#x})", p as usize),
            PtxImpl::Data(op) => write!(f, "PtxFn::Data({:p})", op as *const PtxOp),
        }
    }
}

pub fn resolve_ptx(key: &OpKey, dst_tys: &[Ty], src_tys: &[Ty]) -> OpResult<PtxFn> {
    ptx::resolve(key, dst_tys, src_tys)
}

#[inline]
pub fn shfl_sync(
    mode: ShflMode,
    src: &WarpValue<u64>,
    lane: &WarpValue<u64>,
    clamp: &WarpValue<u64>,
    membermask: &WarpValue<u64>,
    active: WarpMask,
) -> OpResult<(WarpValue<u64>, WarpMask)> {
    warp::shfl_sync(mode, src, lane, clamp, membermask, active)
}

#[inline]
pub fn redux(op: ReduxOp, ty: Ty, src: &WarpValue<u64>, members: WarpMask) -> OpResult<u64> {
    warp::redux(op, ty, src, members)
}

/// The 128-byte encoding is NumSim's own; hardware's CUtensorMap is opaque.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct TensorMapDesc {
    pub global_address: u64,
    pub rank: u8,
    pub elem: Option<Dtype>,
    pub global_dim: [u64; 5],
    pub global_stride: [u64; 5],
    pub box_dim: [u32; 5],
    pub element_stride: [u32; 5],
    /// PTX `interleave_layout` encoding.
    pub interleave: u8,
    /// `CUtensorMapSwizzle` numbering, plus 7 = 96B (sm_103a
    /// `tensormap.replace.swizzle_mode` 4), a NumSim extension.
    pub swizzle: u8,
    pub l2_promotion: u8,
    /// PTX `fill_mode` encoding.
    pub oob_fill: u8,
    /// `tensormap.replace.swizzle_atomicity` numbering, except that 0 keeps
    /// the atomicity `swizzle` implies.
    pub swizzle_atomicity: u8,
    /// `cuTensorMapEncodeIm2col` corners per spatial dim, D, H, W order.
    pub im2col: Option<TensorMapIm2col>,
    /// E2M1 shared layout `CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B` (padded)
    /// instead of `16U4_ALIGN8B` (packed).
    pub fp4_padded: bool,
    /// `CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ` / `TFLOAT32_FTZ`
    /// (`tensormap.replace .elemtype` 8 / 12). Copies move the same bytes.
    pub elem_ftz: bool,
}

impl TensorMapDesc {
    pub const BYTES: usize = 128;
    pub fn try_encode(&self) -> OpResult<[u8; 128]> {
        tma::try_encode(self)
    }
    /// Unencodable maps encode as all zeros, which [`Self::decode`] rejects,
    /// so every use fails closed.
    pub fn encode(&self) -> [u8; 128] {
        tma::encode(self)
    }
    pub fn decode(bytes: &[u8; 128]) -> OpResult<TensorMapDesc> {
        tma::decode(bytes)
    }
    pub fn global_footprint(&self) -> OpResult<(u64, bool)> {
        tma::global_footprint(self)
    }
    pub fn replace(&mut self, field: TmapField, ord: Option<u8>, value: u64) -> OpResult {
        tma::replace(self, field, ord, value)
    }
    pub fn apply_overrides(
        &mut self,
        overrides: &[(TmapField, Option<u8>, u64)],
        coords: &[i64],
        accessible: &dyn Fn(u64, u64) -> bool,
    ) -> OpResult {
        tma::apply_overrides(self, overrides, coords, accessible)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TmaFill {
    #[default]
    Zero,
    /// `CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA`: every 16 bits of an
    /// OOB element read as the PTX OOB NaN `0x7ff7`.
    NanRequestZeroFma,
}

/// Global spans are virtual addresses, smem spans window offsets. `global`
/// and `smem` pair byte-for-byte in concatenation order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TmaPlan {
    pub global: Vec<crate::arena::ByteSpan>,
    pub smem: Vec<crate::arena::ByteSpan>,
    pub smem_oob_fill: Vec<crate::arena::ByteSpan>,
    /// Transaction bytes (`complete_tx`; the full box for loads).
    pub bytes: u64,
    pub fill: TmaFill,
    /// Repeated over each `smem_oob_fill` span from its first byte, so spans
    /// must start on element boundaries.
    pub fill_pattern: Vec<u8>,
    /// Load of a TF32 map: copied elements (not the OOB fill) are rounded
    /// f32 -> tf32 on landing.
    pub tf32_round: bool,
    /// Store of a sub-byte map: masked partial-byte global writes, applied
    /// after the byte spans.
    pub global_bits: Vec<TmaBitFragment>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TmaBitFragment {
    pub global: u64,
    pub smem: u64,
    pub source_shift: u8,
    pub target_shift: u8,
    pub mask: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TmaPlanDir {
    #[default]
    Load,
    Store,
}

/// `coords` innermost first (gather4/scatter4: `[col, row0..row3]`).
pub fn tma_plan_dir(
    map: &TensorMapDesc,
    dir: TmaPlanDir,
    mode: crate::program::TmaMode,
    coords: &[i64],
    im2col_offsets: &[i64],
    smem_offset: u64,
) -> OpResult<TmaPlan> {
    tma::plan(map, dir, mode, coords, im2col_offsets, smem_offset)
}

/// Prefetch only affects cache residency, so only the rank is checked: a
/// map no transfer can use (e.g. a swizzled 16B interleave) still prefetches.
pub fn tma_prefetch_check(map: &TensorMapDesc, mode: crate::program::TmaMode, coords: &[i64]) -> OpResult {
    let rank = match mode {
        crate::program::TmaMode::TileGather4 if coords.len() == 5 => 2,
        _ => coords.len(),
    };
    if usize::from(map.rank) != rank {
        return Err(OpError::invalid(format!(
            "cp.async.bulk.prefetch.tensor rank specialization {rank} does not match descriptor rank {}",
            map.rank
        )));
    }
    Ok(())
}

pub fn tma_tf32_round(bits: u32) -> u32 {
    numsim_oplib::tma::tma_f32_to_tf32(f32::from_bits(bits)).to_bits()
}

/// The PTX `cp.reduce.async.bulk.tensor` `.redOp` x element type table.
pub fn tma_reduce_valid(op: crate::program::AtomOp, dtype: Dtype) -> OpResult<()> {
    use crate::program::AtomOp as A;
    use Dtype as D;
    let ok = match op {
        A::Add => matches!(dtype, D::U32 | D::S32 | D::U64 | D::F32 | D::TF32 | D::F16 | D::BF16),
        A::Min | A::Max => matches!(dtype, D::U32 | D::S32 | D::U64 | D::S64 | D::F16 | D::BF16),
        A::Inc | A::Dec => dtype == D::U32,
        A::And | A::Or | A::Xor => matches!(dtype.bits(), 32 | 64),
        A::Exch | A::Cas => false,
    };
    if ok {
        Ok(())
    } else {
        Err(OpError::invalid(format!(
            "cp.reduce.async.bulk.tensor operation {op:?} is invalid for TensorMap dtype {dtype:?}"
        )))
    }
}

/// PTX 9.7.9.25.4: the size is a positive multiple of 16 and both addresses
/// are 16-byte aligned.
pub fn bulk_copy_layout(size: u64, src: u64, dst: u64, lane: usize, reduce: bool) -> OpResult<()> {
    let operation = if reduce { "cp.reduce.async.bulk" } else { "cp.async.bulk" };
    let size = i64::try_from(size).unwrap_or(i64::MAX);
    numsim_oplib::tma::bulk_byte_len(size, lane, operation)?;
    numsim_oplib::tma::validate_bulk_alignment(src as usize, dst as usize, lane, operation)
}

pub fn tcgen_mma_check_declared(kind: crate::program::TcMmaKind, idesc: u32, declared: [u16; 3]) -> OpResult<()> {
    use crate::program::TcMmaKind as K;
    use numsim_oplib::tcgen05::instr_desc::{check_declared_shape, IdescFamily, MmaShape};
    let family = match kind {
        K::F16 => IdescFamily::Dense { k: 16 },
        K::Tf32 => IdescFamily::Dense { k: 8 },
        K::F8f6f4 | K::I8 | K::Ti16 => IdescFamily::Dense { k: 32 },
        K::MxF8f6f4 => IdescFamily::Mxf8f6f4,
        K::MxF4 | K::MxF4Nvf4 => IdescFamily::Mxf4,
    };
    let [m, n, k] = declared.map(usize::from);
    check_declared_shape(idesc, family, MmaShape { m, n, k })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct InstrDesc {
    pub m: u16,
    pub n: u16,
    pub a: Option<Dtype>,
    pub b: Option<Dtype>,
    pub d: Option<Dtype>,
    pub a_major_mn: bool,
    pub b_major_mn: bool,
    pub negate_a: bool,
    pub negate_b: bool,
    pub sparse: bool,
    pub max_shift: u8,
    pub scale_type: Option<Dtype>,
}

pub fn decode_instr_desc_for(idesc: u32, kind: crate::program::TcMmaKind, cta_group: u8) -> OpResult<InstrDesc> {
    tc::decode_instr_desc_for(idesc, kind, cta_group)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TcMmaOptions {
    pub arch: TcArch,
    /// `kind::i8` with the `.ti16` (s1z4m11) operand spelling.
    pub ti16: bool,
    /// TMEM address (taddr, `lane << 16 | column`) of the `.lut_b` lookup
    /// table (f8f6f4 / mxf8f6f4).
    pub lut_b: Option<u32>,
}

pub type TcSmemRead<'a> = &'a dyn Fn(u32, u32, &mut [u8]) -> OpResult;
pub type TcTmemRead<'a> = &'a dyn Fn(u32, u32, u32, &mut [u8]) -> OpResult;
pub type TcTmemWrite<'a> = &'a mut dyn FnMut(u32, u32, u32, &[u8]) -> OpResult;

/// `cta` indexes the issuing group: 0 for `cta_group::1`, 0/1 = even/odd CTA
/// of the pair for `cta_group::2`. Callbacks are `smem(cta, addr, buf)`,
/// `tmem_read(cta, lane, col, buf)` and `tmem_write(cta, lane, col, bytes)`;
/// a TMEM buffer covers consecutive 4-byte columns of one lane. `.ashift`
/// also shifts A's TMEM rows through `tmem_write`. Collector qualifiers do
/// not change numerics.
pub fn tc_mma_ctas(
    payload: &crate::sync::completion::TcgenMmaPayload,
    options: &TcMmaOptions,
    smem: TcSmemRead<'_>,
    tmem_read: TcTmemRead<'_>,
    tmem_write: TcTmemWrite<'_>,
    io: Option<&TcMmaIo<'_>>,
) -> OpResult {
    tc::tc_mma_ctas(payload, options, smem, tmem_read, tmem_write, io)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TcSpace {
    Shared,
    Tmem,
}

/// Built only for allocations that are neither overlaid nor metadata-only.
pub struct TcWindow<'b> {
    pub bytes: std::cell::Ref<'b, [u8]>,
    pub valid: std::cell::Ref<'b, crate::arena::BitSet>,
}

impl TcWindow<'_> {
    #[inline]
    pub fn try_read(&self, offset: u64, out: &mut [u8]) -> bool {
        let len = out.len() as u64;
        let Some(end) = offset.checked_add(len) else { return false };
        if end > self.bytes.len() as u64 || self.valid.first_clear(offset, len).is_some() {
            return false;
        }
        let source = &self.bytes[offset as usize..end as usize];
        // Fixed-size copies avoid the variable-length `memcpy` call (perf).
        match out.len() {
            4 => copy_fixed::<4>(source, out),
            8 => copy_fixed::<8>(source, out),
            16 => copy_fixed::<16>(source, out),
            32 => copy_fixed::<32>(source, out),
            64 => copy_fixed::<64>(source, out),
            _ => out.copy_from_slice(source),
        }
        true
    }
}

#[inline(always)]
fn copy_fixed<const N: usize>(source: &[u8], out: &mut [u8]) {
    let source: &[u8; N] = source.try_into().expect("window piece length");
    let out: &mut [u8; N] = out.try_into().expect("window piece length");
    *out = *source;
}

pub type TcWindowReads = Vec<(TcSpace, u32, u64, u64)>;

/// A piece not in bounds and fully valid goes to the callback, so validity
/// policy, uninitialized-read notes and errors stay the callbacks'. Windows
/// are dropped before the first TMEM write, which needs the arena borrows.
pub struct TcMmaIo<'b> {
    pub windows: std::cell::RefCell<Option<[[Option<TcWindow<'b>>; 2]; 2]>>,
    /// Window-served reads only: callback-served pieces record themselves.
    pub reads: Option<&'b std::cell::RefCell<TcWindowReads>>,
}

impl TcMmaIo<'_> {
    #[inline]
    pub(crate) fn try_read(&self, space: TcSpace, cta: u32, offset: u64, out: &mut [u8]) -> bool {
        let windows = self.windows.borrow();
        let Some(windows) = windows.as_ref() else { return false };
        let Some(Some(window)) = windows[space as usize].get(cta as usize) else { return false };
        if !window.try_read(offset, out) {
            return false;
        }
        if let Some(reads) = self.reads {
            reads.borrow_mut().push((space, cta, offset, out.len() as u64));
        }
        true
    }

    /// Borrows the window set once for a run of pieces (perf). `f` must serve
    /// each piece exactly as [`Self::try_read`] would and record
    /// window-served pieces itself.
    #[inline]
    pub(crate) fn with_window<R>(
        &self,
        space: TcSpace,
        cta: u32,
        f: impl FnOnce(Option<&TcWindow<'_>>, Option<&std::cell::RefCell<TcWindowReads>>) -> R,
    ) -> R {
        let windows = self.windows.borrow();
        let window = windows.as_ref().and_then(|w| w[space as usize].get(cta as usize)).and_then(Option::as_ref);
        f(window, self.reads)
    }

    #[inline]
    pub(crate) fn release(&self) {
        if self.windows.borrow().is_some() {
            self.windows.borrow_mut().take();
        }
    }
}

pub fn tc_collector_transition(
    state: u8,
    collector_a: crate::program::CollectorOp,
    collector_b: crate::program::CollectorOp,
    b_buffer: u8,
) -> OpResult<u8> {
    tc::collector_transition(state, collector_a, collector_b, b_buffer)
}

mod mem;

pub use mem::{
    ldmatrix_fragments, ldmatrix_plan, stmatrix_plan, stmatrix_writes, tcgen_cp_decode, tcgen_cp_plan,
    tcgen_ld_reduce, tcgen_ld_spcompress, tcgen_ldst_map, tcgen_ldst_registers, LdMatrixPlan, StMatrixPlan,
    TcgenCellRun, TcgenCpPlan, TcgenCpWord, TcgenLdRed, TcgenLdstMap, TcgenLdstPiece,
};
