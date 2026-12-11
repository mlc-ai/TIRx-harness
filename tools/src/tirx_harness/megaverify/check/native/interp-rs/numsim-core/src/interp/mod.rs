//! Instruction semantics live in the [`handlers`] family modules only.
//!
//! # Rules for handlers
//!
//! * `Flow::Blocked(r)` leaves `pc` unchanged; the scheduler re-runs the
//!   same instruction later. A handler whose instruction has a registration
//!   half (named/cluster barrier arrive, mbarrier wait on a token) stores the
//!   token in `WarpState::resume` before blocking and consumes it (sets
//!   `None`) when it finally completes, so a retry never re-registers.
//! * A polling handler that observes "not yet" (`try_wait` false,
//!   `test_wait` false) calls [`ExecCtx::note_failed_poll`]: spin parking
//!   at `LoopEnd` (`handlers::control::loop_end`) depends on it.
//! * Touch the [`Arena`] lane by lane in lane order and emit the
//!   `observe::Access`es after the effect. Async data effects are
//!   `AsyncOp`s per issuing thread that the scheduler lands later.

pub mod aux;
pub mod handlers;
pub(crate) mod support;

pub use aux::LaunchAux;

use crate::arena::{AllocId, Arena, View};
use crate::observe::{AccessSeq, Actor, CtaId, LoopFrame, Observer, WarpId};
use crate::semantics::{OpErrorKind, PtxFn};
use crate::program::{LaunchShape, Operand, Pc, Program, Reg};
use crate::sched::RunConfig;
use crate::site::SiteId;
use crate::sync::{ResourceId, SyncError, SyncTable};
use crate::value::{RegFile, WarpMask, WarpValue};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameKind {
    Then,
    Else,
    Loop { begin: Pc, iteration: u64, broken: WarpMask, continued: WarpMask, outer: PollState, spin: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskFrame {
    pub kind: FrameKind,
    pub origin: Pc,
    pub entry: WarpMask,
    pub taken: WarpMask,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarpStatus {
    Running,
    Blocked(ResourceId),
    Exited,
    Trapped,
    Errored,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PollState {
    pub failed_on: Option<ResourceId>,
    /// Unused: the scheduler retries parked warps every round. A skip keyed
    /// on resource versions would have to wait on all of them (a loop
    /// polling `A || B` waits on both).
    pub also: [Option<ResourceId>; 3],
    pub overflow: bool,
    pub progressed: bool,
}

#[derive(Clone, Debug)]
pub struct WarpState {
    pub id: WarpId,
    pub cta: CtaId,
    pub warp_in_cta: u32,
    pub pc: Pc,
    pub regs: RegFile,
    pub active: WarpMask,
    pub live: WarpMask,
    pub frames: Vec<MaskFrame>,
    pub status: WarpStatus,
    pub resume: Option<u64>,
    pub poll: PollState,
    /// Retrying a parked poll loop: the iteration runs whole (to its `LoopEnd` or its first progress) whatever the
    /// quantum, so that the warp ends every scheduler round parked as it would with a quantum longer than the loop.
    pub retrying: bool,
    pub epoch: u64,
    pub sync_seq: u32,
    pub steps: u64,
    pub local: Option<AllocId>,
    pub regbuf: Option<AllocId>,
    pub suspended: Vec<Suspension>,
    pub spin_memo: Option<Box<SpinMemo>>,
    pub pending_slots: usize,
    pub blocked_wait: Option<Box<BlockedWait>>,
    pub marker: Option<Box<crate::observe::MarkerEvent>>,
}

/// A blocked wait whose retry would block again with no effect besides the
/// per-instruction counters, so the scheduler applies those
/// ([`WarpState::repeat_blocked_wait`]) instead of re-executing. Record one
/// only where the blocked retry is a function of the warp and the recorded
/// state (blocked attempts deliver no observer event):
/// - `mbar_wait` with every retried lane on one mbarrier and one phase
///   command and no lane latched, and a named-barrier `Resume`: a blocked
///   `SyncTable::step` commits nothing, or only the mbarrier `armed` flag;
/// - `wait_until` that accepted no lane and declared nothing: `reads` are
///   what it read, in order (the lanes' words, then the predicate's reads),
///   re-read in that order so a shard's read tracking matches the retry's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockedWait {
    pub epoch: u64,
    pub pc: Pc,
    pub res: crate::sync::ResourceId,
    pub state: Option<crate::sync::Resource>,
    pub reads: Vec<(AllocId, crate::arena::ByteSpan)>,
    pub bytes: Vec<u8>,
}

/// Call only from the handlers [`BlockedWait`] lists, after the blocked step.
pub fn note_repeatable_block(ctx: &mut ExecCtx<'_>, res: crate::sync::ResourceId) {
    let Some(st) = ctx.sync.get(res) else { return };
    let (epoch, pc) = (ctx.warp.epoch, ctx.warp.pc);
    match ctx.warp.blocked_wait.as_deref_mut() {
        Some(b) => {
            b.epoch = epoch;
            b.pc = pc;
            b.res = res;
            match b.state.as_mut() {
                Some(s) => s.clone_from(st),
                None => b.state = Some(st.clone()),
            }
            b.reads.clear();
            b.bytes.clear();
        }
        None => ctx.warp.blocked_wait = Some(Box::new(BlockedWait { epoch, pc, res, state: Some(st.clone()), reads: Vec::new(), bytes: Vec::new() })),
    }
}

pub fn note_repeatable_word_wait(
    ctx: &mut ExecCtx<'_>,
    res: crate::sync::ResourceId,
    words: impl Iterator<Item = (AllocId, crate::arena::ByteSpan, u64)>,
    reads: &[(AllocId, crate::arena::ByteSpan)],
) {
    let (epoch, pc) = (ctx.warp.epoch, ctx.warp.pc);
    let mut b = ctx.warp.blocked_wait.take().unwrap_or_else(|| Box::new(BlockedWait { epoch, pc, res, state: None, reads: Vec::new(), bytes: Vec::new() }));
    b.epoch = epoch;
    b.pc = pc;
    b.res = res;
    b.state = None;
    b.reads.clear();
    b.bytes.clear();
    for (a, sp, v) in words {
        b.reads.push((a, sp));
        b.bytes.extend_from_slice(&v.to_le_bytes()[..sp.len as usize]);
    }
    for &(a, sp) in reads {
        let v = support::whole(ctx.arena, a);
        let at = b.bytes.len();
        b.bytes.resize(at + sp.len as usize, 0);
        if ctx.arena.read(v, &[sp], &mut b.bytes[at..]).is_err() {
            return;
        }
        b.reads.push((a, sp));
    }
    ctx.warp.blocked_wait = Some(b);
}

/// Lets [`WarpState::spin_hash`] re-hash only the slots written since the
/// last call: a kernel's register file can be megabytes per warp.
#[derive(Clone, Debug, Default)]
pub struct SpinMemo {
    slot: Vec<u64>,
    total: u64,
    dirty: Vec<u32>,
    marked: Vec<u64>,
}

impl SpinMemo {
    #[inline]
    fn mark(&mut self, s: u32) {
        let (w, b) = ((s / 64) as usize, s % 64);
        if let Some(x) = self.marked.get_mut(w) {
            if *x >> b & 1 == 0 {
                *x |= 1 << b;
                self.dirty.push(s);
            }
        }
    }
}

#[inline]
fn slot_hash(i: u32, v: &WarpValue<u64>) -> u64 {
    const K: u64 = 0x5851_f42d_4c95_7f2d;
    let seed = 0xcbf2_9ce4_8422_2325 ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut acc: [u64; 4] = std::array::from_fn(|k| seed.wrapping_add(k as u64));
    for chunk in v.as_chunks::<4>().0 {
        for (a, &x) in acc.iter_mut().zip(chunk) {
            *a = (a.rotate_left(5) ^ x).wrapping_mul(K);
        }
    }
    let mut h = seed;
    for a in acc {
        h = (h.rotate_left(5) ^ a).wrapping_mul(K);
    }
    splitmix(h)
}

#[inline]
fn splitmix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub const DEFER_REGS_BYTES: usize = 128 << 10;

/// Not `RegFile::new`, which builds the file slot by slot (`vec!` only uses
/// a zeroed allocation for arrays of at most 16 elements); `calloc` zeroes
/// it in bulk (or maps fresh zero pages for large files).
fn zeroed_regs(n: usize) -> RegFile {
    if n == 0 {
        return RegFile { regs: Vec::new() };
    }
    let layout = std::alloc::Layout::array::<WarpValue<u64>>(n).expect("register file size");
    // SAFETY: `layout` is the layout of `[WarpValue<u64>; n]` (n > 0); the
    // memory comes from the global allocator, all-zero bytes are a valid
    // `[u64; 32]`, and length == capacity == n.
    unsafe {
        let p = std::alloc::alloc_zeroed(layout) as *mut WarpValue<u64>;
        if p.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        RegFile { regs: Vec::from_raw_parts(p, n, n) }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Suspension {
    pub depth: usize,
    pub pc: Pc,
    pub active: WarpMask,
    pub frames: Vec<MaskFrame>,
    pub resume: Option<u64>,
    pub poll: PollState,
    pub res: ResourceId,
}

impl PollState {
    #[inline]
    pub fn note(&mut self, r: ResourceId) {
        match self.failed_on {
            None => self.failed_on = Some(r),
            Some(f) if f == r => {}
            Some(_) => {
                if !self.also.contains(&Some(r)) {
                    match self.also.iter_mut().find(|x| x.is_none()) {
                        Some(slot) => *slot = Some(r),
                        None => self.overflow = true,
                    }
                }
            }
        }
    }

    pub fn merge(&mut self, other: &PollState) {
        self.progressed |= other.progressed;
        self.overflow |= other.overflow;
        for r in std::iter::once(other.failed_on).chain(other.also.iter().copied()).flatten() {
            self.note(r);
        }
    }
}

impl WarpState {
    /// Hash of the state a loop iteration can depend on (registers and
    /// masks); equal hashes at consecutive poll-only `LoopEnd`s mean the
    /// next iteration repeats unless memory or sync state changes.
    pub fn spin_hash(&mut self) -> u64 {
        let n = self.regs.regs.len();
        let m = self.spin_memo.get_or_insert_with(Default::default);
        if m.slot.len() != n {
            m.slot = self.regs.regs.iter().enumerate().map(|(i, v)| slot_hash(i as u32, v)).collect();
            m.total = m.slot.iter().fold(0u64, |a, &h| a.wrapping_add(h));
            m.marked = vec![0; n.div_ceil(64)];
            m.dirty.clear();
        } else {
            for &s in &m.dirty {
                let i = s as usize;
                let h = slot_hash(s, &self.regs.regs[i]);
                m.total = m.total.wrapping_sub(m.slot[i]).wrapping_add(h);
                m.slot[i] = h;
                m.marked[i / 64] = 0;
            }
            m.dirty.clear();
        }
        let h = Self::spin_finish(m.total, self.spin_masks());
        debug_assert_eq!(h, self.spin_hash_uncached(), "spin_hash: a register write bypassed WarpState::reg_mut");
        h
    }

    fn spin_masks(&self) -> u64 {
        (self.active.bits() as u64) << 32 | self.live.bits() as u64
    }

    fn spin_finish(total: u64, masks: u64) -> u64 {
        splitmix(total ^ splitmix(masks ^ 0x2545_f491_4f6c_dd1d)) | 1
    }

    pub fn spin_hash_uncached(&self) -> u64 {
        let total = self.regs.regs.iter().enumerate().fold(0u64, |a, (i, v)| a.wrapping_add(slot_hash(i as u32, v)));
        Self::spin_finish(total, self.spin_masks())
    }

    /// Every register write goes through this or [`WarpState::reg_write_raw`]
    /// (they mark the slot for [`WarpState::spin_hash`]).
    #[inline]
    pub fn reg_mut(&mut self, s: u32) -> &mut WarpValue<u64> {
        if let Some(m) = &mut self.spin_memo {
            m.mark(s);
        }
        self.regs.get_mut(s)
    }

    #[inline]
    pub fn reg_write_raw(&mut self, s: u32, v: &WarpValue<u64>, mask: WarpMask) {
        if let Some(m) = &mut self.spin_memo {
            m.mark(s);
        }
        self.regs.write_raw(s, v, mask);
    }

    pub fn new(id: WarpId, cta: CtaId, warp_in_cta: u32, nslots: usize, live: WarpMask) -> WarpState {
        WarpState {
            id,
            cta,
            warp_in_cta,
            pc: Pc(0),
            regs: zeroed_regs(nslots),
            active: live,
            live,
            frames: Vec::new(),
            status: WarpStatus::Running,
            resume: None,
            poll: PollState::default(),
            retrying: false,
            epoch: 0,
            sync_seq: 0,
            steps: 0,
            local: None,
            regbuf: None,
            suspended: Vec::new(),
            spin_memo: None,
            pending_slots: 0,
            blocked_wait: None,
            marker: None,
        }
    }

    pub fn blocked_wait_repeats(&self, sync: &crate::sync::SyncTable, arena: &Arena) -> bool {
        let Some(b) = self.blocked_wait.as_deref() else { return false };
        if b.epoch != self.epoch || b.pc != self.pc || self.status != WarpStatus::Blocked(b.res) || !self.suspended.is_empty() {
            return false;
        }
        if let Some(st) = &b.state {
            if sync.get(b.res) != Some(st) {
                return false;
            }
        }
        // Re-read in the retry's order (see `BlockedWait`).
        let mut small = [0u8; 64];
        let mut big = Vec::new();
        let mut at = 0usize;
        for &(a, sp) in &b.reads {
            let v = support::whole(arena, a);
            let n = sp.len as usize;
            let buf: &mut [u8] = if n <= small.len() {
                &mut small[..n]
            } else {
                big.resize(n, 0);
                &mut big[..]
            };
            if arena.read(v, &[sp], buf).is_err() || buf[..] != b.bytes[at..at + n] || arena.first_invalid(v, sp).is_some() {
                return false;
            }
            at += n;
        }
        true
    }

    /// The caller counts the instruction.
    pub fn repeat_blocked_wait(&mut self) {
        self.steps += 1;
        self.epoch += 1;
        if let Some(b) = self.blocked_wait.as_deref_mut() {
            b.epoch = self.epoch;
        }
    }

    /// A large register file is zeroed by the warp's first [`step_warp`] on
    /// whichever worker runs it, not at admission on the scheduler thread (a
    /// Mega MoE launch admits 2,368 warps of ~910 KiB each at once). Smaller
    /// files stay eager: zeroed at admission they come from fresh heap whose
    /// untouched pages are never faulted, which first-step zeroing loses
    /// (measured 5x slower on rmsnorm).
    pub fn new_deferred(id: WarpId, cta: CtaId, warp_in_cta: u32, nslots: usize, live: WarpMask) -> WarpState {
        if nslots * std::mem::size_of::<WarpValue<u64>>() < DEFER_REGS_BYTES {
            return WarpState::new(id, cta, warp_in_cta, nslots, live);
        }
        let mut w = WarpState::new(id, cta, warp_in_cta, 0, live);
        w.pending_slots = nslots;
        w
    }

    /// Registers are only read by executing the warp (`step_warp`), which
    /// calls this first.
    #[inline]
    pub fn materialize_regs(&mut self) {
        if self.pending_slots != 0 {
            self.regs = zeroed_regs(std::mem::take(&mut self.pending_slots));
        }
    }

    pub fn loop_frames(&self, program: &Program) -> Vec<LoopFrame> {
        self.frames
            .iter()
            .filter_map(|f| match f.kind {
                FrameKind::Loop { begin, iteration, .. } => {
                    Some(LoopFrame { site: program.site_of(begin), iteration })
                }
                _ => None,
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    Next,
    Jump(Pc),
    Yield(Pc),
    Blocked(ResourceId),
    Exit,
}

#[derive(Clone, Debug, PartialEq)]
pub enum StepResult {
    Continue,
    Yield,
    Blocked(ResourceId),
    Exit,
    Error(ExecError),
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExecErrorKind {
    OutOfBounds,
    Uninit,
    Misaligned,
    BadAddress,
    Protocol(SyncError),
    /// `Unsupported` -> incomplete, `Invalid` -> kernel error.
    Op(OpErrorKind),
    Trap,
    Unsupported,
    Divergence,
    /// A warp-collective instruction (`.aligned`, `__syncwarp`/shuffle
    /// membermask, `setmaxnreg`, `grid.sync`, ...) executed by an illegal
    /// subset of the warp. `Divergence` stays for non-uniform operands.
    WarpCollectiveDivergence,
    /// Loop / step budget exhausted (incomplete, never success).
    Budget,
    Internal,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExecError {
    pub kind: ExecErrorKind,
    pub kernel: u32,
    pub warp: WarpId,
    pub pc: Pc,
    pub site: SiteId,
    pub lanes: WarpMask,
    pub message: String,
    pub attrs: std::collections::BTreeMap<String, serde_json::Value>,
}

impl fmt::Display for ExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} at {} (warp {}, {}): {}", self.kind, self.site, self.warp.0, self.pc, self.message)
    }
}

impl std::error::Error for ExecError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufBinding {
    View(View),
    SharedWindow { offset: u32, len: u64 },
    Local { offset: u64, per_lane: u64 },
    Reg { offset: u64, per_lane: u64 },
    Tmem { base_col: u32, cols: u32, base_reg: Option<Reg> },
    Unbound,
}

#[derive(Clone, Debug)]
pub struct CtaCtx {
    pub id: CtaId,
    pub ctaid: [u32; 3],
    pub cluster: u32,
    pub rank_in_cluster: u32,
    pub cluster_ctas: Vec<CtaId>,
    pub cluster_smem: Vec<AllocId>,
    pub cluster_tmem: Vec<AllocId>,
    pub smem: AllocId,
    pub tmem: AllocId,
    pub params: AllocId,
}

#[derive(Clone, Debug, Default)]
pub struct LaunchCounters {
    pub next_access: u64,
    pub instrs: u64,
    pub progress: u64,
}

impl LaunchCounters {
    pub fn next_access_seq(&mut self) -> AccessSeq {
        let s = AccessSeq(self.next_access);
        self.next_access += 1;
        s
    }
}

#[derive(Clone)]
pub struct OpVariant {
    pub dst_tys: Vec<crate::dtype::Ty>,
    pub src_tys: Vec<crate::dtype::Ty>,
    pub f: PtxFn,
    pub error: Option<String>,
}

pub struct Loaded {
    pub slots: Vec<u32>,
    pub ops: Vec<PtxFn>,
    pub op_errors: Vec<Option<String>>,
    pub op_variants: Vec<Vec<OpVariant>>,
    pub progress: Vec<bool>,
    pub exit_only: Vec<bool>,
    pub param_offsets: Vec<u64>,
    pub param_bytes: u64,
    pub local_per_lane: u64,
    pub reg_per_lane: u64,
    pub uses_cluster_barrier: bool,
    pub uses_setmaxnreg: bool,
    pub uses_tmem: bool,
    pub op_effects: Vec<OpEffect>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpEffect {
    None,
    ValidGlobalAddr,
    BulkGroupOp,
}

impl Loaded {
    pub fn new(program: &Program) -> Loaded {
        use crate::program::{Instr, ParamKind};
        let slots = program.reg_slot_offsets();
        // Resolve once per operand-type signature, not once per op name: an
        // op key can be used with different register types (e.g.
        // `cvt.s8.s8` into an s8 and into an s32 register).
        type Sig = (Vec<crate::dtype::Ty>, Vec<crate::dtype::Ty>);
        let mut sigs: Vec<Vec<Sig>> = vec![Vec::new(); program.ops.len()];
        let ty_of = |o: &Operand| match o {
            Operand::Reg(r) => program.regs[r.0 as usize].ty,
            Operand::Const(c) => program.consts[c.0 as usize].ty,
        };
        for ins in &program.code {
            if let Instr::Ptx { op, dsts, srcs, .. } = ins {
                let sig: Sig = (dsts.iter().map(|d| program.regs[d.0 as usize].ty).collect(), srcs.iter().map(ty_of).collect());
                let v = &mut sigs[op.0 as usize];
                if !v.contains(&sig) {
                    v.push(sig);
                }
            }
        }
        let resolve = |key: &crate::program::OpKey, (d, s): &Sig| -> (PtxFn, Option<String>) {
            match crate::semantics::resolve_ptx(key, d, s) {
                Ok(f) => (f, None),
                Err(e) => (PtxFn::new(support::unresolved_ptx), Some(e.message)),
            }
        };
        let mut ops: Vec<PtxFn> = Vec::with_capacity(program.ops.len());
        let mut op_errors = Vec::with_capacity(program.ops.len());
        let mut op_variants = Vec::with_capacity(program.ops.len());
        for (i, key) in program.ops.iter().enumerate() {
            let first = sigs[i].first().cloned().unwrap_or_default();
            let (f, e) = resolve(key, &first);
            ops.push(f);
            op_errors.push(e);
            op_variants.push(if sigs[i].len() > 1 {
                sigs[i].iter().map(|sg| {
                    let (f, e) = resolve(key, sg);
                    OpVariant { dst_tys: sg.0.clone(), src_tys: sg.1.clone(), f, error: e }
                }).collect()
            } else {
                Vec::new()
            });
        }
        let mut param_offsets = Vec::with_capacity(program.host_abi.len());
        let mut off = 0u64;
        for p in &program.host_abi {
            let (size, align) = match p.kind {
                ParamKind::TensorMap => (128, 64),
                _ => (8, 8),
            };
            off = off.div_ceil(align) * align;
            param_offsets.push(off);
            off += size;
        }
        let local_per_lane = per_lane_layout(program, crate::arena::Space::Local, &|_| None).1.div_ceil(16) * 16;
        let reg_per_lane = per_lane_layout(program, crate::arena::Space::Reg, &|_| None).1.div_ceil(16) * 16;
        let has = |f: fn(&Instr) -> bool| program.code.iter().any(f);
        Loaded {
            progress: program.code.iter().map(|i| i.is_progress()).collect(),
            exit_only: exit_only_continuations(&program.code),
            uses_cluster_barrier: has(|i| matches!(i, Instr::ClusterArrive { .. } | Instr::ClusterWait { .. })),
            uses_setmaxnreg: has(|i| matches!(i, Instr::SetMaxNReg { .. })),
            uses_tmem: program.requirements.implicit_tmem
                || program.buffers.iter().any(|b| b.space == crate::arena::Space::Tmem)
                || has(|i| {
                matches!(
                    i,
                    Instr::TcgenAlloc { .. }
                        | Instr::TcgenDealloc { .. }
                        | Instr::TcgenLd(_)
                        | Instr::TcgenSt(_)
                        | Instr::TcgenCp(_)
                        | Instr::TcgenMma(_)
                )
            }),
            op_effects: program
                .ops
                .iter()
                .map(|k| match k.name.as_str() {
                    "tirx.ptx.prefetch_valid_addr" => OpEffect::ValidGlobalAddr,
                    n if n.starts_with("tirx.ptx.applypriority_async_bulk") => OpEffect::BulkGroupOp,
                    _ => OpEffect::None,
                })
                .collect(),
            slots,
            ops,
            op_errors,
            op_variants,
            param_offsets,
            param_bytes: off.div_ceil(8) * 8,
            local_per_lane,
            reg_per_lane,
        }
    }
}

pub(crate) fn per_lane_layout(
    program: &Program,
    space: crate::arena::Space,
    param: &dyn Fn(crate::program::ParamId) -> Option<i64>,
) -> (Vec<(usize, u64)>, u64) {
    let mut offsets = Vec::new();
    let mut end = 0u64;
    for (i, b) in program.buffers.iter().enumerate() {
        if b.space == space && b.view_of.is_none() {
            let len = b.byte_len.as_ref().and_then(|e| e.eval(param)).unwrap_or(0).max(0) as u64;
            let align = (b.align as u64).max(1);
            end = end.div_ceil(align) * align;
            offsets.push((i, end));
            end += len;
        }
    }
    (offsets, end)
}

pub struct ExecCtx<'a> {
    pub program: &'a Program,
    pub loaded: &'a Loaded,
    pub launch: &'a LaunchShape,
    pub config: &'a RunConfig,
    pub warp: &'a mut WarpState,
    pub cta: &'a CtaCtx,
    pub buffers: &'a [BufBinding],
    pub arena: &'a mut Arena,
    pub sync: &'a mut SyncTable,
    pub observer: &'a mut dyn Observer,
    pub observing: bool,
    pub counters: &'a mut LaunchCounters,
    pub aux: &'a mut LaunchAux,
}

impl<'a> ExecCtx<'a> {
    #[inline]
    pub fn pc(&self) -> Pc {
        self.warp.pc
    }
    #[inline]
    pub fn site(&self) -> SiteId {
        self.program.site_of(self.warp.pc)
    }
    #[inline]
    pub fn active(&self) -> WarpMask {
        self.warp.active
    }
    #[inline]
    pub fn slot(&self, r: Reg) -> u32 {
        self.loaded.slots[r.0 as usize]
    }
    #[inline]
    pub fn reg_slot(&self, r: Reg, i: u32) -> &WarpValue<u64> {
        self.warp.regs.get(self.slot(r) + i)
    }
    #[inline]
    pub fn read_slot(&self, o: Operand, i: u32) -> WarpValue<u64> {
        match o {
            Operand::Reg(r) => *self.reg_slot(r, i),
            Operand::Const(c) => {
                let k = self.program.consts[c.0 as usize].bits;
                let w = match i {
                    0 => k as u64,
                    1 => (k >> 64) as u64,
                    _ => 0,
                };
                [w; 32]
            }
        }
    }
    #[inline]
    pub fn read(&self, o: Operand) -> WarpValue<u64> {
        self.read_slot(o, 0)
    }
    #[inline]
    pub fn write_slot(&mut self, r: Reg, i: u32, v: &WarpValue<u64>) {
        let m = self.warp.active;
        let s = self.slot(r) + i;
        self.warp.reg_write_raw(s, v, m);
    }
    #[inline]
    pub fn write(&mut self, r: Reg, v: &WarpValue<u64>) {
        self.write_slot(r, 0, v);
    }
    #[inline]
    pub fn actor(&self) -> Actor {
        Actor::Warp { warp: self.warp.id, epoch: self.warp.epoch }
    }
    pub fn error(&self, kind: ExecErrorKind, message: impl Into<String>) -> ExecError {
        ExecError {
            kind,
            kernel: self.aux.kernel,
            warp: self.warp.id,
            pc: self.warp.pc,
            site: self.site(),
            lanes: self.warp.active,
            message: message.into(),
            attrs: Default::default(),
        }
    }
    #[inline]
    pub fn note_failed_poll(&mut self, r: ResourceId) {
        self.warp.poll.note(r);
    }
}

/// A panic must not unwind into the scheduler's worker threads or the host.
#[inline(always)]
pub fn guard_step(ctx: &mut ExecCtx<'_>, quantum: u32) -> StepResult {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| step_warp(&mut *ctx, quantum))) {
        Ok(r) => r,
        Err(payload) => StepResult::Error(ctx.error(ExecErrorKind::Internal, format!("panic: {}", panic_message(&*payload)))),
    }
}

pub fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "<non-string panic payload>".to_string()
    }
}

#[inline(always)]
pub fn begin_instr(ctx: &mut ExecCtx<'_>) {
    ctx.warp.steps += 1;
    ctx.warp.epoch += 1;
    ctx.counters.instrs += 1;
}

#[inline(always)]
pub fn end_instr(ctx: &mut ExecCtx<'_>, pc: Pc, progress: bool, res: handlers::HResult) -> Option<StepResult> {
    match res {
        Ok(Flow::Next) => {
            if progress {
                ctx.warp.poll.progressed = true;
                ctx.warp.retrying = false;
                ctx.counters.progress += 1;
            }
            ctx.warp.pc = Pc(pc.0 + 1);
            None
        }
        Ok(Flow::Jump(t)) => {
            if progress {
                ctx.warp.poll.progressed = true;
                ctx.warp.retrying = false;
                ctx.counters.progress += 1;
            }
            ctx.warp.pc = t;
            None
        }
        Ok(Flow::Yield(t)) => {
            ctx.warp.pc = t;
            Some(StepResult::Yield)
        }
        Ok(Flow::Blocked(r)) => divergent_switch(ctx, pc, r),
        Ok(Flow::Exit) => Some(StepResult::Exit),
        Err(e) => Some(StepResult::Error(e)),
    }
}

/// Hardware with independent thread scheduling lets the other lanes run
/// while some lanes wait (`if lane == 0: wait(b) else: arrive(b)`); the
/// interpreter emulates that per divergent `If` by suspending the blocked arm
/// and running the complementary one. Arms without an `Else` cannot be
/// interleaved (the other lanes' continuation lies after the `EndIf`); a
/// deadlock involving a divergent warp is reported as incomplete, never as
/// an error.
pub fn divergent_switch(ctx: &mut ExecCtx<'_>, pc: Pc, r: ResourceId) -> Option<StepResult> {
    use crate::program::Instr;
    let w = &mut *ctx.warp;
    for i in (0..w.frames.len()).rev() {
        let f = w.frames[i];
        if !matches!(f.kind, FrameKind::Then | FrameKind::Else) {
            continue;
        }
        if let Some(k) = w.suspended.iter().position(|s| s.depth == i) {
            let other = w.suspended.swap_remove(k);
            let mine = Suspension {
                depth: i,
                pc,
                active: w.active,
                frames: w.frames[i + 1..].to_vec(),
                resume: w.resume.take(),
                poll: std::mem::take(&mut w.poll),
                res: r,
            };
            w.frames.truncate(i + 1);
            w.frames.extend(other.frames);
            w.frames[i].kind = FrameKind::Else;
            w.active = other.active.and(w.live);
            w.resume = other.resume;
            w.poll = other.poll;
            w.pc = other.pc;
            w.suspended.push(mine);
            return Some(StepResult::Blocked(other.res));
        }
        if f.kind == FrameKind::Then {
            let Some(Instr::If { else_pc, end_pc, .. }) = ctx.program.code.get(f.origin.0 as usize) else { continue };
            if else_pc == end_pc {
                continue;
            }
            let mut alive = w.live;
            for g in w.frames[..i].iter().rev() {
                if let FrameKind::Loop { broken, continued, .. } = g.kind {
                    alive = alive.and_not(broken.or(continued));
                    break;
                }
            }
            let else_lanes = f.entry.and_not(f.taken).and(alive);
            if else_lanes.is_empty() {
                continue;
            }
            let mine = Suspension {
                depth: i,
                pc,
                active: w.active,
                frames: w.frames[i + 1..].to_vec(),
                resume: w.resume.take(),
                poll: std::mem::take(&mut w.poll),
                res: r,
            };
            w.suspended.push(mine);
            w.frames.truncate(i + 1);
            w.frames[i].kind = FrameKind::Else;
            w.active = else_lanes;
            w.pc = Pc(else_pc.0 + 1);
            return None;
        }
    }
    Some(StepResult::Blocked(r))
}

/// Lanes parked where nothing but `Exit` remains have nothing left to do:
/// with independent thread scheduling they run ahead and exit while the
/// rest of the warp continues, so `handlers::control` retires them when they
/// park. `griddepcontrol.launch_dependents` counts as nothing because a
/// CTA's exit also triggers it.
pub fn exit_only_continuations(code: &[crate::program::Instr]) -> Vec<bool> {
    use crate::program::Instr;
    let mut out = vec![false; code.len() + 1];
    out[code.len()] = true;
    for pc in (0..code.len()).rev() {
        out[pc] = match &code[pc] {
            Instr::Exit => true,
            Instr::Nop | Instr::EndIf | Instr::GridDepControl { launch_dependents: true } => out[pc + 1],
            Instr::Else { end_pc } => out.get(end_pc.0 as usize).copied().unwrap_or(false),
            _ => false,
        };
    }
    out
}

pub fn is_divergent(w: &WarpState) -> bool {
    w.active != w.live || !w.suspended.is_empty()
}

pub fn fall_off_end(ctx: &mut ExecCtx<'_>) -> StepResult {
    ctx.warp.active = ctx.warp.live;
    match handlers::control::exit(ctx) {
        Ok(_) => StepResult::Exit,
        Err(e) => StepResult::Error(e),
    }
}

pub fn step_warp(ctx: &mut ExecCtx<'_>, quantum: u32) -> StepResult {
    ctx.warp.materialize_regs();
    let program = ctx.program;
    let mut executed = 0;
    while executed < quantum || ctx.warp.retrying {
        executed += 1;
        let pc = ctx.warp.pc;
        let Some(ins) = program.code.get(pc.0 as usize) else {
            return fall_off_end(ctx);
        };
        begin_instr(ctx);
        let res = handlers::dispatch(ctx, ins);
        let progress = ctx.loaded.progress[pc.0 as usize];
        if let Some(r) = end_instr(ctx, pc, progress, res) {
            return r;
        }
    }
    StepResult::Continue
}
