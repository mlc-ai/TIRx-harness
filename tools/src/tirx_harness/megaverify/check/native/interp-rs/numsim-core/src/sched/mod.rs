//! # Determinism
//!
//! A run is a function of (module, inputs, config). Results never depend on
//! the worker count, on which thread ran a partition, or on whether anyone
//! observes; observer streams never depend on the worker count. So async op
//! ids and RNG draws are partition-scoped, and merges and replays follow
//! partition order or replay order, never thread order.
//!
//! # Partitions
//!
//! Each resident cluster is a [`Partition`]: a cluster's CTAs are always
//! co-resident, so cross-CTA effects inside a cluster apply at issue.
//! Launch-wide state (grid sync / cooperative launch, mixed tcgen05
//! `cta_group`s) forces one partition for every CTA. Declared sync words and
//! `wait_until` do not: their launch-wide history is merged after every
//! phase (`merge_words`).
//!
//! # Phases of a round
//!
//! 1. **Parallel.** Each partition runs against a copy-on-write arena shard,
//!    so a cluster sees other clusters' global writes of this round only
//!    from the next round on.
//! 2. **Merge.** Shards merge in partition order (the later partition wins
//!    a byte both wrote); partitions after the first failing one are
//!    discarded. Events replay in an order consistent with what each
//!    partition observed (`Arena::shard_replay_order`). When no such order
//!    exists (a store-buffering outcome), partition order is used and an
//!    `incomplete` diagnostic says the stream is not faithful.
//! 3. **Serial** (main arena, partition order). Global read-modify-writes
//!    and reductions (the merge's last-writer-wins would lose updates) and
//!    CLC claims (launch-wide state) are parked as serial points and re-run
//!    here.
//!
//! # Stalls
//!
//! A round without progress, after force-landing every ready op, is a
//! Deadlock where the stall is proven. Unless `RunConfig::stall_is_deadlock`
//! is set, it is Incomplete where it is not: a blocked warp with a divergent
//! mask (structured SIMT cannot interleave its arms further), or a warp
//! blocked on an explicit-count named barrier of a CTA with exited warps
//! (release by exit is not modeled; count-less named barriers are
//! exit-aware, PTX §9.7.14.7).
//!
//! A warp blocked in one arm of a divergent `If` with an `Else` runs the
//! other arm (`interp::divergent_switch`). Not covered (a `divergent_block`
//! stall): an `If` without an `Else` whose skipped lanes would produce what
//! the blocked lanes wait for, and loop-exit divergence.

mod bind;
mod partition;
mod pool;
mod replay;

pub use bind::{plan_global_addresses, resolve_launch, run, run_with_config, run_with_config_owned};
use bind::write_param;
pub use partition::{MMA_SHARED_A, MMA_SHARED_B};
pub(crate) use partition::{coalesce_sorted, mma_tmem_operands, split_tmem_reads, subtract_spans};
use replay::{Deferred, ForkedReplay, Later};

pub use partition::Partition;
use partition::{sched_error, Env};

use crate::arena::{addr, AllocId, Arena, BitSet, ByteSpan, Init, Owner, Space, ValidityPolicy, View};
use crate::interp::support;
use crate::interp::{BufBinding, CtaCtx, ExecError, ExecErrorKind, LaunchAux, Loaded, WarpState, WarpStatus};
use crate::observe::{Actor, CtaId, LaunchInfo, Observer, ProtocolStatus, SyncEvent, SyncKind, WarpEnd, WarpId};
use crate::semantics::OpErrorKind;
use crate::program::{Instr, LaunchShape, ParamKind, Program};
use crate::report::Finding;
use crate::site::SiteId;
use crate::sync::{async_group, cluster, mbarrier, setmaxnreg, ResourceId, ResourceInit, SyncCmd, SyncError, SyncTable};
use crate::value::WarpMask;
use std::collections::{BTreeMap, HashMap};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CompletionPolicy {
    /// Fire every ready completion at the end of the issuing CTA's slice.
    Eager,
    /// Fire a seeded random subset each round, exercising latency.
    #[default]
    Seeded,
}

#[derive(Clone, Debug)]
pub struct RunConfig {
    pub seed: u64,
    /// Max instructions per warp slice.
    pub quantum: u32,
    /// Max iterations of one loop instance per warp before Incomplete.
    pub loop_budget: u64,
    pub max_rounds: u64,
    pub validity: ValidityPolicy,
    pub completions: CompletionPolicy,
    /// Not read: setmaxnreg uses `sync::setmaxnreg::CTA_REGISTER_POOL`.
    pub reg_pool: u32,
    /// Results and observer streams do not depend on it.
    pub workers: usize,
    /// The sequential reference the partitioned scheduler is tested against.
    pub single_partition: bool,
    /// 0 = all. Clusters are admitted whole.
    pub max_resident_ctas: u32,
    pub ascending_warps: bool,
    /// While a pass over a partition's CTAs made progress, the partition runs
    /// another before the round ends, so a cluster's own pipelines advance
    /// without waiting for the round.
    pub passes: u32,
    /// Resident cluster ids: only these clusters run; `None` = all.
    pub subset: Option<Vec<u32>>,
    /// Results and observer streams do not depend on it. Faster on a
    /// dedicated host; on a shared host pinned threads cannot move off busy
    /// cores.
    pub pin_workers: bool,
    /// The MK checker's rule: any stall is a deadlock, even where this module
    /// would call it incomplete.
    pub stall_is_deadlock: bool,
}

impl Default for RunConfig {
    fn default() -> RunConfig {
        RunConfig {
            seed: 0,
            quantum: 256,
            loop_budget: 1 << 24,
            max_rounds: 1 << 32,
            validity: ValidityPolicy::ZeroAndReport,
            completions: CompletionPolicy::Seeded,
            reg_pool: 65536,
            workers: 1,
            single_partition: false,
            ascending_warps: false,
            passes: 1,
            max_resident_ctas: 1024,
            subset: None,
            pin_workers: false,
            stall_is_deadlock: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArgValue {
    /// `valid = None` = all bytes valid.
    Buffer { bytes: Vec<u8>, valid: Option<BitSet> },
    Scalar(u64),
    TensorMap(Vec<u8>),
    /// `desc.global_address` is replaced at bind time by the engine's
    /// address of `base` + `offset`.
    TensorMapOf { base: String, offset: u64, desc: crate::semantics::TensorMapDesc },
    Pointer { target: String, offset: u64 },
    /// Parameters bound to overlapping host memory share one allocation, so
    /// writes through one name are visible through the other and checkers
    /// see the aliasing.
    View { target: String, offset: u64, len: u64 },
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Inputs {
    pub args: BTreeMap<String, ArgValue>,
    /// Lets host pointers stored in device memory resolve. Not used for
    /// placement: every top-level buffer gets a fresh synthetic base.
    pub host_addrs: BTreeMap<String, u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Outputs {
    pub buffers: BTreeMap<String, (Vec<u8>, BitSet)>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum RunStatus {
    Completed,
    Deadlock { blocked: Vec<(WarpId, ResourceId)> },
    /// Coverage could not be established (budget, unsupported op).
    Incomplete { reason: String, site: Option<SiteId>, attrs: BTreeMap<String, serde_json::Value> },
    Error(ExecError),
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunStats {
    pub instrs: u64,
    pub rounds: u64,
    pub completions: u64,
    pub cancelled_cluster_count: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RunOutcome {
    pub status: RunStatus,
    pub failed_kernel: Option<u32>,
    pub outputs: Outputs,
    pub stats: RunStats,
    pub diagnostics: Vec<Finding>,
    /// Values of the Tasks that declare a reference, in no particular order.
    pub numerics: Vec<crate::numerics::NumericRecord>,
    /// Checkers report subset runs as `Incomplete { reason: "subset_execution" }`.
    pub subset: Option<Vec<u32>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunError {
    InvalidProgram(String),
    MissingArg(String),
    BadArg { name: String, message: String },
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for RunError {}

#[derive(Clone, Debug)]
pub struct CtaState {
    pub ctx: CtaCtx,
    pub warps: Vec<WarpState>,
    pub buffers: Vec<BufBinding>,
}

impl CtaState {
    fn finished(&self) -> bool {
        self.warps.iter().all(|w| !matches!(w.status, WarpStatus::Running | WarpStatus::Blocked(_)))
    }
}

/// Small deterministic RNG (splitmix64); no external dependency so the
/// schedule is stable across crate upgrades.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// `n > 0`.
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

pub struct Scheduler<'p> {
    pub program: &'p Program,
    pub kernel_index: u32,
    pub shape: LaunchShape,
    pub config: RunConfig,
    /// In admission (cluster) order.
    pub partitions: Vec<Partition>,
    pub round: u64,
    pub stats: RunStats,
    pub loaded: Loaded,
    pub params: AllocId,
    /// Identical for every CTA: shared bindings are window-relative.
    bindings: Vec<BufBinding>,
    /// (smem, tmem) of retired CTAs, for reuse.
    free_cta: Vec<(AllocId, AllocId)>,
    free_local: Vec<AllocId>,
    free_regbuf: Vec<AllocId>,
    ends: BTreeMap<WarpId, WarpEnd>,
    observing: bool,
    wants_history: bool,
    single: bool,
    /// Next `Access::seq`, assigned in replay order.
    next_seq: u64,
    leftovers: Vec<(ResourceId, SyncError)>,
    stream_cycle_reported: bool,
    deferred: Option<Deferred>,
    /// In partition order.
    pub diagnostics: Vec<Finding>,
    retired_instrs: u64,
    retired_completions: u64,
    launch_words: crate::interp::aux::WordTable,
    clc: std::sync::Arc<crate::interp::aux::ClcTasks>,
    /// Values for the Tasks that declare a reference (`crate::numerics`).
    pub numerics: Option<crate::numerics::Shared>,
    pub numeric_records: Vec<crate::numerics::NumericRecord>,
}

const OP_INDEX_BITS: u32 = 40;

/// The partition that issued `op` (its first cluster) and `op`'s index among that partition's operations, which
/// are numbered from 0 in issue order. A partition that is not the launch's only one holds one cluster.
pub fn op_origin(op: crate::sync::completion::AsyncId) -> (u32, usize) {
    ((op.0 >> OP_INDEX_BITS).wrapping_sub(1) as u32, (op.0 & ((1 << OP_INDEX_BITS) - 1)) as usize)
}

/// Inverse of [`cta_coords`].
pub fn cluster_of(shape: &LaunchShape, c: [u32; 3]) -> (u32, u32) {
    let cl = shape.cluster.map(|x| x.max(1));
    let ncl = [shape.grid[0] / cl[0], shape.grid[1] / cl[1]];
    let cc = [c[0] / cl[0], c[1] / cl[1], c[2] / cl[2]];
    let id = cc[0] + cc[1] * ncl[0] + cc[2] * ncl[0] * ncl[1];
    let rank = c[0] % cl[0] + (c[1] % cl[1]) * cl[0] + (c[2] % cl[2]) * cl[0] * cl[1];
    (id, rank)
}

pub(crate) fn cta_coords(shape: &LaunchShape, id: u32, rank: u32) -> [u32; 3] {
    let cl = shape.cluster.map(|x| x.max(1));
    let ncl = [shape.grid[0] / cl[0], shape.grid[1] / cl[1]];
    let cc = [id % ncl[0], (id / ncl[0]) % ncl[1], id / (ncl[0] * ncl[1])];
    let r = [rank % cl[0], (rank / cl[0]) % cl[1], rank / (cl[0] * cl[1])];
    [cc[0] * cl[0] + r[0], cc[1] * cl[1] + r[1], cc[2] * cl[2] + r[2]]
}

/// Per declared region: the merged-history log position of each of a
/// partition's local log entries.
type PositionMap = HashMap<(AllocId, u64), Vec<Option<usize>>>;

type RoundItem<'a> = (&'a mut Partition, &'a mut Arena, &'a mut Option<Result<bool, ExecError>>);

fn linear(shape: &LaunchShape, c: [u32; 3]) -> u32 {
    c[0] + c[1] * shape.grid[0] + c[2] * shape.grid[0] * shape.grid[1]
}

fn is_incomplete(k: &ExecErrorKind) -> bool {
    matches!(k, ExecErrorKind::Budget | ExecErrorKind::Unsupported | ExecErrorKind::Op(OpErrorKind::Unsupported))
}

pub fn classify(e: ExecError) -> RunStatus {
    if is_incomplete(&e.kind) {
        let mut attrs = e.attrs.clone();
        if e.warp != WarpId(u32::MAX) {
            attrs.insert("warp".into(), serde_json::json!(e.warp.0));
        }
        if !e.lanes.is_empty() {
            attrs.insert("lanes".into(), serde_json::json!(e.lanes.0));
        }
        attrs.insert("kernel".into(), serde_json::json!(e.kernel));
        RunStatus::Incomplete { reason: format!("{:?}: {}", e.kind, e.message), site: Some(e.site), attrs }
    } else {
        RunStatus::Error(e)
    }
}

impl<'p> Scheduler<'p> {
    /// Host buffers must already be in `arena`. Scalar parameters read as
    /// zero ([`run_with_config`] binds them).
    pub fn new(
        program: &'p Program,
        kernel_index: u32,
        shape: LaunchShape,
        arena: &mut Arena,
        globals: &BTreeMap<String, AllocId>,
        config: RunConfig,
    ) -> Result<Scheduler<'p>, RunError> {
        let loaded = Loaded::new(program);
        let params = arena.alloc(Space::Param, Owner::Launch, "params", loaded.param_bytes, Init::Zeroed);
        for (i, p) in program.host_abi.iter().enumerate() {
            if let Some(&a) = globals.get(&p.name) {
                let va = arena.get(a).base;
                write_param(arena, params, loaded.param_offsets[i], &va.to_le_bytes());
            }
        }
        Self::with_params(program, kernel_index, shape, arena, globals, &BTreeMap::new(), params, loaded, config)
    }

    fn with_params(
        program: &'p Program,
        kernel_index: u32,
        shape: LaunchShape,
        arena: &mut Arena,
        globals: &BTreeMap<String, AllocId>,
        view_lens: &BTreeMap<String, u64>,
        params: AllocId,
        loaded: Loaded,
        config: RunConfig,
    ) -> Result<Scheduler<'p>, RunError> {
        let invalid = |m: String| RunError::InvalidProgram(m);
        let cl = shape.cluster.map(|x| x.max(1));
        for (g, c) in shape.grid.iter().zip(cl) {
            if !g.is_multiple_of(c) {
                return Err(invalid(format!("grid {:?} is not a multiple of cluster {:?}", shape.grid, shape.cluster)));
            }
        }
        if shape.threads_per_cta() == 0 {
            return Err(invalid("empty CTA".into()));
        }
        let scalar = |arena: &Arena, p: crate::program::ParamId| -> Option<i64> {
            let off = *loaded.param_offsets.get(p.0 as usize)? as usize;
            let b = arena.read_raw(params, ByteSpan::new(off as u64, 8));
            Some(i64::from_le_bytes(b.try_into().ok()?))
        };
        let n = program.buffers.len();
        let mut bindings: Vec<Option<BufBinding>> = vec![None; n];
        let mut local_offsets = vec![0u64; n];
        for space in [Space::Local, Space::Reg] {
            for (i, off) in crate::interp::per_lane_layout(program, space, &|p| scalar(arena, p)).0 {
                local_offsets[i] = off;
            }
        }
        fn bind(
            i: usize,
            program: &Program,
            arena: &mut Arena,
            globals: &BTreeMap<String, AllocId>,
            view_lens: &BTreeMap<String, u64>,
            loaded: &Loaded,
            params: AllocId,
            local_offsets: &[u64],
            out: &mut Vec<Option<BufBinding>>,
            depth: u32,
            scalar: &dyn Fn(&Arena, crate::program::ParamId) -> Option<i64>,
        ) -> Result<BufBinding, RunError> {
            if let Some(b) = out[i] {
                return Ok(b);
            }
            if depth > 64 {
                return Err(RunError::InvalidProgram("cyclic buffer views".into()));
            }
            let d = &program.buffers[i];
            let len = d.byte_len.as_ref().and_then(|e| e.eval(&|p| scalar(arena, p))).map(|v| v.max(0) as u64);
            let b = if let Some(parent) = d.view_of {
                let pb = bind(parent.0 as usize, program, arena, globals, view_lens, loaded, params, local_offsets, out, depth + 1, scalar)?;
                match pb {
                    BufBinding::View(v) => {
                        let len = len.unwrap_or(v.len.saturating_sub(d.base));
                        BufBinding::View(View { alloc: v.alloc, offset: v.offset + d.base, len })
                    }
                    BufBinding::SharedWindow { offset, len: pl } => BufBinding::SharedWindow {
                        offset: offset + d.base as u32,
                        len: len.unwrap_or(pl.saturating_sub(d.base)),
                    },
                    BufBinding::Local { offset, per_lane } => {
                        BufBinding::Local { offset: offset + d.base, per_lane: len.unwrap_or(per_lane.saturating_sub(d.base)) }
                    }
                    BufBinding::Reg { offset, per_lane } => {
                        BufBinding::Reg { offset: offset + d.base, per_lane: len.unwrap_or(per_lane.saturating_sub(d.base)) }
                    }
                    BufBinding::Tmem { base_col, cols, base_reg } => {
                        BufBinding::Tmem { base_col: base_col + d.base as u32, cols, base_reg: d.base_reg.or(base_reg) }
                    }
                    BufBinding::Unbound => BufBinding::Unbound,
                }
            } else {
                match d.space {
                    Space::Shared => BufBinding::SharedWindow { offset: d.base as u32, len: len.unwrap_or(0) },
                    Space::Local => BufBinding::Local { offset: local_offsets[i], per_lane: len.unwrap_or(0) },
                    Space::Global | Space::Param => match d.param_slot {
                        Some(slot) => {
                            let ps = &program.host_abi[slot.0 as usize];
                            let poff = loaded.param_offsets[slot.0 as usize];
                            match ps.kind {
                                ParamKind::TensorMap => BufBinding::View(View { alloc: params, offset: poff, len: 128 }),
                                ParamKind::Buffer | ParamKind::Pointer => {
                                    let va = u64::from_le_bytes(
                                        arena.read_raw(params, ByteSpan::new(poff, 8)).try_into().unwrap(),
                                    );
                                    match arena.resolve_global(va, 0) {
                                        Ok((alloc, off)) => {
                                            let size = arena.get(alloc).size;
                                            let avail = size.saturating_sub(off).min(view_lens.get(&ps.name).copied().unwrap_or(u64::MAX));
                                            BufBinding::View(View { alloc, offset: off, len: len.unwrap_or(avail).min(avail) })
                                        }
                                        Err(_) => match globals.get(&ps.name) {
                                            Some(&a) => BufBinding::View(arena.view(a)),
                                            None => BufBinding::Unbound,
                                        },
                                    }
                                }
                                ParamKind::Scalar | ParamKind::ImplicitShape { .. } => BufBinding::Unbound,
                            }
                        }
                        None if d.address.is_some() => {
                            let va = d.address.as_ref().and_then(|e| e.eval(&|p| scalar(arena, p)));
                            match va.and_then(|va| arena.resolve_global(va as u64, 0).ok()) {
                                Some((alloc, off)) => {
                                    let avail = arena.get(alloc).size.saturating_sub(off);
                                    BufBinding::View(View { alloc, offset: off, len: len.unwrap_or(avail).min(avail) })
                                }
                                None => BufBinding::Unbound,
                            }
                        }
                        None => {
                            let size = len.unwrap_or(0);
                            let a = arena.alloc(Space::Global, Owner::Launch, &d.name, size, Init::Uninit);
                            BufBinding::View(arena.view(a))
                        }
                    },
                    Space::Tmem => {
                        let cols = d.shape.last().and_then(|e| e.eval(&|p| scalar(arena, p))).unwrap_or(addr::TMEM_COLS as i64);
                        BufBinding::Tmem {
                            base_col: d.base as u32,
                            cols: cols.clamp(1, addr::TMEM_COLS as i64) as u32,
                            base_reg: d.base_reg,
                        }
                    }
                    Space::Reg => BufBinding::Reg { offset: local_offsets[i], per_lane: len.unwrap_or(0) },
                }
            };
            out[i] = Some(b);
            Ok(b)
        }
        for i in 0..n {
            bind(i, program, arena, globals, view_lens, &loaded, params, &local_offsets, &mut bindings, 0, &scalar)?;
        }
        let bindings: Vec<BufBinding> = bindings.into_iter().map(|b| b.unwrap_or(BufBinding::Unbound)).collect();

        let clc = std::sync::Arc::new(crate::interp::aux::ClcTasks::new(shape.num_clusters(), config.subset.clone()));
        Ok(Scheduler {
            program,
            kernel_index,
            shape,
            config,
            partitions: Vec::new(),
            round: 0,
            stats: RunStats::default(),
            loaded,
            params,
            bindings,
            free_cta: Vec::new(),
            free_local: Vec::new(),
            free_regbuf: Vec::new(),
            ends: BTreeMap::new(),
            observing: false,
            wants_history: false,
            single: false,
            next_seq: 0,
            leftovers: Vec::new(),
            stream_cycle_reported: false,
            deferred: None,
            diagnostics: Vec::new(),
            retired_instrs: 0,
            retired_completions: 0,
            launch_words: Default::default(),
            clc,
            numerics: program
                .markers
                .iter()
                .any(|m| m.task.as_ref().is_some_and(|t| !t.reference.is_empty()))
                .then(|| std::sync::Arc::new(crate::numerics::Numerics::new(shape.num_clusters()))),
            numeric_records: Vec::new(),
        })
    }

    fn split(&mut self) -> (Env<'_>, &mut [Partition]) {
        let env = Env {
            program: self.program,
            loaded: &self.loaded,
            shape: &self.shape,
            config: &self.config,
            kernel: self.kernel_index,
            round: self.round,
            observing: self.observing,
        };
        (env, &mut self.partitions)
    }

    fn host_event(&mut self, observer: &mut dyn Observer, kind: SyncKind) {
        if self.observing {
            self.deliver_sync(observer, SyncEvent::host(self.kernel_index, kind));
        }
    }

    fn deliver_sync(&mut self, observer: &mut dyn Observer, e: SyncEvent) {
        match &mut self.deferred {
            Some(d) => d.later.push(Later::Sync(e)),
            None => observer.sync(&e),
        }
    }

    fn phase_end(&mut self, observer: &mut dyn Observer) {
        match &mut self.deferred {
            Some(d) => d.later.push(Later::PhaseEnd(self.round)),
            None => observer.phase_end(self.round),
        }
    }

    fn all_resident(&self) -> bool {
        self.program.topology.cooperative
            || self.config.max_resident_ctas == 0
            || self.program.code.iter().any(|i| matches!(i, Instr::GridSync))
    }

    /// The largest `setmaxnreg.inc` target stands in for the compiler's
    /// register cap.
    fn initial_regs_per_thread(&self) -> Result<Option<u32>, ExecError> {
        let t = &self.program.topology;
        if t.regs_per_thread != 0 {
            return Ok(Some(t.regs_per_thread));
        }
        if !self.loaded.uses_setmaxnreg {
            return Ok(None);
        }
        let wg = self.shape.warps_per_cta().div_ceil(setmaxnreg::WARPS_PER_GROUP).max(1);
        let g = setmaxnreg::GRANULARITY;
        let default = setmaxnreg::CTA_REGISTER_POOL / wg / g * g;
        let cap = self
            .program
            .code
            .iter()
            .filter_map(|i| match *i {
                Instr::SetMaxNReg { inc: true, count } if (setmaxnreg::MIN_COUNT..=setmaxnreg::MAX_COUNT).contains(&count) && count % g == 0 => Some(count),
                _ => None,
            })
            .max()
            .unwrap_or(setmaxnreg::MAX_COUNT);
        let min_blocks = t.min_blocks_per_sm.unwrap_or(1).max(1);
        let resident = setmaxnreg::CTA_REGISTER_POOL / (wg * min_blocks) / g * g;
        if resident < setmaxnreg::MIN_COUNT {
            return Err(sched_error(
                ExecErrorKind::Unsupported,
                self.kernel_index,
                WarpId(u32::MAX),
                SiteId::NONE,
                "launch bounds cannot provide the minimum 24 registers per thread required by setmaxnreg".into(),
            ));
        }
        Ok(Some(default.min(cap).min(resident)))
    }

    /// Must not depend on the observer or the worker count: partitioning
    /// changes when other clusters' global writes become visible.
    fn single_partition(&self) -> bool {
        let groups: std::collections::BTreeSet<u8> = self.program.code.iter().filter_map(Instr::cta_group).map(|g| g.max(1)).collect();
        self.config.single_partition || self.all_resident() || groups.len() > 1
    }

    fn new_partition(&self, cluster: u32) -> Partition {
        let wpc = self.shape.warps_per_cta();
        let init = ResourceInit { cluster_warps: self.shape.ctas_per_cluster() * wpc, warps_per_cta: wpc };
        let mut aux = LaunchAux { kernel: self.kernel_index, wants_history: self.wants_history, ..LaunchAux::default() };
        aux.words = self.launch_words.clone();
        aux.words.clear_dirty();
        aux.clc = self.clc.clone();
        aux.numerics = self.numerics.clone();
        // Async op ids are partition-scoped so they do not depend on the
        // order partitions run in.
        aux.next_async = (cluster as u64 + 1) << OP_INDEX_BITS;
        Partition::new(cluster, SyncTable::new(init), aux, self.config.seed, self.observing, self.wants_history)
    }

    fn admit(&mut self, id: u32, arena: &mut Arena, observer: &mut dyn Observer) -> Result<(), ExecError> {
        let shape = self.shape;
        let n = shape.ctas_per_cluster().max(1);
        let wpc = shape.warps_per_cta();
        let nslots = *self.loaded.slots.last().unwrap_or(&0) as usize;
        let tmem_bytes = if self.loaded.uses_tmem { addr::TMEM_BYTES } else { 0 };
        let pi = if self.single && !self.partitions.is_empty() {
            self.partitions[0].clusters.push(id);
            0
        } else {
            let p = self.new_partition(id);
            self.partitions.push(p);
            self.partitions.len() - 1
        };
        if self.loaded.uses_tmem {
            let limit = exclusive_tmem_columns(self.program.arch.as_deref());
            let part = &mut self.partitions[pi];
            for pair_rank in 0..n.div_ceil(2) {
                let res = ResourceId::TcgenLifecycle { cluster: id, pair_rank: pair_rank as u8 };
                part.sync.resources.insert(res, crate::sync::Resource::Tcgen(crate::sync::tcgen::State::new(limit)));
            }
        }
        let mut ctas: Vec<CtaCtx> = Vec::with_capacity(n as usize);
        for rank in 0..n {
            let c = cta_coords(&shape, id, rank);
            let cid = CtaId(linear(&shape, c));
            let reuse = self.free_cta.iter().position(|&(s, t)| {
                arena.get(s).size == shape.smem_bytes as u64 && arena.get(t).size == tmem_bytes
            });
            let (smem, tmem) = match reuse {
                Some(i) => {
                    let (s, t) = self.free_cta.swap_remove(i);
                    arena.reset(s);
                    arena.reset(t);
                    (s, t)
                }
                None => (
                    arena.alloc(Space::Shared, Owner::Cta(cid.0), &format!("smem[cta{}]", cid.0), shape.smem_bytes as u64, Init::Uninit),
                    arena.alloc(Space::Tmem, Owner::Cta(cid.0), &format!("tmem[cta{}]", cid.0), tmem_bytes, Init::Uninit),
                ),
            };
            ctas.push(CtaCtx {
                id: cid,
                ctaid: c,
                cluster: id,
                rank_in_cluster: rank,
                cluster_ctas: Vec::new(),
                cluster_smem: Vec::new(),
                cluster_tmem: Vec::new(),
                smem,
                tmem,
                params: self.params,
            });
        }
        let ids: Vec<CtaId> = ctas.iter().map(|c| c.id).collect();
        let smems: Vec<AllocId> = ctas.iter().map(|c| c.smem).collect();
        let tmems: Vec<AllocId> = ctas.iter().map(|c| c.tmem).collect();
        for ctx in ctas {
            let mut ctx = ctx;
            ctx.cluster_ctas = ids.clone();
            ctx.cluster_smem = smems.clone();
            ctx.cluster_tmem = tmems.clone();
            let cid = ctx.id;
            if self.observing {
                for (a, sp) in [(ctx.smem, Space::Shared), (ctx.tmem, Space::Tmem)] {
                    let size = arena.get(a).size;
                    self.host_event(observer, SyncKind::AllocBegin { alloc: a, space: sp, size, cta: cid });
                }
            }
            let mut warps = Vec::with_capacity(wpc as usize);
            for w in 0..wpc {
                let wid = WarpId(cid.0 * wpc + w);
                let mut ws = WarpState::new_deferred(wid, cid, w, nslots, shape.warp_lanes(w));
                if self.loaded.local_per_lane > 0 {
                    let size = self.loaded.local_per_lane * 32;
                    let a = match self.free_local.pop() {
                        Some(a) => {
                            arena.reset(a);
                            a
                        }
                        None => arena.alloc(Space::Local, Owner::Warp(wid.0), &format!("local[w{}]", wid.0), size, Init::Uninit),
                    };
                    ws.local = Some(a);
                    self.host_event(observer, SyncKind::AllocBegin { alloc: a, space: Space::Local, size, cta: cid });
                }
                if self.loaded.reg_per_lane > 0 {
                    let size = self.loaded.reg_per_lane * 32;
                    let a = match self.free_regbuf.pop() {
                        Some(a) => {
                            arena.reset(a);
                            a
                        }
                        None => arena.alloc_register_buffer(Owner::Warp(wid.0), &format!("regs[w{}]", wid.0), size, Init::Uninit),
                    };
                    ws.regbuf = Some(a);
                    self.host_event(observer, SyncKind::AllocBegin { alloc: a, space: Space::Reg, size, cta: cid });
                }
                if self.observing {
                    let size = self.program.regs.len() as u64 * 32 * 8;
                    let ra = arena.alloc(Space::Reg, Owner::Warp(wid.0), &format!("regs[w{}]", wid.0), size, Init::Uninit);
                    let part = &mut self.partitions[pi];
                    let i = wid.0 as usize;
                    if part.aux.reg_allocs.len() <= i {
                        part.aux.reg_allocs.resize(i + 1, AllocId(u32::MAX));
                    }
                    part.aux.reg_allocs[i] = ra;
                    self.host_event(observer, SyncKind::AllocBegin { alloc: ra, space: Space::Reg, size, cta: cid });
                }
                warps.push(ws);
            }
            // Validated in every mode: counts and overflow must not depend
            // on observing.
            {
                for (i, b) in self.program.buffers.iter().enumerate() {
                    if let (true, BufBinding::SharedWindow { offset, len }) = (b.sync_words, self.bindings[i]) {
                        let (base, w, n) = sync_word_array(b, offset as u64, len)
                            .map_err(|m| sched_error(ExecErrorKind::Unsupported, self.kernel_index, WarpId(u32::MAX), SiteId::NONE, m))?;
                        if self.observing || self.wants_history {
                            let spans: Vec<ByteSpan> = (0..n).map(|k| ByteSpan::new(base + k * w, w)).collect();
                            self.partitions[pi].aux.words.declare_words(arena, ctx.smem, &spans);
                            for span in spans {
                                let value = word_value(arena, ctx.smem, span);
                                self.host_event(observer, SyncKind::DeclareWord { alloc: ctx.smem, span, value });
                            }
                        } else {
                            self.partitions[pi].aux.words.declare_array(ctx.smem, base, w, n);
                        }
                    }
                }
            }
            let regs = self.initial_regs_per_thread()?;
            let part = &mut self.partitions[pi];
            if let Some(count) = regs {
                let res = ResourceId::RegPool { cta: cid };
                let cmd = SyncCmd::RegPool(setmaxnreg::Cmd::Configure { count });
                part.sync.step(res, cmd).map_err(|e| {
                    sched_error(ExecErrorKind::Protocol(e.clone()), self.kernel_index, WarpId(cid.0 * wpc), SiteId::NONE, format!("{e:?}"))
                })?;
                if self.observing {
                    let e = SyncEvent::host(
                        self.kernel_index,
                        SyncKind::Protocol {
                            cmds: vec![crate::observe::ProtocolCmd { res, cmd, counts: Default::default(), observed_parity: None, outcome: None }],
                            collective: None,
                            issued: Vec::new(),
                            status: ProtocolStatus::Committed,
                        },
                    );
                    // As `deliver_sync` (the partition is borrowed).
                    match &mut self.deferred {
                        Some(d) => d.later.push(Later::Sync(e)),
                        None => observer.sync(&e),
                    }
                }
            }
            if self.loaded.uses_cluster_barrier {
                // Lanes beyond the CTA's thread count never take part.
                for ws in &warps {
                    let missing = WarpMask::ALL.and_not(ws.live);
                    if !missing.is_empty() {
                        let res = ResourceId::Cluster { cluster: id };
                        let warp = ctx.rank_in_cluster * wpc + ws.warp_in_cta;
                        let cmd = SyncCmd::Cluster(cluster::Cmd::Exit { warp, lanes: missing.bits() });
                        part.sync.step(res, cmd).map_err(|e| {
                            sched_error(ExecErrorKind::Internal, self.kernel_index, ws.id, SiteId::NONE, format!("{e:?}"))
                        })?;
                    }
                }
            }
            part.ctas.push(CtaState { ctx, warps, buffers: self.bindings.clone() });
        }
        Ok(())
    }

    fn turnover(&mut self, arena: &mut Arena, observer: &mut dyn Observer) -> Result<bool, ExecError> {
        let mut changed = false;
        if self.clc.unstarted() > 0 {
            for pi in 0..self.partitions.len() {
                let mut i = 0;
                while i < self.partitions[pi].ctas.len() {
                    let part = &self.partitions[pi];
                    let cl = part.ctas[i].ctx.cluster;
                    let mut j = i;
                    while j < part.ctas.len() && part.ctas[j].ctx.cluster == cl {
                        j += 1;
                    }
                    let done = part.ctas[i..j].iter().all(|c| c.finished());
                    // Async ops the cluster issued may still write into it.
                    let busy = part.ctas[i..j].iter().any(|c| part.sync.ops_by_cta.contains_key(&c.ctx.id));
                    if done && !busy {
                        let gone: Vec<CtaState> = self.partitions[pi].ctas.drain(i..j).collect();
                        self.partitions[pi].clusters.retain(|&c| c != cl);
                        if let Some(numerics) = &self.numerics {
                            numerics.ending(arena, cl);
                        }
                        for c in gone {
                            for a in [c.ctx.smem, c.ctx.tmem] {
                                self.host_event(observer, SyncKind::AllocEnd { alloc: a });
                            }
                            self.free_cta.push((c.ctx.smem, c.ctx.tmem));
                            for w in c.warps {
                                if let Some(a) = w.local {
                                    self.host_event(observer, SyncKind::AllocEnd { alloc: a });
                                    self.free_local.push(a);
                                }
                                if let Some(a) = w.regbuf {
                                    self.host_event(observer, SyncKind::AllocEnd { alloc: a });
                                    self.free_regbuf.push(a);
                                }
                            }
                        }
                        changed = true;
                        continue;
                    }
                    i = j;
                }
            }
            let mut k = 0;
            while k < self.partitions.len() {
                if self.partitions[k].ctas.is_empty() && self.partitions[k].sync.async_ops.is_empty() {
                    let p = self.partitions.remove(k);
                    self.leftovers.extend(p.sync.quiescent());
                    self.retired_instrs += p.counters.instrs;
                    self.retired_completions += p.completions;
                    continue;
                }
                k += 1;
            }
        }
        let cap = if self.all_resident() { u32::MAX } else { self.config.max_resident_ctas };
        let per = self.shape.ctas_per_cluster().max(1);
        // `admit` adds exactly `per` CTAs.
        let mut resident: u32 = self.partitions.iter().map(|p| p.ctas.len() as u32).sum();
        while let Some(id) = self.clc.next_start() {
            if resident > 0 && resident + per > cap {
                break;
            }
            self.clc.started();
            self.admit(id, arena, observer)?;
            resident += per;
            changed = true;
        }
        Ok(changed)
    }

    pub fn run(&mut self, arena: &mut Arena, observer: &mut dyn Observer) -> RunStatus {
        self.observing = observer.enabled();
        self.wants_history = self.observing && observer.wants_word_history();
        self.single = self.single_partition();
        observer.begin_launch(&LaunchInfo { program: self.program, kernel_index: self.kernel_index, shape: self.shape, arena });
        if self.observing {
            let mut seen = Vec::new();
            for b in &self.bindings {
                if let BufBinding::View(v) = b {
                    if !seen.contains(&v.alloc) {
                        seen.push(v.alloc);
                    }
                }
            }
            seen.push(self.params);
            seen.sort();
            for a in seen {
                let al = arena.get(a);
                let (space, size) = (al.space, al.size);
                self.host_event(observer, SyncKind::AllocBegin { alloc: a, space, size, cta: CtaId(u32::MAX) });
            }
        }
        self.launch_words.images = self.wants_history;
        {
            for (i, b) in self.program.buffers.iter().enumerate() {
                if let (true, BufBinding::View(v)) = (b.sync_words, self.bindings[i]) {
                    let (base, w, n) = match sync_word_array(b, v.offset, v.len) {
                        Ok(a) => a,
                        Err(m) => return classify(sched_error(ExecErrorKind::Unsupported, self.kernel_index, WarpId(u32::MAX), SiteId::NONE, m)),
                    };
                    if self.observing || self.wants_history {
                        let spans: Vec<ByteSpan> = (0..n).map(|k| ByteSpan::new(base + k * w, w)).collect();
                        self.launch_words.declare_words(arena, v.alloc, &spans);
                        for span in spans {
                            let value = word_value(arena, v.alloc, span);
                            self.host_event(observer, SyncKind::DeclareWord { alloc: v.alloc, span, value });
                        }
                    } else {
                        self.launch_words.declare_array(v.alloc, base, w, n);
                    }
                }
            }
        }
        // Never more threads than partitions that can be resident at once:
        // a pool thread with no partition still wakes and joins every round.
        let max_partitions = if self.single {
            1
        } else {
            let per = self.shape.ctas_per_cluster().max(1);
            let cap = if self.all_resident() { usize::MAX } else { (self.config.max_resident_ctas / per).max(1) as usize };
            self.clc.unstarted().min(cap).max(1)
        };
        let workers = self.config.workers.max(1).min(max_partitions);
        let _fp = pool::FpEnvGuard::enter();
        let result = if workers > 1 && !self.single {
            let pool = pool::Pool::new(workers - 1, self.config.pin_workers);
            let _restore = pool.pin_caller();
            std::thread::scope(|scope| {
                for _ in 0..workers - 1 {
                    scope.spawn(|| pool.worker());
                }
                // Stop the workers however the loop ends (a panic on this
                // thread must not leave the scope joining blocked workers).
                let _stop = pool::ShutdownGuard(&pool);
                self.run_loop(arena, observer, Some(&pool))
            })
        } else {
            self.run_loop(arena, observer, None)
        };
        let status = match result {
            Ok(s) => s,
            Err(e) => classify(e),
        };
        self.finish(arena, observer, &status);
        status
    }

    fn absorb(&mut self, pi: usize, observer: &mut dyn Observer) {
        match &mut self.deferred {
            Some(d) => d.later.push(Later::Events(self.partitions[pi].events.take())),
            None => self.partitions[pi].events.replay(observer, &mut self.next_seq),
        }
        self.absorb_state(pi);
    }

    fn absorb_state(&mut self, pi: usize) {
        let p = &mut self.partitions[pi];
        for (w, e) in p.ends.drain(..) {
            self.ends.insert(w, e);
        }
        self.diagnostics.append(&mut p.aux.diagnostics);
    }

    fn parallel_phase(&mut self, arena: &mut Arena, observer: &mut dyn Observer, pool: Option<&pool::Pool>) -> Result<bool, ExecError> {
        let n = self.partitions.len();
        if n == 0 {
            return Ok(false);
        }
        if n == 1 {
            self.flush_deferred(observer, pool);
            let (env, partitions) = self.split();
            let r = partitions[0].run_round(&env, arena);
            self.partitions[0].events.replay(observer, &mut self.next_seq);
            observer.phase_end(self.round);
            self.absorb_state(0);
            self.merge_words(&[0]);
            return r;
        }
        let mut shards: Vec<Arena> = Vec::with_capacity(n);
        for p in &self.partitions {
            // The ownership list only feeds a debug assertion.
            let private = if cfg!(debug_assertions) { p.private_allocs() } else { Vec::new() };
            let mut sh = arena.make_shard(&private);
            if self.observing {
                sh.track_shard_reads();
            }
            shards.push(sh);
        }
        let mut results: Vec<Option<Result<bool, ExecError>>> = (0..n).map(|_| None).collect();
        // The last phase's forked replay runs on the pool alongside this
        // round's partitions: its children must not touch the arena or the
        // partitions.
        let mut replay = self.deferred.take().map(|d| ForkedReplay::fork(d, observer, pool));
        if replay.as_ref().is_some_and(|r| !r.forked()) {
            let r = replay.take().expect("checked");
            self.finish_deferred(r, observer);
        }
        {
            let (env, partitions) = self.split();
            let kernel = env.kernel;
            let sticky = pool.is_some_and(|p| p.pinned());
            let prefs: Vec<u32> = if sticky { partitions.iter().map(|p| p.last_worker).collect() } else { Vec::new() };
            let items: Vec<std::cell::UnsafeCell<RoundItem<'_>>> = partitions
                .iter_mut()
                .zip(shards.iter_mut())
                .zip(results.iter_mut())
                .map(|((p, a), r)| std::cell::UnsafeCell::new((p, a, r)))
                .collect();
            let items = pool::Disjoint(&items);
            let env = &env;
            let run_one = |i: usize| {
                // SAFETY: `par_for` / `run_with` hand every index to exactly
                // one thread (`Disjoint`).
                let (p, a, r) = unsafe { items.item(i) };
                if sticky {
                    p.last_worker = pool::participant();
                }
                let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| p.run_round(env, a)));
                **r = Some(out.unwrap_or_else(|payload| {
                    Err(sched_error(
                        ExecErrorKind::Internal,
                        kernel,
                        WarpId(u32::MAX),
                        SiteId::NONE,
                        format!("panic in partition: {}", crate::interp::panic_message(&*payload)),
                    ))
                }));
            };
            match (pool, replay.as_mut()) {
                (Some(pool), Some(r)) => r.run_with(pool, n, &run_one),
                (Some(pool), None) if sticky => pool.par_for_sticky(&prefs, &run_one),
                (Some(pool), None) => pool.par_for(n, &run_one),
                (None, _) => (0..n).for_each(run_one),
            }
        }
        if let Some(r) = replay {
            self.finish_deferred(r, observer);
        }
        let kept = (0..n).find(|&k| matches!(results[k], Some(Err(_)))).map_or(n, |e| e + 1);
        for k in kept..n {
            self.partitions[k].events.clear();
            self.partitions[k].ends.clear();
        }
        // A round without a faithful replay order is replayed without fork
        // offers: a forked child resolves against round-start state, which
        // is only exact under a faithful order.
        let mut faithful = true;
        let order = if self.observing {
            match Arena::shard_replay_order(&shards[..kept]) {
                Ok(o) => o,
                Err((a, b)) => {
                    self.stream_cycle(a, b);
                    faithful = false;
                    (0..kept).collect()
                }
            }
        } else {
            (0..kept).collect()
        };
        let mut ro_err = None;
        let mut writes = Vec::with_capacity(kept);
        for (k, shard) in shards.into_iter().enumerate() {
            if k < kept {
                if ro_err.is_none() {
                    if let Some((a, b)) = arena.readonly_merge_conflict(&shard) {
                        let m = support::readonly_conflict_message(&arena.get(a).name, a, b);
                        ro_err = Some(sched_error(ExecErrorKind::BadAddress, self.kernel_index, WarpId(u32::MAX), SiteId::NONE, m));
                    }
                }
                writes.push(arena.take_shard_writes(shard));
            } else {
                arena.discard_shard(shard);
            }
        }
        arena.merge_stripes(writes, |n, f| match pool {
            Some(pool) if n > 1 => pool.par_for(n, f),
            _ => (0..n).for_each(f),
        });
        self.merge_words(&order);
        self.defer_replay(&order, faithful && pool.is_some());
        let mut progress = false;
        let mut first_err = None;
        for (k, result) in results.iter_mut().enumerate().take(kept) {
            self.absorb_state(k);
            match result.take().expect("ran") {
                Ok(p) => progress |= p,
                Err(e) => first_err = Some(e),
            }
        }
        match first_err.or(ro_err) {
            Some(e) => Err(e),
            None => Ok(progress),
        }
    }

    fn stream_cycle(&mut self, a: usize, b: usize) {
        if self.stream_cycle_reported {
            return;
        }
        self.stream_cycle_reported = true;
        let cl = |k: usize| self.partitions[k].clusters.first().copied().unwrap_or(0);
        let mut attrs = BTreeMap::new();
        attrs.insert("reason".to_string(), serde_json::Value::from("cross_cluster_same_round_cycle"));
        attrs.insert("round".to_string(), serde_json::Value::from(self.round));
        self.diagnostics.push(Finding {
            kind: crate::report::FindingKind::Unsupported,
            status: crate::report::Status::Incomplete,
            message: format!(
                "clusters {} and {} each read global bytes the other wrote in round {} (a non-sequentially-consistent outcome); the observer stream cannot order them faithfully, so checker verdicts over this launch are incomplete",
                cl(a),
                cl(b),
                self.round
            ),
            attrs,
            sites: Vec::new(),
            evidence: Vec::new(),
        });
    }

    fn serial_phase(&mut self, arena: &mut Arena, observer: &mut dyn Observer) -> Result<bool, ExecError> {
        let mut progress = false;
        for pi in 0..self.partitions.len() {
            let (env, partitions) = self.split();
            let r = partitions[pi].run_serial(&env, arena);
            self.absorb(pi, observer);
            // Merge before the next partition runs, so its verdicts see
            // earlier entries.
            self.merge_words(&[pi]);
            if let Err(e) = r {
                self.phase_end(observer);
                return Err(e);
            }
            progress |= r?;
        }
        if !self.partitions.is_empty() {
            self.phase_end(observer);
        }
        Ok(progress)
    }

    /// `order` must be the order the partitions' events were just delivered.
    /// Merged indices then follow it: the replay order puts a partition that
    /// read bytes another wrote this round before the writer. Post-images
    /// exist only for history-consuming observers; nothing program-visible
    /// depends on them.
    fn merge_words(&mut self, order: &[usize]) {
        use crate::interp::aux::{WordRegion, MAX_WORD_HISTORY};
        let images = self.wants_history;
        // Every partition's log of a region agrees with the launch-wide log up
        // to the length recorded here (`None`: created by this merge); only
        // the suffix is partition-local, so the table is never cloned.
        let mut touched: Vec<((AllocId, ByteSpan), Option<usize>)> = Vec::new();
        let mut touched_ix: HashMap<(AllocId, u64), usize> = HashMap::new();
        let mut maps: Vec<PositionMap> = Vec::with_capacity(order.len());
        for &k in order {
            let local = &self.partitions[k].aux.words;
            let global = &mut self.launch_words;
            let mut map: PositionMap = HashMap::new();
            // Regions not dirty since the last merge equal the launch table's
            // prefix.
            for (alloc, span) in local.dirty() {
                let Some(r) = local.exact(alloc, span) else { continue };
                let alloc = &alloc;
                {
                    let start = match touched_ix.get(&(*alloc, r.span.start)) {
                        Some(&t) => touched[t].1,
                        None => global.exact(*alloc, r.span).map(|t| t.count),
                    };
                    let mut m: Vec<Option<usize>> = if images { (0..start.unwrap_or(0).min(r.log.len())).map(Some).collect() } else { Vec::new() };
                    if start == Some(r.count) && !r.overflow {
                        map.insert((*alloc, r.span.start), m);
                        continue;
                    }
                    touched_ix.entry((*alloc, r.span.start)).or_insert_with(|| {
                        touched.push(((*alloc, r.span), start));
                        touched.len() - 1
                    });
                    if global.position(*alloc, r.span).is_none() {
                        global.insert(*alloc, WordRegion { span: r.span, init: r.init.clone(), log: Vec::new(), count: 0, overflow: false });
                    }
                    let t = global.exact_mut(*alloc, r.span).expect("region just inserted");
                    if !images {
                        let add = r.count.saturating_sub(start.unwrap_or(0));
                        if t.count + add > MAX_WORD_HISTORY {
                            t.count = MAX_WORD_HISTORY;
                            t.overflow = true;
                        } else {
                            t.count += add;
                        }
                    }
                    for (spans, img, writer) in r.log.iter().skip(start.unwrap_or(0)).take(if images { usize::MAX } else { 0 }) {
                        if t.count >= MAX_WORD_HISTORY {
                            t.overflow = true;
                            break;
                        }
                        m.push(Some(t.log.len()));
                        t.count += 1;
                        let mut merged = t.log.last().map(|e| e.1.clone()).unwrap_or_else(|| t.init.clone());
                        for sp in spans {
                            let lo = sp.start.max(r.span.start);
                            let hi = sp.end().min(r.span.end());
                            for x in lo..hi {
                                let i = (x - r.span.start) as usize;
                                merged[i] = img[i];
                            }
                        }
                        t.log.push((spans.clone(), merged, *writer));
                    }
                    t.overflow |= r.overflow;
                    map.insert((*alloc, r.span.start), m);
                }
            }
            maps.push(map);
        }
        for &k in order {
            self.partitions[k].aux.words.clear_dirty();
        }
        if touched.is_empty() {
            return;
        }
        if !images {
            let global = &self.launch_words;
            for p in &mut self.partitions {
                for &((alloc, span), _) in &touched {
                    let Some(g) = global.exact(alloc, span) else { continue };
                    match p.aux.words.exact_mut(alloc, span) {
                        Some(l) => {
                            l.count = g.count;
                            l.overflow = g.overflow;
                        }
                        None => {
                            p.aux.words.insert(alloc, g.clone());
                        }
                    }
                }
            }
            return;
        }
        // Must run before the refresh below: reads the pre-refresh tables.
        for (oi, &k) in order.iter().enumerate() {
            let map = &maps[oi];
            let shifted = map.values().any(|m| m.iter().enumerate().any(|(i, g)| *g != Some(i)));
            if !shifted {
                continue;
            }
            let global = &self.launch_words;
            let Partition { aux, events, .. } = &mut self.partitions[k];
            let local = &aux.words;
            let hist_map = |alloc: AllocId, span: ByteSpan, h: u32| -> Option<u32> {
                if h == 0 {
                    return Some(0);
                }
                let lr = local.region(alloc, span)?;
                let gr = global.region(alloc, span)?;
                let Some(m) = map.get(&(alloc, lr.span.start)) else {
                    return Some(h);
                };
                let lp = lr.log.iter().enumerate().filter(|(_, e)| e.0.iter().any(|s| s.overlaps(span))).nth(h as usize - 1)?.0;
                let gp = (*m.get(lp)?)?;
                Some(1 + gr.log[..gp].iter().filter(|e| e.0.iter().any(|s| s.overlaps(span))).count() as u32)
            };
            events.remap_verdicts(hist_map);
            // Cached evaluations at or past the first foreign entry are
            // dropped: the next poll evaluates the merged history there.
            let mut first_foreign: HashMap<(AllocId, u64), usize> = HashMap::new();
            for ((alloc, rs), m) in map {
                let mut images: Vec<usize> = m.iter().flatten().copied().collect();
                images.sort_unstable();
                let f = images.iter().enumerate().find(|(i, g)| *i != **g).map(|(i, _)| i).unwrap_or(images.len());
                first_foreign.insert((*alloc, *rs), f + 1);
            }
            let words = &aux.words;
            for ((_, _, alloc, start), cache) in aux.verdicts.iter_mut() {
                let Some(r) = words.region_at(*alloc, *start) else { continue };
                let Some(&f) = first_foreign.get(&(*alloc, r.span.start)) else { continue };
                for l in 0..32 {
                    if cache.evaluated[l] > f {
                        cache.evaluated[l] = f;
                    }
                    if let Some(b) = cache.bits.get_mut(l) {
                        for (wi, w) in b.iter_mut().enumerate() {
                            for bit in 0..64 {
                                if wi * 64 + bit >= f {
                                    *w &= !(1u64 << bit);
                                }
                            }
                        }
                    }
                }
            }
        }
        let global = &self.launch_words;
        for p in &mut self.partitions {
            for &((alloc, span), start) in &touched {
                let Some(g) = global.exact(alloc, span) else { continue };
                match p.aux.words.exact_mut(alloc, span) {
                    Some(l) => {
                        let keep = start.unwrap_or(0).min(l.log.len());
                        if start.is_none() {
                            l.init.clone_from(&g.init);
                        }
                        l.log.truncate(keep);
                        l.log.extend_from_slice(&g.log[keep..]);
                        l.count = g.count;
                        l.overflow = g.overflow;
                    }
                    None => {
                        p.aux.words.insert(alloc, g.clone());
                    }
                }
            }
        }
    }

    fn drain_all(&mut self, arena: &mut Arena, observer: &mut dyn Observer) -> Result<bool, ExecError> {
        self.flush_deferred(observer, None);
        let mut any = false;
        for pi in 0..self.partitions.len() {
            let (env, partitions) = self.split();
            let p = &mut partitions[pi];
            let r = p.land(None, &env, arena, true).and_then(|a| Ok(a | p.apply_completions(&env)?));
            self.absorb(pi, observer);
            self.merge_words(&[pi]);
            if let Err(e) = r {
                observer.phase_end(self.round);
                return Err(e);
            }
            any |= r?;
        }
        if !self.partitions.is_empty() {
            observer.phase_end(self.round);
        }
        Ok(any)
    }

    fn settle_parked(&mut self, arena: &mut Arena, observer: &mut dyn Observer) -> Result<(bool, Vec<WarpId>), ExecError> {
        self.flush_deferred(observer, None);
        let mut retired = false;
        let mut inert = Vec::new();
        for pi in 0..self.partitions.len() {
            let (env, partitions) = self.split();
            let r = partitions[pi].settle_parked(&env, arena);
            self.absorb(pi, observer);
            match r {
                Ok((r, i)) => {
                    retired |= r;
                    inert.extend(i);
                }
                Err(e) => {
                    observer.phase_end(self.round);
                    return Err(e);
                }
            }
        }
        if retired {
            observer.phase_end(self.round);
        }
        Ok((retired, inert))
    }

    fn run_loop(&mut self, arena: &mut Arena, observer: &mut dyn Observer, pool: Option<&pool::Pool>) -> Result<RunStatus, ExecError> {
        let status = self.run_rounds(arena, observer, pool);
        // Whatever ended the loop, the held-back replay is delivered first.
        self.flush_deferred(observer, pool);
        status
    }

    fn run_rounds(&mut self, arena: &mut Arena, observer: &mut dyn Observer, pool: Option<&pool::Pool>) -> Result<RunStatus, ExecError> {
        self.turnover(arena, observer)?;
        loop {
            if self.round >= self.config.max_rounds {
                let mut attrs = BTreeMap::new();
                attrs.insert("max_rounds".into(), serde_json::json!(self.config.max_rounds));
                return Ok(RunStatus::Incomplete { reason: format!("round budget of {} exhausted", self.config.max_rounds), site: None, attrs });
            }
            let mut progress = self.parallel_phase(arena, observer, pool)?;
            progress |= self.serial_phase(arena, observer)?;
            progress |= self.turnover(arena, observer)?;
            self.round += 1;
            self.stats.rounds = self.round;
            let all_done = self.clc.unstarted() == 0 && self.partitions.iter().all(|p| p.finished());
            if all_done {
                while self.drain_all(arena, observer)? {}
                return Ok(RunStatus::Completed);
            }
            if !progress {
                if self.drain_all(arena, observer)? {
                    continue;
                }
                // Parked lanes of divergent warps run ahead (independent
                // thread scheduling): those that only exit retire.
                let (retired, inert) = self.settle_parked(arena, observer)?;
                if retired {
                    continue;
                }
                return Ok(self.diagnose_stall(&inert));
            }
        }
    }

    fn diagnose_stall(&self, inert: &[WarpId]) -> RunStatus {
        let mut blocked = Vec::new();
        let mut divergent = None;
        let mut after_exit = None;
        let mut per_partition: Vec<Vec<(WarpId, ResourceId, SiteId, WarpMask)>> = vec![Vec::new(); self.partitions.len()];
        for (pi, p) in self.partitions.iter().enumerate() {
            for c in &p.ctas {
                for w in &c.warps {
                    if let WarpStatus::Blocked(r) = w.status {
                        blocked.push((w.id, r));
                        per_partition[pi].push((w.id, r, self.program.site_of(w.pc), w.active));
                        if divergent.is_none() && crate::interp::is_divergent(w) && !inert.contains(&w.id) {
                            divergent = Some((w.id, self.program.site_of(w.pc), w.active));
                        }
                        if let ResourceId::Named { cta, .. } = r {
                            if after_exit.is_none() && p.aux.cta_exited.get(&cta).is_some_and(|m| *m != 0) {
                                after_exit = Some((w.id, self.program.site_of(w.pc), w.active));
                            }
                        }
                    }
                }
            }
        }
        let at = |w: WarpId, lanes: WarpMask| {
            let mut a = BTreeMap::new();
            a.insert("warp".to_string(), serde_json::json!(w.0));
            a.insert("lanes".to_string(), serde_json::json!(lanes.0));
            a
        };
        if let Some((w, site, lanes)) = after_exit.filter(|_| !self.config.stall_is_deadlock) {
            return RunStatus::Incomplete {
                attrs: at(w, lanes),
                reason: format!(
                    "named_barrier_after_exit (G8): no progress while warp {} waits on a named barrier of a CTA with exited warps; release of explicit-count barriers by exit is not modeled",
                    w.0
                ),
                site: Some(site),
            };
        }
        if let Some((w, site, lanes)) = divergent.filter(|_| !self.config.stall_is_deadlock) {
            return RunStatus::Incomplete {
                attrs: at(w, lanes),
                reason: format!("divergent_block: no progress while warp {} is blocked with a divergent mask", w.0),
                site: Some(site),
            };
        }
        // A provably stuck resource is a kernel error at the warp blocked on
        // it, not a generic deadlock.
        for (pi, warps) in per_partition.iter().enumerate() {
            let ids: Vec<ResourceId> = warps.iter().map(|w| w.1).collect();
            if let Some((res, err)) = self.partitions[pi].sync.stuck(&ids).into_iter().next() {
                let &(warp, _, site, lanes) = warps.iter().find(|w| w.1 == res).expect("stuck resource is blocked on");
                let message = match &err {
                    crate::sync::SyncError::Mbarrier(crate::sync::mbarrier::Error::TxUnderDelivered { gen, expected, completed }) => {
                        format!("deadlock: mbarrier transaction under-delivery: {completed} of {expected} bytes for phase {gen}")
                    }
                    other => format!("deadlock: {other}"),
                };
                let mut e = sched_error(ExecErrorKind::Protocol(err), self.kernel_index, warp, site, message);
                e.lanes = lanes;
                return RunStatus::Error(e);
            }
        }
        RunStatus::Deadlock { blocked }
    }

    pub fn leftovers(&self) -> Vec<(ResourceId, SyncError)> {
        let mut out = self.leftovers.clone();
        for p in &self.partitions {
            out.extend(p.sync.quiescent());
        }
        out.sort_by_cached_key(|(id, _)| format!("{id:?}"));
        out
    }

    pub fn pending_async_ops(&self) -> usize {
        self.partitions.iter().map(|p| p.sync.async_ops.len()).sum()
    }

    fn finish(&mut self, arena: &mut Arena, observer: &mut dyn Observer, status: &RunStatus) {
        if let Some(numerics) = &self.numerics {
            self.numeric_records = numerics.finish(arena);
        }
        let end = match status {
            RunStatus::Deadlock { .. } => WarpEnd::Deadlocked,
            RunStatus::Incomplete { .. } => WarpEnd::Budget,
            _ => WarpEnd::Error,
        };
        let mut blocked_events = Vec::new();
        for c in self.partitions.iter().flat_map(|p| p.ctas.iter()) {
            for w in &c.warps {
                if self.ends.contains_key(&w.id) {
                    continue;
                }
                if let WarpStatus::Blocked(r) = w.status {
                    blocked_events.push(SyncEvent {
                        kernel: self.kernel_index,
                        actor: Actor::Warp { warp: w.id, epoch: w.epoch },
                        seq: w.sync_seq,
                        site: self.program.site_of(w.pc),
                        frames: w.loop_frames(self.program),
                        lanes: w.active,
                        kind: SyncKind::Protocol {
                            cmds: vec![crate::observe::ProtocolCmd {
                                res: r,
                                cmd: blocked_cmd(r),
                                counts: Default::default(),
                                observed_parity: None,
                                outcome: None,
                            }],
                            collective: None,
                            issued: Vec::new(),
                            status: ProtocolStatus::BlockedAtExit,
                        },
                    });
                }
            }
        }
        if self.observing {
            for e in &blocked_events {
                observer.sync(e);
            }
        }
        let mut done = Vec::new();
        for c in self.partitions.iter().flat_map(|p| p.ctas.iter()) {
            for w in &c.warps {
                if !self.ends.contains_key(&w.id) {
                    done.push(w.id);
                }
            }
        }
        for w in done {
            self.ends.insert(w, end);
            observer.warp_done(w, end);
        }
        if self.observing {
            let mut ends = Vec::new();
            for c in self.partitions.iter().flat_map(|p| p.ctas.iter()) {
                ends.push(c.ctx.smem);
                ends.push(c.ctx.tmem);
                ends.extend(c.warps.iter().filter_map(|w| w.local));
                ends.extend(c.warps.iter().filter_map(|w| w.regbuf));
            }
            for a in ends {
                self.host_event(observer, SyncKind::AllocEnd { alloc: a });
            }
        }
        self.stats.instrs = self.retired_instrs + self.partitions.iter().map(|p| p.counters.instrs).sum::<u64>();
        self.stats.completions = self.retired_completions + self.partitions.iter().map(|p| p.completions).sum::<u64>();
        self.stats.cancelled_cluster_count = self.clc.cancelled();
        observer.end_launch(&LaunchInfo { program: self.program, kernel_index: self.kernel_index, shape: self.shape, arena });
    }
}

/// A representative command naming what a warp was blocked on.
fn blocked_cmd(r: ResourceId) -> SyncCmd {
    match r {
        ResourceId::Mbarrier { .. } => SyncCmd::Mbarrier(mbarrier::Cmd::WaitParity { parity: 0 }),
        ResourceId::Named { .. } => SyncCmd::Named(crate::sync::named::Cmd::Resume { gen: 0 }),
        ResourceId::Cluster { .. } => SyncCmd::Cluster(cluster::Cmd::Wait { warp: 0, mask: 0, aligned: true }),
        ResourceId::AsyncGroup { .. } => SyncCmd::AsyncGroup(async_group::Cmd::Wait { n: 0, read: false }),
        ResourceId::TcgenLifecycle { .. } => SyncCmd::Tcgen(crate::sync::tcgen::Cmd::Relinquish { who: crate::sync::tcgen::Who::One(0) }),
        ResourceId::RegPool { .. } => SyncCmd::RegPool(setmaxnreg::Cmd::Poll { wg: 0 }),
        _ => SyncCmd::TcgenGroup(0),
    }
}

/// `(base, width, n)`: one word per element of the dtype, each with its own
/// history, never one word over the whole buffer. Fails closed with or
/// without an observer.
fn sync_word_array(b: &crate::program::BufferDecl, offset: u64, len: u64) -> Result<(u64, u64, u64), String> {
    let bits = b.dtype.bits() as u64;
    if bits == 0 || !bits.is_multiple_of(8) || !len.is_multiple_of(bits / 8) {
        return Err(format!(
            "sync_words buffer {}: {len} bytes are not a whole number of {}-bit words; declared-word verdicts are not modelled for sub-word sizes",
            b.name, bits
        ));
    }
    let w = bits / 8;
    Ok((offset, w, len / w))
}

fn word_value(arena: &Arena, alloc: AllocId, span: ByteSpan) -> u64 {
    let mut b = [0u8; 8];
    let n = span.len.min(8) as usize;
    arena.read_raw_into(alloc, ByteSpan::new(span.start, n as u64), &mut b[..n]);
    u64::from_le_bytes(b)
}

/// Largest `tcgen05.alloc.exclusive` column count on `arch` (PTX Table 58).
pub fn exclusive_tmem_columns(arch: Option<&str>) -> u32 {
    match arch {
        Some(a) if a.starts_with("sm_107") => 576,
        _ => crate::sync::tcgen::TMEM_COLUMNS,
    }
}

pub fn cta_of(shape: &LaunchShape, w: WarpId) -> CtaId {
    CtaId(w.0 / shape.warps_per_cta().max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cluster_coords_roundtrip() {
        let shape = LaunchShape { grid: [4, 2, 2], cluster: [2, 1, 2], block: [32, 1, 1], smem_bytes: 0 };
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..4 {
                    let (id, rank) = cluster_of(&shape, [x, y, z]);
                    assert_eq!(cta_coords(&shape, id, rank), [x, y, z]);
                }
            }
        }
    }
}
