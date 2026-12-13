//! A launch's static part as the checker takes it (built from [`LaunchInfo`] and the host's `AllocBegin`s), the
//! tables a launch's steps read, and the report.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use numsim_core::arena::{AllocId, ByteSpan, Owner, Space};
use numsim_core::observe::LaunchInfo;
use numsim_core::program::{LinkDecl, PermKind, PermSource, Sem};
use numsim_core::sync::async_group;

use crate::{LaunchState, StateReport};
use crate::{
    AsyncGroupDomain, CheckFailure, Completion, Contract, Domain, DynamicOpId, LaneAccess, LaunchTopology, LinkInfo,
    MarkerInfo, MemoryOrder, MemoryScope, OperationContext, PhysicalAccessSpace, PhysicalAllocationId,
    PhysicalByteSpan, Protocol, WarpMask,
};

#[derive(Clone, Debug, Default)]
pub struct LaunchReport {
    pub kernel: u32,
    pub errors: Vec<String>,
    pub incomplete: Vec<String>,
    pub warnings: Vec<String>,
    pub counters: Vec<(&'static str, u64)>,
}

impl LaunchReport {
    pub fn unchecked(kernel: u32, execution: Option<&CheckFailure>) -> LaunchReport {
        let mut report = LaunchReport {
            kernel,
            warnings: vec!["count-only (MKCHECK_COUNT_ONLY=1): the launch ran without the MK checker, nothing was checked".into()],
            ..LaunchReport::default()
        };
        match execution {
            Some(e) if e.is_incomplete() => report.incomplete.push(e.to_string()),
            Some(e) => report.errors.push(e.to_string()),
            None => {}
        }
        report
    }

    pub fn verdict(&self) -> &'static str {
        if !self.errors.is_empty() {
            "error"
        } else if !self.incomplete.is_empty() {
            "incomplete"
        } else {
            "clean"
        }
    }
}

/// A TMA reads a descriptor image device code wrote only if some thread of its
/// CTA executed a `fence.proxy.tensormap::generic.acquire` of it in this
/// launch, and, for a write of an earlier launch, the issuing thread itself at
/// GPU scope. Images only the host wrote need none. Which lane must acquire
/// after which write within a launch is the checker's.
#[derive(Clone, Default)]
pub(super) struct Descriptors {
    launch: u32,
    written: HashMap<(AllocId, u64), u32>,
    /// What each Lamport record holds after the earlier launches (impl-contracts §9).
    lamport: crate::fasthash::HashMap<crate::PhysicalByteSpan, crate::lamport::Start>,
}

pub(super) const DESCRIPTOR_BYTES: u64 = 128;

/// Unchanged while the launch runs, except the launch state; shared by the
/// streams of a phase.
pub(super) struct Shared {
    pub(super) kernel: u32,
    pub(super) topology: LaunchTopology,
    pub(super) state: LaunchState,
    pub(super) markers: Vec<MarkerSetup>,
    pub(super) permissions: Vec<PermSetup>,
    pub(super) site_buffers: Vec<Box<[Option<(Arc<str>, Option<usize>)>]>>,
    pub(super) order: CtaOrder,
    pub(super) descriptor_launch: u32,
}

pub(super) struct MarkerSetup {
    pub(super) info: Arc<MarkerInfo>,
    pub(super) resources: Box<[(usize, Option<u64>)]>,
}

pub(super) struct PermSetup {
    pub(super) kind: PermKind,
    pub(super) resource: usize,
    pub(super) buffer: Arc<str>,
    pub(super) scope: Arc<str>,
    pub(super) dtype: Arc<str>,
    pub(super) collection: Option<u64>,
}

impl Shared {
    pub(super) fn declare_word(&self, tables: &Tables, alloc: AllocId, span: ByteSpan, value: u64) {
        if let Some((_, bytes)) = tables.span(alloc, span) {
            self.state.declare_word(bytes, value);
        }
    }

    pub(super) fn cluster_of_cta(&self, cta: u32) -> usize {
        self.order.cta(cta) as usize / self.topology.ctas_per_cluster().max(1)
    }

    pub(super) fn cluster_of_warp(&self, warp: u32) -> usize {
        self.cluster_of_cta(warp / self.order.warps_per_cta)
    }

    /// The buffer an instruction's pointer operand names, and its resource.
    pub(super) fn site_buffer(&self, site: u32, operand: u8) -> Option<&(Arc<str>, Option<usize>)> {
        self.site_buffers.get(site as usize)?.get(usize::from(operand))?.as_ref()
    }
}

/// Changed only by the launch's own stream (host steps; a phase's [`Delta`]s
/// at its end), read by the forked streams.
#[derive(Clone, Default)]
pub(super) struct Tables {
    pub(super) storage: HashMap<AllocId, (PhysicalAccessSpace, u64)>,
    pub(super) parameters: HashSet<AllocId>,
    pub(super) resource_at: HashMap<usize, (AllocId, u64, u64)>,
    pub(super) written: HashMap<(AllocId, u64), u32>,
}

impl Tables {
    pub(super) fn storage(&self, alloc: AllocId) -> Option<(PhysicalAccessSpace, u64)> {
        self.storage.get(&alloc).copied()
    }

    pub(super) fn span(&self, alloc: AllocId, span: ByteSpan) -> Option<(PhysicalAccessSpace, PhysicalByteSpan)> {
        let &(space, key) = self.storage.get(&alloc)?;
        let bytes = PhysicalByteSpan::new(PhysicalAllocationId::new(key), span.start as usize, span.len as usize).ok()?;
        Some((space, bytes))
    }

    /// An allocation the launch begins (`cta`: its owner, `u32::MAX` for the launch's own).
    pub(super) fn alloc_begin(&mut self, order: &CtaOrder, alloc: AllocId, space: Space, cta: u32) {
        let owner = if cta == u32::MAX { Owner::Launch } else { Owner::Cta(cta) };
        if let Some(key) = storage_key(space, order.owner(owner), alloc) {
            self.storage.insert(alloc, key);
        }
        if space == Space::Param {
            self.parameters.insert(alloc);
        }
    }
}

/// A phase's table changes, applied at its end.
#[derive(Default)]
pub(super) struct Delta {
    pub(super) resource_at: HashMap<usize, (AllocId, u64, u64)>,
    pub(super) written: HashSet<(AllocId, u64)>,
}

impl Delta {
    pub(super) fn merge(&mut self, other: Delta) {
        self.resource_at.extend(other.resource_at);
        self.written.extend(other.written);
    }

    /// Only while no forked stream holds the tables.
    pub(super) fn apply(&mut self, shared: &Shared, tables: &mut Arc<Tables>) {
        if self.resource_at.is_empty() && self.written.is_empty() {
            return;
        }
        let launch = shared.descriptor_launch;
        let tables = Arc::make_mut(tables);
        tables.resource_at.extend(self.resource_at.drain());
        for block in self.written.drain() {
            tables.written.insert(block, launch);
        }
    }
}

/// The static part of a launch and its tables; `descriptors`: the descriptor images earlier launches wrote.
pub(super) fn open(info: &LaunchInfo<'_>, descriptors: Descriptors) -> (Arc<Shared>, Arc<Tables>) {
    let shape = info.shape;
    let topology = LaunchTopology::new(
        shape.num_clusters() as usize,
        shape.ctas_per_cluster().max(1) as usize,
        shape.warps_per_cta() as usize,
    )
    .expect("a valid launch shape");
    let order = CtaOrder::new(&shape);
    let mut tables = Tables { written: descriptors.written, ..Tables::default() };
    for (id, a) in info.arena.iter() {
        if let Some(key) = storage_key(a.space, order.owner(a.owner), id) {
            tables.storage.insert(id, key);
        }
        if a.space == Space::Param {
            tables.parameters.insert(id);
        }
    }
    let program = info.program;
    let mut resources = HashMap::new();
    let names = program
        .markers
        .iter()
        .filter_map(|m| m.link.as_ref())
        .flat_map(|link| link.resources.iter().map(|r| r.name.as_str()))
        .chain(program.permissions.iter().map(|p| p.buffer.as_str()));
    for name in names {
        let next = resources.len();
        resources.entry(name).or_insert(next);
    }
    let itemsizes = program.buffers.iter().map(|b| u64::from(b.dtype.elem.bits()).div_ceil(8)).collect::<Vec<_>>();
    let markers: Vec<MarkerSetup> = program
        .markers
        .iter()
        .map(|decl| {
            let resource_bufs = decl.link.iter().flat_map(|link| &link.resources).map(|r| {
                (resources[r.name.as_str()], r.buf.map(|buf| itemsizes.get(buf.0 as usize).copied().unwrap_or(0)))
            });
            MarkerSetup {
                info: Arc::new(MarkerInfo {
                    kind: decl.kind,
                    task: decl.task.as_ref().map(|task| (Arc::from(task.name.as_str()), task.cluster)),
                    link: decl.link.as_ref().map(|link| link_info(link, &resources)),
                }),
                resources: resource_bufs.collect(),
            }
        })
        .collect();
    let permissions = program
        .permissions
        .iter()
        .map(|decl| PermSetup {
            kind: decl.kind,
            resource: resources[decl.buffer.as_str()],
            buffer: decl.buffer.as_str().into(),
            scope: if decl.scope == "tensormap" { "global".into() } else { decl.scope.as_str().into() },
            dtype: decl.dtype.as_str().into(),
            collection: match decl.source {
                PermSource::Collection(id) => Some(id),
                _ => None,
            },
        })
        .collect();
    let site_buffers = program
        .sites
        .iter()
        .map(|site| {
            let buffers = site.buffers.iter().map(|buffer| buffer.as_deref().map(|name| (Arc::from(name), resources.get(name).copied())));
            buffers.collect()
        })
        .collect();
    let mut shared = Shared {
        kernel: info.kernel_index,
        topology,
        state: LaunchState::new(
            topology,
            tables.storage.iter().filter(|(_, (space, _))| *space == PhysicalAccessSpace::Global).map(|(id, &(_, key))| (key, info.arena.get(*id).size as usize)),
            generic_only(program),
            markers.iter().filter_map(|m| m.info.link.as_ref()).filter(|link| link.contract == Contract::Counter).flat_map(|link| link.resources.iter().copied()),
        ),
        markers,
        permissions,
        site_buffers,
        order,
        descriptor_launch: descriptors.launch + 1,
    };
    shared.state.lamport_start = descriptors.lamport;
    if program.requirements.overlapping_launch {
        // Every thread starts overlapping the prerequisite grid.
        for warp in 0..shared.topology.warp_count() {
            shared.state.grid_dependency(&operation(warp, 0, 0, WarpMask::ALL), false);
        }
    }
    (Arc::new(shared), Arc::new(tables))
}

/// The launch's report (`failure`: the first failure its steps or its execution met) and the descriptor images
/// written so far.
pub(super) fn close(
    shared: Arc<Shared>,
    mut tables: Arc<Tables>,
    mut delta: Delta,
    failure: Option<CheckFailure>,
) -> (LaunchReport, Descriptors) {
    let lamport = if failure.is_none() { shared.state.lamport_finish() } else { shared.state.lamport_start.clone() };
    let report: StateReport = shared.state.finish(failure.as_ref());
    delta.apply(&shared, &mut tables);
    let tables = Arc::try_unwrap(tables).unwrap_or_else(|t| (*t).clone());
    let descriptors = Descriptors { launch: shared.descriptor_launch, written: tables.written, lamport };
    let report = LaunchReport {
        kernel: shared.kernel,
        errors: report.errors,
        incomplete: report.incomplete,
        warnings: report.warnings,
        counters: shared.state.counters().snapshot(),
    };
    // A large launch's checker state is millions of small allocations:
    // free them off the caller's path.
    std::thread::spawn(move || drop(shared));
    (report, descriptors)
}

/// The checker numbers CTAs cluster-major (`LaunchTopology`); the interpreter
/// numbers them in grid order.
pub(super) struct CtaOrder {
    index: Vec<u32>,
    pub(super) warps_per_cta: u32,
}

impl CtaOrder {
    fn new(shape: &numsim_core::program::LaunchShape) -> Self {
        let [gx, gy, gz] = shape.grid;
        let per_cluster = shape.ctas_per_cluster().max(1);
        let index = (0..gx * gy * gz)
            .map(|c| {
                let (cluster, rank) = numsim_core::sched::cluster_of(shape, [c % gx, (c / gx) % gy, c / (gx * gy)]);
                cluster * per_cluster + rank
            })
            .collect();
        Self { index, warps_per_cta: shape.warps_per_cta().max(1) }
    }

    pub(super) fn cta(&self, cta: u32) -> u32 {
        self.index.get(cta as usize).copied().unwrap_or(cta)
    }

    pub(super) fn warp(&self, warp: u32) -> u32 {
        self.cta(warp / self.warps_per_cta) * self.warps_per_cta + warp % self.warps_per_cta
    }

    pub(super) fn owner(&self, owner: Owner) -> Option<u64> {
        match owner {
            Owner::Cta(cta) => Some(u64::from(self.cta(cta))),
            _ => None,
        }
    }
}

/// Kernel parameters (a `__grid_constant__` TensorMap descriptor) are
/// launch-constant global bytes: reading them needs a permission.
fn storage_key(space: Space, cta: Option<u64>, id: AllocId) -> Option<(PhysicalAccessSpace, u64)> {
    match space {
        Space::Global | Space::Param => Some((PhysicalAccessSpace::Global, u64::from(id.0))),
        Space::Shared => Some((PhysicalAccessSpace::Shared, cta?)),
        Space::Tmem => Some((PhysicalAccessSpace::Tmem, cta?)),
        Space::Local | Space::Reg => None,
    }
}

pub(super) fn group_domain(domain: async_group::Domain) -> AsyncGroupDomain {
    match domain {
        async_group::Domain::Bulk => AsyncGroupDomain::Bulk,
        _ => AsyncGroupDomain::CpAsync,
    }
}

/// PTX atom/red are never weak: without `.sem` they are `.relaxed`, without a
/// scope `.gpu`.
pub(super) fn semantics(sem: Sem, scope: MemoryScope, atomic: bool) -> (MemoryOrder, Option<MemoryScope>) {
    let order = match sem {
        Sem::Weak if atomic => MemoryOrder::Relaxed,
        Sem::Weak => MemoryOrder::Weak,
        Sem::Relaxed | Sem::Volatile | Sem::Mmio => MemoryOrder::Relaxed,
        Sem::Acquire => MemoryOrder::Acquire,
        Sem::Release => MemoryOrder::Release,
        Sem::AcqRel => MemoryOrder::AcqRel,
        Sem::Sc => MemoryOrder::Sc,
    };
    let scope = match sem {
        Sem::Volatile | Sem::Mmio => Some(MemoryScope::Sys),
        _ if order == MemoryOrder::Weak => None,
        _ => Some(scope),
    };
    (order, scope)
}

pub(super) fn operation(warp: usize, site: u32, epoch: u64, lanes: WarpMask) -> OperationContext {
    OperationContext::new(DynamicOpId::new(warp, u64::from(site), epoch), lanes)
}

pub(super) fn lane_accesses(mut spans: Vec<(usize, PhysicalByteSpan)>) -> (Vec<LaneAccess>, WarpMask) {
    spans.sort_by_key(|&(lane, _)| lane);
    let mut lanes = Vec::new();
    let mut mask = WarpMask::NONE;
    for group in spans.chunk_by(|a, b| a.0 == b.0) {
        let lane = group[0].0;
        lanes.push(match group {
            [(_, span)] => LaneAccess::one(lane, *span),
            _ => LaneAccess::new(lane, group.iter().map(|&(_, span)| span).collect()),
        });
        mask = mask.or(WarpMask(1 << lane));
    }
    (lanes, mask)
}

fn link_info(link: &LinkDecl, resources: &HashMap<&str, usize>) -> LinkInfo {
    LinkInfo {
        link: link.link,
        site: link.site,
        contract: Contract::parse(&link.contract),
        protocol: Protocol::parse(&link.launch),
        completion: Completion::parse(&link.completion),
        domain: Domain::parse(&link.domain),
        contract_name: link.contract.as_str().into(),
        protocol_name: link.launch.as_str().into(),
        completion_name: link.completion.as_str().into(),
        resources: link.resources.iter().map(|r| resources[r.name.as_str()]).collect(),
    }
}

fn generic_only(program: &numsim_core::program::Program) -> bool {
    use numsim_core::program::Instr;
    !program.requirements.implicit_tmem
        && !program.buffers.iter().any(|b| b.space == numsim_core::arena::Space::Tmem)
        && !program.code.iter().any(|ins| {
            matches!(
                ins,
                Instr::Tma(..)
                    | Instr::BulkCopy(..)
                    | Instr::StBulk { .. }
                    | Instr::ClcTryCancel { .. }
                    | Instr::TensorMapReplace { .. }
                    | Instr::TensorMapCopyFence { .. }
                    | Instr::TcgenAlloc { .. }
                    | Instr::TcgenDealloc { .. }
                    | Instr::TcgenRelinquish { .. }
                    | Instr::TcgenCommit { .. }
                    | Instr::TcgenLd(..)
                    | Instr::TcgenSt(..)
                    | Instr::TcgenWait { .. }
                    | Instr::TcgenCp(..)
                    | Instr::TcgenMma(..)
            )
        })
}
