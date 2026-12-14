//! The engine side of the effect contract: turns one run's observer callbacks into [`Step`]s for an
//! [`EffectSink`] (tools/docs/megaverify/effect-contract.md).
//!
//! It keeps the engine's own bookkeeping that the facts need: each thread's async-group queues (the members of a
//! committed group), the steps of the asynchronous operations and the host. It derives no order and no verdict.
//!
//! A partition of one cluster that the engine replays on its own thread gets a stream of its own: the cluster's
//! bookkeeping is lent to it, and its steps go to a sink the launch's sink forks.

use std::collections::HashMap;
use std::sync::Arc;

use crate::arena::{AllocId, ByteSpan};
use crate::effect::{
    Agent, CompletionTarget, Effect, EffectSink, ForkedSink, LinkOp, LinkWhat, ObjId, PermKind, PermStatus, Permission,
    Step, StepId, TcgenLifecycle, WriteRef,
};
use crate::observe::{
    Access, AccessKind, Actor, ForkedObserver, LaunchInfo, MarkerEvent, Observer, PartitionInfo, ProtocolCmd, ProtocolStatus,
    PublishTarget, SyncEvent, SyncKind, WarpEnd, WarpId, WordWriter,
};
use crate::program::{MarkerKind, Program};
use crate::site::SiteId;
use crate::sync::completion::{AsyncId, ResourceId};
use crate::sync::{async_group, cluster, mbarrier, named, tcgen, FxBuild, Outcome, SyncCmd};
use crate::value::LaneMask;

/// An [`Observer`] that hands each step to `sink`; a forked partition's steps go to a sink `sink` forks.
pub struct EffectAdapter<S: EffectSink> {
    pub sink: S,
    launch: Option<Launch>,
}

impl<S: EffectSink> EffectAdapter<S> {
    pub fn new(sink: S) -> Self {
        EffectAdapter { sink, launch: None }
    }
}

struct Launch {
    stream: Stream,
    clusters: Clusters,
    host_seq: u64,
}

/// What the steps are built from that does not change during a launch.
struct Static {
    markers: Vec<crate::program::MarkerDecl>,
    perm_kinds: Vec<PermKind>,
    shape: crate::program::LaunchShape,
    /// [`EffectSink::reads_async_accesses`].
    async_accesses: bool,
}

impl Static {
    fn cluster_of_cta(&self, cta: u32) -> u32 {
        let [gx, gy, _] = self.shape.grid;
        let (gx, gy) = (gx.max(1), gy.max(1));
        crate::sched::cluster_of(&self.shape, [cta % gx, (cta / gx) % gy, cta / (gx * gy)]).0
    }

    fn cluster_of_warp(&self, warp: WarpId) -> u32 {
        self.cluster_of_cta(warp.0 / self.shape.warps_per_cta().max(1))
    }
}

/// One delivery stream (the launch's, or a forked partition's): the instruction being collected.
struct Stream {
    st: Arc<Static>,
    /// The instruction being collected: its warp and epoch, lanes, site and raw events.
    current: Option<(WarpId, u64)>,
    lanes: LaneMask,
    site: SiteId,
    events: Vec<Raw>,
    /// The step's effects buffer, reused.
    effects: Vec<Effect>,
    /// The operations the instruction being collected issued.
    issued: Vec<AsyncId>,
    /// Accesses of earlier operations that arrived while the instruction was collected: each is its operation's
    /// step, delivered after the instruction's.
    landed: Vec<(AsyncId, SiteId, Effect)>,
    scratch: Scratch,
}

/// What `flush` gathers from one instruction's raw events before building its effects; buffers reused.
#[derive(Default)]
struct Scratch {
    /// Protocol outcomes of arrivals, by (object, generation): (count, drop, completed).
    arrivals: Vec<((ResourceId, u64), (u64, bool, bool))>,
    /// Cluster barriers: the participant warps.
    participants: Vec<(ResourceId, u64)>,
    /// Word writes the instruction left: (allocation, span, lane, value).
    /// Word writes: allocation, span, lane, value, the write it follows in coherence order.
    written: Vec<(AllocId, ByteSpan, u8, u64, Option<WriteRef>)>,
    /// Accesses of operations the instruction issued (tcgen05.ld/st), by operation.
    delivered: Vec<(AsyncId, Effect)>,
}

impl Scratch {
    fn arrival(&self, key: (ResourceId, u64)) -> Option<(u64, bool, bool)> {
        self.arrivals.iter().rev().find(|(k, _)| *k == key).map(|&(_, a)| a)
    }

    fn take_delivered(&mut self, op: AsyncId) -> Vec<Effect> {
        if self.delivered.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut i = 0;
        while i < self.delivered.len() {
            if self.delivered[i].0 == op {
                out.push(self.delivered.remove(i).1);
            } else {
                i += 1;
            }
        }
        out
    }
}

/// One cluster's state that later steps need; lent to the stream that delivers the cluster's steps.
#[derive(Default)]
struct Local {
    /// Per (warp, lane, domain): operations issued since the last commit.
    open_groups: HashMap<(WarpId, u8, async_group::Domain), Vec<AsyncId>, FxBuild>,
    /// Threads (named barriers) or warps (cluster barriers) that arrived on each generation: the engine reports
    /// no completing arrival for these.
    named_threads: HashMap<(ObjId, u64), u64, FxBuild>,
    /// Per operation the cluster's partition issued, by its index ([`crate::sched::op_origin`]): its steps so far.
    async_seq: Vec<u32>,
    last_epoch: HashMap<WarpId, u64, FxBuild>,
}

impl Local {
    /// The next step number of `op`, an operation of this cluster's partition.
    fn next_async_seq(&mut self, op: AsyncId) -> u64 {
        let (_, i) = crate::sched::op_origin(op);
        if i >= self.async_seq.len() {
            self.async_seq.resize(i + 1, 0);
        }
        let seq = self.async_seq[i];
        self.async_seq[i] += 1;
        u64::from(seq)
    }
}

trait Locals {
    fn warp(&mut self, warp: WarpId) -> &mut Local;
    /// The state of the cluster whose partition issued `op`.
    fn op(&mut self, op: AsyncId) -> &mut Local;
}

/// The launch's clusters' states, those not lent to a forked stream.
struct Clusters {
    st: Arc<Static>,
    parts: HashMap<u32, Box<Local>, FxBuild>,
}

impl Locals for Clusters {
    fn warp(&mut self, warp: WarpId) -> &mut Local {
        self.parts.entry(self.st.cluster_of_warp(warp)).or_default()
    }

    fn op(&mut self, op: AsyncId) -> &mut Local {
        self.parts.entry(crate::sched::op_origin(op).0).or_default()
    }
}

/// A forked stream's one cluster: a forked partition holds one cluster, and issued every operation it delivers.
struct Lent {
    local: Box<Local>,
    cluster: u32,
}

impl Locals for Lent {
    fn warp(&mut self, _warp: WarpId) -> &mut Local {
        &mut self.local
    }

    fn op(&mut self, op: AsyncId) -> &mut Local {
        debug_assert_eq!(crate::sched::op_origin(op).0, self.cluster, "an operation of another partition");
        &mut self.local
    }
}

enum Raw {
    Access(Effect),
    AsyncAccess(AsyncId, Effect),
    Sync(SyncEvent),
}

/// The write a history entry names: `None` for a write no step reports as written (an asynchronous landing, a
/// fill), which no checker's history holds.
fn write_ref(w: WordWriter) -> Option<WriteRef> {
    match w {
        WordWriter::Init => Some(WriteRef::Init),
        WordWriter::Store { warp, epoch, lane } => Some(WriteRef::Write { step: StepId { agent: Agent::Warp(warp), seq: epoch }, lane }),
        WordWriter::Other => None,
    }
}

fn obj(res: ResourceId) -> Option<ObjId> {
    match res {
        ResourceId::Mbarrier { cta, alloc, offset } => Some(ObjId::Mbarrier { cta, alloc, offset }),
        ResourceId::Named { cta, id } => Some(ObjId::Named { cta, id }),
        ResourceId::Cluster { cluster } => Some(ObjId::Cluster { cluster }),
        ResourceId::Grid => Some(ObjId::Grid),
        _ => None,
    }
}

fn access_effect(a: &Access<'_>, written: Vec<(u8, ByteSpan, u64)>) -> Effect {
    Effect::Access {
        kind: a.kind,
        alloc: a.alloc,
        space: a.space,
        spans: a.per_lane().collect(),
        proxy: a.proxy,
        sem: a.sem,
        scope: a.scope,
        atomic: a.atomic,
        returns_value: a.returns_value,
        window: a.window,
        operand: a.operand,
        reads_from: Vec::new(),
        written,
    }
}

impl Static {
    fn new(info: &LaunchInfo<'_>, async_accesses: bool) -> Self {
        let program: &Program = info.program;
        Static {
            markers: program.markers.clone(),
            perm_kinds: program
                .permissions
                .iter()
                .map(|p| match p.kind {
                    crate::program::PermKind::Write => PermKind::Write,
                    crate::program::PermKind::Read => PermKind::Read,
                    crate::program::PermKind::Add => PermKind::Add,
                    crate::program::PermKind::Append => PermKind::Append,
                })
                .collect(),
            shape: info.shape,
            async_accesses,
        }
    }
}

type Emit<'a> = &'a mut dyn FnMut(&Step);

impl Stream {
    fn new(st: Arc<Static>) -> Self {
        Stream {
            st,
            current: None,
            lanes: LaneMask::NONE,
            site: SiteId::NONE,
            events: Vec::new(),
            effects: Vec::new(),
            issued: Vec::new(),
            landed: Vec::new(),
            scratch: Scratch::default(),
        }
    }

    fn async_step(&mut self, locals: &mut dyn Locals, op: AsyncId, site: SiteId, effect: Effect, emit: Emit<'_>) {
        let id = StepId { agent: Agent::Async(op), seq: locals.op(op).next_async_seq(op) };
        self.emit_one(id, LaneMask::NONE, site, effect, emit);
    }

    /// A step of one effect, built in the reused effects buffer.
    fn emit_one(&mut self, id: StepId, lanes: LaneMask, site: SiteId, effect: Effect, emit: Emit<'_>) {
        let mut effects = std::mem::take(&mut self.effects);
        effects.push(effect);
        let mut step = Step { id, lanes, site, effects };
        emit(&step);
        step.effects.clear();
        self.effects = step.effects;
    }

    fn collect(&mut self, locals: &mut dyn Locals, warp: WarpId, epoch: u64, lanes: LaneMask, site: SiteId, raw: Raw, emit: Emit<'_>) {
        if self.current.is_some_and(|c| c != (warp, epoch)) {
            self.flush(locals, emit);
        }
        if self.current.is_none() {
            self.current = Some((warp, epoch));
            self.site = site;
        }
        self.lanes = self.lanes.or(lanes);
        self.events.push(raw);
    }

    fn flush(&mut self, locals: &mut dyn Locals, emit: Emit<'_>) {
        let Some((warp, epoch)) = self.current.take() else { return };
        self.issued.clear();
        let id = StepId { agent: Agent::Warp(warp), seq: epoch };
        let local = locals.warp(warp);
        local.last_epoch.insert(warp, epoch);
        let mut events = std::mem::take(&mut self.events);
        let lanes = std::mem::replace(&mut self.lanes, LaneMask::NONE);
        let site = self.site;

        // Protocol outcomes the W5 events need, the cluster barriers' participants, and the word writes.
        let mut scratch = std::mem::take(&mut self.scratch);
        let mut has_delivered = false;
        for raw in &events {
            match raw {
                Raw::Sync(SyncEvent { kind: SyncKind::Protocol { cmds, status, .. }, .. }) => {
                    for c in cmds {
                        if let Some(p) = c.counts.participants {
                            scratch.participants.push((c.res, u64::from(p)));
                        }
                        if !matches!(status, ProtocolStatus::Committed) {
                            continue;
                        }
                        let arrival = match (c.cmd, c.outcome) {
                            (
                                SyncCmd::Mbarrier(mbarrier::Cmd::Arrive { count, drop, .. }),
                                Some(Outcome::Mbarrier(mbarrier::Outcome::Arrived { gen, completed, .. })),
                            ) => (gen, (count, drop, completed)),
                            (_, Some(Outcome::Named(named::Outcome::Arrived { gen, completed }))) => (gen, (0, false, completed)),
                            (_, Some(Outcome::Cluster(cluster::Outcome::Arrived { gen, completed, .. }))) => {
                                (gen, (0, false, completed))
                            }
                            _ => continue,
                        };
                        scratch.arrivals.push(((c.res, arrival.0), arrival.1));
                    }
                }
                Raw::Sync(SyncEvent { kind: SyncKind::WordWrite { alloc, span, value, previous }, lanes, .. }) => {
                    if let Some(lane) = lanes.first() {
                        scratch.written.push((*alloc, *span, lane as u8, *value, previous.and_then(write_ref)));
                    }
                }
                Raw::AsyncAccess(..) => has_delivered = true,
                _ => {}
            }
        }
        // Accesses of operations this instruction issued (tcgen05.ld/st) travel with their issue, which may precede
        // them.
        if has_delivered {
            for raw in &mut events {
                if let Raw::AsyncAccess(op, e) = raw {
                    scratch.delivered.push((*op, std::mem::replace(e, Effect::GridDependency { wait: false })));
                }
            }
        }
        let mut effects = std::mem::take(&mut self.effects);
        for raw in events.drain(..) {
            match raw {
                Raw::AsyncAccess(..) => {}
                Raw::Access(mut e) => {
                    if let Effect::Access { alloc, kind, spans, written: values, reads_from, .. } = &mut e {
                        if !scratch.written.is_empty() {
                            for &(lane, span) in spans.iter() {
                                if let Some(&(_, _, _, value, previous)) =
                                    scratch.written.iter().find(|w| w.0 == *alloc && w.1 == span && w.2 == lane)
                                {
                                    values.push((lane, span, value));
                                    if let (AccessKind::Rmw, Some(previous)) = (*kind, previous) {
                                        reads_from.push((lane, previous));
                                    }
                                }
                            }
                        }
                    }
                    effects.push(e);
                }
                Raw::Sync(e) => self.sync_effects(locals, warp, e, &mut scratch, &mut effects),
            }
        }
        self.events = events;
        scratch.arrivals.clear();
        scratch.participants.clear();
        scratch.written.clear();
        scratch.delivered.clear();
        self.scratch = scratch;
        let mut step = Step { id, lanes, site, effects };
        emit(&step);
        step.effects.clear();
        self.effects = step.effects;
        if !self.landed.is_empty() {
            let mut landed = std::mem::take(&mut self.landed);
            for (op, site, e) in landed.drain(..) {
                self.async_step(locals, op, site, e, emit);
            }
            self.landed = landed;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sync_effects(
        &mut self,
        locals: &mut dyn Locals,
        warp: WarpId,
        e: SyncEvent,
        scratch: &mut Scratch,
        out: &mut Vec<Effect>,
    ) {
        let e = match e {
            SyncEvent { kind: SyncKind::Marker(m), .. } => return out.extend(self.marker(*m)),
            SyncEvent {
                kind: SyncKind::AsyncIssue { op, kind, class, proxy, group, accesses, tcgen, preds, footprint, targets, restricted },
                lanes,
                ..
            } => {
                let lane = lanes.first().unwrap_or(0) as u8;
                if let Some(domain) = group {
                    locals.warp(warp).open_groups.entry((warp, lane, domain)).or_default().push(op);
                }
                let completes = targets
                    .iter()
                    .filter_map(|t| obj(t.res).map(|o| CompletionTarget { obj: o, gen: t.gen, tx: t.bytes, arrivals: t.arrivals }))
                    .collect();
                return out.push(Effect::AsyncIssue(Box::new(crate::effect::AsyncIssue {
                    op,
                    kind,
                    class,
                    proxy,
                    lanes,
                    group,
                    accesses,
                    footprint,
                    delivered: scratch.take_delivered(op),
                    preds,
                    tcgen,
                    completes,
                    restricted,
                })));
            }
            e => e,
        };
        match &e.kind {
            SyncKind::WarpSync { mask, collective } => out.push(Effect::WarpSync { mask: *mask, collective: *collective }),
            SyncKind::GridDependency { wait } => out.push(Effect::GridDependency { wait: *wait }),
            SyncKind::Fence(f) => out.push(Effect::Fence { fence: *f, lanes: e.lanes }),
            SyncKind::Arrive { obj: res, phase, release, scope, expected } => {
                let Some(o) = obj(*res) else { return };
                // An mbarrier arrival is a fact only once its protocol command committed.
                let (count, drop, mut completed) = match (scratch.arrival((*res, *phase)), o) {
                    (Some(a), _) => a,
                    (None, ObjId::Mbarrier { .. }) => return,
                    (None, _) => (0, false, false),
                };
                out.push(Effect::Arrive {
                    obj: o,
                    gen: *phase,
                    lanes: e.lanes,
                    release: *release,
                    scope: *scope,
                    count,
                    drop,
                    expected: *expected,
                });
                // Named barriers count threads, cluster barriers warps.
                let quota = match o {
                    ObjId::Named { .. } => expected.map(|x| (x, u64::from(e.lanes.count()))),
                    ObjId::Cluster { .. } => scratch.participants.iter().rev().find(|(r, _)| r == res).map(|&(_, p)| (p, 1)),
                    ObjId::Mbarrier { .. } | ObjId::Grid => None,
                };
                if let Some((quota, add)) = quota {
                    let named = &mut locals.warp(warp).named_threads;
                    let arrived = named.entry((o, *phase)).or_insert(0);
                    *arrived += add;
                    completed |= *arrived >= quota;
                    if completed {
                        named.remove(&(o, *phase));
                    }
                }
                if completed {
                    out.push(Effect::GenClosed { obj: o, gen: *phase });
                }
            }
            SyncKind::Wait { obj: res, phase, acquire, scope } => {
                if let Some(o) = obj(*res) {
                    out.push(Effect::Wait { obj: o, gen: Some(*phase), lanes: e.lanes, acquire: *acquire, scope: *scope });
                }
            }
            // A warp's arrival that completed a `grid.sync` generation.
            SyncKind::PhaseComplete { obj: res, phase } => {
                if let Some(o) = obj(*res) {
                    out.push(Effect::GenClosed { obj: o, gen: *phase });
                }
            }
            SyncKind::Protocol { cmds, issued, status, collective } => match status {
                ProtocolStatus::Committed => {
                    if let Some(c) = collective {
                        out.push(Effect::Rendezvous { id: c.id, participants: c.participants.clone() });
                    }
                    self.protocol(locals.warp(warp), warp, e.lanes, cmds, issued, out)
                }
                ProtocolStatus::Failed(error) => out.push(Effect::EngineFault(error.clone())),
                ProtocolStatus::BlockedAtExit => {}
            },
            SyncKind::DeclareWord { alloc, span, value } => out.push(Effect::DeclareWord { alloc: *alloc, span: *span, value: *value }),
            SyncKind::WordWrite { .. } => {}
            SyncKind::WaitVerdicts { alloc, span, scope, verdicts, initial, comparison, .. } => {
                let verdicts = verdicts
                    .iter()
                    .map(|v| {
                        let refs = v.accepted_writers.iter().filter_map(|&w| write_ref(w)).collect();
                        (v.lanes, refs, write_ref(v.observed_writer).unwrap_or(WriteRef::Init))
                    })
                    .collect();
                out.push(Effect::WordWait {
                    alloc: *alloc,
                    span: *span,
                    scope: *scope,
                    verdicts,
                    initial: *initial,
                    comparison: comparison.map(|(code, threshold)| (code, Box::new(threshold))),
                });
            }
            SyncKind::AsyncComplete { op, milestone, target: PublishTarget::Warp { lanes, .. } } => {
                out.push(Effect::AsyncObserved { op: *op, side: *milestone, lanes: *lanes });
            }
            // Completions no thread performs and host events: steps of their own (`scheduler`).
            _ => {}
        }
    }

    fn protocol(&self, local: &mut Local, warp: WarpId, lanes: LaneMask, cmds: &[ProtocolCmd], issued: &[crate::observe::AsyncTarget], out: &mut Vec<Effect>) {
        let Some(first) = cmds.first() else { return };
        match first.cmd {
            SyncCmd::Mbarrier(mbarrier::Cmd::Init { count, .. }) => {
                for c in cmds {
                    if let Some(o) = obj(c.res) {
                        out.push(Effect::BarrierInit { obj: o, count });
                    }
                }
            }
            SyncCmd::Mbarrier(mbarrier::Cmd::ExpectTx { .. }) => {
                for c in cmds {
                    if let (Some(o), Some(Outcome::Mbarrier(mbarrier::Outcome::Updated { gen }))) = (obj(c.res), c.outcome) {
                        out.push(Effect::ExpectTx { obj: o, gen, bytes: c.counts.tx_bytes.unwrap_or(0) });
                    }
                }
            }
            SyncCmd::Mbarrier(mbarrier::Cmd::TestParity { .. } | mbarrier::Cmd::WaitParity { .. } | mbarrier::Cmd::TestState { .. }) => {
                // An observed generation has its own `Wait` event; the pre-completed initial phase only this.
                for c in cmds {
                    if let (Some(o), Some(Outcome::Mbarrier(mbarrier::Outcome::Ready { gen: None }))) = (obj(c.res), c.outcome) {
                        out.push(Effect::Wait { obj: o, gen: None, lanes, acquire: None, scope: None });
                    }
                }
            }
            SyncCmd::Mbarrier(mbarrier::Cmd::Issue)
                if matches!(cmds.get(1).map(|c| c.cmd), Some(SyncCmd::Mbarrier(mbarrier::Cmd::CompleteTx { .. }))) =>
            {
                for pair in cmds.chunks(2) {
                    let [issue, land] = pair else { continue };
                    let (Some(o), Some(Outcome::Mbarrier(mbarrier::Outcome::Issued { gen }))) = (obj(issue.res), issue.outcome) else {
                        continue;
                    };
                    out.push(Effect::CompleteTx { obj: o, gen, bytes: land.counts.tx_bytes.unwrap_or(0) });
                    if let Some(Outcome::Mbarrier(mbarrier::Outcome::Landed { completed: Some(g) })) = land.outcome {
                        out.push(Effect::GenClosed { obj: o, gen: g });
                    }
                }
            }
            _ => {
                for c in cmds {
                    match (c.res, c.cmd) {
                        (ResourceId::AsyncGroup { lane, domain, .. }, SyncCmd::AsyncGroup(async_group::Cmd::Commit)) => {
                            let Some(Outcome::AsyncGroup(async_group::Outcome::Committed { ordinal, .. })) = c.outcome else { continue };
                            let ops = local.open_groups.remove(&(warp, lane, domain)).unwrap_or_default();
                            out.push(Effect::GroupCommit { lane, domain, ordinal, ops });
                        }
                        (ResourceId::AsyncGroup { domain, .. }, SyncCmd::AsyncGroup(async_group::Cmd::Wait { n, read })) => {
                            out.push(Effect::GroupWait { domain, pending: n, read });
                            return;
                        }
                        (ResourceId::Mbarrier { .. }, SyncCmd::Mbarrier(mbarrier::Cmd::Issue))
                            if !issued.is_empty()
                                && cmds.iter().any(|c| matches!(c.cmd, SyncCmd::AsyncGroup(async_group::Cmd::ArriveOn))) =>
                        {
                            // One target per arriving lane, in lane order.
                            for (lane, t) in lanes.lanes().zip(issued) {
                                if let Some(o) = obj(t.res) {
                                    out.push(Effect::ArriveOn { obj: o, gen: t.gen, lane: lane as u8, arrivals: t.arrivals });
                                }
                            }
                            return;
                        }
                        (ResourceId::TcgenLifecycle { .. }, SyncCmd::Tcgen(cmd)) => {
                            let (op, who) = match cmd {
                                tcgen::Cmd::Alloc { who, .. } => (TcgenLifecycle::Alloc, who),
                                tcgen::Cmd::Dealloc { who, .. } => (TcgenLifecycle::Dealloc, who),
                                tcgen::Cmd::Relinquish { who } => (TcgenLifecycle::Relinquish, who),
                            };
                            out.push(Effect::TcgenLifecycle { op, cta_group: who.group() });
                            return;
                        }
                        (ResourceId::TcgenWork { .. }, SyncCmd::TcgenWork(tcgen::WorkCmd::WaitLd)) => {
                            out.push(Effect::TcgenWait { store: false });
                            return;
                        }
                        (ResourceId::TcgenWork { .. }, SyncCmd::TcgenWork(tcgen::WorkCmd::WaitSt)) => {
                            out.push(Effect::TcgenWait { store: true });
                            return;
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    fn marker(&self, m: MarkerEvent) -> Option<Effect> {
        let MarkerEvent { marker, values, permissions, resources } = m;
        let kind = self.st.markers.get(marker.0 as usize)?.kind;
        match kind {
            MarkerKind::TaskEnter => return Some(Effect::TaskEnter { task: marker, item: values }),
            MarkerKind::TaskExit => return Some(Effect::TaskExit { task: marker, item: values }),
            _ => {}
        }
        let mut values = values.into_iter();
        let handoff = values.next().unwrap_or([0; 32]);
        Some(match kind {
            MarkerKind::ContractEnter => Effect::LinkOpBegin { marker, handoff: Box::new(handoff), at: values.collect(), resources },
            MarkerKind::ContractExit => Effect::LinkOpEnd { marker },
            kind => {
                let what = match kind {
                    MarkerKind::Take => LinkWhat::Take,
                    MarkerKind::Give => LinkWhat::Give,
                    MarkerKind::Init => LinkWhat::Init,
                    _ => LinkWhat::Collect,
                };
                let owns = permissions
                    .into_iter()
                    .map(|p| Permission {
                        perm: p.perm,
                        kind: self.st.perm_kinds.get(p.perm.0 as usize).copied().unwrap_or(PermKind::Read),
                        bytes: p.spans,
                        view: p.view,
                        shape: p.shape,
                        ranges: p.ranges,
                        ctas: p.ctas,
                        name: p.name,
                        status: match (p.error, p.unresolved) {
                            (Some(e), _) => PermStatus::Error(e),
                            (None, Some(r)) => PermStatus::Unresolved(r),
                            _ => PermStatus::Ok,
                        },
                    })
                    .collect();
                Effect::LinkOp(Box::new(LinkOp { marker, what, handoff, at: values.collect(), owns, resources }))
            }
        })
    }

    /// An event of no warp instruction: a completion the scheduler applied (delivered here), or a host event (its
    /// effects returned, for the launch's host step).
    fn scheduler(&mut self, locals: &mut dyn Locals, e: &SyncEvent, emit: Emit<'_>) -> Option<Effect> {
        self.flush(locals, emit);
        match (&e.actor, &e.kind) {
            (_, SyncKind::AllocBegin { alloc, space, size, cta }) => {
                Some(Effect::AllocBegin { alloc: *alloc, space: *space, size: *size, cta: *cta })
            }
            (_, SyncKind::AllocEnd { alloc }) => Some(Effect::AllocEnd { alloc: *alloc }),
            (_, SyncKind::DeclareWord { alloc, span, value }) => Some(Effect::DeclareWord { alloc: *alloc, span: *span, value: *value }),
            (Actor::Async { op, .. }, SyncKind::AsyncComplete { milestone, target, .. }) => {
                let phase = match *target {
                    PublishTarget::Phase { obj: res, phase } => obj(res).map(|o| (o, phase)),
                    PublishTarget::Warp { .. } => None,
                };
                self.async_step(locals, *op, e.site, Effect::AsyncDone { side: *milestone, phase }, emit);
                None
            }
            (_, SyncKind::PhaseComplete { obj: res, phase }) => {
                if let Some(o) = obj(*res) {
                    let id = StepId { agent: Agent::Barrier(o), seq: *phase };
                    self.emit_one(id, LaneMask::NONE, SiteId::NONE, Effect::GenClosed { obj: o, gen: *phase }, emit);
                }
                None
            }
            _ => None,
        }
    }

    fn access(&mut self, locals: &mut dyn Locals, a: &Access<'_>, emit: Emit<'_>) {
        match a.actor {
            Actor::Warp { warp, epoch } => {
                let lanes = a.spans.iter().fold(LaneMask::NONE, |m, s| {
                    if s.lane == crate::observe::ALL_LANES { LaneMask::ALL } else { m.or(LaneMask::lane(usize::from(s.lane))) }
                });
                self.collect(locals, warp, epoch, lanes, a.site, Raw::Access(access_effect(a, Vec::new())), emit);
            }
            Actor::Async { op, .. } => {
                if self.current.is_some() && self.issued.contains(&op) {
                    // Accesses delivered inside the issuing instruction (tcgen05.ld/st) travel with the issue.
                    self.events.push(Raw::AsyncAccess(op, access_effect(a, Vec::new())));
                } else if self.current.is_some() && self.st.async_accesses {
                    // An earlier operation's: its own step, after the instruction being collected.
                    self.landed.push((op, a.site, access_effect(a, Vec::new())));
                } else if self.st.async_accesses {
                    let e = access_effect(a, Vec::new());
                    self.async_step(locals, op, a.site, e, emit);
                } else {
                    // The step is not built, but it keeps its number.
                    locals.op(op).next_async_seq(op);
                }
            }
            Actor::Host => {}
        }
    }

    fn sync(&mut self, locals: &mut dyn Locals, e: &SyncEvent, emit: Emit<'_>) -> Option<Effect> {
        match e.actor {
            // The final event of a warp still blocked when the launch ended repeats a delivered instruction's epoch:
            // `warp_done` states the fact (`AgentEnd`).
            Actor::Warp { warp, epoch }
                if matches!(e.kind, SyncKind::Protocol { status: ProtocolStatus::BlockedAtExit, .. })
                    && self.current != Some((warp, epoch)) => {}
            Actor::Warp { warp, epoch } => {
                self.collect(locals, warp, epoch, e.lanes, e.site, Raw::Sync(e.clone()), emit);
                if let SyncKind::AsyncIssue { op, .. } = e.kind {
                    self.issued.push(op);
                }
            }
            _ => return self.scheduler(locals, e, emit),
        }
        None
    }

    fn warp_done(&mut self, locals: &mut dyn Locals, warp: WarpId, end: WarpEnd, emit: Emit<'_>) {
        self.flush(locals, emit);
        let seq = locals.warp(warp).last_epoch.get(&warp).map_or(0, |e| e + 1);
        let id = StepId { agent: Agent::Warp(warp), seq };
        emit(&Step { id, lanes: LaneMask::ALL, site: SiteId::NONE, effects: vec![Effect::AgentEnd { end }] });
    }
}

impl Launch {
    fn host_step(&mut self, effect: Effect, sink: &mut impl EffectSink) {
        let id = StepId { agent: Agent::Host, seq: self.host_seq };
        self.host_seq += 1;
        sink.step(&Step { id, lanes: LaneMask::NONE, site: SiteId::NONE, effects: vec![effect] });
    }
}

impl<S: EffectSink> Observer for EffectAdapter<S> {
    fn wants_word_history(&self) -> bool {
        true
    }

    fn continue_after_launch(&mut self) -> bool {
        self.sink.continue_after_launch()
    }

    fn begin_launch(&mut self, info: &LaunchInfo<'_>) {
        self.sink.begin_launch(info);
        let st = Arc::new(Static::new(info, self.sink.reads_async_accesses()));
        let clusters = Clusters { st: Arc::clone(&st), parts: HashMap::default() };
        self.launch = Some(Launch { stream: Stream::new(st), clusters, host_seq: 0 });
    }

    fn end_launch(&mut self, info: &LaunchInfo<'_>) {
        if let Some(launch) = self.launch.as_mut() {
            let sink = &mut self.sink;
            launch.stream.flush(&mut launch.clusters, &mut |s: &Step| sink.step(s));
        }
        self.sink.end_launch(info);
        self.launch = None;
    }

    fn access(&mut self, a: &Access<'_>) {
        let Some(launch) = self.launch.as_mut() else { return };
        let sink = &mut self.sink;
        launch.stream.access(&mut launch.clusters, a, &mut |s: &Step| sink.step(s));
    }

    fn sync(&mut self, e: &SyncEvent) {
        let Some(launch) = self.launch.as_mut() else { return };
        let sink = &mut self.sink;
        if let Some(host) = launch.stream.sync(&mut launch.clusters, e, &mut |s: &Step| sink.step(s)) {
            launch.host_step(host, &mut self.sink);
        }
    }

    fn warp_done(&mut self, warp: WarpId, end: WarpEnd) {
        let Some(launch) = self.launch.as_mut() else { return };
        let sink = &mut self.sink;
        launch.stream.warp_done(&mut launch.clusters, warp, end, &mut |s: &Step| sink.step(s));
    }

    /// A partition of one cluster gets a stream of its own, with the cluster's state and a sink `sink` forks.
    fn fork(&mut self, info: &PartitionInfo<'_>) -> Option<Box<dyn ForkedObserver>> {
        let launch = self.launch.as_mut()?;
        let (&first, rest) = info.ctas.split_first()?;
        let cluster = launch.stream.st.cluster_of_cta(first.0);
        if rest.iter().any(|c| launch.stream.st.cluster_of_cta(c.0) != cluster) {
            return None;
        }
        if !self.sink.forks(info) {
            return None;
        }
        // The open instruction precedes this phase's steps.
        let sink = &mut self.sink;
        launch.stream.flush(&mut launch.clusters, &mut |s: &Step| sink.step(s));
        let child = self.sink.fork(info)?;
        let local = launch.clusters.parts.remove(&cluster).unwrap_or_default();
        let stream = Stream::new(Arc::clone(&launch.stream.st));
        Some(Box::new(ForkedAdapter { stream, lent: Lent { local, cluster }, sink: child }))
    }

    fn join(&mut self, info: &PartitionInfo<'_>, child: Box<dyn ForkedObserver>) {
        let Some(launch) = self.launch.as_mut() else { return };
        let child = *child.into_any().downcast::<ForkedAdapter>().expect("an EffectAdapter child");
        let ForkedAdapter { lent, sink, .. } = child;
        launch.clusters.parts.insert(lent.cluster, lent.local);
        self.sink.join(info, sink);
    }

    fn phase_end(&mut self, round: u64) {
        self.sink.phase_end(round);
    }
}

/// One partition's stream of a parallel phase.
struct ForkedAdapter {
    stream: Stream,
    lent: Lent,
    sink: Box<dyn ForkedSink>,
}

impl Observer for ForkedAdapter {
    fn access(&mut self, a: &Access<'_>) {
        let sink = &mut self.sink;
        self.stream.access(&mut self.lent, a, &mut |s: &Step| sink.step(s));
    }

    fn sync(&mut self, e: &SyncEvent) {
        let sink = &mut self.sink;
        let host = self.stream.sync(&mut self.lent, e, &mut |s: &Step| sink.step(s));
        debug_assert!(host.is_none(), "a host event in a forked partition's stream");
    }

    fn warp_done(&mut self, warp: WarpId, end: WarpEnd) {
        let sink = &mut self.sink;
        self.stream.warp_done(&mut self.lent, warp, end, &mut |s: &Step| sink.step(s));
    }
}

impl ForkedObserver for ForkedAdapter {
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }

    fn replayed(&mut self) {
        let sink = &mut self.sink;
        self.stream.flush(&mut self.lent, &mut |s: &Step| sink.step(s));
    }
}
