use super::HResult;
use crate::interp::support::{self, lane_val, ProtoExtra};
use crate::interp::{ExecCtx, ExecErrorKind, Flow, FrameKind, MaskFrame};
use crate::program::{Instr, Operand, Pc, StrId};
use crate::sync::{async_group, cluster, ResourceId, SyncCmd};
use crate::value::WarpMask;

pub const PARKED: u64 = u64::MAX - 1;

pub const LOOP_QUANTUM: u64 = 64;

#[inline]
pub fn cond_mask(ctx: &ExecCtx<'_>, cond: Operand, mask: WarpMask) -> WarpMask {
    match cond {
        Operand::Const(c) => {
            if ctx.program.consts[c.0 as usize].bits != 0 {
                mask
            } else {
                WarpMask::NONE
            }
        }
        Operand::Reg(_) => {
            let mut m = 0u32;
            for l in mask.lanes() {
                if lane_val(ctx, cond, l) != 0 {
                    m |= 1 << l;
                }
            }
            WarpMask(m)
        }
    }
}

#[inline]
fn alive_below(ctx: &ExecCtx<'_>, depth: usize) -> WarpMask {
    let live = ctx.warp.live;
    for f in ctx.warp.frames[..depth].iter().rev() {
        if let FrameKind::Loop { broken, continued, .. } = f.kind {
            return live.and_not(broken.or(continued));
        }
    }
    live
}

fn innermost_loop(ctx: &ExecCtx<'_>) -> Option<usize> {
    ctx.warp.frames.iter().rposition(|f| matches!(f.kind, FrameKind::Loop { .. }))
}

fn internal(ctx: &ExecCtx<'_>, msg: &str) -> crate::interp::ExecError {
    ctx.error(ExecErrorKind::Internal, msg.to_string())
}

#[inline]
pub fn nop(_ctx: &mut ExecCtx<'_>) -> HResult {
    Ok(Flow::Next)
}

fn retire_parked(ctx: &mut ExecCtx<'_>, lanes: WarpMask, resume: Pc) -> Result<Option<Flow>, crate::interp::ExecError> {
    let lanes = lanes.and(ctx.warp.live);
    if lanes.is_empty() || !ctx.loaded.exit_only.get(resume.0 as usize).copied().unwrap_or(false) {
        return Ok(None);
    }
    let active = ctx.warp.active;
    match retire(ctx, lanes)? {
        Flow::Exit => Ok(Some(Flow::Exit)),
        _ => {
            ctx.warp.active = active.and(ctx.warp.live);
            Ok(None)
        }
    }
}

#[inline]
pub fn if_(ctx: &mut ExecCtx<'_>, cond: Operand, else_pc: Pc, end_pc: Pc, _elect: bool) -> HResult {
    let entry = ctx.warp.active;
    let taken = if entry.is_empty() { entry } else { cond_mask(ctx, cond, entry) };
    let origin = ctx.warp.pc;
    ctx.warp.frames.push(MaskFrame { kind: FrameKind::Then, origin, entry, taken });
    ctx.warp.active = taken;
    if taken.is_empty() {
        return Ok(Flow::Jump(else_pc));
    }
    if else_pc == end_pc {
        if let Some(flow) = retire_parked(ctx, entry.and_not(taken), Pc(end_pc.0 + 1))? {
            return Ok(flow);
        }
    }
    Ok(Flow::Next)
}

#[inline]
pub fn else_(ctx: &mut ExecCtx<'_>, end_pc: Pc) -> HResult {
    let depth = ctx.warp.frames.len();
    let Some(top) = ctx.warp.frames.last_mut() else { return Err(internal(ctx, "Else without frame")) };
    if top.kind == FrameKind::Else {
        // A then-arm resumed by `divergent_switch` after its else arm ran.
        return Ok(Flow::Jump(end_pc));
    }
    if top.kind != FrameKind::Then {
        return Err(internal(ctx, "Else does not match a Then frame"));
    }
    top.kind = FrameKind::Else;
    let (entry, taken) = (top.entry, top.taken);
    let alive = alive_below(ctx, depth - 1);
    let a = entry.and_not(taken).and(alive);
    ctx.warp.active = a;
    if a.is_empty() {
        return Ok(Flow::Jump(end_pc));
    }
    if let Some(flow) = retire_parked(ctx, taken.and(alive), Pc(end_pc.0 + 1))? {
        return Ok(flow);
    }
    Ok(Flow::Next)
}

#[inline]
pub fn end_if(ctx: &mut ExecCtx<'_>) -> HResult {
    let depth = ctx.warp.frames.len().wrapping_sub(1);
    if let Some(k) = ctx.warp.suspended.iter().position(|s| s.depth == depth) {
        let s = ctx.warp.suspended.swap_remove(k);
        let w = &mut *ctx.warp;
        w.frames[depth].kind = FrameKind::Else;
        w.frames.extend(s.frames);
        w.active = s.active.and(w.live);
        w.resume = s.resume;
        w.poll = s.poll;
        return Ok(Flow::Jump(s.pc));
    }
    let Some(top) = ctx.warp.frames.pop() else { return Err(internal(ctx, "EndIf without frame")) };
    if !matches!(top.kind, FrameKind::Then | FrameKind::Else) {
        return Err(internal(ctx, "EndIf does not match an If frame"));
    }
    let depth = ctx.warp.frames.len();
    ctx.warp.active = top.entry.and(alive_below(ctx, depth));
    Ok(Flow::Next)
}

#[inline]
pub fn loop_begin(ctx: &mut ExecCtx<'_>, _end_pc: Pc) -> HResult {
    let entry = ctx.warp.active;
    let begin = ctx.warp.pc;
    let outer = std::mem::take(&mut ctx.warp.poll);
    ctx.warp.frames.push(MaskFrame {
        kind: FrameKind::Loop { begin, iteration: 0, broken: WarpMask::NONE, continued: WarpMask::NONE, outer, spin: 0 },
        origin: begin,
        entry,
        taken: entry,
    });
    Ok(Flow::Next)
}

fn exit_loop(ctx: &mut ExecCtx<'_>) {
    if let Some(f) = ctx.warp.frames.pop() {
        fold_poll(ctx, &f);
        let depth = ctx.warp.frames.len();
        ctx.warp.active = f.entry.and(alive_below(ctx, depth));
    }
}

fn fold_poll(ctx: &mut ExecCtx<'_>, f: &MaskFrame) {
    if let FrameKind::Loop { outer, .. } = &f.kind {
        let mut p = *outer;
        p.merge(&ctx.warp.poll);
        ctx.warp.poll = p;
    }
}

#[inline]
pub fn loop_if(ctx: &mut ExecCtx<'_>, cond: Operand, end_pc: Pc) -> HResult {
    let iterating = ctx.warp.active;
    let a = if iterating.is_empty() { iterating } else { cond_mask(ctx, cond, iterating) };
    let Some(top) = ctx.warp.frames.last_mut() else { return Err(internal(ctx, "LoopIf without frame")) };
    if !matches!(top.kind, FrameKind::Loop { .. }) {
        return Err(internal(ctx, "LoopIf outside its loop frame"));
    }
    top.taken = a;
    ctx.warp.active = a;
    if a.is_empty() {
        exit_loop(ctx);
        return Ok(Flow::Jump(Pc(end_pc.0 + 1)));
    }
    if let Some(flow) = retire_parked(ctx, iterating.and_not(a), Pc(end_pc.0 + 1))? {
        return Ok(flow);
    }
    Ok(Flow::Next)
}

#[inline]
pub fn loop_end(ctx: &mut ExecCtx<'_>, head_pc: Pc) -> HResult {
    if ctx.warp.resume == Some(PARKED) {
        ctx.warp.resume = None;
        ctx.warp.retrying = true;
        return Ok(Flow::Jump(head_pc));
    }
    ctx.warp.retrying = false;
    while ctx.warp.frames.last().is_some_and(|f| !matches!(f.kind, FrameKind::Loop { .. })) {
        ctx.warp.frames.pop();
    }
    let live = ctx.warp.live;
    let budget = ctx.config.loop_budget;
    let Some(top) = ctx.warp.frames.last_mut() else { return Err(internal(ctx, "LoopEnd without frame")) };
    let FrameKind::Loop { begin, iteration, broken, continued, .. } = &mut top.kind else {
        return Err(internal(ctx, "LoopEnd without loop frame"));
    };
    *iteration += 1;
    let it = *iteration;
    let begin = *begin;
    *continued = WarpMask::NONE;
    let next = top.taken.and(live).and_not(*broken);
    top.taken = next;
    if next.is_empty() {
        // Every lane left: the loop is done even on its budget+1-th pass.
        ctx.warp.active = next;
        exit_loop(ctx);
        return Ok(Flow::Next);
    }
    ctx.warp.active = next;
    let poll = std::mem::take(&mut ctx.warp.poll);
    // Park only at a fixed point, not on the first failed poll: a loop whose
    // state advances (a bounded probe loop, a retry counter) must keep running.
    let spin = match (poll.failed_on, poll.progressed) {
        (Some(_), false) => ctx.warp.spin_hash(),
        _ => 0,
    };
    let top = ctx.warp.frames.last_mut().expect("loop frame");
    let FrameKind::Loop { outer, spin: last, iteration, .. } = &mut top.kind else { unreachable!() };
    outer.merge(&poll);
    let fixed_point = spin != 0 && *last == spin;
    *last = spin;
    if fixed_point {
        // The iteration repeats the one before it: the warp waits, and its retries (one per scheduler round, as many as
        // the schedule makes) are not iterations toward the budget. A wait that never ends is the deadlock check's.
        *iteration -= 1;
        ctx.warp.resume = Some(PARKED);
        return Ok(Flow::Blocked(poll.failed_on.expect("failed poll")));
    }
    if it > budget {
        let mut e = ctx.error(
            ExecErrorKind::Budget,
            format!("loop exceeded its iteration budget of {budget} (raise loop_budget)"),
        );
        e.site = ctx.program.site_of(begin);
        e.attrs.insert("budget".into(), serde_json::json!(budget));
        e.attrs.insert("iteration".into(), serde_json::json!(it));
        return Err(e);
    }
    if it % LOOP_QUANTUM == 0 {
        Ok(Flow::Yield(head_pc))
    } else {
        Ok(Flow::Jump(head_pc))
    }
}

fn loop_end_pc(ctx: &ExecCtx<'_>, i: usize) -> Option<Pc> {
    let FrameKind::Loop { begin, .. } = ctx.warp.frames[i].kind else { return None };
    match ctx.program.code[begin.0 as usize] {
        Instr::LoopBegin { end_pc } => Some(end_pc),
        _ => None,
    }
}

fn skip_if_iteration_done(ctx: &mut ExecCtx<'_>, li: usize) -> HResult {
    let FrameKind::Loop { broken, continued, .. } = ctx.warp.frames[li].kind else { return Ok(Flow::Next) };
    let remaining = ctx.warp.frames[li].taken.and(ctx.warp.live).and_not(broken.or(continued));
    if remaining.is_empty() {
        if let Some(end) = loop_end_pc(ctx, li) {
            while ctx.warp.frames.len() > li + 1 {
                let f = ctx.warp.frames.pop().expect("frame");
                fold_poll(ctx, &f);
            }
            return Ok(Flow::Jump(end));
        }
    }
    Ok(Flow::Next)
}

#[inline]
pub fn break_(ctx: &mut ExecCtx<'_>) -> HResult {
    let a = ctx.warp.active;
    if a.is_empty() {
        return Ok(Flow::Next);
    }
    let Some(li) = innermost_loop(ctx) else { return Err(internal(ctx, "Break outside a loop")) };
    if let FrameKind::Loop { broken, .. } = &mut ctx.warp.frames[li].kind {
        *broken = broken.or(a);
    }
    ctx.warp.active = WarpMask::NONE;
    if let Some(end) = loop_end_pc(ctx, li) {
        if let Some(flow) = retire_parked(ctx, a, Pc(end.0 + 1))? {
            return Ok(flow);
        }
    }
    skip_if_iteration_done(ctx, li)
}

#[inline]
pub fn continue_(ctx: &mut ExecCtx<'_>) -> HResult {
    let a = ctx.warp.active;
    if a.is_empty() {
        return Ok(Flow::Next);
    }
    let Some(li) = innermost_loop(ctx) else { return Err(internal(ctx, "Continue outside a loop")) };
    if let FrameKind::Loop { continued, .. } = &mut ctx.warp.frames[li].kind {
        *continued = continued.or(a);
    }
    ctx.warp.active = WarpMask::NONE;
    skip_if_iteration_done(ctx, li)
}

pub fn exit(ctx: &mut ExecCtx<'_>) -> HResult {
    let lanes = ctx.warp.active;
    retire(ctx, lanes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parked {
    Retired,
    Inert,
    MayProgress,
}

enum RunAhead {
    Exits,
    Converges,
    Unknown,
}

const RUN_AHEAD_STEPS: usize = 4096;

/// Independent thread scheduling at a launch-wide standstill: lanes parked
/// at the `EndIf` of a divergent `If` run ahead of the warp's blocked lanes.
/// Lanes that reach `Exit` retire; lanes that reach an `.aligned` barrier
/// would wait there for the blocked lanes. Either way they produce nothing
/// the blocked lanes wait for (`Parked::Inert`).
pub fn settle_parked(ctx: &mut ExecCtx<'_>) -> Result<Parked, crate::interp::ExecError> {
    let mut retired = false;
    let mut unknown = false;
    let mut covered = ctx.warp.active;
    for s in &ctx.warp.suspended {
        covered = covered.or(s.active);
    }
    for depth in (0..ctx.warp.frames.len()).rev() {
        let Some(f) = ctx.warp.frames.get(depth).copied() else { continue };
        if !matches!(f.kind, FrameKind::Then | FrameKind::Else) {
            continue;
        }
        let Some(&Instr::If { else_pc, end_pc, .. }) = ctx.program.code.get(f.origin.0 as usize) else { continue };
        let alive = alive_below(ctx, depth);
        let parked = match f.kind {
            FrameKind::Then if else_pc == end_pc => f.entry.and_not(f.taken),
            FrameKind::Else if !ctx.warp.suspended.iter().any(|s| s.depth == depth) => f.taken,
            _ => continue,
        }
        .and(alive);
        if parked.is_empty() {
            continue;
        }
        covered = covered.or(parked);
        match run_ahead(ctx, parked, Pc(end_pc.0 + 1)) {
            RunAhead::Exits => {
                let active = ctx.warp.active;
                if let Flow::Exit = retire(ctx, parked)? {
                    return Ok(Parked::Retired);
                }
                ctx.warp.active = active.and(ctx.warp.live);
                retired = true;
            }
            RunAhead::Converges => {}
            RunAhead::Unknown => unknown = true,
        }
    }
    if !ctx.warp.live.and_not(covered).is_empty() || !ctx.warp.suspended.is_empty() {
        unknown = true;
    }
    Ok(if retired {
        Parked::Retired
    } else if unknown {
        Parked::MayProgress
    } else {
        Parked::Inert
    })
}

fn run_ahead(ctx: &mut ExecCtx<'_>, lanes: WarpMask, mut pc: Pc) -> RunAhead {
    let mut warp = ctx.warp.clone();
    warp.active = lanes;
    warp.frames.clear();
    warp.suspended.clear();
    let mut sub = ExecCtx {
        program: ctx.program,
        loaded: ctx.loaded,
        launch: ctx.launch,
        config: ctx.config,
        warp: &mut warp,
        cta: ctx.cta,
        buffers: ctx.buffers,
        arena: &mut *ctx.arena,
        sync: &mut *ctx.sync,
        observer: &mut *ctx.observer,
        observing: false,
        counters: &mut *ctx.counters,
        aux: &mut *ctx.aux,
    };
    for _ in 0..RUN_AHEAD_STEPS {
        let Some(ins) = sub.program.code.get(pc.0 as usize) else { return RunAhead::Exits };
        pc = match ins {
            Instr::Exit => return RunAhead::Exits,
            Instr::Barrier { aligned: true, .. }
            | Instr::ClusterArrive { aligned: true, .. }
            | Instr::ClusterWait { aligned: true, .. } => return RunAhead::Converges,
            Instr::Nop => Pc(pc.0 + 1),
            &Instr::If { cond, else_pc, end_pc, .. } => {
                let taken = cond_mask(&sub, cond, lanes);
                if taken == lanes {
                    Pc(pc.0 + 1)
                } else if taken.is_empty() {
                    if else_pc == end_pc { Pc(end_pc.0 + 1) } else { Pc(else_pc.0 + 1) }
                } else {
                    return RunAhead::Unknown;
                }
            }
            &Instr::Else { end_pc } => end_pc,
            Instr::EndIf => Pc(pc.0 + 1),
            Instr::Mov { .. }
            | Instr::Unary { .. }
            | Instr::Binary { .. }
            | Instr::Ternary { .. }
            | Instr::Compare { .. }
            | Instr::Select { .. }
            | Instr::Cast { .. }
            | Instr::ReadSpecial { .. }
            | Instr::Ptx { .. } => {
                sub.warp.pc = pc;
                match super::dispatch(&mut sub, ins) {
                    Ok(Flow::Next) => Pc(pc.0 + 1),
                    _ => return RunAhead::Unknown,
                }
            }
            _ => return RunAhead::Unknown,
        };
    }
    RunAhead::Unknown
}

fn retire(ctx: &mut ExecCtx<'_>, lanes: WarpMask) -> HResult {
    if lanes.is_empty() {
        return Ok(Flow::Next);
    }
    // Lanes exiting while other lanes of the warp are gathered at a
    // non-`.aligned` cluster barrier: fail closed.
    if let Some(e) = ctx.aux.cluster_partial.get_mut(&ctx.warp.id) {
        if e.gather.pending.is_some() {
            let live = ctx.warp.live.and_not(lanes).bits();
            if let Err(err) = crate::sync::cluster::gather(&mut e.gather, crate::sync::cluster::GatherCmd::Exit { live }) {
                return Err(support::sync_err(ctx, crate::sync::SyncError::Cluster(err)));
            }
        }
    }
    // Lanes exiting while other lanes of the warp wait at a non-`.aligned`
    // barrier for them: fail closed.
    if let Some(p) = ctx.aux.named_partial.get(&ctx.warp.id).filter(|p| p.gen.is_none()) {
        let (mask, live) = (p.lanes, ctx.warp.live);
        return Err(super::sync::named_partial_error(ctx, mask, live, "the other lanes exited"));
    }
    ctx.warp.live = ctx.warp.live.and_not(lanes);
    ctx.warp.active = WarpMask::NONE;
    if ctx.loaded.uses_cluster_barrier {
        let res = ResourceId::Cluster { cluster: ctx.cta.cluster };
        let warp = ctx.cta.rank_in_cluster * ctx.launch.warps_per_cta() + ctx.warp.warp_in_cta;
        let cmd = SyncCmd::Cluster(cluster::Cmd::Exit { warp, lanes: lanes.bits() });
        support::step(ctx, res, cmd)?;
        support::protocol(ctx, lanes, vec![(res, cmd)], ProtoExtra::default());
    }
    // Bulk issues are committed implicitly at exit.
    let mut exit_cmds = Vec::new();
    let mut exit_lanes = WarpMask::NONE;
    for lane in lanes.lanes() {
        let res = ResourceId::AsyncGroup { warp: ctx.warp.id, lane: lane as u8, domain: async_group::Domain::Bulk };
        if ctx.aux.groups.open.get(&res).is_some_and(|v| !v.is_empty()) {
            let cmd = SyncCmd::AsyncGroup(async_group::Cmd::Exit);
            support::step(ctx, res, cmd)?;
            exit_cmds.push((res, cmd));
            exit_lanes = exit_lanes.or(WarpMask::lane(lane));
            if let Some(crate::sync::Resource::AsyncGroup(s)) = ctx.sync.get(res) {
                if let Some(g) = s.groups.back() {
                    let due = ctx.aux.groups.commit(res, g.ordinal);
                    ctx.sync.queue_completions(due);
                }
            }
        }
    }
    if !exit_cmds.is_empty() {
        support::protocol(ctx, exit_lanes, exit_cmds, ProtoExtra::default());
    }
    if ctx.warp.live.is_empty() {
        ctx.aux.exited_warps += 1;
        release_named_on_exit(ctx, lanes)?;
        if super::sync::grid_complete(ctx) {
            let g = &mut ctx.aux.grid;
            g.gen += 1;
            g.arrived.clear();
        }
        return Ok(Flow::Exit);
    }
    Ok(Flow::Next)
}

/// PTX §9.7.14.7: "barriers exclusively waiting on arrivals from exited
/// threads are always released". An open count-less generation the warp has
/// not arrived at counts it as arrived (same flavor, so `.red` is not mixed).
/// Generations with an explicit thread count name no membership: a hang there
/// is reported as `incomplete`.
fn release_named_on_exit(ctx: &mut ExecCtx<'_>, lanes: WarpMask) -> Result<(), crate::interp::ExecError> {
    use crate::sync::{named, Resource};
    let cta = ctx.cta.id;
    let w = ctx.warp.warp_in_cta;
    *ctx.aux.cta_exited.entry(cta).or_default() |= 1u64 << w.min(63);
    for id in 0..named::NUM_IDS as u8 {
        let Some(&gen) = ctx.aux.named_implicit.get(&(cta, id)) else { continue };
        let res = ResourceId::Named { cta, id };
        let Some(Resource::Named(s)) = ctx.sync.get(res) else { continue };
        let Some(expected) = s.expected else { continue };
        if s.gen != gen || s.complete || s.warps.keys().any(|&(x, _)| x == w) {
            continue;
        }
        let red = s.warps.keys().any(|&(_, f)| f == named::Flavor::Red);
        let c = named::Contribution { warp: w, mask: lanes.bits(), live: lanes.bits(), count: expected, implicit: s.implicit, aligned: false };
        let cmd = SyncCmd::Named(if red { named::Cmd::Red(c) } else { named::Cmd::Arrive(c) });
        support::step(ctx, res, cmd)?;
        let extra = ProtoExtra {
            counts: crate::observe::Counts { expected_threads: Some(expected), contributed_threads: Some(named::WARP_SIZE), ..Default::default() },
            ..Default::default()
        };
        support::protocol(ctx, lanes, vec![(res, cmd)], extra);
    }
    Ok(())
}

#[inline]
pub fn assert(ctx: &mut ExecCtx<'_>, cond: Operand, msg: Option<StrId>) -> HResult {
    active_or_next!(ctx);
    let a = ctx.warp.active;
    let ok = cond_mask(ctx, cond, a);
    let bad = a.and_not(ok);
    if bad.is_empty() {
        return Ok(Flow::Next);
    }
    let text = msg.and_then(|s| ctx.program.strings.get(s.0 as usize)).cloned().unwrap_or_else(|| "assertion failed".into());
    Err(support::err(ctx, ExecErrorKind::Trap, bad, text))
}

#[inline]
pub fn unsupported(ctx: &mut ExecCtx<'_>, reason: StrId) -> HResult {
    active_or_next!(ctx);
    let r = ctx.program.strings.get(reason.0 as usize).cloned().unwrap_or_default();
    Err(ctx.error(ExecErrorKind::Unsupported, r))
}
