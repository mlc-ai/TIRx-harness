use super::async_copy::{issue_async, mbar_in_rank, mbar_issue, mbar_res, ranks_of, Issue};
use super::warp::full_warp;
use super::HResult;
use crate::arena::{addr, ByteSpan};
use crate::interp::support::{self, lane_val, uniform_over, write_lane_bytes, Accesses, AccessSpec, ProtoExtra};
use crate::semantics;
use crate::interp::{ExecCtx, ExecError, ExecErrorKind, Flow};
use crate::observe::{AccessKind, Actor, AsyncClass, AsyncTarget, Collective, LaneSpan, PublishTarget, Side, SyncKind, TcgenIssue, TcgenOp, TcgenRole};
use crate::program::*;
use crate::sync::completion::{AsyncKind, Payload, TcgenMmaPayload};
use crate::sched::coalesce_sorted;
use crate::sync::{tcgen, AsyncId, Completion, Outcome, ResourceId, Step, SyncCmd};
use crate::value::WarpMask;

fn group(cta_group: u8) -> u8 {
    if cta_group == 0 {
        1
    } else {
        cta_group
    }
}

fn lifecycle(ctx: &ExecCtx<'_>, cta_group: u8) -> (ResourceId, tcgen::Who) {
    let rank = ctx.cta.rank_in_cluster;
    let who = if group(cta_group) == 2 { tcgen::Who::Pair } else { tcgen::Who::One((rank & 1) as u8) };
    (ResourceId::TcgenLifecycle { cluster: ctx.cta.cluster, pair_rank: (rank >> 1) as u8 }, who)
}

fn pair_cta(ctx: &ExecCtx<'_>) -> crate::observe::CtaId {
    let even = (ctx.cta.rank_in_cluster & !1) as usize;
    ctx.cta.cluster_ctas.get(even).copied().unwrap_or(ctx.cta.id)
}

fn write_taddr(ctx: &mut ExecCtx<'_>, dst: Operand, base: u32) -> Result<(), ExecError> {
    let l = ctx.warp.active.first().unwrap_or(0);
    let a = lane_val(ctx, dst, l);
    let space = if a >> 32 == 0 { AddrSpace::Shared } else { AddrSpace::Generic };
    let loc = support::resolve(ctx, space, a, l, 4)?;
    let taddr = addr::tmem_addr(0, base);
    support::mem_write(ctx, loc, l, &taddr.to_le_bytes())?;
    // The alloc is warp-collective: its result store is ONE write by the
    // warp (`ALL_LANES`, not lane `l`), and every lane is ordered after it.
    let mut acc = Accesses::default();
    if ctx.observing {
        acc.push(loc, crate::observe::ALL_LANES, 4);
    }
    let sp = support::spec(ctx, AccessKind::Write, Sem::Weak, Scope::Cta, Proxy::Generic);
    support::emit(ctx, sp, &mut acc);
    let active = ctx.warp.active;
    support::sync_event(ctx, active, crate::observe::SyncKind::WarpSync { mask: active, collective: true });
    Ok(())
}

const PAIR_TAG: u64 = 1 << 61;

enum Pair {
    Wait,
    Commit(u64),
    Done(u64),
}

fn pair_rendezvous(ctx: &mut ExecCtx<'_>, kind: u8) -> Pair {
    let pair = pair_cta(ctx);
    let me = (ctx.cta.id, ctx.warp.id);
    let token = ctx.warp.resume.filter(|t| t & PAIR_TAG != 0).map(|t| t & !PAIR_TAG);
    let rv = ctx.aux.tcgen_pairs.entry((pair, kind)).or_default();
    if let Some(e) = token {
        if rv.results.contains_key(&e) {
            return Pair::Done(e);
        }
    }
    match rv.first {
        None => {
            rv.first = Some(me);
            let e = rv.epoch;
            ctx.warp.resume = Some(PAIR_TAG | e);
            Pair::Wait
        }
        Some(f) if f == me => Pair::Wait,
        Some(f) if f.0 == me.0 => Pair::Wait,
        Some(_) => Pair::Commit(rv.epoch),
    }
}

fn pair_committed(ctx: &mut ExecCtx<'_>, kind: u8, epoch: u64, value: u32) {
    let pair = pair_cta(ctx);
    let me = ctx.warp.id;
    let rv = ctx.aux.tcgen_pairs.entry((pair, kind)).or_default();
    rv.results.insert(epoch, value);
    let mut members: Vec<crate::observe::WarpId> = rv.first.map(|f| f.1).into_iter().chain(std::iter::once(me)).collect();
    members.sort();
    members.dedup();
    rv.participants.insert(epoch, members);
    rv.epoch = epoch + 1;
    rv.first = None;
    ctx.warp.resume = None;
}

fn pair_collective(ctx: &ExecCtx<'_>, epoch: u64, kind: u8) -> Collective {
    let pair = pair_cta(ctx);
    let participants = ctx
        .aux
        .tcgen_pairs
        .get(&(pair, kind))
        .and_then(|rv| rv.participants.get(&epoch).cloned())
        .unwrap_or_else(|| vec![ctx.warp.id]);
    Collective { id: (1u64 << 63) | ((pair.0 as u64) << 24) | ((kind as u64) << 20) | epoch, participants }
}

#[inline]
pub fn tcgen_alloc(ctx: &mut ExecCtx<'_>, dst: Operand, ncols: Operand, cta_group: u8, exclusive: bool) -> HResult {
    active_or_next!(ctx);
    full_warp(ctx, "tcgen05.alloc")?;
    let active = ctx.warp.active;
    if ctx.warp.resume.is_none() {
        support::sync_event(ctx, active, crate::observe::SyncKind::WarpSync { mask: active, collective: true });
    }
    let columns = uniform_over(ctx, ncols, active)? as u32;
    let (res, who) = lifecycle(ctx, cta_group);
    let cmd = SyncCmd::Tcgen(tcgen::Cmd::Alloc { who, columns, exclusive });
    let mut collective = None;
    if group(cta_group) == 2 {
        match pair_rendezvous(ctx, 0) {
            Pair::Wait => return Ok(Flow::Blocked(res)),
            Pair::Done(e) => {
                let base = ctx.aux.tcgen_pairs[&(pair_cta(ctx), 0)].results[&e];
                ctx.warp.resume = None;
                let c = pair_collective(ctx, e, 0);
                support::protocol(ctx, active, vec![(res, cmd)], ProtoExtra { collective: Some(c), ..Default::default() });
                write_taddr(ctx, dst, base)?;
                return Ok(Flow::Next);
            }
            Pair::Commit(e) => collective = Some((e, pair_collective(ctx, e, 0))),
        }
    }
    match support::step(ctx, res, cmd)? {
        Step::Blocked(r) => Ok(Flow::Blocked(r)),
        Step::Done(Outcome::Tcgen(tcgen::Outcome::Allocated { base })) => {
            let collective = match collective {
                Some((e, _)) => {
                    pair_committed(ctx, 0, e, base);
                    Some(pair_collective(ctx, e, 0))
                }
                None => None,
            };
            let extra = ProtoExtra { collective, ..Default::default() };
            support::protocol(ctx, active, vec![(res, cmd)], extra);
            write_taddr(ctx, dst, base)?;
            Ok(Flow::Next)
        }
        Step::Done(o) => Err(ctx.error(ExecErrorKind::Internal, format!("tcgen05.alloc returned {o:?}"))),
    }
}


fn lifecycle_collective(ctx: &mut ExecCtx<'_>, cta_group: u8, kind: u8, cmd: SyncCmd) -> Result<Option<bool>, ExecError> {
    let active = ctx.warp.active;
    let (res, _) = lifecycle(ctx, cta_group);
    if group(cta_group) == 2 {
        match pair_rendezvous(ctx, kind) {
            Pair::Wait => return Ok(None),
            Pair::Done(e) => {
                ctx.warp.resume = None;
                let c = pair_collective(ctx, e, kind);
                support::protocol(ctx, active, vec![(res, cmd)], ProtoExtra { collective: Some(c), ..Default::default() });
                return Ok(Some(false));
            }
            Pair::Commit(e) => {
                support::step(ctx, res, cmd)?;
                pair_committed(ctx, kind, e, 0);
                let c = pair_collective(ctx, e, kind);
                support::protocol(ctx, active, vec![(res, cmd)], ProtoExtra { collective: Some(c), ..Default::default() });
                return Ok(Some(true));
            }
        }
    }
    support::step(ctx, res, cmd)?;
    support::protocol(ctx, active, vec![(res, cmd)], ProtoExtra::default());
    Ok(Some(true))
}

#[inline]
pub fn tcgen_dealloc(ctx: &mut ExecCtx<'_>, taddr: Operand, ncols: Operand, cta_group: u8, exclusive: bool) -> HResult {
    active_or_next!(ctx);
    full_warp(ctx, "tcgen05.dealloc")?;
    let active = ctx.warp.active;
    let columns = uniform_over(ctx, ncols, active)? as u32;
    let t = uniform_over(ctx, taddr, active)? as u32;
    let (_, who) = lifecycle(ctx, cta_group);
    let cmd = SyncCmd::Tcgen(tcgen::Cmd::Dealloc { who, taddr: t, columns, exclusive });
    let Some(committed) = lifecycle_collective(ctx, cta_group, 1, cmd)? else {
        return Ok(Flow::Blocked(lifecycle(ctx, cta_group).0));
    };
    if committed {
        // Deallocated columns hold undefined data.
        let (_, col) = addr::tmem_decode(t);
        let mut tmems = vec![ctx.cta.tmem];
        if group(cta_group) == 2 {
            let peer = (ctx.cta.rank_in_cluster ^ 1) as usize;
            if let Some(&a) = ctx.cta.cluster_tmem.get(peer) {
                tmems.push(a);
            }
        }
        tmems.dedup();
        for alloc in tmems {
            if ctx.arena.get(alloc).size == 0 {
                continue;
            }
            let v = support::whole(ctx.arena, alloc);
            let spans: Vec<ByteSpan> = (0..addr::TMEM_LANES)
                .map(|ln| ByteSpan::new(addr::tmem_byte_offset(ln, col), columns.min(addr::TMEM_COLS - col) as u64 * 4))
                .collect();
            let _ = ctx.arena.invalidate(v, &spans);
        }
    }
    Ok(Flow::Next)
}

#[inline]
pub fn tcgen_relinquish(ctx: &mut ExecCtx<'_>, cta_group: u8) -> HResult {
    active_or_next!(ctx);
    full_warp(ctx, "tcgen05.relinquish_alloc_permit")?;
    let (_, who) = lifecycle(ctx, cta_group);
    match lifecycle_collective(ctx, cta_group, 2, SyncCmd::Tcgen(tcgen::Cmd::Relinquish { who }))? {
        Some(_) => Ok(Flow::Next),
        None => Ok(Flow::Blocked(lifecycle(ctx, cta_group).0)),
    }
}

fn active_lanes(ctx: &ExecCtx<'_>) -> WarpMask {
    ctx.warp.active
}

fn work_res(ctx: &ExecCtx<'_>, lane: usize) -> ResourceId {
    ResourceId::TcgenWork { warp: ctx.warp.id, lane: lane as u8 }
}

#[inline]
pub fn tcgen_commit(
    ctx: &mut ExecCtx<'_>,
    mbar: Operand,
    space: AddrSpace,
    cta_group: u8,
    multicast: Option<Operand>,
    sync_restrict: bool,
    multicast_width: Option<u8>,
) -> HResult {
    active_or_next!(ctx);
    let width_mask: u64 = match multicast_width {
        Some(w) if w < 64 => (1u64 << w) - 1,
        _ => u64::MAX,
    };
    let active = ctx.warp.active;
    let g = group(cta_group);
    let mut all = Vec::new();
    let mut issued_all = Vec::new();
    for l in active.lanes() {
        let batch = [
            (ResourceId::TcgenKernel, SyncCmd::TcgenGroup(g)),
            // `.sync_restrict` (multicast too): the MMAs stay uncommitted for
            // a later full commit.
            (work_res(ctx, l), SyncCmd::TcgenWork(if sync_restrict { tcgen::WorkCmd::CommitSharedA } else { tcgen::WorkCmd::Commit })),
        ];
        support::step_all(ctx, &batch)?;
        all.extend(batch);
        // PTX: the mbarrier tracks completion of ALL prior async tcgen05
        // operations of this thread, not only those since its last commit
        // (a second commit right after a first must not complete before the
        // mma ops the first one tracks). Ops issued since the previous commit
        // are tracked landed or not: the commit's preds name them.
        let restricted = sync_restrict;
        let key = (ctx.warp.id, l as u8);
        let fresh = if restricted {
            ctx.aux.tcgen_shared_reads.remove(&key).unwrap_or_default()
        } else {
            ctx.aux.tcgen_uncommitted.remove(&key).unwrap_or_default()
        };
        let inflight = if restricted { &mut ctx.aux.tcgen_inflight_shared } else { &mut ctx.aux.tcgen_inflight };
        let earlier = inflight.entry(key).or_default();
        {
            let live = &ctx.sync.async_ops;
            earlier.retain(|id| live.contains_key(id));
        }
        let mut tracked = earlier.clone();
        let commits = ctx.aux.tcgen_commits.entry(key).or_default();
        {
            let live = &ctx.sync.async_ops;
            commits.retain(|id| live.contains_key(id));
        }
        tracked.extend(commits.iter().copied());
        for id in fresh {
            if !tracked.contains(&id) {
                tracked.push(id);
            }
            earlier.push(id);
        }
        let res = mbar_res(ctx, space, lane_val(ctx, mbar, l), l)?;
        if sync_restrict && multicast.is_none() {
            if let ResourceId::Mbarrier { cta, .. } = res {
                if cta != ctx.cta.id {
                    return Err(support::err(
                        ctx,
                        ExecErrorKind::BadAddress,
                        WarpMask::lane(l),
                        "tcgen05.commit.sync_restrict names another CTA's mbarrier",
                    ));
                }
            }
        }
        let targets_res: Vec<ResourceId> = match multicast {
            Some(m) => ranks_of(ctx, lane_val(ctx, m, l) & width_mask)?.into_iter().filter_map(|r| mbar_in_rank(ctx, res, r)).collect(),
            None => vec![res],
        };
        let mut signals = Vec::new();
        let mut targets = Vec::new();
        for r in targets_res {
            let gen = mbar_issue(ctx, r)?;
            all.push((r, SyncCmd::Mbarrier(crate::sync::mbarrier::Cmd::Issue)));
            signals.push(Completion::MbarArrive { res: r, gen, count: 1 });
            targets.push(AsyncTarget { res: r, gen, bytes: 0, arrivals: 1 });
        }
        issued_all.extend(targets.iter().copied());
        let commit = issue_async(
            ctx,
            WarpMask::lane(l),
            Issue {
                kind: AsyncKind::TcgenCommit,
                class: AsyncClass::TcgenCommit,
                proxy: Proxy::Tcgen,
                payload: Payload::None,
                signals,
                after: tracked,
                targets,
                queue: true,
                fill_pattern: Vec::new(),
                tf32_round: false,
                report: None,
                lut_b: None,
                strong: None,
                restricted,
                preds: None,
                group: None,
                tcgen: Some(TcgenIssue { op: TcgenOp::Commit, cta_group: g, class: None, operands: Vec::new() }),
            },
        );
        ctx.aux.tcgen_commits.entry(key).or_default().push(commit);
    }
    support::protocol(ctx, active, all, ProtoExtra { issued: issued_all, ..Default::default() });
    Ok(Flow::Next)
}

fn effective_taddr(ctx: &ExecCtx<'_>, taddr: Operand, row: Operand, col: Operand, lanes: WarpMask) -> Result<u32, ExecError> {
    let t = uniform_over(ctx, taddr, lanes)? as u32;
    let r = uniform_over(ctx, row, lanes)? as u32;
    let c = uniform_over(ctx, col, lanes)? as u32;
    let lane = ((t >> 16).wrapping_add(r)) & 0xffff;
    let column = ((t & 0xffff).wrapping_add(c)) & 0xffff;
    Ok((lane << 16) | column)
}

fn reg_spans(alloc: crate::arena::AllocId, regs: &[Reg], lanes: WarpMask) -> Accesses {
    let mut v = Accesses { items: Vec::with_capacity(lanes.count() as usize * regs.len()) };
    for l in lanes.lanes() {
        for r in regs {
            v.items.push((alloc, None, LaneSpan { lane: l as u8, span: ByteSpan::new((r.0 as u64 * 32 + l as u64) * 8, 8) }));
        }
    }
    v
}

fn emit_async_spans(ctx: &mut ExecCtx<'_>, op: AsyncId, side: Side, kind: AccessKind, mut acc: Accesses) {
    if !ctx.observing || acc.items.is_empty() {
        return;
    }
    let spec = AccessSpec {
        actor: Actor::Async { op, side },
        site: ctx.site(),
        kind,
        sem: Sem::Weak,
        scope: Scope::Cta,
        atomic: false,
        returns_value: false,
        proxy: Proxy::Tcgen,
        // The TMEM address (or the register file): the only pointer operand.
        operand: 0,
    };
    support::emit(ctx, spec, &mut acc);
}

fn ldst_op(ctx: &mut ExecCtx<'_>, class: AsyncClass) -> AsyncId {
    let active = ctx.warp.active;
    let op = if class == AsyncClass::TcgenLd { TcgenOp::Load } else { TcgenOp::Store };
    let tcgen = Some(TcgenIssue { op, cta_group: 1, class: None, operands: Vec::new() });
    issue_async(
        ctx,
        active,
        Issue {
            kind: AsyncKind::TcgenMma,
            class,
            proxy: Proxy::Tcgen,
            payload: Payload::None,
            signals: Vec::new(),
            after: Vec::new(),
            targets: Vec::new(),
            queue: false,
            fill_pattern: Vec::new(),
            tf32_round: false,
            report: None,
            lut_b: None,
            strong: None,
            restricted: false,
            preds: None,
            group: None,
            tcgen,
        },
    )
}

/// PTX: TMEM outside `tcgen05.alloc` results is not addressable.
fn check_piece_live(ctx: &ExecCtx<'_>, p: &semantics::TcgenLdstPiece, t: usize, what: &str) -> Result<(), crate::interp::ExecError> {
    if support::tmem_live(ctx, p.column, 1) {
        return Ok(());
    }
    Err(support::err(
        ctx,
        ExecErrorKind::BadAddress,
        WarpMask::lane(t),
        format!("{what}: tmem column {} (lane {}) is not in a live tcgen05 allocation", p.column, p.tmem_lane),
    ))
}

#[inline]
fn piece_offset(p: &semantics::TcgenLdstPiece) -> u64 {
    addr::tmem_byte_offset(p.tmem_lane, p.column) + p.cell_byte as u64
}

/// What `support::mem_read` records for a capturing wait_until predicate,
/// for the fast path.
#[inline]
fn capture_piece(ctx: &mut ExecCtx<'_>, tmem: crate::arena::AllocId, p: &semantics::TcgenLdstPiece) {
    if let Some(c) = ctx.aux.capture_reads.as_mut() {
        c.push((tmem, ByteSpan::new(piece_offset(p), p.len as u64)));
    }
}

struct RunImages<'m> {
    runs: &'m [semantics::TcgenCellRun],
    at: Vec<Option<usize>>,
    image: Vec<u8>,
}

impl<'m> RunImages<'m> {
    fn load(ctx: &mut ExecCtx<'_>, tmem: crate::arena::AllocId, runs: &'m [semantics::TcgenCellRun], enabled: bool) -> Result<Self, crate::interp::ExecError> {
        let mut at = Vec::with_capacity(runs.len());
        let mut image = Vec::new();
        let size = ctx.arena.get(tmem).size;
        for r in runs {
            let span = ByteSpan::new(addr::tmem_byte_offset(r.tmem_lane, r.column), r.cells as u64 * 4);
            let ok = enabled
                && r.column as u64 + r.cells as u64 <= addr::TMEM_COLS as u64
                && span.end() <= size
                && support::tmem_live(ctx, r.column, r.cells)
                && ctx.arena.first_invalid(support::whole(ctx.arena, tmem), span).is_none();
            if ok {
                let k = image.len();
                image.resize(k + span.len as usize, 0);
                ctx.arena
                    .read(support::whole(ctx.arena, tmem), &[span], &mut image[k..])
                    .map_err(|e| support::arena_err(ctx, e, WarpMask::ALL))?;
                at.push(Some(k));
            } else {
                at.push(None);
            }
        }
        Ok(RunImages { runs, at, image })
    }

    #[inline]
    fn locate(&self, p: &semantics::TcgenLdstPiece, hint: &mut usize) -> Option<usize> {
        let inside = |r: &semantics::TcgenCellRun| r.tmem_lane == p.tmem_lane && p.column >= r.column && p.column < r.column + r.cells;
        let i = if self.runs.get(*hint).is_some_and(inside) {
            *hint
        } else {
            let i = self.runs.partition_point(|r| (r.tmem_lane, r.column) <= (p.tmem_lane, p.column)).checked_sub(1)?;
            if !inside(&self.runs[i]) {
                return None;
            }
            *hint = i;
            i
        };
        self.at[i].map(|k| k + (p.column - self.runs[i].column) as usize * 4 + p.cell_byte as usize)
    }

    fn store(&self, ctx: &mut ExecCtx<'_>, tmem: crate::arena::AllocId) -> Result<(), crate::interp::ExecError> {
        for (r, k) in self.runs.iter().zip(&self.at) {
            if let Some(k) = *k {
                let span = ByteSpan::new(addr::tmem_byte_offset(r.tmem_lane, r.column), r.cells as u64 * 4);
                let v = support::whole(ctx.arena, tmem);
                ctx.arena
                    .write(v, &[span], &self.image[k..k + span.len as usize])
                    .map_err(|e| support::arena_err(ctx, e, WarpMask::ALL))?;
            }
        }
        Ok(())
    }
}

#[inline]
pub fn tcgen_ld(ctx: &mut ExecCtx<'_>, args: &TcgenLdArgs) -> HResult {
    active_or_next!(ctx);
    full_warp(ctx, "tcgen05.ld")?;
    // `.spcompress` carries its op in `red`; a form without `.red` has
    // `red = (op, [])`.
    let compress = if args.spcompress {
        match &args.red {
            Some((op, _)) => Some((*op == crate::program::ReduxOp::Max, args.red_abs)),
            None => return Err(support::unsupported(ctx, "tcgen05.ld .spcompress without its max/min op")),
        }
    } else {
        None
    };
    let active = ctx.warp.active;
    let taddr = effective_taddr(ctx, args.taddr, args.row, args.col, active)?;
    let map = semantics::tcgen_ldst_map(args.shape, args.num, args.pack, ctx.warp.warp_in_cta, taddr)
        .map_err(|e| support::op_err(ctx, e))?;
    let nregs = map.registers;
    let red = match &args.red {
        Some((_, regs)) if regs.is_empty() => None,
        Some((op, regs)) => {
            let ty = regs.first().map(|&r| support::reg_ty(ctx, r).elem).unwrap_or(crate::dtype::Dtype::U32);
            Some((semantics::TcgenLdRed::new(*op, ty, args.red_abs, args.red_nan).map_err(|e| support::op_err(ctx, e))?, regs.clone()))
        }
        None => None,
    };
    let op = ldst_op(ctx, AsyncClass::TcgenLd);
    let tmem = ctx.cta.tmem;
    let mut tspans = Accesses { items: Vec::with_capacity(if ctx.observing { active.count() as usize * nregs } else { 0 }) };
    let mut bytes = vec![0u8; nregs * 4];
    let runs = RunImages::load(ctx, tmem, map.cell_runs(), true)?;
    if compress.is_none() && red.is_none() && runs.at.iter().all(Option::is_some) {
        let key = (args.shape, args.num, args.pack, ctx.warp.warp_in_cta, taddr);
        if let Some(offs) = word_offsets(key, &map, &runs) {
            if args.dsts.len() == nregs && args.dsts.iter().all(|&d| support::reg_ty(ctx, d).mem_bytes() == 4) {
                // Same values, and the same read spans in the same order, as
                // the per-lane path.
                if ctx.observing || ctx.aux.capture_reads.is_some() {
                    for t in active.lanes() {
                        for r in 0..nregs {
                            for p in map.pieces(r, t) {
                                capture_piece(ctx, tmem, p);
                                if ctx.observing {
                                    tspans.items.push((tmem, None, LaneSpan { lane: t as u8, span: ByteSpan::new(piece_offset(p), p.len as u64) }));
                                }
                            }
                        }
                    }
                }
                for (r, &d) in args.dsts.iter().enumerate() {
                    let ty = support::reg_ty(ctx, d);
                    let m = if ty.bits() < 64 { (1u64 << ty.bits()) - 1 } else { u64::MAX };
                    let base = ctx.slot(d);
                    let row = &offs[r * 32..r * 32 + 32];
                    let dst = ctx.warp.reg_mut(base);
                    for t in active.lanes() {
                        let k = row[t] as usize;
                        dst[t] = u32::from_le_bytes(runs.image[k..k + 4].try_into().unwrap()) as u64 & m;
                    }
                    for s in 1..ty.slots() {
                        support::write_masked(ctx.warp.reg_mut(base + s), &[0u64; 32], active);
                    }
                }
                return finish_ld(ctx, args, op, tspans, &red, active);
            }
        }
    }
    if compress.is_none() && red.is_none() {
        // A failing piece returns its error after writing the lanes before
        // it, as a lane-by-lane loop would.
        let stride = nregs * 4;
        let mut all = vec![0u8; active.count() as usize * stride];
        let mut row = [0usize; 32];
        let mut done = 0u32;
        let mut failed = None;
        'lanes: for (li, t) in active.lanes().enumerate() {
            row[t] = li;
            let bytes = &mut all[li * stride..(li + 1) * stride];
            let mut hint = 0usize;
            for r in 0..nregs {
                for p in map.pieces(r, t) {
                    let at = 4 * r + p.reg_byte as usize;
                    let n = p.len as usize;
                    if let Some(k) = runs.locate(p, &mut hint) {
                        capture_piece(ctx, tmem, p);
                        if n == 4 {
                            let w: [u8; 4] = runs.image[k..k + 4].try_into().unwrap();
                            bytes[at..at + 4].copy_from_slice(&w);
                        } else {
                            bytes[at..at + n].copy_from_slice(&runs.image[k..k + n]);
                        }
                    } else {
                        let read = check_piece_live(ctx, p, t, "tcgen05.ld").and_then(|_| {
                            let loc = support::Loc { alloc: tmem, offset: piece_offset(p), window: None, remote: None };
                            support::mem_read(ctx, loc, t, &mut bytes[at..at + n])
                        });
                        if let Err(e) = read {
                            failed = Some(e);
                            break 'lanes;
                        }
                    }
                    if ctx.observing {
                        tspans.items.push((tmem, None, LaneSpan { lane: t as u8, span: ByteSpan::new(piece_offset(p), p.len as u64) }));
                    }
                }
            }
            done |= 1 << t;
        }
        let mut pos = 0usize;
        for &d in &args.dsts {
            let n = support::reg_ty(ctx, d).mem_bytes() as usize;
            let end = (pos + n).min(stride);
            if pos < end {
                support::write_lanes_bytes(ctx, d, WarpMask(done), &all, stride, &row, pos, end);
            }
            pos += n;
        }
        if let Some(e) = failed {
            return Err(e);
        }
    } else {
        for t in active.lanes() {
            bytes.fill(0);
            let mut hint = 0usize;
            for r in 0..nregs {
                for p in map.pieces(r, t) {
                    let at = 4 * r + p.reg_byte as usize;
                    let n = p.len as usize;
                    if let Some(k) = runs.locate(p, &mut hint) {
                        capture_piece(ctx, tmem, p);
                        bytes[at..at + n].copy_from_slice(&runs.image[k..k + n]);
                    } else {
                        check_piece_live(ctx, p, t, "tcgen05.ld")?;
                        let loc = support::Loc { alloc: tmem, offset: piece_offset(p), window: None, remote: None };
                        support::mem_read(ctx, loc, t, &mut bytes[at..at + n])?;
                    }
                    if ctx.observing {
                        tspans.items.push((tmem, None, LaneSpan { lane: t as u8, span: ByteSpan::new(piece_offset(p), p.len as u64) }));
                    }
                }
            }
            let compressed: Vec<u8>;
            let out: &[u8] = match compress {
                Some((max, abs)) => {
                    let words: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
                    // Unreadable (invalid) words already failed or reported at the read.
                    let valid = vec![true; words.len()];
                    let (kept, _) = semantics::tcgen_ld_spcompress(&words, &valid, max, abs).map_err(|e| support::op_err(ctx, e))?;
                    compressed = kept.iter().flat_map(|w| w.to_le_bytes()).collect();
                    &compressed
                }
                None => &bytes,
            };
            let mut pos = 0usize;
            for &d in &args.dsts {
                let n = support::reg_ty(ctx, d).mem_bytes() as usize;
                let end = (pos + n).min(out.len());
                if pos < end {
                    write_lane_bytes(ctx, d, t, &out[pos..end]);
                }
                pos += n;
            }
            if let Some((red, regs)) = &red {
                let words: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
                let v = semantics::tcgen_ld_reduce(*red, &words).map_err(|e| support::op_err(ctx, e))?;
                if let Some(&rr) = regs.first() {
                    write_lane_bytes(ctx, rr, t, &v.to_le_bytes());
                }
            }
        }
    }
    finish_ld(ctx, args, op, tspans, &red, active)
}

/// Call only when every run is in the image: the result is then pure in the
/// map, so cached by the map's own key.
fn word_offsets(key: (TcShape, u16, bool, u32, u32), map: &semantics::TcgenLdstMap, runs: &RunImages<'_>) -> Option<std::rc::Rc<[u32]>> {
    type Key = (TcShape, u16, bool, u32, u32);
    thread_local! {
        static OFFS: std::cell::RefCell<std::collections::HashMap<Key, Option<std::rc::Rc<[u32]>>>> =
            std::cell::RefCell::new(std::collections::HashMap::new());
    }
    if let Some(v) = OFFS.with(|m| m.borrow().get(&key).cloned()) {
        return v;
    }
    let v = (|| {
        if map.pieces_per_register != 1 {
            return None;
        }
        let mut offs = Vec::with_capacity(map.all().len());
        let mut hint = 0usize;
        for p in map.all() {
            if p.len != 4 || p.reg_byte != 0 {
                return None;
            }
            offs.push(u32::try_from(runs.locate(p, &mut hint)?).ok()?);
        }
        (offs.len() == map.registers * 32).then(|| std::rc::Rc::from(offs))
    })();
    OFFS.with(|m| {
        let mut m = m.borrow_mut();
        if m.len() >= 1024 {
            m.clear();
        }
        m.insert(key, v.clone());
    });
    v
}

fn finish_ld(
    ctx: &mut ExecCtx<'_>,
    args: &TcgenLdArgs,
    op: AsyncId,
    tspans: Accesses,
    red: &Option<(semantics::TcgenLdRed, Vec<Reg>)>,
    active: WarpMask,
) -> HResult {
    emit_async_spans(ctx, op, Side::Read, AccessKind::Read, tspans);
    let mut written: Vec<Reg> = args.dsts.clone();
    if let Some((_, regs)) = red {
        written.extend(regs.iter().copied());
    }
    if let Some(&ra) = ctx.aux.reg_allocs.get(ctx.warp.id.0 as usize) {
        let rs = if ctx.observing { reg_spans(ra, &written, active) } else { Accesses::default() };
        emit_async_spans(ctx, op, Side::Write, AccessKind::Write, rs);
    }
    let cmds: Vec<_> = active.lanes().map(|l| (work_res(ctx, l), SyncCmd::TcgenWork(tcgen::WorkCmd::Load))).collect();
    support::step_all(ctx, &cmds)?;
    ctx.aux.tcgen_ldst.entry(ctx.warp.id).or_default().push((op, active, false));
    support::protocol(ctx, active, cmds, ProtoExtra::default());
    Ok(Flow::Next)
}

#[inline]
pub fn tcgen_st(ctx: &mut ExecCtx<'_>, args: &TcgenStArgs) -> HResult {
    active_or_next!(ctx);
    full_warp(ctx, "tcgen05.st")?;
    let active = ctx.warp.active;
    let taddr = effective_taddr(ctx, args.taddr, args.row, args.col, active)?;
    let map = semantics::tcgen_ldst_map(args.shape, args.num, args.unpack, ctx.warp.warp_in_cta, taddr)
        .map_err(|e| support::op_err(ctx, e))?;
    let nregs = map.registers;
    let op = ldst_op(ctx, AsyncClass::TcgenSt);
    let tmem = ctx.cta.tmem;
    let mut tspans = Accesses { items: Vec::with_capacity(if ctx.observing { active.count() as usize * nregs } else { 0 }) };
    let mut runs = RunImages::load(ctx, tmem, map.cell_runs(), true)?;
    let log = !ctx.aux.words.is_empty();
    let mut bytes = Vec::with_capacity(nregs * 4);
    let res = (|| -> Result<(), crate::interp::ExecError> {
        for t in active.lanes() {
            bytes.clear();
            for &s in &args.srcs {
                let ty = support::operand_ty(ctx, s);
                let mut tmp = [0u8; 32];
                support::lane_bytes(ctx, s, ty, t, &mut tmp);
                bytes.extend_from_slice(&tmp[..ty.mem_bytes() as usize]);
            }
            bytes.resize(nregs * 4, 0);
            let mut hint = 0usize;
            for r in 0..nregs {
                for p in map.pieces(r, t) {
                    let at = 4 * r + p.reg_byte as usize;
                    let n = p.len as usize;
                    if let Some(k) = runs.locate(p, &mut hint) {
                        runs.image[k..k + n].copy_from_slice(&bytes[at..at + n]);
                        if log {
                            // Declared-word history, as `mem_write` logs it.
                            ctx.aux.words.log_lane(
                                tmem,
                                ByteSpan::new(piece_offset(p), p.len as u64),
                                &bytes[at..at + n],
                                crate::observe::WordWriter::Other,
                            );
                        }
                    } else {
                        check_piece_live(ctx, p, t, "tcgen05.st")?;
                        let loc = support::Loc { alloc: tmem, offset: piece_offset(p), window: None, remote: None };
                        support::mem_write(ctx, loc, t, &bytes[at..at + n])?;
                    }
                    if ctx.observing {
                        tspans.items.push((tmem, None, LaneSpan { lane: t as u8, span: ByteSpan::new(piece_offset(p), p.len as u64) }));
                    }
                }
            }
        }
        Ok(())
    })();
    runs.store(ctx, tmem)?;
    res?;
    let regs: Vec<Reg> = args.srcs.iter().filter_map(|s| if let Operand::Reg(r) = s { Some(*r) } else { None }).collect();
    if let Some(&ra) = ctx.aux.reg_allocs.get(ctx.warp.id.0 as usize) {
        let rs = if ctx.observing { reg_spans(ra, &regs, active) } else { Accesses::default() };
        emit_async_spans(ctx, op, Side::Read, AccessKind::Read, rs);
    }
    emit_async_spans(ctx, op, Side::Write, AccessKind::Write, tspans);
    let cmds: Vec<_> = active.lanes().map(|l| (work_res(ctx, l), SyncCmd::TcgenWork(tcgen::WorkCmd::Store))).collect();
    support::step_all(ctx, &cmds)?;
    ctx.aux.tcgen_ldst.entry(ctx.warp.id).or_default().push((op, active, true));
    support::protocol(ctx, active, cmds, ProtoExtra::default());
    Ok(Flow::Next)
}

#[inline]
pub fn tcgen_wait(ctx: &mut ExecCtx<'_>, st: bool) -> HResult {
    active_or_next!(ctx);
    full_warp(ctx, if st { "tcgen05.wait::st" } else { "tcgen05.wait::ld" })?;
    let active = ctx.warp.active;
    let w = if st { tcgen::WorkCmd::WaitSt } else { tcgen::WorkCmd::WaitLd };
    let cmds: Vec<_> = active.lanes().map(|l| (work_res(ctx, l), SyncCmd::TcgenWork(w))).collect();
    support::step_all(ctx, &cmds)?;
    support::protocol(ctx, active, cmds, ProtoExtra::default());
    let mut done = Vec::new();
    if let Some(v) = ctx.aux.tcgen_ldst.get_mut(&ctx.warp.id) {
        v.retain_mut(|(op, lanes, is_st)| {
            if *is_st != st || lanes.and(active).is_empty() {
                return true;
            }
            done.push((*op, lanes.and(active)));
            *lanes = lanes.and_not(active);
            !lanes.is_empty()
        });
    }
    for (op, lanes) in done {
        let target = PublishTarget::Warp { warp: ctx.warp.id, lanes };
        support::sync_event(ctx, lanes, SyncKind::AsyncComplete { op, milestone: Side::Write, target });
    }
    Ok(Flow::Next)
}

#[inline]
pub fn tcgen_cp(ctx: &mut ExecCtx<'_>, args: TcgenCpArgs) -> HResult {
    active_or_next!(ctx);
    let active = ctx.warp.active;
    let g = group(args.cta_group);
    let arch = match ctx.program.arch.as_deref() {
        Some(a) if a.starts_with("sm_103") => semantics::TcArch::Sm103,
        Some(a) if a.starts_with("sm_107") => semantics::TcArch::Sm107,
        _ => semantics::TcArch::Sm100,
    };
    let mut all = Vec::new();
    for l in active.lanes() {
        let one = WarpMask::lane(l);
        let taddr = effective_taddr(ctx, args.taddr, args.row, args.col, one)?;
        let sdesc = lane_val(ctx, args.sdesc, l);
        let plan = semantics::tcgen_cp_plan(args.rows, args.bits, args.multicast, args.decompress_bits, sdesc, taddr, g, arch)
            .map_err(|e| support::op_err(ctx, e))?;
        let (srcs, cells) = plan.pairs();
        let ranks: Vec<usize> = if g == 2 {
            let even = (ctx.cta.rank_in_cluster & !1) as usize;
            vec![even, even + 1]
        } else {
            vec![ctx.cta.rank_in_cluster as usize]
        };
        let n = ranks.len() * srcs.len().min(cells.len());
        let mut src = Vec::with_capacity(n);
        let mut dst = Vec::with_capacity(n);
        for r in ranks {
            let (Some(&sm), Some(&tm)) = (ctx.cta.cluster_smem.get(r), ctx.cta.cluster_tmem.get(r)) else {
                return Err(ctx.error(ExecErrorKind::BadAddress, "tcgen05.cp peer CTA outside the cluster"));
            };
            for (s, &(lane, col)) in srcs.iter().zip(&cells) {
                let off = addr::decode_shared(s.start as u32).1 as u64;
                src.push((sm, ByteSpan::new(off, s.len)));
                dst.push((tm, ByteSpan::new(addr::tmem_byte_offset(lane, col), 4)));
            }
        }
        let batch = [
            (ResourceId::TcgenKernel, SyncCmd::TcgenGroup(g)),
            (work_res(ctx, l), SyncCmd::TcgenWork(tcgen::WorkCmd::Issue)),
        ];
        support::step_all(ctx, &batch)?;
        all.extend(batch);
        let after: Vec<AsyncId> = ctx.aux.tcgen_last.get(&ctx.cta.id).copied().into_iter().collect();
        // Landing follows the CTA's pipeline order (`after`), which also
        // covers cross-thread order established by the tcgen05 fence pair.
        let thread_pred: Vec<AsyncId> = ctx.aux.tcgen_last_thread.get(&(ctx.warp.id, l as u8)).copied().into_iter().collect();
        let tcgen_operands = ctx.observing.then(|| vec![(TcgenRole::Shared, src.clone()), (TcgenRole::CopyWrite, dst.clone())]);
        let op = issue_async(
            ctx,
            one,
            Issue {
                kind: AsyncKind::TcgenCp,
                class: AsyncClass::TcgenPipelined,
                proxy: Proxy::Tcgen,
                payload: Payload::TcgenCp { src, dst, decompress_bits: args.decompress_bits },
                signals: Vec::new(),
                after,
                targets: Vec::new(),
                queue: true,
                fill_pattern: Vec::new(),
                tf32_round: false,
                report: None,
                lut_b: None,
                strong: None,
                restricted: false,
                preds: Some(thread_pred),
                group: None,
                tcgen: tcgen_operands.map(|operands| TcgenIssue {
                    op: if args.rows == 4 { TcgenOp::Copy4x256b } else { TcgenOp::Copy },
                    cta_group: g,
                    class: None,
                    operands,
                }),
            },
        );
        ctx.aux.tcgen_last.insert(ctx.cta.id, op);
        ctx.aux.tcgen_last_thread.insert((ctx.warp.id, l as u8), op);
        ctx.aux.tcgen_uncommitted.entry((ctx.warp.id, l as u8)).or_default().push(op);
    }
    support::protocol(ctx, active, all, ProtoExtra::default());
    Ok(Flow::Next)
}


#[inline]
pub fn tcgen_mma(ctx: &mut ExecCtx<'_>, args: &TcgenMmaArgs) -> HResult {
    active_or_next!(ctx);
    // Two lanes executing one MMA site issue two MMAs into the same TMEM
    // accumulator, a kernel bug.
    if ctx.warp.active.count() > 1 {
        let m = ctx.warp.active;
        return Err(support::err(
            ctx,
            ExecErrorKind::Op(crate::semantics::OpErrorKind::Invalid),
            m,
            format!("tcgen05.mma must be issued by a single thread; lanes {:#010x} issued it", m.bits()),
        ));
    }
    let lut_b = match args.lut_b_addr {
        Some(o) => {
            let t = uniform_over(ctx, o, active_lanes(ctx))? as u32;
            let (_, col) = addr::tmem_decode(t);
            if !support::tmem_live(ctx, col, 1) {
                return Err(support::unsupported(ctx, "tcgen05.mma .lut_b address outside a live TMEM allocation"));
            }
            Some(t)
        }
        None => None,
    };
    let active = ctx.warp.active;
    // An absent `.collector_usage` is `::discard` (PTX default); `.ws` has
    // no A collector.
    let collectors = match active.first() {
        Some(l) => {
            let key = (ctx.warp.id, l as u8);
            let ca = match args.collector_a {
                CollectorOp::None if !args.ws => CollectorOp::Discard,
                c => c,
            };
            let cb = match args.collector_b {
                CollectorOp::None => CollectorOp::Discard,
                c => c,
            };
            let state = ctx.aux.tcgen_collectors.get(&key).copied().unwrap_or(0);
            let next = crate::semantics::tc_collector_transition(state, ca, cb, args.ws_b_buffer)
                .map_err(|e| support::op_err(ctx, e))?;
            Some((key, next))
        }
        None => None,
    };
    let g = group(args.cta_group);
    let mut all = Vec::new();
    for l in active.lanes() {
        let v = |o: Operand| lane_val(ctx, o, l);
        let a = match args.a {
            TcA::Smem(o) | TcA::Tmem(o) => v(o),
        };
        let (smem, tmem) = if g == 2 {
            let even = (ctx.cta.rank_in_cluster & !1) as usize;
            let pick = |v: &Vec<crate::arena::AllocId>, own| -> Vec<crate::arena::AllocId> {
                (even..even + 2).map(|r| v.get(r).copied().unwrap_or(own)).collect()
            };
            (pick(&ctx.cta.cluster_smem, ctx.cta.smem), pick(&ctx.cta.cluster_tmem, ctx.cta.tmem))
        } else {
            (vec![ctx.cta.smem], vec![ctx.cta.tmem])
        };
        if let Some(declared) = args.declared {
            crate::semantics::tcgen_mma_check_declared(args.kind, v(args.idesc) as u32, declared)
                .map_err(|e| support::op_err(ctx, e))?;
        }
        let payload = TcgenMmaPayload {
            args: args.clone(),
            d_taddr: v(args.d) as u32,
            a,
            b_desc: v(args.b_desc),
            idesc: v(args.idesc) as u32,
            enable_input_d: v(args.enable_input_d) != 0,
            scale_taddrs: args.block_scale.map(|(sa, sb, _)| (v(sa) as u32, v(sb) as u32)),
            scale_input_d: args.scale_input_d.map(|o| v(o) as u32),
            sparse_meta: args.sparse_meta.map(|o| v(o) as u32),
            disable_output_lane: args
                .disable_output_lane
                .iter()
                .flat_map(|&o| {
                    let x = v(o);
                    if args.ws && support::operand_ty(ctx, o).bits() == 64 {
                        vec![x as u32, (x >> 32) as u32]
                    } else {
                        vec![x as u32]
                    }
                })
                .collect(),
            smem,
            tmem,
        };
        let batch = [
            (ResourceId::TcgenKernel, SyncCmd::TcgenGroup(g)),
            (work_res(ctx, l), SyncCmd::TcgenWork(tcgen::WorkCmd::Issue)),
        ];
        support::step_all(ctx, &batch)?;
        all.extend(batch);
        let after: Vec<AsyncId> = ctx.aux.tcgen_last.get(&ctx.cta.id).copied().into_iter().collect();
        // Pipeline order as in `tcgen_cp`.
        let thread_pred: Vec<AsyncId> = ctx.aux.tcgen_last_thread.get(&(ctx.warp.id, l as u8)).copied().into_iter().collect();
        let tcgen = if ctx.observing {
            Some(TcgenIssue { op: TcgenOp::Mma, cta_group: g, class: mma_class(&payload), operands: mma_footprint(ctx, &payload, lut_b)? })
        } else {
            None
        };
        let mma_payload = matches!(args.a, TcA::Smem(_)).then(|| payload.clone());
        let op = issue_async(
            ctx,
            WarpMask::lane(l),
            Issue {
                kind: AsyncKind::TcgenMma,
                class: AsyncClass::TcgenPipelined,
                proxy: Proxy::Tcgen,
                payload: Payload::TcgenMma(Box::new(payload)),
                signals: Vec::new(),
                after,
                targets: Vec::new(),
                queue: true,
                fill_pattern: Vec::new(),
                tf32_round: false,
                report: None,
                lut_b,
                strong: None,
                restricted: false,
                preds: Some(thread_pred),
                group: None,
                tcgen,
            },
        );
        ctx.aux.tcgen_last.insert(ctx.cta.id, op);
        ctx.aux.tcgen_last_thread.insert((ctx.warp.id, l as u8), op);
        ctx.aux.tcgen_uncommitted.entry((ctx.warp.id, l as u8)).or_default().push(op);
        if let (TcA::Smem(_), Some(p)) = (args.a, mma_payload) {
            shared_a_read(ctx, l, op, &p)?;
        }
    }
    if let Some((key, next)) = collectors {
        ctx.aux.tcgen_collectors.insert(key, next);
    }
    support::protocol(ctx, active, all, ProtoExtra::default());
    Ok(Flow::Next)
}

fn mma_class(p: &TcgenMmaPayload) -> Option<(u32, u32, u32, u8)> {
    match semantics::decode_instr_desc_for(p.idesc, p.args.kind, p.args.cta_group.max(1)) {
        Ok(d) => {
            let accumulator = match d.d {
                Some(crate::dtype::Dtype::F16) => 1,
                Some(crate::dtype::Dtype::S32) => 2,
                _ => 0,
            };
            Some((u32::from(d.m), u32::from(d.n), p.args.kind as u32, accumulator))
        }
        // The decode checks the SM100 descriptor layout, but the MMA ran
        // with its target's; the raw M, N and D-format fields still group
        // MMAs by shape, kind and accumulator.
        Err(_) => Some((((p.idesc >> 24) & 0x1f) * 16, ((p.idesc >> 17) & 0x3f) * 8, p.args.kind as u32, ((p.idesc >> 4) & 0x3) as u8)),
    }
}

fn mma_footprint(ctx: &mut ExecCtx<'_>, p: &TcgenMmaPayload, lut_b: Option<u32>) -> Result<Vec<(TcgenRole, Vec<(crate::arena::AllocId, ByteSpan)>)>, ExecError> {
    // A dense MMA's footprint is a function of its operands' addresses and
    // descriptors; a sparse one's reads follow its metadata bytes.
    if p.sparse_meta.is_some() {
        return mma_footprint_probe(ctx, p, lut_b);
    }
    let key = (p.clone(), lut_b);
    if let Some(hit) = ctx.aux.mma_footprints.get(&key) {
        return Ok(hit.clone());
    }
    let footprint = mma_footprint_probe(ctx, p, lut_b)?;
    ctx.aux.mma_footprints.insert(key, footprint.clone());
    Ok(footprint)
}

fn mma_footprint_probe(ctx: &mut ExecCtx<'_>, p: &TcgenMmaPayload, lut_b: Option<u32>) -> Result<Vec<(TcgenRole, Vec<(crate::arena::AllocId, ByteSpan)>)>, ExecError> {
    use std::cell::RefCell;
    let arch = match ctx.program.arch.as_deref() {
        Some(a) if a.starts_with("sm_103") => semantics::TcArch::Sm103,
        Some(a) if a.starts_with("sm_107") => semantics::TcArch::Sm107,
        _ => semantics::TcArch::Sm100,
    };
    let options = semantics::TcMmaOptions { arch, ti16: p.args.kind == TcMmaKind::Ti16, lut_b, ..Default::default() };
    let smem_reads: RefCell<Vec<(crate::arena::AllocId, ByteSpan)>> = RefCell::new(Vec::new());
    let tmem_reads: RefCell<Vec<(crate::arena::AllocId, ByteSpan)>> = RefCell::new(Vec::new());
    let mut tmem_writes: Vec<(crate::arena::AllocId, ByteSpan)> = Vec::new();
    let arena: &crate::arena::Arena = ctx.arena;
    let read = |al: crate::arena::AllocId, span: ByteSpan, out: &mut [u8]| {
        if span.end() <= arena.get(al).size {
            arena.read_raw_into(al, span, out);
        } else {
            out.fill(0);
        }
    };
    let smem = |cta: u32, a: u32, out: &mut [u8]| -> semantics::OpResult {
        out.fill(0);
        if let Some(&al) = p.smem.get(cta as usize) {
            let span = ByteSpan::new(addr::decode_shared(a).1 as u64, out.len() as u64);
            read(al, span, out);
            smem_reads.borrow_mut().push((al, span));
        }
        Ok(())
    };
    // The probe runs at issue, before this thread's earlier pipelined tcgen05.cp lands (PTX ISA 9.7.18.6.2:
    // tcgen05.cp -> tcgen05.mma orders the copy's writes before the MMA's scale and A reads, not before its issue):
    // the Tensor Memory bytes present now are not the operands the MMA will read, and a stale byte the MMA would
    // reject (a scale factor's padding bit) must not drop the footprint. A dense MMA's footprint does not depend on
    // the values it reads, so it is probed on zeros; a sparse one's follows its metadata bytes.
    let dense = p.sparse_meta.is_none();
    let tr = |cta: u32, lane: u32, col: u32, out: &mut [u8]| -> semantics::OpResult {
        out.fill(0);
        if let Some(&al) = p.tmem.get(cta as usize) {
            let span = ByteSpan::new(addr::tmem_byte_offset(lane, col), out.len() as u64);
            if !dense {
                read(al, span, out);
            }
            tmem_reads.borrow_mut().push((al, span));
        }
        Ok(())
    };
    let mut tw = |cta: u32, lane: u32, col: u32, data: &[u8]| -> semantics::OpResult {
        if let Some(&al) = p.tmem.get(cta as usize) {
            tmem_writes.push((al, ByteSpan::new(addr::tmem_byte_offset(lane, col), data.len() as u64)));
        }
        Ok(())
    };
    // An MMA the probe cannot run fails when it lands; the observer only
    // goes without its footprint here.
    if semantics::tc_mma_ctas(p, &options, &smem, &tr, &mut tw, None).is_err() {
        return Ok(Vec::new());
    }
    let mut shared = smem_reads.into_inner();
    coalesce_sorted(&mut shared);
    if matches!(p.args.a, TcA::Smem(_)) {
        let mut a: Vec<(crate::arena::AllocId, ByteSpan)> = mma_a_footprint(ctx, p)?
            .iter()
            .filter_map(|&(cta, a, n)| p.smem.get(cta as usize).map(|&al| (al, ByteSpan::new(addr::decode_shared(a).1 as u64, n as u64))))
            .collect();
        coalesce_sorted(&mut a);
        shared = crate::sched::subtract_spans(&shared, &a);
    }
    let bases = crate::sched::mma_tmem_operands(p, lut_b);
    let a_tmem = matches!(p.args.a, TcA::Tmem(_));
    // Operand indices: d, [a_tmem], [lut | sp_meta], [sfa, sfb].
    let role = |index: u8| -> TcgenRole {
        let mut next = 1u8;
        if a_tmem {
            if index == next {
                return TcgenRole::MmaA;
            }
            next += 1;
        }
        if (lut_b.is_some() && p.args.lut_b) || p.sparse_meta.is_some() {
            if index == next {
                return TcgenRole::MmaA;
            }
            next += 1;
        }
        if index == 0 { TcgenRole::MmaC } else if index >= next { TcgenRole::MmaScale } else { TcgenRole::MmaA }
    };
    let mut out = vec![(TcgenRole::Shared, shared)];
    let mut tmem_reads = tmem_reads.into_inner();
    coalesce_sorted(&mut tmem_reads);
    for (index, spans) in crate::sched::split_tmem_reads(&tmem_reads, &bases) {
        let r = role(index);
        if r == TcgenRole::MmaC && !p.enable_input_d {
            continue;
        }
        out.push((r, spans));
    }
    coalesce_sorted(&mut tmem_writes);
    for (index, spans) in crate::sched::split_tmem_reads(&tmem_writes, &bases) {
        out.push((if index == 0 { TcgenRole::MmaD } else { TcgenRole::MmaAShift }, spans));
    }
    Ok(out)
}

fn mma_a_footprint(ctx: &mut ExecCtx<'_>, p: &TcgenMmaPayload) -> Result<Vec<(u32, u32, u32)>, ExecError> {
    // Swizzling sees A's start only modulo 1024 bytes, so the footprint is
    // cached relative to the start. The value is a pure function of the
    // key, so one process-wide cache serves every partition, worker thread
    // and run.
    type Key = (u64, u64, u32, u8, TcMmaKind, semantics::TcArch, bool);
    type Footprints = std::sync::Mutex<std::collections::HashMap<Key, std::sync::Arc<[(u32, u32, u32)]>>>;
    static FOOTPRINTS: std::sync::OnceLock<Footprints> = std::sync::OnceLock::new();
    let start = ((p.a & 0x3fff) << 4) as u32;
    let arch = match ctx.program.arch.as_deref() {
        Some(a) if a.starts_with("sm_103") => semantics::TcArch::Sm103,
        Some(a) if a.starts_with("sm_107") => semantics::TcArch::Sm107,
        _ => semantics::TcArch::Sm100,
    };
    let ti16 = p.args.kind == TcMmaKind::Ti16;
    let key: Key = (p.a & !0x3fff, (start % 1024) as u64, p.idesc, p.args.cta_group, p.args.kind, arch, ti16);
    let cache = FOOTPRINTS.get_or_init(Default::default);
    let hit = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned();
    let rel = match hit {
        Some(v) => v,
        None => {
            let options = semantics::TcMmaOptions { arch, ti16, ..Default::default() };
            let out = mma_a_footprint_probe(p, &options);
            let rel: std::sync::Arc<[(u32, u32, u32)]> = out.iter().map(|&(c, a, n)| (c, a.wrapping_sub(start), n)).collect();
            let mut m = cache.lock().unwrap_or_else(|e| e.into_inner());
            if m.len() >= 4096 {
                m.clear();
            }
            m.insert(key, rel.clone());
            rel
        }
    };
    Ok(rel.iter().map(|&(c, r, n)| (c, r.wrapping_add(start), n)).collect())
}

/// `preds: []` in its AsyncIssue; it lands right after the MMA, so the MMA
/// has read A when it completes.
fn shared_a_read(ctx: &mut ExecCtx<'_>, l: usize, mma: AsyncId, p: &TcgenMmaPayload) -> Result<(), ExecError> {
    // The op exists whether or not anyone observes: landing order and
    // commit tracking must not depend on the observer.
    let reads = if ctx.observing { mma_a_footprint(ctx, p)? } else { Vec::new() };
    let mut spans: Vec<(crate::arena::AllocId, ByteSpan)> = reads
        .iter()
        .filter_map(|&(cta, a, n)| p.smem.get(cta as usize).map(|&al| (al, ByteSpan::new(addr::decode_shared(a).1 as u64, n as u64))))
        .collect();
    spans.sort();
    let mut merged: Vec<(crate::arena::AllocId, ByteSpan)> = Vec::new();
    for (a, s) in spans {
        match merged.last_mut() {
            Some((la, ls)) if *la == a && s.start <= ls.end() => {
                let end = ls.end().max(s.end());
                ls.len = end - ls.start;
            }
            _ => merged.push((a, s)),
        }
    }
    let op = issue_async(
        ctx,
        WarpMask::lane(l),
        Issue {
            kind: AsyncKind::TcgenMma,
            class: AsyncClass::TcgenPipelined,
            proxy: Proxy::Async,
            payload: Payload::None,
            signals: Vec::new(),
            after: Vec::new(),
            targets: Vec::new(),
            queue: true,
            fill_pattern: Vec::new(),
            tf32_round: false,
            report: None,
            lut_b: None,
            strong: None,
            restricted: false,
            preds: None,
            group: None,
            tcgen: ctx.observing.then(|| TcgenIssue { op: TcgenOp::MmaSharedARead, cta_group: p.args.cta_group.max(1), class: None, operands: vec![(TcgenRole::Shared, merged.clone())] }),
        },
    );
    if let Some(o) = ctx.sync.async_ops.get_mut(&op) {
        o.after.push(mma);
    }
    if let Some(m) = ctx.aux.async_meta.get_mut(&op) {
        m.a_reads = merged.clone();
        m.is_a_read = true;
    }
    if let Some(m) = ctx.aux.async_meta.get_mut(&mma) {
        m.a_reads = merged;
    }
    ctx.aux.tcgen_uncommitted.entry((ctx.warp.id, l as u8)).or_default().push(op);
    ctx.aux.tcgen_shared_reads.entry((ctx.warp.id, l as u8)).or_default().push(op);
    Ok(())
}

#[inline]
pub fn tile(ctx: &mut ExecCtx<'_>, args: &TileArgs) -> HResult {
    active_or_next!(ctx);
    Err(support::unsupported(
        ctx,
        &format!("Instr::Tile ({:?}): tile ops must be lowered through TVM dispatch to PTX-level IR", args.op),
    ))
}

/// Runs the MMA twice, the second time with A's start moved by 1024 bytes
/// (64 descriptor units: a swizzle-atom multiple, so swizzling is
/// unchanged); the reads that moved are A's.
pub(crate) fn mma_a_footprint_probe(p: &TcgenMmaPayload, options: &semantics::TcMmaOptions) -> Vec<(u32, u32, u32)> {
    use std::cell::RefCell;
    let probe = |payload: &TcgenMmaPayload| -> Vec<(u32, u32, u32)> {
        let reads: RefCell<Vec<(u32, u32, u32)>> = RefCell::new(Vec::new());
        let smem = |cta: u32, a: u32, out: &mut [u8]| -> semantics::OpResult {
            out.fill(0);
            reads.borrow_mut().push((cta, a, out.len() as u32));
            Ok(())
        };
        let tr = |_: u32, _: u32, _: u32, out: &mut [u8]| -> semantics::OpResult {
            out.fill(0);
            Ok(())
        };
        let mut tw = |_: u32, _: u32, _: u32, _: &[u8]| -> semantics::OpResult { Ok(()) };
        let _ = semantics::tc_mma_ctas(payload, options, &smem, &tr, &mut tw, None);
        reads.into_inner()
    };
    let first = probe(p);
    let start = p.a & 0x3fff;
    let delta: i64 = if start + 64 < 0x4000 { 64 } else { -64 };
    let mut moved = p.clone();
    moved.a = (p.a & !0x3fff) | ((start as i64 + delta) as u64 & 0x3fff);
    let second = probe(&moved);
    let mut out = Vec::new();
    if first.len() == second.len() {
        for (x, y) in first.iter().zip(&second) {
            if x.0 == y.0 && y.1 as i64 == x.1 as i64 + delta * 16 {
                out.push(*x);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::AllocId;
    use numsim_oplib::tcgen05::encode::{encode_dense_instr_descriptor_fields, encode_matrix_descriptor};

    #[test]
    fn shared_a_footprint_excludes_b() {
        let k = 16usize;
        let (m, n) = (128usize, 16usize);
        // K-major no-swizzle: 8x16-byte core matrices, lbo 128, sbo 256.
        let desc = |start: u32| encode_matrix_descriptor(start, 128 >> 4, 256 >> 4, 0);
        let idesc = encode_dense_instr_descriptor_fields("float32", "bfloat16", "bfloat16", m as i64, n as i64, k as i64, false, false, 1, false, false, false, false).unwrap() as u32;
        let c = Operand::Const(ConstId(0));
        let p = TcgenMmaPayload {
            args: TcgenMmaArgs {
                kind: TcMmaKind::F16,
                cta_group: 1,
                d: c,
                a: TcA::Smem(c),
                b_desc: c,
                idesc: c,
                enable_input_d: c,
                ws: false,
                ws_b_buffer: 0,
                block_scale: None,
                scale_input_d: None,
                sparse_meta: None,
                disable_output_lane: Vec::new(),
                collector_a: CollectorOp::None,
                collector_b: CollectorOp::None,
                ashift: false,
                lut_b: false,
                lut_b_addr: None,
                declared: None,
            },
            d_taddr: 0,
            a: desc(0x1000),
            b_desc: desc(0x8000),
            idesc,
            enable_input_d: false,
            scale_taddrs: None,
            scale_input_d: None,
            sparse_meta: None,
            disable_output_lane: Vec::new(),
            smem: vec![AllocId(0)],
            tmem: vec![AllocId(1)],
        };
        let a = mma_a_footprint_probe(&p, &semantics::TcMmaOptions::default());
        assert!(!a.is_empty());
        let bytes: u32 = a.iter().map(|x| x.2).sum();
        assert_eq!(bytes as usize, m * k * 2, "every A byte, once");
        assert!(a.iter().all(|&(_, addr, len)| addr >= 0x1000 && addr + len <= 0x8000), "{a:?}");
    }
}
