use super::HResult;
use crate::arena::{AllocId, ByteSpan};
use crate::interp::aux::AsyncMeta;
use crate::interp::support::{self, lane_bytes, lane_int, lane_val, Accesses, Loc, ProtoExtra};
use crate::interp::{ExecCtx, ExecError, ExecErrorKind, Flow};
use crate::observe::{AccessKind, AsyncClass, AsyncTarget, FenceEvent, IssueAccess, PublishTarget, Side, SyncKind};
use crate::semantics::TensorMapDesc;
use crate::program::*;
use crate::sync::async_group::{self, Domain};
use crate::sync::completion::{AsyncKind, AsyncOp, AsyncSource, Payload};
use crate::sync::{mbarrier, AsyncId, Completion, Outcome, ResourceId, Step, SyncCmd};
use crate::value::WarpMask;

pub fn footprint(p: &Payload) -> Vec<(AllocId, ByteSpan)> {
    match p {
        Payload::None | Payload::TcgenMma(_) => Vec::new(),
        Payload::Copy { src, dst, zero_fill } => src.iter().chain(dst).chain(zero_fill).copied().collect(),
        Payload::Reduce { src, dst, .. } => src.iter().chain(dst).copied().collect(),
        Payload::Data { dst, .. } | Payload::ReduceData { dst, .. } => dst.clone(),
        Payload::TcgenCp { src, dst, .. } => src.iter().chain(dst).copied().collect(),
    }
}

pub struct Issue {
    pub kind: AsyncKind,
    pub class: AsyncClass,
    pub proxy: Proxy,
    pub payload: Payload,
    pub signals: Vec<Completion>,
    pub after: Vec<AsyncId>,
    pub targets: Vec<AsyncTarget>,
    pub queue: bool,
    pub fill_pattern: Vec<u8>,
    pub tf32_round: bool,
    pub report: Option<ReportMode>,
    pub lut_b: Option<u32>,
    pub strong: Option<Scope>,
    pub restricted: bool,
    /// tcgen05 ops land in the CTA's pipeline order (`after`) but name only
    /// the issuing thread's predecessor (PTX §9.7.16.6).
    pub preds: Option<Vec<AsyncId>>,
    pub group: Option<Domain>,
    pub tcgen: Option<crate::observe::TcgenIssue>,
}

fn issue_accesses(p: &Payload, lane: u8) -> Vec<IssueAccess> {
    let (reads, writes): (&[(AllocId, ByteSpan)], Vec<&[(AllocId, ByteSpan)]>) = match p {
        Payload::None | Payload::TcgenMma(_) => (&[], Vec::new()),
        Payload::Copy { src, dst, zero_fill } => (src, vec![dst, zero_fill]),
        Payload::Reduce { src, dst, .. } | Payload::TcgenCp { src, dst, .. } => (src, vec![dst]),
        Payload::Data { dst, .. } | Payload::ReduceData { dst, .. } => (&[], vec![dst]),
    };
    let reduce = matches!(p, Payload::Reduce { .. } | Payload::ReduceData { .. });
    let access = |write: bool| move |&(alloc, span): &(AllocId, ByteSpan)| IssueAccess { lane, write, reduce: write && reduce, alloc, span };
    reads.iter().map(access(false)).chain(writes.into_iter().flatten().map(access(true))).collect()
}

pub fn issue_async(ctx: &mut ExecCtx<'_>, lanes: WarpMask, is: Issue) -> AsyncId {
    issue_async_with(ctx, lanes, is, Vec::new())
}

/// `observed`: accesses the payload does not list (a sub-byte tensor copy moves bit fragments), reported with the
/// issue only.
pub fn issue_async_with(ctx: &mut ExecCtx<'_>, lanes: WarpMask, is: Issue, observed: Vec<IssueAccess>) -> AsyncId {
    let id = ctx.aux.next_async_id();
    let phases = is
        .signals
        .iter()
        .filter_map(|c| match *c {
            Completion::MbarTx { res, gen, .. } | Completion::MbarArrive { res, gen, .. } => Some((res, gen)),
            _ => None,
        })
        .collect();
    if ctx.observing {
        let fp = footprint(&is.payload);
        support::sync_event(
            ctx,
            lanes,
            SyncKind::AsyncIssue {
                op: id,
                kind: is.kind,
                class: is.class,
                proxy: is.proxy,
                group: is.group,
                accesses: {
                    let mut accesses = issue_accesses(&is.payload, lanes.first().unwrap_or(0) as u8);
                    accesses.extend(observed);
                    accesses
                },
                tcgen: is.tcgen.clone(),
                preds: is.preds.clone().unwrap_or_else(|| is.after.clone()),
                footprint: fp,
                targets: is.targets.clone(),
                restricted: is.restricted,
            },
        );
    }
    let lane = lanes.first().unwrap_or(0) as u8;
    ctx.aux.async_meta.insert(
        id,
        AsyncMeta {
            lane,
            class: is.class,
            proxy: is.proxy,
            phases,
            fill_pattern: is.fill_pattern,
            tf32_round: is.tf32_round,
            report: is.report,
            lut_b: is.lut_b,
            strong: is.strong,
            bit_frags: Vec::new(),
            dead: Vec::new(),
            a_reads: Vec::new(),
            is_a_read: false,
        },
    );
    if is.queue {
        let source = AsyncSource { warp: ctx.warp.id, cta: ctx.cta.id, site: ctx.site(), seq: ctx.warp.sync_seq };
        ctx.sync.push_async_op(AsyncOp {
            id,
            source,
            kind: is.kind,
            payload: is.payload,
            signals: is.signals,
            after: is.after,
        });
    }
    id
}

pub fn mbar_res(ctx: &ExecCtx<'_>, space: AddrSpace, a: u64, lane: usize) -> Result<ResourceId, ExecError> {
    if space == AddrSpace::Shared {
        let (rank, _) = crate::arena::addr::decode_shared(a as u32);
        if rank != ctx.cta.rank_in_cluster {
            return Err(support::err(
                ctx,
                ExecErrorKind::BadAddress,
                WarpMask::lane(lane),
                format!("shared::cta mbarrier address {a:#x} names CTA rank {rank}, not the executing CTA (rank {})", ctx.cta.rank_in_cluster),
            ));
        }
    }
    let loc = support::resolve(ctx, space, a, lane, 8)?;
    if ctx.arena.get(loc.alloc).space != crate::arena::Space::Shared {
        return Err(support::err(ctx, ExecErrorKind::BadAddress, WarpMask::lane(lane), "mbarrier not in shared memory"));
    }
    if loc.offset % 8 != 0 {
        return Err(support::err(ctx, ExecErrorKind::Misaligned, WarpMask::lane(lane), "mbarrier address is not 8-byte aligned"));
    }
    let cta = loc.remote.unwrap_or(ctx.cta.id);
    Ok(ResourceId::Mbarrier { cta, alloc: loc.alloc, offset: loc.offset as u32 })
}

/// Resolving per lane dominated a failed `mbarrier.try_wait` retry. Exact:
/// an address that resolves Ok for one lane resolves to the same mbarrier
/// for every lane (only a local address depends on the lane, and a local
/// mbarrier is always an error).
#[inline]
pub fn mbar_res_memo(ctx: &ExecCtx<'_>, space: AddrSpace, a: u64, lane: usize, memo: &mut Option<(u64, ResourceId)>) -> Result<ResourceId, ExecError> {
    if let Some((ma, r)) = *memo {
        if ma == a {
            debug_assert_eq!(mbar_res(ctx, space, a, lane).ok(), Some(r), "lane-dependent mbarrier resolution");
            return Ok(r);
        }
    }
    let r = mbar_res(ctx, space, a, lane)?;
    *memo = Some((a, r));
    Ok(r)
}

pub fn mbar_in_rank(ctx: &ExecCtx<'_>, res: ResourceId, rank: u32) -> Option<ResourceId> {
    let ResourceId::Mbarrier { offset, .. } = res else { return None };
    let alloc = *ctx.cta.cluster_smem.get(rank as usize)?;
    let cta = *ctx.cta.cluster_ctas.get(rank as usize)?;
    Some(ResourceId::Mbarrier { cta, alloc, offset })
}

pub fn mbar_issue(ctx: &mut ExecCtx<'_>, res: ResourceId) -> Result<u64, ExecError> {
    match support::step(ctx, res, SyncCmd::Mbarrier(mbarrier::Cmd::Issue))? {
        Step::Done(Outcome::Mbarrier(mbarrier::Outcome::Issued { gen })) => Ok(gen),
        other => Err(ctx.error(ExecErrorKind::Internal, format!("mbarrier Issue returned {other:?}"))),
    }
}

pub fn ranks_of(ctx: &ExecCtx<'_>, mask: u64) -> Result<Vec<u32>, ExecError> {
    let n = ctx.launch.ctas_per_cluster().min(64);
    let outside = if n >= 64 { 0 } else { mask >> n };
    if outside != 0 {
        return Err(ctx.error(
            ExecErrorKind::BadAddress,
            format!("multicast CTA mask {mask:#x} names ranks outside the {n}-CTA cluster"),
        ));
    }
    Ok((0..n).filter(|r| mask >> r & 1 == 1).collect())
}

fn smem_loc_in_rank(ctx: &ExecCtx<'_>, loc: Loc, rank: u32) -> Option<(AllocId, u64)> {
    Some((*ctx.cta.cluster_smem.get(rank as usize)?, loc.offset))
}

pub fn group_res(ctx: &ExecCtx<'_>, lane: usize, domain: Domain) -> ResourceId {
    ResourceId::AsyncGroup { warp: ctx.warp.id, lane: lane as u8, domain }
}

#[inline]
pub fn cp_async(
    ctx: &mut ExecCtx<'_>,
    dst: Operand,
    src: Operand,
    cp_size: u8,
    src_size: Option<Operand>,
    ignore_src: Option<Operand>,
    _mods: MemMods,
) -> HResult {
    active_or_next!(ctx);
    let active = ctx.warp.active;
    let cp = cp_size as u64;
    let mut lanes_ops = Vec::with_capacity(active.count() as usize);
    for l in active.lanes() {
        let da = lane_val(ctx, dst, l);
        let dspace = if da >> 32 == 0 { AddrSpace::Shared } else { AddrSpace::Generic };
        let dl = support::resolve(ctx, dspace, da, l, cp)?;
        let mut n = match src_size {
            Some(o) => lane_val(ctx, o, l).min(cp),
            None => cp,
        };
        if let Some(p) = ignore_src {
            if lane_val(ctx, p, l) != 0 {
                n = 0;
            }
        }
        let (mut s, mut d, mut z) = (Vec::new(), Vec::new(), Vec::new());
        if n > 0 {
            let sl = support::resolve(ctx, AddrSpace::Generic, lane_val(ctx, src, l), l, n)?;
            s.push((sl.alloc, sl.span(n)));
            d.push((dl.alloc, dl.span(n)));
        }
        if n < cp {
            z.push((dl.alloc, ByteSpan::new(dl.offset + n, cp - n)));
        }
        lanes_ops.push((l, Payload::Copy { src: s, dst: d, zero_fill: z }));
    }
    let cmds: Vec<(ResourceId, SyncCmd)> = active
        .lanes()
        .map(|l| (group_res(ctx, l, Domain::CpAsync), SyncCmd::AsyncGroup(async_group::Cmd::Issue)))
        .collect();
    support::step_all(ctx, &cmds)?;
    for (l, payload) in lanes_ops {
        let op = issue_async(
            ctx,
            WarpMask::lane(l),
            Issue {
                kind: AsyncKind::CpAsync,
                class: AsyncClass::Copy,
                proxy: Proxy::Generic,
                payload,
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
                group: Some(Domain::CpAsync),
                tcgen: None,
            },
        );
        ctx.aux.groups.issue(group_res(ctx, l, Domain::CpAsync), op);
        ctx.aux.cp_async_unpublished.entry((ctx.warp.id, l as u8)).or_default().push(op);
    }
    support::protocol(ctx, active, cmds, ProtoExtra::default());
    Ok(Flow::Next)
}

#[inline]
pub fn async_commit(ctx: &mut ExecCtx<'_>, domain: Domain) -> HResult {
    active_or_next!(ctx);
    let active = ctx.warp.active;
    let cmds: Vec<(ResourceId, SyncCmd)> = active
        .lanes()
        .map(|l| (group_res(ctx, l, domain), SyncCmd::AsyncGroup(async_group::Cmd::Commit)))
        .collect();
    let Step::Done(outs) = support::step_all(ctx, &cmds)? else {
        return Err(ctx.error(ExecErrorKind::Internal, "commit_group blocked"));
    };
    for ((res, _), out) in cmds.iter().zip(&outs) {
        if let Outcome::AsyncGroup(async_group::Outcome::Committed { ordinal, .. }) = *out {
            let due = ctx.aux.groups.commit(*res, ordinal);
            ctx.sync.queue_completions(due);
        }
    }
    support::protocol(ctx, active, cmds, ProtoExtra { outcomes: outs, ..Default::default() });
    Ok(Flow::Next)
}

#[inline]
pub fn async_wait(ctx: &mut ExecCtx<'_>, domain: Domain, n: u32, read: bool) -> HResult {
    active_or_next!(ctx);
    let active = ctx.warp.active;
    let cmd = SyncCmd::AsyncGroup(async_group::Cmd::Wait { n: n as u64, read });
    // All lanes or none: a partial retirement would lose its events.
    let mut covered: Vec<(AsyncId, WarpMask)> = Vec::new();
    let mut prefixes: Vec<(usize, ResourceId, Vec<u64>)> = Vec::new();
    for l in active.lanes() {
        let res = group_res(ctx, l, domain);
        let prefix: Vec<u64> = match ctx.sync.get(res) {
            Some(crate::sync::Resource::AsyncGroup(s)) => {
                let k = async_group::wait_prefix_len(s, n as u64);
                s.groups.iter().take(k).map(|g| g.ordinal).collect()
            }
            _ => Vec::new(),
        };
        prefixes.push((l, res, prefix));
    }
    let all: Vec<(ResourceId, SyncCmd)> = prefixes.iter().map(|(_, r, _)| (*r, cmd)).collect();
    if let Step::Blocked(r) = support::step_all(ctx, &all)? {
        return Ok(Flow::Blocked(r));
    }
    for (l, res, prefix) in prefixes {
        for ord in prefix {
            let key = (res, ord);
            let ops = if read { ctx.aux.groups.members.get(&key).cloned() } else { ctx.aux.groups.members.remove(&key) };
            if !ctx.observing {
                continue;
            }
            for op in ops.unwrap_or_default() {
                match covered.iter_mut().find(|(o, _)| *o == op) {
                    Some((_, m)) => *m = m.or(WarpMask::lane(l)),
                    None => covered.push((op, WarpMask::lane(l))),
                }
            }
        }
    }
    covered.sort_by_key(|(op, _)| *op);
    let cmds: Vec<(ResourceId, SyncCmd)> = active.lanes().map(|l| (group_res(ctx, l, domain), cmd)).collect();
    support::protocol(ctx, active, cmds, ProtoExtra::default());
    let milestone = if read { Side::Read } else { Side::Write };
    for (op, lanes) in covered {
        let target = PublishTarget::Warp { warp: ctx.warp.id, lanes };
        support::sync_event(ctx, lanes, SyncKind::AsyncComplete { op, milestone, target });
    }
    Ok(Flow::Next)
}

#[inline]
pub fn cp_async_mbar_arrive(ctx: &mut ExecCtx<'_>, mbar: Operand, space: AddrSpace, noinc: bool) -> HResult {
    active_or_next!(ctx);
    let active = ctx.warp.active;
    let mut all_cmds = Vec::new();
    let mut outcomes = Vec::new();
    let mut targets = Vec::new();
    for l in active.lanes() {
        let res = mbar_res(ctx, space, lane_val(ctx, mbar, l), l)?;
        if !noinc {
            let c = SyncCmd::Mbarrier(mbarrier::Cmd::IncPending { count: 1 });
            let out = support::step(ctx, res, c)?;
            all_cmds.push((res, c));
            outcomes.push(match out { Step::Done(o) => o, Step::Blocked(_) => Outcome::Mbarrier(mbarrier::Outcome::Blocked) });
        }
        let gen = mbar_issue(ctx, res)?;
        all_cmds.push((res, SyncCmd::Mbarrier(mbarrier::Cmd::Issue)));
        outcomes.push(Outcome::Mbarrier(mbarrier::Outcome::Issued { gen }));
        let arrival = Completion::MbarArrive { res, gen, count: 1 };
        let gres = group_res(ctx, l, Domain::CpAsync);
        let c = SyncCmd::AsyncGroup(async_group::Cmd::ArriveOn);
        let out = support::step(ctx, gres, c)?;
        all_cmds.push((gres, c));
        outcomes.push(match out { Step::Done(o) => o, Step::Blocked(_) => Outcome::AsyncGroup(async_group::Outcome::Blocked) });
        // When the arrive fires, every prior cp.async of this lane is
        // published to that phase.
        let prior = ctx.aux.cp_async_unpublished.remove(&(ctx.warp.id, l as u8)).unwrap_or_default();
        match out {
            Step::Done(Outcome::AsyncGroup(async_group::Outcome::ArriveOn { group: Some(ord) })) => {
                if ctx.aux.groups.open.get(&gres).is_some_and(|v| !v.is_empty()) {
                    // The open issues became a non-closing batch.
                    let due = ctx.aux.groups.commit(gres, ord);
                    ctx.sync.queue_completions(due);
                }
                ctx.aux.groups.arrivals.entry((gres, ord)).or_default().push(arrival);
                ctx.aux.cp_arrive_publish.entry((gres, ord)).or_default().push((res, gen, prior));
            }
            Step::Done(_) => {
                ctx.sync.queue_completion(arrival);
                // Nothing pending: the prior copies already landed.
                for op in prior {
                    let target = PublishTarget::Phase { obj: res, phase: gen };
                    support::async_event(ctx, op, SyncKind::AsyncComplete { op, milestone: Side::Write, target });
                }
            }
            Step::Blocked(r) => return Ok(Flow::Blocked(r)),
        }
        targets.push(AsyncTarget { res, gen, bytes: 0, arrivals: 1 });
    }
    let extra = ProtoExtra { issued: targets, outcomes, ..Default::default() };
    support::protocol(ctx, active, all_cmds, extra);
    Ok(Flow::Next)
}

fn bind_mbar_tx(
    ctx: &mut ExecCtx<'_>,
    targets: &[ResourceId],
    bytes: u64,
    signals: &mut Vec<Completion>,
    issued: &mut Vec<AsyncTarget>,
    cmds: &mut Vec<(ResourceId, SyncCmd)>,
) -> Result<(), ExecError> {
    for &res in targets {
        let gen = mbar_issue(ctx, res)?;
        cmds.push((res, SyncCmd::Mbarrier(mbarrier::Cmd::Issue)));
        signals.push(Completion::MbarTx { res, gen, bytes });
        issued.push(AsyncTarget { res, gen, bytes, arrivals: 0 });
    }
    Ok(())
}

#[inline]
pub fn bulk_copy(ctx: &mut ExecCtx<'_>, args: BulkCopyArgs) -> HResult {
    active_or_next!(ctx);
    let active = ctx.warp.active;
    check_report(ctx, args.report, &args.completion)?;
    let mut cmds = Vec::new();
    let mut issued = Vec::new();
    for l in active.lanes() {
        let size = lane_val(ctx, args.size, l);
        let sa = lane_val(ctx, args.src, l);
        let da = lane_val(ctx, args.dst, l);
        crate::semantics::bulk_copy_layout(size, sa, da, l, args.reduce.is_some()).map_err(|e| support::op_err(ctx, e))?;
        // `.ignore_oob`: tx still counts `size`.
        let (left, right) = match args.ignore_oob {
            Some(io) => {
                let left = io.ignore_bytes_left.map(|o| lane_val(ctx, o, l)).unwrap_or(0);
                let right = io.ignore_bytes_right.map(|o| lane_val(ctx, o, l)).unwrap_or(0);
                // PTX: each ignored-byte count must be in 0..=15.
                for (what, v) in [("ignoreBytesLeft", left), ("ignoreBytesRight", right)] {
                    if v > 15 {
                        return Err(support::err(
                            ctx,
                            ExecErrorKind::Op(crate::semantics::OpErrorKind::Invalid),
                            WarpMask::lane(l),
                            format!("cp.async.bulk .ignore_oob {what} = {v} must be in 0..=15"),
                        ));
                    }
                }
                (left.min(size), right)
            }
            None => (0, 0),
        };
        let copy = size.saturating_sub(left).saturating_sub(right);
        let sl = support::resolve(ctx, args.src_space, sa.wrapping_add(left), l, copy)?;
        let dl = support::resolve(ctx, args.dst_space, lane_val(ctx, args.dst, l), l, size)?;
        let mask = args.byte_mask.map(|m| lane_val(ctx, m, l) as u16);
        let mut dsts: Vec<(AllocId, ByteSpan)> = Vec::new();
        let mut ranks: Vec<Option<u32>> = Vec::new();
        match args.multicast {
            Some(m) => {
                for r in ranks_of(ctx, lane_val(ctx, m, l))? {
                    let (alloc, off) = smem_loc_in_rank(ctx, dl, r)
                        .ok_or_else(|| ctx.error(ExecErrorKind::BadAddress, "multicast rank out of range"))?;
                    dsts.push((alloc, ByteSpan::new(off, size)));
                    ranks.push(Some(r));
                }
            }
            None => {
                dsts.push((dl.alloc, dl.span(size)));
                ranks.push(None);
            }
        }
        let runs: Vec<(u64, u64)> = byte_runs(size, mask)
            .into_iter()
            .filter_map(|(o, n)| {
                let lo = o.max(left);
                let hi = (o + n).min(left + copy);
                (lo < hi).then_some((lo, hi - lo))
            })
            .collect();
        let mut srcs: Vec<(AllocId, ByteSpan)> = Vec::new();
        let mut dsts2: Vec<(AllocId, ByteSpan)> = Vec::new();
        for (da, ds) in &dsts {
            for &(o, n) in &runs {
                srcs.push((sl.alloc, ByteSpan::new(sl.offset + (o - left), n)));
                dsts2.push((*da, ByteSpan::new(ds.start + o, n)));
            }
        }
        let mut dead: Vec<(AllocId, ByteSpan)> = Vec::new();
        if args.ignore_oob.is_some() && args.reduce.is_none() {
            for (o, n) in byte_runs(size, mask) {
                for (lo, hi) in [(o, (o + n).min(left)), (o.max(left + copy), o + n)] {
                    if lo < hi {
                        for (da, ds) in &dsts {
                            dead.push((*da, ByteSpan::new(ds.start + lo, hi - lo)));
                        }
                    }
                }
            }
        }
        let dsts = dsts2;
        let (kind, payload) = match args.reduce {
            Some((op, dtype)) => (AsyncKind::BulkReduce, Payload::Reduce { op, dtype, src: srcs, dst: dsts }),
            None => (AsyncKind::Bulk, Payload::Copy { src: srcs, dst: dsts, zero_fill: Vec::new() }),
        };
        let mut signals = Vec::new();
        let mut targets = Vec::new();
        let mut group = None;
        match args.completion {
            BulkCompletion::Mbarrier { mbar, space } => {
                let res = mbar_res(ctx, space, lane_val(ctx, mbar, l), l)?;
                if args.report.is_some() {
                    require_layout_v1(ctx, res)?;
                }
                let res_list: Vec<ResourceId> = ranks
                    .iter()
                    .map(|r| match r {
                        Some(r) => mbar_in_rank(ctx, res, *r).unwrap_or(res),
                        None => res,
                    })
                    .collect();
                bind_mbar_tx(ctx, &res_list, size, &mut signals, &mut targets, &mut cmds)?;
            }
            BulkCompletion::Group => {
                let gres = group_res(ctx, l, Domain::Bulk);
                let c = SyncCmd::AsyncGroup(async_group::Cmd::Issue);
                support::step(ctx, gres, c)?;
                cmds.push((gres, c));
                group = Some(gres);
            }
        }
        issued.extend(targets.iter().copied());
        let op = issue_async(
            ctx,
            WarpMask::lane(l),
            Issue {
                kind,
                class: AsyncClass::Copy,
                proxy: Proxy::Async,
                payload,
                signals,
                after: Vec::new(),
                targets,
                queue: true,
                fill_pattern: Vec::new(),
                tf32_round: false,
                report: args.report,
                lut_b: None,
                strong: None,
                restricted: false,
                preds: None,
                group: group.map(|_| Domain::Bulk),
                tcgen: None,
            },
        );
        if !dead.is_empty() {
            if let Some(m) = ctx.aux.async_meta.get_mut(&op) {
                m.dead = dead;
            }
        }
        if let Some(g) = group {
            ctx.aux.groups.issue(g, op);
        }
    }
    let extra = ProtoExtra { issued, ..Default::default() };
    support::protocol(ctx, active, cmds, extra);
    Ok(Flow::Next)
}

fn check_report(ctx: &ExecCtx<'_>, report: Option<ReportMode>, completion: &BulkCompletion) -> Result<(), ExecError> {
    match (report, completion) {
        (None, _) => Ok(()),
        (Some(ReportMode::Per16Bytes), _) => {
            Err(support::unsupported(ctx, "copy report .per_16bytes without its pattern (lower to Per16BytesPattern, W2-8)"))
        }
        (Some(ReportMode::Per16BytesPattern { bits, .. }), _) if !matches!(bits, 4 | 8 | 16 | 32) => Err(ctx.error(
            ExecErrorKind::Op(crate::semantics::OpErrorKind::Invalid),
            format!("copy report .per_16bytes element width {bits} is not 4, 8, 16 or 32"),
        )),
        (Some(_), BulkCompletion::Group) => Err(ctx.error(
            ExecErrorKind::Op(crate::semantics::OpErrorKind::Invalid),
            "copy report forms require an mbarrier completion",
        )),
        (Some(ReportMode::PerElementFf | ReportMode::Per16BytesPattern { .. }), BulkCompletion::Mbarrier { .. }) => Ok(()),
    }
}

pub fn require_layout_v1(ctx: &ExecCtx<'_>, res: ResourceId) -> Result<(), ExecError> {
    match ctx.sync.get(res) {
        Some(crate::sync::Resource::Mbarrier(s)) if s.live && s.layout_v1 => Ok(()),
        _ => Err(ctx.error(
            ExecErrorKind::Op(crate::semantics::OpErrorKind::Invalid),
            "copy reporting requires an initialized mbarrier with layout::v1",
        )),
    }
}

fn byte_runs(n: u64, mask: Option<u16>) -> Vec<(u64, u64)> {
    let Some(m) = mask else { return if n > 0 { vec![(0, n)] } else { Vec::new() } };
    let mut out: Vec<(u64, u64)> = Vec::new();
    for i in 0..n {
        if (m >> (i % 16)) & 1 == 0 {
            continue;
        }
        match out.last_mut() {
            Some((o, l)) if *o + *l == i => *l += 1,
            _ => out.push((i, 1)),
        }
    }
    out
}

fn read_tmap(
    ctx: &mut ExecCtx<'_>,
    tmap: Operand,
    space: AddrSpace,
    lane: usize,
    acc: &mut Accesses,
) -> Result<(TensorMapDesc, Loc), ExecError> {
    let a = lane_val(ctx, tmap, lane);
    let loc = support::resolve(ctx, space, a, lane, TensorMapDesc::BYTES as u64)?;
    let mut b = [0u8; 128];
    support::mem_read(ctx, loc, lane, &mut b)?;
    if ctx.observing {
        acc.push(loc, lane as u8, 128);
    }
    let d = TensorMapDesc::decode(&b).map_err(|e| support::op_err(ctx, e))?;
    Ok((d, loc))
}

#[inline]
pub fn tma(ctx: &mut ExecCtx<'_>, args: &TmaArgs) -> HResult {
    active_or_next!(ctx);
    check_report(ctx, args.report, &args.completion)?;
    let active = ctx.warp.active;
    let mut cmds = Vec::new();
    let mut issued = Vec::new();
    let mut acc = Accesses::default();
    for l in active.lanes() {
        let (mut desc, tloc) = read_tmap(ctx, args.tmap, args.tmap_space, l, &mut acc)?;
        if ctx.aux.tmap_dirty.contains_key(&(tloc.alloc, tloc.offset)) {
            return Err(support::err(
                ctx,
                ExecErrorKind::Op(crate::semantics::OpErrorKind::Invalid),
                WarpMask::lane(l),
                "tensor map modified by tensormap.replace is used before a fence.proxy.tensormap::generic.release published it (dirty descriptor)",
            ));
        }
        if let Some(&g) = ctx.aux.tmap_published.get(&(tloc.alloc, tloc.offset)) {
            if ctx.aux.tmap_acquired.get(&(ctx.cta.id, tloc.alloc, tloc.offset)) != Some(&g) {
                return Err(support::err(
                    ctx,
                    ExecErrorKind::Op(crate::semantics::OpErrorKind::Invalid),
                    WarpMask::lane(l),
                    "tensormap descriptor: the latest published generation is not acquired within this CTA (missing fence.proxy.tensormap::generic.acquire)",
                ));
            }
        }
        let coords: Vec<i64> = args.coords.iter().map(|&c| lane_int(ctx, c, l)).collect();
        if !args.overrides.is_empty() {
            let ov: Vec<_> = args.overrides.iter().map(|o| (o.field, o.ord, lane_val(ctx, o.value, l))).collect();
            let arena = &ctx.arena;
            let applied = desc.apply_overrides(&ov, &coords, &|va, len| arena.resolve_global(va, len).is_ok());
            applied.map_err(|e| support::op_err(ctx, e))?;
        }
        let offs: Vec<i64> = args.im2col_offsets.iter().map(|&c| lane_int(ctx, c, l)).collect();
        if args.dir == TmaDir::Prefetch {
            crate::semantics::tma_prefetch_check(&desc, args.mode, &coords).map_err(|e| support::op_err(ctx, e))?;
            continue;
        }
        let sa = lane_val(ctx, args.smem, l);
        let sloc = support::resolve(ctx, args.smem_space, sa, l, 1)?;
        let pdir = match args.dir {
            TmaDir::Load | TmaDir::Prefetch => crate::semantics::TmaPlanDir::Load,
            TmaDir::Store | TmaDir::Reduce(_) => crate::semantics::TmaPlanDir::Store,
        };
        let plan = crate::semantics::tma_plan_dir(&desc, pdir, args.mode, &coords, &offs, sloc.offset).map_err(|e| support::op_err(ctx, e))?;
        if args.dir == TmaDir::Prefetch {
            continue;
        }
        let smem_alloc = sloc.alloc;
        let mut bit_frags = Vec::with_capacity(plan.global_bits.len());
        for f in &plan.global_bits {
            let (alloc, off) = ctx.arena.resolve_global(f.global, 1).map_err(|e| support::arena_err(ctx, e, WarpMask::lane(l)))?;
            bit_frags.push(crate::interp::aux::BitFrag {
                global: (alloc, off),
                smem: (smem_alloc, f.smem),
                src_shift: f.source_shift,
                tgt_shift: f.target_shift,
                mask: f.mask,
            });
        }
        let mut global = Vec::with_capacity(plan.global.len());
        let mut window: Option<(crate::arena::AllocId, u64, u64)> = None;
        for s in &plan.global {
            if let Some((alloc, base, end)) = window {
                if s.start >= base && s.start.checked_add(s.len).is_some_and(|e| e <= end) {
                    global.push((alloc, ByteSpan::new(s.start - base, s.len)));
                    continue;
                }
            }
            let (alloc, off) = ctx.arena.resolve_global(s.start, s.len).map_err(|e| {
                let mut error = support::arena_err(ctx, e.clone(), WarpMask::lane(l));
                if let crate::arena::ArenaError::OutOfBounds { alloc, span, size } = e {
                    error.message = format!(
                        "TensorMap payload requires global bytes [{}, {}) of {}, which has {size} bytes",
                        span.start,
                        span.end(),
                        ctx.arena.get(alloc).name,
                    );
                }
                error
            })?;
            let a = ctx.arena.get(alloc);
            if a.space == crate::arena::Space::Global {
                window = Some((alloc, a.base, a.base + a.size));
            }
            global.push((alloc, ByteSpan::new(off, s.len)));
        }
        let ranks: Vec<Option<u32>> = match (args.dir, args.multicast) {
            (TmaDir::Load, Some(m)) => ranks_of(ctx, lane_val(ctx, m, l))?.into_iter().map(Some).collect(),
            _ => vec![None],
        };
        let smem_in = |ctx: &ExecCtx<'_>, r: Option<u32>| -> AllocId {
            match r {
                Some(r) => ctx.cta.cluster_smem.get(r as usize).copied().unwrap_or(smem_alloc),
                None => smem_alloc,
            }
        };
        let (kind, payload) = match args.dir {
            TmaDir::Load => {
                let mut src = Vec::with_capacity(ranks.len() * global.len());
                let mut dst = Vec::with_capacity(ranks.len() * plan.smem.len());
                let mut zf = Vec::with_capacity(ranks.len() * plan.smem_oob_fill.len());
                for &r in &ranks {
                    let a = smem_in(ctx, r);
                    src.extend(global.iter().copied());
                    dst.extend(plan.smem.iter().map(|s| (a, *s)));
                    zf.extend(plan.smem_oob_fill.iter().map(|s| (a, *s)));
                }
                (AsyncKind::Tma, Payload::Copy { src, dst, zero_fill: zf })
            }
            TmaDir::Store => {
                let src = plan.smem.iter().map(|s| (smem_alloc, *s)).collect();
                (AsyncKind::Tma, Payload::Copy { src, dst: global, zero_fill: Vec::new() })
            }
            TmaDir::Reduce(op) => {
                let dtype = desc.elem.ok_or_else(|| ctx.error(ExecErrorKind::Op(crate::semantics::OpErrorKind::Invalid), "tensor map without element type"))?;
                crate::semantics::tma_reduce_valid(op, dtype).map_err(|e| support::op_err(ctx, e))?;
                let src = plan.smem.iter().map(|s| (smem_alloc, *s)).collect();
                (AsyncKind::TmaReduce, Payload::Reduce { op, dtype, src, dst: global })
            }
            TmaDir::Prefetch => unreachable!(),
        };
        let mut signals = Vec::new();
        let mut targets = Vec::new();
        let mut group = None;
        match args.completion {
            BulkCompletion::Mbarrier { mbar, space } => {
                // `.cta_group::2`: the mbarrier operand is a shared::cluster
                // address whose CTA-id bit 0 picks the CTA of each
                // destination's pair that is signalled (kernels mask bit 24
                // to signal the leader CTA).
                let a = lane_val(ctx, mbar, l);
                let pair = args.cta_group == 2;
                let res = mbar_res(ctx, if pair { AddrSpace::SharedCluster } else { space }, a, l)?;
                if args.report.is_some() {
                    require_layout_v1(ctx, res)?;
                }
                let mbar_rank = crate::arena::addr::decode_shared(a as u32).0;
                let own = ctx.cta.rank_in_cluster;
                let list: Vec<ResourceId> = ranks
                    .iter()
                    .map(|r| match (r, pair) {
                        (Some(r), true) => mbar_in_rank(ctx, res, (*r & !1) | (mbar_rank & 1)).unwrap_or(res),
                        (None, true) => mbar_in_rank(ctx, res, (own & !1) | (mbar_rank & 1)).unwrap_or(res),
                        (Some(r), false) => mbar_in_rank(ctx, res, *r).unwrap_or(res),
                        (None, false) => res,
                    })
                    .collect();
                bind_mbar_tx(ctx, &list, plan.bytes, &mut signals, &mut targets, &mut cmds)?;
            }
            BulkCompletion::Group => {
                let gres = group_res(ctx, l, Domain::Bulk);
                let c = SyncCmd::AsyncGroup(async_group::Cmd::Issue);
                support::step(ctx, gres, c)?;
                cmds.push((gres, c));
                group = Some(gres);
            }
        }
        issued.extend(targets.iter().copied());
        let (fill_pattern, tf32_round) =
            if args.dir == TmaDir::Load { (plan.fill_pattern.clone(), plan.tf32_round) } else { (Vec::new(), false) };
        // A sub-byte tensor copy moves bit fragments, not the payload's byte spans: its bytes, for the observer.
        let observed = {
            let load = args.dir == TmaDir::Load;
            let spans = |bytes: &mut Vec<(AllocId, u64)>| {
                bytes.sort_unstable();
                bytes.dedup();
                let mut out: Vec<(AllocId, ByteSpan)> = Vec::new();
                for &(alloc, at) in bytes.iter() {
                    match out.last_mut() {
                        Some((a, span)) if *a == alloc && span.end() == at => *span = ByteSpan::new(span.start, span.len + 1),
                        _ => out.push((alloc, ByteSpan::new(at, 1))),
                    }
                }
                out
            };
            let mut global_bytes = bit_frags.iter().map(|f| f.global).collect::<Vec<_>>();
            let mut smem_bytes = bit_frags.iter().map(|f| f.smem).collect::<Vec<_>>();
            let (reads, writes) = if load { (spans(&mut global_bytes), spans(&mut smem_bytes)) } else { (spans(&mut smem_bytes), spans(&mut global_bytes)) };
            let reduce = matches!(args.dir, TmaDir::Reduce(_));
            reads
                .into_iter()
                .map(|(alloc, span)| IssueAccess { lane: l as u8, write: false, reduce: false, alloc, span })
                .chain(writes.into_iter().map(|(alloc, span)| IssueAccess { lane: l as u8, write: true, reduce, alloc, span }))
                .collect::<Vec<_>>()
        };
        let op = issue_async_with(
            ctx,
            WarpMask::lane(l),
            Issue {
                kind,
                class: AsyncClass::Copy,
                proxy: Proxy::Async,
                payload,
                signals,
                after: Vec::new(),
                targets,
                queue: true,
                fill_pattern,
                tf32_round,
                report: args.report,
                lut_b: None,
                strong: None,
                restricted: false,
                preds: None,
                group: group.map(|_| Domain::Bulk),
                tcgen: None,
            },
            observed,
        );
        if !bit_frags.is_empty() {
            if let Some(m) = ctx.aux.async_meta.get_mut(&op) {
                m.bit_frags = bit_frags;
            }
        }
        if let Some(g) = group {
            ctx.aux.groups.issue(g, op);
        }
    }
    // The tensor-map operand: `[dst], [tmap, coords]` for loads/prefetch
    // (operand 1), `[tmap, coords], [src]` for stores/reductions (0).
    let mut sp = support::spec(ctx, AccessKind::Read, Sem::Weak, Scope::Cta, Proxy::TensorMap);
    sp.operand = if matches!(args.dir, TmaDir::Load | TmaDir::Prefetch) { 1 } else { 0 };
    support::emit(ctx, sp, &mut acc);
    if !cmds.is_empty() {
        let extra = ProtoExtra { issued, ..Default::default() };
        support::protocol(ctx, active, cmds, extra);
    }
    Ok(Flow::Next)
}

#[inline]
pub fn st_async(ctx: &mut ExecCtx<'_>, args: StAsyncArgs) -> HResult {
    active_or_next!(ctx);
    let active = ctx.warp.active;
    let n = args.ty.mem_bytes() as u64;
    let mut cmds = Vec::new();
    let mut all_targets = Vec::new();
    for l in active.lanes() {
        // `.shared::cluster` (32-bit window address) or, in the
        // `.release.<scope>.global` form, global memory (a 64-bit address):
        // never resolve a global address as shared.
        let a = lane_val(ctx, args.addr, l);
        let space = if a >> 32 != 0 { AddrSpace::Generic } else { AddrSpace::SharedCluster };
        let loc = support::resolve(ctx, space, a, l, n)?;
        super::mem::check_align(ctx, loc, n, l)?;
        let mut b = [0u8; 32];
        lane_bytes(ctx, args.value, args.ty, l, &mut b);
        let dst = vec![(loc.alloc, loc.span(n))];
        let bytes = b[..n as usize].to_vec();
        let mut signals = Vec::new();
        let mut targets = Vec::new();
        if let Some(mbar) = args.mbar {
            let res = mbar_res(ctx, AddrSpace::SharedCluster, lane_val(ctx, mbar, l), l)?;
            bind_mbar_tx(ctx, &[res], n, &mut signals, &mut targets, &mut cmds)?;
        }
        let payload = match args.red {
            Some(op) => Payload::ReduceData { op, dtype: args.ty.elem, dst, bytes },
            None => Payload::Data { dst, bytes },
        };
        all_targets.extend(targets.iter().copied());
        issue_async(
            ctx,
            WarpMask::lane(l),
            Issue {
                kind: AsyncKind::StAsync,
                class: AsyncClass::Copy,
                // Performed in the generic proxy (PTX §9.7.10.12).
                proxy: Proxy::Generic,
                payload,
                signals,
                after: Vec::new(),
                targets,
                queue: true,
                fill_pattern: Vec::new(),
                tf32_round: false,
                report: None,
                lut_b: None,
                strong: Some(args.scope),
                restricted: false,
                preds: None,
                group: None,
                tcgen: None,
            },
        );
    }
    let extra = ProtoExtra { issued: all_targets, ..Default::default() };
    support::protocol(ctx, active, cmds, extra);
    Ok(Flow::Next)
}

#[inline]
pub fn tensormap_replace(ctx: &mut ExecCtx<'_>, tmap: Operand, space: AddrSpace, field: TmapField, ord: Option<u8>, value: Operand) -> HResult {
    active_or_next!(ctx);
    let mut racc = Accesses::default();
    let mut wacc = Accesses::default();
    for l in ctx.warp.active.lanes() {
        let (mut d, loc) = read_tmap(ctx, tmap, space, l, &mut racc)?;
        let v = lane_val(ctx, value, l);
        // The rank field holds rank - 1 (ranks 1..=5); any other value is a
        // kernel error, not an unmodelled form.
        if field == TmapField::Rank && v > 4 {
            return Err(support::err(
                ctx,
                ExecErrorKind::Op(crate::semantics::OpErrorKind::Invalid),
                WarpMask::lane(l),
                format!("tensormap.replace rank field {v} (rank - 1) is outside 0..4"),
            ));
        }
        d.replace(field, ord, v).map_err(|e| support::op_err(ctx, e))?;
        ctx.aux.tmap_dirty.insert((loc.alloc, loc.offset), ctx.warp.id);
        let b = d.try_encode().map_err(|e| support::op_err(ctx, e))?;
        support::mem_write(ctx, loc, l, &b)?;
        if ctx.observing {
            wacc.push(loc, l as u8, 128);
        }
    }
    let sp = support::spec(ctx, AccessKind::Read, Sem::Weak, Scope::Cta, Proxy::Generic);
    support::emit(ctx, sp, &mut racc);
    let sp = support::spec(ctx, AccessKind::Write, Sem::Weak, Scope::Cta, Proxy::Generic);
    support::emit(ctx, sp, &mut wacc);
    Ok(Flow::Next)
}

#[inline]
pub fn tensormap_cp_fence(ctx: &mut ExecCtx<'_>, dst: Operand, src: Operand, size: u32, scope: Scope) -> HResult {
    active_or_next!(ctx);
    if ctx.warp.active != ctx.warp.live {
        let m = ctx.warp.active;
        return Err(support::err(
            ctx,
            ExecErrorKind::WarpCollectiveDivergence,
            m,
            format!("tensormap.cp_fenceproxy requires all 32 lanes, got mask {:#010x}", m.bits()),
        ));
    }
    let n = size as u64;
    let mut racc = Accesses::default();
    let mut wacc = Accesses::default();
    let l = ctx.warp.active.first().unwrap_or(0);
    let (sa, da) = (lane_val(ctx, src, l), lane_val(ctx, dst, l));
    if let Some(o) = ctx.warp.active.lanes().find(|&o| lane_val(ctx, src, o) != sa || lane_val(ctx, dst, o) != da) {
        return Err(support::err(
            ctx,
            ExecErrorKind::WarpCollectiveDivergence,
            WarpMask::lane(o),
            "tensormap.cp_fenceproxy operands differ across the warp (warp-collective)",
        ));
    }
    let sspace = if sa >> 32 == 0 { AddrSpace::Shared } else { AddrSpace::Generic };
    let sl = support::resolve(ctx, sspace, sa, l, n)?;
    let dl = support::resolve(ctx, AddrSpace::Generic, da, l, n)?;
    let mut b = vec![0u8; n as usize];
    support::mem_read(ctx, sl, l, &mut b)?;
    support::mem_write(ctx, dl, l, &b)?;
    // `tensormap.cp_fenceproxy` publishes the copy (release).
    ctx.aux.tmap_dirty.remove(&(dl.alloc, dl.offset));
    *ctx.aux.tmap_published.entry((dl.alloc, dl.offset)).or_default() += 1;
    if ctx.observing {
        racc.push(sl, crate::observe::ALL_LANES, n);
        wacc.push(dl, crate::observe::ALL_LANES, n);
    }
    // `tensormap.cp_fenceproxy [dst], [src]`: dst = operand 0, src = 1.
    let mut sp = support::spec(ctx, AccessKind::Read, Sem::Weak, scope, Proxy::Generic);
    sp.operand = 1;
    support::emit(ctx, sp, &mut racc);
    let sp = support::spec(ctx, AccessKind::Write, Sem::Weak, scope, Proxy::Generic);
    support::emit(ctx, sp, &mut wacc);
    let lanes = ctx.warp.active;
    support::sync_event(ctx, lanes, SyncKind::Fence(FenceEvent::TensormapRelease { scope }));
    Ok(Flow::Next)
}
