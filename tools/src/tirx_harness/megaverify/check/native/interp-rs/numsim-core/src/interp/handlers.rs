//! Handlers express control transfer only through the returned `Flow` and
//! operate on `ctx.warp.active` lanes only.

/// Non-control handlers do nothing for an empty active mask (code skipped
/// by divergence, or after `Break`/`Continue`/`Exit` until the frame that
/// restores lanes).
macro_rules! active_or_next {
    ($ctx:expr) => {
        if $ctx.warp.active.is_empty() {
            return Ok($crate::interp::Flow::Next);
        }
    };
}

mod alu;
mod async_copy;
pub(super) mod control;
mod marker;
mod numerics;
pub(crate) mod mem;
mod sync;
mod tcgen;
mod warp;

use super::{ExecCtx, ExecError, Flow};
use crate::program::Instr;

pub type HResult = Result<Flow, ExecError>;

pub use control::{settle_parked, Parked};

#[inline(always)]
pub fn dispatch(ctx: &mut ExecCtx<'_>, ins: &Instr) -> HResult {
    match ins {
        Instr::Nop => control::nop(ctx),
        Instr::If { cond, else_pc, end_pc, elect } => control::if_(ctx, *cond, *else_pc, *end_pc, *elect),
        Instr::Else { end_pc } => control::else_(ctx, *end_pc),
        Instr::EndIf => control::end_if(ctx),
        Instr::LoopBegin { end_pc } => control::loop_begin(ctx, *end_pc),
        Instr::LoopIf { cond, end_pc } => control::loop_if(ctx, *cond, *end_pc),
        Instr::LoopEnd { head_pc } => control::loop_end(ctx, *head_pc),
        Instr::Break => control::break_(ctx),
        Instr::Continue => control::continue_(ctx),
        Instr::Exit => control::exit(ctx),
        Instr::Assert { cond, msg } => control::assert(ctx, *cond, *msg),
        Instr::Unsupported { reason } => control::unsupported(ctx, *reason),
        Instr::Mov { dst, src } => alu::mov(ctx, *dst, *src),
        Instr::ReadSpecial { dst, sreg } => alu::read_special(ctx, *dst, *sreg),
        Instr::ReadParam { dst, slot } => alu::read_param(ctx, *dst, *slot),
        Instr::Unary { op, ty, dst, a } => alu::unary(ctx, *op, *ty, *dst, *a),
        Instr::Binary { op, ty, dst, a, b } => alu::binary(ctx, *op, *ty, *dst, *a, *b),
        Instr::Ternary { op, ty, dst, a, b, c } => alu::ternary(ctx, *op, *ty, *dst, *a, *b, *c),
        Instr::Compare { op, ty, dst, a, b } => alu::compare(ctx, *op, *ty, *dst, *a, *b),
        Instr::Select { ty, dst, cond, a, b } => alu::select(ctx, *ty, *dst, *cond, *a, *b),
        Instr::Cast { from, to, dst, src, rnd, sat } => alu::cast(ctx, *from, *to, *dst, *src, *rnd, *sat),
        Instr::Ptx { op, dsts, srcs, pred, keep_dst } => alu::ptx(ctx, *op, dsts, srcs, *pred, *keep_dst),
        Instr::LoadRegIndexed { dst, base, len, idx } => alu::load_reg_indexed(ctx, *dst, *base, *len, *idx),
        Instr::StoreRegIndexed { base, len, idx, value } => alu::store_reg_indexed(ctx, *base, *len, *idx, *value),
        Instr::Shfl { mode, ty, dst, dst_pred, src, lane, clamp, membermask } => warp::shfl(ctx, *mode, *ty, *dst, *dst_pred, *src, *lane, *clamp, *membermask),
        Instr::Vote { mode, dst, pred, membermask } => warp::vote(ctx, *mode, *dst, *pred, *membermask),
        Instr::Redux { op, ty, dst, src, membermask } => warp::redux(ctx, *op, *ty, *dst, *src, *membermask),
        Instr::Elect { dst_pred, dst_lane, membermask } => warp::elect(ctx, *dst_pred, *dst_lane, *membermask),
        Instr::WarpSync { membermask } => warp::warp_sync(ctx, *membermask),
        Instr::LdMatrix { dsts, addr, space, shape, num, trans, fmt } => warp::ldmatrix(ctx, dsts, *addr, *space, *shape, *num, *trans, *fmt),
        Instr::StMatrix { srcs, addr, space, shape, num, trans } => warp::stmatrix(ctx, srcs, *addr, *space, *shape, *num, *trans),
        Instr::Load { ty, dst, buf, offset, sem, scope, mods } => mem::load(ctx, *ty, *dst, *buf, *offset, *sem, *scope, *mods),
        Instr::Store { ty, buf, offset, value, sem, scope, mods } => mem::store(ctx, *ty, *buf, *offset, *value, *sem, *scope, *mods),
        Instr::LoadAddr { ty, dst, addr, space, sem, scope, mods } => mem::load_addr(ctx, *ty, *dst, *addr, *space, *sem, *scope, *mods),
        Instr::StoreAddr { ty, addr, space, value, sem, scope, mods } => mem::store_addr(ctx, *ty, *addr, *space, *value, *sem, *scope, *mods),
        Instr::AddrOf { dst, buf, offset } => mem::addr_of(ctx, *dst, *buf, *offset),
        Instr::Atom { op, ty, dst, addr, space, value, cmp, sem, scope, ftz } => mem::atom(ctx, *op, *ty, *dst, *addr, *space, *value, *cmp, *sem, *scope, *ftz),
        Instr::StBulk { addr, space, size } => mem::st_bulk(ctx, *addr, *space, *size),
        Instr::Discard { addr, space, size } => mem::discard(ctx, *addr, *space, *size),
        Instr::Cvta { dst, src, space, to_generic } => mem::cvta(ctx, *dst, *src, *space, *to_generic),
        Instr::Isspacep { dst, src, space } => mem::isspacep(ctx, *dst, *src, *space),
        Instr::Mapa { dst, src, rank, space } => mem::mapa(ctx, *dst, *src, *rank, *space),
        Instr::GetCtaRank { dst, src, space } => mem::getctarank(ctx, *dst, *src, *space),
        Instr::CpAsync { dst, src, cp_size, src_size, ignore_src, mods } => async_copy::cp_async(ctx, *dst, *src, *cp_size, *src_size, *ignore_src, *mods),
        Instr::AsyncCommit { domain } => async_copy::async_commit(ctx, *domain),
        Instr::AsyncWait { domain, n, read } => async_copy::async_wait(ctx, *domain, *n, *read),
        Instr::CpAsyncMbarArrive { mbar, space, noinc } => async_copy::cp_async_mbar_arrive(ctx, *mbar, *space, *noinc),
        Instr::BulkCopy(args) => async_copy::bulk_copy(ctx, *args),
        Instr::Tma(args) => async_copy::tma(ctx, args),
        Instr::StAsync(args) => async_copy::st_async(ctx, *args),
        Instr::TensorMapReplace { tmap, space, field, ord, value } => async_copy::tensormap_replace(ctx, *tmap, *space, *field, *ord, *value),
        Instr::TensorMapCopyFence { dst, src, size, scope } => async_copy::tensormap_cp_fence(ctx, *dst, *src, *size, *scope),
        Instr::Barrier { kind, id, count, aligned } => sync::barrier(ctx, *kind, *id, *count, *aligned),
        Instr::ClusterArrive { sem, aligned } => sync::cluster_arrive(ctx, *sem, *aligned),
        Instr::ClusterWait { acquire, aligned } => sync::cluster_wait(ctx, *acquire, *aligned),
        Instr::GridSync => sync::grid_sync(ctx),
        Instr::MbarInit { mbar, space, count, layout_v1 } => sync::mbar_init(ctx, *mbar, *space, *count, *layout_v1),
        Instr::MbarInval { mbar, space } => sync::mbar_inval(ctx, *mbar, *space),
        Instr::MbarArrive(args) => sync::mbar_arrive(ctx, *args),
        Instr::MbarTx { op, mbar, space, bytes, multicast, scope } => sync::mbar_tx(ctx, *op, *mbar, *space, *bytes, *multicast, *scope),
        Instr::MbarTestWait { kind, mbar, space, phase, sem, scope, dst, report, report_value } => sync::mbar_test_wait(ctx, *kind, *mbar, *space, *phase, *sem, *scope, *dst, *report, *report_value),
        Instr::MbarWait { mbar, space, phase, sem, scope } => sync::mbar_wait(ctx, *mbar, *space, *phase, *sem, *scope),
        Instr::MbarQuery { dst, op } => sync::mbar_query(ctx, *dst, *op),
        Instr::Fence { kind, sem, scope } => sync::fence(ctx, *kind, *sem, *scope),
        Instr::SetMaxNReg { inc, count } => sync::setmaxnreg(ctx, *inc, *count),
        Instr::WaitUntil { dst, addr, ty, space, sem, scope, pred, captures, comparison } => sync::wait_until(ctx, *dst, *addr, *ty, *space, *sem, *scope, *pred, captures, *comparison),
        Instr::GridDepControl { launch_dependents } => sync::griddepcontrol(ctx, *launch_dependents),
        Instr::ClcTryCancel { resp, mbar, multicast } => sync::clc_try_cancel(ctx, *resp, *mbar, *multicast),
        Instr::TcgenAlloc { dst, ncols, cta_group, exclusive } => tcgen::tcgen_alloc(ctx, *dst, *ncols, *cta_group, *exclusive),
        Instr::TcgenDealloc { taddr, ncols, cta_group, exclusive } => tcgen::tcgen_dealloc(ctx, *taddr, *ncols, *cta_group, *exclusive),
        Instr::TcgenRelinquish { cta_group } => tcgen::tcgen_relinquish(ctx, *cta_group),
        Instr::TcgenCommit { mbar, space, cta_group, multicast, sync_restrict, multicast_width } => tcgen::tcgen_commit(ctx, *mbar, *space, *cta_group, *multicast, *sync_restrict, *multicast_width),
        Instr::TcgenLd(args) => tcgen::tcgen_ld(ctx, args),
        Instr::TcgenSt(args) => tcgen::tcgen_st(ctx, args),
        Instr::TcgenWait { st } => tcgen::tcgen_wait(ctx, *st),
        Instr::TcgenCp(args) => tcgen::tcgen_cp(ctx, *args),
        Instr::TcgenMma(args) => tcgen::tcgen_mma(ctx, args),
        Instr::MarkerBegin { marker, values } => marker::marker_begin(ctx, *marker, values),
        Instr::MarkerPermission(args) => marker::marker_permission(ctx, args),
        Instr::MarkerEnd => marker::marker_end(ctx),
        Instr::Tile(args) => tcgen::tile(ctx, args),
    }
}

