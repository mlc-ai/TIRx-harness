use crate::arena::BitSet;
use crate::dtype::{Dtype, Ty};
use crate::program::*;
use crate::sched::{ArgValue, CompletionPolicy, Inputs, RunConfig};
use crate::sync::async_group::Domain;
use crate::testutil::ProgramBuilder;
use crate::Module;

pub struct Scenario {
    pub name: &'static str,
    pub module: Module,
    pub inputs: Inputs,
    pub config: RunConfig,
}

pub fn f32_buf(v: impl IntoIterator<Item = f32>) -> ArgValue {
    ArgValue::Buffer { bytes: v.into_iter().flat_map(|x| x.to_le_bytes()).collect(), valid: None }
}

pub fn u32_buf(v: impl IntoIterator<Item = u32>) -> ArgValue {
    ArgValue::Buffer { bytes: v.into_iter().flat_map(|x| x.to_le_bytes()).collect(), valid: None }
}

pub fn uninit_buf(n: usize) -> ArgValue {
    ArgValue::Buffer { bytes: vec![0; n * 4], valid: Some(BitSet::new(n as u64 * 4, false)) }
}

pub fn inputs(args: Vec<(&str, ArgValue)>) -> Inputs {
    Inputs { args: args.into_iter().map(|(k, v)| (k.to_string(), v)).collect(), ..Default::default() }
}

fn scenario(name: &'static str, module: Module, inputs: Inputs) -> Scenario {
    Scenario { name, module, inputs, config: RunConfig::default() }
}

fn mark_elect(p: &mut Program, cond: Reg) {
    for ins in &mut p.code {
        if let Instr::If { cond: Operand::Reg(c), elect, .. } = ins {
            if *c == cond {
                *elect = true;
            }
        }
    }
}

fn bit_clear(b: &mut ProgramBuilder, dst: Reg, v: Reg, mask: u32) {
    let t = b.reg(Ty::U32);
    let m = b.k_u32(mask);
    b.binary(BinOp::And, Ty::U32, t, v, m);
    let z = b.k_u32(0);
    b.compare(CmpOp::Eq, Ty::U32, dst, t, z);
}

/// Less than the 1024-element buffers, so the `i < n` guard is exercised.
pub const VADD_N: u32 = 1000;

pub fn vector_add_program() -> Program {
    let mut b = ProgramBuilder::new("vadd", 128);
    b.grid(8, 1, 1);
    let a = b.global("a", Dtype::F32);
    let bb = b.global("b", Dtype::F32);
    let c = b.global("c", Dtype::F32);
    let bx = b.reg(Ty::S32);
    let tx = b.reg(Ty::S32);
    let m = b.reg(Ty::S32);
    let s = b.reg(Ty::S32);
    let i = b.reg(Ty::S32);
    let p = b.reg(Ty::PRED);
    let va = b.reg(Ty::F32);
    let vb = b.reg(Ty::F32);
    let vc = b.reg(Ty::F32);
    b.read_special(bx, SpecialReg::CtaLinear);
    b.read_special(tx, SpecialReg::ThreadInCta);
    let k128 = b.k_i32(128);
    b.binary(BinOp::Mul, Ty::S32, m, bx, k128);
    b.binary(BinOp::Add, Ty::S32, s, m, tx);
    b.mov(i, s);
    let kn = b.k_i32(VADD_N as i32);
    b.compare(CmpOp::Lt, Ty::S32, p, i, kn);
    b.if_(p);
    b.site("ir.TensorLoad", 10);
    b.ld_f32(va, a, i);
    b.ld_f32(vb, bb, i);
    b.no_site();
    b.add_f32(vc, va, vb);
    b.site("tirx.BufferStore", 10);
    b.st_f32(c, i, vc);
    b.end_if();
    b.no_site();
    b.exit();
    b.build()
}

pub fn vector_add_inputs() -> Inputs {
    inputs(vec![
        ("a", f32_buf((0..1024).map(|v| v as f32 * 0.5))),
        ("b", f32_buf((0..1024).map(|_| 2.0))),
        ("c", f32_buf((0..1024).map(|_| -1.0))),
    ])
}

pub fn vector_add() -> Scenario {
    scenario("vector_add", Module::new(vec![vector_add_program()]), vector_add_inputs())
}

pub fn divergent_if_else() -> Scenario {
    let mut b = ProgramBuilder::new("divergent", 64);
    let out = b.global("out", Dtype::U32);
    let tid = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let q = b.reg(Ty::PRED);
    let r = b.reg(Ty::U32);
    b.thread_rank(tid);
    bit_clear(&mut b, p, tid, 1);
    b.if_(p);
    let k2 = b.k_u32(2);
    b.mul(Ty::U32, r, tid, k2);
    let k16 = b.k_u32(16);
    b.compare(CmpOp::Lt, Ty::U32, q, tid, k16);
    b.if_(q);
    let k1000 = b.k_u32(1000);
    b.add_u32(r, r, k1000);
    b.end_if();
    b.else_();
    let k100 = b.k_u32(100);
    b.add_u32(r, tid, k100);
    b.end_if();
    let k1 = b.k_u32(1);
    b.add_u32(r, r, k1);
    b.st_u32(out, tid, r);
    b.exit();
    scenario("divergent_if_else", b.build_module(), inputs(vec![("out", u32_buf([0; 64]))]))
}

pub fn divergent_expected(tid: u32) -> u32 {
    let r = if tid.is_multiple_of(2) { tid * 2 + if tid < 16 { 1000 } else { 0 } } else { tid + 100 };
    r + 1
}

pub fn nested_loops() -> Scenario {
    let mut b = ProgramBuilder::new("nested_loops", 32);
    let out = b.global("out", Dtype::U32);
    let lane = b.reg(Ty::U32);
    let acc = b.reg(Ty::U32);
    let i = b.reg(Ty::U32);
    let j0 = b.reg(Ty::U32);
    let j = b.reg(Ty::U32);
    let jj = b.reg(Ty::U32);
    let m5 = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k5 = b.k_u32(5);
    let k8 = b.k_u32(8);
    let k40 = b.k_u32(40);
    b.mov(acc, k0);
    b.mov(i, k0);
    b.binary(BinOp::Mod, Ty::U32, m5, lane, k5);
    b.site("outer_loop", 1);
    b.loop_begin();
    b.no_site();
    b.compare(CmpOp::Lt, Ty::U32, p, i, k8);
    b.loop_if(p);
    b.mov(j0, i);
    b.add_u32(i, i, k1);
    b.compare(CmpOp::Eq, Ty::U32, p, j0, m5);
    b.if_(p);
    b.continue_();
    b.end_if();
    b.mov(j, k0);
    b.site("inner_loop", 2);
    b.loop_begin();
    b.no_site();
    b.compare(CmpOp::Lt, Ty::U32, p, j, k8);
    b.loop_if(p);
    b.mov(jj, j);
    b.add_u32(j, j, k1);
    b.compare(CmpOp::Gt, Ty::U32, p, jj, j0);
    b.if_(p);
    b.break_();
    b.end_if();
    b.add_u32(acc, acc, jj);
    b.loop_end();
    b.compare(CmpOp::Gt, Ty::U32, p, acc, k40);
    b.if_(p);
    b.break_();
    b.end_if();
    b.loop_end();
    b.st_u32(out, lane, acc);
    b.exit();
    scenario("nested_loops", b.build_module(), inputs(vec![("out", u32_buf([0; 32]))]))
}

pub fn nested_loops_expected(lane: u32) -> u32 {
    let mut acc = 0u32;
    let mut i = 0u32;
    while i < 8 {
        let j0 = i;
        i += 1;
        if j0 == lane % 5 {
            continue;
        }
        let mut j = 0;
        while j < 8 {
            let jj = j;
            j += 1;
            if jj > j0 {
                break;
            }
            acc += jj;
        }
        if acc > 40 {
            break;
        }
    }
    acc
}

pub fn mbarrier_producer_consumer() -> Scenario {
    let mut b = ProgramBuilder::new("mbar_pc", 64);
    let input = b.global("in", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let bar = b.shared("bar", Dtype::U64, 1);
    let data = b.shared("data", Dtype::U32, 32);
    let tid = b.reg(Ty::U32);
    let w = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let e = b.reg(Ty::PRED);
    let barr = b.reg(Ty::U32);
    let daddr = b.reg(Ty::U32);
    let gaddr = b.reg(Ty::U64);
    let v = b.reg(Ty::U32);
    b.thread_rank(tid);
    b.warp_id(w);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    b.smem_addr(barr, bar, k0);
    b.smem_addr(daddr, data, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, tid, k0);
    b.site("mbar_init", 1);
    b.if_(p);
    b.mbar_init(barr, 1);
    b.end_if();
    b.fence(FenceKind::MbarrierInit, Sem::Release, Scope::Cluster);
    b.bar_sync(0);
    b.compare(CmpOp::Eq, Ty::U32, p, w, k0);
    b.if_(p);
    let full = b.k_u32(u32::MAX);
    b.push(Instr::Elect { dst_pred: e, dst_lane: None, membermask: full });
    b.if_(e);
    b.site("arrive_expect_tx", 2);
    let k128 = b.k_u32(128);
    b.push(Instr::MbarArrive(MbarArriveArgs {
        mbar: barr.into(),
        space: AddrSpace::Shared,
        count: None,
        expect_tx: Some(k128),
        drop: false,
        no_complete: false,
        sem: Sem::Release,
        scope: Scope::Cta,
        multicast: None,
        state: None,
    }));
    b.site("bulk_copy", 3);
    b.addr_of(gaddr, input, k0);
    b.push(Instr::BulkCopy(BulkCopyArgs {
        dst: daddr.into(),
        dst_space: AddrSpace::SharedCluster,
        src: gaddr.into(),
        src_space: AddrSpace::Global,
        size: k128,
        completion: BulkCompletion::Mbarrier { mbar: barr.into(), space: AddrSpace::Shared },
        multicast: None,
        reduce: None,
        byte_mask: None,
        ignore_oob: None,
        report: None,
        mods: MemMods::default(),
    }));
    b.end_if();
    b.else_();
    b.site("consumer_wait", 4);
    b.mbar_wait_parity(barr, k0);
    b.site("consumer_copy", 5);
    b.ld_u32(v, data, lane);
    b.st_u32(out, lane, v);
    b.end_if();
    b.exit();
    let mut prog = b.build();
    mark_elect(&mut prog, e);
    scenario(
        "mbarrier_producer_consumer",
        Module::new(vec![prog]),
        inputs(vec![("in", u32_buf((0..32).map(|x| x * 7 + 3))), ("out", u32_buf([0; 32]))]),
    )
}

pub fn named_barrier() -> Scenario {
    let mut b = ProgramBuilder::new("named_barrier", 128);
    let out = b.global("out", Dtype::U32);
    let cnt = b.global("cnt", Dtype::U32);
    let s = b.shared("s", Dtype::U32, 64);
    let tid = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let v = b.reg(Ty::U32);
    let t2 = b.reg(Ty::U32);
    let r = b.reg(Ty::U32);
    b.thread_rank(tid);
    let k64 = b.k_u32(64);
    let k3 = b.k_u32(3);
    let k1 = b.k_u32(1);
    let k128 = b.k_u32(128);
    b.compare(CmpOp::Lt, Ty::U32, p, tid, k64);
    b.if_(p);
    b.mul(Ty::U32, v, tid, k3);
    b.st_u32(s, tid, v);
    b.site("bar_arrive", 1);
    b.push(Instr::Barrier { kind: BarKind::Arrive, id: k1, count: Some(k128), aligned: true });
    b.else_();
    b.site("bar_sync", 2);
    b.push(Instr::Barrier { kind: BarKind::Sync, id: k1, count: Some(k128), aligned: true });
    b.no_site();
    b.binary(BinOp::Sub, Ty::U32, t2, tid, k64);
    b.ld_u32(v, s, t2);
    b.st_u32(out, t2, v);
    b.end_if();
    let k50 = b.k_u32(50);
    b.compare(CmpOp::Lt, Ty::U32, p, tid, k50);
    let k2 = b.k_u32(2);
    b.site("bar_red", 3);
    b.push(Instr::Barrier { kind: BarKind::Red { op: BarRedOp::Popc, pred: p.into(), dst: r }, id: k2, count: None, aligned: true });
    b.st_u32(cnt, tid, r);
    b.exit();
    scenario("named_barrier", b.build_module(), inputs(vec![("out", u32_buf([0; 64])), ("cnt", u32_buf([0; 128]))]))
}

pub fn elect_region() -> Scenario {
    let mut b = ProgramBuilder::new("elect_region", 128);
    let counter = b.global("counter", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let tid = b.reg(Ty::U32);
    let e = b.reg(Ty::PRED);
    let leader = b.reg(Ty::U32);
    let a = b.reg(Ty::U64);
    b.thread_rank(tid);
    let full = b.k_u32(u32::MAX);
    b.push(Instr::Elect { dst_pred: e, dst_lane: Some(leader), membermask: full });
    b.if_(e);
    let k0 = b.k_u32(0);
    b.addr_of(a, counter, k0);
    let k1 = b.k_u32(1);
    b.site("red_add", 1);
    b.red_add(Ty::U32, a, k1);
    b.end_if();
    b.st_u32(out, tid, leader);
    b.exit();
    let mut prog = b.build();
    mark_elect(&mut prog, e);
    scenario("elect_region", Module::new(vec![prog]), inputs(vec![("counter", u32_buf([0])), ("out", u32_buf([7; 128]))]))
}

pub fn loop_budget() -> Scenario {
    let mut b = ProgramBuilder::new("loop_budget", 32);
    let t = b.konst(Ty::PRED, 1);
    b.site("spin", 7);
    b.loop_begin();
    b.no_site();
    b.loop_if(t);
    b.loop_end();
    b.exit();
    let mut s = scenario("loop_budget", b.build_module(), Inputs::default());
    s.config.loop_budget = 1000;
    s
}

pub fn deadlock_wait() -> Scenario {
    let mut b = ProgramBuilder::new("deadlock_wait", 32);
    let bar = b.shared("bar", Dtype::U64, 1);
    let barr = b.reg(Ty::U32);
    let k0 = b.k_u32(0);
    b.smem_addr(barr, bar, k0);
    b.mbar_init(barr, 1);
    b.site("wait", 1);
    b.mbar_wait_parity(barr, k0);
    b.exit();
    scenario("deadlock_wait", b.build_module(), Inputs::default())
}

pub fn deadlock_spin() -> Scenario {
    let mut b = ProgramBuilder::new("deadlock_spin", 32);
    let bar = b.shared("bar", Dtype::U64, 1);
    let barr = b.reg(Ty::U32);
    let done = b.reg(Ty::PRED);
    let notdone = b.reg(Ty::PRED);
    let k0 = b.k_u32(0);
    b.smem_addr(barr, bar, k0);
    b.mbar_init(barr, 1);
    let f = b.konst(Ty::PRED, 0);
    b.mov(done, f);
    b.site("spin", 1);
    b.loop_begin();
    b.no_site();
    b.push(Instr::Unary { op: UnOp::Not, ty: Ty::PRED, dst: notdone, a: done.into() });
    b.loop_if(notdone);
    b.site("try_wait", 2);
    b.push(Instr::MbarTestWait {
        kind: WaitKind::Try,
        mbar: barr.into(),
        space: AddrSpace::Shared,
        phase: PhaseArg::Parity(k0),
        sem: Sem::Acquire,
        scope: Scope::Cta,
        dst: Some(done),
        report: None,
        report_value: None,
    });
    b.loop_end();
    b.exit();
    let mut s = scenario("deadlock_spin", b.build_module(), Inputs::default());
    s.config.loop_budget = 1 << 40;
    s
}

/// Two warps spin on an mbarrier nobody arrives on, warp 1 a few instructions behind warp 0: with a quantum shorter
/// than the loop, the warps park in different rounds.
pub fn deadlock_spin_out_of_phase() -> Scenario {
    let mut b = ProgramBuilder::new("deadlock_spin_out_of_phase", 64);
    let bar = b.shared("bar", Dtype::U64, 2);
    let barr = b.reg(Ty::U32);
    let done = b.reg(Ty::PRED);
    let notdone = b.reg(Ty::PRED);
    let tx = b.reg(Ty::S32);
    let warp = b.reg(Ty::U32);
    let late = b.reg(Ty::PRED);
    let pad = b.reg(Ty::S32);
    let k0 = b.k_u32(0);
    b.read_special(tx, SpecialReg::ThreadInCta);
    let k32 = b.k_i32(32);
    let k32u = b.k_u32(32);
    b.binary(BinOp::Div, Ty::U32, warp, tx, k32u);
    // Each warp its own barrier.
    b.smem_addr(barr, bar, warp);
    b.mbar_init(barr, 1);
    b.compare(CmpOp::Ge, Ty::S32, late, tx, k32);
    b.if_(late);
    for _ in 0..3 {
        b.mov(pad, tx);
    }
    b.end_if();
    let f = b.konst(Ty::PRED, 0);
    b.mov(done, f);
    b.site("spin", 1);
    b.loop_begin();
    b.no_site();
    b.push(Instr::Unary { op: UnOp::Not, ty: Ty::PRED, dst: notdone, a: done.into() });
    b.loop_if(notdone);
    b.site("try_wait", 2);
    b.push(Instr::MbarTestWait {
        kind: WaitKind::Try,
        mbar: barr.into(),
        space: AddrSpace::Shared,
        phase: PhaseArg::Parity(k0),
        sem: Sem::Acquire,
        scope: Scope::Cta,
        dst: Some(done),
        report: None,
        report_value: None,
    });
    b.loop_end();
    b.exit();
    let mut s = scenario("deadlock_spin_out_of_phase", b.build_module(), Inputs::default());
    s.config.loop_budget = 10_000;
    s
}

pub fn uninit_read() -> Scenario {
    let mut b = ProgramBuilder::new("uninit_read", 32);
    let out = b.global("out", Dtype::U32);
    let s = b.shared("s", Dtype::U32, 32);
    let lane = b.reg(Ty::U32);
    let v = b.reg(Ty::U32);
    b.lane_id(lane);
    b.site("uninit_ld", 1);
    b.ld_u32(v, s, lane);
    b.st_u32(out, lane, v);
    b.exit();
    scenario("uninit_read", b.build_module(), inputs(vec![("out", u32_buf([9; 32]))]))
}

pub fn oob() -> Scenario {
    let mut b = ProgramBuilder::new("oob", 32);
    let x = b.global("x", Dtype::F32);
    let y = b.global("y", Dtype::F32);
    let lane = b.reg(Ty::U32);
    let v = b.reg(Ty::F32);
    b.lane_id(lane);
    b.site("oob_ld", 1);
    b.ld_f32(v, x, lane);
    b.st_f32(y, lane, v);
    b.exit();
    scenario("oob", b.build_module(), inputs(vec![("x", f32_buf([1.0; 16])), ("y", f32_buf([0.0; 32]))]))
}

/// Completes only under the divergent scheduling rule: the else arm runs
/// while lane 0 waits.
pub fn divergent_wait_arrive() -> Scenario {
    let mut b = ProgramBuilder::new("divergent_wait_arrive", 32);
    let out = b.global("out", Dtype::U32);
    let bar = b.shared("bar", Dtype::U64, 1);
    let barr = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let k0 = b.k_u32(0);
    b.lane_id(lane);
    b.smem_addr(barr, bar, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.mbar_init(barr, 31);
    b.end_if();
    b.if_(p);
    b.site("wait", 1);
    b.mbar_wait_parity(barr, k0);
    let k1 = b.k_u32(1);
    b.st_u32(out, lane, k1);
    b.else_();
    b.site("arrive", 2);
    b.mbar_arrive(barr, None);
    let k2 = b.k_u32(2);
    b.st_u32(out, lane, k2);
    b.end_if();
    b.exit();
    scenario("divergent_wait_arrive", b.build_module(), inputs(vec![("out", u32_buf([0; 32]))]))
}

pub fn cp_async_copy() -> Scenario {
    let mut b = ProgramBuilder::new("cp_async_copy", 32);
    let input = b.global("in", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let s = b.shared("s", Dtype::U32, 128);
    let lane = b.reg(Ty::U32);
    let idx = b.reg(Ty::U32);
    let saddr = b.reg(Ty::U32);
    let gaddr = b.reg(Ty::U64);
    let v = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    b.lane_id(lane);
    let k4 = b.k_u32(4);
    b.mul(Ty::U32, idx, lane, k4);
    b.smem_addr(saddr, s, idx);
    b.addr_of(gaddr, input, idx);
    b.site("cp_async", 1);
    b.push(Instr::CpAsync { dst: saddr.into(), src: gaddr.into(), cp_size: 16, src_size: None, ignore_src: None, mods: MemMods::default() });
    b.cp_async_commit_wait_all();
    b.no_site();
    let k1 = b.k_u32(1);
    let j = b.reg(Ty::U32);
    let k0 = b.k_u32(0);
    b.mov(j, k0);
    b.loop_begin();
    b.compare(CmpOp::Lt, Ty::U32, p, j, k4);
    b.loop_if(p);
    let at = b.reg(Ty::U32);
    b.add_u32(at, idx, j);
    b.ld_u32(v, s, at);
    b.st_u32(out, at, v);
    b.add_u32(j, j, k1);
    b.loop_end();
    b.exit();
    let _ = Domain::CpAsync;
    scenario("cp_async_copy", b.build_module(), inputs(vec![("in", u32_buf((0..128).map(|x| x ^ 0x55))), ("out", u32_buf([0; 128]))]))
}

pub fn wait_until_flag() -> Scenario {
    let mut b = ProgramBuilder::new("wait_until_flag", 64);
    let flag = b.global("flag", Dtype::U32);
    let data = b.global("data", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    b.declare_sync_words(flag);
    let w = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let fa = b.reg(Ty::U64);
    let got = b.reg(Ty::U32);
    let v = b.reg(Ty::U32);
    let arg = b.reg(Ty::U32);
    let res = b.reg(Ty::PRED);
    b.warp_id(w);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    b.addr_of(fa, flag, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, w, k1);
    b.if_(p);
    let k42 = b.k_u32(42);
    b.st_u32(data, lane, k42);
    // Order every lane's data store before lane 0's release (lanes of a
    // warp are otherwise unordered).
    let full = b.k_u32(u32::MAX);
    b.push(Instr::WarpSync { membermask: full });
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.site("publish", 1);
    b.push(Instr::StoreAddr {
        ty: Ty::U32,
        addr: fa.into(),
        space: AddrSpace::Generic,
        value: k1,
        sem: Sem::Release,
        scope: Scope::Gpu,
        mods: MemMods::default(),
    });
    b.end_if();
    b.else_();
    b.site("wait_until", 2);
    let placeholder = b.push(Instr::Nop);
    b.no_site();
    b.ld_u32(v, data, lane);
    b.add_u32(v, v, got);
    b.st_u32(out, lane, v);
    b.end_if();
    b.exit();
    let mut prog = b.build();
    let start = Pc(prog.code.len() as u32);
    let k1c = match k1 {
        Operand::Const(c) => c,
        _ => unreachable!(),
    };
    prog.code.push(Instr::Compare { op: CmpOp::Eq, ty: Ty::U32, dst: res, a: arg.into(), b: Operand::Const(k1c) });
    prog.code_sites.push(crate::site::SiteId::NONE);
    prog.preds.push(PredProgram { arg, start, end: Pc(start.0 + 1), result: res, reads_memory: false });
    prog.code[placeholder.0 as usize] = Instr::WaitUntil {
        dst: got,
        addr: fa.into(),
        ty: Ty::U32,
        space: AddrSpace::Generic,
        sem: Sem::Acquire,
        scope: Scope::Gpu,
        pred: PredId(0),
        captures: vec![],
        comparison: None,
    };
    prog.validate().expect("valid");
    scenario(
        "wait_until_flag",
        Module::new(vec![prog]),
        inputs(vec![("flag", u32_buf([0])), ("data", u32_buf([0; 32])), ("out", u32_buf([0; 32]))]),
    )
}

pub fn wait_until_chain(ctas: u32) -> Scenario {
    let mut b = ProgramBuilder::new("wait_until_chain", 32);
    b.grid(ctas, 1, 1);
    let flag = b.global("flag", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    b.declare_sync_words(flag);
    let lane = b.reg(Ty::U32);
    let cta = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let fa = b.reg(Ty::U64);
    let got = b.reg(Ty::U32);
    let next = b.reg(Ty::U32);
    let arg = b.reg(Ty::U32);
    let res = b.reg(Ty::PRED);
    b.lane_id(lane);
    b.read_special(cta, SpecialReg::CtaLinear);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    b.addr_of(fa, flag, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.site("wait_until", 1);
    let placeholder = b.push(Instr::Nop);
    b.no_site();
    b.st_u32(out, cta, got);
    b.add_u32(next, cta, k1);
    b.site("publish", 2);
    b.push(Instr::StoreAddr { ty: Ty::U32, addr: fa.into(), space: AddrSpace::Generic, value: next.into(), sem: Sem::Release, scope: Scope::Gpu, mods: MemMods::default() });
    b.no_site();
    b.end_if();
    b.exit();
    let mut prog = b.build();
    let start = Pc(prog.code.len() as u32);
    prog.code.push(Instr::Compare { op: CmpOp::Eq, ty: Ty::U32, dst: res, a: arg.into(), b: cta.into() });
    prog.code_sites.push(crate::site::SiteId::NONE);
    prog.preds.push(PredProgram { arg, start, end: Pc(start.0 + 1), result: res, reads_memory: false });
    prog.code[placeholder.0 as usize] = Instr::WaitUntil {
        dst: got,
        addr: fa.into(),
        ty: Ty::U32,
        space: AddrSpace::Generic,
        sem: Sem::Acquire,
        scope: Scope::Gpu,
        pred: PredId(0),
        captures: vec![cta],
        comparison: None,
    };
    prog.validate().expect("valid");
    let mut sc = scenario(
        "wait_until_chain",
        Module::new(vec![prog]),
        inputs(vec![("flag", u32_buf([0])), ("out", u32_buf(vec![u32::MAX; ctas as usize]))]),
    );
    sc.config.loop_budget = 1 << 40;
    sc
}

pub fn atomic_count_wait(ctas: u32) -> Scenario {
    let mut b = ProgramBuilder::new("atomic_count_wait", 32);
    b.grid(ctas, 1, 1);
    let cnt = b.global("cnt", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    b.declare_sync_words(cnt);
    let lane = b.reg(Ty::U32);
    let cta = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let ca = b.reg(Ty::U64);
    let old = b.reg(Ty::U32);
    let got = b.reg(Ty::U32);
    let arg = b.reg(Ty::U32);
    let res = b.reg(Ty::PRED);
    b.lane_id(lane);
    b.read_special(cta, SpecialReg::CtaLinear);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let kn = b.k_u32(ctas);
    b.addr_of(ca, cnt, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.push(Instr::Atom { op: AtomOp::Add, ty: Ty::U32, dst: Some(old), addr: ca.into(), space: AddrSpace::Global, value: k1, cmp: None, sem: Sem::Relaxed, scope: Scope::Gpu, ftz: false });
    b.site("wait_until", 1);
    let placeholder = b.push(Instr::Nop);
    b.no_site();
    b.st_u32(out, cta, got);
    b.end_if();
    b.exit();
    let mut prog = b.build();
    let start = Pc(prog.code.len() as u32);
    let knc = match kn {
        Operand::Const(c) => c,
        _ => unreachable!(),
    };
    prog.code.push(Instr::Compare { op: CmpOp::Eq, ty: Ty::U32, dst: res, a: arg.into(), b: Operand::Const(knc) });
    prog.code_sites.push(crate::site::SiteId::NONE);
    prog.preds.push(PredProgram { arg, start, end: Pc(start.0 + 1), result: res, reads_memory: false });
    prog.code[placeholder.0 as usize] = Instr::WaitUntil { dst: got, addr: ca.into(), ty: Ty::U32, space: AddrSpace::Generic, sem: Sem::Acquire, scope: Scope::Gpu, pred: PredId(0), captures: vec![], comparison: None };
    prog.validate().expect("valid");
    let mut sc = scenario("atomic_count_wait", Module::new(vec![prog]), inputs(vec![("cnt", u32_buf([0])), ("out", u32_buf(vec![0; ctas as usize]))]));
    sc.config.loop_budget = 1 << 40;
    sc
}

pub fn cluster_partial_arrive(exit_else: bool) -> Scenario {
    let mut b = ProgramBuilder::new("cluster_partial_arrive", 32);
    b.cluster(1, 1, 1);
    let out = b.global("out", Dtype::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k2 = b.k_u32(2);
    let k16 = b.k_u32(16);
    b.compare(CmpOp::Lt, Ty::U32, p, lane, k16);
    b.if_(p);
    b.push(Instr::ClusterArrive { sem: Sem::Release, aligned: false });
    b.else_();
    if exit_else {
        b.exit();
    } else {
        b.push(Instr::ClusterArrive { sem: Sem::Release, aligned: false });
    }
    b.end_if();
    b.push(Instr::ClusterWait { acquire: true, aligned: false });
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.st_u32(out, k0, k2);
    b.end_if();
    b.exit();
    scenario("cluster_partial_arrive", b.build_module(), inputs(vec![("out", u32_buf([0]))]))
}

pub fn scalar_loop(iters: u32) -> Scenario {
    let mut b = ProgramBuilder::new("scalar_loop", 32);
    let out = b.global("out", Dtype::U32);
    let lane = b.reg(Ty::U32);
    let k = b.reg(Ty::U32);
    let acc = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k3 = b.k_u32(3);
    let kn = b.k_u32(iters);
    b.mov(k, k0);
    b.mov(acc, lane);
    b.loop_begin();
    b.compare(CmpOp::Lt, Ty::U32, p, k, kn);
    b.loop_if(p);
    b.mul(Ty::U32, acc, acc, k3);
    b.add_u32(acc, acc, k);
    b.add_u32(k, k, k1);
    b.loop_end();
    b.st_u32(out, lane, acc);
    b.exit();
    let mut s = scenario("scalar_loop", b.build_module(), inputs(vec![("out", u32_buf([0; 32]))]));
    s.config.completions = CompletionPolicy::Eager;
    s
}

pub fn warp_ldst(iters: u32) -> Scenario {
    let mut b = ProgramBuilder::new("warp_ldst", 32);
    let x = b.global("x", Dtype::U32);
    let y = b.global("y", Dtype::U32);
    let lane = b.reg(Ty::U32);
    let k = b.reg(Ty::U32);
    let a = b.reg(Ty::U32);
    let c = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let kn = b.k_u32(iters);
    b.mov(k, k0);
    b.loop_begin();
    b.compare(CmpOp::Lt, Ty::U32, p, k, kn);
    b.loop_if(p);
    b.ld_u32(a, x, lane);
    b.ld_u32(c, y, lane);
    b.add_u32(c, c, a);
    b.st_u32(y, lane, c);
    b.add_u32(k, k, k1);
    b.loop_end();
    b.exit();
    let mut s = scenario("warp_ldst", b.build_module(), inputs(vec![("x", u32_buf(0..32)), ("y", u32_buf([0; 32]))]));
    s.config.completions = CompletionPolicy::Eager;
    s
}

pub fn tcgen_ld_st() -> Scenario {
    let mut b = ProgramBuilder::new("tcgen_ld_st", 128);
    let out = b.global("out", Dtype::U32);
    let slot = b.shared("taddr", Dtype::U32, 1);
    let tid = b.reg(Ty::U32);
    let w = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let sa = b.reg(Ty::U32);
    let t = b.reg(Ty::U32);
    let t2 = b.reg(Ty::U32);
    let lanebits = b.reg(Ty::U32);
    let v = b.reg(Ty::U32);
    b.thread_rank(tid);
    b.warp_id(w);
    let k0 = b.k_u32(0);
    let k32 = b.k_u32(32);
    let k16 = b.k_u32(16);
    b.smem_addr(sa, slot, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, w, k0);
    b.site("tcgen_alloc", 1);
    b.if_(p);
    b.push(Instr::TcgenAlloc { dst: sa.into(), ncols: k32, cta_group: 1, exclusive: false });
    b.end_if();
    b.no_site();
    b.bar_sync(0);
    b.ld_u32(t, slot, k0);
    b.mul(Ty::U32, lanebits, w, k32);
    b.binary(BinOp::Shl, Ty::U32, lanebits, lanebits, k16);
    b.add_u32(t2, t, lanebits);
    b.site("tcgen_st", 2);
    b.push(Instr::TcgenSt(Box::new(TcgenStArgs {
        srcs: vec![tid.into()],
        taddr: t2.into(),
        row: k0,
        col: k0,
        shape: TcShape::S32x32b,
        num: 1,
        unpack: false,
    })));
    b.push(Instr::TcgenWait { st: true });
    b.site("tcgen_ld", 3);
    b.push(Instr::TcgenLd(Box::new(TcgenLdArgs {
        dsts: vec![v],
        taddr: t2.into(),
        row: k0,
        col: k0,
        shape: TcShape::S32x32b,
        num: 1,
        pack: false,
        red: None,
        red_abs: false,
        red_nan: false,
        spcompress: false,
    })));
    b.push(Instr::TcgenWait { st: false });
    b.no_site();
    b.st_u32(out, tid, v);
    b.bar_sync(0);
    b.site("tcgen_dealloc", 4);
    b.if_(p);
    b.push(Instr::TcgenDealloc { taddr: t.into(), ncols: k32, cta_group: 1, exclusive: false });
    b.push(Instr::TcgenRelinquish { cta_group: 1 });
    b.end_if();
    b.exit();
    scenario("tcgen_ld_st", b.build_module(), inputs(vec![("out", u32_buf([0; 128]))]))
}

pub fn tcgen_ld_wide(store: bool) -> Scenario {
    let mut b = ProgramBuilder::new("tcgen_ld_wide", 32);
    let out = b.global("out", Dtype::U32);
    let slot = b.shared("taddr", Dtype::U32, 1);
    let tid = b.reg(Ty::U32);
    let sa = b.reg(Ty::U32);
    let t = b.reg(Ty::U32);
    let v: Vec<Reg> = (0..4).map(|_| b.reg(Ty::U32)).collect();
    b.thread_rank(tid);
    let k0 = b.k_u32(0);
    let k32 = b.k_u32(32);
    b.smem_addr(sa, slot, k0);
    b.push(Instr::TcgenAlloc { dst: sa.into(), ncols: k32, cta_group: 1, exclusive: false });
    b.bar_sync(0);
    b.ld_u32(t, slot, k0);
    if store {
        for site in [2, 5] {
            b.site("tcgen_st", site);
            b.push(Instr::TcgenSt(Box::new(TcgenStArgs {
                srcs: vec![tid.into(), tid.into(), tid.into(), tid.into()],
                taddr: t.into(),
                row: k0,
                col: k0,
                shape: TcShape::S32x32b,
                num: 4,
                unpack: false,
            })));
            b.push(Instr::TcgenWait { st: true });
        }
    }
    b.site("tcgen_ld", 3);
    b.push(Instr::TcgenLd(Box::new(TcgenLdArgs {
        dsts: v.clone(),
        taddr: t.into(),
        row: k0,
        col: k0,
        shape: TcShape::S32x32b,
        num: 4,
        pack: false,
        red: None,
        red_abs: false,
        red_nan: false,
        spcompress: false,
    })));
    b.push(Instr::TcgenWait { st: false });
    b.no_site();
    b.st_u32(out, tid, v[3]);
    b.push(Instr::TcgenDealloc { taddr: t.into(), ncols: k32, cta_group: 1, exclusive: false });
    b.push(Instr::TcgenRelinquish { cta_group: 1 });
    b.exit();
    scenario("tcgen_ld_wide", b.build_module(), inputs(vec![("out", u32_buf([0; 32]))]))
}

pub fn readonly_proxy(variant: &str) -> Scenario {
    let mut b = ProgramBuilder::new("readonly_proxy", 32);
    let cross = variant == "cross_cta";
    if cross {
        b.grid(2, 1, 1);
    }
    let data = b.global("data", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let lane = b.reg(Ty::U32);
    let hi = b.reg(Ty::U32);
    let v = b.reg(Ty::U32);
    let cta = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    b.lane_id(lane);
    let k32 = b.k_u32(32);
    b.add(Ty::U32, hi, lane, k32);
    let write = |b: &mut ProgramBuilder, at: Reg| b.st_u32(data, at, lane);
    let read = |b: &mut ProgramBuilder| {
        b.push(Instr::Load { ty: Ty::U32, dst: v, buf: data, offset: lane.into(), sem: Sem::Weak, scope: Scope::Cta, mods: MemMods { nc: true, ..Default::default() } });
        b.st_u32(out, lane, v);
    };
    match variant {
        "after" => {
            read(&mut b);
            write(&mut b, lane);
        }
        "before" => {
            write(&mut b, lane);
            read(&mut b);
        }
        "disjoint" => {
            write(&mut b, hi);
            read(&mut b);
            write(&mut b, hi);
        }
        "cross_cta" => {
            b.read_special(cta, SpecialReg::CtaLinear);
            let k0 = b.k_u32(0);
            b.compare(CmpOp::Eq, Ty::U32, p, cta, k0);
            b.if_(p);
            read(&mut b);
            b.else_();
            write(&mut b, lane);
            b.end_if();
        }
        _ => read(&mut b),
    }
    b.exit();
    scenario("readonly_proxy", b.build_module(), inputs(vec![("data", u32_buf(0..64)), ("out", u32_buf([0; 32]))]))
}

pub fn divergent_named_barrier(variant: &str) -> Scenario {
    let mut b = ProgramBuilder::new("divergent_named_barrier", 64);
    let out = b.global("out", Dtype::U32);
    let sm = b.shared("s", Dtype::U32, 1);
    let tid = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let v = b.reg(Ty::U32);
    b.thread_rank(tid);
    let k0 = b.k_u32(0);
    let k7 = b.k_u32(7);
    let k64 = b.k_u32(64);
    let id1 = b.k_u32(1);
    let id2 = b.k_u32(2);
    let bar = |b: &mut ProgramBuilder, id: Operand| b.push(Instr::Barrier { kind: BarKind::Sync, id, count: Some(k64), aligned: false });
    b.compare(CmpOp::Eq, Ty::U32, p, tid, k0);
    b.if_(p);
    b.st_u32(sm, k0, k7);
    bar(&mut b, id1);
    b.else_();
    match variant {
        "other_id" => {
            let q = b.reg(Ty::PRED);
            let k32 = b.k_u32(32);
            b.compare(CmpOp::Lt, Ty::U32, q, tid, k32);
            b.if_(q);
            bar(&mut b, id2);
            b.else_();
            bar(&mut b, id1);
            b.end_if();
        }
        "exit" => {
            b.exit();
        }
        _ => {
            bar(&mut b, id1);
        }
    }
    b.end_if();
    b.ld_u32(v, sm, k0);
    b.st_u32(out, tid, v);
    b.exit();
    scenario("divergent_named_barrier", b.build_module(), inputs(vec![("out", u32_buf([0; 64]))]))
}

/// Every lane reads the address without a barrier: the collective orders the
/// warp after its result write.
pub fn tcgen_alloc_lanes_read() -> Scenario {
    // `cta_group::2`: the address store happens on the retry after the peer
    // rendezvous.
    let mut b = ProgramBuilder::new("tcgen_alloc_lanes_read", 32);
    b.grid(2, 1, 1);
    b.cluster(2, 1, 1);
    let out = b.global("out", Dtype::U32);
    let slot = b.shared("taddr", Dtype::U32, 1);
    let tid = b.reg(Ty::U32);
    let cta = b.reg(Ty::U32);
    let gi = b.reg(Ty::U32);
    let sa = b.reg(Ty::U32);
    let t = b.reg(Ty::U32);
    b.thread_rank(tid);
    b.read_special(cta, SpecialReg::CtaLinear);
    let k0 = b.k_u32(0);
    let k32 = b.k_u32(32);
    b.mul(Ty::U32, gi, cta, k32);
    b.add_u32(gi, gi, tid);
    b.smem_addr(sa, slot, k0);
    b.push(Instr::TcgenAlloc { dst: sa.into(), ncols: k32, cta_group: 2, exclusive: false });
    b.ld_u32(t, slot, k0);
    b.st_u32(out, gi, t);
    b.push(Instr::TcgenRelinquish { cta_group: 2 });
    b.push(Instr::TcgenDealloc { taddr: t.into(), ncols: k32, cta_group: 2, exclusive: false });
    b.exit();
    scenario("tcgen_alloc_lanes_read", b.build_module(), inputs(vec![("out", u32_buf([7; 64]))]))
}

pub fn discard_at(index: u32) -> Scenario {
    let mut b = ProgramBuilder::new("discard_at", 32);
    let data = b.global("data", Dtype::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let g = b.reg(Ty::U64);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let ki = b.k_u32(index);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.addr_of(g, data, ki);
    b.push(Instr::Discard { addr: g.into(), space: AddrSpace::Global, size: 128 });
    b.end_if();
    b.exit();
    scenario("discard_at", b.build_module(), inputs(vec![("data", u32_buf(0..64))]))
}

/// The size errors come before any address check.
pub fn st_bulk_size(size: u32) -> Scenario {
    let mut b = ProgramBuilder::new("st_bulk_size", 32);
    let data = b.global("data", Dtype::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let g = b.reg(Ty::U64);
    let idx = b.reg(Ty::U32);
    b.lane_id(lane);
    let k2 = b.k_u32(2);
    let ks = b.k_u32(size);
    b.compare(CmpOp::Lt, Ty::U32, p, lane, k2);
    b.if_(p);
    b.binary(BinOp::Mul, Ty::U32, idx, lane, k2);
    b.addr_of(g, data, idx);
    b.push(Instr::StBulk { addr: g.into(), space: AddrSpace::Global, size: ks });
    b.end_if();
    b.exit();
    scenario("st_bulk_size", b.build_module(), inputs(vec![("data", u32_buf([7; 16]))]))
}

pub fn mapa_isspacep() -> Scenario {
    let mut b = ProgramBuilder::new("mapa_isspacep", 32);
    b.grid(2, 1, 1);
    b.cluster(2, 1, 1);
    let out = b.global("out", Dtype::U32);
    let sm = b.shared("s", Dtype::U32, 4);
    let lane = b.reg(Ty::U32);
    let cta = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let g = b.reg(Ty::U64);
    let m = b.reg(Ty::U64);
    let q = b.reg(Ty::U32);
    let hi = b.reg(Ty::U64);
    let v = b.reg(Ty::U32);
    let base = b.reg(Ty::U32);
    let at = b.reg(Ty::U32);
    let peer = b.reg(Ty::U32);
    b.lane_id(lane);
    b.read_special(cta, SpecialReg::CtaLinear);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k8 = b.k_u32(8);
    let k32 = b.k_u32(32);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.addr_of(g, sm, k0);
    b.binary(BinOp::Mul, Ty::U32, base, cta, k8);
    b.binary(BinOp::Sub, Ty::U32, peer, k1, cta);
    for (half, rank) in [(0u32, Operand::Reg(cta)), (4, Operand::Reg(peer))] {
        b.push(Instr::Mapa { dst: m, src: g.into(), rank, space: AddrSpace::Generic });
        let kh = b.k_u32(half);
        for (k, space) in [(0u32, AddrSpace::Shared), (1, AddrSpace::SharedCluster)] {
            b.push(Instr::Isspacep { dst: q, src: m.into(), space });
            let kk = b.k_u32(half + k);
            b.add_u32(at, base, kk);
            b.st_u32(out, at, q);
        }
        let _ = kh;
        b.binary(BinOp::Shr, Ty::U64, hi, m, k32);
        b.cast(Ty::U64, Ty::U32, v, hi);
        let k2 = b.k_u32(half + 2);
        b.add_u32(at, base, k2);
        b.st_u32(out, at, v);
        b.cast(Ty::U64, Ty::U32, v, m);
        let k3 = b.k_u32(half + 3);
        b.add_u32(at, base, k3);
        b.st_u32(out, at, v);
    }
    b.end_if();
    b.exit();
    scenario("mapa_isspacep", b.build_module(), inputs(vec![("out", u32_buf([7; 16]))]))
}

pub fn generic_load(null: bool) -> Scenario {
    let mut b = ProgramBuilder::new("generic_load", 32);
    let data = b.global("data", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let _sm = b.shared("s", Dtype::U32, 4);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let g = b.reg(Ty::U64);
    let v = b.reg(Ty::U32);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    if null {
        b.cast(Ty::U32, Ty::U64, g, k0);
    } else {
        b.addr_of(g, data, k1);
    }
    b.push(Instr::LoadAddr { ty: Ty::U32, dst: v, addr: g.into(), space: AddrSpace::Generic, sem: Sem::Weak, scope: Scope::Cta, mods: MemMods::default() });
    b.st_u32(out, k0, v);
    b.end_if();
    b.exit();
    scenario("generic_load", b.build_module(), inputs(vec![("data", u32_buf([5, 6])), ("out", u32_buf([0]))]))
}

pub fn ptx_op_per_signature() -> Scenario {
    let mut b = ProgramBuilder::new("ptx_op_per_signature", 32);
    let out = b.global("out", Dtype::S64);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let src = b.reg(Ty::scalar(Dtype::S8));
    let h = b.reg(Ty::scalar(Dtype::S16));
    let w = b.reg(Ty::S32);
    let q = b.reg(Ty::S64);
    let wide = b.reg(Ty::S64);
    b.lane_id(lane);
    let m1 = b.konst(Ty::scalar(Dtype::S8), 0xff);
    b.mov(src, m1);
    for d in [h, w, q] {
        b.ptx("tirx.ptx.cvt", &["dtype=s8", "atype=s8"], &[d], &[src.into()]);
    }
    let k0 = b.k_u32(0);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    for (i, (d, ty)) in [(h, Ty::scalar(Dtype::S16)), (w, Ty::S32), (q, Ty::S64)].into_iter().enumerate() {
        b.cast(ty, Ty::S64, wide, d);
        let ki = b.k_u32(i as u32);
        b.st(Ty::S64, out, ki, wide);
    }
    b.end_if();
    b.exit();
    scenario(
        "ptx_op_per_signature",
        b.build_module(),
        inputs(vec![("out", ArgValue::Buffer { bytes: vec![0; 24], valid: None })]),
    )
}

pub fn rank1_u32_desc() -> crate::semantics::TensorMapDesc {
    crate::semantics::TensorMapDesc {
        global_address: 0,
        rank: 1,
        elem: Some(Dtype::U32),
        global_dim: [16, 1, 1, 1, 1],
        global_stride: [64, 64, 64, 64, 0],
        box_dim: [16, 1, 1, 1, 1],
        element_stride: [1; 5],
        ..Default::default()
    }
}

/// The `rank` field holds rank - 1.
pub fn tmap_replace_generic_shared() -> Scenario {
    let mut b = ProgramBuilder::new("tmap_replace_generic_shared", 32);
    let desc = b.global("desc", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let img = b.shared("img", Dtype::U32, 32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let v = b.reg(Ty::U32);
    let g = b.reg(Ty::U64);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    b.ld_u32(v, desc, lane);
    b.st_u32(img, lane, v);
    b.bar_sync(0);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.addr_of(g, img, k0);
    b.push(Instr::TensorMapReplace { tmap: g.into(), space: AddrSpace::Generic, field: TmapField::Rank, ord: None, value: k1 });
    b.end_if();
    b.bar_sync(0);
    b.ld_u32(v, img, lane);
    b.st_u32(out, lane, v);
    b.exit();
    let bytes = rank1_u32_desc().try_encode().expect("valid descriptor");
    let words: Vec<u32> = bytes.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    scenario("tmap_replace_generic_shared", b.build_module(), inputs(vec![("desc", u32_buf(words)), ("out", u32_buf([0; 32]))]))
}

pub fn alu_div_by_zero_lane7() -> Scenario {
    let mut b = ProgramBuilder::new("alu_div_by_zero_lane7", 32);
    let rhs = b.global("rhs", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let lane = b.reg(Ty::U32);
    let d = b.reg(Ty::U32);
    let q = b.reg(Ty::U32);
    b.lane_id(lane);
    b.ld_u32(d, rhs, lane);
    let k29 = b.k_u32(29);
    b.binary(BinOp::Div, Ty::U32, q, k29, d);
    b.st_u32(out, lane, q);
    b.exit();
    let mut v = vec![1u32; 32];
    v[7] = 0;
    scenario("alu_div_by_zero_lane7", b.build_module(), inputs(vec![("rhs", u32_buf(v)), ("out", u32_buf([0; 32]))]))
}

/// Lane 0's continuation starts with a shared store, which a run-ahead does
/// not decide: `divergent_block` incomplete.
pub fn divergent_stuck_wait() -> Scenario {
    stuck_wait("divergent_stuck_wait", Continuation::StoreThenBarrier)
}

pub fn divergent_stuck_wait_at_barrier() -> Scenario {
    stuck_wait("divergent_stuck_wait_at_barrier", Continuation::Barrier)
}

pub fn stuck_wait_after_other_lane_exits() -> Scenario {
    stuck_wait("stuck_wait_after_other_lane_exits", Continuation::Exit)
}

pub fn stuck_wait_after_skipped_branch() -> Scenario {
    stuck_wait("stuck_wait_after_skipped_branch", Continuation::SkippedStoreThenExit)
}

enum Continuation {
    Exit,
    Barrier,
    StoreThenBarrier,
    SkippedStoreThenExit,
}

fn stuck_wait(name: &'static str, after: Continuation) -> Scenario {
    let mut b = ProgramBuilder::new(name, 32);
    let bar = b.shared("bar", Dtype::U64, 1);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let ba = b.reg(Ty::U32);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    b.smem_addr(ba, bar, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.mbar_init(ba, 1);
    b.end_if();
    b.bar_sync(0);
    b.compare(CmpOp::Ne, Ty::U32, p, lane, k0);
    b.if_(p);
    b.mbar_wait_parity(ba, k0);
    b.end_if();
    match after {
        Continuation::Exit => {}
        Continuation::Barrier => b.bar_sync(0),
        Continuation::StoreThenBarrier => {
            let flag = b.shared("flag", Dtype::U32, 1);
            b.st_u32(flag, k0, lane);
            b.bar_sync(0);
        }
        Continuation::SkippedStoreThenExit => {
            let flag = b.shared("flag", Dtype::U32, 1);
            let k99 = b.k_u32(99);
            b.compare(CmpOp::Eq, Ty::U32, p, lane, k99);
            b.if_(p);
            b.st_u32(flag, k0, lane);
            b.end_if();
        }
    }
    b.exit();
    scenario(name, b.build_module(), inputs(vec![]))
}

/// Lanes 4..31 retire when they park, so the full-membermask `shfl.sync` of
/// lanes 0..3 completes (PTX: the non-exited threads of membermask take part).
pub fn shfl_after_other_lanes_exit() -> Scenario {
    let mut b = ProgramBuilder::new("shfl_after_other_lanes_exit", 32);
    let out = b.global("out", Dtype::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let v = b.reg(Ty::U32);
    b.lane_id(lane);
    let k4 = b.k_u32(4);
    b.compare(CmpOp::Lt, Ty::U32, p, lane, k4);
    b.if_(p);
    let (k1, k31, full) = (b.k_u32(1), b.k_u32(31), b.k_u32(u32::MAX));
    b.push(Instr::Shfl { mode: ShflMode::Bfly, ty: Ty::U32, dst: v, dst_pred: None, src: lane.into(), lane: k1, clamp: k31, membermask: full });
    b.st_u32(out, lane, v);
    b.end_if();
    b.exit();
    scenario("shfl_after_other_lanes_exit", b.build_module(), inputs(vec![("out", u32_buf([0; 32]))]))
}

pub fn cas128() -> Scenario {
    let mut b = ProgramBuilder::new("cas128", 32);
    let mem = b.global("mem", Dtype::U64);
    let out = b.global("out", Dtype::U64);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let g = b.reg(Ty::U64);
    let v2 = Ty::vector(Dtype::U64, 2);
    let old = b.reg(v2);
    let wide = |lo: u64, hi: u64| (hi as u128) << 64 | lo as u128;
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.addr_of(g, mem, k0);
    for (i, (cmp, val)) in [((7u64, 10u64), (11u64, 13u64)), ((7, 9), (23, 29))]
        .into_iter()
        .enumerate()
    {
        let c = b.konst(v2, wide(cmp.0, cmp.1));
        let v = b.konst(v2, wide(val.0, val.1));
        b.push(Instr::Atom {
            op: AtomOp::Cas,
            ty: v2,
            dst: Some(old),
            addr: g.into(),
            space: AddrSpace::Global,
            value: v,
            cmp: Some(c),
            sem: Sem::Relaxed,
            scope: Scope::Gpu,
            ftz: false,
        });
        let at = b.k_u32(2 * i as u32);
        b.st(v2, out, at, old);
    }
    b.end_if();
    b.exit();
    let u64s = |v: &[u64]| ArgValue::Buffer {
        bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        valid: None,
    };
    scenario(
        "cas128",
        b.build_module(),
        inputs(vec![("mem", u64s(&[7, 9])), ("out", u64s(&[0; 4]))]),
    )
}

#[derive(Clone, Copy, Debug)]
pub struct MmaSpec {
    pub accumulate: bool,
    pub init_d: Option<f32>,
    pub two_issuers: bool,
    pub collectors: &'static [CollectorOp],
    /// Metadata 0x4444_4444 keeps elements 0 and 1 of every group of four; `b`
    /// is N x 2K.
    pub sparse: bool,
}

pub const MMA_M: usize = 128;
pub const MMA_N: usize = 16;
pub const MMA_K: usize = 16;

/// K-major without swizzle: 8-row x 16-byte core matrices, LBO = 128 bytes
/// between core matrices along K, SBO = `k / 8 * 128` bytes along rows.
pub fn kmajor_core_bytes(rows: usize, k: usize, vals: &[u16]) -> Vec<u8> {
    let sbo = k / 8 * 128;
    let mut out = vec![0u8; rows * k * 2];
    for r in 0..rows {
        for c in 0..k {
            let at = (r / 8) * sbo + (c / 8) * 128 + (r % 8) * 16 + (c % 8) * 2;
            out[at..at + 2].copy_from_slice(&vals[r * k + c].to_le_bytes());
        }
    }
    out
}

pub fn tcgen_mma_f16(spec: MmaSpec, a: &[u16], b: &[u16]) -> Scenario {
    let (m, n, k) = (MMA_M, MMA_N, MMA_K);
    // B's K extent (logical K): doubled for sparse A.
    let kb = if spec.sparse { 2 * k } else { k };
    let mut bld = ProgramBuilder::new("tcgen_mma_f16", 128);
    let b_ = &mut bld;
    let out = b_.global("out", Dtype::F32);
    let ag = b_.global("a", Dtype::U32);
    let bg = b_.global("b", Dtype::U32);
    let slot = b_.shared("taddr", Dtype::U32, 1);
    let bar = b_.shared("bar", Dtype::U64, 1);
    let a_s = b_.shared("a_s", Dtype::U32, (m * k * 2 / 4) as u64);
    let b_s = b_.shared("b_s", Dtype::U32, (n * kb * 2 / 4) as u64);
    let tid = b_.reg(Ty::U32);
    let w = b_.reg(Ty::U32);
    let p = b_.reg(Ty::PRED);
    let sa = b_.reg(Ty::U32);
    let ba = b_.reg(Ty::U32);
    let t = b_.reg(Ty::U32);
    let tw = b_.reg(Ty::U32);
    let idx = b_.reg(Ty::U32);
    let v = b_.reg(Ty::U32);
    let da = b_.reg(Ty::U64);
    let db = b_.reg(Ty::U64);
    let aa = b_.reg(Ty::U32);
    let bb = b_.reg(Ty::U32);
    let d: Vec<Reg> = (0..n).map(|_| b_.reg(Ty::F32)).collect();
    b_.thread_rank(tid);
    b_.warp_id(w);
    let k0 = b_.k_u32(0);
    let k32 = b_.k_u32(32);
    let k16 = b_.k_u32(16);
    let k128 = b_.k_u32(128);
    b_.smem_addr(sa, slot, k0);
    b_.smem_addr(ba, bar, k0);
    b_.compare(CmpOp::Eq, Ty::U32, p, w, k0);
    b_.if_(p);
    b_.push(Instr::TcgenAlloc {
        dst: sa.into(),
        ncols: k32,
        cta_group: 1,
        exclusive: false,
    });
    b_.end_if();
    for (src, dst, words) in [(ag, a_s, m * k / 2), (bg, b_s, n * kb / 2)] {
        for j in 0..words.div_ceil(128) {
            let kj = b_.k_u32((j * 128) as u32);
            b_.add_u32(idx, tid, kj);
            let kw = b_.k_u32(words as u32);
            b_.compare(CmpOp::Lt, Ty::U32, p, idx, kw);
            b_.if_(p);
            b_.ld_u32(v, src, idx);
            b_.st_u32(dst, idx, v);
            b_.end_if();
        }
    }
    b_.compare(CmpOp::Eq, Ty::U32, p, tid, k0);
    b_.if_(p);
    b_.mbar_init(ba, 1);
    b_.end_if();
    b_.fence(FenceKind::MbarrierInit, Sem::Release, Scope::Cluster);
    b_.fence(
        FenceKind::ProxyAsync(Some(AddrSpace::Shared)),
        Sem::Weak,
        Scope::Cta,
    );
    b_.push(Instr::Fence {
        kind: FenceKind::Tcgen05Before,
        sem: Sem::Weak,
        scope: Scope::Cta,
    });
    b_.bar_sync(0);
    b_.push(Instr::Fence {
        kind: FenceKind::Tcgen05After,
        sem: Sem::Weak,
        scope: Scope::Cta,
    });
    b_.ld_u32(t, slot, k0);
    b_.binary(BinOp::Mul, Ty::U32, tw, w, k32);
    b_.binary(BinOp::Shl, Ty::U32, tw, tw, k16);
    b_.add_u32(tw, t, tw);
    if spec.sparse {
        let tm = b_.reg(Ty::U32);
        b_.add_u32(tm, tw, k16);
        let km = b_.k_u32(0x4444_4444);
        b_.site("tcgen_st_meta", 4);
        b_.push(Instr::TcgenSt(Box::new(TcgenStArgs {
            srcs: (0..16).map(|_| km).collect(),
            taddr: tm.into(),
            row: k0,
            col: k0,
            shape: TcShape::S32x32b,
            num: 16,
            unpack: false,
        })));
        b_.push(Instr::TcgenWait { st: true });
        b_.no_site();
        b_.push(Instr::Fence { kind: FenceKind::Tcgen05Before, sem: Sem::Weak, scope: Scope::Cta });
        b_.bar_sync(0);
        b_.push(Instr::Fence { kind: FenceKind::Tcgen05After, sem: Sem::Weak, scope: Scope::Cta });
    }
    if let Some(d0) = spec.init_d {
        let kd = b_.k_f32(d0);
        let srcs: Vec<Operand> = (0..n).map(|_| kd).collect();
        b_.site("tcgen_st_d", 1);
        b_.push(Instr::TcgenSt(Box::new(TcgenStArgs {
            srcs,
            taddr: tw.into(),
            row: k0,
            col: k0,
            shape: TcShape::S32x32b,
            num: n as u16,
            unpack: false,
        })));
        b_.push(Instr::TcgenWait { st: true });
        b_.no_site();
        b_.push(Instr::Fence {
            kind: FenceKind::Tcgen05Before,
            sem: Sem::Weak,
            scope: Scope::Cta,
        });
        b_.bar_sync(0);
        b_.push(Instr::Fence {
            kind: FenceKind::Tcgen05After,
            sem: Sem::Weak,
            scope: Scope::Cta,
        });
    }
    if spec.two_issuers {
        let k2 = b_.k_u32(2);
        b_.compare(CmpOp::Lt, Ty::U32, p, tid, k2);
    } else {
        b_.compare(CmpOp::Eq, Ty::U32, p, tid, k0);
    }
    b_.if_(p);
    let a_addr = b_.reg(Ty::U32);
    let b_addr = b_.reg(Ty::U32);
    b_.smem_addr(a_addr, a_s, k0);
    b_.smem_addr(b_addr, b_s, k0);
    let _ = (aa, bb);
    b_.smem_desc(da, a_addr, 128, (k / 8 * 128) as u32, 0);
    b_.smem_desc(db, b_addr, 128, (kb / 8 * 128) as u32, 0);
    let meta = b_.reg(Ty::U32);
    b_.add_u32(meta, t, k16);
    let idesc = numsim_oplib::tcgen05::encode::encode_dense_instr_descriptor_fields(
        "float32", "float16", "float16", m as i64, n as i64, kb as i64, false, false, 1, false,
        false, false, spec.sparse,
    )
    .expect("valid f16 idesc") as u32;
    let ki = b_.k_u32(idesc);
    let ke = b_.k_u32(spec.accumulate as u32);
    b_.site("tcgen_mma", 2);
    let k1 = b_.k_u32(1);
    let seq: &[CollectorOp] = if spec.collectors.is_empty() { &[CollectorOp::None] } else { spec.collectors };
    for (i, &collector) in seq.iter().enumerate() {
        b_.push(Instr::TcgenMma(Box::new(TcgenMmaArgs {
            kind: TcMmaKind::F16,
            cta_group: 1,
            d: t.into(),
            a: TcA::Smem(da.into()),
            b_desc: db.into(),
            idesc: ki,
            enable_input_d: if i == 0 { ke } else { k1 },
            ws: false,
            ws_b_buffer: 0,
            block_scale: None,
            scale_input_d: None,
            sparse_meta: spec.sparse.then_some(meta.into()),
            disable_output_lane: Vec::new(),
            collector_a: collector,
            collector_b: CollectorOp::None,
            ashift: false,
            lut_b: false,
            lut_b_addr: None,
            declared: None,
        })));
    }
    b_.push(Instr::TcgenCommit {
        mbar: ba.into(),
        space: AddrSpace::Shared,
        cta_group: 1,
        multicast: None,
        sync_restrict: false,
        multicast_width: None,
    });
    b_.no_site();
    b_.end_if();
    b_.mbar_wait_parity(ba, k0);
    b_.push(Instr::Fence {
        kind: FenceKind::Tcgen05After,
        sem: Sem::Weak,
        scope: Scope::Cta,
    });
    b_.site("tcgen_ld_d", 3);
    b_.push(Instr::TcgenLd(Box::new(TcgenLdArgs {
        dsts: d.clone(),
        taddr: tw.into(),
        row: k0,
        col: k0,
        shape: TcShape::S32x32b,
        num: n as u16,
        pack: false,
        red: None,
        red_abs: false,
        red_nan: false,
        spcompress: false,
    })));
    b_.push(Instr::TcgenWait { st: false });
    b_.no_site();
    let kn = b_.k_u32(n as u32);
    let base = b_.reg(Ty::U32);
    b_.binary(BinOp::Mul, Ty::U32, base, tid, kn);
    for (j, &r) in d.iter().enumerate() {
        let kj = b_.k_u32(j as u32);
        b_.add_u32(idx, base, kj);
        b_.st(Ty::F32, out, idx, r);
    }
    b_.push(Instr::Fence {
        kind: FenceKind::Tcgen05Before,
        sem: Sem::Weak,
        scope: Scope::Cta,
    });
    b_.bar_sync(0);
    b_.compare(CmpOp::Eq, Ty::U32, p, w, k0);
    b_.if_(p);
    b_.push(Instr::TcgenDealloc {
        taddr: t.into(),
        ncols: k32,
        cta_group: 1,
        exclusive: false,
    });
    b_.push(Instr::TcgenRelinquish { cta_group: 1 });
    b_.end_if();
    let _ = k128;
    b_.exit();
    let words = |bytes: Vec<u8>| {
        u32_buf(
            bytes
                .chunks(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect::<Vec<_>>(),
        )
    };
    scenario(
        "tcgen_mma_f16",
        bld.build_module(),
        inputs(vec![
            ("a", words(kmajor_core_bytes(m, k, a))),
            ("b", words(kmajor_core_bytes(n, kb, b))),
            ("out", f32_buf(vec![0.0; m * n])),
        ]),
    )
}

pub fn tcgen_mma_f16_default() -> Scenario {
    let f16 = numsim_oplib::scalar::cuda_f32_to_fp16_bits;
    let a: Vec<u16> = (0..MMA_M * MMA_K)
        .map(|i| f16(((i / MMA_K + i % MMA_K) % 5) as f32 - 2.0))
        .collect();
    let b: Vec<u16> = (0..MMA_N * MMA_K)
        .map(|i| f16(((3 * (i / MMA_K) + i % MMA_K) % 4) as f32 - 1.0))
        .collect();
    tcgen_mma_f16(
        MmaSpec {
            accumulate: true,
            init_d: Some(1.0),
            two_issuers: false,
            collectors: &[],
            sparse: false,
        },
        &a,
        &b,
    )
}

pub fn tcgen_mma_sparse() -> Scenario {
    let f16 = numsim_oplib::scalar::cuda_f32_to_fp16_bits;
    let a: Vec<u16> = (0..MMA_M * MMA_K).map(|i| f16((i % 3) as f32 - 1.0)).collect();
    let b: Vec<u16> = (0..MMA_N * 2 * MMA_K).map(|i| f16((i % 5) as f32 - 2.0)).collect();
    let mut s = tcgen_mma_f16(MmaSpec { accumulate: true, init_d: Some(1.0), two_issuers: false, collectors: &[], sparse: true }, &a, &b);
    s.name = "tcgen_mma_sparse";
    s
}

/// Not in [`all`]: racecheck's first-use declaration value is pending.
pub fn first_use_wait(hb: bool) -> Scenario {
    let mut b = ProgramBuilder::new("first_use_wait", 32);
    b.grid(2, 1, 1);
    let w = b.global("w", Dtype::U32);
    let data = b.global("data", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let cta = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let wa = b.reg(Ty::U64);
    let got = b.reg(Ty::U32);
    let v = b.reg(Ty::U32);
    let arg = b.reg(Ty::U32);
    let res = b.reg(Ty::PRED);
    b.read_special(cta, SpecialReg::CtaLinear);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k5 = b.k_u32(5);
    let k7 = b.k_u32(7);
    b.addr_of(wa, w, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.compare(CmpOp::Eq, Ty::U32, p, cta, k0);
    b.if_(p);
    b.site("data_store", 1);
    b.st_u32(data, k0, k5);
    b.site("w_publish", 2);
    b.push(Instr::Store { ty: Ty::U32, buf: w, offset: k0, value: k7, sem: if hb { Sem::Release } else { Sem::Weak }, scope: Scope::Gpu, mods: MemMods::default() });
    b.no_site();
    b.else_();
    b.site("wait_until", 3);
    let placeholder = b.push(Instr::Nop);
    b.site("data_load", 4);
    b.ld_u32(v, data, k0);
    b.no_site();
    b.add_u32(v, v, got);
    b.st_u32(out, k0, v);
    b.end_if();
    b.end_if();
    b.exit();
    let mut prog = b.build();
    let start = Pc(prog.code.len() as u32);
    prog.code.push(Instr::Compare { op: CmpOp::Eq, ty: Ty::U32, dst: res, a: arg.into(), b: k7 });
    prog.code_sites.push(crate::site::SiteId::NONE);
    prog.preds.push(PredProgram { arg, start, end: Pc(start.0 + 1), result: res, reads_memory: false });
    prog.code[placeholder.0 as usize] =
        Instr::WaitUntil { dst: got, addr: wa.into(), ty: Ty::U32, space: AddrSpace::Generic, sem: Sem::Acquire, scope: Scope::Gpu, pred: PredId(0), captures: vec![], comparison: None };
    prog.validate().expect("valid");
    let mut s = scenario("first_use_wait", Module::new(vec![prog]), inputs(vec![("w", u32_buf([0])), ("data", u32_buf([0])), ("out", u32_buf([0]))]));
    s.config.loop_budget = 1 << 40;
    s
}

pub fn clc_task_steal() -> Scenario {
    let mut b = ProgramBuilder::new("clc_task_steal", 32);
    b.grid(4, 1, 1);
    let out = b.global("out", Dtype::U32);
    let resp = b.shared("resp", Dtype::U32, 4);
    let bar = b.shared("bar", Dtype::U64, 1);
    let lane = b.reg(Ty::U32);
    let cta = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let ra = b.reg(Ty::U32);
    let ba = b.reg(Ty::U32);
    let ph = b.reg(Ty::U32);
    let word = b.reg(Ty::U32);
    let tag = b.reg(Ty::U32);
    b.lane_id(lane);
    b.read_special(cta, SpecialReg::CtaLinear);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k16 = b.k_u32(16);
    let k100 = b.k_u32(100);
    let kmax = b.k_u32(u32::MAX);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.st_u32(out, cta, k1);
    b.smem_addr(ra, resp, k0);
    b.smem_addr(ba, bar, k0);
    b.mbar_init(ba, 1);
    b.fence(FenceKind::MbarrierInit, Sem::Release, Scope::Cluster);
    b.mov(ph, k0);
    b.add_u32(tag, cta, k100);
    b.loop_begin();
    b.loop_if(p);
    b.push(Instr::MbarArrive(MbarArriveArgs {
        mbar: ba.into(),
        space: AddrSpace::Shared,
        count: None,
        expect_tx: Some(k16),
        drop: false,
        no_complete: false,
        sem: Sem::Release,
        scope: Scope::Cta,
        multicast: None,
        state: None,
    }));
    // The previous response was read through the generic proxy; the next
    // try_cancel writes it through the async proxy.
    b.fence(FenceKind::ProxyAsync(Some(AddrSpace::Shared)), Sem::Weak, Scope::Cta);
    b.site("clc_try_cancel", 1);
    b.push(Instr::ClcTryCancel { resp: ra.into(), mbar: ba.into(), multicast: false });
    b.no_site();
    b.mbar_wait_parity(ba, ph);
    b.binary(BinOp::Xor, Ty::U32, ph, ph, k1);
    b.ld_u32(word, resp, k0);
    let done = b.reg(Ty::PRED);
    b.compare(CmpOp::Eq, Ty::U32, done, word, kmax);
    b.if_(done);
    b.break_();
    b.end_if();
    b.st_u32(out, word, tag);
    b.loop_end();
    b.end_if();
    b.exit();
    let mut s = scenario("clc_task_steal", b.build_module(), inputs(vec![("out", u32_buf([0; 4]))]));
    s.config.subset = Some(vec![0, 1]);
    s
}

/// Without `valid`, the middle MMA has no collector qualifier (PTX default
/// `::discard`), so the later use is an error.
pub fn tcgen_mma_collectors(valid: bool) -> Scenario {
    let f16 = numsim_oplib::scalar::cuda_f32_to_fp16_bits;
    let a: Vec<u16> = (0..MMA_M * MMA_K).map(|i| f16((i % 3) as f32 - 1.0)).collect();
    let b: Vec<u16> = (0..MMA_N * MMA_K).map(|i| f16((i % 5) as f32 - 2.0)).collect();
    let collectors: &'static [CollectorOp] = if valid {
        &[CollectorOp::Fill, CollectorOp::Use, CollectorOp::LastUse]
    } else {
        &[CollectorOp::Fill, CollectorOp::None, CollectorOp::LastUse]
    };
    let mut s = tcgen_mma_f16(MmaSpec { accumulate: false, init_d: None, two_issuers: false, collectors, sparse: false }, &a, &b);
    s.name = if valid { "tcgen_mma_collectors" } else { "tcgen_mma_collectors_discarded" };
    s
}

pub fn addr_of_vector_buffer() -> Scenario {
    let mut b = ProgramBuilder::new("addr_of_vector_buffer", 32);
    let v = b.global("v", Dtype::U32);
    let dist = b.global("dist", Dtype::U32);
    let val = b.global("val", Dtype::U32);
    let lane = b.reg(Ty::U32);
    let g = b.reg(Ty::U64);
    let g0 = b.reg(Ty::U64);
    let d64 = b.reg(Ty::U64);
    let d = b.reg(Ty::U32);
    let x = b.reg(Ty::U32);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    b.addr_of(g, v, lane);
    b.addr_of(g0, v, k0);
    b.binary(BinOp::Sub, Ty::U64, d64, g, g0);
    b.cast(Ty::U64, Ty::U32, d, d64);
    b.st_u32(dist, lane, d);
    b.push(Instr::LoadAddr { ty: Ty::U32, dst: x, addr: g.into(), space: AddrSpace::Generic, sem: Sem::Weak, scope: Scope::Cta, mods: MemMods::default() });
    b.st_u32(val, lane, x);
    b.exit();
    let mut prog = b.build();
    prog.buffers[v.0 as usize].dtype = Ty::vector(Dtype::U32, 4);
    scenario(
        "addr_of_vector_buffer",
        Module::new(vec![prog]),
        inputs(vec![("v", u32_buf(100..132)), ("dist", u32_buf([0; 32])), ("val", u32_buf([0; 32]))]),
    )
}

pub fn unbound_integer_load(past_end: bool) -> Scenario {
    let mut b = ProgramBuilder::new("unbound_integer_load", 32);
    let data = b.global("data", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let g = b.reg(Ty::U64);
    let v = b.reg(Ty::U32);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    if past_end {
        let k48 = b.k_u32(48);
        b.addr_of(g, data, k48);
    } else {
        let far = b.konst(Ty::U64, 0x0000_5000_0000_0000);
        b.mov(g, far);
    }
    b.push(Instr::LoadAddr { ty: Ty::U32, dst: v, addr: g.into(), space: AddrSpace::Global, sem: Sem::Weak, scope: Scope::Cta, mods: MemMods::default() });
    b.st_u32(out, k0, v);
    b.end_if();
    b.exit();
    scenario("unbound_integer_load", b.build_module(), inputs(vec![("data", u32_buf([0; 32])), ("out", u32_buf([0]))]))
}

pub const TMA_ROWS: u32 = 8;
pub const TMA_COLS: u32 = 16;
pub const TMA_BOX_ROWS: u32 = 4;

pub fn tma_load() -> Scenario {
    tma_load_tx(0)
}

pub fn tma_under_delivery_full_warp() -> Scenario {
    tma_load_tx(4)
}

fn tma_load_tx(extra: u32) -> Scenario {
    let mut b = ProgramBuilder::new("tma_load", 32);
    let _src = b.global("src", Dtype::F32);
    let out = b.global("out", Dtype::F32);
    let bar = b.shared("bar", Dtype::U64, 1);
    let boxes = b.shared("boxes", Dtype::F32, 2 * (TMA_BOX_ROWS * TMA_COLS) as u64);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let barr = b.reg(Ty::U32);
    let s0 = b.reg(Ty::U32);
    let s1 = b.reg(Ty::U32);
    let tmap = b.reg(Ty::U64);
    let idx = b.reg(Ty::U32);
    let v = b.reg(Ty::F32);
    let j = b.reg(Ty::U32);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let box_elems = TMA_BOX_ROWS * TMA_COLS;
    let kbox = b.k_u32(box_elems);
    b.smem_addr(barr, bar, k0);
    b.smem_addr(s0, boxes, k0);
    b.smem_addr(s1, boxes, kbox);
    let tmap_pc = b.push(Instr::Nop);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.mbar_init(barr, 1);
    b.end_if();
    b.fence(FenceKind::MbarrierInit, Sem::Release, Scope::Cluster);
    let full = b.k_u32(u32::MAX);
    let e = b.reg(Ty::PRED);
    b.push(Instr::Elect { dst_pred: e, dst_lane: None, membermask: full });
    b.if_(e);
    let ktx = b.k_u32(2 * box_elems * 4 + extra);
    b.push(Instr::MbarArrive(MbarArriveArgs {
        mbar: barr.into(),
        space: AddrSpace::Shared,
        count: None,
        expect_tx: Some(ktx),
        drop: false,
        no_complete: false,
        sem: Sem::Release,
        scope: Scope::Cta,
        multicast: None,
        state: None,
    }));
    for (row, smem) in [(2, s0), (6, s1)] {
        let kr = b.k_i32(row);
        let kc = b.k_i32(0);
        b.site("tma", 1 + row as u32);
        b.push(Instr::Tma(Box::new(TmaArgs {
            dir: TmaDir::Load,
            mode: TmaMode::Tile,
            tmap: tmap.into(),
            tmap_space: AddrSpace::Generic,
            coords: vec![kc, kr],
            im2col_offsets: vec![],
            smem: smem.into(),
            smem_space: AddrSpace::SharedCluster,
            completion: BulkCompletion::Mbarrier { mbar: barr.into(), space: AddrSpace::Shared },
            multicast: None,
            cta_group: 0,
            overrides: vec![],
            report: None,
            mods: MemMods::default(),
        })));
    }
    b.no_site();
    b.end_if();
    b.mbar_wait_parity(barr, k0);
    let k1 = b.k_u32(1);
    let k4 = b.k_u32(4);
    let k32 = b.k_u32(32);
    b.mov(j, k0);
    b.loop_begin();
    b.compare(CmpOp::Lt, Ty::U32, p, j, k4);
    b.loop_if(p);
    b.mul(Ty::U32, idx, j, k32);
    b.add_u32(idx, idx, lane);
    b.ld_f32(v, boxes, idx);
    b.st_f32(out, idx, v);
    b.add_u32(j, j, k1);
    b.loop_end();
    b.exit();
    let mut prog = b.build();
    mark_elect(&mut prog, e);
    let pid = ParamId(prog.host_abi.len() as u32);
    let buf = Buf(prog.buffers.len() as u32);
    prog.buffers.push(BufferDecl {
        name: "tmap".into(),
        space: crate::arena::Space::Param,
        dtype: Ty::U8,
        shape: vec![DimExpr::Const(128)],
        strides: vec![],
        param_slot: Some(pid),
        base: 0,
        byte_len: Some(DimExpr::Const(128)),
        align: 64,
        view_of: None,
        sync_words: false,
        address: None,
        base_reg: None,
    });
    prog.host_abi.push(ParamSlot {
        name: "tmap".into(),
        local_name: "tmap".into(),
        aliases: vec![],
        kind: ParamKind::TensorMap,
        dtype: None,
        shape: vec![],
        tensor_map: None,
        implicit_base: None,
        buf: Some(buf),
    });
    let kz = match k0 {
        Operand::Const(c) => c,
        _ => unreachable!(),
    };
    prog.code[tmap_pc.0 as usize] = Instr::AddrOf { dst: tmap, buf, offset: Operand::Const(kz) };
    prog.validate().expect("valid");
    let desc = crate::semantics::TensorMapDesc {
        global_address: 0,
        rank: 2,
        elem: Some(Dtype::F32),
        global_dim: [TMA_COLS as u64, TMA_ROWS as u64, 1, 1, 1],
        global_stride: [TMA_COLS as u64 * 4, 0, 0, 0, 0],
        box_dim: [TMA_COLS, TMA_BOX_ROWS, 1, 1, 1],
        element_stride: [1; 5],
        ..Default::default()
    };
    scenario(
        "tma_load",
        Module::new(vec![prog]),
        inputs(vec![
            ("src", f32_buf((0..TMA_ROWS * TMA_COLS).map(|i| ((i / TMA_COLS) * 100 + i % TMA_COLS) as f32))),
            ("out", f32_buf(vec![-1.0; (2 * box_elems) as usize])),
            ("tmap", ArgValue::TensorMapOf { base: "src".into(), offset: 0, desc }),
        ]),
    )
}

pub fn copy_report() -> Scenario {
    let mut gbv: Vec<u32> = (0..32).collect();
    gbv[5] = 0x00ff_0000;
    copy_report_with(ReportMode::PerElementFf, gbv)
}

/// `.per_16bytes` samples the first 32-bit element of each 16-byte chunk:
/// `gb[5]` is not sampled, `gb[8]` (first of chunk 2) is.
pub fn copy_report_16(sampled: bool) -> Scenario {
    let mut gbv: Vec<u32> = (0..32).collect();
    gbv[5] = 0x8000_0000;
    if sampled {
        gbv[8] = 0x8000_0000;
    }
    copy_report_with(ReportMode::Per16BytesPattern { pattern: 0x8000_0000, bits: 32 }, gbv)
}

fn copy_report_with(mode: ReportMode, gbv: Vec<u32>) -> Scenario {
    let mut b = ProgramBuilder::new("copy_report", 32);
    let ga = b.global("ga", Dtype::U32);
    let gb = b.global("gb", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let bar = b.shared("bar", Dtype::U64, 1);
    let data = b.shared("data", Dtype::U32, 32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let e = b.reg(Ty::PRED);
    let ready = b.reg(Ty::PRED);
    let rep = b.reg(Ty::PRED);
    let repv = b.reg(Ty::U8);
    let barr = b.reg(Ty::U32);
    let daddr = b.reg(Ty::U32);
    let g = b.reg(Ty::U64);
    let v = b.reg(Ty::U32);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    b.smem_addr(barr, bar, k0);
    b.smem_addr(daddr, data, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.push(Instr::MbarInit { mbar: barr.into(), space: AddrSpace::Shared, count: k1, layout_v1: true });
    b.end_if();
    b.fence(FenceKind::MbarrierInit, Sem::Release, Scope::Cluster);
    let full = b.k_u32(u32::MAX);
    let k128 = b.k_u32(128);
    for (phase, src) in [(0u32, ga), (1, gb)] {
        b.push(Instr::Elect { dst_pred: e, dst_lane: None, membermask: full });
        b.if_(e);
        b.push(Instr::MbarArrive(MbarArriveArgs {
            mbar: barr.into(),
            space: AddrSpace::Shared,
            count: None,
            expect_tx: Some(k128),
            drop: false,
            no_complete: false,
            sem: Sem::Release,
            scope: Scope::Cta,
            multicast: None,
            state: None,
        }));
        b.addr_of(g, src, k0);
        b.site("report_copy", 1 + phase);
        b.push(Instr::BulkCopy(BulkCopyArgs {
            dst: daddr.into(),
            dst_space: AddrSpace::SharedCluster,
            src: g.into(),
            src_space: AddrSpace::Global,
            size: k128,
            completion: BulkCompletion::Mbarrier { mbar: barr.into(), space: AddrSpace::Shared },
            multicast: None,
            reduce: None,
            byte_mask: None,
            ignore_oob: None,
            report: Some(mode),
            mods: MemMods::default(),
        }));
        b.no_site();
        b.end_if();
        let kp = b.k_u32(phase);
        b.mbar_wait_parity(barr, kp);
        b.push(Instr::MbarTestWait {
            kind: WaitKind::Try,
            mbar: barr.into(),
            space: AddrSpace::Shared,
            phase: PhaseArg::Parity(kp),
            sem: Sem::Acquire,
            scope: Scope::Cta,
            dst: Some(ready),
            report: Some(rep),
            report_value: Some(repv),
        });
        b.if_(p);
        b.cast(Ty::PRED, Ty::U32, v, rep);
        b.st_u32(out, kp, v);
        b.end_if();
        // Every lane reads the data before the next phase reuses it; the
        // async-proxy overwrite needs the generic reads fenced.
        b.ld_u32(v, data, lane);
        b.fence(FenceKind::ProxyAsync(Some(AddrSpace::Shared)), Sem::Weak, Scope::Cta);
        b.push(Instr::WarpSync { membermask: full });
    }
    b.exit();
    let mut prog = b.build();
    mark_elect(&mut prog, e);
    scenario(
        "copy_report",
        Module::new(vec![prog]),
        inputs(vec![("ga", u32_buf(0..32)), ("gb", u32_buf(gbv)), ("out", u32_buf([7, 7]))]),
    )
}

pub fn divergent_syncwarp() -> Scenario {
    let mut b = ProgramBuilder::new("divergent_syncwarp", 32);
    let out = b.global("out", Dtype::U32);
    let sm = b.shared("s", Dtype::U32, 32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let v = b.reg(Ty::U32);
    let o = b.reg(Ty::U32);
    let x = b.reg(Ty::U32);
    b.lane_id(lane);
    let k16 = b.k_u32(16);
    let k10 = b.k_u32(10);
    let full = b.k_u32(u32::MAX);
    b.compare(CmpOp::Lt, Ty::U32, p, lane, k16);
    b.if_(p);
    for arm in 0..2 {
        if arm == 1 {
            b.else_();
        }
        b.mul(Ty::U32, v, lane, k10);
        b.st_u32(sm, lane, v);
        b.site("syncwarp", 1 + arm);
        b.push(Instr::WarpSync { membermask: full });
        b.no_site();
        b.binary(BinOp::Xor, Ty::U32, o, lane, k16);
        b.ld_u32(x, sm, o);
    }
    b.end_if();
    b.st_u32(out, lane, x);
    b.exit();
    scenario("divergent_syncwarp", b.build_module(), inputs(vec![("out", u32_buf([0; 32]))]))
}

pub const MOE_EXPERTS: u32 = 8;

pub fn moe_synthetic(ctas: u32, iters: u32) -> Scenario {
    let threads = 256u32;
    let mut b = ProgramBuilder::new("moe_synthetic", threads);
    b.grid(ctas, 1, 1);
    let x_in = b.global("tokens", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let counts = b.global("counts", Dtype::U32);
    let sm = b.shared("s", Dtype::U32, threads as u64);
    let tid = b.reg(Ty::U32);
    let cta = b.reg(Ty::U32);
    let gi = b.reg(Ty::U32);
    let acc = b.reg(Ty::U32);
    let x = b.reg(Ty::U32);
    let nb = b.reg(Ty::U32);
    let ni = b.reg(Ty::U32);
    let k = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let lane = b.reg(Ty::U32);
    let expert = b.reg(Ty::U32);
    let ca = b.reg(Ty::U64);
    b.thread_rank(tid);
    b.lane_id(lane);
    b.read_special(cta, SpecialReg::CtaLinear);
    let kt = b.k_u32(threads);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k3 = b.k_u32(3);
    let kmask = b.k_u32(threads - 1);
    let kn = b.k_u32(iters);
    let ke = b.k_u32(MOE_EXPERTS);
    b.mul(Ty::U32, gi, cta, kt);
    b.add_u32(gi, gi, tid);
    b.mov(acc, tid);
    b.add_u32(ni, tid, k1);
    b.binary(BinOp::And, Ty::U32, ni, ni, kmask);
    b.mov(k, k0);
    b.site("moe_loop", 1);
    b.loop_begin();
    b.no_site();
    b.compare(CmpOp::Lt, Ty::U32, p, k, kn);
    b.loop_if(p);
    b.ld_u32(x, x_in, gi);
    b.mul(Ty::U32, acc, acc, k3);
    b.add_u32(acc, acc, x);
    b.add_u32(acc, acc, k);
    b.st_u32(sm, tid, acc);
    b.bar_sync(0);
    b.ld_u32(nb, sm, ni);
    b.add_u32(acc, acc, nb);
    b.bar_sync(0);
    b.add_u32(k, k, k1);
    b.loop_end();
    b.st_u32(out, gi, acc);
    b.binary(BinOp::Mod, Ty::U32, expert, cta, ke);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.addr_of(ca, counts, expert);
    b.site("expert_count", 2);
    b.red_add(Ty::U32, ca, k1);
    b.end_if();
    b.exit();
    let n = (ctas * threads) as usize;
    let mut s = scenario(
        "moe_synthetic",
        b.build_module(),
        inputs(vec![
            ("tokens", u32_buf((0..n as u32).map(|i| i.wrapping_mul(2654435761) >> 7))),
            ("out", u32_buf(vec![0; n])),
            ("counts", u32_buf(vec![0; MOE_EXPERTS as usize])),
        ]),
    );
    s.config.completions = CompletionPolicy::Eager;
    s
}

pub fn moe_expected(ctas: u32, iters: u32) -> (Vec<u32>, Vec<u32>) {
    let t = 256usize;
    let mut out = vec![0u32; ctas as usize * t];
    let mut counts = vec![0u32; MOE_EXPERTS as usize];
    for c in 0..ctas as usize {
        let mut acc: Vec<u32> = (0..t as u32).collect();
        for k in 0..iters {
            let mut s = vec![0u32; t];
            for i in 0..t {
                let x = ((c * t + i) as u32).wrapping_mul(2654435761) >> 7;
                acc[i] = acc[i].wrapping_mul(3).wrapping_add(x).wrapping_add(k);
                s[i] = acc[i];
            }
            for i in 0..t {
                acc[i] = acc[i].wrapping_add(s[(i + 1) & (t - 1)]);
            }
        }
        out[c * t..(c + 1) * t].copy_from_slice(&acc);
        counts[c % MOE_EXPERTS as usize] += 8; // lane 0 of each of 8 warps
    }
    (out, counts)
}

pub fn matrix_roundtrip() -> Scenario {
    let mut b = ProgramBuilder::new("matrix_roundtrip", 32);
    let input = b.global("input", Dtype::U16);
    let out_ld = b.global("out_ld", Dtype::U32);
    let out_ldt = b.global("out_ldt", Dtype::U32);
    let out_st = b.global("out_st", Dtype::U16);
    let a = b.shared("a", Dtype::U16, 256);
    let c = b.shared("c", Dtype::U16, 256);
    let lane = b.reg(Ty::U32);
    let i = b.reg(Ty::U32);
    let v = b.reg(Ty::U16);
    let row = b.reg(Ty::U32);
    let ra = b.reg(Ty::U32);
    let rc = b.reg(Ty::U32);
    let frag: Vec<Reg> = (0..4).map(|_| b.reg(Ty::U32)).collect();
    let fragt: Vec<Reg> = (0..4).map(|_| b.reg(Ty::U32)).collect();
    let p = b.reg(Ty::PRED);
    let j = b.reg(Ty::U32);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k4 = b.k_u32(4);
    let k8 = b.k_u32(8);
    let k32 = b.k_u32(32);
    b.mov(j, k0);
    b.loop_begin();
    b.compare(CmpOp::Lt, Ty::U32, p, j, k8);
    b.loop_if(p);
    b.mul(Ty::U32, i, j, k32);
    b.add_u32(i, i, lane);
    b.ld(Ty::U16, v, input, i);
    b.st(Ty::U16, a, i, v);
    b.add_u32(j, j, k1);
    b.loop_end();
    let full = b.k_u32(u32::MAX);
    b.push(Instr::WarpSync { membermask: full });
    // Lane l provides row (l % 8) of matrix (l / 8): element 8 * l.
    b.mul(Ty::U32, row, lane, k8);
    b.smem_addr(ra, a, row);
    b.smem_addr(rc, c, row);
    b.site("ldmatrix", 1);
    b.push(Instr::LdMatrix { dsts: frag.clone(), addr: ra.into(), space: AddrSpace::Shared, shape: MatrixShape::M8N8, num: 4, trans: false, fmt: MatrixFmt::B16 });
    b.push(Instr::LdMatrix { dsts: fragt.clone(), addr: ra.into(), space: AddrSpace::Shared, shape: MatrixShape::M8N8, num: 4, trans: true, fmt: MatrixFmt::B16 });
    b.site("stmatrix", 2);
    b.push(Instr::StMatrix { srcs: frag.iter().map(|&r| r.into()).collect(), addr: rc.into(), space: AddrSpace::Shared, shape: MatrixShape::M8N8, num: 4, trans: false });
    b.no_site();
    for (k, (&f, &ft)) in frag.iter().zip(&fragt).enumerate() {
        let kk = b.k_u32(k as u32);
        b.mul(Ty::U32, i, lane, k4);
        b.add_u32(i, i, kk);
        b.st_u32(out_ld, i, f);
        b.st_u32(out_ldt, i, ft);
    }
    b.push(Instr::WarpSync { membermask: full });
    b.mov(j, k0);
    b.loop_begin();
    b.compare(CmpOp::Lt, Ty::U32, p, j, k8);
    b.loop_if(p);
    b.mul(Ty::U32, i, j, k32);
    b.add_u32(i, i, lane);
    b.ld(Ty::U16, v, c, i);
    b.st(Ty::U16, out_st, i, v);
    b.add_u32(j, j, k1);
    b.loop_end();
    b.exit();
    let u16_buf = |v: Vec<u16>| ArgValue::Buffer { bytes: v.into_iter().flat_map(|x| x.to_le_bytes()).collect(), valid: None };
    scenario(
        "matrix_roundtrip",
        b.build_module(),
        inputs(vec![
            ("input", u16_buf((0..256).map(|x| (x * 7 + 1) as u16).collect())),
            ("out_ld", u32_buf([0; 128])),
            ("out_ldt", u32_buf([0; 128])),
            ("out_st", u16_buf(vec![0; 256])),
        ]),
    )
}

/// LBO 128 B, SBO 256 B, no swizzle.
pub const TCGEN_CP_SDESC: u64 = (8u64 << 16) | (16u64 << 32) | (1u64 << 46);

pub fn tcgen_cp_ld() -> Scenario {
    tcgen_cp_ld_with(false)
}

/// A commit tracks every prior in-flight tcgen05 op of the thread, not only
/// those since its last commit, so with `double_commit` `bar2` must not
/// complete before the copy lands.
pub fn tcgen_cp_ld_with(double_commit: bool) -> Scenario {
    let mut b = ProgramBuilder::new("tcgen_cp_ld", 128);
    let input = b.global("input", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let src = b.shared("src", Dtype::U32, 1024);
    let bar = b.shared("bar", Dtype::U64, 1);
    let bar2 = b.shared("bar2", Dtype::U64, 1);
    let barr2 = b.reg(Ty::U32);
    let slot = b.shared("taddr", Dtype::U32, 1);
    let tid = b.reg(Ty::U32);
    let w = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let i = b.reg(Ty::U32);
    let v = b.reg(Ty::U32);
    let j = b.reg(Ty::U32);
    let sa = b.reg(Ty::U32);
    let barr = b.reg(Ty::U32);
    let t = b.reg(Ty::U32);
    let t2 = b.reg(Ty::U32);
    let lb = b.reg(Ty::U32);
    let dst: Vec<Reg> = (0..8).map(|_| b.reg(Ty::U32)).collect();
    b.thread_rank(tid);
    b.warp_id(w);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k8 = b.k_u32(8);
    let k16 = b.k_u32(16);
    let k32 = b.k_u32(32);
    let k128 = b.k_u32(128);
    b.mov(j, k0);
    b.loop_begin();
    b.compare(CmpOp::Lt, Ty::U32, p, j, k8);
    b.loop_if(p);
    b.mul(Ty::U32, i, j, k128);
    b.add_u32(i, i, tid);
    b.ld_u32(v, input, i);
    b.st_u32(src, i, v);
    b.add_u32(j, j, k1);
    b.loop_end();
    b.smem_addr(sa, slot, k0);
    b.smem_addr(barr, bar, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, w, k0);
    b.if_(p);
    b.push(Instr::TcgenAlloc { dst: sa.into(), ncols: k32, cta_group: 1, exclusive: false });
    b.end_if();
    b.compare(CmpOp::Eq, Ty::U32, p, tid, k0);
    b.smem_addr(barr2, bar2, k0);
    b.if_(p);
    b.mbar_init(barr, 1);
    b.mbar_init(barr2, 1);
    b.end_if();
    b.fence(FenceKind::MbarrierInit, Sem::Release, Scope::Cluster);
    b.fence(FenceKind::ProxyAsync(Some(AddrSpace::Shared)), Sem::Weak, Scope::Cta);
    b.fence(FenceKind::Tcgen05Before, Sem::Weak, Scope::Cta);
    b.bar_sync(0);
    b.fence(FenceKind::Tcgen05After, Sem::Weak, Scope::Cta);
    b.ld_u32(t, slot, k0);
    b.if_(p);
    let kdesc = b.konst(Ty::U64, TCGEN_CP_SDESC as u128);
    b.site("tcgen_cp", 1);
    b.push(Instr::TcgenCp(TcgenCpArgs {
        taddr: t.into(),
        row: k0,
        col: k0,
        sdesc: kdesc,
        rows: 128,
        bits: 256,
        multicast: 0,
        decompress_bits: 0,
        cta_group: 1,
    }));
    b.push(Instr::TcgenCommit { mbar: barr.into(), space: AddrSpace::Shared, cta_group: 1, multicast: None, sync_restrict: false, multicast_width: None });
    if double_commit {
        b.site("second_commit", 3);
        b.push(Instr::TcgenCommit { mbar: barr2.into(), space: AddrSpace::Shared, cta_group: 1, multicast: None, sync_restrict: false, multicast_width: None });
    }
    b.no_site();
    b.end_if();
    b.mbar_wait_parity(if double_commit { barr2 } else { barr }, k0);
    b.fence(FenceKind::Tcgen05After, Sem::Weak, Scope::Cta);
    b.mul(Ty::U32, lb, w, k32);
    b.binary(BinOp::Shl, Ty::U32, lb, lb, k16);
    b.add_u32(t2, t, lb);
    b.site("tcgen_ld", 2);
    b.push(Instr::TcgenLd(Box::new(TcgenLdArgs {
        dsts: dst.clone(),
        taddr: t2.into(),
        row: k0,
        col: k0,
        shape: TcShape::S32x32b,
        num: 8,
        pack: false,
        red: None,
        red_abs: false,
        red_nan: false,
        spcompress: false,
    })));
    b.push(Instr::TcgenWait { st: false });
    b.no_site();
    for (k, &d) in dst.iter().enumerate() {
        let kk = b.k_u32(k as u32);
        b.mul(Ty::U32, i, tid, k8);
        b.add_u32(i, i, kk);
        b.st_u32(out, i, d);
    }
    b.fence(FenceKind::Tcgen05Before, Sem::Weak, Scope::Cta);
    b.bar_sync(0);
    b.compare(CmpOp::Eq, Ty::U32, p, w, k0);
    b.if_(p);
    b.push(Instr::TcgenDealloc { taddr: t.into(), ncols: k32, cta_group: 1, exclusive: false });
    b.end_if();
    b.exit();
    scenario(
        if double_commit { "tcgen_cp_double_commit" } else { "tcgen_cp_ld" },
        b.build_module(),
        inputs(vec![("input", u32_buf((0..1024).map(|x| x * 3 + 7))), ("out", u32_buf(vec![0; 1024]))]),
    )
}

fn elect_if(b: &mut ProgramBuilder, e: Reg) {
    let full = b.k_u32(u32::MAX);
    b.push(Instr::Elect { dst_pred: e, dst_lane: None, membermask: full });
    b.if_(e);
}

pub fn bulk_masked_copy() -> Scenario {
    let mut b = ProgramBuilder::new("bulk_masked_copy", 32);
    let input = b.global("input", Dtype::U8);
    let out = b.global("out", Dtype::U8);
    let bar = b.shared("bar", Dtype::U64, 1);
    let blk = b.shared("blk", Dtype::U8, 64);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let e = b.reg(Ty::PRED);
    let barr = b.reg(Ty::U32);
    let da = b.reg(Ty::U32);
    let g = b.reg(Ty::U64);
    let i = b.reg(Ty::U32);
    let v = b.reg(Ty::U8);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k2 = b.k_u32(2);
    let k32 = b.k_u32(32);
    let kee = b.konst(Ty::U8, 0xee);
    for half in [k0, k32] {
        b.add_u32(i, lane, half);
        b.st(Ty::U8, blk, i, kee);
    }
    b.smem_addr(barr, bar, k0);
    b.smem_addr(da, blk, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.mbar_init(barr, 1);
    b.end_if();
    b.fence(FenceKind::MbarrierInit, Sem::Release, Scope::Cluster);
    b.fence(FenceKind::ProxyAsync(Some(AddrSpace::Shared)), Sem::Weak, Scope::Cta);
    let full = b.k_u32(u32::MAX);
    b.push(Instr::WarpSync { membermask: full });
    elect_if(&mut b, e);
    let k64 = b.k_u32(64);
    b.push(Instr::MbarArrive(MbarArriveArgs {
        mbar: barr.into(),
        space: AddrSpace::Shared,
        count: None,
        expect_tx: Some(k64),
        drop: false,
        no_complete: false,
        sem: Sem::Release,
        scope: Scope::Cta,
        multicast: None,
        state: None,
    }));
    b.addr_of(g, input, k0);
    let mask = b.k_u32(0x00ff);
    let k4 = b.k_u32(4);
    let k8 = b.k_u32(8);
    b.site("masked_bulk", 1);
    b.push(Instr::BulkCopy(BulkCopyArgs {
        dst: da.into(),
        dst_space: AddrSpace::SharedCluster,
        src: g.into(),
        src_space: AddrSpace::Global,
        size: k64,
        completion: BulkCompletion::Mbarrier { mbar: barr.into(), space: AddrSpace::Shared },
        multicast: None,
        reduce: None,
        byte_mask: Some(mask),
        ignore_oob: Some(IgnoreOob { ignore_bytes_left: Some(k4), ignore_bytes_right: Some(k8) }),
        report: None,
        mods: MemMods::default(),
    }));
    b.no_site();
    b.end_if();
    b.mbar_wait_parity(barr, k0);
    for half in [k0, k32] {
        b.add_u32(i, lane, half);
        b.ld(Ty::U8, v, blk, i);
        b.st(Ty::U8, out, i, v);
    }
    let _ = (k1, k2);
    let mut prog = b.build();
    mark_elect(&mut prog, e);
    scenario(
        "bulk_masked_copy",
        Module::new(vec![prog]),
        inputs(vec![
            ("input", ArgValue::Buffer { bytes: (0..64).map(|x| x as u8 + 1).collect(), valid: None }),
            ("out", ArgValue::Buffer { bytes: vec![0; 64], valid: None }),
        ]),
    )
}

pub fn bulk_masked_expected() -> Vec<u8> {
    // Masked-in bytes: copied inside the `.ignore_oob` window, zero (and
    // uninitialized) on its ignored edges; masked-off bytes keep the prefill.
    (0..64usize)
        .map(|i| match (i % 16 < 8, (4..56).contains(&i)) {
            (true, true) => i as u8 + 1,
            (true, false) => 0,
            (false, _) => 0xee,
        })
        .collect()
}

pub fn bulk_reduce(ctas: u32) -> Scenario {
    let mut b = ProgramBuilder::new("bulk_reduce", 32);
    b.grid(ctas, 1, 1);
    let acc = b.global("acc", Dtype::U32);
    let blk = b.shared("blk", Dtype::U32, 32);
    let lane = b.reg(Ty::U32);
    let cta = b.reg(Ty::U32);
    let v = b.reg(Ty::U32);
    let e = b.reg(Ty::PRED);
    let sa = b.reg(Ty::U32);
    let g = b.reg(Ty::U64);
    b.lane_id(lane);
    b.read_special(cta, SpecialReg::CtaLinear);
    let k0 = b.k_u32(0);
    let k1000 = b.k_u32(1000);
    b.mul(Ty::U32, v, cta, k1000);
    b.add_u32(v, v, lane);
    b.st_u32(blk, lane, v);
    b.fence(FenceKind::ProxyAsync(Some(AddrSpace::Shared)), Sem::Weak, Scope::Cta);
    let full = b.k_u32(u32::MAX);
    b.push(Instr::WarpSync { membermask: full });
    b.smem_addr(sa, blk, k0);
    b.addr_of(g, acc, k0);
    elect_if(&mut b, e);
    let k128 = b.k_u32(128);
    b.site("bulk_reduce", 1);
    b.push(Instr::BulkCopy(BulkCopyArgs {
        dst: g.into(),
        dst_space: AddrSpace::Global,
        src: sa.into(),
        src_space: AddrSpace::Shared,
        size: k128,
        completion: BulkCompletion::Group,
        multicast: None,
        reduce: Some((AtomOp::Add, Dtype::U32)),
        byte_mask: None,
        ignore_oob: None,
        report: None,
        mods: MemMods::default(),
    }));
    b.push(Instr::AsyncCommit { domain: Domain::Bulk });
    b.push(Instr::AsyncWait { domain: Domain::Bulk, n: 0, read: false });
    b.no_site();
    b.end_if();
    b.exit();
    let mut prog = b.build();
    mark_elect(&mut prog, e);
    scenario("bulk_reduce", Module::new(vec![prog]), inputs(vec![("acc", u32_buf((0..32).map(|i| i * 7)))]))
}

pub fn break_then_barrier() -> Scenario {
    let mut b = ProgramBuilder::new("break_then_barrier", 64);
    let out = b.global("out", Dtype::U32);
    let tid = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let w = b.reg(Ty::U32);
    let k = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    b.thread_rank(tid);
    b.lane_id(lane);
    b.warp_id(w);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k40 = b.k_u32(40);
    b.compare(CmpOp::Eq, Ty::U32, p, w, k0);
    b.if_(p);
    b.mov(k, k0);
    b.loop_begin();
    b.compare(CmpOp::Lt, Ty::U32, p, k, k40);
    b.loop_if(p);
    b.compare(CmpOp::Ge, Ty::U32, p, k, lane);
    b.if_(p);
    b.break_();
    b.end_if();
    b.add_u32(k, k, k1);
    b.loop_end();
    b.end_if();
    b.site("bar_after_break", 1);
    b.bar_sync(0);
    b.no_site();
    let k5 = b.k_u32(5);
    b.st_u32(out, tid, k5);
    b.exit();
    scenario("break_then_barrier", b.build_module(), inputs(vec![("out", u32_buf([0; 64]))]))
}

/// `setmaxnreg.inc 160` is granted from the registers `setmaxnreg.dec 96`
/// releases.
pub fn setmaxnreg_launch_bounds() -> Scenario {
    let mut b = ProgramBuilder::new("setmaxnreg_launch_bounds", 256);
    let out = b.global("out", Dtype::U32);
    let tid = b.reg(Ty::U32);
    let wg = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    b.thread_rank(tid);
    b.read_special(wg, SpecialReg::WarpgroupInCta);
    let k0 = b.k_u32(0);
    b.compare(CmpOp::Eq, Ty::U32, p, wg, k0);
    b.site("setmaxnreg", 1);
    b.if_(p);
    b.push(Instr::SetMaxNReg { inc: false, count: 96 });
    b.else_();
    b.push(Instr::SetMaxNReg { inc: true, count: 160 });
    b.end_if();
    b.no_site();
    b.st_u32(out, tid, wg);
    b.exit();
    let mut prog = b.build();
    prog.topology.regs_per_thread = 128;
    scenario("setmaxnreg_launch_bounds", Module::new(vec![prog]), inputs(vec![("out", u32_buf(vec![9; 256]))]))
}

fn test_wait(b: &mut ProgramBuilder, dst: Reg, barr: Reg, parity: Operand) {
    b.push(Instr::MbarTestWait {
        kind: WaitKind::Try,
        mbar: barr.into(),
        space: AddrSpace::Shared,
        phase: PhaseArg::Parity(parity),
        sem: Sem::Acquire,
        scope: Scope::Cta,
        dst: Some(dst),
        report: None,
        report_value: None,
    });
}

fn ld_sem(b: &mut ProgramBuilder, dst: Reg, buf: Buf, idx: Operand, sem: Sem, scope: Scope) {
    b.push(Instr::Load { ty: Ty::U32, dst, buf, offset: idx, sem, scope, mods: MemMods::default() });
}

fn st_sem(b: &mut ProgramBuilder, buf: Buf, idx: Operand, value: Operand, sem: Sem, scope: Scope) {
    b.push(Instr::Store { ty: Ty::U32, buf, offset: idx, value, sem, scope, mods: MemMods::default() });
}

fn busy_loop(b: &mut ProgramBuilder, n: u32) {
    let k = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let kn = b.k_u32(n);
    b.mov(k, k0);
    b.loop_begin();
    b.compare(CmpOp::Lt, Ty::U32, p, k, kn);
    b.loop_if(p);
    b.add_u32(k, k, k1);
    b.loop_end();
}

/// Exited warps leave a count-less barrier's membership. With `counted`,
/// release by exit is not modeled, so the hang is `incomplete`.
pub fn exit_then_barrier(counted: bool) -> Scenario {
    let mut b = ProgramBuilder::new("exit_then_barrier", 64);
    let out = b.global("out", Dtype::U32);
    let tid = b.reg(Ty::U32);
    let w = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    b.thread_rank(tid);
    b.warp_id(w);
    let k1 = b.k_u32(1);
    b.compare(CmpOp::Ge, Ty::U32, p, w, k1);
    b.if_(p);
    b.exit();
    b.end_if();
    b.site("bar_after_exit", 1);
    if counted {
        let k0 = b.k_u32(0);
        let k64 = b.k_u32(64);
        b.push(Instr::Barrier { kind: BarKind::Sync, id: k0, count: Some(k64), aligned: true });
    } else {
        b.bar_sync(0);
    }
    b.no_site();
    let k7 = b.k_u32(7);
    b.st_u32(out, tid, k7);
    b.exit();
    let name = if counted { "exit_then_counted_barrier" } else { "exit_then_barrier" };
    scenario(name, b.build_module(), inputs(vec![("out", u32_buf([0; 64]))]))
}

/// The loop's state advances, so it is never spin-parked.
pub fn bounded_probe_loop() -> Scenario {
    let mut b = ProgramBuilder::new("bounded_probe_loop", 32);
    let out = b.global("out", Dtype::U32);
    let bar = b.shared("bar", Dtype::U64, 1);
    let barr = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let k = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let ok = b.reg(Ty::PRED);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k3 = b.k_u32(3);
    b.smem_addr(barr, bar, k0);
    b.mbar_init(barr, 1);
    b.mov(k, k0);
    b.site("probe", 1);
    b.loop_begin();
    b.no_site();
    b.compare(CmpOp::Lt, Ty::U32, p, k, k3);
    b.loop_if(p);
    test_wait(&mut b, ok, barr, k0);
    b.add_u32(k, k, k1);
    b.loop_end();
    b.st_u32(out, lane, k);
    b.exit();
    scenario("bounded_probe_loop", b.build_module(), inputs(vec![("out", u32_buf([9; 32]))]))
}

/// The inner loop's failed poll reaches the outer iteration, which is a fixed
/// point: Deadlock within a few rounds.
pub fn nested_spin_break() -> Scenario {
    let mut b = ProgramBuilder::new("nested_spin_break", 32);
    let bars = b.shared("bars", Dtype::U64, 2);
    let barr = b.reg(Ty::U32);
    let s = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let ok = b.reg(Ty::PRED);
    let bad = b.reg(Ty::PRED);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k2 = b.k_u32(2);
    for i in [k0, k1] {
        b.smem_addr(barr, bars, i);
        b.mbar_init(barr, 1);
    }
    let t = b.konst(Ty::PRED, 1);
    b.site("outer_spin", 1);
    b.loop_begin();
    b.no_site();
    b.loop_if(t);
    b.mov(s, k0);
    b.loop_begin();
    b.compare(CmpOp::Lt, Ty::U32, p, s, k2);
    b.loop_if(p);
    b.smem_addr(barr, bars, s);
    test_wait(&mut b, ok, barr, k0);
    b.push(Instr::Unary { op: UnOp::Not, ty: Ty::PRED, dst: bad, a: ok.into() });
    b.if_(bad);
    b.break_();
    b.end_if();
    b.add_u32(s, s, k1);
    b.loop_end();
    b.loop_end();
    b.exit();
    let mut sc = scenario("nested_spin_break", b.build_module(), Inputs::default());
    sc.config.loop_budget = 1 << 40;
    sc
}

pub fn load_flag_spin(publish: bool) -> Scenario {
    let mut b = ProgramBuilder::new("load_flag_spin", 64);
    let flag = b.global("flag", Dtype::U32);
    let data = b.global("data", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let w = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let v = b.reg(Ty::U32);
    b.warp_id(w);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    b.compare(CmpOp::Eq, Ty::U32, p, w, k1);
    b.if_(p);
    if publish {
        busy_loop(&mut b, 600);
        let k5 = b.k_u32(5);
        b.st_u32(data, lane, k5);
        let full = b.k_u32(u32::MAX);
        b.push(Instr::WarpSync { membermask: full });
        b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
        b.if_(p);
        st_sem(&mut b, flag, k0, k1, Sem::Release, Scope::Gpu);
        b.end_if();
    }
    b.else_();
    b.mov(v, k0);
    b.site("flag_spin", 1);
    b.loop_begin();
    b.no_site();
    b.compare(CmpOp::Eq, Ty::U32, p, v, k0);
    b.loop_if(p);
    ld_sem(&mut b, v, flag, k0, Sem::Acquire, Scope::Gpu);
    b.loop_end();
    b.ld_u32(v, data, lane);
    b.st_u32(out, lane, v);
    b.end_if();
    b.exit();
    let mut sc = scenario(
        if publish { "load_flag_spin" } else { "load_flag_spin_never" },
        b.build_module(),
        inputs(vec![("flag", u32_buf([0])), ("data", u32_buf([0; 32])), ("out", u32_buf([0; 32]))]),
    );
    sc.config.loop_budget = 1 << 40;
    sc
}

pub fn polled_flag_words() -> Scenario {
    let mut b = ProgramBuilder::new("polled_flag_words", 64);
    let out = b.global("out", Dtype::U32);
    let flags = b.shared("flags", Dtype::U32, 32);
    let w = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let v = b.reg(Ty::U32);
    b.warp_id(w);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let fill = b.k_u32(0);
    b.st_u32(flags, lane, fill);
    b.bar_sync(0);
    b.compare(CmpOp::Eq, Ty::U32, p, w, k1);
    b.if_(p);
    b.add_u32(v, lane, k1);
    st_sem(&mut b, flags, lane.into(), v.into(), Sem::Release, Scope::Cta);
    b.else_();
    b.mov(v, k0);
    b.loop_begin();
    b.compare(CmpOp::Eq, Ty::U32, p, v, k0);
    b.loop_if(p);
    ld_sem(&mut b, v, flags, lane.into(), Sem::Acquire, Scope::Cta);
    b.loop_end();
    b.st_u32(out, lane, v);
    b.end_if();
    b.exit();
    let mut prog = b.build();
    prog.buffers[flags.0 as usize].sync_words = true;
    let mut sc = scenario("polled_flag_words", Module::new(vec![prog]), inputs(vec![("out", u32_buf([0; 32]))]));
    sc.config.loop_budget = 1 << 40;
    sc
}

/// Unguarded, CTA 1 reads `data` after one acquire load of the flag (the
/// round-start 0): a real race, which racecheck must see.
pub fn cross_cluster_flag(guarded: bool) -> Scenario {
    let mut b = ProgramBuilder::new("cross_cluster_flag", 32);
    b.grid(2, 1, 1);
    let flag = b.global("flag", Dtype::U32);
    let data = b.global("data", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let cta = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let v = b.reg(Ty::U32);
    let f = b.reg(Ty::U32);
    b.read_special(cta, SpecialReg::CtaLinear);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.compare(CmpOp::Eq, Ty::U32, p, cta, k0);
    b.if_(p);
    let k5 = b.k_u32(5);
    b.site("data_store", 1);
    b.st_u32(data, k0, k5);
    b.site("flag_release", 2);
    st_sem(&mut b, flag, k0, k1, Sem::Release, Scope::Gpu);
    b.no_site();
    b.else_();
    b.mov(f, k0);
    if guarded {
        b.loop_begin();
        b.compare(CmpOp::Eq, Ty::U32, p, f, k0);
        b.loop_if(p);
        b.site("flag_acquire", 3);
        ld_sem(&mut b, f, flag, k0, Sem::Acquire, Scope::Gpu);
        b.no_site();
        b.loop_end();
    } else {
        b.site("flag_acquire", 3);
        ld_sem(&mut b, f, flag, k0, Sem::Acquire, Scope::Gpu);
    }
    b.site("data_load", 4);
    b.ld_u32(v, data, k0);
    b.no_site();
    b.add_u32(v, v, f);
    b.st_u32(out, k0, v);
    b.end_if();
    b.end_if();
    b.exit();
    scenario(
        if guarded { "cross_cluster_flag" } else { "cross_cluster_flag_racy" },
        b.build_module(),
        inputs(vec![("flag", u32_buf([0])), ("data", u32_buf([0])), ("out", u32_buf([0]))]),
    )
}

pub fn cp_async_no_wait() -> Scenario {
    let mut b = ProgramBuilder::new("cp_async_no_wait", 32);
    let input = b.global("in", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let sm = b.shared("s", Dtype::U32, 32);
    let lane = b.reg(Ty::U32);
    let saddr = b.reg(Ty::U32);
    let gaddr = b.reg(Ty::U64);
    let v = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.smem_addr(saddr, sm, lane);
    b.addr_of(gaddr, input, lane);
    b.site("cp_async", 1);
    b.push(Instr::CpAsync { dst: saddr.into(), src: gaddr.into(), cp_size: 4, src_size: None, ignore_src: None, mods: MemMods::default() });
    b.no_site();
    b.add_u32(v, lane, lane);
    b.site("early_read", 2);
    b.ld_u32(v, sm, lane);
    b.no_site();
    b.st_u32(out, lane, v);
    b.cp_async_commit_wait_all();
    b.end_if();
    b.exit();
    let mut sc = scenario("cp_async_no_wait", b.build_module(), inputs(vec![("in", u32_buf(0..32)), ("out", u32_buf([0; 32]))]));
    sc.config.quantum = 1;
    sc
}

pub fn bulk_wait_read() -> Scenario {
    let mut b = ProgramBuilder::new("bulk_wait_read", 32);
    let out = b.global("out", Dtype::U32);
    let blk = b.shared("blk", Dtype::U32, 32);
    let lane = b.reg(Ty::U32);
    let e = b.reg(Ty::PRED);
    let sa = b.reg(Ty::U32);
    let g = b.reg(Ty::U64);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k16 = b.k_u32(16);
    let k64 = b.k_u32(64);
    b.st_u32(blk, lane, lane);
    b.fence(FenceKind::ProxyAsync(Some(AddrSpace::Shared)), Sem::Weak, Scope::Cta);
    let full = b.k_u32(u32::MAX);
    b.push(Instr::WarpSync { membermask: full });
    elect_if(&mut b, e);
    for half in [k0, k16] {
        b.smem_addr(sa, blk, half);
        b.addr_of(g, out, half);
        b.site("bulk_store", 1);
        b.push(Instr::BulkCopy(BulkCopyArgs {
            dst: g.into(),
            dst_space: AddrSpace::Global,
            src: sa.into(),
            src_space: AddrSpace::Shared,
            size: k64,
            completion: BulkCompletion::Group,
            multicast: None,
            reduce: None,
            byte_mask: None,
            ignore_oob: None,
            report: None,
            mods: MemMods::default(),
        }));
        b.push(Instr::AsyncCommit { domain: Domain::Bulk });
    }
    b.site("wait_read_1", 2);
    b.push(Instr::AsyncWait { domain: Domain::Bulk, n: 1, read: true });
    b.site("wait_all", 3);
    b.push(Instr::AsyncWait { domain: Domain::Bulk, n: 0, read: false });
    b.no_site();
    b.end_if();
    b.exit();
    let mut prog = b.build();
    mark_elect(&mut prog, e);
    scenario("bulk_wait_read", Module::new(vec![prog]), inputs(vec![("out", u32_buf([0; 32]))]))
}

pub fn lane_split_mbarrier() -> Scenario {
    let mut b = ProgramBuilder::new("lane_split_mbarrier", 32);
    let out = b.global("out", Dtype::U32);
    let bars = b.shared("bars", Dtype::U64, 2);
    let lane = b.reg(Ty::U32);
    let i = b.reg(Ty::U32);
    let m = b.reg(Ty::U32);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k4 = b.k_u32(4);
    let k15 = b.k_u32(15);
    let lo = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    b.binary(BinOp::Shr, Ty::U32, i, lane, k4);
    b.smem_addr(m, bars, i);
    // 16 lanes initializing each barrier in one instruction is rejected.
    b.binary(BinOp::And, Ty::U32, lo, lane, k15);
    b.compare(CmpOp::Eq, Ty::U32, p, lo, k0);
    b.if_(p);
    b.site("init", 1);
    b.mbar_init(m, 16);
    b.no_site();
    b.end_if();
    b.fence(FenceKind::MbarrierInit, Sem::Release, Scope::Cluster);
    let full = b.k_u32(u32::MAX);
    b.push(Instr::WarpSync { membermask: full });
    b.site("split_arrive", 2);
    b.mbar_arrive(m, None);
    b.site("split_wait", 3);
    b.mbar_wait_parity(m, k0);
    b.no_site();
    b.st_u32(out, lane, i);
    b.exit();
    scenario("lane_split_mbarrier", b.build_module(), inputs(vec![("out", u32_buf([9; 32]))]))
}

pub fn exit_leftover(variant: &str) -> Scenario {
    let mut b = ProgramBuilder::new("exit_leftover", 64);
    let input = b.global("in", Dtype::U32);
    let bar = b.shared("bar", Dtype::U64, 1);
    let sm = b.shared("s", Dtype::U32, 1);
    let w = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let first = b.reg(Ty::PRED);
    let barr = b.reg(Ty::U32);
    let saddr = b.reg(Ty::U32);
    let gaddr = b.reg(Ty::U64);
    b.warp_id(w);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    b.smem_addr(barr, bar, k0);
    b.compare(CmpOp::Eq, Ty::U32, first, lane, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, w, k0);
    b.if_(p);
    let tx = |b: &mut ProgramBuilder, op: TxOp, bytes: u32| {
        let bytes = b.k_u32(bytes);
        b.push(Instr::MbarTx { op, mbar: barr.into(), space: AddrSpace::Shared, bytes, multicast: None, scope: Scope::Cta });
    };
    match variant {
        "cp_async" => {
            b.if_(first);
            b.smem_addr(saddr, sm, k0);
            b.addr_of(gaddr, input, k0);
            b.push(Instr::CpAsync { dst: saddr.into(), src: gaddr.into(), cp_size: 4, src_size: None, ignore_src: None, mods: MemMods::default() });
            b.end_if();
        }
        "named_arrive" => {
            let (k1, k64) = (b.k_u32(1), b.k_u32(64));
            b.push(Instr::Barrier { kind: BarKind::Arrive, id: k1, count: Some(k64), aligned: true });
        }
        "mbar_arrival_only" => {
            b.if_(first);
            b.mbar_init(barr, 64);
            b.end_if();
            b.fence(FenceKind::MbarrierInit, Sem::Release, Scope::Cluster);
            b.mbar_arrive(barr, None);
        }
        "mbar_partial_payload" | "mbar_expect_only" => {
            b.if_(first);
            b.mbar_init(barr, 1);
            tx(&mut b, TxOp::Expect, 64);
            if variant == "mbar_partial_payload" {
                tx(&mut b, TxOp::Complete, 32);
            }
            b.end_if();
        }
        other => panic!("unknown variant {other}"),
    }
    b.end_if();
    b.exit();
    scenario("exit_leftover", b.build_module(), inputs(vec![("in", u32_buf([5]))]))
}

pub fn mbar_init_partial_alias() -> Scenario {
    let mut b = ProgramBuilder::new("mbar_init_partial_alias", 32);
    let out = b.global("out", Dtype::U32);
    let bars = b.shared("bars", Dtype::U64, 16);
    let lane = b.reg(Ty::U32);
    let i = b.reg(Ty::U32);
    let m = b.reg(Ty::U32);
    b.lane_id(lane);
    let k1 = b.k_u32(1);
    b.binary(BinOp::Shr, Ty::U32, i, lane, k1);
    b.smem_addr(m, bars, i);
    b.site("init", 1);
    b.mbar_init(m, 1);
    b.no_site();
    b.st_u32(out, lane, i);
    b.exit();
    scenario("mbar_init_partial_alias", b.build_module(), inputs(vec![("out", u32_buf([0; 32]))]))
}

/// Warp 1 arrives on A twice, so parity 0 of A is pending again; lanes that saw
/// A complete left the wait (latched), so the launch completes. Nothing orders
/// the second arrive on A after the first wait, so synccheck rightly reports
/// `ReuseBeforeConsumption`: not part of [`all`].
pub fn mbar_latch() -> Scenario {
    let mut b = ProgramBuilder::new("mbar_latch", 64);
    let out = b.global("out", Dtype::U32);
    let bars = b.shared("bars", Dtype::U64, 2);
    let tid = b.reg(Ty::U32);
    let w = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let i = b.reg(Ty::U32);
    let m = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    b.thread_rank(tid);
    b.warp_id(w);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k4 = b.k_u32(4);
    b.compare(CmpOp::Eq, Ty::U32, p, tid, k0);
    b.if_(p);
    for x in [k0, k1] {
        b.smem_addr(m, bars, x);
        b.mbar_init(m, 1);
    }
    b.end_if();
    b.fence(FenceKind::MbarrierInit, Sem::Release, Scope::Cluster);
    b.bar_sync(0);
    b.compare(CmpOp::Eq, Ty::U32, p, w, k0);
    b.if_(p);
    b.binary(BinOp::Shr, Ty::U32, i, lane, k4);
    b.smem_addr(m, bars, i);
    b.site("latched_wait", 1);
    b.mbar_wait_parity(m, k0);
    b.no_site();
    b.st_u32(out, lane, k1);
    b.else_();
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.smem_addr(m, bars, k0);
    b.mbar_arrive(m, None);
    busy_loop(&mut b, 2000);
    b.mbar_arrive(m, None);
    b.smem_addr(m, bars, k1);
    b.mbar_arrive(m, None);
    b.end_if();
    b.end_if();
    b.exit();
    scenario("mbar_latch", b.build_module(), inputs(vec![("out", u32_buf([0; 32]))]))
}

pub fn atom_b128() -> Scenario {
    let mut b = ProgramBuilder::new("atom_b128", 32);
    let g = b.global("g", Dtype::U32);
    let out = b.global("out", Dtype::B128);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let a = b.reg(Ty::U64);
    let old = b.reg(Ty::B128);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k4 = b.k_u32(4);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    let nine = b.konst(Ty::B128, 0x0000_0009_0000_0009_0000_0009_0000_0009);
    b.addr_of(a, g, k0);
    b.site("atom_exch_b128", 1);
    b.push(Instr::Atom { op: AtomOp::Exch, ty: Ty::B128, dst: Some(old), addr: a.into(), space: AddrSpace::Global, value: nine, cmp: None, sem: Sem::Relaxed, scope: Scope::Gpu, ftz: false });
    b.no_site();
    b.st(Ty::B128, out, k0, old);
    let seven = b.konst(Ty::B128, 0x0000_0007_0000_0007_0000_0007_0000_0007);
    let want = b.konst(Ty::B128, 0x0000_0008_0000_0007_0000_0006_0000_0005);
    b.addr_of(a, g, k4);
    b.site("atom_cas_b128", 2);
    b.push(Instr::Atom { op: AtomOp::Cas, ty: Ty::B128, dst: Some(old), addr: a.into(), space: AddrSpace::Global, value: seven, cmp: Some(want), sem: Sem::Relaxed, scope: Scope::Gpu, ftz: false });
    b.no_site();
    b.st(Ty::B128, out, k1, old);
    b.end_if();
    b.exit();
    scenario(
        "atom_b128",
        b.build_module(),
        inputs(vec![
            ("g", u32_buf(1..=8)),
            ("out", ArgValue::Buffer { bytes: vec![0; 32], valid: None }),
        ]),
    )
}

pub fn st_async_copy() -> Scenario {
    let mut b = ProgramBuilder::new("st_async_copy", 32);
    b.cluster(1, 1, 1);
    let out = b.global("out", Dtype::U32);
    let bar = b.shared("bar", Dtype::U64, 1);
    let sm = b.shared("s", Dtype::U32, 32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let barr = b.reg(Ty::U32);
    let da = b.reg(Ty::U32);
    let v = b.reg(Ty::U32);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k100 = b.k_u32(100);
    let k128 = b.k_u32(128);
    b.smem_addr(barr, bar, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.mbar_init(barr, 1);
    b.end_if();
    b.fence(FenceKind::MbarrierInit, Sem::Release, Scope::Cluster);
    let full = b.k_u32(u32::MAX);
    b.push(Instr::WarpSync { membermask: full });
    b.if_(p);
    b.push(Instr::MbarArrive(MbarArriveArgs {
        mbar: barr.into(),
        space: AddrSpace::Shared,
        count: None,
        expect_tx: Some(k128),
        drop: false,
        no_complete: false,
        sem: Sem::Release,
        scope: Scope::Cta,
        multicast: None,
        state: None,
    }));
    b.end_if();
    b.push(Instr::WarpSync { membermask: full });
    b.add_u32(v, lane, k100);
    b.smem_addr(da, sm, lane);
    b.site("st_async", 1);
    b.push(Instr::StAsync(StAsyncArgs { ty: Ty::U32, value: v.into(), addr: da.into(), mbar: Some(barr.into()), red: None, sem: Sem::Release, scope: Scope::Cluster }));
    b.no_site();
    b.mbar_wait_parity(barr, k0);
    b.ld_u32(v, sm, lane);
    b.st_u32(out, lane, v);
    b.exit();
    scenario("st_async_copy", b.build_module(), inputs(vec![("out", u32_buf([0; 32]))]))
}

pub fn tcgen_after_dealloc() -> Scenario {
    let mut b = ProgramBuilder::new("tcgen_after_dealloc", 32);
    let slot = b.shared("taddr", Dtype::U32, 1);
    let sa = b.reg(Ty::U32);
    let t = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k32 = b.k_u32(32);
    b.smem_addr(sa, slot, k0);
    b.push(Instr::TcgenAlloc { dst: sa.into(), ncols: k32, cta_group: 1, exclusive: false });
    b.bar_sync(0);
    b.ld_u32(t, slot, k0);
    b.push(Instr::TcgenDealloc { taddr: t.into(), ncols: k32, cta_group: 1, exclusive: false });
    b.push(Instr::TcgenRelinquish { cta_group: 1 });
    b.site("st_after_dealloc", 1);
    b.push(Instr::TcgenSt(Box::new(TcgenStArgs {
        srcs: vec![lane.into()],
        taddr: t.into(),
        row: k0,
        col: k0,
        shape: TcShape::S32x32b,
        num: 1,
        unpack: false,
    })));
    b.push(Instr::TcgenWait { st: true });
    b.no_site();
    b.exit();
    scenario("tcgen_after_dealloc", b.build_module(), Inputs::default())
}

pub fn word_history_overflow(writes: u32) -> Scenario {
    let mut b = ProgramBuilder::new("word_history_overflow", 64);
    let flag = b.global("flag", Dtype::U32);
    b.declare_sync_words(flag);
    let w = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let k = b.reg(Ty::U32);
    let v = b.reg(Ty::U32);
    let fa = b.reg(Ty::U64);
    let got = b.reg(Ty::U32);
    let arg = b.reg(Ty::U32);
    let res = b.reg(Ty::PRED);
    b.warp_id(w);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k2 = b.k_u32(2);
    let kn = b.k_u32(writes);
    b.addr_of(fa, flag, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, w, k1);
    b.if_(p);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.mov(k, k0);
    b.loop_begin();
    b.compare(CmpOp::Lt, Ty::U32, p, k, kn);
    b.loop_if(p);
    b.add_u32(v, k, k2);
    st_sem(&mut b, flag, k0, v.into(), Sem::Relaxed, Scope::Gpu);
    b.add_u32(k, k, k1);
    b.loop_end();
    st_sem(&mut b, flag, k0, k1, Sem::Release, Scope::Gpu);
    b.end_if();
    b.else_();
    b.site("wait_until", 1);
    let placeholder = b.push(Instr::Nop);
    b.no_site();
    b.end_if();
    b.exit();
    let mut prog = b.build();
    let start = Pc(prog.code.len() as u32);
    let k1c = match k1 {
        Operand::Const(c) => c,
        _ => unreachable!(),
    };
    prog.code.push(Instr::Compare { op: CmpOp::Eq, ty: Ty::U32, dst: res, a: arg.into(), b: Operand::Const(k1c) });
    prog.code_sites.push(crate::site::SiteId::NONE);
    prog.preds.push(PredProgram { arg, start, end: Pc(start.0 + 1), result: res, reads_memory: false });
    prog.code[placeholder.0 as usize] = Instr::WaitUntil {
        dst: got,
        addr: fa.into(),
        ty: Ty::U32,
        space: AddrSpace::Generic,
        sem: Sem::Acquire,
        scope: Scope::Gpu,
        pred: PredId(0),
        captures: vec![],
        comparison: None,
    };
    prog.validate().expect("valid");
    let mut sc = scenario("word_history_overflow", Module::new(vec![prog]), inputs(vec![("flag", u32_buf([0]))]));
    sc.config.loop_budget = 1 << 40;
    sc
}

/// The load fast path must not skip the capture of the predicate's read.
pub fn wait_until_pred_reads() -> Scenario {
    let mut b = ProgramBuilder::new("wait_until_pred_reads", 64);
    let flag = b.global("flag", Dtype::U32);
    let limit = b.global("limit", Dtype::U32);
    b.declare_sync_words(flag);
    let w = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let fa = b.reg(Ty::U64);
    let got = b.reg(Ty::U32);
    let arg = b.reg(Ty::U32);
    let lim = b.reg(Ty::U32);
    let res = b.reg(Ty::PRED);
    b.warp_id(w);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k3 = b.k_u32(3);
    b.addr_of(fa, flag, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, w, k1);
    b.if_(p);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    st_sem(&mut b, flag, k0, k3, Sem::Release, Scope::Gpu);
    b.end_if();
    b.else_();
    b.site("wait_until", 1);
    let placeholder = b.push(Instr::Nop);
    b.no_site();
    b.end_if();
    b.exit();
    let mut prog = b.build();
    let start = Pc(prog.code.len() as u32);
    let k0c = match k0 {
        Operand::Const(c) => c,
        _ => unreachable!(),
    };
    prog.code.push(Instr::Load { ty: Ty::U32, dst: lim, buf: limit, offset: Operand::Const(k0c), sem: Sem::Weak, scope: Scope::Cta, mods: MemMods::default() });
    prog.code.push(Instr::Compare { op: CmpOp::Ge, ty: Ty::U32, dst: res, a: arg.into(), b: lim.into() });
    prog.code_sites.push(crate::site::SiteId::NONE);
    prog.code_sites.push(crate::site::SiteId::NONE);
    prog.preds.push(PredProgram { arg, start, end: Pc(start.0 + 2), result: res, reads_memory: true });
    prog.code[placeholder.0 as usize] = Instr::WaitUntil {
        dst: got,
        addr: fa.into(),
        ty: Ty::U32,
        space: AddrSpace::Generic,
        sem: Sem::Acquire,
        scope: Scope::Gpu,
        pred: PredId(0),
        captures: vec![],
        comparison: None,
    };
    prog.validate().expect("valid");
    scenario("wait_until_pred_reads", Module::new(vec![prog]), inputs(vec![("flag", u32_buf([0])), ("limit", u32_buf([2]))]))
}

pub fn divergent_nesting() -> Scenario {
    let mut b = ProgramBuilder::new("divergent_nesting", 32);
    let out = b.global("out", Dtype::U32);
    let bars = b.shared("bars", Dtype::U64, 3);
    let lane = b.reg(Ty::U32);
    let it = b.reg(Ty::U32);
    let acc = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let q = b.reg(Ty::PRED);
    let ma = b.reg(Ty::U32);
    let mb = b.reg(Ty::U32);
    let mc = b.reg(Ty::U32);
    let par = b.reg(Ty::U32);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k2 = b.k_u32(2);
    let k8 = b.k_u32(8);
    let k16 = b.k_u32(16);
    let k10 = b.k_u32(10);
    b.smem_addr(ma, bars, k0);
    b.smem_addr(mb, bars, k1);
    b.smem_addr(mc, bars, k2);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.mbar_init(ma, 24);
    b.mbar_init(mb, 8);
    b.mbar_init(mc, 16);
    b.end_if();
    b.fence(FenceKind::MbarrierInit, Sem::Release, Scope::Cluster);
    let full = b.k_u32(u32::MAX);
    b.push(Instr::WarpSync { membermask: full });
    b.mov(acc, k0);
    b.mov(it, k0);
    b.loop_begin();
    b.compare(CmpOp::Lt, Ty::U32, p, it, k2);
    b.loop_if(p);
    b.binary(BinOp::And, Ty::U32, par, it, k1);
    b.mul(Ty::U32, acc, acc, k10);
    b.add_u32(acc, acc, k1);
    b.add_u32(it, it, k1);
    b.compare(CmpOp::Lt, Ty::U32, p, lane, k8);
    b.if_(p);
    b.site("arm0_wait_a", 1);
    b.mbar_wait_parity(ma, par);
    b.mbar_arrive(mb, None);
    b.no_site();
    b.else_();
    b.compare(CmpOp::Lt, Ty::U32, q, lane, k16);
    b.if_(q);
    b.mbar_arrive(ma, None);
    b.site("arm1_wait_c", 2);
    b.mbar_wait_parity(mc, par);
    b.no_site();
    b.continue_();
    b.else_();
    b.mbar_arrive(ma, None);
    b.mbar_arrive(mc, None);
    b.site("arm2_wait_b", 3);
    b.mbar_wait_parity(mb, par);
    b.no_site();
    b.end_if();
    b.end_if();
    b.add_u32(acc, acc, k1);
    b.loop_end();
    b.st_u32(out, lane, acc);
    b.exit();
    scenario("divergent_nesting", b.build_module(), inputs(vec![("out", u32_buf([0; 32]))]))
}

/// Both read the round-start 0 (store buffering); no sequential event stream
/// represents that, so an observed run carries an `incomplete` diagnostic.
pub fn cross_cluster_sb() -> Scenario {
    let mut b = ProgramBuilder::new("cross_cluster_sb", 32);
    b.grid(2, 1, 1);
    let flags = b.global("flags", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let cta = b.reg(Ty::U32);
    let other = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let v = b.reg(Ty::U32);
    b.read_special(cta, SpecialReg::CtaLinear);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    b.binary(BinOp::Xor, Ty::U32, other, cta, k1);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    st_sem(&mut b, flags, cta.into(), k1, Sem::Release, Scope::Gpu);
    ld_sem(&mut b, v, flags, other.into(), Sem::Acquire, Scope::Gpu);
    b.st_u32(out, cta, v);
    b.end_if();
    b.exit();
    scenario("cross_cluster_sb", b.build_module(), inputs(vec![("flags", u32_buf([0, 0])), ("out", u32_buf([9, 9]))]))
}

pub fn param_aperture(store: bool) -> Scenario {
    let mut b = ProgramBuilder::new("param_aperture", 32);
    let _x = b.scalar_param("x", Dtype::U64);
    let out = b.global("out", Dtype::U64);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let v = b.reg(Ty::U64);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let pa = b.konst(Ty::U64, crate::arena::addr::GENERIC_PARAM_BASE as u128);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.site("param_ld_global", 1);
    b.push(Instr::LoadAddr { ty: Ty::U64, dst: v, addr: pa, space: AddrSpace::Global, sem: Sem::Weak, scope: Scope::Cta, mods: MemMods::default() });
    b.no_site();
    b.st(Ty::U64, out, k0, v);
    if store {
        b.site("param_st_global", 2);
        b.push(Instr::StoreAddr { ty: Ty::U64, addr: pa, space: AddrSpace::Global, value: v.into(), sem: Sem::Weak, scope: Scope::Cta, mods: MemMods::default() });
        b.no_site();
    }
    b.end_if();
    b.exit();
    scenario(
        if store { "param_aperture_store" } else { "param_aperture" },
        b.build_module(),
        inputs(vec![("x", ArgValue::Scalar(0x1234_5678_9abc)), ("out", ArgValue::Buffer { bytes: vec![0; 8], valid: None })]),
    )
}

/// The initial budget is the caller base (min of the even 512 split, the
/// largest inc target and the launch bounds) = 256, so the increase is
/// legal.
pub fn setmaxnreg_default_budget() -> Scenario {
    let mut b = ProgramBuilder::new("setmaxnreg_default_budget", 128);
    let out = b.global("out", Dtype::U32);
    let tid = b.reg(Ty::U32);
    b.thread_rank(tid);
    b.site("setmaxnreg_inc", 1);
    b.push(Instr::SetMaxNReg { inc: true, count: 256 });
    b.no_site();
    b.st_u32(out, tid, tid);
    b.exit();
    scenario("setmaxnreg_default_budget", b.build_module(), inputs(vec![("out", u32_buf(vec![0; 128]))]))
}

pub fn aliased_views() -> Scenario {
    let mut b = ProgramBuilder::new("aliased_views", 32);
    let x = b.global("x", Dtype::U32);
    let z = b.global("z", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let v = b.reg(Ty::U32);
    b.lane_id(lane);
    let k4 = b.k_u32(4);
    let k10 = b.k_u32(10);
    b.compare(CmpOp::Lt, Ty::U32, p, lane, k4);
    b.if_(p);
    b.add_u32(v, lane, k10);
    b.st_u32(x, lane, v);
    b.end_if();
    let full = b.k_u32(u32::MAX);
    b.push(Instr::WarpSync { membermask: full });
    b.if_(p);
    b.ld_u32(v, z, lane);
    b.st_u32(out, lane, v);
    b.end_if();
    b.exit();
    scenario(
        "aliased_views",
        b.build_module(),
        inputs(vec![
            ("mem", u32_buf([100, 101, 102, 103, 104, 105])),
            ("x", ArgValue::View { target: "mem".into(), offset: 0, len: 16 }),
            ("z", ArgValue::View { target: "mem".into(), offset: 8, len: 16 }),
            ("out", u32_buf([0; 4])),
        ]),
    )
}

pub fn hint_ops(valid: bool) -> Scenario {
    let mut b = ProgramBuilder::new("hint_ops", 32);
    let out = b.global("out", Dtype::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let a = b.reg(Ty::U64);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k64 = b.k_u32(64);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    if valid {
        b.addr_of(a, out, k0);
    } else {
        let bad = b.konst(Ty::U64, 0x40);
        b.mov(a, bad);
    }
    b.site("prefetch_valid_addr", 1);
    b.ptx("tirx.ptx.prefetch_valid_addr", &["global", "L1::32B", "valid_addr"], &[], &[a.into()]);
    b.site("applypriority_bulk", 2);
    b.ptx("tirx.ptx.applypriority_async_bulk", &["async", "bulk", "global", "bulk_group", "L2::evict_normal"], &[], &[a.into(), k64]);
    b.push(Instr::AsyncCommit { domain: Domain::Bulk });
    b.push(Instr::AsyncWait { domain: Domain::Bulk, n: 0, read: false });
    b.no_site();
    b.end_if();
    b.st_u32(out, lane, lane);
    b.exit();
    scenario(if valid { "hint_ops" } else { "hint_ops_bad_addr" }, b.build_module(), inputs(vec![("out", u32_buf([0; 32]))]))
}

pub fn bulk_applypriority_misaligned() -> Scenario {
    let mut b = ProgramBuilder::new("bulk_applypriority_misaligned", 32);
    let out = b.global("out", Dtype::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let a = b.reg(Ty::U64);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k4 = b.k_u32(4);
    let k16 = b.k_u32(16);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.addr_of(a, out, k4);
    b.site("applypriority_bulk", 1);
    b.ptx("tirx.ptx.applypriority_async_bulk", &["async", "bulk", "global", "bulk_group", "L2::evict_normal"], &[], &[a.into(), k16]);
    b.push(Instr::AsyncCommit { domain: Domain::Bulk });
    b.push(Instr::AsyncWait { domain: Domain::Bulk, n: 0, read: false });
    b.no_site();
    b.end_if();
    b.st_u32(out, lane, lane);
    b.exit();
    scenario("bulk_applypriority_misaligned", b.build_module(), inputs(vec![("out", u32_buf([0; 32]))]))
}

/// 576 `.exclusive` columns are legal on sm_107f, not on sm_100a (PTX Table
/// 58).
pub fn tcgen_exclusive_576(arch: &str) -> Scenario {
    let mut b = ProgramBuilder::new("tcgen_exclusive_576", 32);
    let out = b.global("out", Dtype::U32);
    let slot = b.shared("taddr", Dtype::U32, 1);
    let sa = b.reg(Ty::U32);
    let t = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k576 = b.k_u32(576);
    b.smem_addr(sa, slot, k0);
    b.site("alloc_exclusive_576", 1);
    b.push(Instr::TcgenAlloc { dst: sa.into(), ncols: k576, cta_group: 1, exclusive: true });
    b.no_site();
    b.bar_sync(0);
    b.ld_u32(t, slot, k0);
    b.push(Instr::TcgenDealloc { taddr: t.into(), ncols: k576, cta_group: 1, exclusive: true });
    b.push(Instr::TcgenRelinquish { cta_group: 1 });
    b.st_u32(out, lane, t);
    b.exit();
    let mut prog = b.build();
    prog.arch = Some(arch.to_string());
    let name = if arch.starts_with("sm_107") { "tcgen_exclusive_576_sm107" } else { "tcgen_exclusive_576_sm100" };
    scenario(name, Module::new(vec![prog]), inputs(vec![("out", u32_buf([9; 32]))]))
}

pub fn reg_buffer_uninit() -> Scenario {
    let mut b = ProgramBuilder::new("reg_buffer_uninit", 32);
    let out = b.global("out", Dtype::U32);
    let rb = b.per_lane("acc", crate::arena::Space::Reg, Dtype::U32, 4);
    let lane = b.reg(Ty::U32);
    let v = b.reg(Ty::U32);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k2 = b.k_u32(2);
    b.st_u32(rb, k0, lane);
    b.st_u32(rb, k1, lane);
    b.site("reg_uninit_ld", 1);
    b.ld_u32(v, rb, k2);
    b.no_site();
    b.ld_u32(lane, rb, k1);
    b.add_u32(v, v, lane);
    b.st_u32(out, lane, v);
    b.exit();
    scenario("reg_buffer_uninit", b.build_module(), inputs(vec![("out", u32_buf([9; 32]))]))
}

pub fn mapa_cluster_arrive() -> Scenario {
    let mut b = ProgramBuilder::new("mapa_cluster_arrive", 32);
    b.grid(2, 1, 1);
    b.cluster(2, 1, 1);
    let out = b.global("out", Dtype::U32);
    let bar = b.shared("bar", Dtype::U64, 1);
    let lane = b.reg(Ty::U32);
    let rank = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let q = b.reg(Ty::PRED);
    let m = b.reg(Ty::U32);
    let rem = b.reg(Ty::U64);
    let cta = b.reg(Ty::U32);
    b.lane_id(lane);
    b.read_special(rank, SpecialReg::ClusterCtaRank);
    b.read_special(cta, SpecialReg::CtaLinear);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    b.smem_addr(m, bar, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.mbar_init(m, 2);
    b.end_if();
    b.fence(FenceKind::MbarrierInit, Sem::Release, Scope::Cluster);
    b.push(Instr::ClusterArrive { sem: Sem::Release, aligned: true });
    b.push(Instr::ClusterWait { acquire: true, aligned: true });
    b.compare(CmpOp::Eq, Ty::U32, q, rank, k1);
    b.if_(p);
    b.if_(q);
    b.site("mapa", 1);
    b.push(Instr::Mapa { dst: rem, src: m.into(), rank: k0, space: AddrSpace::SharedCluster });
    for (i, space) in [AddrSpace::SharedCluster, AddrSpace::Generic].into_iter().enumerate() {
        b.site(if i == 0 { "arrive_cluster" } else { "arrive_generic" }, 2 + i as u32);
        b.push(Instr::MbarArrive(MbarArriveArgs {
            mbar: rem.into(),
            space,
            count: None,
            expect_tx: None,
            drop: false,
            no_complete: false,
            sem: Sem::Release,
            scope: Scope::Cluster,
            multicast: None,
            state: None,
        }));
    }
    b.no_site();
    b.else_();
    b.push(Instr::MbarWait { mbar: m.into(), space: AddrSpace::Shared, phase: PhaseArg::Parity(k0), sem: Sem::Acquire, scope: Scope::Cluster });
    b.end_if();
    b.st_u32(out, cta, k1);
    b.end_if();
    // Keep CTA 0's barrier alive until CTA 1 is done with it.
    b.push(Instr::ClusterArrive { sem: Sem::Release, aligned: true });
    b.push(Instr::ClusterWait { acquire: true, aligned: true });
    b.exit();
    scenario("mapa_cluster_arrive", b.build_module(), inputs(vec![("out", u32_buf([0, 0]))]))
}

pub fn implicit_tmem() -> Scenario {
    let mut b = ProgramBuilder::new("implicit_tmem", 32);
    let out = b.global("out", Dtype::U32);
    let tm = b.per_lane("acc_tmem", crate::arena::Space::Tmem, Dtype::U32, 128 * 4);
    let lane = b.reg(Ty::U32);
    let idx = b.reg(Ty::U32);
    let v = b.reg(Ty::U32);
    b.lane_id(lane);
    let k4 = b.k_u32(4);
    let k10 = b.k_u32(10);
    for j in 0..4u32 {
        let kj = b.k_u32(j);
        b.mul(Ty::U32, idx, lane, k4);
        b.add_u32(idx, idx, kj);
        b.mul(Ty::U32, v, lane, k10);
        b.add_u32(v, v, kj);
        b.st_u32(tm, idx, v);
    }
    // TMEM stores are tcgen-proxy writes: order them before the loads.
    b.push(Instr::TcgenWait { st: true });
    for j in 0..4u32 {
        let kj = b.k_u32(j);
        b.mul(Ty::U32, idx, lane, k4);
        b.add_u32(idx, idx, kj);
        b.ld_u32(v, tm, idx);
        b.st_u32(out, idx, v);
    }
    b.exit();
    let mut prog = b.build();
    {
        let d = prog.buffers.iter_mut().find(|d| d.name == "acc_tmem").expect("tmem buffer");
        d.shape = vec![DimExpr::Const(128), DimExpr::Const(4)];
    }
    prog.requirements.implicit_tmem = true;
    scenario("implicit_tmem", Module::new(vec![prog]), inputs(vec![("out", u32_buf(vec![0; 128]))]))
}

pub fn fp4_store_desc() -> crate::semantics::TensorMapDesc {
    crate::semantics::TensorMapDesc {
        global_address: 0,
        rank: 2,
        elem: Some(Dtype::E2M1),
        global_dim: [40, 2, 1, 1, 1],
        global_stride: [32, 0, 0, 0, 0],
        box_dim: [32, 2, 1, 1, 1],
        element_stride: [1; 5],
        ..Default::default()
    }
}

pub fn fp4_tma_store() -> Scenario {
    let mut b = ProgramBuilder::new("fp4_tma_store", 32);
    let _dst = b.global("dst", Dtype::U8);
    let tile = b.shared("tile", Dtype::U8, 64);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let v = b.reg(Ty::U32);
    let w = b.reg(Ty::U8);
    let sa = b.reg(Ty::U32);
    let tmap = b.reg(Ty::U64);
    let idx = b.reg(Ty::U32);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k2 = b.k_u32(2);
    let k15 = b.k_u32(15);
    let k16 = b.k_u32(16);
    let k32 = b.k_u32(32);
    let k1 = b.k_u32(1);
    for half in [k0, k32] {
        b.add_u32(idx, lane, half);
        b.binary(BinOp::And, Ty::U32, v, idx, k15);
        b.mul(Ty::U32, v, v, k16);
        let t = b.reg(Ty::U32);
        b.binary(BinOp::Div, Ty::U32, t, idx, k2);
        b.add_u32(v, v, t);
        b.add_u32(v, v, k1);
        b.cast(Ty::U32, Ty::U8, w, v);
        b.st(Ty::U8, tile, idx, w);
    }
    b.smem_addr(sa, tile, k0);
    let tmap_pc = b.push(Instr::Nop);
    b.fence(FenceKind::ProxyAsync(Some(AddrSpace::Shared)), Sem::Weak, Scope::Cta);
    let full = b.k_u32(u32::MAX);
    b.push(Instr::WarpSync { membermask: full });
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    let kc = b.k_i32(32);
    let kr = b.k_i32(0);
    b.site("fp4_tma_store", 1);
    b.push(Instr::Tma(Box::new(TmaArgs {
        dir: TmaDir::Store,
        mode: TmaMode::Tile,
        tmap: tmap.into(),
        tmap_space: AddrSpace::Generic,
        coords: vec![kc, kr],
        im2col_offsets: vec![],
        smem: sa.into(),
        smem_space: AddrSpace::Shared,
        completion: BulkCompletion::Group,
        multicast: None,
        cta_group: 0,
        overrides: vec![],
        report: None,
        mods: MemMods::default(),
    })));
    b.push(Instr::AsyncCommit { domain: Domain::Bulk });
    b.push(Instr::AsyncWait { domain: Domain::Bulk, n: 0, read: false });
    b.no_site();
    b.end_if();
    b.exit();
    let mut prog = b.build();
    let pid = ParamId(prog.host_abi.len() as u32);
    let buf = Buf(prog.buffers.len() as u32);
    prog.buffers.push(BufferDecl {
        name: "tmap".into(),
        space: crate::arena::Space::Param,
        dtype: Ty::U8,
        shape: vec![DimExpr::Const(128)],
        strides: vec![],
        param_slot: Some(pid),
        base: 0,
        byte_len: Some(DimExpr::Const(128)),
        align: 64,
        view_of: None,
        sync_words: false,
        address: None,
        base_reg: None,
    });
    prog.host_abi.push(ParamSlot {
        name: "tmap".into(),
        local_name: "tmap".into(),
        aliases: vec![],
        kind: ParamKind::TensorMap,
        dtype: None,
        shape: vec![],
        tensor_map: None,
        implicit_base: None,
        buf: Some(buf),
    });
    let kz = match k0 {
        Operand::Const(c) => c,
        _ => unreachable!(),
    };
    prog.code[tmap_pc.0 as usize] = Instr::AddrOf { dst: tmap, buf, offset: Operand::Const(kz) };
    prog.validate().expect("valid");
    scenario(
        "fp4_tma_store",
        Module::new(vec![prog]),
        inputs(vec![
            ("dst", ArgValue::Buffer { bytes: vec![0xee; 64], valid: None }),
            ("tmap", ArgValue::TensorMapOf { base: "dst".into(), offset: 0, desc: fp4_store_desc() }),
        ]),
    )
}

pub fn physical_sregs() -> Scenario {
    let mut b = ProgramBuilder::new("physical_sregs", 32);
    b.grid(3, 1, 1);
    let out = b.global("out", Dtype::U64);
    let cta = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let idx = b.reg(Ty::U32);
    let v = b.reg(Ty::U64);
    b.read_special(cta, SpecialReg::CtaLinear);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k5 = b.k_u32(5);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    for (i, r) in [SpecialReg::SmId, SpecialReg::Clock, SpecialReg::Clock64, SpecialReg::GlobalTimer, SpecialReg::GridId].into_iter().enumerate() {
        let ki = b.k_u32(i as u32);
        b.read_special(v, r);
        b.mul(Ty::U32, idx, cta, k5);
        b.add_u32(idx, idx, ki);
        b.st(Ty::U64, out, idx, v);
    }
    b.end_if();
    b.exit();
    scenario("physical_sregs", b.build_module(), inputs(vec![("out", ArgValue::Buffer { bytes: vec![0xab; 15 * 8], valid: None })]))
}

pub fn multicast_outside_cluster() -> Scenario {
    let mut b = ProgramBuilder::new("multicast_outside_cluster", 32);
    b.cluster(1, 1, 1);
    let bar = b.shared("bar", Dtype::U64, 1);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let m = b.reg(Ty::U32);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k2 = b.k_u32(2);
    b.smem_addr(m, bar, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.mbar_init(m, 1);
    b.site("multicast_arrive", 1);
    b.push(Instr::MbarArrive(MbarArriveArgs {
        mbar: m.into(),
        space: AddrSpace::SharedCluster,
        count: None,
        expect_tx: None,
        drop: false,
        no_complete: false,
        sem: Sem::Release,
        scope: Scope::Cluster,
        multicast: Some(k2),
        state: None,
    }));
    b.no_site();
    b.end_if();
    b.exit();
    scenario("multicast_outside_cluster", b.build_module(), Inputs::default())
}

pub fn tmem_subword() -> Scenario {
    let mut b = ProgramBuilder::new("tmem_subword", 32);
    let out = b.global("out", Dtype::U16);
    let cells = b.global("cells", Dtype::U32);
    let tm = b.per_lane("h_tmem", crate::arena::Space::Tmem, Dtype::U16, 128 * 4);
    let tw = b.per_lane("w_tmem", crate::arena::Space::Tmem, Dtype::U32, 128 * 2);
    let lane = b.reg(Ty::U32);
    let idx = b.reg(Ty::U32);
    let v = b.reg(Ty::U32);
    let h = b.reg(Ty::U16);
    let c = b.reg(Ty::U32);
    b.lane_id(lane);
    let k2 = b.k_u32(2);
    let k4 = b.k_u32(4);
    let k100 = b.k_u32(100);
    for j in 0..4u32 {
        let kj = b.k_u32(j);
        b.mul(Ty::U32, idx, lane, k4);
        b.add_u32(idx, idx, kj);
        b.mul(Ty::U32, v, lane, k100);
        b.add_u32(v, v, kj);
        b.cast(Ty::U32, Ty::U16, h, v);
        b.st(Ty::U16, tm, idx, h);
    }
    b.push(Instr::TcgenWait { st: true });
    for j in 0..4u32 {
        let kj = b.k_u32(j);
        b.mul(Ty::U32, idx, lane, k4);
        b.add_u32(idx, idx, kj);
        b.ld(Ty::U16, h, tm, idx);
        b.st(Ty::U16, out, idx, h);
    }
    // Element 1 is the high half of cell 0.
    let k1 = b.k_u32(1);
    let kbeef = b.konst(Ty::U16, 0xbeef);
    b.mul(Ty::U32, idx, lane, k4);
    b.add_u32(idx, idx, k1);
    b.st(Ty::U16, tm, idx, kbeef);
    b.push(Instr::TcgenWait { st: true });
    b.mul(Ty::U32, idx, lane, k2);
    b.ld_u32(c, tw, idx);
    b.st_u32(cells, lane, c);
    b.exit();
    let mut prog = b.build();
    for d in prog.buffers.iter_mut() {
        // TMEM view shapes count 32-bit cells per row: 4 u16 = 2 cells.
        if d.name == "h_tmem" {
            d.shape = vec![DimExpr::Const(128), DimExpr::Const(2)];
        }
        if d.name == "w_tmem" {
            d.shape = vec![DimExpr::Const(128), DimExpr::Const(2)];
        }
    }
    prog.requirements.implicit_tmem = true;
    scenario(
        "tmem_subword",
        Module::new(vec![prog]),
        inputs(vec![("out", ArgValue::Buffer { bytes: vec![0; 256], valid: None }), ("cells", u32_buf(vec![0; 32]))]),
    )
}

pub fn tmem_f16_rows() -> Scenario {
    let mut b = ProgramBuilder::new("tmem_f16_rows", 64);
    let out = b.global("out", Dtype::U16);
    let tm = b.per_lane("physical", crate::arena::Space::Tmem, Dtype::F16, 128 * 8);
    let tid = b.reg(Ty::U32);
    let idx = b.reg(Ty::U32);
    let h = b.reg(Ty::U16);
    let v = b.reg(Ty::U32);
    b.thread_rank(tid);
    let k8 = b.k_u32(8);
    for j in 0..8u32 {
        let kj = b.k_u32(j);
        b.mul(Ty::U32, idx, tid, k8);
        b.add_u32(idx, idx, kj);
        b.add_u32(v, idx, kj);
        b.cast(Ty::U32, Ty::U16, h, v);
        b.st(Ty::U16, tm, idx, h);
    }
    b.push(Instr::TcgenWait { st: true });
    for j in 0..8u32 {
        let kj = b.k_u32(j);
        b.mul(Ty::U32, idx, tid, k8);
        b.add_u32(idx, idx, kj);
        b.ld(Ty::U16, h, tm, idx);
        b.st(Ty::U16, out, idx, h);
    }
    b.exit();
    let mut prog = b.build();
    for d in prog.buffers.iter_mut() {
        if d.name == "physical" {
            d.shape = vec![DimExpr::Const(128), DimExpr::Const(4)];
        }
    }
    prog.requirements.implicit_tmem = true;
    scenario("tmem_f16_rows", Module::new(vec![prog]), inputs(vec![("out", ArgValue::Buffer { bytes: vec![0; 64 * 16], valid: None })]))
}

pub fn cp_async_mbar_publish() -> Scenario {
    let mut b = ProgramBuilder::new("cp_async_mbar_publish", 64);
    let input = b.global("in", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let bar = b.shared("bar", Dtype::U64, 1);
    let sm = b.shared("s", Dtype::U32, 32);
    let tid = b.reg(Ty::U32);
    let w = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let barr = b.reg(Ty::U32);
    let sa = b.reg(Ty::U32);
    let ga = b.reg(Ty::U64);
    let v = b.reg(Ty::U32);
    b.thread_rank(tid);
    b.warp_id(w);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    b.smem_addr(barr, bar, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, tid, k0);
    b.if_(p);
    b.mbar_init(barr, 32);
    b.end_if();
    b.fence(FenceKind::MbarrierInit, Sem::Release, Scope::Cluster);
    b.bar_sync(0);
    b.compare(CmpOp::Eq, Ty::U32, p, w, k0);
    b.if_(p);
    b.smem_addr(sa, sm, lane);
    b.addr_of(ga, input, lane);
    b.site("cp_async", 1);
    b.push(Instr::CpAsync { dst: sa.into(), src: ga.into(), cp_size: 4, src_size: None, ignore_src: None, mods: MemMods::default() });
    b.site("cp_async_mbar_arrive", 2);
    b.push(Instr::CpAsyncMbarArrive { mbar: barr.into(), space: AddrSpace::Shared, noinc: true });
    b.no_site();
    b.else_();
    b.site("consumer_wait", 3);
    b.mbar_wait_parity(barr, k0);
    b.no_site();
    b.ld_u32(v, sm, lane);
    b.st_u32(out, lane, v);
    b.end_if();
    b.exit();
    scenario("cp_async_mbar_publish", b.build_module(), inputs(vec![("in", u32_buf((0..32).map(|i| i * 11 + 1))), ("out", u32_buf([0; 32]))]))
}

/// The box rows are `0 - neg_rows` with `neg_rows` an int32 -4, which also
/// checks scalar sign extension.
pub fn tma_load_param_box() -> Scenario {
    let mut s = tma_load();
    let prog = &mut s.module.kernels[0];
    let pid = ParamId(prog.host_abi.len() as u32);
    prog.host_abi.push(ParamSlot {
        name: "neg_rows".into(),
        local_name: "neg_rows".into(),
        aliases: vec![],
        kind: ParamKind::Scalar,
        dtype: Some(Ty::S32),
        shape: vec![],
        tensor_map: None,
        implicit_base: None,
        buf: None,
    });
    let src = ParamId(prog.host_abi.iter().position(|p| p.name == "src").expect("src") as u32);
    let slot = prog.host_abi.iter_mut().find(|p| p.name == "tmap").expect("tmap");
    slot.tensor_map = Some(TensorMapSpec {
        dtype: Dtype::F32,
        rank: 2,
        global_dim: vec![DimExpr::Const(TMA_COLS as i64), DimExpr::Const(TMA_ROWS as i64)],
        global_stride: vec![DimExpr::Const(TMA_COLS as i64 * 4)],
        box_dim: vec![DimExpr::Const(TMA_COLS as i64), DimExpr::Sub(Box::new(DimExpr::Const(0)), Box::new(DimExpr::Param(pid)))],
        element_stride: vec![DimExpr::Const(1), DimExpr::Const(1)],
        interleave: 0,
        swizzle: 0,
        l2_promotion: 0,
        oob_fill: 0,
        base_offset: DimExpr::Const(0),
        force_cu_dtype: None,
    });
    slot.implicit_base = Some(src);
    prog.validate().expect("valid");
    s.inputs.args.remove("tmap");
    s.inputs.args.insert("neg_rows".into(), ArgValue::Scalar((-(TMA_BOX_ROWS as i32)) as u32 as u64));
    s.name = "tma_load_param_box";
    s
}

/// Deliberately racy or only meaningful with a specific configuration: not in
/// [`all`].
pub fn special() -> Vec<Scenario> {
    vec![mbar_latch(), tcgen_exclusive_576("sm_107f"), implicit_tmem(), tmem_subword(), tmem_f16_rows(), cross_cluster_flag(false), cross_cluster_sb(), cp_async_no_wait(), word_history_overflow(MAX_HISTORY_PROBE), readonly_proxy("after"), readonly_proxy("cross_cta"), tcgen_ld_wide(false), tma_under_delivery_full_warp(), divergent_named_barrier("other_id"), divergent_named_barrier("exit"), alu_div_by_zero_lane7(), divergent_stuck_wait()]
}

pub const MAX_HISTORY_PROBE: u32 = (crate::interp::aux::MAX_WORD_HISTORY as u32) + 8;

pub fn all() -> Vec<Scenario> {
    vec![
        vector_add(),
        cluster_partial_arrive(false),
        atomic_count_wait(4),
        wait_until_chain(6),
        addr_of_vector_buffer(),
        tcgen_mma_f16_default(),
        tcgen_mma_collectors(true),
        tcgen_mma_collectors(false),
        tcgen_mma_sparse(),
        clc_task_steal(),
        cas128(),
        tmap_replace_generic_shared(),
        ptx_op_per_signature(),
        generic_load(false),
        discard_at(0),
        st_bulk_size(16),
        mapa_isspacep(),
        polled_flag_words(),
        copy_report_16(true),
        tcgen_alloc_lanes_read(),
        divergent_named_barrier("same"),
        tcgen_ld_wide(true),
        readonly_proxy("clean"),
        readonly_proxy("disjoint"),
        divergent_if_else(),
        nested_loops(),
        mbarrier_producer_consumer(),
        named_barrier(),
        elect_region(),
        loop_budget(),
        deadlock_wait(),
        deadlock_spin(),
        uninit_read(),
        oob(),
        divergent_wait_arrive(),
        cp_async_copy(),
        wait_until_flag(),
        scalar_loop(50),
        warp_ldst(20),
        tcgen_ld_st(),
        tma_load(),
        copy_report(),
        divergent_syncwarp(),
        moe_synthetic(12, 3),
        matrix_roundtrip(),
        tcgen_cp_ld(),
        bulk_masked_copy(),
        bulk_reduce(6),
        break_then_barrier(),
        setmaxnreg_launch_bounds(),
        exit_then_barrier(false),
        exit_then_barrier(true),
        bounded_probe_loop(),
        nested_spin_break(),
        load_flag_spin(true),
        load_flag_spin(false),
        cross_cluster_flag(true),
        bulk_wait_read(),
        lane_split_mbarrier(),
        mbar_init_partial_alias(),
        atom_b128(),
        st_async_copy(),
        tcgen_after_dealloc(),
        wait_until_pred_reads(),
        divergent_nesting(),
        param_aperture(false),
        param_aperture(true),
        setmaxnreg_default_budget(),
        aliased_views(),
        hint_ops(true),
        hint_ops(false),
        bulk_applypriority_misaligned(),
        tcgen_cp_ld_with(true),
        tcgen_exclusive_576("sm_100a"),
        reg_buffer_uninit(),
        mapa_cluster_arrive(),
        tma_load_param_box(),
        cp_async_mbar_publish(),
        fp4_tma_store(),
        physical_sregs(),
        multicast_outside_cluster(),
    ]
}
