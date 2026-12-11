use numsim_core::dtype::{Dtype, Ty};
use numsim_core::interp::WarpState;
use numsim_core::observe::{CtaId, NoopObserver, WarpId};
use numsim_core::program::*;
use numsim_core::sched::{self, RunStatus};
use numsim_core::testutil::scenarios::{inputs, u32_buf};
use numsim_core::testutil::ProgramBuilder;
use numsim_core::value::WarpMask;

const PER_LANE: [SpecialReg; 10] = [
    SpecialReg::LaneId,
    SpecialReg::ThreadInCta,
    SpecialReg::Tid(Axis::X),
    SpecialReg::Tid(Axis::Y),
    SpecialReg::Tid(Axis::Z),
    SpecialReg::LaneMaskEq,
    SpecialReg::LaneMaskLt,
    SpecialReg::LaneMaskLe,
    SpecialReg::LaneMaskGt,
    SpecialReg::LaneMaskGe,
];

fn reference(s: SpecialReg, block: [u32; 3], t: u64) -> u64 {
    let (bx, by) = (block[0] as u64, block[1] as u64);
    let lane = t % 32;
    let mask = |f: fn(u64, u64) -> bool| (0..32u64).filter(|&i| f(i, lane)).fold(0u64, |m, i| m | 1 << i);
    match s {
        SpecialReg::LaneId => lane,
        SpecialReg::ThreadInCta => t,
        SpecialReg::Tid(Axis::X) => t % bx,
        SpecialReg::Tid(Axis::Y) => (t / bx) % by,
        SpecialReg::Tid(Axis::Z) => t / (bx * by),
        SpecialReg::LaneMaskEq => mask(|i, l| i == l),
        SpecialReg::LaneMaskLt => mask(|i, l| i < l),
        SpecialReg::LaneMaskLe => mask(|i, l| i <= l),
        SpecialReg::LaneMaskGt => mask(|i, l| i > l),
        SpecialReg::LaneMaskGe => mask(|i, l| i >= l),
        _ => unreachable!(),
    }
}

fn run_shape(block: [u32; 3]) {
    let threads = block[0] * block[1] * block[2];
    let mut regs = PER_LANE.to_vec();
    regs.extend([SpecialReg::NTid(Axis::X), SpecialReg::WarpInCta, SpecialReg::ActiveMask]);
    let nreg = regs.len() as u32;
    let mut b = ProgramBuilder::new("special_equiv", threads);
    b.block(block[0], block[1], block[2]);
    let out = b.global("out", Dtype::U32);
    let t = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let odd = b.reg(Ty::PRED);
    let bit = b.reg(Ty::U32);
    let v = b.reg(Ty::U32);
    let v8 = b.reg(Ty::U8);
    let w = b.reg(Ty::U32);
    let idx = b.reg(Ty::U32);
    b.read_special(t, SpecialReg::ThreadInCta);
    b.lane_id(lane);
    let k1 = b.k_u32(1);
    b.binary(BinOp::And, Ty::U32, bit, lane, k1);
    b.compare(CmpOp::Eq, Ty::U32, odd, bit, k1);
    let k3n = b.k_u32(3 * nreg);
    b.mul(Ty::U32, idx, t, k3n);
    let sentinel = b.k_u32(0xdead_beef);
    for (k, &s) in regs.iter().enumerate() {
        let k = k as u32;
        b.read_special(v, s);
        let o = b.k_u32(3 * k);
        b.add_u32(w, idx, o);
        b.st_u32(out, w, v);
        b.mov(v, sentinel);
        b.if_(odd);
        b.read_special(v, s);
        b.end_if();
        let o = b.k_u32(3 * k + 1);
        b.add_u32(w, idx, o);
        b.st_u32(out, w, v);
        b.read_special(v8, s);
        b.cast(Ty::U8, Ty::U32, v, v8);
        let o = b.k_u32(3 * k + 2);
        b.add_u32(w, idx, o);
        b.st_u32(out, w, v);
    }
    b.exit();
    let n = (threads * 3 * nreg) as usize;
    let o = sched::run_with_config(
        &b.build_module(),
        &inputs(vec![("out", u32_buf(vec![0; n]))]),
        &mut NoopObserver,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(o.status, RunStatus::Completed, "{block:?}: {:?}", o.status);
    let got: Vec<u32> = o.outputs.buffers["out"].0.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let warps = threads.div_ceil(32);
    for t in 0..threads as u64 {
        let warp = t / 32;
        let live = if warp + 1 == warps as u64 && !threads.is_multiple_of(32) { (1u64 << (threads % 32)) - 1 } else { 0xffff_ffff };
        let odd_lanes = live & 0xaaaa_aaaa;
        for (k, &s) in regs.iter().enumerate() {
            let (full, half) = match s {
                SpecialReg::NTid(_) => (block[0] as u64, block[0] as u64),
                SpecialReg::WarpInCta => (warp, warp),
                SpecialReg::ActiveMask => (live, odd_lanes),
                _ => (reference(s, block, t), reference(s, block, t)),
            };
            let base = (t as usize) * 3 * regs.len() + 3 * k;
            let ctx = format!("block {block:?} thread {t} {s:?}");
            assert_eq!(got[base] as u64, full & 0xffff_ffff, "{ctx} full mask");
            let want_half = if t % 2 == 1 { half & 0xffff_ffff } else { 0xdead_beef };
            assert_eq!(got[base + 1] as u64, want_half, "{ctx} odd lanes");
            assert_eq!(got[base + 2] as u64, full & 0xff, "{ctx} u8 destination");
        }
    }
}

#[test]
fn read_special_matches_ptx_definition() {
    for block in [[64, 4, 1], [33, 3, 2], [8, 8, 4], [1, 1, 1], [96, 1, 1], [5, 7, 3]] {
        run_shape(block);
    }
}

#[test]
fn spin_hash_memo_is_exact() {
    let mut w = WarpState::new(WarpId(0), CtaId(0), 0, 40, WarpMask::ALL);
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for step in 0..2000 {
        match next() % 6 {
            0 | 1 => {}
            2 => {
                let s = (next() % 40) as u32;
                let l = (next() % 32) as usize;
                w.reg_mut(s)[l] = next();
            }
            3 => {
                let s = (next() % 40) as u32;
                let l = (next() % 32) as usize;
                let v = w.regs.get(s)[l];
                w.reg_mut(s)[l] = v;
            }
            4 => w.active = WarpMask(next() as u32),
            _ => {
                let s = (next() % 40) as u32;
                w.reg_mut(s)[3] ^= 1;
                assert_eq!(w.spin_hash(), w.spin_hash_uncached(), "step {step} flipped");
                w.reg_mut(s)[3] ^= 1;
            }
        }
        assert_eq!(w.spin_hash(), w.spin_hash_uncached(), "step {step}");
    }
}

#[test]
fn register_file_starts_zeroed() {
    for n in [0usize, 1, 7, 4096] {
        let w = WarpState::new(WarpId(1), CtaId(0), 1, n, WarpMask::ALL);
        assert_eq!(w.regs.regs.len(), n);
        assert!(w.regs.regs.iter().all(|s| s.iter().all(|&v| v == 0)));
    }
}

#[test]
fn tcgen_ld_fast_path_matches_per_lane_path() {
    use numsim_core::observe::RecordingObserver;
    let mut b = ProgramBuilder::new("tcgen_ld_equiv", 128);
    let out = b.global("out", Dtype::U32);
    let slot = b.shared("taddr", Dtype::U32, 1);
    let tid = b.reg(Ty::U32);
    let w = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let sa = b.reg(Ty::U32);
    let t = b.reg(Ty::U32);
    let t2 = b.reg(Ty::U32);
    let lanebits = b.reg(Ty::U32);
    let idx = b.reg(Ty::U32);
    let src: Vec<Reg> = (0..64).map(|_| b.reg(Ty::U32)).collect();
    let v: Vec<Reg> = (0..64).map(|_| b.reg(Ty::U32)).collect();
    let v2: Vec<Reg> = (0..64).map(|_| b.reg(Ty::U32)).collect();
    b.thread_rank(tid);
    b.warp_id(w);
    let k0 = b.k_u32(0);
    let k32 = b.k_u32(32);
    let k64 = b.k_u32(64);
    let k16 = b.k_u32(16);
    let k128 = b.k_u32(128);
    for (j, &r) in src.iter().enumerate() {
        let kj = b.k_u32(j as u32 * 7919 + 1);
        b.mul(Ty::U32, r, tid, k64);
        b.add_u32(r, r, kj);
    }
    let sentinel = b.k_u32(0xdead_beef);
    for &r in &v2 {
        b.mov(r, sentinel);
    }
    b.smem_addr(sa, slot, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, w, k0);
    b.if_(p);
    b.push(Instr::TcgenAlloc { dst: sa.into(), ncols: k64, cta_group: 1, exclusive: false });
    b.end_if();
    b.bar_sync(0);
    b.ld_u32(t, slot, k0);
    b.mul(Ty::U32, lanebits, w, k32);
    b.binary(BinOp::Shl, Ty::U32, lanebits, lanebits, k16);
    b.add_u32(t2, t, lanebits);
    b.push(Instr::TcgenSt(Box::new(TcgenStArgs {
        srcs: src.iter().map(|&r| r.into()).collect(),
        taddr: t2.into(),
        row: k0,
        col: k0,
        shape: TcShape::S32x32b,
        num: 64,
        unpack: false,
    })));
    b.push(Instr::TcgenWait { st: true });
    let ld = |b: &mut ProgramBuilder, dsts: &[Reg]| {
        b.push(Instr::TcgenLd(Box::new(TcgenLdArgs {
            dsts: dsts.to_vec(),
            taddr: t2.into(),
            row: k0,
            col: k0,
            shape: TcShape::S32x32b,
            num: 64,
            pack: false,
            red: None,
            red_abs: false,
            red_nan: false,
            spcompress: false,
        })));
        b.push(Instr::TcgenWait { st: false });
    };
    ld(&mut b, &v);
    ld(&mut b, &v2);
    for (j, (&a, &c)) in v.iter().zip(&v2).enumerate() {
        let kj = b.k_u32(j as u32);
        let kj2 = b.k_u32(64 + j as u32);
        b.mul(Ty::U32, idx, tid, k128);
        b.add_u32(idx, idx, kj);
        b.st_u32(out, idx, a);
        b.mul(Ty::U32, idx, tid, k128);
        b.add_u32(idx, idx, kj2);
        b.st_u32(out, idx, c);
    }
    b.bar_sync(0);
    b.if_(p);
    b.push(Instr::TcgenDealloc { taddr: t.into(), ncols: k64, cta_group: 1, exclusive: false });
    b.push(Instr::TcgenRelinquish { cta_group: 1 });
    b.end_if();
    b.exit();
    let m = b.build_module();
    let inp = inputs(vec![("out", u32_buf(vec![0; 128 * 128]))]);
    let fast = sched::run_with_config(&m, &inp, &mut NoopObserver, &Default::default()).unwrap();
    let slow = sched::run_with_config(&m, &inp, &mut RecordingObserver::new(), &Default::default()).unwrap();
    assert_eq!(fast.status, RunStatus::Completed, "{:?}", fast.status);
    assert_eq!(fast.status, slow.status);
    assert_eq!(fast.outputs, slow.outputs);
    let got: Vec<u32> = fast.outputs.buffers["out"].0.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    for tid in 0..128u32 {
        for j in 0..64u32 {
            let want = tid * 64 + j * 7919 + 1;
            assert_eq!(got[(tid * 128 + j) as usize], want, "thread {tid} column {j}");
            assert_eq!(got[(tid * 128 + 64 + j) as usize], want, "thread {tid} column {j} second load");
        }
    }
}

#[test]
fn reg_indexed_uniform_and_per_lane() {
    for (ty, dt) in [(Ty::U32, Dtype::U32), (Ty::U64, Dtype::U64)] {
        let mut b = ProgramBuilder::new("reg_indexed", 64);
        let out = b.global("out", dt);
        let lane = b.reg(Ty::U32);
        let tid = b.reg(Ty::U32);
        let q = b.reg(Ty::U32);
        let wide = b.reg(ty);
        let v = b.reg(ty);
        let idx = b.reg(Ty::U32);
        let arr: Vec<Reg> = (0..4).map(|_| b.reg(ty)).collect();
        let base = arr[0];
        b.lane_id(lane);
        b.thread_rank(tid);
        let k3 = b.k_u32(3);
        let k8 = b.k_u32(8);
        b.cast(Ty::U32, ty, wide, tid);
        for (j, &r) in arr.iter().enumerate() {
            let kj = b.k_u32(1000 * (j as u32 + 1));
            b.add_u32(q, tid, kj);
            b.cast(Ty::U32, ty, r, q);
        }
        let k2 = b.k_u32(2);
        b.push(Instr::StoreRegIndexed { base, len: 4, idx: k2, value: wide.into() });
        b.mov(idx, k3);
        b.push(Instr::LoadRegIndexed { dst: v, base, len: 4, idx: idx.into() });
        b.mul(Ty::U32, q, tid, k8);
        b.st(ty, out, q, v);
        b.binary(BinOp::And, Ty::U32, idx, lane, k3);
        b.push(Instr::LoadRegIndexed { dst: v, base, len: 4, idx: idx.into() });
        let k1 = b.k_u32(1);
        b.add_u32(q, q, k1);
        b.st(ty, out, q, v);
        let k7 = b.k_u32(7);
        b.add_u32(q, tid, k7);
        b.cast(Ty::U32, ty, wide, q);
        b.push(Instr::StoreRegIndexed { base, len: 4, idx: idx.into(), value: wide.into() });
        for j in 0..4u32 {
            let kj = b.k_u32(j);
            b.push(Instr::LoadRegIndexed { dst: v, base, len: 4, idx: kj });
            b.mul(Ty::U32, q, tid, k8);
            let o = b.k_u32(2 + j);
            b.add_u32(q, q, o);
            b.st(ty, out, q, v);
        }
        b.exit();
        let n = 64 * 8;
        let bytes = dt.mem_bytes() as usize;
        let o = sched::run_with_config(
            &b.build_module(),
            &inputs(vec![("out", numsim_core::sched::ArgValue::Buffer { bytes: vec![0; n * bytes], valid: None })]),
            &mut NoopObserver,
            &Default::default(),
        )
        .unwrap();
        assert_eq!(o.status, RunStatus::Completed, "{ty:?}: {:?}", o.status);
        let raw = &o.outputs.buffers["out"].0;
        let got = |i: usize| -> u64 {
            let mut w = [0u8; 8];
            w[..bytes].copy_from_slice(&raw[i * bytes..(i + 1) * bytes]);
            u64::from_le_bytes(w)
        };
        for t in 0..64u64 {
            let l = t % 32;
            let init = |j: u64| t + 1000 * (j + 1);
            let after_store = |j: u64| if j == 2 { t } else { init(j) };
            assert_eq!(got((t * 8) as usize), after_store(3), "{ty:?} t{t} uniform load");
            assert_eq!(got((t * 8 + 1) as usize), after_store(l & 3), "{ty:?} t{t} per-lane load");
            for j in 0..4u64 {
                let want = if j == (l & 3) { t + 7 } else { after_store(j) };
                assert_eq!(got((t * 8 + 2 + j) as usize), want, "{ty:?} t{t} element {j}");
            }
        }
    }
    let mut b = ProgramBuilder::new("reg_indexed_oob", 32);
    let v = b.reg(Ty::U32);
    let arr: Vec<Reg> = (0..4).map(|_| b.reg(Ty::U32)).collect();
    let k9 = b.k_u32(9);
    b.push(Instr::LoadRegIndexed { dst: v, base: arr[0], len: 4, idx: k9 });
    b.exit();
    let o = sched::run_with_config(&b.build_module(), &Default::default(), &mut NoopObserver, &Default::default()).unwrap();
    match o.status {
        RunStatus::Error(e) => assert_eq!(e.lanes, WarpMask::lane(0), "{e:?}"),
        other => panic!("expected an out-of-bounds error, got {other:?}"),
    }
}

#[test]
fn vector_store_fast_path() {
    let v4 = Ty::vector(Dtype::U32, 4);
    let mut b = ProgramBuilder::new("vec_store", 64);
    let inp = b.global("inp", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let sh = b.shared("sh", Dtype::U32, 64 * 4);
    let tid = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let bit = b.reg(Ty::U32);
    let odd = b.reg(Ty::PRED);
    let i4 = b.reg(Ty::U32);
    let j4 = b.reg(Ty::U32);
    let v = b.reg(v4);
    let w = b.reg(v4);
    b.thread_rank(tid);
    b.lane_id(lane);
    let k1 = b.k_u32(1);
    let k4 = b.k_u32(4);
    let k63 = b.k_u32(63);
    b.binary(BinOp::And, Ty::U32, bit, lane, k1);
    b.compare(CmpOp::Eq, Ty::U32, odd, bit, k1);
    b.mul(Ty::U32, i4, tid, k4);
    b.ld(v4, v, inp, i4);
    b.binary(BinOp::Sub, Ty::U32, j4, k63, tid);
    b.mul(Ty::U32, j4, j4, k4);
    b.st(v4, sh, j4, v);
    b.bar_sync(0);
    b.ld(v4, w, sh, i4);
    b.st(v4, out, i4, w);
    b.if_(odd);
    b.st(v4, out, i4, v);
    b.end_if();
    b.exit();
    let input: Vec<u32> = (0..256u32).map(|x| x.wrapping_mul(2654435761)).collect();
    let o = sched::run_with_config(
        &b.build_module(),
        &inputs(vec![("inp", u32_buf(input.clone())), ("out", u32_buf(vec![0; 256]))]),
        &mut NoopObserver,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(o.status, RunStatus::Completed, "{:?}", o.status);
    let got: Vec<u32> = o.outputs.buffers["out"].0.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    for t in 0..64usize {
        let src = if t % 2 == 1 { t } else { 63 - t };
        for e in 0..4 {
            assert_eq!(got[t * 4 + e], input[src * 4 + e], "thread {t} element {e}");
        }
    }
}

#[test]
fn scalar_load_into_its_index_register() {
    #[derive(Default)]
    struct Reads(Vec<(u8, u64, u64)>);
    impl numsim_core::observe::Observer for Reads {
        fn access(&mut self, a: &numsim_core::observe::Access<'_>) {
            self.0.extend(a.spans.iter().map(|s| (s.lane, s.span.start, s.span.len)));
        }
    }
    let mut b = ProgramBuilder::new("chase", 32);
    let next = b.global("next", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    let i = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    b.lane_id(lane);
    b.mov(i, lane);
    b.ld_u32(i, next, i);
    b.st_u32(out, lane, i);
    b.exit();
    let next_vals: Vec<u32> = (0..64u32).map(|k| (k + 32) % 64).collect();
    let mut obs = Reads::default();
    let o = sched::run_with_config(
        &b.build_module(),
        &inputs(vec![("next", u32_buf(next_vals.clone())), ("out", u32_buf(vec![0; 32]))]),
        &mut obs,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(o.status, RunStatus::Completed, "{:?}", o.status);
    let got: Vec<u32> = o.outputs.buffers["out"].0.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(got, next_vals[..32]);
    let reads: Vec<(u8, u64, u64)> = obs.0[..32].to_vec();
    let want: Vec<(u8, u64, u64)> = (0..32u8).map(|l| (l, l as u64 * 4, 4)).collect();
    assert_eq!(reads, want);
}

/// The trap stops the launch while other warps' deferred register files are
/// still unallocated.
#[test]
fn deferred_register_files() {
    fn trap_program(pad: u32) -> numsim_core::Module {
        let mut b = ProgramBuilder::new("deferred_trap", 64);
        b.grid(3, 1, 1);
        for _ in 0..pad {
            b.reg(Ty::U32);
        }
        let f = b.konst(Ty::PRED, 0);
        b.push(Instr::Assert { cond: f, msg: None });
        b.exit();
        b.build_module()
    }
    let slots = numsim_core::interp::DEFER_REGS_BYTES / 256;
    let big = sched::run_with_config(&trap_program(slots as u32 + 8), &Default::default(), &mut NoopObserver, &Default::default()).unwrap();
    let small = sched::run_with_config(&trap_program(0), &Default::default(), &mut NoopObserver, &Default::default()).unwrap();
    match (&big.status, &small.status) {
        (RunStatus::Error(a), RunStatus::Error(b)) => {
            assert_eq!((a.kind.clone(), a.warp, a.pc, a.lanes, &a.message), (b.kind.clone(), b.warp, b.pc, b.lanes, &b.message));
        }
        other => panic!("expected the trap in both runs, got {other:?}"),
    }
    assert_eq!(big.stats, small.stats);

    let mut b = ProgramBuilder::new("deferred_regs", 64);
    b.grid(2, 1, 1);
    let out = b.global("out", Dtype::U32);
    let tid = b.reg(Ty::U32);
    let cta = b.reg(Ty::U32);
    let idx = b.reg(Ty::U32);
    for _ in 0..slots + 8 {
        b.reg(Ty::U32);
    }
    let far = b.reg(Ty::U32);
    b.thread_rank(tid);
    b.read_special(cta, SpecialReg::CtaLinear);
    let k3 = b.k_u32(3);
    b.mul(Ty::U32, far, tid, k3);
    let k64 = b.k_u32(64);
    b.mul(Ty::U32, idx, cta, k64);
    b.add_u32(idx, idx, tid);
    b.add_u32(far, far, cta);
    b.st_u32(out, idx, far);
    b.exit();
    let o = sched::run_with_config(&b.build_module(), &inputs(vec![("out", u32_buf(vec![0; 128]))]), &mut NoopObserver, &Default::default()).unwrap();
    assert_eq!(o.status, RunStatus::Completed, "{:?}", o.status);
    let got: Vec<u32> = o.outputs.buffers["out"].0.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    for c in 0..2u32 {
        for t in 0..64u32 {
            assert_eq!(got[(c * 64 + t) as usize], t * 3 + c);
        }
    }
}

#[derive(Default)]
struct Counting(u64);
impl numsim_core::observe::Observer for Counting {
    fn access(&mut self, _: &numsim_core::observe::Access<'_>) {
        self.0 += 1;
    }
    fn sync(&mut self, _: &numsim_core::observe::SyncEvent) {
        self.0 += 1;
    }
}

#[test]
fn mma_uninit_findings_do_not_depend_on_the_observer() {
    use numsim_core::arena::BitSet;
    use numsim_core::sched::ArgValue;
    use numsim_core::testutil::scenarios::{tcgen_mma_f16, MmaSpec, MMA_K, MMA_M};
    let f16 = numsim_oplib::scalar::cuda_f32_to_fp16_bits;
    let a: Vec<u16> = (0..MMA_M * MMA_K).map(|i| f16((i % 7) as f32 - 3.0)).collect();
    let b: Vec<u16> = (0..16 * MMA_K).map(|i| f16((i % 3) as f32 - 1.0)).collect();
    let mut checked = 0;
    for (uninit_d, holes, short_a) in [(true, false, false), (false, true, false), (false, false, true), (true, true, true)] {
        let spec = MmaSpec { accumulate: true, init_d: if uninit_d { None } else { Some(1.0) }, two_issuers: false, collectors: &[], sparse: false };
        let mut s = tcgen_mma_f16(spec, &a, &b);
        if holes {
            if let Some(ArgValue::Buffer { bytes, valid }) = s.inputs.args.get_mut("a") {
                let mut v = BitSet::new(bytes.len() as u64, true);
                for w in (0..bytes.len() as u64 / 4).step_by(5) {
                    v.set_range(w * 4, 4, false);
                }
                *valid = Some(v);
            }
        }
        if short_a {
            // The kernel copies only the first 1000 of A's 1024 words into
            // shared memory: the MMA reads never-written shared bytes.
            let k = &mut s.module.kernels[0];
            let n = k.consts.iter_mut().filter(|c| c.bits == 1024).map(|c| c.bits = 1000).count();
            assert_eq!(n, 1);
        }
        for workers in [1, 8] {
            s.config.workers = workers;
            let plain = sched::run_with_config(&s.module, &s.inputs, &mut NoopObserver, &s.config).unwrap();
            let mut c = Counting::default();
            let seen = sched::run_with_config(&s.module, &s.inputs, &mut c, &s.config).unwrap();
            assert!(c.0 > 0);
            assert!(!plain.diagnostics.is_empty(), "uninit_d {uninit_d} holes {holes} short_a {short_a}: expected findings");
            assert_eq!(format!("{:?}", plain.diagnostics), format!("{:?}", seen.diagnostics), "uninit_d {uninit_d} holes {holes} short_a {short_a} w{workers}");
            assert_eq!(format!("{:?}{:?}", plain.status, plain.outputs), format!("{:?}{:?}", seen.status, seen.outputs));
            checked += 1;
        }
    }
    assert_eq!(checked, 8);
}
