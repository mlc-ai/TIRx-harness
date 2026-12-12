use numsim_core::dtype::{Dtype, Ty};
use numsim_core::observe::{Access, Actor, NoopObserver, Observer, SyncEvent, SyncKind};
use numsim_core::program::*;
use numsim_core::sched::{self, ArgValue, Inputs, RunConfig, RunOutcome, RunStatus};
use numsim_core::testutil::scenarios::{self, Scenario};
use numsim_core::testutil::ProgramBuilder;
use numsim_core::Module;

fn u32_buf(v: impl IntoIterator<Item = u32>) -> ArgValue {
    scenarios::u32_buf(v)
}

fn u32s(o: &RunOutcome, name: &str) -> Vec<u32> {
    o.outputs.buffers[name].0.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

#[derive(Default)]
struct WordOracle {
    writers: Vec<u32>,
    verdicts: Vec<(u32, u32, Vec<usize>, usize)>,
    h: u64,
}

impl WordOracle {
    fn mix(&mut self, s: &str) {
        for b in s.bytes() {
            self.h = (self.h ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
}

fn warp_of(a: Actor) -> u32 {
    match a {
        Actor::Warp { warp, .. } => warp.0,
        _ => u32::MAX,
    }
}

impl Observer for WordOracle {
    fn wants_word_history(&self) -> bool {
        true
    }
    fn access(&mut self, a: &Access<'_>) {
        if a.declared_word && a.writes() {
            for _ in a.spans.iter() {
                self.writers.push(warp_of(a.actor));
            }
        }
        let s = format!("{:?}/{:?}/{:?}/{:?}/{:?}/{:?}", a.actor, a.site, a.alloc, a.kind, a.spans, a.declared_word);
        self.mix(&s);
    }
    fn sync(&mut self, e: &SyncEvent) {
        if let SyncKind::WaitVerdicts { verdicts, .. } = &e.kind {
            for v in verdicts {
                let acc: Vec<usize> =
                    v.accepted.iter().enumerate().flat_map(|(w, bits)| (0..64).filter(move |b| bits >> b & 1 == 1).map(move |b| w * 64 + b)).collect();
                self.verdicts.push((warp_of(e.actor), v.observed, acc, self.writers.len()));
            }
        }
        let s = format!("{e:?}");
        self.mix(&s);
    }
}

fn own_value_flags(ctas: u32) -> Scenario {
    let mut b = ProgramBuilder::new("own_value_flags", 32);
    b.grid(ctas, 1, 1);
    let flag = b.global("flag", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    b.declare_sync_words(flag);
    let lane = b.reg(Ty::U32);
    let cta = b.reg(Ty::U32);
    let mine = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let fa = b.reg(Ty::U64);
    let got = b.reg(Ty::U32);
    let arg = b.reg(Ty::U32);
    let res = b.reg(Ty::PRED);
    b.lane_id(lane);
    b.read_special(cta, SpecialReg::CtaLinear);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    b.addr_of(fa, flag, k0);
    b.add_u32(mine, cta, k1);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.site("publish", 1);
    b.push(Instr::StoreAddr { ty: Ty::U32, addr: fa.into(), space: AddrSpace::Generic, value: mine.into(), sem: Sem::Release, scope: Scope::Gpu, mods: MemMods::default() });
    b.site("wait_until", 2);
    let placeholder = b.push(Instr::Nop);
    b.no_site();
    b.st_u32(out, cta, got);
    b.end_if();
    b.exit();
    let mut prog = b.build();
    let start = Pc(prog.code.len() as u32);
    prog.code.push(Instr::Compare { op: CmpOp::Eq, ty: Ty::U32, dst: res, a: arg.into(), b: mine.into() });
    prog.code_sites.push(numsim_core::site::SiteId::NONE);
    prog.preds.push(PredProgram { arg, start, end: Pc(start.0 + 1), result: res, reads_memory: false });
    prog.code[placeholder.0 as usize] = Instr::WaitUntil {
        dst: got,
        addr: fa.into(),
        ty: Ty::U32,
        space: AddrSpace::Generic,
        sem: Sem::Acquire,
        scope: Scope::Gpu,
        pred: PredId(0),
        captures: vec![mine],
        comparison: None,
    };
    prog.validate().expect("valid");
    let inputs: Inputs = scenarios::inputs(vec![("flag", u32_buf([0])), ("out", u32_buf(vec![0; ctas as usize]))]);
    let config = RunConfig { loop_budget: 1 << 40, ..RunConfig::default() };
    Scenario { name: "own_value_flags", module: Module::new(vec![prog]), inputs, config }
}

fn run(s: &Scenario, workers: usize, obs: &mut dyn Observer) -> RunOutcome {
    run_seed(s, workers, s.config.seed, obs)
}

fn run_seed(s: &Scenario, workers: usize, seed: u64, obs: &mut dyn Observer) -> RunOutcome {
    let cfg = RunConfig { workers, seed, ..s.config.clone() };
    sched::run_with_config(&s.module, &s.inputs, obs, &cfg).expect("run starts")
}

/// Neither poll is a round-start read (each reads its own write), so the
/// replay order is partition order; partition 1 computes its verdict on its
/// local history (launch entries + its own write), whose indices differ from
/// the merged history's, where partition 0's write comes first.
#[test]
fn same_round_writers_each_waiting_on_their_own_value() {
    for workers in [1usize, 8] {
        let s = own_value_flags(2);
        let mut obs = WordOracle::default();
        let o = run(&s, workers, &mut obs);
        assert_eq!(o.status, RunStatus::Completed, "{:?}", o.status);
        assert_eq!(u32s(&o, "out"), vec![1, 2]);
        check_verdicts(&obs);
    }
}

/// Only for `own_value_flags`, where each waiter is the only writer of its
/// value.
fn check_verdicts(obs: &WordOracle) {
    assert!(!obs.verdicts.is_empty());
    for (waiter, observed, acc, delivered) in &obs.verdicts {
        assert_eq!(*observed as usize, *delivered, "observed index vs delivered writes (writers {:?}): {:?}", obs.writers, obs.verdicts);
        for &i in acc {
            assert!(i >= 1 && i <= obs.writers.len(), "accepted index {i} out of range: {:?}", obs.verdicts);
            assert_eq!(obs.writers[i - 1], *waiter, "accepted index {i} names warp {}'s write, not the waiter {waiter}'s: writers {:?}", obs.writers[i - 1], obs.writers);
        }
    }
}

#[test]
fn two_writers_and_a_poller_number_like_the_delivery() {
    let s = own_value_flags(3);
    let mut a = WordOracle::default();
    let o1 = run(&s, 1, &mut a);
    let mut b = WordOracle::default();
    let o8 = run(&s, 8, &mut b);
    assert_eq!(o1.status, o8.status);
    assert_eq!(o1.outputs, o8.outputs);
    assert_eq!(a.h, b.h, "observer stream differs between 1 and 8 workers");
}

#[test]
fn wait_satisfied_by_serial_phase_writes_numbers_like_the_delivery() {
    for workers in [1usize, 8] {
        let s = scenarios::atomic_count_wait(3);
        let mut obs = WordOracle::default();
        let o = run(&s, workers, &mut obs);
        assert_eq!(o.status, RunStatus::Completed, "{:?}", o.status);
        assert_eq!(obs.verdicts.len(), 3, "{:?}", obs.verdicts);
        for (_, observed, acc, delivered) in &obs.verdicts {
            assert_eq!(*observed as usize, *delivered, "{:?}", obs.verdicts);
            // count == 3 is the 3rd write: exactly index 3.
            assert_eq!(acc, &vec![3], "{:?} writers {:?}", obs.verdicts, obs.writers);
        }
    }
}

#[test]
fn history_overflow_is_worker_independent() {
    let mut seen = None;
    for workers in [1usize, 8] {
        let s = scenarios::word_history_overflow((1 << 16) + 8);
        let mut obs = WordOracle::default();
        let o = run(&s, workers, &mut obs);
        assert!(matches!(o.status, RunStatus::Incomplete { .. }), "{:?}", o.status);
        let now = (format!("{:?}", o.status), obs.h);
        if let Some(prev) = &seen {
            assert_eq!(prev, &now, "workers {workers}");
        }
        seen = Some(now);
    }
}

#[test]
fn every_scenario_is_observer_and_worker_independent() {
    let mut failures = Vec::new();
    for s in scenarios::all() {
        for seed in [0u64, 3, 11] {
            let plain = run_seed(&s, 1, seed, &mut NoopObserver);
            let mut o1 = WordOracle::default();
            let w1 = run_seed(&s, 1, seed, &mut o1);
            let mut o8 = WordOracle::default();
            let w8 = run_seed(&s, 8, seed, &mut o8);
            let key = |o: &RunOutcome| (format!("{:?}", o.status), o.outputs.clone(), o.stats.clone());
            if key(&plain) != key(&w1) {
                failures.push(format!("{} seed {seed}: observer changes the run: {:?} vs {:?}", s.name, plain.status, w1.status));
            }
            if key(&w1) != key(&w8) || o1.h != o8.h {
                failures.push(format!("{} seed {seed}: 1 vs 8 workers differ (stream equal: {})", s.name, o1.h == o8.h));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn every_scenario_is_pin_independent() {
    let mut failures = Vec::new();
    for s in scenarios::all() {
        for seed in [0u64, 3] {
            let mut o_ref = WordOracle::default();
            let reference = run_seed(&s, 8, seed, &mut o_ref);
            let reference_plain = run_seed(&s, 8, seed, &mut NoopObserver);
            let key = |o: &RunOutcome| (format!("{:?}", o.status), o.outputs.clone(), o.stats.clone(), format!("{:?}", o.diagnostics));
            for workers in [1usize, 8, 32] {
                let cfg = RunConfig { workers, seed, pin_workers: true, ..s.config.clone() };
                let mut o = WordOracle::default();
                let pinned = sched::run_with_config(&s.module, &s.inputs, &mut o, &cfg).expect("run starts");
                if key(&pinned) != key(&reference) || o.h != o_ref.h {
                    failures.push(format!("{} seed {seed}: pinned at {workers} workers differs from unpinned (stream equal: {})", s.name, o.h == o_ref.h));
                }
                let plain = sched::run_with_config(&s.module, &s.inputs, &mut NoopObserver, &cfg).expect("run starts");
                if key(&plain) != key(&reference_plain) {
                    failures.push(format!("{} seed {seed}: pinned at {workers} workers without an observer differs", s.name));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

const MAX: u32 = numsim_core::interp::aux::MAX_WORD_HISTORY as u32;
const SENTINEL: u32 = 0xFFFF_FFFF;

/// A huge quantum lets each writer's store loop finish in one slice, so both
/// writers' stores land in one round.
fn overflow_writers(stores: [u32; 2], atoms: [u32; 2], finals: [u32; 2]) -> Scenario {
    let mut b = ProgramBuilder::new("overflow_writers", 32);
    b.grid(3, 1, 1);
    let flag = b.global("flag", Dtype::U32);
    let ns = b.global("ns", Dtype::U32);
    let na = b.global("na", Dtype::U32);
    let fin = b.global("fin", Dtype::U32);
    b.declare_sync_words(flag);
    let lane = b.reg(Ty::U32);
    let cta = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let k = b.reg(Ty::U32);
    let n = b.reg(Ty::U32);
    let v = b.reg(Ty::U32);
    let old = b.reg(Ty::U32);
    let fa = b.reg(Ty::U64);
    let got = b.reg(Ty::U32);
    let arg = b.reg(Ty::U32);
    let res = b.reg(Ty::PRED);
    b.lane_id(lane);
    b.read_special(cta, SpecialReg::CtaLinear);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k2 = b.k_u32(2);
    let ks = b.k_u32(SENTINEL);
    b.addr_of(fa, flag, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.compare(CmpOp::Lt, Ty::U32, p, cta, k2);
    b.if_(p);
    b.ld_u32(n, ns, cta);
    b.mov(k, k0);
    b.loop_begin();
    b.compare(CmpOp::Lt, Ty::U32, p, k, n);
    b.loop_if(p);
    b.add_u32(v, k, k2);
    b.push(Instr::StoreAddr { ty: Ty::U32, addr: fa.into(), space: AddrSpace::Generic, value: v.into(), sem: Sem::Relaxed, scope: Scope::Gpu, mods: MemMods::default() });
    b.add_u32(k, k, k1);
    b.loop_end();
    b.ld_u32(n, na, cta);
    b.mov(k, k0);
    b.loop_begin();
    b.compare(CmpOp::Lt, Ty::U32, p, k, n);
    b.loop_if(p);
    b.push(Instr::Atom { op: AtomOp::Add, ty: Ty::U32, dst: Some(old), addr: fa.into(), space: AddrSpace::Global, value: k1, cmp: None, sem: Sem::Relaxed, scope: Scope::Gpu, ftz: false });
    b.add_u32(k, k, k1);
    b.loop_end();
    b.ld_u32(v, fin, cta);
    b.push(Instr::StoreAddr { ty: Ty::U32, addr: fa.into(), space: AddrSpace::Generic, value: v.into(), sem: Sem::Release, scope: Scope::Gpu, mods: MemMods::default() });
    b.else_();
    b.site("wait_until", 1);
    let placeholder = b.push(Instr::Nop);
    b.no_site();
    b.end_if();
    b.end_if();
    b.exit();
    let mut prog = b.build();
    let start = Pc(prog.code.len() as u32);
    let Operand::Const(sc) = ks else { unreachable!() };
    prog.code.push(Instr::Compare { op: CmpOp::Eq, ty: Ty::U32, dst: res, a: arg.into(), b: Operand::Const(sc) });
    prog.code_sites.push(numsim_core::site::SiteId::NONE);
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
    let inputs: Inputs = scenarios::inputs(vec![("flag", u32_buf([0])), ("ns", u32_buf(stores)), ("na", u32_buf(atoms)), ("fin", u32_buf(finals))]);
    let config = RunConfig { loop_budget: 1 << 40, quantum: 1 << 30, ..RunConfig::default() };
    Scenario { name: "overflow_writers", module: Module::new(vec![prog]), inputs, config }
}

fn overflow_is_incomplete_everywhere(s: &Scenario) -> usize {
    let mut seen: Option<(String, u64, usize)> = None;
    for workers in [1usize, 8] {
        let mut obs = WordOracle::default();
        let o = run(s, workers, &mut obs);
        match &o.status {
            RunStatus::Incomplete { reason, .. } => assert!(reason.contains("history"), "{reason}"),
            other => panic!("workers {workers}: expected incomplete, got {other:?}"),
        }
        assert!(obs.verdicts.is_empty(), "a verdict over a truncated history: {:?}", obs.verdicts);
        let now = (format!("{:?}", o.status), obs.h, obs.writers.len());
        if let Some(prev) = &seen {
            assert_eq!(prev, &now, "workers {workers} differ from workers 1");
        }
        seen = Some(now);
    }
    seen.unwrap().2
}

#[test]
fn history_overflow_crossed_only_in_the_partition_merge() {
    let each = MAX / 2 + 4;
    let s = overflow_writers([each - 1, each - 1], [0, 0], [SENTINEL, SENTINEL]); // + the sentinel store
    let writes = overflow_is_incomplete_everywhere(&s);
    assert_eq!(writes, 2 * each as usize, "every write is still delivered to the observer");
}

/// The parallel phase brings the history to MAX - 2; the serial-phase
/// atomics (one instruction per round per writer) cross MAX.
#[test]
fn history_overflow_crossed_in_the_serial_phase() {
    // Only CTA 0's last store releases the waiter, after all atomics.
    let s = overflow_writers([MAX - 2, 0], [3, 1], [SENTINEL, 0]);
    overflow_is_incomplete_everywhere(&s);
}

fn observer_independent(s: &Scenario) {
    for workers in [1usize, 8] {
        let plain = run(s, workers, &mut NoopObserver);
        let mut obs = WordOracle::default();
        let watched = run(s, workers, &mut obs);
        assert_eq!(
            (format!("{:?}", plain.status), &plain.outputs),
            (format!("{:?}", watched.status), &watched.outputs),
            "{}: the observer changes the run at {workers} workers",
            s.name
        );
    }
}

#[test]
fn word_history_overflow_is_observer_independent() {
    let each = MAX / 2 + 4;
    observer_independent(&overflow_writers([each - 1, each - 1], [0, 0], [SENTINEL, SENTINEL]));
}

/// The current value 5 accepts, but the historical value 0 divides by zero.
fn pred_faults_on_history() -> Scenario {
    let mut b = ProgramBuilder::new("pred_faults_on_history", 64);
    let flag = b.global("flag", Dtype::U32);
    let out = b.global("out", Dtype::U32);
    b.declare_sync_words(flag);
    let w = b.reg(Ty::U32);
    let lane = b.reg(Ty::U32);
    let p = b.reg(Ty::PRED);
    let fa = b.reg(Ty::U64);
    let got = b.reg(Ty::U32);
    let arg = b.reg(Ty::U32);
    let q = b.reg(Ty::U32);
    let res = b.reg(Ty::PRED);
    b.warp_id(w);
    b.lane_id(lane);
    let k0 = b.k_u32(0);
    let k1 = b.k_u32(1);
    let k5 = b.k_u32(5);
    let k20 = b.k_u32(20);
    let k100 = b.k_u32(100);
    b.addr_of(fa, flag, k0);
    b.compare(CmpOp::Eq, Ty::U32, p, w, k1);
    b.if_(p);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.push(Instr::StoreAddr { ty: Ty::U32, addr: fa.into(), space: AddrSpace::Generic, value: k0, sem: Sem::Relaxed, scope: Scope::Gpu, mods: MemMods::default() });
    b.push(Instr::StoreAddr { ty: Ty::U32, addr: fa.into(), space: AddrSpace::Generic, value: k5, sem: Sem::Release, scope: Scope::Gpu, mods: MemMods::default() });
    b.end_if();
    b.end_if();
    b.bar_sync(0);
    b.compare(CmpOp::Eq, Ty::U32, p, w, k0);
    b.if_(p);
    b.compare(CmpOp::Eq, Ty::U32, p, lane, k0);
    b.if_(p);
    b.site("wait_until", 1);
    let placeholder = b.push(Instr::Nop);
    b.no_site();
    b.st_u32(out, k0, got);
    b.end_if();
    b.end_if();
    b.exit();
    let mut prog = b.build();
    let start = Pc(prog.code.len() as u32);
    prog.code.push(Instr::Binary { op: BinOp::Div, ty: Ty::U32, dst: q, a: k100, b: arg.into() });
    prog.code.push(Instr::Compare { op: CmpOp::Eq, ty: Ty::U32, dst: res, a: q.into(), b: k20 });
    prog.code_sites.push(numsim_core::site::SiteId::NONE);
    prog.code_sites.push(numsim_core::site::SiteId::NONE);
    prog.preds.push(PredProgram { arg, start, end: Pc(start.0 + 2), result: res, reads_memory: false });
    prog.code[placeholder.0 as usize] =
        Instr::WaitUntil { dst: got, addr: fa.into(), ty: Ty::U32, space: AddrSpace::Generic, sem: Sem::Acquire, scope: Scope::Gpu, pred: PredId(0), captures: vec![], comparison: None };
    prog.validate().expect("valid");
    let inputs: Inputs = scenarios::inputs(vec![("flag", u32_buf([1])), ("out", u32_buf([0]))]);
    let config = RunConfig { loop_budget: 1 << 40, ..RunConfig::default() };
    Scenario { name: "pred_faults_on_history", module: Module::new(vec![prog]), inputs, config }
}

#[test]
fn pred_faults_on_history_completes_unobserved() {
    let s = pred_faults_on_history();
    let o = run(&s, 1, &mut NoopObserver);
    assert_eq!(o.status, RunStatus::Completed, "{:?}", o.status);
    assert_eq!(u32s(&o, "out"), vec![5]);
}

#[test]
fn predicate_fault_on_history_is_observer_independent() {
    observer_independent(&pred_faults_on_history());
}

#[test]
fn malformed_sync_words_is_observer_independent() {
    let mut s = scenarios::wait_until_flag();
    let flag = s.module.kernels[0].buffers.iter().position(|b| b.name == "flag").unwrap();
    s.module.kernels[0].buffers[flag].dtype = numsim_core::dtype::Ty::scalar(Dtype::E2M1);
    observer_independent(&s);
}
