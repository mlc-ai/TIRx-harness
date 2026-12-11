//! Replays one launch's steps in another linearization of the causal order (tools/docs/megaverify/effect-contract.md
//! sections 7 and 9). The graph is built from the explicit references of the effects alone.

use std::collections::{BTreeSet, HashMap};

use crate::arena::AllocId;
use crate::effect::{Agent, Effect, EffectSink, ObjId, Step, WriteRef};
use crate::observe::{LaunchInfo, Side, WarpId};
use crate::sync::completion::AsyncId;

/// How to choose among the steps whose predecessors were all delivered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The recorded order.
    Identity,
    /// Uniformly at random (`seed`).
    Random(u64),
    /// The step recorded last.
    Reverse,
    /// The agent delivered last, while it has a ready step.
    Runahead,
    /// One step per agent in turn.
    RoundRobin,
}

impl Mode {
    pub fn parse(text: &str) -> Option<Mode> {
        let (name, seed) = text.split_once(':').map_or((text, 0), |(n, s)| (n, s.parse().unwrap_or(0)));
        Some(match name {
            "identity" => Mode::Identity,
            "random" => Mode::Random(seed),
            "reverse" => Mode::Reverse,
            "runahead" => Mode::Runahead,
            "roundrobin" => Mode::RoundRobin,
            _ => return None,
        })
    }
}

/// The predecessors of each step (indices into `steps`, all smaller: the recorded order is a linearization).
pub fn causal_predecessors(steps: &[Step]) -> Vec<Vec<usize>> {
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); steps.len()];
    let mut last_of: HashMap<Agent, usize> = HashMap::new();
    let mut issue_of: HashMap<AsyncId, usize> = HashMap::new();
    let mut done_of: HashMap<(AsyncId, Side), usize> = HashMap::new();
    let mut completes_to: HashMap<(ObjId, u64), Vec<AsyncId>> = HashMap::new();
    let mut init_of: HashMap<ObjId, usize> = HashMap::new();
    let mut closed: HashMap<(ObjId, u64), usize> = HashMap::new();
    let mut contributions: HashMap<(ObjId, u64), Vec<usize>> = HashMap::new();
    // The waits of each generation since the object's latest init: they precede the next generation's close.
    let mut waits: HashMap<ObjId, HashMap<u64, Vec<usize>>> = HashMap::new();
    let mut step_of: HashMap<crate::effect::StepId, usize> = HashMap::new();
    let mut alloc_begin: HashMap<AllocId, usize> = HashMap::new();
    let mut alloc_users: HashMap<AllocId, Vec<usize>> = HashMap::new();
    let mut word_allocs: BTreeSet<AllocId> = BTreeSet::new();
    let mut word_chain: HashMap<AllocId, usize> = HashMap::new();
    // The host's declarations of an allocation's words (launch start): before every step that references it.
    let mut declared: HashMap<AllocId, usize> = HashMap::new();
    let mut rendezvous: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut after_rendezvous: HashMap<WarpId, u64> = HashMap::new();

    for (i, step) in steps.iter().enumerate() {
        let mut p: Vec<usize> = Vec::new();
        step_of.insert(step.id, i);
        if let Some(&prev) = last_of.get(&step.id.agent) {
            p.push(prev);
        }
        last_of.insert(step.id.agent, i);
        match step.id.agent {
            Agent::Async(op) => p.extend(issue_of.get(&op).copied()),
            Agent::Warp(w) => {
                if let Some(id) = after_rendezvous.remove(&w) {
                    p.extend(rendezvous.get(&id).into_iter().flatten().copied());
                }
            }
            Agent::Host | Agent::Barrier(_) => {}
        }
        let mut allocs: Vec<AllocId> = Vec::new();
        let mut word_write = false;
        for e in &step.effects {
            e.referenced_allocs(&mut allocs);
            if let Some((obj, gen)) = e.contribution(step.id.agent) {
                if let Some(g) = gen.checked_sub(1) {
                    p.extend(closed.get(&(obj, g)).copied());
                }
                // Every contribution, an asynchronous completion with its phase too, precedes the generation's close.
                contributions.entry((obj, gen)).or_default().push(i);
            }
            if let Some((obj, gen)) = e.waited_generation() {
                waits.entry(obj).or_default().entry(gen).or_default().push(i);
            }
            match e {
                Effect::Access { alloc, kind, atomic, written, reads_from, .. } => {
                    if word_allocs.contains(alloc) && (*atomic || !written.is_empty() || *kind != crate::observe::AccessKind::Read) {
                        word_write = true;
                    }
                    for (_, w) in reads_from {
                        if let WriteRef::Write { step, .. } = w {
                            p.extend(step_of.get(step).copied());
                        }
                    }
                }
                Effect::AsyncIssue(issue) => {
                    issue_of.insert(issue.op, i);
                    for t in &issue.completes {
                        completes_to.entry((t.obj, t.gen)).or_default().push(issue.op);
                    }
                }
                Effect::AsyncDone { side, .. } => {
                    if let Agent::Async(op) = step.id.agent {
                        done_of.insert((op, *side), i);
                    }
                }
                Effect::AsyncObserved { op, side, .. } => {
                    p.extend(done_of.get(&(*op, *side)).copied());
                    p.extend(issue_of.get(op).copied());
                }
                Effect::BarrierInit { obj, .. } => {
                    init_of.insert(*obj, i);
                    waits.remove(obj);
                }
                Effect::Arrive { obj, .. } | Effect::ExpectTx { obj, .. } | Effect::CompleteTx { obj, .. } | Effect::ArriveOn { obj, .. } => p.extend(init_of.get(obj).copied()),
                Effect::GenClosed { obj, gen } => {
                    p.extend(contributions.remove(&(*obj, *gen)).into_iter().flatten().filter(|&j| j != i));
                    for op in completes_to.remove(&(*obj, *gen)).unwrap_or_default() {
                        p.extend(done_of.get(&(op, Side::Write)).copied());
                    }
                    if let Some(g) = gen.checked_sub(1) {
                        p.extend(waits.get_mut(obj).and_then(|w| w.remove(&g)).into_iter().flatten().filter(|&j| j != i));
                    }
                    closed.insert((*obj, *gen), i);
                }
                Effect::Wait { obj, gen: Some(gen), .. } => p.extend(closed.get(&(*obj, *gen)).copied()),
                Effect::Wait { obj, gen: None, .. } => p.extend(init_of.get(obj).copied()),
                Effect::WordWait { verdicts, .. } => {
                    for (_, accepted, observed) in verdicts {
                        for w in accepted.iter().chain(std::iter::once(observed)) {
                            if let WriteRef::Write { step, .. } = w {
                                p.extend(step_of.get(step).copied());
                            }
                        }
                    }
                }
                Effect::DeclareWord { alloc, .. } => {
                    word_allocs.insert(*alloc);
                    word_write = true;
                    if step.id.agent == Agent::Host {
                        declared.insert(*alloc, i);
                    }
                }
                Effect::AllocBegin { alloc, .. } => {
                    alloc_begin.insert(*alloc, i);
                }
                Effect::AllocEnd { alloc } => {
                    p.extend(alloc_users.remove(alloc).into_iter().flatten());
                }
                Effect::Rendezvous { id, .. } => {
                    rendezvous.entry(*id).or_default().push(i);
                    if let Agent::Warp(w) = step.id.agent {
                        after_rendezvous.insert(w, *id);
                    }
                }
                _ => {}
            }
        }
        allocs.sort_unstable();
        allocs.dedup();
        for a in allocs {
            p.extend(alloc_begin.get(&a).copied());
            p.extend(declared.get(&a).copied());
            alloc_users.entry(a).or_default().push(i);
            if word_write && word_allocs.contains(&a) {
                if let Some(&prev) = word_chain.get(&a) {
                    p.push(prev);
                }
                word_chain.insert(a, i);
            }
        }
        p.retain(|&j| j < i);
        p.sort_unstable();
        p.dedup();
        preds[i] = p;
    }
    preds
}

/// One linearization of `preds` chosen by `mode`.
pub fn linearize(steps: &[Step], preds: &[Vec<usize>], mode: Mode) -> Vec<usize> {
    let n = steps.len();
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut missing: Vec<usize> = vec![0; n];
    for (i, p) in preds.iter().enumerate() {
        missing[i] = p.len();
        for &j in p {
            succs[j].push(i);
        }
    }
    let mut ready: BTreeSet<usize> = (0..n).filter(|&i| missing[i] == 0).collect();
    let mut order = Vec::with_capacity(n);
    let mut rng = match mode {
        Mode::Random(seed) => seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
        _ => 1,
    };
    let mut last_agent: Option<Agent> = None;
    while !ready.is_empty() {
        let pick = match mode {
            Mode::Identity => *ready.iter().next().expect("nonempty"),
            Mode::Reverse => *ready.iter().next_back().expect("nonempty"),
            Mode::Random(_) => {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                *ready.iter().nth((rng % ready.len() as u64) as usize).expect("nonempty")
            }
            Mode::Runahead => ready
                .iter()
                .find(|&&i| Some(steps[i].id.agent) == last_agent)
                .or_else(|| ready.iter().next())
                .copied()
                .expect("nonempty"),
            Mode::RoundRobin => ready
                .iter()
                .find(|&&i| last_agent.is_none_or(|a| steps[i].id.agent > a))
                .or_else(|| ready.iter().min_by_key(|&&i| steps[i].id.agent))
                .copied()
                .expect("nonempty"),
        };
        ready.remove(&pick);
        last_agent = Some(steps[pick].id.agent);
        order.push(pick);
        for &s in &succs[pick] {
            missing[s] -= 1;
            if missing[s] == 0 {
                ready.insert(s);
            }
        }
    }
    assert_eq!(order.len(), n, "the causal graph has a cycle");
    order
}

/// Buffers a launch's steps and hands them to `inner` in the linearization `mode` chooses.
pub struct Permuting<S: EffectSink> {
    pub inner: S,
    mode: Mode,
    steps: Vec<Step>,
    /// The recorded order and the replayed one of the last launch (for checks of the replay itself).
    pub last: Option<(Vec<crate::effect::StepId>, Vec<crate::effect::StepId>)>,
}

impl<S: EffectSink> Permuting<S> {
    pub fn new(inner: S, mode: Mode) -> Self {
        Permuting { inner, mode, steps: Vec::new(), last: None }
    }
}

impl<S: EffectSink> EffectSink for Permuting<S> {
    fn begin_launch(&mut self, info: &LaunchInfo<'_>) {
        self.steps.clear();
        self.inner.begin_launch(info);
    }

    fn step(&mut self, step: &Step) {
        self.steps.push(step.clone());
    }

    fn end_launch(&mut self, info: &LaunchInfo<'_>) {
        let steps = std::mem::take(&mut self.steps);
        let preds = causal_predecessors(&steps);
        let order = linearize(&steps, &preds, self.mode);
        for &i in &order {
            self.inner.step(&steps[i]);
        }
        self.last = Some((steps.iter().map(|s| s.id).collect(), order.iter().map(|&i| steps[i].id).collect()));
        self.inner.end_launch(info);
    }

    fn continue_after_launch(&mut self) -> bool {
        self.inner.continue_after_launch()
    }
}
