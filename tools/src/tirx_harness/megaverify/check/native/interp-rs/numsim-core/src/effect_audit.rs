//! Checks that a step stream keeps the delivery contract (tools/docs/megaverify/effect-contract.md section 7). Diagnostic only.

use std::collections::{HashMap, HashSet};

use crate::arena::AllocId;
use crate::effect::{Agent, Effect, EffectSink, ObjId, Step, StepId, WriteRef};
use crate::observe::LaunchInfo;
use crate::sync::completion::AsyncId;

#[derive(Default)]
pub struct EffectAudit {
    delivered: HashSet<StepId>,
    last_seq: HashMap<Agent, u64>,
    issued: HashSet<AsyncId>,
    closed: HashSet<(ObjId, u64)>,
    /// The generations closed since the object's latest `BarrierInit`.
    closed_since_init: HashMap<ObjId, HashSet<u64>>,
    ended_agents: HashSet<Agent>,
    ended_allocs: HashSet<AllocId>,
    begun_allocs: HashSet<AllocId>,
    /// Allocations referenced before any `AllocBegin` of this launch (allocations of earlier launches stay live).
    early_refs: HashMap<AllocId, StepId>,
    /// Allocations a warp or an asynchronous operation referenced: the host declares their words before.
    used: HashSet<AllocId>,
    /// The latest write delivered of each declared word: coherence order is delivery order.
    last_write: HashMap<(AllocId, u64, u64), WriteRef>,
    pub steps: u64,
    /// Read-modify-writes of declared words whose overwritten write was checked (`rmw-after-last-write`).
    pub rmws: u64,
    /// Violations: (rule, description); at most `LIMIT` kept, all counted.
    pub violations: Vec<(&'static str, String)>,
    pub counts: HashMap<&'static str, u64>,
}

const LIMIT: usize = 20;

impl EffectAudit {
    fn violation(&mut self, rule: &'static str, text: impl FnOnce() -> String) {
        *self.counts.entry(rule).or_insert(0) += 1;
        if self.violations.len() < LIMIT {
            self.violations.push((rule, text()));
        }
    }
}

impl EffectSink for EffectAudit {
    fn begin_launch(&mut self, _info: &LaunchInfo<'_>) {
        let (steps, rmws, violations, counts) = (self.steps, self.rmws, std::mem::take(&mut self.violations), std::mem::take(&mut self.counts));
        *self = EffectAudit { steps, rmws, violations, counts, ..Default::default() };
    }

    fn step(&mut self, step: &Step) {
        self.steps += 1;
        let id = step.id;
        if !self.delivered.insert(id) {
            self.violation("unique-id", || format!("{id:?} delivered twice"));
        }
        if let Some(&last) = self.last_seq.get(&id.agent) {
            if id.seq <= last && id.agent != Agent::Host {
                self.violation("agent-order", || format!("{id:?} after seq {last}"));
            }
        }
        self.last_seq.insert(id.agent, id.seq);
        if self.ended_agents.contains(&id.agent) {
            self.violation("after-agent-end", || format!("{id:?}"));
        }
        if let Agent::Async(op) = id.agent {
            if !self.issued.contains(&op) {
                self.violation("async-before-issue", || format!("{id:?}"));
            }
        }
        for e in &step.effects {
            let mut referenced = Vec::new();
            e.referenced_allocs(&mut referenced);
            for alloc in referenced {
                if id.agent != Agent::Host {
                    self.used.insert(alloc);
                }
                if !self.begun_allocs.contains(&alloc) {
                    self.early_refs.entry(alloc).or_insert(id);
                }
                if self.ended_allocs.contains(&alloc) {
                    self.violation("after-alloc-end", || format!("{id:?} references {alloc:?}"));
                }
            }
            if let Some((obj, gen)) = e.contribution(id.agent) {
                if gen > 0 && !self.closed_since_init.get(&obj).is_some_and(|c| c.contains(&(gen - 1))) {
                    self.violation("contribution-before-close", || format!("{id:?} joins {obj:?} gen {gen} before gen {} closed", gen - 1));
                }
                if self.closed_since_init.get(&obj).is_some_and(|c| c.contains(&gen)) {
                    self.violation("contribution-after-close", || format!("{id:?} joins {obj:?} gen {gen} after it closed"));
                }
            }
            if let Some((obj, gen)) = e.waited_generation() {
                if self.closed_since_init.get(&obj).is_some_and(|c| c.contains(&(gen + 1))) {
                    self.violation("wait-after-next-close", || format!("{id:?} waits on {obj:?} gen {gen} after gen {} closed", gen + 1));
                }
            }
            match e {
                Effect::AllocBegin { alloc, .. } => {
                    self.begun_allocs.insert(*alloc);
                    if let Some(early) = self.early_refs.get(alloc).copied() {
                        let alloc = *alloc;
                        self.violation("before-alloc-begin", || format!("{early:?} references {alloc:?} before {id:?} begins it"));
                    }
                }
                Effect::AsyncIssue(issue) => {
                    self.issued.insert(issue.op);
                }
                Effect::DeclareWord { alloc, .. } if id.agent == Agent::Host && self.used.contains(alloc) => {
                    let alloc = *alloc;
                    self.violation("declare-after-use", || format!("{id:?} declares a word of {alloc:?} after a step used it"));
                }
                Effect::Access { alloc, written, reads_from, .. } => {
                    for &(lane, span, _) in written {
                        let key = (*alloc, span.start, span.len);
                        let last = self.last_write.get(&key).copied().unwrap_or(WriteRef::Init);
                        if let Some(&(_, read)) = reads_from.iter().find(|(l, _)| *l == lane) {
                            self.rmws += 1;
                            if read != last {
                                self.violation("rmw-after-last-write", || format!("{id:?} lane {lane} overwrote {read:?}, delivered before {last:?}"));
                            }
                        }
                        self.last_write.insert(key, WriteRef::Write { step: id, lane });
                    }
                }
                Effect::GenClosed { obj, gen } => {
                    self.closed.insert((*obj, *gen));
                    self.closed_since_init.entry(*obj).or_default().insert(*gen);
                }
                Effect::BarrierInit { obj, .. } => {
                    self.closed_since_init.remove(obj);
                }
                Effect::Wait { obj, gen: Some(gen), .. } if !self.closed.contains(&(*obj, *gen)) => {
                    let (obj, gen) = (*obj, *gen);
                    self.violation("wait-before-close", || format!("{id:?} waits on {obj:?} gen {gen}"));
                }
                Effect::WordWait { verdicts, .. } => {
                    let missing = verdicts
                        .iter()
                        .flat_map(|(_, accepted, observed)| accepted.iter().chain(std::iter::once(observed)))
                        .filter_map(|w| match w {
                            WriteRef::Write { step, .. } if !self.delivered.contains(step) => Some(*step),
                            _ => None,
                        })
                        .next();
                    if let Some(step) = missing {
                        self.violation("read-before-write", || format!("{id:?} observes {step:?}"));
                    }
                }
                Effect::AgentEnd { .. } => {
                    self.ended_agents.insert(id.agent);
                }
                Effect::AllocEnd { alloc } => {
                    self.ended_allocs.insert(*alloc);
                }
                _ => {}
            }
        }
    }

    fn end_launch(&mut self, _info: &LaunchInfo<'_>) {}
}

/// Delivers every step to both sinks, in one order (no partition forks); the first decides whether the module
/// goes on after a launch.
pub struct Tee<A: EffectSink, B: EffectSink> {
    pub first: A,
    pub second: B,
}

impl<A: EffectSink, B: EffectSink> EffectSink for Tee<A, B> {
    fn begin_launch(&mut self, info: &LaunchInfo<'_>) {
        self.first.begin_launch(info);
        self.second.begin_launch(info);
    }
    fn reads_async_accesses(&self) -> bool {
        self.first.reads_async_accesses() || self.second.reads_async_accesses()
    }
    fn step(&mut self, step: &Step) {
        self.first.step(step);
        self.second.step(step);
    }
    fn end_launch(&mut self, info: &LaunchInfo<'_>) {
        self.first.end_launch(info);
        self.second.end_launch(info);
    }
    fn continue_after_launch(&mut self) -> bool {
        self.first.continue_after_launch()
    }
    fn phase_end(&mut self, round: u64) {
        self.first.phase_end(round);
        self.second.phase_end(round);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::AllocId;
    use crate::observe::{CtaId, WarpId};
    use crate::site::SiteId;
    use crate::value::LaneMask;

    const OBJ: ObjId = ObjId::Mbarrier { cta: CtaId(0), alloc: AllocId(1), offset: 0 };

    fn step(warp: u32, seq: u64, effects: Vec<Effect>) -> Step {
        Step { id: StepId { agent: Agent::Warp(WarpId(warp)), seq }, lanes: LaneMask::ALL, site: SiteId::NONE, effects }
    }

    fn arrive(gen: u64) -> Effect {
        Effect::Arrive { obj: OBJ, gen, lanes: LaneMask::ALL, release: None, scope: None, count: 1, drop: false, expected: None }
    }

    fn violations(steps: &[Step]) -> u64 {
        let mut audit = EffectAudit::default();
        for s in steps {
            audit.step(s);
        }
        audit.counts.get("contribution-before-close").copied().unwrap_or(0)
    }

    #[test]
    fn a_contribution_follows_the_close_of_the_previous_generation() {
        let init = || Effect::BarrierInit { obj: OBJ, count: 1 };
        let closed = |gen| Effect::GenClosed { obj: OBJ, gen };
        assert_eq!(violations(&[step(0, 1, vec![init(), arrive(0), closed(0)]), step(1, 1, vec![arrive(1)])]), 0);
        assert_eq!(violations(&[step(0, 1, vec![init()]), step(1, 1, vec![arrive(1)])]), 1);
        // A generation closed before the object's latest init does not count.
        assert_eq!(violations(&[step(0, 1, vec![init(), arrive(0), closed(0)]), step(0, 2, vec![init()]), step(1, 1, vec![arrive(1)])]), 1);
    }

    fn count(rule: &str, steps: &[Step]) -> u64 {
        let mut audit = EffectAudit::default();
        for s in steps {
            audit.step(s);
        }
        audit.counts.get(rule).copied().unwrap_or(0)
    }

    #[test]
    fn a_wait_precedes_the_close_of_the_next_generation() {
        let init = || Effect::BarrierInit { obj: OBJ, count: 1 };
        let closed = |gen| Effect::GenClosed { obj: OBJ, gen };
        let wait = |obj, gen| Effect::Wait { obj, gen: Some(gen), lanes: LaneMask::ALL, acquire: None, scope: None };
        let lap = |seq, gen| step(0, seq, vec![arrive(gen), closed(gen)]);
        let rule = "wait-after-next-close";
        assert_eq!(count(rule, &[step(0, 1, vec![init()]), lap(2, 0), step(1, 1, vec![wait(OBJ, 0)]), lap(3, 1)]), 0);
        assert_eq!(count(rule, &[step(0, 1, vec![init()]), lap(2, 0), lap(3, 1), step(1, 1, vec![wait(OBJ, 0)])]), 1);
        // Named barriers are not covered.
        let named = ObjId::Named { cta: CtaId(0), id: 1 };
        let lap_named = |seq, gen| step(0, seq, vec![Effect::GenClosed { obj: named, gen }]);
        assert_eq!(count(rule, &[lap_named(1, 0), lap_named(2, 1), step(1, 1, vec![wait(named, 0)])]), 0);
    }

    #[test]
    fn an_asynchronous_completion_precedes_the_close_of_its_generation() {
        use crate::observe::Side;
        use crate::sync::completion::AsyncId;
        let init = step(0, 1, vec![Effect::BarrierInit { obj: OBJ, count: 1 }]);
        let done = Step {
            id: StepId { agent: Agent::Async(AsyncId(7)), seq: 1 },
            lanes: LaneMask::NONE,
            site: SiteId::NONE,
            effects: vec![Effect::AsyncDone { side: Side::Write, phase: Some((OBJ, 0)) }],
        };
        let closed = Step {
            id: StepId { agent: Agent::Barrier(OBJ), seq: 0 },
            lanes: LaneMask::NONE,
            site: SiteId::NONE,
            effects: vec![Effect::GenClosed { obj: OBJ, gen: 0 }],
        };
        let rule = "contribution-after-close";
        assert_eq!(count(rule, &[init.clone(), done.clone(), closed.clone()]), 0);
        assert_eq!(count(rule, &[init.clone(), closed.clone(), done.clone()]), 1);
        // The replay keeps the completion before the close.
        assert!(crate::effect_replay::causal_predecessors(&[init, done, closed])[2].contains(&1));
    }

    #[test]
    fn a_read_modify_write_overwrites_the_last_write_delivered() {
        use crate::arena::ByteSpan;
        use crate::observe::AccessKind;
        use crate::program::{Proxy, Scope, Sem};
        let word = ByteSpan::new(0, 4);
        let access = |kind, read: Option<WriteRef>| Effect::Access {
            kind,
            alloc: AllocId(1),
            space: crate::arena::Space::Global,
            spans: vec![(0, word)],
            proxy: Proxy::Generic,
            sem: Sem::Relaxed,
            scope: Scope::Gpu,
            atomic: kind == AccessKind::Rmw,
            returns_value: kind == AccessKind::Rmw,
            window: None,
            operand: 0,
            reads_from: read.map(|w| (0, w)).into_iter().collect(),
            written: vec![(0, word, 1)],
        };
        let store = step(0, 1, vec![access(AccessKind::Write, None)]);
        let rule = "rmw-after-last-write";
        let rmw = |read| step(1, 1, vec![access(AccessKind::Rmw, Some(read))]);
        assert_eq!(count(rule, &[store.clone(), rmw(WriteRef::Write { step: store.id, lane: 0 })]), 0);
        assert_eq!(count(rule, &[store, rmw(WriteRef::Init)]), 1);
    }
}
