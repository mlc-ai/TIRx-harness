//! The effect sink (tools/docs/megaverify/effect-contract.md): it reads effects only and checks each step's effects in order
//! ([`step`]). A partition of one cluster is checked by a forked sink on the shared launch state, with the
//! cluster's state lent to it.


use std::sync::Arc;

use numsim_core::effect::{Agent, Effect, EffectSink, ForkedSink, ObjId, Step, WriteRef};
use numsim_core::observe::{LaunchInfo, PartitionInfo, Side};

use crate::CheckFailure;
use crate::launch::{close, open, Delta, Descriptors, Shared, Tables};
use crate::step::{Check, Cluster};
use crate::word_history::WordHistory;

#[derive(Default)]
pub struct EffectChecker {
    launch: Option<Box<Launch>>,
    words: WordHistory,
    reports: Vec<crate::launch::LaunchReport>,
    descriptors: Descriptors,
}

/// The launch being checked: its static part, its tables and each cluster's state (`None` while a forked sink
/// holds it).
struct Launch {
    shared: Arc<Shared>,
    tables: Arc<Tables>,
    delta: Delta,
    clusters: Vec<Option<Box<Cluster>>>,
    failed: Option<CheckFailure>,
}

impl EffectChecker {
    pub fn new() -> Self {
        Self::default()
    }

    /// `execution`: how the launch's execution ended.
    pub fn finish(&mut self, execution: Option<CheckFailure>) {
        if let Some(launch) = self.launch.take() {
            let Launch { shared, tables, delta, failed, .. } = *launch;
            let (report, descriptors) = close(shared, tables, delta, failed.or(execution));
            self.descriptors = descriptors;
            self.reports.push(report);
        }
        self.words = WordHistory::default();
    }

    pub fn reports(&self) -> &[crate::launch::LaunchReport] {
        &self.reports
    }
}

/// Where a stream's steps are checked: the launch's clusters, or one lent to a forked sink.
trait Parts {
    fn shared(&self) -> &Shared;
    fn failed(&self) -> bool;
    fn check(&mut self, cluster: usize) -> Check<'_>;
}

impl Parts for Launch {
    fn shared(&self) -> &Shared {
        &self.shared
    }

    fn failed(&self) -> bool {
        self.failed.is_some()
    }

    fn check(&mut self, cluster: usize) -> Check<'_> {
        Check {
            shared: &self.shared,
            tables: &self.tables,
            delta: &mut self.delta,
            cluster: self.clusters[cluster].as_mut().expect("not lent"),
            failed: &mut self.failed,
        }
    }
}

/// One cluster's steps of a parallel phase.
struct Child {
    parts: ChildParts,
    words: WordHistory,
}

struct ChildParts {
    shared: Arc<Shared>,
    tables: Arc<Tables>,
    delta: Delta,
    state: Box<Cluster>,
    cluster: usize,
    failed: Option<CheckFailure>,
}

impl Parts for ChildParts {
    fn shared(&self) -> &Shared {
        &self.shared
    }

    fn failed(&self) -> bool {
        self.failed.is_some()
    }

    fn check(&mut self, cluster: usize) -> Check<'_> {
        debug_assert_eq!(cluster, self.cluster);
        Check { shared: &self.shared, tables: &self.tables, delta: &mut self.delta, cluster: &mut self.state, failed: &mut self.failed }
    }
}

impl ForkedSink for Child {
    fn step(&mut self, step: &Step) {
        deliver(&mut self.parts, &mut self.words, step);
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

/// A warp instruction's, an asynchronous operation's or a barrier's step.
fn deliver(parts: &mut impl Parts, words: &mut WordHistory, step: &Step) {
    if parts.failed() {
        return;
    }
    match step.id.agent {
        Agent::Warp(w) => {
            for e in &step.effects {
                if let Effect::Access { alloc, written, .. } = e {
                    for &(lane, span, _) in written {
                        words.record(*alloc, span, WriteRef::Write { step: step.id, lane });
                    }
                }
            }
            let mut verdicts = Vec::new();
            for e in &step.effects {
                if let Effect::WordWait { alloc, span, verdicts: v, .. } = e {
                    verdicts.push(v.iter().map(|(lanes, accepted, _)| (*lanes, words.accepted_bits(*alloc, *span, accepted))).collect::<Vec<_>>());
                }
            }
            let warp = parts.shared().order.warp(w.0) as usize;
            let cluster = parts.shared().cluster_of_warp(w.0);
            let mut check = parts.check(cluster);
            let result = check.warp_step(warp, step, &verdicts);
            check.check(result);
        }
        agent => {
            for e in &step.effects {
                if parts.failed() {
                    return;
                }
                match (e, agent) {
                    (&Effect::AsyncDone { side: Side::Write, phase: Some((obj @ ObjId::Mbarrier { cta, .. }, phase)) }, Agent::Async(op)) => {
                        let cluster = parts.shared().cluster_of_cta(cta.0);
                        let mut check = parts.check(cluster);
                        let result = check.payload_landed(op, obj, phase);
                        check.check(result);
                    }
                    (&Effect::GenClosed { obj: obj @ ObjId::Mbarrier { cta, .. }, gen }, _) => {
                        let cluster = parts.shared().cluster_of_cta(cta.0);
                        let mut check = parts.check(cluster);
                        let result = check.generation_closed(obj, gen);
                        check.check(result);
                    }
                    _ => {}
                }
            }
        }
    }
}

impl EffectSink for EffectChecker {
    fn begin_launch(&mut self, info: &LaunchInfo<'_>) {
        self.finish(None);
        let (shared, tables) = open(info, std::mem::take(&mut self.descriptors));
        let clusters = (0..shared.topology.clusters()).map(|_| Some(Box::default())).collect();
        self.launch = Some(Box::new(Launch { shared, tables, delta: Delta::default(), clusters, failed: None }));
    }

    /// An asynchronous operation's bytes are checked at its issue (`AsyncIssue`).
    fn reads_async_accesses(&self) -> bool {
        false
    }

    fn step(&mut self, step: &Step) {
        let Some(launch) = self.launch.as_mut() else { return };
        if step.id.agent != Agent::Host {
            return deliver(&mut **launch, &mut self.words, step);
        }
        for e in &step.effects {
            if launch.failed.is_some() {
                return;
            }
            match *e {
                Effect::AllocBegin { alloc, space, cta, .. } => {
                    Arc::make_mut(&mut launch.tables).alloc_begin(&launch.shared.order, alloc, space, cta.0);
                }
                Effect::DeclareWord { alloc, span, value } => launch.shared.declare_word(&launch.tables, alloc, span, value),
                _ => {}
            }
        }
    }

    fn end_launch(&mut self, _info: &LaunchInfo<'_>) {}

    fn continue_after_launch(&mut self) -> bool {
        self.finish(None);
        self.reports.last().is_none_or(|r| r.verdict() == "clean")
    }

    fn forks(&mut self, info: &PartitionInfo<'_>) -> bool {
        let Some(launch) = self.launch.as_ref() else { return false };
        let Some((&first, rest)) = info.ctas.split_first() else { return false };
        let cluster = launch.shared.cluster_of_cta(first.0);
        launch.failed.is_none() && rest.iter().all(|c| launch.shared.cluster_of_cta(c.0) == cluster)
    }

    fn fork(&mut self, info: &PartitionInfo<'_>) -> Option<Box<dyn ForkedSink>> {
        let launch = self.launch.as_mut()?;
        let cluster = launch.shared.cluster_of_cta(info.ctas.first()?.0);
        let state = launch.clusters[cluster].take().expect("a cluster is lent once");
        let parts = ChildParts {
            shared: Arc::clone(&launch.shared),
            tables: Arc::clone(&launch.tables),
            delta: Delta::default(),
            state,
            cluster,
            failed: None,
        };
        Some(Box::new(Child { parts, words: self.words.fork() }))
    }

    fn join(&mut self, _info: &PartitionInfo<'_>, child: Box<dyn ForkedSink>) {
        let Some(launch) = self.launch.as_mut() else { return };
        let child = *child.into_any().downcast::<Child>().expect("an EffectChecker child");
        let Child { parts: ChildParts { delta, state, cluster, failed, .. }, words } = child;
        launch.clusters[cluster] = Some(state);
        launch.delta.merge(delta);
        if launch.failed.is_none() {
            launch.failed = failed;
        }
        self.words.join(words);
    }

    fn phase_end(&mut self, _round: u64) {
        if let Some(launch) = self.launch.as_mut() {
            launch.delta.apply(&launch.shared, &mut launch.tables);
        }
    }
}
