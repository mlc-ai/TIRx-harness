//! The pipeline order of tcgen05 instructions (PTX ISA 9.5, 9.7.18.6.2): PTX
//! executes certain pairs of asynchronous tcgen05 instructions of one warp in
//! the order of their issue, and the order composes through chains of pairs.
//! A `tcgen05.cp` writes the same columns of every CTA of its group as one
//! access, so an instruction paired with it through one CTA's columns follows
//! its writes to the other CTA too.

use super::fasthash::HashMap;
use std::sync::Arc;

use crate::{TcgenMmaPipelineClass, TcgenOp as Op, TcgenOperand};

pub(super) type Columns = Option<(u64, usize, usize)>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PipeInfo {
    pub(super) op: Op,
    pub(super) cta_group: u32,
    pub(super) class: Option<TcgenMmaPipelineClass>,
    /// In the order of the instruction's recorded accesses.
    pub(super) operands: Box<[(TcgenOperand, Columns)]>,
    pub(super) issuer: (u32, u32),
}

/// Run-length encoded: a K loop's MMAs agree in everything and share one
/// entry.
#[derive(Default)]
pub(super) struct PipeTable {
    /// Per actor, each recorded epoch's operation. Epochs may be recorded out of order: work carried into an
    /// instance keeps its number in the issuing thread's program order, below work the instance issued since.
    runs: HashMap<u32, std::collections::BTreeMap<u32, Arc<PipeInfo>>>,
}

impl PipeTable {
    /// Runs of equal operations share one entry, from its epoch to the next entry's.
    pub(super) fn record(&mut self, actor: u32, epoch: u32, info: PipeInfo) {
        let runs = self.runs.entry(actor).or_default();
        let covering = runs.range(..=epoch).next_back().map(|(_, run)| Arc::clone(run));
        if covering.as_ref().is_some_and(|run| **run == info) {
            return;
        }
        // Inside a run (an epoch recorded after later ones): the run goes on after it.
        if let (Some(run), Some(next)) = (covering, runs.range(epoch + 1..).next().map(|(next, _)| *next)) {
            if next > epoch + 1 {
                runs.insert(epoch + 1, run);
            }
        }
        runs.insert(epoch, Arc::new(info));
    }

    pub(super) fn get(&self, actor: u32, epoch: u32) -> Option<&PipeInfo> {
        self.runs.get(&actor)?.range(..=epoch).next_back().map(|(_, info)| &**info)
    }
}

fn start(columns: Columns) -> Option<(u64, usize)> {
    columns.map(|(allocation, first, _)| (allocation, first))
}

fn overlap(x: Columns, y: Columns) -> bool {
    matches!((x, y), (Some((a, f, e)), Some((b, g, h))) if a == b && f < h && g < e)
}

/// A copy writes the same columns of every CTA of its group: its class
/// ignores the allocation.
fn copy_at(columns: Columns) -> Option<(u64, usize)> {
    columns.map(|(_, first, _)| (0, first))
}

/// PTX's pipeline table (9.7.18.6.2), for two accesses issued by one warp in
/// this order.
///
/// Assumption G4 (tools/docs/megaverify/impl-contracts.md): scale-factor reads
/// (`scale-A-tmem`, `scale-B-tmem`) are the table's "A and metadata reads",
/// and a copy pairs with a scale-factor read when their columns overlap, not
/// only at the operand's address. PTX names neither; its `mma.sync` section
/// calls scale data "scale matrix metadata", and DeepGEMM and CUTLASS
/// assemble a scale operand from several copies and issue the MMA that reads
/// it with no wait.
pub(super) fn pairs(earlier: &PipeInfo, eo: (TcgenOperand, Columns), later: &PipeInfo, lo: (TcgenOperand, Columns)) -> bool {
    use TcgenOperand::{CopyWrite, LoadRead, MmaA, MmaC, MmaD, MmaScale, StoreWrite};
    let same_n = earlier.cta_group == later.cta_group;
    let a_read = |operand| matches!(operand, MmaA | MmaScale);
    match ((earlier.op, eo.0), (later.op, lo.0)) {
        ((Op::Mma, MmaC), (Op::Mma, MmaD)) | ((Op::Mma, MmaD), (Op::Mma, MmaC | MmaD)) => {
            same_n && earlier.class.is_some() && earlier.class == later.class && start(eo.1).is_some() && start(eo.1) == start(lo.1)
        }
        ((Op::Mma, o), (Op::Mma, MmaD)) | ((Op::Mma, o), (Op::Copy | Op::Copy4x256b, CopyWrite)) => same_n && a_read(o),
        // A scale-factor operand may be assembled by several copies, of which
        // it reads a part: each copy overlapping it pairs (assumption G4).
        ((Op::Copy, CopyWrite), (Op::Mma, MmaA)) => same_n && copy_at(eo.1).is_some() && copy_at(eo.1) == copy_at(lo.1),
        ((Op::Copy, CopyWrite), (Op::Mma, MmaScale)) => {
            same_n && overlap(eo.1.map(|(_, f, e)| (0, f, e)), lo.1.map(|(_, f, e)| (0, f, e)))
        }
        ((Op::Copy4x256b, CopyWrite), (Op::Mma, o)) => same_n && a_read(o),
        ((Op::Store, StoreWrite), (Op::Load, LoadRead) | (Op::Store, StoreWrite)) | ((Op::Load, LoadRead), (Op::Store, StoreWrite)) => true,
        _ => false,
    }
}


#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct NodeKey {
    actor: u32,
    kind: Kind,
    n: u32,
    class: Option<TcgenMmaPipelineClass>,
    at: Option<(u64, usize)>,
    end: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    A,
    C,
    D,
    Copy,
    Copy4x256b,
    Load,
    Store,
}

/// A down-closed set of operand accesses: per class, every access up to a bound.
pub(super) type Closure = HashMap<NodeKey, u32>;

pub(super) fn node_key(actor: u32, info: &PipeInfo, o: (TcgenOperand, Columns)) -> Option<NodeKey> {
    use TcgenOperand::{CopyWrite, LoadRead, MmaA, MmaC, MmaD, MmaScale, StoreWrite};
    let key = |kind, class, at| Some(NodeKey { actor, kind, n: info.cta_group, class, at, end: None });
    match (info.op, o.0) {
        (Op::Mma, MmaA | MmaScale) => key(Kind::A, None, None),
        (Op::Mma, MmaC) if info.class.is_some() && start(o.1).is_some() => key(Kind::C, info.class, start(o.1)),
        (Op::Mma, MmaD) if info.class.is_some() && start(o.1).is_some() => key(Kind::D, info.class, start(o.1)),
        (Op::Copy, CopyWrite) if start(o.1).is_some() => {
            Some(NodeKey { actor, kind: Kind::Copy, n: info.cta_group, class: None, at: copy_at(o.1), end: o.1.map(|c| c.2) })
        }
        (Op::Copy4x256b, CopyWrite) => key(Kind::Copy4x256b, None, None),
        (Op::Load, LoadRead) => key(Kind::Load, None, None),
        (Op::Store, StoreWrite) => key(Kind::Store, None, None),
        _ => None,
    }
}

/// The rows of `pairs` read backwards.
fn before(key: &NodeKey, _o: (TcgenOperand, Columns), other: u32) -> Vec<NodeKey> {
    let n = key.n;
    let k = |kind, class, at| NodeKey { actor: other, kind, n, class, at, end: None };
    match key.kind {
        Kind::D => vec![k(Kind::D, key.class, key.at), k(Kind::C, key.class, key.at), k(Kind::A, None, None)],
        Kind::C => vec![k(Kind::D, key.class, key.at)],
        // Copies into a scale-factor operand are found by `Pipelines::issue`
        // (any copy within its columns); an A read pairs with a copy at its address.
        Kind::A => vec![k(Kind::Copy4x256b, None, None)],
        Kind::Copy | Kind::Copy4x256b => vec![k(Kind::A, None, None)],
        Kind::Load => vec![NodeKey { actor: other, kind: Kind::Store, n, class: None, at: None, end: None }],
        Kind::Store => vec![
            NodeKey { actor: other, kind: Kind::Store, n, class: None, at: None, end: None },
            NodeKey { actor: other, kind: Kind::Load, n, class: None, at: None, end: None },
        ],
    }
}

/// A node class's closure after each issue that updated it, with that issue's issuer point (lane, its own epoch),
/// in issue order: another lane uses the last issue it is ordered after, not the latest delivered (X3).
/// Each entry keeps its class's own bound apart. Each closure is the previous one joined with the issue's, so the
/// closures only grow: they are kept as one column per key of the bounds it reached and from which entry on.
#[derive(Default)]
struct History {
    /// Per issue: its issuer point and the class's own bound.
    entries: Vec<((u32, u32), u32)>,
    /// Per key: (first entry, bound) at each entry that raised its bound (or added it), ascending.
    columns: HashMap<NodeKey, Vec<(u32, u32)>>,
}

#[derive(Default)]
pub(super) struct Pipelines {
    table: PipeTable,
    classes: HashMap<NodeKey, History>,
    actors: HashMap<u32, (usize, bool)>,
    current: Vec<Closure>,
}

/// The entry of `history` of the last issue `known` accepts (all of them for `all`). An actor's issues are its
/// issuing lane's, in that lane's program order, so the accepted ones are a prefix.
fn as_known<'a>(history: &'a History, all: bool, known: &impl Fn(u32, u32) -> bool) -> Option<(&'a History, u32)> {
    let entries = &history.entries;
    let end = if all { entries.len() } else { entries.partition_point(|((lane, at), _)| known(*lane, *at)) };
    end.checked_sub(1).map(|i| (history, i as u32))
}

/// The closure of entry `at` with `key`'s own bound.
fn merge_known(into: &mut Closure, key: NodeKey, (history, at): (&History, u32)) {
    for (k, column) in &history.columns {
        let reached = column.partition_point(|(from, _)| *from <= at);
        if let Some(&(_, bound)) = reached.checked_sub(1).map(|i| &column[i]) {
            let entry = into.entry(*k).or_insert(0);
            *entry = (*entry).max(bound);
        }
    }
    let entry = into.entry(key).or_insert(0);
    *entry = (*entry).max(history.entries[at as usize].1);
}

/// The issue's entry: the previous closure joined with `closure`, without `key`.
fn push_issue(history: &mut History, issuer: (u32, u32), key: NodeKey, closure: &Closure, epoch: u32) {
    let last_bound = history.entries.last().map_or(0, |(_, b)| *b);
    let own = closure.get(&key).copied().unwrap_or(0);
    let at = history.entries.len() as u32;
    for (k, bound) in closure {
        if *k == key {
            continue;
        }
        let column = history.columns.entry(*k).or_default();
        if column.last().is_none_or(|(_, have)| bound > have) {
            column.push((at, *bound));
        }
    }
    history.entries.push((issuer, last_bound.max(own).max(epoch)));
}

impl Pipelines {
    pub(super) fn info(&self, actor: u32, epoch: u32) -> Option<&PipeInfo> {
        self.table.get(actor, epoch)
    }

    pub(super) fn issue(&mut self, actor: u32, epoch: u32, warp: usize, collective: bool, info: PipeInfo, known: impl Fn(u32, u32) -> bool) {
        let _cost = super::prof::scope(super::prof::Term::Pipeline);
        // The actors whose earlier issues precede this one in the warp: this actor; other lanes of the warp, up to
        // their last issue the issuing lane is ordered after (9.7.18.6.4.3); the warp's other collective actor.
        let earlier: Vec<(u32, bool)> = self
            .actors
            .iter()
            .filter(|(other, (w, c))| **other != actor && *w == warp && *c == collective)
            .map(|(other, _)| (*other, collective))
            .chain(std::iter::once((actor, true)))
            .collect();
        let keys: Vec<_> = info.operands.iter().map(|o| node_key(actor, &info, *o)).collect();
        self.current = keys
            .iter()
            .zip(info.operands.iter())
            .map(|(key, o)| {
                let mut closure = Closure::default();
                if let Some(key) = key {
                    for &(other, all) in &earlier {
                        for class in before(key, *o, other) {
                            if let Some(c) = self.classes.get(&class).and_then(|h| as_known(h, all, &known)) {
                                merge_known(&mut closure, class, c);
                            }
                        }
                        for (class, history) in &self.classes {
                            let Some(c) = as_known(history, all, &known) else { continue };
                            let hit = class.actor == other
                                && class.kind == Kind::Copy
                                && class.n == key.n
                                && match o.0 {
                                    TcgenOperand::MmaA => class.at == copy_at(o.1),
                                    TcgenOperand::MmaScale => overlap(
                                        class.at.zip(class.end).map(|((a, f), e)| (a, f, e)),
                                        o.1.map(|(_, f, e)| (0, f, e)),
                                    ),
                                    _ => false,
                                };
                            if hit {
                                merge_known(&mut closure, *class, c);
                            }
                        }
                    }
                }
                closure
            })
            .collect();
        for (key, closure) in keys.iter().zip(&self.current) {
            if let Some(key) = key {
                push_issue(self.classes.entry(*key).or_default(), info.issuer, *key, closure, epoch);
            }
        }
        self.actors.insert(actor, (warp, collective));
        self.table.record(actor, epoch, info);
    }

    /// An access taken with handed-over bytes (a pipeline obligation): what was
    /// pipelined before it stays with the giver.
    pub(super) fn insert(&mut self, actor: u32, epoch: u32, warp: usize, collective: bool, info: PipeInfo, operand: u8) {
        if let Some(key) = info.operands.get(operand as usize).and_then(|o| node_key(actor, &info, *o)) {
            push_issue(self.classes.entry(key).or_default(), info.issuer, key, &Closure::default(), epoch);
        }
        self.actors.insert(actor, (warp, collective));
        self.table.record(actor, epoch, info);
    }

    pub(super) fn before_current(&self, actor: u32, epoch: u32, operand: u8, current: u8) -> bool {
        let (Some(info), Some(closure)) = (self.table.get(actor, epoch), self.current.get(current as usize)) else {
            return false;
        };
        let Some(o) = info.operands.get(operand as usize) else { return false };
        node_key(actor, info, *o).is_some_and(|key| closure.get(&key).is_some_and(|bound| *bound >= epoch))
    }

    pub(super) fn done(&mut self) {
        self.current.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TcgenAccumulatorDtype;
    use TcgenOperand::*;

    fn info(op: Op, n: u32, class: Option<TcgenMmaPipelineClass>, operands: &[(TcgenOperand, Columns)]) -> PipeInfo {
        PipeInfo { op, cta_group: n, class, operands: operands.into(), issuer: (0, 0) }
    }

    const C128: Option<TcgenMmaPipelineClass> = Some(TcgenMmaPipelineClass::new(128, 128, 16, TcgenAccumulatorDtype::F32));
    const C64: Option<TcgenMmaPipelineClass> = Some(TcgenMmaPipelineClass::new(64, 128, 16, TcgenAccumulatorDtype::F32));

    fn cols(first: usize, end: usize) -> Columns {
        Some((1, first, end))
    }

    #[test]
    fn table_pairs_with_their_conditions() {
        let mma = |n, class, a: Columns, d: Columns| info(Op::Mma, n, class, &[(MmaA, a), (MmaC, d), (MmaD, d)]);
        let x = mma(1, C128, cols(64, 128), cols(256, 384));
        let y = mma(1, C128, cols(0, 64), cols(0, 128));
        assert!(pairs(&x, x.operands[0], &y, y.operands[2]));
        assert!(!pairs(&x, x.operands[0], &mma(2, C128, cols(0, 64), cols(0, 128)), y.operands[2]));
        assert!(!pairs(&x, x.operands[0], &y, y.operands[1]));
        let x2 = mma(1, C128, cols(0, 64), cols(256, 384));
        assert!(pairs(&x, x.operands[2], &x2, x2.operands[2]));
        assert!(pairs(&x, x.operands[2], &x2, x2.operands[1]));
        assert!(pairs(&x, x.operands[1], &x2, x2.operands[2]));
        assert!(!pairs(&x, x.operands[2], &y, y.operands[2]), "other accumulator");
        let x3 = mma(1, C64, cols(0, 64), cols(256, 384));
        assert!(!pairs(&x, x.operands[2], &x3, x3.operands[2]), "other shape");
        // D write -> cp write: not a pair (only A reads precede cp).
        let cp = info(Op::Copy, 1, None, &[(CopyWrite, cols(256, 260))]);
        assert!(!pairs(&x, x.operands[2], &cp, cp.operands[0]));
        assert!(pairs(&x, x.operands[0], &cp, cp.operands[0]));
        // Scale factors assembled by copies (G4): each overlapping the operand.
        let half = info(Op::Copy, 1, None, &[(CopyWrite, cols(260, 264))]);
        let other_half = info(Op::Copy, 1, None, &[(CopyWrite, cols(264, 268))]);
        let sf = info(Op::Mma, 1, C128, &[(MmaScale, cols(260, 266)), (MmaD, cols(0, 128))]);
        assert!(pairs(&half, half.operands[0], &sf, sf.operands[0]));
        assert!(pairs(&other_half, other_half.operands[0], &sf, sf.operands[0]));
        let a_read = mma(1, C128, cols(260, 268), cols(0, 128));
        assert!(!pairs(&other_half, other_half.operands[0], &a_read, a_read.operands[0]), "A: same address only");
        let reads = |a: Columns| mma(1, C128, a, cols(0, 128));
        assert!(pairs(&cp, cp.operands[0], &reads(cols(256, 260)), reads(cols(256, 260)).operands[0]));
        assert!(!pairs(&cp, cp.operands[0], &reads(cols(257, 260)), reads(cols(257, 260)).operands[0]));
        let cp4 = info(Op::Copy4x256b, 1, None, &[(CopyWrite, cols(256, 260))]);
        assert!(pairs(&cp4, cp4.operands[0], &reads(cols(300, 304)), reads(cols(300, 304)).operands[0]));
        // Scale factors as A (G4).
        let scaled = info(Op::Mma, 1, C128, &[(MmaScale, cols(256, 260)), (MmaD, cols(0, 128))]);
        assert!(pairs(&cp, cp.operands[0], &scaled, scaled.operands[0]));
        assert!(pairs(&scaled, scaled.operands[0], &cp, cp.operands[0]));
        let ld = info(Op::Load, 1, None, &[(LoadRead, cols(0, 32))]);
        let st = info(Op::Store, 1, None, &[(StoreWrite, cols(0, 32))]);
        assert!(pairs(&st, st.operands[0], &ld, ld.operands[0]));
        assert!(pairs(&st, st.operands[0], &st, st.operands[0]));
        assert!(pairs(&ld, ld.operands[0], &st, st.operands[0]));
        assert!(!pairs(&ld, ld.operands[0], &ld, ld.operands[0]));
        assert!(!pairs(&st, st.operands[0], &y, y.operands[0]));
        assert!(!pairs(&x, x.operands[2], &ld, ld.operands[0]));
    }

    fn issue(p: &mut Pipelines, actor: u32, epoch: u32, warp: usize, info: PipeInfo, known: bool) {
        p.issue(actor, epoch, warp, false, info, |_, _| known);
    }

    #[test]
    fn closure_follows_one_operand_access_not_one_instruction() {
        let mut p = Pipelines::default();
        let cp = info(Op::Copy, 1, None, &[(CopyWrite, cols(256, 260))]);
        let mma = info(Op::Mma, 1, C128, &[(MmaScale, cols(256, 260)), (MmaD, cols(0, 128))]);
        issue(&mut p, 1, 1, 0, cp.clone(), false);
        issue(&mut p, 1, 2, 0, mma.clone(), false);
        issue(&mut p, 1, 3, 0, cp.clone(), false);
        assert!(p.before_current(1, 2, 0, 0), "scale read -> cp write");
        assert!(p.before_current(1, 1, 0, 0), "cp -> scale read -> cp");
        assert!(!p.before_current(1, 2, 1, 0), "the MMA's D write is not before a cp");
        issue(&mut p, 1, 4, 0, mma.clone(), false);
        assert!(p.before_current(1, 2, 1, 1), "D -> D");
        assert!(p.before_current(1, 1, 0, 1), "cp -> scale read -> D");
        // Two copies assemble one scale operand (G4).
        let mut q = Pipelines::default();
        issue(&mut q, 1, 1, 0, info(Op::Copy, 1, None, &[(CopyWrite, cols(260, 264))]), false);
        issue(&mut q, 1, 2, 0, info(Op::Copy, 1, None, &[(CopyWrite, cols(264, 268))]), false);
        issue(&mut q, 1, 3, 0, info(Op::Mma, 1, C128, &[(MmaScale, cols(260, 268)), (MmaD, cols(0, 128))]), false);
        assert!(q.before_current(1, 1, 0, 0) && q.before_current(1, 2, 0, 0));
        let mut q = Pipelines::default();
        issue(&mut q, 1, 1, 0, info(Op::Copy, 1, None, &[(CopyWrite, cols(264, 268))]), false);
        issue(&mut q, 1, 2, 0, info(Op::Mma, 1, C128, &[(MmaA, cols(260, 268)), (MmaD, cols(0, 128))]), false);
        assert!(!q.before_current(1, 1, 0, 0), "an A operand pairs only with a copy at its address");
        // Conflation: X writes Q (D); Y reads S as A and accumulates into Q;
        // Z copies into Q. Y's A read precedes Z, but nothing orders X's or
        // Y's write of Q before Z's.
        let mut p = Pipelines::default();
        let x = info(Op::Mma, 1, C128, &[(MmaD, cols(0, 128))]);
        let y = info(Op::Mma, 1, C128, &[(MmaA, cols(256, 320)), (MmaC, cols(0, 128)), (MmaD, cols(0, 128))]);
        let z = info(Op::Copy, 1, None, &[(CopyWrite, cols(0, 4))]);
        issue(&mut p, 1, 1, 0, x, false);
        issue(&mut p, 1, 2, 0, y, false);
        issue(&mut p, 1, 3, 0, z, false);
        assert!(p.before_current(1, 2, 0, 0), "A read -> cp write");
        assert!(!p.before_current(1, 1, 0, 0), "X's D write is not before the cp");
        assert!(!p.before_current(1, 2, 2, 0), "Y's D write is not before the cp");
    }

    #[test]
    fn other_lanes_of_the_warp_need_issue_order() {
        let a = info(Op::Mma, 1, C128, &[(MmaA, cols(256, 320)), (MmaD, cols(0, 128))]);
        let d = info(Op::Mma, 1, C128, &[(MmaD, cols(256, 384))]);
        for known in [false, true] {
            let mut p = Pipelines::default();
            issue(&mut p, 1, 1, 0, a.clone(), false);
            issue(&mut p, 2, 1, 0, d.clone(), known);
            assert_eq!(p.before_current(1, 1, 0, 0), known);
        }
        // Another warp: never.
        let mut p = Pipelines::default();
        issue(&mut p, 1, 1, 0, a.clone(), false);
        issue(&mut p, 2, 1, 1, d, true);
        assert!(!p.before_current(1, 1, 0, 0));
    }

    #[test]
    fn table_keeps_runs() {
        let mut table = PipeTable::default();
        let a = info(Op::Mma, 1, C128, &[(MmaD, cols(0, 128))]);
        let b = info(Op::Mma, 1, C128, &[(MmaD, cols(128, 256))]);
        for epoch in 1..=8 {
            table.record(7, epoch, if epoch <= 4 || epoch == 8 { a.clone() } else { b.clone() });
        }
        assert_eq!(table.runs[&7].len(), 3);
        assert_eq!(table.get(7, 3), Some(&a));
        assert_eq!(table.get(7, 6), Some(&b));
        assert_eq!(table.get(7, 9), Some(&a));
        assert_eq!(table.get(7, 0), None);
        assert_eq!(table.get(8, 1), None);
    }
}
