//! The certificate of the Impl (tools/docs/megaverify/impl-contracts.md) proves that the
//! release of every give happens before the take's acquire when these
//! preconditions hold. Everything here compares identities, generations and
//! scopes; nothing reads an instance's clocks or accesses.

use std::collections::BTreeSet;

use crate::{AsyncGroupDomain, ClusterBarrierId, MemoryScope, NamedBarrierId, PhysicalAccessSpace, PhysicalBarrierId, PhysicalByteSpan};

use super::events::Entry;
use super::intra::{Coverage, ProxyTags};
use super::region::Piece;

pub(super) type OccurrenceKey = (u64, u64, i64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) enum SyncObject {
    Mbarrier(PhysicalBarrierId),
    Named(NamedBarrierId),
    Cluster(ClusterBarrierId),
    /// A `grid.sync` generation as one cluster's warps take part in it.
    Grid(usize),
    WarpSync(usize),
    AsyncGroup { warp: usize, lane: usize, domain: AsyncGroupDomain, read: bool },
    Word(PhysicalByteSpan),
}

pub(super) type Binding = (SyncObject, u64);

#[derive(Clone, Copy, Debug)]
pub(super) enum Release {
    Generic { scope: MemoryScope },
    Relaxed,
    /// A relaxed arrival after `fence.release.sync_restrict::shared::cta.cluster`: a cluster-scope release of the
    /// giving CTA's shared memory only.
    SharedCta,
    /// An asynchronous completion (TMA complete_tx, tcgen05.commit) is
    /// observed by a CTA-scope acquire in the barrier's CTA.
    Async,
}

#[derive(Clone)]
pub(super) struct Give {
    pub(super) entry: Entry,
    pub(super) pieces: Vec<Piece>,
    pub(super) coverage: Coverage,
    pub(super) giver_cta: usize,
    pub(super) release: Release,
    pub(super) arrived: Option<SyncObject>,
    pub(super) released: bool,
    pub(super) site: u64,
    /// A thread give's arriving lanes and the give's position in their warp's program: the handoff's release follows
    /// it, so in another instance of the same handoff those lanes' accesses before they left count as released too.
    pub(super) arrival: Option<(usize, crate::WarpMask, u64)>,
}

pub(super) const INITIAL_PHASE: u64 = u64::MAX;

#[derive(Clone, Copy, Debug)]
pub(super) struct Wait {
    pub(super) barrier: SyncObject,
    pub(super) generation: u64,
    pub(super) acquire: bool,
    pub(super) scope: MemoryScope,
}

pub(super) struct ScopeCheck<'a> {
    pub(super) taker_cta: usize,
    pub(super) wait: &'a Wait,
    pub(super) pieces: &'a [Piece],
}

pub(super) struct PendingTake {
    pub(super) entry: Entry,
    pub(super) pending: u64,
    pub(super) pieces: Vec<Piece>,
    pub(super) taker_cta: usize,
    pub(super) wait: Wait,
    pub(super) site: u64,
}

pub(super) struct Occurrence {
    pub(super) id: u64,
    pub(super) key: OccurrenceKey,
    pub(super) label: String,
    pub(super) bindings: Vec<Binding>,
    /// A multicast `tcgen05.commit`'s arrivals on several barriers all signal
    /// the completion of the same tracked work (PTX tcgen05.commit), so any
    /// one completed stands for it.
    commits: Vec<((super::intra::ActorKey, u32), Binding)>,
    pub(super) completed: BTreeSet<Binding>,
    pub(super) gives: Vec<Give>,
    pub(super) thread_bytes: Vec<(u64, super::region::SpanSet)>,
    pub(super) pending_targets: Vec<PendingTarget>,
    pub(super) finalized: bool,
    pub(super) pending_takes: Vec<PendingTake>,
    /// Each take paired with this occurrence: (instance, bytes, labels). A give and its take belong to different
    /// Tile occurrences; whichever of the two arrives second is checked against the other.
    pub(super) takes: Vec<(u64, super::region::SpanSet, String)>,
    pub(super) init: bool,
    pub(super) rooted: Vec<super::region::SpanSet>,
    pub(super) tag: ProxyTags,
    pub(super) placed: BTreeSet<u64>,
    pub(super) forward: Option<std::sync::Arc<std::sync::Mutex<Occurrence>>>,
    pub(super) log: Vec<String>,
    /// Per releasing lane of a give (warp, lane): its warp's count of Counter word events then. A take's acquire
    /// orders the lane's earlier word events before the taking lanes (C-reset-order, `LaunchState::knows`).
    pub(super) word_facts: Vec<(usize, u8, u32)>,
    /// Per releasing lane of a thread give, its last proxy fence of each space (B-later-fence, `ThreadFences::facts`).
    pub(super) fence_facts: Vec<super::intra::FenceFact>,
}

pub(super) struct PendingTarget {
    pub(super) entry: Entry,
    pub(super) warp: usize,
    pub(super) pieces: Vec<Piece>,
    pub(super) actors: Vec<(super::intra::ActorKey, u32)>,
    pub(super) owns: Vec<(super::intra::ActorKey, u32, u32)>,
    pub(super) give: u64,
    pub(super) link: u64,
    /// The give is whole only when all of `owns` are claimed: a completed
    /// payload not yet claimed has not bound its generation.
    pub(super) claimed: u32,
}

impl PendingTarget {
    pub(super) fn all_claimed(&self) -> bool {
        self.claimed >= self.owns.iter().map(|(_, after, through)| through.saturating_sub(*after)).sum::<u32>()
    }
}

fn tmem_only(pieces: &[Piece]) -> bool {
    pieces
        .iter()
        .all(|piece| piece.spans.runs().iter().all(|span| span.storage.0 == PhysicalAccessSpace::Tmem))
}

impl Occurrence {
    pub(super) fn new(id: u64, key: OccurrenceKey, label: String) -> Self {
        Self {
            id,
            key,
            label,
            bindings: Vec::new(),
            commits: Vec::new(),
            completed: BTreeSet::new(),
            gives: Vec::new(),
            thread_bytes: Vec::new(),
            pending_targets: Vec::new(),
            finalized: false,
            pending_takes: Vec::new(),
            takes: Vec::new(),
            init: false,
            rooted: Vec::new(),
            tag: ProxyTags::default(),
            placed: BTreeSet::new(),
            forward: None,
            log: Vec::new(),
            word_facts: Vec::new(),
            fence_facts: Vec::new(),
        }
    }

    pub(super) fn note(&mut self, line: impl FnOnce() -> String) {
        if super::tracing() {
            self.log.push(line());
        }
    }

    pub(super) fn absorb(&mut self, other: &mut Occurrence) {
        for binding in std::mem::take(&mut other.bindings) {
            self.bind(binding.0, binding.1);
        }
        self.commits.append(&mut other.commits);
        self.completed.append(&mut other.completed);
        self.gives.append(&mut other.gives);
        self.thread_bytes.append(&mut other.thread_bytes);
        self.pending_targets.append(&mut other.pending_targets);
        self.pending_takes.append(&mut other.pending_takes);
        self.placed.append(&mut other.placed);
        self.tag.merge(&other.tag);
        self.word_facts.append(&mut other.word_facts);
        self.fence_facts.append(&mut other.fence_facts);
        let from = other.id;
        self.note(|| format!("absorb {from}"));
        self.log.append(&mut other.log);
    }

    pub(super) fn bind(&mut self, barrier: SyncObject, generation: u64) {
        if !self.bindings.contains(&(barrier, generation)) {
            self.note(|| format!("bind {generation}"));
            self.bindings.push((barrier, generation));
        }
    }

    pub(super) fn bind_commit(&mut self, barrier: SyncObject, generation: u64, commit: (super::intra::ActorKey, u32)) {
        self.bind(barrier, generation);
        self.commits.push((commit, (barrier, generation)));
    }

    pub(super) fn accepts(&self, binding: Binding) -> bool {
        self.bindings.iter().all(|b| *b == binding)
    }

    fn released(&self, binding: &Binding) -> bool {
        self.completed.contains(binding)
            || self.commits.iter().filter(|(_, b)| b == binding).any(|(commit, _)| {
                self.commits.iter().any(|(other, b)| other == commit && self.completed.contains(b))
            })
    }

    #[track_caller]
    pub(super) fn add_give(&mut self, entry: Entry, pieces: Vec<Piece>, coverage: Coverage, giver_cta: usize, release: Release, arrived: Option<SyncObject>) {
        let caller = std::panic::Location::caller();
        let finalized = self.finalized;
        let (id, n) = (entry.id, pieces.len());
        self.note(|| format!("add_give entry {id} pieces {n} finalized {finalized} from {}:{}", caller.file().rsplit('/').next().unwrap_or(""), caller.line()));
        self.gives.push(Give { entry, pieces, coverage, giver_cta, release, arrived, released: false, site: 0, arrival: None });
    }

    pub(super) fn add_give_at(&mut self, site: u64, entry: Entry, pieces: Vec<Piece>, coverage: Coverage, giver_cta: usize, release: Release, arrived: Option<SyncObject>) {
        self.add_give(entry, pieces, coverage, giver_cta, release, arrived);
        self.gives.last_mut().expect("give").site = site;
    }

    pub(super) fn ready(&self) -> bool {
        !self.bindings.is_empty()
            && self.pending_targets.is_empty()
            && self.bindings.iter().all(|binding| self.released(binding))
    }

    /// M-pos holds by the binding the take was matched by; this checks M-scope
    /// (impl-contracts §1). Returns the W-scope warnings: cross-CTA handoffs at `.cta` scope (user, 2026-11-21).
    pub(super) fn check_take(&self, check: &ScopeCheck<'_>) -> Result<Vec<String>, String> {
        let mut warnings = Vec::new();
        if self.init {
            return Ok(warnings);
        }
        // A merged handoff binds several barriers (a multicast payload completes on each destination's): the
        // take observes the arrivals on its own barrier and the asynchronous completions.
        let observed = |give: &Give| give.arrived.is_none_or(|barrier| barrier == check.wait.barrier);
        let taken = super::region::SpanSet::union_all(check.pieces.iter().map(|piece| &piece.spans));
        for (entry, bytes) in &self.thread_bytes {
            let mut arrivals = self.gives.iter().filter(|give| give.entry.id == *entry && give.arrived.is_some()).peekable();
            if arrivals.peek().is_some() && !arrivals.any(|give| observed(give)) && bytes.overlaps_set(&taken) {
                return Err(format!(
                    "{}: the giving threads' accesses to the taken bytes are released only by arrivals on another barrier than the take waits on (M-pos)",
                    self.label
                ));
            }
        }
        for give in self.gives.iter().filter(|give| observed(give)) {
            let data = !tmem_only(&give.pieces);
            let cross = give.giver_cta != check.taker_cta;
            match give.release {
                Release::Relaxed if data && !give.pieces.is_empty() => {
                    return Err(format!(
                        "{}: a relaxed arrival hands over memory other than Tensor Memory (M-scope: no release)",
                        self.label
                    ));
                }
                Release::SharedCta => {
                    // Tensor Memory is ordered by the tcgen05 fences around the arrival, not by a release
                    // (M-tcgen), so only the other memory must be the giving CTA's shared memory.
                    let foreign = give.pieces.iter().any(|piece| {
                        piece.spans.runs().iter().any(|span| {
                            span.storage.0 != PhysicalAccessSpace::Tmem
                                && (span.storage.0 != PhysicalAccessSpace::Shared || span.storage.1 as usize != give.giver_cta)
                        })
                    });
                    if foreign {
                        return Err(format!(
                            "{}: a give after fence.release.sync_restrict::shared::cta.cluster hands over memory other than the giving CTA's shared memory and Tensor Memory (M-scope)",
                            self.label
                        ));
                    }
                }
                Release::Generic { scope } if cross && data && scope < MemoryScope::Cluster => {
                    warnings.push(format!(
                        "{}: cross-CTA data handoff narrower than cluster scope: the give from CTA {} releases at {scope:?} scope (M-scope)",
                        self.label, give.giver_cta
                    ));
                }
                _ => {}
            }
            if cross && !give.pieces.is_empty() && check.wait.scope < MemoryScope::Cluster && !matches!(give.release, Release::Async) {
                warnings.push(format!(
                    "{}: cross-CTA data handoff narrower than cluster scope: the take in CTA {} acquires at {:?} scope (M-scope)",
                    self.label, check.taker_cta, check.wait.scope
                ));
            }
            if data && !check.wait.acquire && !give.pieces.is_empty() && !check.pieces.is_empty() && !tmem_only(check.pieces) {
                return Err(format!(
                    "{}: the take's wait has no acquire semantics but takes memory other than Tensor Memory (M-scope)",
                    self.label
                ));
            }
        }
        Ok(warnings)
    }
}
