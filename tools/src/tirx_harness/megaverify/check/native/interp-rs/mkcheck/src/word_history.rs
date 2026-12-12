//! The checker's numbering of a declared word's writes (the word log): entry 0 of a word's history is its
//! initial value, entry `i` the `i`-th recorded write covering it, in delivery order. A wait names the writes it
//! accepted by `WriteRef`; [`WordHistory::accepted_bits`] turns them into bits of this numbering.
//!
//! A forked stream sees the history at the fork and its own writes. That is the whole history of any word it
//! waits on: a partition that reads bytes another one writes in the same phase is delivered before the writer.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use numsim_core::arena::{AllocId, ByteSpan};
use numsim_core::effect::WriteRef;

#[derive(Clone, Default)]
pub(super) struct WordHistory {
    base: Arc<Writes>,
    own: Writes,
    /// The next write's position in delivery order.
    next: u64,
}

#[derive(Clone, Default)]
struct Writes {
    allocs: HashMap<AllocId, AllocWrites>,
    /// Each write's allocation, span and position.
    at: HashMap<WriteRef, Vec<(AllocId, ByteSpan, u64)>>,
}

#[derive(Clone, Default)]
struct AllocWrites {
    /// The positions of the writes of each span, ascending.
    by_span: BTreeMap<ByteSpan, Vec<u64>>,
    /// The longest span written: a write overlapping `span` starts after `span.start - longest`.
    longest: u64,
}

impl Writes {
    fn push(&mut self, alloc: AllocId, span: ByteSpan, pos: u64, write: WriteRef) {
        let a = self.allocs.entry(alloc).or_default();
        a.longest = a.longest.max(span.len);
        a.by_span.entry(span).or_default().push(pos);
        self.at.entry(write).or_default().push((alloc, span, pos));
    }

    /// The positions of the writes overlapping `alloc`'s `span`, per written span.
    fn overlapping<'a>(&'a self, alloc: AllocId, span: ByteSpan, out: &mut Vec<&'a [u64]>) {
        let Some(a) = self.allocs.get(&alloc) else { return };
        let lo = ByteSpan::new(span.start.saturating_sub(a.longest), 0);
        let found = a.by_span.range(lo..ByteSpan::new(span.end(), 0)).filter(|(s, _)| s.overlaps(span));
        out.extend(found.map(|(_, positions)| positions.as_slice()));
    }

    /// The position of `write`'s first write overlapping `alloc`'s `span`.
    fn position(&self, write: &WriteRef, alloc: AllocId, span: ByteSpan) -> Option<u64> {
        self.at.get(write)?.iter().find(|&&(a, s, _)| a == alloc && s.overlaps(span)).map(|&(_, _, pos)| pos)
    }

    /// Every write, in delivery order.
    fn drain(&mut self) -> Vec<(u64, AllocId, ByteSpan, WriteRef)> {
        self.allocs.clear();
        let mut all: Vec<_> =
            self.at.drain().flat_map(|(w, at)| at.into_iter().map(move |(alloc, span, pos)| (pos, alloc, span, w))).collect();
        all.sort_unstable_by_key(|&(pos, ..)| pos);
        all
    }
}

impl WordHistory {
    pub(super) fn record(&mut self, alloc: AllocId, span: ByteSpan, write: WriteRef) {
        self.own.push(alloc, span, self.next, write);
        self.next += 1;
    }

    /// `accepted` as bits of the history of `alloc`'s word `span`; a write not in the history sets no bit.
    pub(super) fn accepted_bits(&self, alloc: AllocId, span: ByteSpan, accepted: &[WriteRef]) -> Vec<u64> {
        let mut lists = Vec::new();
        self.base.overlapping(alloc, span, &mut lists);
        self.own.overlapping(alloc, span, &mut lists);
        let len = 1 + lists.iter().map(|l| l.len()).sum::<usize>();
        let mut bits = vec![0u64; len.div_ceil(64)];
        for w in accepted {
            let i = match w {
                WriteRef::Init => 0,
                WriteRef::Write { .. } => {
                    let Some(pos) = self.base.position(w, alloc, span).or_else(|| self.own.position(w, alloc, span)) else {
                        continue;
                    };
                    1 + lists.iter().map(|l| l.partition_point(|&p| p < pos)).sum::<usize>()
                }
            };
            bits[i / 64] |= 1 << (i % 64);
        }
        bits
    }

    /// The history a forked stream starts from.
    pub(super) fn fork(&mut self) -> WordHistory {
        if !self.own.at.is_empty() {
            let base = Arc::make_mut(&mut self.base);
            for (pos, alloc, span, write) in self.own.drain() {
                base.push(alloc, span, pos, write);
            }
        }
        WordHistory { base: Arc::clone(&self.base), own: Writes::default(), next: self.next }
    }

    /// A forked stream's writes follow this stream's, in the order the partitions are joined.
    pub(super) fn join(&mut self, mut child: WordHistory) {
        for (_, alloc, span, write) in child.own.drain() {
            self.record(alloc, span, write);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numsim_core::effect::{Agent, StepId};
    use numsim_core::observe::WarpId;

    fn w(seq: u64) -> WriteRef {
        WriteRef::Write { step: StepId { agent: Agent::Warp(WarpId(0)), seq }, lane: 0 }
    }

    /// The numbering is the delivery order of the writes covering the word, across a fork and join.
    #[test]
    fn bits_follow_the_covering_writes_in_order() {
        let (a, word) = (AllocId(1), ByteSpan::new(8, 8));
        let mut h = WordHistory::default();
        h.record(a, word, w(0));
        h.record(a, ByteSpan::new(0, 8), w(1)); // another word
        h.record(a, ByteSpan::new(12, 4), w(2)); // half of the word
        let mut child = h.fork();
        child.record(a, word, w(3));
        assert_eq!(child.accepted_bits(a, word, &[WriteRef::Init, w(2), w(3)]), vec![0b1101]);
        h.join(child);
        h.record(a, word, w(4));
        assert_eq!(h.accepted_bits(a, word, &[w(4), w(0), w(1)]), vec![0b10010]);
        assert_eq!(h.accepted_bits(a, ByteSpan::new(8, 4), &[w(0), w(3)]), vec![0b110]);
    }
}
