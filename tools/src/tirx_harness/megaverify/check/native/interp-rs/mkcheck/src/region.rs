//! Every check works on physical bytes: two views of one storage alias
//! exactly when their bytes overlap. A permission whose bytes cannot be
//! resolved is incomplete, never assumed.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use crate::{
    LaunchTopology, MkMarkerEffect, PermKind, OperationContext, PhysicalAccessSpace,
    PhysicalByteSpan, WarpMask,
};

const TMEM_CELL_BYTES: usize = 4;

/// Lanes of one Tensor Memory lane quadrant: a warp's tcgen05.ld/st reaches
/// only its quadrant (PTX 9.7.18.2.1).
const TMEM_QUADRANT: usize = 32;

/// The checker addresses Tensor Memory by quadrant, then column, then lane
/// (the interpreter's offsets are row-major), so a warp's load or store of a
/// column range is one span, and an MMA over all 128 lanes four.
fn tmem_rect(storage: StorageKey, columns: usize, (r0, r1): (usize, usize), (c0, c1): (usize, usize), out: &mut Vec<Span>) {
    let at = |lane: usize, column: usize| ((lane / TMEM_QUADRANT * columns + column) * TMEM_QUADRANT + lane % TMEM_QUADRANT) * TMEM_CELL_BYTES;
    let mut lane = r0;
    while lane < r1 {
        let quadrant_end = (lane / TMEM_QUADRANT + 1) * TMEM_QUADRANT;
        let stop = r1.min(quadrant_end);
        if lane % TMEM_QUADRANT == 0 && stop == quadrant_end {
            out.push(Span { storage, start: at(lane, c0), end: at(lane, c1 - 1) + TMEM_QUADRANT * TMEM_CELL_BYTES });
        } else {
            out.extend((c0..c1).map(|c| Span { storage, start: at(lane, c), end: at(stop - 1, c) + TMEM_CELL_BYTES }));
        }
        lane = stop;
    }
}

pub(super) type StorageKey = (PhysicalAccessSpace, u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct Span {
    pub(super) storage: StorageKey,
    pub(super) start: usize,
    pub(super) end: usize,
}

impl Span {
    pub(super) fn new(space: PhysicalAccessSpace, bytes: PhysicalByteSpan) -> Self {
        Self {
            storage: (space, bytes.allocation().get()),
            start: bytes.byte_offset(),
            end: bytes.byte_end(),
        }
    }

}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}#{}[{}, {})", self.storage.0, self.storage.1, self.start, self.end)
    }
}

fn spans_in(spans: impl IntoIterator<Item = Span>) -> impl Iterator<Item = Span> {
    spans.into_iter().filter(|s| s.start < s.end)
}

/// `count == 1` has `stride == len`; `count >= 2` has `stride > len`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct Run {
    pub(super) storage: StorageKey,
    pub(super) start: usize,
    pub(super) len: usize,
    pub(super) stride: usize,
    pub(super) count: usize,
}

impl Run {
    fn plain(storage: StorageKey, start: usize, end: usize) -> Self {
        Run { storage, start, len: end - start, stride: end - start, count: 1 }
    }

    pub(super) fn is_plain(&self) -> bool {
        self.count == 1
    }

    pub(super) fn end(&self) -> usize {
        self.start + (self.count - 1) * self.stride + self.len
    }

    pub(super) fn hull(&self) -> Span {
        Span { storage: self.storage, start: self.start, end: self.end() }
    }

    fn unit(&self, i: usize) -> Span {
        let start = self.start + i * self.stride;
        Span { storage: self.storage, start, end: start + self.len }
    }

    pub(super) fn units(self) -> impl Iterator<Item = Span> {
        (0..self.count).map(move |i| self.unit(i))
    }

    fn bytes(&self) -> usize {
        self.len * self.count
    }

    /// Its spans `a..b` (`a < b`).
    fn sub(&self, a: usize, b: usize) -> Run {
        let count = b - a;
        Run { start: self.start + a * self.stride, count, stride: if count == 1 { self.len } else { self.stride }, ..*self }
    }

    fn meeting(&self, lo: usize, hi: usize) -> (usize, usize) {
        if lo >= hi || hi <= self.start || lo >= self.end() {
            return (0, 0);
        }
        let i0 = if lo < self.start + self.len { 0 } else { (lo - self.start - self.len) / self.stride + 1 };
        let i1 = (hi - self.start).div_ceil(self.stride).min(self.count);
        (i0, i1.max(i0))
    }

    fn aligned(&self, other: &Run) -> bool {
        !self.is_plain()
            && !other.is_plain()
            && self.len == other.len
            && self.stride == other.stride
            && self.start % self.stride == other.start % self.stride
    }
}

/// Runs must be pushed in order of start, each at or after the end of the one
/// before. The form depends on the bytes only, so two sets are equal exactly
/// when their bytes are.
#[derive(Default)]
struct Builder(Vec<Run>);

impl Builder {
    fn span(&mut self, storage: StorageKey, start: usize, end: usize) {
        if start < end {
            self.push(Run::plain(storage, start, end));
        }
    }

    fn push(&mut self, run: Run) {
        let Some(last) = self.0.last_mut() else {
            self.0.push(run);
            return;
        };
        if last.storage == run.storage && run.start <= last.end() {
            debug_assert_eq!(run.start, last.end(), "pushed runs overlap");
            let tail = last.unit(last.count - 1);
            if last.count == 1 {
                self.0.pop();
            } else {
                last.count -= 1;
                if last.count == 1 {
                    last.stride = last.len;
                }
            }
            self.span(run.storage, tail.start, run.start + run.len);
            if run.count > 1 {
                self.push(run.sub(1, run.count));
            }
            return;
        }
        if last.storage == run.storage && last.len == run.len {
            if last.count >= 2 && run.start == last.start + last.count * last.stride {
                if run.count == 1 || run.stride == last.stride {
                    last.count += run.count;
                } else {
                    last.count += 1;
                    let rest = run.sub(1, run.count);
                    self.0.push(rest);
                }
                return;
            }
            if last.count == 1 {
                let stride = run.start - last.start;
                last.stride = stride;
                if run.count == 1 || run.stride == stride {
                    last.count += run.count;
                } else {
                    last.count = 2;
                    let rest = run.sub(1, run.count);
                    self.0.push(rest);
                }
                return;
            }
        }
        self.0.push(run);
    }

    fn clip(&mut self, run: &Run, lo: usize, hi: usize) {
        let (i0, i1) = run.meeting(lo, hi);
        if i0 >= i1 {
            return;
        }
        let (mut a, mut b) = (i0, i1);
        let head = run.unit(i0);
        if head.start < lo {
            self.span(run.storage, lo, head.end.min(hi));
            a += 1;
        }
        let tail = run.unit(i1 - 1);
        let tail_cut = b > a && tail.end > hi;
        if tail_cut {
            b -= 1;
        }
        if b > a {
            self.push(run.sub(a, b));
        }
        if tail_cut {
            self.span(run.storage, tail.start, hi);
        }
    }

    fn intersect(&mut self, a: &Run, b: &Run) {
        if a.is_plain() {
            self.clip(b, a.start, a.end());
        } else if b.is_plain() {
            self.clip(a, b.start, b.end());
        } else if a.aligned(b) {
            let (first, second) = if a.start <= b.start { (a, b) } else { (b, a) };
            let k = (second.start - first.start) / first.stride;
            let end = first.count.min(k + second.count);
            if k < end {
                self.push(first.sub(k, end));
            }
        } else {
            let (few, many) = if a.count <= b.count { (a, b) } else { (b, a) };
            let (lo, hi) = (many.start, many.end());
            for unit in few.units() {
                if unit.end > lo && unit.start < hi {
                    self.clip(many, unit.start, unit.end);
                }
            }
        }
    }

    fn subtract(&mut self, x: &Run, b: &Run) {
        let (lo, hi) = (b.start, b.end());
        if hi <= x.start || lo >= x.end() {
            self.push(*x);
            return;
        }
        if b.is_plain() {
            self.clip(x, x.start, lo);
            self.clip(x, hi, x.end());
            return;
        }
        if x.aligned(b) {
            let s = x.stride;
            let (k0, k1) = if b.start >= x.start {
                let k = (b.start - x.start) / s;
                (k, k + b.count)
            } else {
                let k = (x.start - b.start) / s;
                (0, b.count.saturating_sub(k))
            };
            if k0 > 0 {
                self.push(x.sub(0, k0.min(x.count)));
            }
            if k1 < x.count {
                self.push(x.sub(k1, x.count));
            }
            return;
        }
        if x.is_plain() {
            self.span(x.storage, x.start, lo.min(x.end()));
            let gaps = Run { storage: b.storage, start: b.start + b.len, len: b.stride - b.len, stride: b.stride, count: b.count - 1 };
            self.clip(&gaps, x.start, x.end());
            self.span(x.storage, hi.max(x.start), x.end());
            return;
        }
        self.clip(x, x.start, lo);
        let mut inside = Builder::default();
        inside.clip(x, lo, hi);
        for part in inside.0 {
            for unit in part.units() {
                self.subtract(&Run::plain(unit.storage, unit.start, unit.end), b);
            }
        }
        self.clip(x, hi, x.end());
    }

    /// `cluster`: runs by start whose hulls overlap.
    fn join(&mut self, cluster: &[Run]) {
        if let [one] = cluster {
            self.push(*one);
            return;
        }
        let storage = cluster[0].storage;
        let lo = cluster[0].start;
        let hi = cluster.iter().map(Run::end).max().expect("a run");
        if cluster.iter().all(Run::is_plain) || cluster.iter().any(|r| r.is_plain() && r.start == lo && r.end() == hi) {
            self.span(storage, lo, hi);
            return;
        }
        if let [a, b] = cluster {
            if a.aligned(b) {
                let k = (b.start - a.start) / a.stride;
                let count = a.count.max(k + b.count);
                self.push(Run { count, ..*a });
                return;
            }
        }
        let mut spans = cluster.iter().flat_map(|r| r.units()).map(|s| (s.start, s.end)).collect::<Vec<_>>();
        spans.sort_unstable();
        let (mut start, mut end) = spans[0];
        for (s, e) in spans.into_iter().skip(1) {
            if s <= end {
                end = end.max(e);
            } else {
                self.span(storage, start, end);
                (start, end) = (s, e);
            }
        }
        self.span(storage, start, end);
    }
}

/// Runs by storage and start, each ending before the next begins, in the
/// form `Builder` gives.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct SpanSet(Vec<Run>);

impl SpanSet {
    pub(super) fn from_spans(spans: impl IntoIterator<Item = Span>) -> Self {
        // Spans in order (an operation's fragments mostly are) stream into
        // the builder; the first one out of order sends the rest through a sort.
        let mut out = Builder::default();
        let mut current: Option<Span> = None;
        let mut spans = spans_in(spans);
        while let Some(span) = spans.next() {
            let Some(c) = current.as_mut() else {
                current = Some(span);
                continue;
            };
            if (span.storage, span.start) < (c.storage, c.start) {
                let mut rest = out.0.iter().flat_map(|r| r.units()).collect::<Vec<_>>();
                rest.push(*c);
                rest.push(span);
                rest.extend(spans);
                return Self::from_unordered(rest);
            }
            if c.storage == span.storage && span.start <= c.end {
                c.end = c.end.max(span.end);
            } else {
                out.span(c.storage, c.start, c.end);
                *c = span;
            }
        }
        if let Some(c) = current {
            out.span(c.storage, c.start, c.end);
        }
        Self(out.0)
    }

    /// `from_spans` without a `Span` per fragment while they stream in order.
    pub(super) fn from_fragments<'a>(space: PhysicalAccessSpace, fragments: impl IntoIterator<Item = &'a PhysicalByteSpan>) -> (Self, u64) {
        let mut out = Builder::default();
        let mut count = 0_u64;
        let mut current: Option<(u64, usize, usize)> = None;
        let mut fragments = fragments.into_iter();
        while let Some(bytes) = fragments.next() {
            count += 1;
            let (allocation, start, end) = (bytes.allocation().get(), bytes.byte_offset(), bytes.byte_end());
            let Some((c_allocation, c_start, c_end)) = current.as_mut() else {
                current = Some((allocation, start, end));
                continue;
            };
            if (allocation, start) < (*c_allocation, *c_start) {
                let mut rest = out.0.iter().flat_map(|r| r.units()).collect::<Vec<_>>();
                rest.push(Span { storage: (space, *c_allocation), start: *c_start, end: *c_end });
                rest.push(Span { storage: (space, allocation), start, end });
                for bytes in fragments {
                    count += 1;
                    rest.push(Span::new(space, *bytes));
                }
                return (Self::from_unordered(rest), count);
            }
            if *c_allocation == allocation && start <= *c_end {
                *c_end = (*c_end).max(end);
            } else {
                out.span((space, *c_allocation), *c_start, *c_end);
                current = Some((allocation, start, end));
            }
        }
        if let Some((allocation, start, end)) = current {
            out.span((space, allocation), start, end);
        }
        (Self(out.0), count)
    }

    fn from_unordered(mut spans: Vec<Span>) -> Self {
        spans.sort_unstable();
        let mut out = Builder::default();
        let mut current: Option<Span> = None;
        for span in spans {
            match current.as_mut() {
                Some(c) if c.storage == span.storage && span.start <= c.end => c.end = c.end.max(span.end),
                _ => {
                    if let Some(c) = current.replace(span) {
                        out.span(c.storage, c.start, c.end);
                    }
                }
            }
        }
        if let Some(c) = current {
            out.span(c.storage, c.start, c.end);
        }
        Self(out.0)
    }

    pub(super) fn runs(&self) -> &[Run] {
        &self.0
    }

    pub(super) fn by_storage(&self) -> Vec<SpanSet> {
        self.0.chunk_by(|a, b| a.storage == b.storage).map(|part| Self(part.to_vec())).collect()
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = Span> + '_ {
        self.0.iter().flat_map(|r| r.units())
    }

    /// One span per run, covering it and its gaps: for indexes that may
    /// over-approximate.
    pub(super) fn hulls(&self) -> impl Iterator<Item = Span> + '_ {
        self.0.iter().map(Run::hull)
    }

    pub(super) fn storage(&self) -> Option<StorageKey> {
        self.0.first().map(|r| r.storage)
    }

    /// Only for a one-storage set.
    pub(super) fn extent(&self) -> (usize, usize) {
        (self.0[0].start, self.0[self.0.len() - 1].end())
    }

    pub(super) fn bytes(&self) -> usize {
        self.0.iter().map(Run::bytes).sum()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn first_reaching(&self, span: &Span) -> usize {
        self.0.partition_point(|r| (r.storage, r.end()) <= (span.storage, span.start))
    }

    fn reaching(&self, span: Span) -> impl Iterator<Item = &Run> + '_ {
        self.0[self.first_reaching(&span)..].iter().take_while(move |r| r.storage == span.storage && r.start < span.end)
    }

    pub(super) fn overlaps(&self, span: &Span) -> bool {
        self.reaching(*span).any(|r| {
            let (i0, i1) = r.meeting(span.start, span.end);
            i0 < i1
        })
    }

    pub(super) fn window(&self, storage: StorageKey, start: usize, end: usize) -> SpanSet {
        let window = Span { storage, start, end };
        let mut out = Builder::default();
        for run in self.reaching(window) {
            if run.start >= start && run.end() <= end {
                out.push(*run);
            } else {
                out.clip(run, start, end);
            }
        }
        Self(out.0)
    }

    pub(super) fn overlaps_set(&self, other: &SpanSet) -> bool {
        let (small, large) = if self.0.len() <= other.0.len() { (self, other) } else { (other, self) };
        small.0.iter().any(|a| {
            let hull = a.hull();
            large.reaching(hull).any(|b| {
                if a.is_plain() || b.is_plain() || a.aligned(b) {
                    let mut out = Builder::default();
                    out.intersect(a, b);
                    !out.0.is_empty()
                } else {
                    a.units().any(|unit| {
                        let (i0, i1) = b.meeting(unit.start, unit.end);
                        i0 < i1
                    })
                }
            })
        })
    }

    pub(super) fn intersection(&self, other: &SpanSet) -> SpanSet {
        let mut out = Builder::default();
        let (small, large) = if self.0.len() <= other.0.len() { (self, other) } else { (other, self) };
        if small.0.len() * 16 < large.0.len() {
            for a in &small.0 {
                let hull = a.hull();
                for b in large.reaching(hull) {
                    out.intersect(a, b);
                }
            }
            return Self(out.0);
        }
        let (a, b) = (&self.0, &other.0);
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            let (x, y) = (&a[i], &b[j]);
            if x.storage == y.storage && x.start < y.end() && y.start < x.end() {
                out.intersect(x, y);
            }
            if (x.storage, x.end()) <= (y.storage, y.end()) {
                i += 1;
            } else {
                j += 1;
            }
        }
        Self(out.0)
    }

    pub(super) fn difference(&self, other: &SpanSet) -> SpanSet {
        let mut out = Builder::default();
        let b = &other.0;
        let mut j = 0;
        let mut pieces: Vec<Run> = Vec::new();
        for x in &self.0 {
            while j < b.len() && (b[j].storage, b[j].end()) <= (x.storage, x.start) {
                j += 1;
            }
            let mut k = j;
            if !(k < b.len() && b[k].storage == x.storage && b[k].start < x.end()) {
                out.push(*x);
                continue;
            }
            pieces.clear();
            pieces.push(*x);
            while k < b.len() && b[k].storage == x.storage && b[k].start < x.end() {
                let mut next = Builder::default();
                for piece in &pieces {
                    next.subtract(piece, &b[k]);
                }
                pieces = next.0;
                k += 1;
            }
            for piece in &pieces {
                out.push(*piece);
            }
        }
        Self(out.0)
    }

    /// A covered span lies inside one byte range: the ranges are maximal.
    pub(super) fn covers(&self, span: &Span) -> bool {
        span.start >= span.end
            || self.reaching(*span).next().is_some_and(|r| {
                let (i0, i1) = r.meeting(span.start, span.end);
                i1 == i0 + 1 && {
                    let unit = r.unit(i0);
                    unit.start <= span.start && span.end <= unit.end
                }
            })
    }

    pub(super) fn covers_set(&self, other: &SpanSet) -> bool {
        other.0.iter().all(|y| {
            if y.is_plain() {
                return self.covers(&y.hull());
            }
            let hull = y.hull();
            let mut pieces = vec![*y];
            for b in self.reaching(hull) {
                if b.is_plain() && b.start <= y.start && y.end() <= b.end() {
                    return true;
                }
                let mut next = Builder::default();
                for piece in &pieces {
                    next.subtract(piece, b);
                }
                pieces = next.0;
                if pieces.is_empty() {
                    return true;
                }
            }
            pieces.is_empty()
        })
    }

    pub(super) fn union(&self, other: &SpanSet) -> SpanSet {
        if self.0.is_empty() {
            return other.clone();
        }
        if other.0.is_empty() {
            return self.clone();
        }
        let (a, b) = (&self.0, &other.0);
        let (mut i, mut j) = (0, 0);
        Self::join_sorted(std::iter::from_fn(|| {
            if i == a.len() && j == b.len() {
                return None;
            }
            Some(if j == b.len() || (i < a.len() && (a[i].storage, a[i].start) <= (b[j].storage, b[j].start)) {
                i += 1;
                a[i - 1]
            } else {
                j += 1;
                b[j - 1]
            })
        }))
    }

    /// Sorted once and joined: a union per set would copy the growing set each
    /// time.
    pub(super) fn union_all<'a>(sets: impl IntoIterator<Item = &'a SpanSet>) -> SpanSet {
        // A set alone is its own union (every set is in `Builder`'s form): no collection, sort or join.
        let mut sets = sets.into_iter().filter(|set| !set.0.is_empty());
        let Some(first) = sets.next() else { return SpanSet::default() };
        let Some(second) = sets.next() else { return first.clone() };
        let mut runs = first.0.iter().chain(&second.0).copied().chain(sets.flat_map(|set| set.0.iter().copied())).collect::<Vec<_>>();
        runs.sort_unstable_by_key(|run| (run.storage, run.start));
        Self::join_sorted(runs.into_iter())
    }

    /// `runs` in order of (storage, start).
    fn join_sorted(runs: impl Iterator<Item = Run>) -> SpanSet {
        let mut out = Builder::default();
        let mut cluster: Vec<Run> = Vec::new();
        let mut cluster_end = 0;
        for next in runs {
            match cluster.first() {
                Some(first) if first.storage == next.storage && next.start < cluster_end => {
                    cluster_end = cluster_end.max(next.end());
                    cluster.push(next);
                }
                _ => {
                    if !cluster.is_empty() {
                        out.join(&cluster);
                    }
                    cluster.clear();
                    cluster_end = next.end();
                    cluster.push(next);
                }
            }
        }
        if !cluster.is_empty() {
            out.join(&cluster);
        }
        Self(out.0)
    }
}

impl fmt::Display for SpanSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, run) in self.0.iter().take(4).enumerate() {
            if index > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{}", run.unit(0))?;
            if run.count > 1 {
                write!(f, " every {} x{}", run.stride, run.count)?;
            }
        }
        if self.0.len() > 4 {
            write!(f, ", ... ({} runs)", self.0.len())?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(super) struct Piece {
    pub(super) kind: PermKind,
    pub(super) spans: SpanSet,
    pub(super) lanes: WarpMask,
    pub(super) copy: usize,
    pub(super) label: Arc<str>,
}

impl Piece {
    /// A marker names few pieces: joining one at a time is cheaper than
    /// `SpanSet::union_all`.
    pub(super) fn spans_of<'a>(pieces: impl IntoIterator<Item = &'a Piece>) -> SpanSet {
        pieces.into_iter().fold(SpanSet::default(), |all, piece| all.union(&piece.spans))
    }
}

pub(super) fn kind_name(kind: PermKind) -> &'static str {
    match kind {
        PermKind::Write => "W",
        PermKind::Read => "R",
        PermKind::Add => "ADD",
        PermKind::Append => "APPEND",
    }
}

pub(super) struct Resolver {
    pub(super) topology: LaunchTopology,
}

const TMEM_GEOMETRY: (usize, usize) = (
    numsim_core::arena::addr::TMEM_LANES as usize,
    numsim_core::arena::addr::TMEM_COLS as usize,
);

impl Resolver {
    pub(super) fn new(topology: LaunchTopology) -> Self {
        Self { topology }
    }

    /// A Tensor Memory allocation's id is its CTA.
    pub(super) fn geometry(&self, allocation: u64) -> Option<(usize, usize)> {
        ((allocation as usize) < self.topology.cta_count()).then_some(TMEM_GEOMETRY)
    }

    /// `Err` is an error in the declaration; `Ok(Err)` an unresolvable region
    /// (incomplete).
    pub(super) fn pieces(
        &self,
        operation: &OperationContext,
        marker: &MkMarkerEffect,
        mask: WarpMask,
    ) -> Result<Result<Vec<Piece>, String>, String> {
        if let Some(first) = mask.first() {
            let alike = |p: &crate::MkPermission| {
                let same = |v: &crate::WarpValue<i64>| mask.into_iter().all(|lane| v[lane] == v[first]);
                p.shape().iter().all(same)
                    && p.ranges().iter().all(|(lo, extent)| same(lo) && same(extent))
                    && p.ctas().is_none_or(|(a, b)| same(a) && same(b))
                    && mask.into_iter().all(|lane| p.global_spans(lane) == p.global_spans(first))
            };
            if mask.count() > 1 && marker.permissions().iter().all(alike) {
                let one = WarpMask(1 << first);
                return Ok(self.pieces(operation, marker, one)?.map(|pieces| {
                    pieces.into_iter().map(|piece| Piece { lanes: mask, ..piece }).collect()
                }));
            }
        }
        let warp = operation.id().global_warp_id();
        let cta = warp / self.topology.warps_per_cta();
        let cluster_base = cta - cta % self.topology.ctas_per_cluster();
        // Lanes naming the same bytes name one collective piece; a lane naming
        // them again names another share (its k-th naming joins the other
        // lanes' k-th).
        let mut pieces = BTreeMap::<(PermKind, SpanSet, usize), Piece>::new();
        let mut named = super::fasthash::HashMap::<(usize, PermKind, SpanSet), usize>::default();
        for permission in marker.permissions() {
            if permission.collection().is_some() {
                return Ok(Err("permission collections are not supported yet".into()));
            }
            if permission.shape().len() != permission.ranges().len() {
                return Err(format!(
                    "permission {:?} rank does not match its shape",
                    permission.logical_buffer()
                ));
            }
            for lane in mask {
                let mut ranges = Vec::with_capacity(permission.ranges().len());
                let mut empty = false;
                for (shape, (lower, extent)) in permission.shape().iter().zip(permission.ranges()) {
                    let (shape, lower, extent) = (shape[lane], lower[lane], extent[lane]);
                    let upper = lower.checked_add(extent).ok_or_else(|| {
                        format!("permission {:?} range overflows", permission.logical_buffer())
                    })?;
                    if lower < 0 || extent < 0 || (extent > 0 && upper > shape) {
                        return Err(format!(
                            "permission {:?} has range [{lower}, {upper}) outside [0, {shape})",
                            permission.logical_buffer()
                        ));
                    }
                    empty |= extent == 0;
                    ranges.push((lower, upper));
                }
                if empty {
                    continue;
                }
                let scope = permission.scope();
                let ctas: Vec<usize> = match permission.ctas() {
                    Some((first, end)) => {
                        if !scope.starts_with("shared") && !scope.starts_with("tmem") {
                            return Err(format!(
                                "permission {:?} uses ctas= outside CTA-local storage",
                                permission.logical_buffer()
                            ));
                        }
                        let (first, end) = (first[lane], end[lane]);
                        if first < 0 || end <= first || end as usize > self.topology.ctas_per_cluster() {
                            return Err(format!(
                                "permission {:?} has CTA range [{first}, {end}) outside this cluster",
                                permission.logical_buffer()
                            ));
                        }
                        (first as usize..end as usize).map(|rank| cluster_base + rank).collect()
                    }
                    None => vec![cta],
                };
                let label = || -> Arc<str> {
                    format!(
                        "{}[{}]",
                        permission.logical_buffer(),
                        ranges
                            .iter()
                            .map(|(lo, hi)| format!("{lo}:{hi}"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                    .into()
                };
                for target in ctas {
                    let spans = if scope == "tmem" {
                        match self.tmem_spans(target, &ranges) {
                            Some(spans) => spans,
                            None => {
                                return Ok(Err(format!(
                                    "TMEM permission {} has no resolvable backing geometry", label()
                                )))
                            }
                        }
                    } else {
                        let space = if scope == "global" {
                            PhysicalAccessSpace::Global
                        } else if scope.starts_with("shared") {
                            PhysicalAccessSpace::Shared
                        } else {
                            return Ok(Err(format!("permission {} has unsupported scope {scope:?}", label())));
                        };
                        let declared = permission.global_spans(lane);
                        if declared.is_empty() {
                            return Ok(Err(format!(
                                "permission {} has no exact physical bytes", label()
                            )));
                        }
                        let cta_count = self.topology.cta_count() as u64;
                        declared
                            .iter()
                            .map(|&span| {
                                let span = if space == PhysicalAccessSpace::Shared {
                                    // Shared backings are allocated one per CTA in
                                    // global-CTA order at the same offset.
                                    let issuer = span.allocation().get();
                                    let group = issuer - issuer % cta_count;
                                    PhysicalByteSpan::new(
                                        crate::PhysicalAllocationId::new(group + target as u64),
                                        span.byte_offset(),
                                        span.byte_len(),
                                    )
                                    .expect("translating a valid shared span preserves its bounds")
                                } else {
                                    span
                                };
                                Span::new(space, span)
                            })
                            .collect::<Vec<_>>()
                    };
                    let set = SpanSet::from_spans(spans);
                    let copy = named.entry((lane, permission.kind(), set.clone())).or_insert(0);
                    let entry = pieces
                        .entry((permission.kind(), set.clone(), *copy))
                        .or_insert_with(|| Piece {
                            kind: permission.kind(),
                            spans: set.clone(),
                            lanes: WarpMask::NONE,
                            label: label(),
                            copy: *copy,
                        });
                    *copy += 1;
                    entry.lanes = entry.lanes.or(WarpMask(1 << lane));
                }
            }
        }
        Ok(Ok(pieces.into_values().collect()))
    }

    fn tmem_spans(&self, cta: usize, ranges: &[(i64, i64)]) -> Option<Vec<Span>> {
        let (rows, columns) = self.geometry(cta as u64)?;
        let (first, end, lower, upper) = match *ranges {
            [(lower, upper)] => (0, rows as i64, lower, upper),
            [(first, end), (lower, upper)] => (first, end, lower, upper),
            _ => return None,
        };
        if !(0 <= first && first < end && end <= rows as i64 && 0 <= lower && lower < upper && upper <= columns as i64) {
            return None;
        }
        let mut out = Vec::new();
        tmem_rect(
            (PhysicalAccessSpace::Tmem, cta as u64),
            columns,
            (first as usize, end as usize),
            (lower as usize, upper as usize),
            &mut out,
        );
        Some(out)
    }

    pub(super) fn tmem_cells(&self, set: SpanSet) -> SpanSet {
        if !set.runs().iter().any(|r| r.storage.0 == PhysicalAccessSpace::Tmem) {
            return set;
        }
        let mut out = Vec::new();
        let mut segments = Vec::new();
        let mut geometry: Option<(u64, Option<(usize, usize)>)> = None;
        for span in set.iter() {
            if span.storage.0 != PhysicalAccessSpace::Tmem {
                out.push(span);
                continue;
            }
            let known = match geometry {
                Some((allocation, known)) if allocation == span.storage.1 => known,
                _ => {
                    let known = self.geometry(span.storage.1);
                    geometry = Some((span.storage.1, known));
                    known
                }
            };
            let Some((_, columns)) = known else {
                out.push(span);
                continue;
            };
            let (mut cell, end) = (span.start / TMEM_CELL_BYTES, span.end.div_ceil(TMEM_CELL_BYTES));
            while cell < end {
                let row = cell / columns;
                let stop = end.min((row + 1) * columns);
                segments.push((span.storage, columns, cell - row * columns, stop - row * columns, row));
                cell = stop;
            }
        }
        segments.sort_unstable();
        let mut index = 0;
        while index < segments.len() {
            let (storage, columns, c0, c1, r0) = segments[index];
            let mut r1 = r0 + 1;
            index += 1;
            while index < segments.len() && segments[index] == (storage, columns, c0, c1, r1) {
                r1 += 1;
                index += 1;
            }
            tmem_rect(storage, columns, (r0, r1), (c0, c1), &mut out);
        }
        SpanSet::from_spans(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(ranges: &[(u64, usize, usize)]) -> SpanSet {
        SpanSet::from_spans(ranges.iter().map(|&(a, start, end)| Span { storage: (PhysicalAccessSpace::Shared, a), start, end }))
    }

    #[test]
    fn fragments_build_the_set_of_their_spans() {
        let mut seed = 7_u64;
        let mut next = |m: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % m
        };
        for case in 0..4000 {
            let n = 1 + next(40);
            let mut at = next(64);
            let fragments = (0..n)
                .map(|_| {
                    match next(10) {
                        0 => at = next(256),
                        1 => at += next(16),
                        2 => at = at.saturating_sub(next(8)),
                        _ => {}
                    }
                    let allocation = if case % 3 == 0 && next(6) == 0 { 2 } else { 1 };
                    let len = 1 + next(12);
                    let span = PhysicalByteSpan::new(crate::PhysicalAllocationId::new(allocation), at, len).expect("nonempty");
                    at += len;
                    span
                })
                .collect::<Vec<_>>();
            let space = PhysicalAccessSpace::Shared;
            let expected = SpanSet::from_spans(fragments.iter().map(|b| Span::new(space, *b)));
            let (got, count) = SpanSet::from_fragments(space, fragments.iter());
            assert_eq!(got, expected, "case {case}: {fragments:?}");
            assert_eq!(count, n as u64);
        }
    }

    #[test]
    fn window_is_the_intersection_with_its_span() {
        let mut seed = 99_u64;
        let mut next = |m: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % m
        };
        for _ in 0..500 {
            let ranges = (0..next(8)).map(|_| {
                let (a, start) = (next(2) as u64, next(200));
                (a, start, start + next(30))
            }).collect::<Vec<_>>();
            let s = set(&ranges);
            let (a, start) = (next(2) as u64, next(220));
            let end = start + next(80);
            let span = Span { storage: (PhysicalAccessSpace::Shared, a), start, end };
            assert_eq!(s.window(span.storage, start, end), s.intersection(&SpanSet::from_spans([span])), "{ranges:?} {span:?}");
        }
    }

    #[test]
    fn set_operations_match_bytes() {
        let bytes = |s: &SpanSet| {
            s.iter().flat_map(|x| (x.start..x.end).map(move |b| (x.storage.1, b))).collect::<std::collections::BTreeSet<_>>()
        };
        let cases = [
            (vec![(0, 0, 10), (0, 20, 30), (1, 0, 5)], vec![(0, 5, 25), (1, 3, 9), (2, 0, 1)]),
            (vec![(0, 0, 4), (0, 4, 8), (0, 2, 3)], vec![(0, 1, 2), (0, 3, 5), (0, 7, 12)]),
            (vec![], vec![(0, 0, 1)]),
            (vec![(3, 10, 20)], vec![(1, 0, 100), (3, 0, 11), (3, 19, 25)]),
        ];
        for (a, b) in cases {
            let (a, b) = (set(&a), set(&b));
            let (x, y) = (bytes(&a), bytes(&b));
            assert_eq!(bytes(&a.intersection(&b)), x.intersection(&y).copied().collect());
            assert_eq!(bytes(&a.difference(&b)), x.difference(&y).copied().collect());
            assert_eq!(bytes(&a.union(&b)), x.union(&y).copied().collect());
            assert_eq!(a.overlaps_set(&b), !x.is_disjoint(&y));
        }
    }

    #[test]
    fn tmem_rectangles_cover_their_cells() {
        let storage = (PhysicalAccessSpace::Tmem, 0);
        let (rows, columns) = (128, 16);
        let cells = |spans: &[Span]| spans.iter().flat_map(|s| s.start / 4..s.end / 4).collect::<std::collections::BTreeSet<_>>();
        let mut all = Vec::new();
        tmem_rect(storage, columns, (0, rows), (0, columns), &mut all);
        assert_eq!(all.len(), 4);
        assert_eq!(cells(&all), (0..rows * columns).collect());
        for (r, c) in [((0, 128), (4, 8)), ((32, 64), (0, 2)), ((5, 70), (3, 4)), ((96, 128), (0, 16))] {
            let mut out = Vec::new();
            tmem_rect(storage, columns, r, c, &mut out);
            let mut expected = std::collections::BTreeSet::new();
            for lane in r.0..r.1 {
                for column in c.0..c.1 {
                    let mut one = Vec::new();
                    tmem_rect(storage, columns, (lane, lane + 1), (column, column + 1), &mut one);
                    expected.extend(cells(&one));
                }
            }
            assert_eq!(cells(&out), expected);
            assert_eq!(expected.len(), (r.1 - r.0) * (c.1 - c.0));
        }
        let mut warp = Vec::new();
        tmem_rect(storage, columns, (32, 64), (0, 8), &mut warp);
        assert_eq!(warp.len(), 1);
    }
}

#[cfg(test)]
mod span_set_algebra {
    use super::*;
    use std::collections::BTreeSet;

    fn storage(k: u64) -> StorageKey {
        (if k == 0 { PhysicalAccessSpace::Shared } else { PhysicalAccessSpace::Global }, k)
    }

    fn random(seed: &mut u64, n: usize) -> SpanSet {
        let mut next = || {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *seed
        };
        let mut spans = Vec::new();
        for _ in 0..n {
            let start = (next() % 512) as usize;
            let len = 1 + (next() % 24) as usize;
            let at = storage(next() % 2);
            if next() % 3 == 0 {
                let len = [4, 8, 8, 3][(next() % 4) as usize];
                let stride = [16, 16, 12, 8][(next() % 4) as usize];
                let start = start - start % [1, 4, 8, 16][(next() % 4) as usize];
                for i in 0..(next() % 20) as usize {
                    spans.push(Span { storage: at, start: start + i * stride, end: start + i * stride + len });
                }
            } else {
                spans.push(Span { storage: at, start, end: start + len });
            }
        }
        SpanSet::from_spans(spans)
    }

    fn bytes(set: &SpanSet) -> BTreeSet<(StorageKey, usize)> {
        set.iter().flat_map(|s| (s.start..s.end).map(move |b| (s.storage, b))).collect()
    }

    fn canonical(set: &SpanSet) -> bool {
        let spans = set.iter().collect::<Vec<_>>();
        spans.windows(2).all(|w| (w[0].storage, w[0].end) < (w[1].storage, w[1].start))
            && spans.iter().all(|s| s.start < s.end)
            && *set == SpanSet::from_spans(spans.iter().copied())
            && set.runs().iter().all(|r| if r.count == 1 { r.stride == r.len } else { r.stride > r.len })
    }

    #[test]
    fn set_operations_match_bytes() {
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let (mut periodic, mut unaligned) = (0, 0);
        for round in 0..4000 {
            let (n, m) = (1 + round % 40, 1 + (round * 7) % 300);
            let (a, b) = (random(&mut seed, n), random(&mut seed, m));
            periodic += a.runs().iter().chain(b.runs()).filter(|r| r.count > 2).count();
            unaligned += a.runs().iter().filter(|x| x.count > 1 && b.runs().iter().any(|y| y.count > 1 && !x.aligned(y) && SpanSet::from_spans([x.hull()]).overlaps(&y.hull()))).count();
            let (x, y) = (bytes(&a), bytes(&b));
            for (got, want) in [
                (a.intersection(&b), x.intersection(&y).copied().collect::<BTreeSet<_>>()),
                (b.intersection(&a), x.intersection(&y).copied().collect()),
                (a.difference(&b), x.difference(&y).copied().collect()),
                (b.difference(&a), y.difference(&x).copied().collect()),
                (a.union(&b), x.union(&y).copied().collect()),
                (SpanSet::union_all([&a, &b, &a.intersection(&b)]), x.union(&y).copied().collect()),
            ] {
                assert!(canonical(&got), "round {round}: {got:?}");
                assert_eq!(bytes(&got), want, "round {round}");
            }
            assert_eq!(a.covers_set(&b), y.is_subset(&x), "round {round}");
            assert_eq!(b.covers_set(&a), x.is_subset(&y), "round {round}");
            assert_eq!(a.overlaps_set(&b), !x.is_disjoint(&y), "round {round}");
            assert!(canonical(&a) && canonical(&b), "round {round}");
            for span in b.iter().chain(a.iter()).take(8) {
                let wide = Span { start: span.start.saturating_sub(5), end: span.end + 3, ..span };
                for probe in [span, wide] {
                    let want = (probe.start..probe.end).map(|byte| (probe.storage, byte)).collect::<BTreeSet<_>>();
                    assert_eq!(a.covers(&probe), want.is_subset(&x), "round {round} {probe:?}");
                    assert_eq!(a.overlaps(&probe), !want.is_disjoint(&x), "round {round} {probe:?}");
                    assert_eq!(bytes(&a.window(probe.storage, probe.start, probe.end)), want.intersection(&x).copied().collect(), "round {round}");
                }
            }
        }
        // The progressions and their mixed-lattice paths are exercised.
        assert!(periodic > 4000 && unaligned > 400, "{periodic} {unaligned}");
    }
}
