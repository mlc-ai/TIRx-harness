//! Analysis metadata (shadow cells, clocks) lives in the checkers, never
//! here.
//!
//! Global allocations are separated by an unmapped guard gap so a pointer
//! overrun is an OOB error, not a silent hit on a neighbour. `Space::Reg`
//! allocations are metadata-only so async register writers (tcgen05.ld) can
//! be described as spans to checkers.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Space {
    Global,
    Shared,
    Local,
    Param,
    Tmem,
    Reg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AllocId(pub u32);

impl fmt::Display for AllocId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "alloc{}", self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Owner {
    Launch,
    Cta(u32),
    Warp(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ByteSpan {
    pub start: u64,
    pub len: u64,
}

impl ByteSpan {
    pub const fn new(start: u64, len: u64) -> ByteSpan {
        ByteSpan { start, len }
    }
    pub const fn end(self) -> u64 {
        self.start + self.len
    }
    pub const fn overlaps(self, o: ByteSpan) -> bool {
        self.start < o.end() && o.start < self.end()
    }
    pub const fn shifted(self, by: u64) -> ByteSpan {
        ByteSpan { start: self.start + by, len: self.len }
    }
    pub fn coalesce(spans: &mut Vec<ByteSpan>) {
        spans.retain(|s| s.len > 0);
        spans.sort_unstable();
        let mut out: Vec<ByteSpan> = Vec::with_capacity(spans.len());
        for s in spans.drain(..) {
            match out.last_mut() {
                Some(last) if s.start <= last.end() => {
                    let end = last.end().max(s.end());
                    last.len = end - last.start;
                }
                _ => out.push(s),
            }
        }
        *spans = out;
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BitSet {
    words: Vec<u64>,
    len: u64,
}

impl BitSet {
    pub fn new(len: u64, value: bool) -> BitSet {
        let n = len.div_ceil(64) as usize;
        let mut b = BitSet { words: vec![if value { u64::MAX } else { 0 }; n], len };
        b.trim();
        b
    }
    fn trim(&mut self) {
        let r = self.len % 64;
        if r != 0 {
            if let Some(w) = self.words.last_mut() {
                *w &= (1u64 << r) - 1;
            }
        }
    }
    pub fn len(&self) -> u64 {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn get(&self, i: u64) -> bool {
        (self.words[(i / 64) as usize] >> (i % 64)) & 1 == 1
    }
    #[inline]
    pub fn set_range(&mut self, start: u64, len: u64, value: bool) {
        let mut i = start;
        let end = start + len;
        while i < end {
            let w = (i / 64) as usize;
            let bit = i % 64;
            let n = (64 - bit).min(end - i);
            let m = if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << bit };
            if value {
                self.words[w] |= m;
            } else {
                self.words[w] &= !m;
            }
            i += n;
        }
    }
    pub fn first_set(&self, start: u64, len: u64) -> Option<u64> {
        let mut i = start;
        let end = start + len;
        while i < end {
            let w = (i / 64) as usize;
            let bit = i % 64;
            let n = (64 - bit).min(end - i);
            let m = if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << bit };
            let set = self.words[w] & m;
            if set != 0 {
                return Some(w as u64 * 64 + set.trailing_zeros() as u64);
            }
            i += n;
        }
        None
    }

    /// Requires `n <= 64` and `start + n <= len`.
    #[inline]
    fn bits_at(&self, start: u64, n: u64) -> u64 {
        let w = (start / 64) as usize;
        let sh = start % 64;
        let mut v = self.words[w] >> sh;
        if sh != 0 && sh + n > 64 {
            v |= self.words[w + 1] << (64 - sh);
        }
        if n == 64 { v } else { v & ((1u64 << n) - 1) }
    }

    pub fn slice(&self, start: u64, len: u64) -> BitSet {
        let mut out = BitSet::new(len, false);
        out.copy_bits(0, self, start, len);
        out
    }

    pub fn copy_bits(&mut self, at: u64, src: &BitSet, from: u64, len: u64) {
        copy_bits_into(&mut self.words, at, src, from, len);
    }

    /// `self` and `other` must have the same length.
    pub fn intersects(&self, other: &BitSet) -> bool {
        self.words.iter().zip(&other.words).any(|(a, b)| a & b != 0)
    }

    #[inline]
    pub fn first_clear(&self, start: u64, len: u64) -> Option<u64> {
        let mut i = start;
        let end = start + len;
        while i < end {
            let w = (i / 64) as usize;
            let bit = i % 64;
            let n = (64 - bit).min(end - i);
            let m = if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << bit };
            let missing = !self.words[w] & m;
            if missing != 0 {
                return Some(w as u64 * 64 + missing.trailing_zeros() as u64);
            }
            i += n;
        }
        None
    }
}

#[derive(Clone, Debug)]
pub struct Allocation {
    pub space: Space,
    pub owner: Owner,
    pub name: String,
    pub base: u64,
    pub size: u64,
    pub bytes: Vec<u8>,
    pub valid: BitSet,
    pub metadata_only: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct View {
    pub alloc: AllocId,
    pub offset: u64,
    pub len: u64,
}

impl View {
    pub const fn absolute(self, s: ByteSpan) -> ByteSpan {
        s.shifted(self.offset)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ValidityPolicy {
    #[default]
    Error,
    Allow,
    ZeroAndReport,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Init {
    Uninit,
    Zeroed,
    Bytes(Vec<u8>),
    BytesWithValidity(Vec<u8>, BitSet),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArenaError {
    OutOfBounds { alloc: AllocId, span: ByteSpan, size: u64 },
    Uninit { alloc: AllocId, offset: u64 },
    BadAddress { space: Space, addr: u64 },
    MetadataOnly { alloc: AllocId },
    LengthMismatch { expected: u64, got: u64 },
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ArenaError::OutOfBounds { alloc, span, size } => write!(
                f,
                "out-of-bounds access [{}, {}) to {alloc} of {size} bytes",
                span.start,
                span.end()
            ),
            ArenaError::Uninit { alloc, offset } => {
                write!(f, "read of uninitialized byte {offset} of {alloc}")
            }
            ArenaError::BadAddress { space, addr } => write!(f, "{space:?} address {addr:#x} is not mapped"),
            ArenaError::MetadataOnly { alloc } => write!(f, "{alloc} has no bytes"),
            ArenaError::LengthMismatch { expected, got } => {
                write!(f, "buffer length {got} != span total {expected}")
            }
        }
    }
}

impl std::error::Error for ArenaError {}

pub const STRIPE: u64 = 4096;

#[derive(Clone, Debug)]
struct Stripe {
    bytes: Vec<u8>,
    valid: BitSet,
    written: BitSet,
}

#[derive(Clone, Debug)]
struct Shard {
    /// Only individual elements are ever referenced, never the whole slice.
    allocs: *mut Allocation,
    len: usize,
    global_index: *const Vec<(u64, u64, AllocId)>,
    overlay: HashMap<(AllocId, u64), Stripe>,
    reads: Option<std::cell::RefCell<HashMap<(AllocId, u64), BitSet>>>,
    ro_base: *const Option<Box<ReadonlyTrack>>,
}

// SAFETY: the scheduler keeps the base arena alive and does not touch it
// while shards exist (from `make_shard` until each shard is merged or
// discarded); shards read shared allocations and write only their own
// partition's private allocations, which are disjoint across partitions.
unsafe impl Send for Shard {}

/// Shared across partitions (read through the overlay inside a shard).
#[inline]
pub const fn is_shared_space(space: Space) -> bool {
    matches!(space, Space::Global | Space::Param)
}

enum Put<'a> {
    Bytes(&'a [u8]),
    Fill(u8),
    Invalidate,
    BytesValid(&'a [u8], &'a [bool]),
}

#[derive(Clone, Debug, Default)]
pub struct Arena {
    allocs: Vec<Allocation>,
    policy: ValidityPolicy,
    next_global_va: u64,
    global_index: Vec<(u64, u64, AllocId)>,
    shard: Option<Box<Shard>>,
    ro: Option<Box<ReadonlyTrack>>,
}

/// PTX requires bytes read through the readonly proxy (`ld.global.nc`) to
/// stay unwritten for the whole kernel, so a byte in both sets (in either
/// order) is a kernel error.
#[derive(Clone, Debug, Default)]
struct ReadonlyTrack {
    read: HashMap<(AllocId, u64), BitSet>,
    written: HashMap<(AllocId, u64), BitSet>,
}

const RO_CHUNK: u64 = 4096;

fn ro_chunks(span: ByteSpan, size: u64) -> impl Iterator<Item = (u64, u64, u64)> {
    let end = span.end().min(size);
    let mut i = span.start;
    std::iter::from_fn(move || {
        (i < end).then(|| {
            let (c, lo) = (i / RO_CHUNK, i % RO_CHUNK);
            let n = (RO_CHUNK - lo).min(end - i);
            i += n;
            (c, lo, n)
        })
    })
}

impl ReadonlyTrack {
    fn first_in(set: &HashMap<(AllocId, u64), BitSet>, id: AllocId, size: u64, span: ByteSpan) -> Option<u64> {
        ro_chunks(span, size).find_map(|(c, lo, n)| set.get(&(id, c))?.first_set(lo, n).map(|x| c * RO_CHUNK + x))
    }

    fn mark(set: &mut HashMap<(AllocId, u64), BitSet>, id: AllocId, size: u64, span: ByteSpan) {
        for (c, lo, n) in ro_chunks(span, size) {
            set.entry((id, c)).or_insert_with(|| BitSet::new(RO_CHUNK.min(size - c * RO_CHUNK), false)).set_range(lo, n, true);
        }
    }

    fn conflict(a: &HashMap<(AllocId, u64), BitSet>, b: &HashMap<(AllocId, u64), BitSet>) -> Option<(AllocId, u64)> {
        let mut keys: Vec<&(AllocId, u64)> = a.keys().filter(|k| b.contains_key(k)).collect();
        keys.sort();
        for k in keys {
            let (x, y) = (&a[k], &b[k]);
            if let Some(i) = x.words.iter().zip(&y.words).position(|(p, q)| p & q != 0) {
                let w = x.words[i] & y.words[i];
                return Some((k.0, k.1 * RO_CHUNK + i as u64 * 64 + w.trailing_zeros() as u64));
            }
        }
        None
    }
}

impl Arena {
    pub fn new(policy: ValidityPolicy) -> Arena {
        Arena { allocs: Vec::new(), policy, next_global_va: addr::GLOBAL_VA_BASE, global_index: Vec::new(), shard: None, ro: None }
    }

    pub fn policy(&self) -> ValidityPolicy {
        self.policy
    }

    pub fn set_policy(&mut self, p: ValidityPolicy) {
        self.policy = p;
    }

    pub fn is_shard(&self) -> bool {
        self.shard.is_some()
    }

    #[inline]
    pub fn is_overlaid(&self, id: AllocId) -> bool {
        self.shard.is_some() && is_shared_space(self.get(id).space)
    }

    #[inline]
    pub fn direct_read(&self, id: AllocId, span: ByteSpan) -> Option<&[u8]> {
        if self.is_overlaid(id) {
            return None;
        }
        let a = self.get(id);
        if a.metadata_only || span.end() > a.size || a.valid.first_clear(span.start, span.len).is_some() {
            return None;
        }
        Some(&a.bytes[span.start as usize..span.end() as usize])
    }

    #[inline]
    pub fn direct_write(&mut self, id: AllocId, span: ByteSpan, data: &[u8]) -> bool {
        if self.is_overlaid(id) {
            return false;
        }
        let a = self.get_mut(id);
        if a.metadata_only || span.end() > a.size {
            return false;
        }
        a.bytes[span.start as usize..span.end() as usize].copy_from_slice(data);
        a.valid.set_range(span.start, span.len, true);
        true
    }

    pub fn alloc(&mut self, space: Space, owner: Owner, name: &str, size: u64, init: Init) -> AllocId {
        self.alloc_inner(space, owner, name, size, init, space == Space::Reg)
    }

    /// Per-lane arrays lowering did not scalarize: `Space::Reg` but
    /// byte-backed, so uninitialized reads report `space: register`.
    pub fn alloc_register_buffer(&mut self, owner: Owner, name: &str, size: u64, init: Init) -> AllocId {
        self.alloc_inner(Space::Reg, owner, name, size, init, false)
    }

    fn alloc_inner(&mut self, space: Space, owner: Owner, name: &str, size: u64, init: Init, metadata_only: bool) -> AllocId {
        assert!(self.shard.is_none(), "allocations cannot be created inside a shard");
        let id = AllocId(self.allocs.len() as u32);
        let (bytes, valid) = if metadata_only {
            (Vec::new(), BitSet::new(0, false))
        } else {
            match init {
                Init::Uninit => (vec![0u8; size as usize], BitSet::new(size, false)),
                Init::Zeroed => (vec![0u8; size as usize], BitSet::new(size, true)),
                Init::Bytes(b) => {
                    assert_eq!(b.len() as u64, size, "Init::Bytes length must equal size");
                    (b, BitSet::new(size, true))
                }
                Init::BytesWithValidity(b, v) => {
                    assert_eq!(b.len() as u64, size);
                    assert_eq!(v.len(), size);
                    (b, v)
                }
            }
        };
        let base = if space == Space::Global {
            let base = align_up(self.next_global_va, addr::GLOBAL_ALIGN);
            self.next_global_va = base + size.max(1) + addr::GLOBAL_GUARD;
            // Sorted by base: host-address aliases (`alias_host_range`) may
            // lie above it.
            let i = self.global_index.partition_point(|(b, _, _)| *b < base);
            self.global_index.insert(i, (base, base + size, id));
            base
        } else {
            0
        };
        self.allocs.push(Allocation {
            space,
            owner,
            name: name.to_string(),
            base,
            size,
            bytes,
            valid,
            metadata_only,
        });
        id
    }

    /// Inside a shard, a shared allocation's bytes are the base's, without
    /// this shard's writes: use [`Arena::read_raw`].
    #[inline]
    pub fn get(&self, id: AllocId) -> &Allocation {
        match &self.shard {
            None => &self.allocs[id.0 as usize],
            Some(sh) => {
                assert!((id.0 as usize) < sh.len, "allocation out of range");
                // SAFETY: see `Shard`; one element, in bounds.
                unsafe { &*sh.allocs.add(id.0 as usize) }
            }
        }
    }

    pub fn get_mut(&mut self, id: AllocId) -> &mut Allocation {
        match &mut self.shard {
            None => &mut self.allocs[id.0 as usize],
            Some(sh) => {
                assert!((id.0 as usize) < sh.len, "allocation out of range");
                // SAFETY: see `Shard`; private allocations belong to this
                // shard's partition only.
                let a = unsafe { &mut *sh.allocs.add(id.0 as usize) };
                assert!(!is_shared_space(a.space), "shared allocations are read-only inside a shard");
                a
            }
        }
    }

    pub fn len(&self) -> usize {
        match &self.shard {
            None => self.allocs.len(),
            Some(sh) => sh.len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn iter(&self) -> impl Iterator<Item = (AllocId, &Allocation)> {
        (0..self.len()).map(move |i| (AllocId(i as u32), self.get(AllocId(i as u32))))
    }

    pub fn view(&self, id: AllocId) -> View {
        View { alloc: id, offset: 0, len: self.get(id).size }
    }

    pub fn check_oob(&self, view: View, spans: &[ByteSpan]) -> Result<(), ArenaError> {
        let size = self.get(view.alloc).size;
        let view_end = view.offset.checked_add(view.len);
        if view_end.is_none_or(|e| e > size) {
            return Err(ArenaError::OutOfBounds {
                alloc: view.alloc,
                span: ByteSpan::new(view.offset, view.len),
                size,
            });
        }
        for s in spans {
            if s.start.checked_add(s.len).is_none_or(|e| e > view.len) {
                return Err(ArenaError::OutOfBounds { alloc: view.alloc, span: view.absolute(*s), size });
            }
        }
        Ok(())
    }

    fn total(spans: &[ByteSpan]) -> u64 {
        spans.iter().map(|s| s.len).sum()
    }

    fn pieces(&self, id: AllocId, abs: ByteSpan, mut f: impl FnMut(&[u8], &BitSet, u64, u64, u64)) {
        // f(bytes, valid, index_of_first_byte_in_bytes/valid, alloc_offset, len)
        if let Some(sh) = self.shard.as_ref().filter(|_| self.is_overlaid(id)) {
            let base = self.get(id);
            let mut reads = sh.reads.as_ref().map(|r| r.borrow_mut());
            let mut i = abs.start;
            while i < abs.end() {
                let stripe = i / STRIPE;
                let lo = i % STRIPE;
                let n = (STRIPE - lo).min(abs.end() - i);
                if let Some(r) = reads.as_mut() {
                    // Only bytes this shard has not written itself are reads
                    // of the round-start value (a shard reading its own write
                    // does not order it before another writer).
                    let len = STRIPE.min(base.size - stripe * STRIPE);
                    let bits = r.entry((id, stripe)).or_insert_with(|| BitSet::new(len, false));
                    match sh.overlay.get(&(id, stripe)) {
                        Some(st) => {
                            let mut k = lo;
                            while k < lo + n {
                                match st.written.first_clear(k, lo + n - k) {
                                    None => break,
                                    Some(x) => {
                                        let end = st.written.first_set(x, lo + n - x).unwrap_or(lo + n);
                                        bits.set_range(x, end - x, true);
                                        k = end;
                                    }
                                }
                            }
                        }
                        None => bits.set_range(lo, n, true),
                    }
                }
                match sh.overlay.get(&(id, stripe)) {
                    Some(st) => f(&st.bytes, &st.valid, lo, i, n),
                    None => f(&base.bytes, &base.valid, i, i, n),
                }
                i += n;
            }
        } else {
            let a = self.get(id);
            f(&a.bytes, &a.valid, abs.start, abs.start, abs.len);
        }
    }

    /// Allocation-relative result.
    pub fn first_valid(&self, view: View, span: ByteSpan) -> Option<u64> {
        let a = self.get(view.alloc);
        if a.metadata_only {
            return Some(view.absolute(span).start);
        }
        let abs = view.absolute(span);
        if abs.end() > a.size {
            return None;
        }
        let mut out = None;
        self.pieces(view.alloc, abs, |_, valid, at, off, n| {
            if out.is_none() {
                if let Some(x) = valid.first_set(at, n) {
                    out = Some(off + (x - at));
                }
            }
        });
        out
    }

    fn first_clear(&self, id: AllocId, abs: ByteSpan) -> Option<u64> {
        let mut out = None;
        self.pieces(id, abs, |_, valid, at, off, n| {
            if out.is_none() {
                if let Some(x) = valid.first_clear(at, n) {
                    out = Some(off + (x - at));
                }
            }
        });
        out
    }

    fn put(&mut self, id: AllocId, abs: ByteSpan, what: Put<'_>) {
        let overlaid = self.is_overlaid(id);
        let apply = |bytes: &mut [u8], valid: &mut BitSet, at: u64, pos: usize, n: u64, what: &Put<'_>| {
            let r = at as usize..(at + n) as usize;
            match what {
                Put::Bytes(src) => {
                    bytes[r].copy_from_slice(&src[pos..pos + n as usize]);
                    valid.set_range(at, n, true);
                }
                Put::Fill(b) => {
                    bytes[r].fill(*b);
                    valid.set_range(at, n, true);
                }
                Put::Invalidate => valid.set_range(at, n, false),
                Put::BytesValid(src, v) => {
                    bytes[r].copy_from_slice(&src[pos..pos + n as usize]);
                    for k in 0..n {
                        valid.set_range(at + k, 1, v[pos + k as usize]);
                    }
                }
            }
        };
        if !overlaid {
            let a = self.get_mut(id);
            apply(&mut a.bytes, &mut a.valid, abs.start, 0, abs.len, &what);
            return;
        }
        let sh = self.shard.as_mut().expect("overlaid implies shard");
        // SAFETY: see `Shard`; a shared allocation, read-only.
        let base = unsafe { &*sh.allocs.add(id.0 as usize) };
        let mut i = abs.start;
        while i < abs.end() {
            let stripe = i / STRIPE;
            let lo = i % STRIPE;
            let n = (STRIPE - lo).min(abs.end() - i);
            let st = sh.overlay.entry((id, stripe)).or_insert_with(|| {
                let s0 = stripe * STRIPE;
                let len = STRIPE.min(base.size - s0);
                let valid = base.valid.slice(s0, len);
                Stripe {
                    bytes: base.bytes[s0 as usize..(s0 + len) as usize].to_vec(),
                    valid,
                    written: BitSet::new(len, false),
                }
            });
            apply(&mut st.bytes, &mut st.valid, lo, (i - abs.start) as usize, n, &what);
            st.written.set_range(lo, n, true);
            i += n;
        }
    }

    pub fn read(&self, view: View, spans: &[ByteSpan], dst: &mut [u8]) -> Result<(), ArenaError> {
        self.check_oob(view, spans)?;
        let total = Self::total(spans);
        if total != dst.len() as u64 {
            return Err(ArenaError::LengthMismatch { expected: total, got: dst.len() as u64 });
        }
        if self.get(view.alloc).metadata_only {
            return Err(ArenaError::MetadataOnly { alloc: view.alloc });
        }
        let mut pos = 0usize;
        for s in spans {
            let abs = view.absolute(*s);
            if self.policy == ValidityPolicy::Error {
                if let Some(off) = self.first_clear(view.alloc, abs) {
                    return Err(ArenaError::Uninit { alloc: view.alloc, offset: off });
                }
            }
            let zero = self.policy == ValidityPolicy::ZeroAndReport;
            self.pieces(view.alloc, abs, |bytes, valid, at, off, n| {
                let d = pos + (off - abs.start) as usize;
                dst[d..d + n as usize].copy_from_slice(&bytes[at as usize..(at + n) as usize]);
                if zero {
                    let mut i = at;
                    while let Some(x) = valid.first_clear(i, at + n - i) {
                        dst[d + (x - at) as usize] = 0;
                        i = x + 1;
                    }
                }
            });
            pos += s.len as usize;
        }
        Ok(())
    }

    pub fn read_raw(&self, id: AllocId, span: ByteSpan) -> Vec<u8> {
        let mut out = vec![0u8; span.len as usize];
        self.read_raw_into(id, span, &mut out);
        out
    }

    pub fn read_raw_into(&self, id: AllocId, span: ByteSpan, out: &mut [u8]) {
        let size = self.get(id).size;
        let end = span.end().min(size);
        if span.start < end && !self.get(id).metadata_only {
            let abs = ByteSpan::new(span.start, end - span.start);
            self.pieces(id, abs, |bytes, _, at, off, n| {
                let d = (off - span.start) as usize;
                out[d..d + n as usize].copy_from_slice(&bytes[at as usize..(at + n) as usize]);
            });
        }
    }

    /// Allocation-relative result.
    pub fn first_invalid(&self, view: View, span: ByteSpan) -> Option<u64> {
        let a = self.get(view.alloc);
        if a.metadata_only {
            return None;
        }
        let abs = view.absolute(span);
        if abs.end() > a.size {
            return None;
        }
        self.first_clear(view.alloc, abs)
    }

    pub fn copy_with_validity(&mut self, src: (AllocId, ByteSpan), dst: (AllocId, u64)) -> Result<(), ArenaError> {
        let (sid, sspan) = src;
        let (did, doff) = dst;
        self.check_oob(self.view(sid), &[sspan])?;
        self.check_oob(self.view(did), &[ByteSpan::new(doff, sspan.len)])?;
        if self.get(sid).metadata_only {
            return Err(ArenaError::MetadataOnly { alloc: sid });
        }
        if self.get(did).metadata_only {
            return Err(ArenaError::MetadataOnly { alloc: did });
        }
        let n = sspan.len as usize;
        let mut bytes = vec![0u8; n];
        if self.first_clear(sid, sspan).is_none() {
            self.pieces(sid, sspan, |b, _, at, off, len| {
                let d = (off - sspan.start) as usize;
                bytes[d..d + len as usize].copy_from_slice(&b[at as usize..(at + len) as usize]);
            });
            self.put(did, ByteSpan::new(doff, sspan.len), Put::Bytes(&bytes));
            return Ok(());
        }
        let mut valid = vec![false; n];
        self.pieces(sid, sspan, |b, v, at, off, len| {
            let d = (off - sspan.start) as usize;
            bytes[d..d + len as usize].copy_from_slice(&b[at as usize..(at + len) as usize]);
            for k in 0..len {
                valid[d + k as usize] = v.get(at + k);
            }
        });
        self.put(did, ByteSpan::new(doff, sspan.len), Put::BytesValid(&bytes, &valid));
        Ok(())
    }

    pub fn reset(&mut self, id: AllocId) {
        let a = self.get_mut(id);
        a.bytes.fill(0);
        let n = a.size;
        a.valid.set_range(0, n, false);
    }

    pub fn write(&mut self, view: View, spans: &[ByteSpan], src: &[u8]) -> Result<(), ArenaError> {
        self.check_oob(view, spans)?;
        let total = Self::total(spans);
        if total != src.len() as u64 {
            return Err(ArenaError::LengthMismatch { expected: total, got: src.len() as u64 });
        }
        if self.get(view.alloc).metadata_only {
            return Err(ArenaError::MetadataOnly { alloc: view.alloc });
        }
        let mut pos = 0usize;
        for s in spans {
            let n = s.len as usize;
            self.put(view.alloc, view.absolute(*s), Put::Bytes(&src[pos..pos + n]));
            pos += n;
        }
        Ok(())
    }

    pub fn fill(&mut self, view: View, spans: &[ByteSpan], byte: u8) -> Result<(), ArenaError> {
        self.check_oob(view, spans)?;
        if self.get(view.alloc).metadata_only {
            return Err(ArenaError::MetadataOnly { alloc: view.alloc });
        }
        for s in spans {
            self.put(view.alloc, view.absolute(*s), Put::Fill(byte));
        }
        Ok(())
    }

    pub fn invalidate(&mut self, view: View, spans: &[ByteSpan]) -> Result<(), ArenaError> {
        self.check_oob(view, spans)?;
        if self.get(view.alloc).metadata_only {
            return Err(ArenaError::MetadataOnly { alloc: view.alloc });
        }
        for s in spans {
            self.put(view.alloc, view.absolute(*s), Put::Invalidate);
        }
        Ok(())
    }

    pub fn is_valid(&self, view: View, spans: &[ByteSpan]) -> Result<bool, ArenaError> {
        self.check_oob(view, spans)?;
        if self.get(view.alloc).metadata_only {
            return Ok(true);
        }
        Ok(spans.iter().all(|s| self.first_clear(view.alloc, view.absolute(*s)).is_none()))
    }

    /// So a host pointer the host stored in memory (a pointer table)
    /// dereferences to the allocation its array was bound as.
    pub fn alias_host_range(&mut self, id: AllocId, host: u64) {
        assert!(self.shard.is_none(), "host aliases are set on the base arena");
        let size = self.allocs[id.0 as usize].size;
        let Some(end) = host.checked_add(size) else { return };
        if size == 0 {
            return;
        }
        let i = self.global_index.partition_point(|(b, _, _)| *b < host);
        let after_previous = i == 0 || self.global_index[i - 1].1 <= host;
        let before_next = self.global_index.get(i).is_none_or(|(b, _, _)| end <= *b);
        if after_previous && before_next {
            self.global_index.insert(i, (host, end, id));
        }
    }

    pub fn resolve_global(&self, va: u64, len: u64) -> Result<(AllocId, u64), ArenaError> {
        let index = match &self.shard {
            None => &self.global_index,
            // SAFETY: see `Shard`.
            Some(sh) => unsafe { &*sh.global_index },
        };
        let i = index.partition_point(|(base, _, _)| *base <= va);
        if i == 0 {
            return Err(ArenaError::BadAddress { space: Space::Global, addr: va });
        }
        let (base, end, id) = index[i - 1];
        if va.checked_add(len).is_none_or(|e| e > end) {
            if va < end {
                return Err(ArenaError::OutOfBounds {
                    alloc: id,
                    span: ByteSpan::new(va - base, len),
                    size: end - base,
                });
            }
            return Err(ArenaError::BadAddress { space: Space::Global, addr: va });
        }
        Ok((id, va - base))
    }

    pub fn global_neighbor(&self, va: u64) -> Option<(AllocId, u64, u64)> {
        let index = match &self.shard {
            None => &self.global_index,
            // SAFETY: see `Shard`.
            Some(sh) => unsafe { &*sh.global_index },
        };
        let i = index.partition_point(|(base, _, _)| *base <= va);
        let (base, end, id) = *index.get(i.checked_sub(1)?)?;
        (va < end.saturating_add(addr::GLOBAL_GUARD)).then_some((id, base, end))
    }

    /// While any shard is alive this arena must not be used, modified or
    /// dropped, and different shards must own disjoint private allocations
    /// (the scheduler's round structure guarantees both).
    pub fn make_shard(&mut self, private: &[AllocId]) -> Arena {
        assert!(self.shard.is_none(), "nested shards are not supported");
        debug_assert!(private.iter().all(|id| !is_shared_space(self.allocs[id.0 as usize].space)));
        Arena {
            allocs: Vec::new(),
            policy: self.policy,
            next_global_va: 0,
            global_index: Vec::new(),
            shard: Some(Box::new(Shard {
                allocs: self.allocs.as_mut_ptr(),
                len: self.allocs.len(),
                global_index: &self.global_index as *const _,
                overlay: HashMap::new(),
                reads: None,
                ro_base: &self.ro as *const _,
            })),
            ro: self.ro.as_ref().map(|_| Box::default()),
        }
    }

    pub fn set_readonly_tracking(&mut self, on: bool) {
        assert!(self.shard.is_none(), "readonly tracking is set on the base arena");
        self.ro = on.then(Box::default);
    }

    pub fn readonly_tracking(&self) -> bool {
        self.ro.is_some()
    }

    fn ro_base(&self) -> Option<&ReadonlyTrack> {
        match &self.shard {
            // SAFETY: the base arena is not modified while shards exist.
            Some(sh) => unsafe { (*sh.ro_base).as_deref() },
            None => None,
        }
    }

    pub fn note_readonly_read(&mut self, id: AllocId, span: ByteSpan) -> Result<(), u64> {
        if self.ro.is_none() || self.get(id).space != Space::Global {
            return Ok(());
        }
        let size = self.get(id).size;
        if let Some(b) = self.ro_base().and_then(|t| ReadonlyTrack::first_in(&t.written, id, size, span)) {
            return Err(b);
        }
        let t = self.ro.as_mut().expect("tracking");
        if let Some(b) = ReadonlyTrack::first_in(&t.written, id, size, span) {
            return Err(b);
        }
        ReadonlyTrack::mark(&mut t.read, id, size, span);
        Ok(())
    }

    pub fn note_global_write(&mut self, id: AllocId, span: ByteSpan) -> Result<(), u64> {
        if self.ro.is_none() || self.get(id).space != Space::Global {
            return Ok(());
        }
        let size = self.get(id).size;
        if let Some(b) = self.ro_base().and_then(|t| ReadonlyTrack::first_in(&t.read, id, size, span)) {
            return Err(b);
        }
        let t = self.ro.as_mut().expect("tracking");
        if let Some(b) = ReadonlyTrack::first_in(&t.read, id, size, span) {
            return Err(b);
        }
        ReadonlyTrack::mark(&mut t.written, id, size, span);
        Ok(())
    }

    /// Must be checked before the shard is merged.
    pub fn readonly_merge_conflict(&self, shard: &Arena) -> Option<(AllocId, u64)> {
        let (Some(base), Some(d)) = (self.ro.as_deref(), shard.ro.as_deref()) else { return None };
        ReadonlyTrack::conflict(&d.read, &base.written).or_else(|| ReadonlyTrack::conflict(&d.written, &base.read))
    }

    pub fn track_shard_reads(&mut self) {
        if let Some(sh) = self.shard.as_mut() {
            sh.reads.get_or_insert_with(Default::default);
        }
    }

    /// A shard that read bytes another shard wrote in the same round saw the
    /// round-start value, so it replays first; two shards writing the same
    /// bytes keep merge (index) order, so the last writer in the replay is
    /// the merged value. A cycle (e.g. each read what the other wrote) is an
    /// outcome no sequential stream represents. Shards must track reads
    /// ([`Arena::track_shard_reads`]).
    pub fn shard_replay_order(shards: &[Arena]) -> Result<Vec<usize>, (usize, usize)> {
        let n = shards.len();
        let mut by_stripe: HashMap<(AllocId, u64), Vec<usize>> = HashMap::new();
        for (k, a) in shards.iter().enumerate() {
            let Some(sh) = a.shard.as_ref() else { continue };
            for key in sh.overlay.keys() {
                by_stripe.entry(*key).or_default().push(k);
            }
            if let Some(r) = sh.reads.as_ref() {
                for key in r.borrow().keys() {
                    by_stripe.entry(*key).or_default().push(k);
                }
            }
        }
        let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut indeg = vec![0usize; n];
        let mut keys: Vec<_> = by_stripe.into_iter().filter(|(_, v)| v.len() > 1).collect();
        keys.sort_by_key(|(k, _)| *k);
        for (key, mut ks) in keys {
            ks.sort();
            ks.dedup();
            // An edge a -> b needs b to write the stripe; a stripe many
            // shards read and few write is O(readers x writers), not O(k^2).
            let writers: Vec<usize> = ks.iter().copied().filter(|&k| shards[k].shard.as_ref().is_some_and(|s| s.overlay.contains_key(&key))).collect();
            for &b in &writers {
                let wb = &shards[b].shard.as_ref().expect("shard").overlay[&key].written;
                for &a in &ks {
                    if a == b {
                        continue;
                    }
                    let sa = shards[a].shard.as_ref().expect("shard");
                    let wa = sa.overlay.get(&key).map(|s| &s.written);
                    let read_before_write = sa.reads.as_ref().is_some_and(|r| r.borrow().get(&key).is_some_and(|ra| ra.intersects(wb)));
                    let write_order = a < b && wa.is_some_and(|x| x.intersects(wb));
                    if (read_before_write || write_order) && !succ[a].contains(&b) {
                        succ[a].push(b);
                        indeg[b] += 1;
                    }
                }
            }
        }
        let mut ready: std::collections::BinaryHeap<std::cmp::Reverse<usize>> =
            (0..n).filter(|&k| indeg[k] == 0).map(std::cmp::Reverse).collect();
        let mut order = Vec::with_capacity(n);
        while let Some(std::cmp::Reverse(k)) = ready.pop() {
            order.push(k);
            for &b in &succ[k] {
                indeg[b] -= 1;
                if indeg[b] == 0 {
                    ready.push(std::cmp::Reverse(b));
                }
            }
        }
        if order.len() == n {
            return Ok(order);
        }
        let a = (0..n).find(|&k| indeg[k] > 0).expect("cycle");
        let b = succ[a].iter().copied().find(|&b| indeg[b] > 0).unwrap_or(a);
        Err((a, b))
    }

    /// The shard's private writes were made in place and stay.
    pub fn discard_shard(&mut self, shard: Arena) {
        let _ = shard.shard.expect("not a shard");
    }

    pub fn merge_shard(&mut self, shard: Arena) {
        let writes = self.take_shard_writes(shard);
        self.merge_stripes(vec![writes], |n, f| (0..n).for_each(f));
    }

    pub fn take_shard_writes(&mut self, mut shard: Arena) -> ShardWrites {
        if let (Some(base), Some(d)) = (self.ro.as_mut(), shard.ro.take()) {
            for (dst, src) in [(&mut base.read, d.read), (&mut base.written, d.written)] {
                for (id, bits) in src {
                    match dst.get_mut(&id) {
                        Some(b) => b.words.iter_mut().zip(&bits.words).for_each(|(x, y)| *x |= *y),
                        None => {
                            dst.insert(id, bits);
                        }
                    }
                }
            }
        }
        let sh = *shard.shard.expect("not a shard");
        ShardWrites(sh.overlay.into_iter().collect())
    }

    /// `shards` in merge order: a later shard's byte wins. Stripes are
    /// disjoint bytes and validity words (a stripe is a multiple of 64
    /// bytes), so `par(n, f)` may run `f(0..n)` on several threads.
    pub fn merge_stripes(&mut self, shards: Vec<ShardWrites>, par: impl FnOnce(usize, &(dyn Fn(usize) + Sync))) {
        const _: () = assert!(STRIPE % 64 == 0);
        let mut all: Vec<((AllocId, u64), Stripe)> = shards.into_iter().flat_map(|w| w.0).collect();
        if all.is_empty() {
            return;
        }
        // Stable: one stripe's writes stay in shard order.
        all.sort_by_key(|(k, _)| *k);
        let mut groups: Vec<std::ops::Range<usize>> = Vec::new();
        for (i, (key, _)) in all.iter().enumerate() {
            match groups.last_mut() {
                Some(g) if all[g.start].0 == *key => g.end = i + 1,
                _ => groups.push(i..i + 1),
            }
        }
        // Each group's stripe: its bytes and validity words, disjoint from
        // every other group's.
        struct Target(*mut u8, *mut u64, usize);
        // SAFETY: see above; each target is used by one group only.
        unsafe impl Sync for Target {}
        let targets: Vec<Target> = groups
            .iter()
            .map(|g| {
                let ((id, stripe), _) = &all[g.start];
                let a = &mut self.allocs[id.0 as usize];
                let s0 = (stripe * STRIPE) as usize;
                let len = STRIPE.min(a.size - stripe * STRIPE) as usize;
                Target(a.bytes[s0..s0 + len].as_mut_ptr(), a.valid.words[s0 / 64..].as_mut_ptr(), len)
            })
            .collect();
        let (all, groups, targets) = (&all, &groups, &targets);
        let apply = |g: usize| {
            let Target(bytes, valid, len) = targets[g];
            // SAFETY: see `Target`.
            let (bytes, valid) = unsafe { (std::slice::from_raw_parts_mut(bytes, len), std::slice::from_raw_parts_mut(valid, len.div_ceil(64))) };
            for (_, st) in &all[groups[g].clone()] {
                apply_stripe(bytes, valid, st);
            }
        };
        par(groups.len(), &apply);
    }
}

fn copy_bits_into(words: &mut [u64], at: u64, src: &BitSet, from: u64, len: u64) {
    let mut k = 0;
    while k < len {
        let i = at + k;
        let n = (64 - i % 64).min(len - k);
        let v = src.bits_at(from + k, n);
        let w = (i / 64) as usize;
        let m = if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << (i % 64) };
        words[w] = (words[w] & !m) | ((v << (i % 64)) & m);
        k += n;
    }
}

pub struct ShardWrites(Vec<((AllocId, u64), Stripe)>);

fn apply_stripe(bytes: &mut [u8], valid: &mut [u64], st: &Stripe) {
    let len = st.written.len();
    let mut k = 0;
    while k < len {
        let Some(x) = st.written.first_set(k, len - k) else { break };
        let end = st.written.first_clear(x, len - x).unwrap_or(len);
        bytes[x as usize..end as usize].copy_from_slice(&st.bytes[x as usize..end as usize]);
        copy_bits_into(valid, x, &st.valid, x, end - x);
        k = end;
    }
}

fn align_up(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

/// Shared addresses: one encoding for `.shared::cta` and `.shared::cluster`,
/// as on hardware. `cvta.to.shared` of the executing CTA's window yields its
/// own rank tag, so `mapa(p, own_rank) == p` and the CUTLASS pair-leader
/// idiom `p & 0xFEFF_FFFF` names the even CTA of the pair. Tensor memory
/// addresses are PTX taddrs.
pub mod addr {
    pub const GLOBAL_VA_BASE: u64 = 0x0000_1000_0000_0000;
    pub const GLOBAL_ALIGN: u64 = 1 << 12;
    pub const GLOBAL_GUARD: u64 = 1 << 16;
    /// The hardware window base (device-validated generic `mapa`/`cvta`
    /// bits).
    pub const GENERIC_SHARED_BASE: u64 = 0x0000_fffe_0000_0000;
    pub const GENERIC_LOCAL_BASE: u64 = 0x0000_7e00_0000_0000;
    pub const GENERIC_PARAM_BASE: u64 = 0x0000_7d00_0000_0000;
    pub const APERTURE: u64 = 1 << 32;
    pub const SHARED_OFFSET_BITS: u32 = 24;
    pub const SHARED_WINDOW_MAX: u32 = 1 << SHARED_OFFSET_BITS;
    pub const TMEM_LANES: u32 = 128;
    /// The largest Tensor Memory of any target (576 columns on sm_107f, PTX
    /// Table 58). A target's capacity is its allocator's (`sync::tcgen`).
    pub const TMEM_COLS: u32 = 576;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Generic {
        Global(u64),
        Shared(u32),
        Local(u32),
        Param(u32),
        Unmapped(u64),
    }

    pub fn classify_generic(va: u64) -> Generic {
        if (GENERIC_SHARED_BASE..GENERIC_SHARED_BASE + APERTURE).contains(&va) {
            Generic::Shared((va - GENERIC_SHARED_BASE) as u32)
        } else if (GENERIC_LOCAL_BASE..GENERIC_LOCAL_BASE + APERTURE).contains(&va) {
            Generic::Local((va - GENERIC_LOCAL_BASE) as u32)
        } else if (GENERIC_PARAM_BASE..GENERIC_PARAM_BASE + APERTURE).contains(&va) {
            Generic::Param((va - GENERIC_PARAM_BASE) as u32)
        } else if (GLOBAL_VA_BASE..GENERIC_LOCAL_BASE).contains(&va) {
            Generic::Global(va)
        } else {
            Generic::Unmapped(va)
        }
    }

    pub const fn generic_from_shared(shared: u32) -> u64 {
        GENERIC_SHARED_BASE + shared as u64
    }

    pub const fn generic_from_local(offset: u32) -> u64 {
        GENERIC_LOCAL_BASE + offset as u64
    }

    pub const fn shared_addr(rank: u32, offset: u32) -> Option<u32> {
        if offset >= SHARED_WINDOW_MAX || rank > 0xff {
            None
        } else {
            Some((rank << SHARED_OFFSET_BITS) | offset)
        }
    }

    pub const fn decode_shared(a: u32) -> (u32, u32) {
        (a >> SHARED_OFFSET_BITS, a & (SHARED_WINDOW_MAX - 1))
    }

    pub const fn tmem_addr(lane: u32, col: u32) -> u32 {
        (lane << 16) | (col & 0xffff)
    }

    pub const fn tmem_decode(taddr: u32) -> (u32, u32) {
        (taddr >> 16, taddr & 0xffff)
    }

    pub const fn tmem_byte_offset(lane: u32, col: u32) -> u64 {
        (lane as u64 * TMEM_COLS as u64 + col as u64) * 4
    }

    pub const TMEM_BYTES: u64 = TMEM_LANES as u64 * TMEM_COLS as u64 * 4;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reading_own_writes_is_not_a_round_start_read() {
        let mut a = Arena::new(ValidityPolicy::Error);
        let id = a.alloc(Space::Global, Owner::Launch, "x", 64, Init::Zeroed);
        let mut s0 = a.make_shard(&[]);
        let mut s1 = a.make_shard(&[]);
        for s in [&mut s0, &mut s1] {
            s.track_shard_reads();
        }
        let v = s0.view(id);
        s0.write(v, &[ByteSpan::new(0, 4)], &[1, 1, 1, 1]).unwrap();
        s1.write(v, &[ByteSpan::new(0, 4)], &[2, 2, 2, 2]).unwrap();
        let mut b = [0u8; 4];
        s1.read(v, &[ByteSpan::new(0, 4)], &mut b).unwrap();
        assert_eq!(b, [2; 4]);
        assert_eq!(Arena::shard_replay_order(&[s0.clone(), s1.clone()]), Ok(vec![0, 1]));
        let mut s2 = a.make_shard(&[]);
        s2.track_shard_reads();
        s2.read(v, &[ByteSpan::new(0, 4)], &mut b).unwrap();
        assert_eq!(Arena::shard_replay_order(&[s0, s2]), Ok(vec![1, 0]));
    }

    #[test]
    fn bitset_copy_bits_matches_bitwise() {
        let mut src = BitSet::new(300, false);
        let mut x: u64 = 0x9e3779b97f4a7c15;
        for i in 0..300 {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            src.set_range(i, 1, x & 1 == 1);
        }
        for &(at, from, len) in &[(0, 0, 300), (5, 3, 200), (64, 0, 128), (70, 129, 150), (0, 63, 2), (127, 1, 64)] {
            let mut dst = BitSet::new(300, true);
            dst.copy_bits(at, &src, from, len);
            for k in 0..300 {
                let want = if k >= at && k < at + len { src.get(from + k - at) } else { true };
                assert_eq!(dst.get(k), want, "at={at} from={from} len={len} k={k}");
            }
        }
        let s = src.slice(37, 100);
        assert_eq!(s.len(), 100);
        assert!((0..100).all(|k| s.get(k) == src.get(37 + k)));
    }

    #[test]
    fn read_write_validity() {
        let mut a = Arena::new(ValidityPolicy::Error);
        let id = a.alloc(Space::Shared, Owner::Cta(0), "smem", 256, Init::Uninit);
        let v = a.view(id);
        let mut buf = [0u8; 4];
        assert!(matches!(a.read(v, &[ByteSpan::new(0, 4)], &mut buf), Err(ArenaError::Uninit { .. })));
        a.write(v, &[ByteSpan::new(0, 2), ByteSpan::new(8, 2)], &[1, 2, 3, 4]).unwrap();
        a.read(v, &[ByteSpan::new(8, 2), ByteSpan::new(0, 2)], &mut buf).unwrap();
        assert_eq!(buf, [3, 4, 1, 2]);
        assert!(matches!(a.check_oob(v, &[ByteSpan::new(250, 8)]), Err(ArenaError::OutOfBounds { .. })));
        a.invalidate(v, &[ByteSpan::new(0, 1)]).unwrap();
        assert!(!a.is_valid(v, &[ByteSpan::new(0, 2)]).unwrap());
        a.set_policy(ValidityPolicy::Allow);
        a.read(v, &[ByteSpan::new(0, 4)], &mut buf).unwrap();
    }

    #[test]
    fn shards_overlay_and_merge_in_order() {
        let mut a = Arena::new(ValidityPolicy::Error);
        let g = a.alloc(Space::Global, Owner::Launch, "g", 3 * STRIPE, Init::Zeroed);
        let s0 = a.alloc(Space::Shared, Owner::Cta(0), "s0", 64, Init::Uninit);
        let s1 = a.alloc(Space::Shared, Owner::Cta(1), "s1", 64, Init::Uninit);
        let vg = a.view(g);
        let mut sh0 = a.make_shard(&[s0]);
        let mut sh1 = a.make_shard(&[s1]);
        sh0.write(vg, &[ByteSpan::new(STRIPE - 2, 4)], &[1, 2, 3, 4]).unwrap();
        sh1.write(vg, &[ByteSpan::new(STRIPE, 2)], &[9, 9]).unwrap();
        let mut b = [0u8; 4];
        sh0.read(vg, &[ByteSpan::new(STRIPE - 2, 4)], &mut b).unwrap();
        assert_eq!(b, [1, 2, 3, 4]);
        sh1.read(vg, &[ByteSpan::new(STRIPE - 2, 4)], &mut b).unwrap();
        assert_eq!(b, [0, 0, 9, 9]);
        sh0.write(sh0.view(s0), &[ByteSpan::new(0, 1)], &[7]).unwrap();
        assert!(sh1.read(sh1.view(s1), &[ByteSpan::new(0, 1)], &mut b[..1]).is_err());
        a.merge_shard(sh0);
        a.merge_shard(sh1);
        a.read(vg, &[ByteSpan::new(STRIPE - 2, 4)], &mut b).unwrap();
        assert_eq!(b, [1, 2, 9, 9]);
        a.read(a.view(s0), &[ByteSpan::new(0, 1)], &mut b[..1]).unwrap();
        assert_eq!(b[0], 7);
    }

    #[test]
    fn global_resolution() {
        let mut a = Arena::new(ValidityPolicy::Error);
        let x = a.alloc(Space::Global, Owner::Launch, "x", 100, Init::Zeroed);
        let y = a.alloc(Space::Global, Owner::Launch, "y", 100, Init::Zeroed);
        let bx = a.get(x).base;
        let by = a.get(y).base;
        assert_eq!(a.resolve_global(bx + 10, 4).unwrap(), (x, 10));
        assert_eq!(a.resolve_global(by, 100).unwrap(), (y, 0));
        assert!(a.resolve_global(bx + 98, 4).is_err());
        assert!(a.resolve_global(bx + 200, 4).is_err());
        assert!(a.resolve_global(0, 4).is_err());
    }

    #[test]
    fn coalesce_spans() {
        let mut s = vec![ByteSpan::new(8, 4), ByteSpan::new(0, 4), ByteSpan::new(4, 2), ByteSpan::new(20, 0)];
        ByteSpan::coalesce(&mut s);
        assert_eq!(s, vec![ByteSpan::new(0, 6), ByteSpan::new(8, 4)]);
    }

    #[test]
    fn shared_addr_roundtrip() {
        let a = addr::shared_addr(3, 0x1230).unwrap();
        assert_eq!(a, 3 << 24 | 0x1230);
        assert_eq!(addr::decode_shared(a), (3, 0x1230));
        assert_eq!(addr::decode_shared(addr::shared_addr(1, 64).unwrap() & 0xFEFF_FFFF), (0, 64));
        assert_eq!(addr::shared_addr(0, 1 << 24), None);
        assert!(matches!(addr::classify_generic(addr::generic_from_shared(a)), addr::Generic::Shared(x) if x == a));
    }

    #[test]
    fn bitset_ranges() {
        let mut b = BitSet::new(200, false);
        b.set_range(3, 130, true);
        assert_eq!(b.first_clear(3, 130), None);
        assert_eq!(b.first_clear(0, 10), Some(0));
        assert_eq!(b.first_clear(100, 50), Some(133));
    }
}
