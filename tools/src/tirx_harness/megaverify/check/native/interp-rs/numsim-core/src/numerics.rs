//! Values for the numerical check of Tasks that declare a reference (`mk.task(ref=...)`).
//!
//! A take's bytes are read when the take completes. A give's bytes are read
//! when its holding has ended for certain: at the first later take of any of
//! its bytes, when their allocation ends, or at the end of the launch. In a
//! program the separation check accepts, nobody writes given bytes before
//! they are taken again, so that read sees what the give released, whatever
//! completes it (a thread, a copy, a commit).

use crate::arena::{AllocId, Arena, ByteSpan, Space};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

/// One permission of one take or give: the region each group of lanes names.
#[derive(Clone, Debug, PartialEq)]
pub struct NumericRecord {
    pub kernel: u32,
    pub cta: u32,
    pub warp: u32,
    /// The Task's `TaskEnter` marker and the item values of the group's first lane.
    pub task: u32,
    pub item: Vec<i64>,
    /// The take or give marker; `count`: the how-manieth time this warp ran it in the occurrence; `ordinal`:
    /// the how-manieth take or give of the warp in the occurrence.
    pub link: u32,
    pub give: bool,
    /// A take's W bytes, read when the occurrence's holding ends: its output unless it gives them back.
    pub held: bool,
    pub count: u32,
    pub ordinal: u32,
    /// The permission's position in `owns=` and its declaration.
    pub index: u32,
    pub perm: u32,
    pub lanes: u32,
    /// Each lane group's logical rectangle (lower, extent); a leading CTA axis when the permission names several
    /// CTAs.
    pub boxes: Vec<(Vec<i64>, Vec<i64>)>,
    pub itemsize: u32,
    /// The element type when the declaration does not name it (a TensorMap's).
    pub dtype: Option<String>,
    /// The elements' bytes, box after box, each in row-major order, or why they cannot be read.
    pub data: Result<Vec<u8>, String>,
}

/// Bytes in logical order.
pub type Gather = Vec<(AllocId, ByteSpan)>;

#[derive(Debug)]
struct Pending {
    record: NumericRecord,
    gather: Gather,
    /// The gather's bytes: sorted, merged (allocation, start, end).
    spans: Vec<(u32, u64, u64)>,
}

#[derive(Clone, Debug)]
pub struct Open {
    pub task: u32,
    pub item: Vec<[i64; 32]>,
    /// The occurrence: the Task's name and the item of the first active lane. Entering it again continues it.
    pub key: (String, Vec<i64>),
    pub active: bool,
    pub ordinal: u32,
    pub counts: HashMap<u32, u32>,
}

/// A partition's own part: no lock.
#[derive(Clone, Debug, Default)]
pub struct Local {
    /// The reference Task each warp is in.
    pub open: HashMap<u32, Open>,
    /// Regions already resolved to bytes, by the permission and its evaluated operands.
    pub regions: HashMap<Vec<i64>, (Vec<i64>, Vec<i64>, u32, Option<String>, Gather)>,
}

/// Pending gives of one cluster's shared memory and Tensor Memory, or of global memory.
#[derive(Debug, Default)]
pub struct Pendings {
    pending: HashMap<u64, Pending>,
    /// Per allocation, every pending span by (start, give): its end; and the longest span.
    index: HashMap<u32, (BTreeMap<(u64, u64), u64>, u64)>,
    next: u64,
}

#[derive(Debug)]
pub struct Numerics {
    global: Mutex<Pendings>,
    clusters: Vec<Mutex<Pendings>>,
    records: Mutex<Vec<NumericRecord>>,
}

pub type Shared = Arc<Numerics>;

impl Numerics {
    pub fn new(clusters: u32) -> Self {
        Numerics {
            global: Mutex::default(),
            clusters: (0..clusters).map(|_| Mutex::default()).collect(),
            records: Mutex::default(),
        }
    }

    /// The pending gives `alloc`'s bytes may be in: those of `cluster` for its shared memory and Tensor Memory.
    pub fn stripe(&self, arena: &Arena, cluster: u32, alloc: AllocId) -> &Mutex<Pendings> {
        match arena.get(alloc).space {
            Space::Shared | Space::Tmem => &self.clusters[cluster as usize],
            _ => &self.global,
        }
    }

    pub fn record(&self, record: NumericRecord) {
        self.records.lock().expect("numerics lock").push(record);
    }

    /// Reads the pending gives `taken` overlaps (a take of these bytes is starting).
    pub fn taken(&self, arena: &Arena, cluster: u32, taken: &[(AllocId, ByteSpan)]) {
        let mut done = Vec::new();
        for stripe in [&self.global, &self.clusters[cluster as usize]] {
            let spans: Vec<_> = taken.iter().filter(|(a, _)| std::ptr::eq(self.stripe(arena, cluster, *a), stripe)).copied().collect();
            if !spans.is_empty() {
                stripe.lock().expect("numerics lock").taken(arena, &spans, &mut done);
            }
        }
        if !done.is_empty() {
            self.records.lock().expect("numerics lock").append(&mut done);
        }
    }

    /// Reads the pending gives of `cluster`, whose allocations end.
    pub fn ending(&self, arena: &Arena, cluster: u32) {
        let mut done = Vec::new();
        self.clusters[cluster as usize].lock().expect("numerics lock").finish(arena, &mut done);
        self.records.lock().expect("numerics lock").append(&mut done);
    }

    /// Reads every pending give and returns the records: the launch ends.
    pub fn finish(&self, arena: &Arena) -> Vec<NumericRecord> {
        let mut done = Vec::new();
        for stripe in std::iter::once(&self.global).chain(&self.clusters) {
            stripe.lock().expect("numerics lock").finish(arena, &mut done);
        }
        let mut records = std::mem::take(&mut *self.records.lock().expect("numerics lock"));
        records.append(&mut done);
        records
    }
}

pub fn read(arena: &Arena, gather: &Gather) -> Vec<u8> {
    let mut out = vec![0u8; gather.iter().map(|(_, s)| s.len as usize).sum()];
    let mut at = 0;
    for (alloc, span) in gather {
        let n = span.len as usize;
        arena.read_raw_into(*alloc, *span, &mut out[at..at + n]);
        at += n;
    }
    out
}

impl Pendings {
    pub fn defer(&mut self, record: NumericRecord, gather: Gather) {
        let mut spans: Vec<(u32, u64, u64)> = gather.iter().map(|(a, s)| (a.0, s.start, s.start + s.len)).collect();
        spans.sort_unstable();
        let mut merged: Vec<(u32, u64, u64)> = Vec::with_capacity(spans.len());
        for (a, s, e) in spans {
            match merged.last_mut() {
                Some(last) if last.0 == a && s <= last.2 => last.2 = last.2.max(e),
                _ => merged.push((a, s, e)),
            }
        }
        let id = self.next;
        self.next += 1;
        for &(a, s, e) in &merged {
            let (spans, longest) = self.index.entry(a).or_default();
            spans.insert((s, id), e);
            *longest = (*longest).max(e - s);
        }
        self.pending.insert(id, Pending { record, gather, spans: merged });
    }

    fn taken(&mut self, arena: &Arena, taken: &[(AllocId, ByteSpan)], done: &mut Vec<NumericRecord>) {
        let mut hits = Vec::new();
        for &(alloc, span) in taken {
            let Some((spans, longest)) = self.index.get(&alloc.0) else { continue };
            let (s, e) = (span.start, span.start + span.len);
            // Spans starting before `e`, back to the first that cannot reach `s`.
            for (&(start, id), &end) in spans.range(..(e, 0)).rev() {
                if start.saturating_add(*longest) <= s {
                    break;
                }
                if end > s {
                    hits.push(id);
                }
            }
        }
        hits.sort_unstable();
        hits.dedup();
        self.finalize(arena, hits, done);
    }

    fn finish(&mut self, arena: &Arena, done: &mut Vec<NumericRecord>) {
        let hits = self.pending.keys().copied().collect();
        self.finalize(arena, hits, done);
    }

    fn finalize(&mut self, arena: &Arena, hits: Vec<u64>, done: &mut Vec<NumericRecord>) {
        for id in hits {
            let Some(Pending { mut record, gather, spans }) = self.pending.remove(&id) else { continue };
            for (a, s, _) in spans {
                if let Some((index, _)) = self.index.get_mut(&a) {
                    index.remove(&(s, id));
                }
            }
            record.data = Ok(read(arena, &gather));
            done.push(record);
        }
    }
}
