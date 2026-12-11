//! Programmatic dependent launch (PTX ISA 9.3, 9.7.14.14).

use super::prof::Waited;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Mutex;

use crate::{PhysicalAccessBatch, PhysicalAccessKind, PhysicalAccessSpace, WarpMask};

use super::region::SpanSet;

const SERIAL: u8 = 0;
const PENDING: u8 = 1;
const WAITED: u8 = 2;

pub(super) struct Pdl {
    lanes: Vec<AtomicU8>,
    available: Mutex<SpanSet>,
    declared: AtomicBool,
    overlapping: AtomicBool,
}

impl Pdl {
    pub(super) fn new(warps: usize) -> Self {
        Self {
            lanes: (0..warps * 32).map(|_| AtomicU8::new(SERIAL)).collect(),
            available: Mutex::new(SpanSet::default()),
            declared: AtomicBool::new(false),
            overlapping: AtomicBool::new(false),
        }
    }

    fn lane(&self, warp: usize, lane: usize) -> &AtomicU8 {
        &self.lanes[warp * 32 + lane]
    }

    pub(super) fn overlapping(&self, warp: usize, mask: WarpMask) {
        self.overlapping.store(true, Ordering::Relaxed);
        for lane in mask {
            let _ = self.lane(warp, lane).compare_exchange(SERIAL, PENDING, Ordering::Relaxed, Ordering::Relaxed);
        }
    }

    pub(super) fn wait(&self, warp: usize, mask: WarpMask) {
        for lane in mask {
            self.lane(warp, lane).store(WAITED, Ordering::Relaxed);
        }
    }

    pub(super) fn declare(&self, spans: &SpanSet) {
        let mut available = self.available.waited();
        *available = available.union(spans);
        self.declared.store(true, Ordering::Relaxed);
    }

    /// An asynchronous copy is checked at its issue, against its issuing lanes.
    pub(super) fn check(&self, batch: &PhysicalAccessBatch, what: &str) -> Result<(), String> {
        let overlapping = self.overlapping.load(Ordering::Relaxed);
        if !overlapping && !self.declared.load(Ordering::Relaxed) {
            return Ok(());
        }
        let descriptor = batch.descriptor();
        if descriptor.space() != PhysicalAccessSpace::Global {
            return Ok(());
        }
        let read = descriptor.kind() == PhysicalAccessKind::Read;
        let warp = batch.operation().id().global_warp_id();
        let available = self.available.waited();
        for lane in batch.lanes() {
            let index = lane.provenance().lane();
            let (bytes, _) = SpanSet::from_fragments(PhysicalAccessSpace::Global, lane.footprint().spans().iter());
            if !read && available.overlaps_set(&bytes) {
                return Err(format!(
                    "{what} by warp {warp} lane {index} writes bytes declared launch-available ({}), which no grid \
                     of the stream may write (PDL P2)",
                    describe(&bytes.intersection(&available))
                ));
            }
            if overlapping
                && self.lane(warp, index).load(Ordering::Relaxed) == PENDING
                && !(read && available.covers_set(&bytes))
            {
                let missing = if read { bytes.difference(&available) } else { bytes };
                return Err(format!(
                    "{what} of {} by warp {warp} lane {index} before its griddepcontrol.wait in a launch with \
                     programmatic_stream_serialization: it runs concurrently with the prerequisite grid; only reads \
                     of bytes declared launch-available may (PDL P1)",
                    describe(&missing)
                ));
            }
        }
        Ok(())
    }
}

fn describe(set: &SpanSet) -> String {
    set.iter().take(3).map(|span| format!("{span}")).collect::<Vec<_>>().join(", ")
}
