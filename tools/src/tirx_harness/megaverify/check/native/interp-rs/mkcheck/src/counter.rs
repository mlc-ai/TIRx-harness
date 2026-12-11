//! Counter protocol words (impl-contracts §2): the certificate's preconditions
//! are checked against each word's writes in coherence order.

use super::fasthash::HashMap;
use super::intra::WordStamp;
use crate::WarpMask;

/// A reset or a successful take of a word, by the lanes `mask` of `warp`: the position among the warp's word
/// events (`LaunchState::word_event_pos`) and in the lanes' Tile instance, for C-reset-order.
#[derive(Clone, Copy, Debug)]
pub(super) struct WordEvent {
    pub(super) warp: usize,
    pub(super) mask: WarpMask,
    pub(super) pos: u32,
    pub(super) instance: u64,
    pub(super) intra: Option<WordStamp>,
}

/// The reset that began the word's counting segment, and the epoch of the W it held, if any.
#[derive(Clone, Copy, Debug)]
pub(super) struct Reset {
    pub(super) event: WordEvent,
    pub(super) epoch: Option<u32>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Take {
    pub(super) event: WordEvent,
    pub(super) accepted: Option<usize>,
    /// A later give of one of the take's lanes on the word.
    followed: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Write {
    Give { occurrence: u64 },
    Reset,
    Publication { occurrence: u64, warp: usize, lane: usize, value: i64 },
}

/// The counting segment a reset ended: its takes, its last write, and the shares its gives and takes held.
#[derive(Default)]
struct Ended {
    takes: Vec<Take>,
    last: Option<usize>,
    shared_epoch: Option<u32>,
    unshared: bool,
}

#[derive(Default)]
pub(super) struct WordLog {
    pub(super) writes: Vec<(u64, Write)>,
    /// The stores of the reset that began the segment: one per resetting lane, with no event of the word between.
    pub(super) segment_resets: Vec<Reset>,
    ended: Ended,
    segment: usize,
    takes: Vec<Take>,
    pub(super) declared: Option<u64>,
    pub(super) launch: Option<u64>,
    reset_seen: bool,
    shared_epoch: Option<u32>,
    unshared: bool,
    open_round: Option<(i64, u64, u64, u64)>,
    flips: Vec<(i64, usize)>,
    olds: HashMap<(usize, usize, i64), u64>,
}

impl WordLog {
    pub(super) fn values(&self) -> Vec<u64> {
        self.writes.iter().map(|(value, _)| *value).collect()
    }

    fn previous(&self) -> Option<u64> {
        self.writes.last().map(|(value, _)| *value).or(self.declared).or(self.launch).or(Some(0))
    }

    pub(super) fn give(&mut self, value: u64, weight: u64, occurrence: u64, warp: usize, lane: usize) -> Result<usize, String> {
        let before = self.previous().unwrap_or(0);
        let added = value.wrapping_sub(before) & 0xFFFF_FFFF;
        if added != weight {
            return Err(format!(
                "C-count: a Counter give added {added} to its word ({before} -> {value}), but declares weight {weight}"
            ));
        }
        if value > 0x7FFF_FFFF {
            return Err(format!("C-count: Counter word value {value} wraps a signed 32-bit count"));
        }
        for take in self.takes.iter_mut().filter(|t| t.event.warp == warp && t.event.mask.contains(lane)) {
            take.followed = true;
        }
        self.writes.push((value, Write::Give { occurrence }));
        Ok(self.writes.len() - 1)
    }

    pub(super) fn take(&mut self, event: WordEvent, accepted: Option<usize>, occurrence: u64, init: bool, label: &str) -> Result<(), String> {
        match accepted {
            None => {
                if !init {
                    return Err(format!(
                        "{label}: the take's wait was satisfied by the word's launch value, but the handoff is not the launch's (C-launch/M-first)"
                    ));
                }
                // The launch value is coherence-before every write: a give delivered earlier is not ordered before
                // the take. A reset delivered earlier is not ordered after it, though the take belongs to the
                // segment the reset ends.
                if self.segment > 0 {
                    return Err(format!("{label}: the take observed the launch value, of the segment an earlier-delivered reset ends, so the reset does not happen after it (C-reset-order)"));
                }
            }
            Some(index) => {
                if index < self.segment || index >= self.writes.len() {
                    return Err(format!("{label}: the take's wait accepted a write of an earlier counting segment (C-reset-order)"));
                }
                for (position, (_, write)) in self.writes[self.segment..=index].iter().enumerate() {
                    if !matches!(write, Write::Give { .. }) {
                        return Err(format!(
                            "{label}: write {} before the accepted one is not a give's release RMW: the acquire does not cover the gives (C-excl, K2)",
                            self.segment + position
                        ));
                    }
                }
                let missing = self.writes[index + 1..]
                    .iter()
                    .any(|(_, write)| matches!(write, Write::Give { occurrence: o, .. } if *o == occurrence));
                if missing {
                    return Err(format!("{label}: a give of this handoff is coherence-after the write the take accepted (C-count)"));
                }
            }
        }
        self.takes.push(Take { event, accepted, followed: false });
        Ok(())
    }

    pub(super) fn sense_finish(&self, label: &str) -> Result<(), String> {
        match self.open_round {
            Some((round, givers, count, _)) => Err(format!("S-count: {label} ends inside round {round} ({count} of {givers} gives)")),
            None => Ok(()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sense_give(&mut self, value: u64, round: i64, givers: u64, occurrence: u64, warp: usize, lane: usize) -> Result<bool, String> {
        let before = match self.writes.last() {
            Some((v, _)) => *v,
            None => {
                let launch = self.launch.ok_or("S-launch: the sense word's launch value is unknown")?;
                if launch & 0x7FFF_FFFF != 0 {
                    return Err(format!("S-launch: the sense word's launch value {launch:#x} has nonzero low 31 bits"));
                }
                launch
            }
        };
        let added = value.wrapping_sub(before) & 0xFFFF_FFFF;
        let flip = 0x8000_0000_u64.wrapping_sub(givers - 1) & 0xFFFF_FFFF;
        let flipper = added == flip && givers > 1 || (givers == 1 && added == 0x8000_0000);
        if !flipper && added != 1 {
            return Err(format!("S-count: a sense give added {added:#x}, neither 1 nor the flip {flip:#x}"));
        }
        let (open, count, flippers) = match self.open_round {
            Some((open, a, count, flippers)) if open == round && a == givers => (open, count, flippers),
            Some((open, _, _, _)) => {
                return Err(format!("S-round: a give to round {round} interleaves with the open round {open}"));
            }
            None => (round, 0, 0),
        };
        let (count, flippers) = (count + 1, flippers + u64::from(flipper));
        if flippers > 1 {
            return Err(format!("S-count: round {round} has more than one flipper"));
        }
        let completes = count == givers;
        if completes && flippers != 1 {
            return Err(format!("S-count: round {round} completed without its flipper"));
        }
        if completes != ((value ^ before) & 0x8000_0000 != 0) {
            return Err(format!("S-count: bit 31 of round {round} did not flip exactly at its last give"));
        }
        self.olds.insert((warp, lane, round), before);
        self.writes.push((value, Write::Give { occurrence }));
        if completes {
            self.flips.push((open, self.writes.len() - 1));
            self.open_round = None;
        } else {
            self.open_round = Some((open, givers, count, flippers));
        }
        Ok(completes)
    }

    pub(super) fn sense_take(&self, warp: usize, lane: usize, round: i64, old: u64, accepted: Option<usize>, label: &str) -> Result<(), String> {
        if self.olds.get(&(warp, lane, round)) != Some(&old) {
            return Err(format!("S-take: {label}: the take compares against {old:#x}, not the value its own give to the round returned"));
        }
        let Some(position) = self.flips.iter().position(|(r, _)| *r == round) else {
            return Err(format!("{label}: the take returned before its round completed"));
        };
        let Some(accepted) = accepted else {
            return Err(format!("{label}: the take accepted no write of the round"));
        };
        let start = self.flips[position].1;
        let end = self.flips.get(position + 1).map_or(usize::MAX, |(_, index)| *index);
        if accepted < start || accepted >= end {
            return Err(format!("{label}: the take accepted a write outside its round's completed value"));
        }
        Ok(())
    }

    pub(super) fn segment_start(&self) -> usize {
        self.segment
    }

    pub(super) fn note_share(&mut self, epoch: Option<u32>) {
        match epoch {
            Some(e) => self.shared_epoch = Some(self.shared_epoch.map_or(e, |m| m.max(e))),
            None => self.unshared = true,
        }
    }

    pub(super) fn begins_segment(&self) -> bool {
        self.writes.len() <= self.segment
    }

    /// The reset's later stores follow no event of the word: they join it, and end the segment it ended.
    fn continues(&self) -> bool {
        !self.segment_resets.is_empty() && self.writes.len() <= self.segment && self.takes.is_empty()
    }

    /// The takes of the segment a reset store delivered now ends.
    pub(super) fn ending_takes(&self) -> &[Take] {
        if self.continues() { &self.ended.takes } else { &self.takes }
    }

    /// The gives and takes of the segment a reset ends happen before each of its stores: its W (`reset.epoch`) is
    /// of a later epoch than every share they held, which exists only after each returned its share through a
    /// link; or the resetting lane is ordered after a take of the word's last write, whose acquire covers every
    /// give of the segment (K2) and so every take a later give of its lane follows, and after each other take.
    /// `known[i]`: the resetting lane is ordered after `ending_takes()[i]` (a take delivered since is not).
    pub(super) fn reset(&mut self, value: u64, lane: usize, label: &str, reset: Reset, known: &[bool]) -> Result<(), String> {
        if value != 0 {
            return Err(format!("{label}: the Counter reset stores {value}, not 0 (C-reset)"));
        }
        if !self.continues() {
            self.ended = Ended {
                takes: std::mem::take(&mut self.takes),
                last: (self.writes.len() > self.segment).then(|| self.writes.len() - 1),
                shared_epoch: self.shared_epoch.take(),
                unshared: std::mem::replace(&mut self.unshared, false),
            };
            self.segment_resets.clear();
        }
        let ended = &self.ended;
        let warp = reset.event.warp;
        let after_shares = reset.epoch.is_some_and(|w| !ended.unshared && ended.shared_epoch.is_some_and(|m| w > m));
        let known = |index: usize| known.get(index).copied().unwrap_or(false);
        // The takes of the segment the reset ends happen before it, whether the segment has gives or only takes of
        // the launch value: checked here for the takes delivered before, at the take for those delivered after.
        if (ended.last.is_some() || !ended.takes.is_empty()) && !after_shares {
            if let Some(last) = ended.last {
                if !ended.takes.iter().enumerate().any(|(index, t)| t.accepted == Some(last) && known(index)) {
                    return Err(format!(
                        "C-reset-order: the reset of {label} by warp {warp} lane {lane} follows no take of the word's last write (its own, or one a handoff orders before it), so the gives and takes of the word do not happen before it"
                    ));
                }
            }
            if let Some((_, take)) = ended.takes.iter().enumerate().find(|(index, t)| !known(*index) && !t.followed) {
                return Err(format!(
                    "C-reset-order: the reset of {label} does not happen after the take by warp {} lane {}, which no later give of that lane orders before the resetter's acquire",
                    take.event.warp,
                    take.event.mask.first().unwrap_or(0)
                ));
            }
        }
        self.segment_resets.push(reset);
        self.writes.push((value, Write::Reset));
        self.segment = self.writes.len();
        self.reset_seen = true;
        Ok(())
    }

    pub(super) fn publish(&mut self, raw: u64, value: i64, ge: bool, occurrence: u64, warp: usize, lane: usize) -> Result<usize, String> {
        for (_, write) in &self.writes {
            match write {
                Write::Publication { occurrence: o, warp: w, lane: l, value: v } => {
                    if (*w, *l) != (warp, lane) {
                        return Err("P-writer: a publication word has more than one writer".into());
                    }
                    if *o == occurrence || (!ge && *v == value) {
                        return Err("P-value: a publication repeats a handoff or an EQ value without a reset contract".into());
                    }
                }
                _ => return Err("P-excl: a publication word is also counted or reset".into()),
            }
        }
        if let Some((_, Write::Publication { value: last, .. })) = self.writes.last() {
            if ge && value <= *last {
                return Err(format!("P-value: publication GE values must increase strictly: {value} follows {last}"));
            }
        }
        self.writes.push((raw, Write::Publication { occurrence, warp, lane, value }));
        Ok(self.writes.len() - 1)
    }

    pub(super) fn publication_take(&self, accepted: usize, occurrence: u64, accepts: impl Fn(i64) -> bool) -> Result<(), String> {
        let requested = self
            .writes
            .iter()
            .position(|(_, w)| matches!(w, Write::Publication { occurrence: o, .. } if *o == occurrence))
            .ok_or("P-acquire: the take's handoff has no publication on its word")?;
        let Write::Publication { warp, lane, .. } = self.writes[requested].1 else { unreachable!() };
        match self.writes.get(accepted) {
            Some((_, Write::Publication { warp: w, lane: l, value, .. }))
                if (*w, *l) == (warp, lane) && accepted >= requested && accepts(*value) => Ok(()),
            _ => Err("P-acquire: the take accepted the wrong value or writer".into()),
        }
    }

    /// A sense word needs no reset: each round leaves its low 31 bits zero
    /// (impl-contracts §8).
    pub(super) fn finish(&self, label: &str) -> Result<(), String> {
        // Publication words need no reset: the launch value cannot satisfy a take (P-launch).
        let from_launch = matches!(self.writes.first(), Some((_, Write::Give { .. })));
        let sense = self.open_round.is_some() || !self.flips.is_empty();
        if from_launch && !sense && self.declared.is_none() && !matches!(self.writes.last(), Some((_, Write::Reset))) {
            return Err(format!(
                "C-reset: {label} counted from its launch value but the launch does not end with its reset"
            ));
        }
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Words {
    pub(super) logs: HashMap<crate::PhysicalByteSpan, WordLog>,
    pub(super) waiting: HashMap<crate::PhysicalByteSpan, Vec<(u64, u64)>>,
    /// The last write of a word each lane observed: its later loads read no
    /// earlier write.
    pub(super) observed: HashMap<(crate::PhysicalByteSpan, usize, usize), usize>,
}

impl Words {
    pub(super) fn observe(&mut self, span: crate::PhysicalByteSpan, warp: usize, lane: usize, index: usize) {
        let slot = self.observed.entry((span, warp, lane)).or_insert(index);
        *slot = (*slot).max(index);
    }

    pub(super) fn candidates(&self, span: crate::PhysicalByteSpan, warp: usize, lane: usize) -> (usize, Vec<u64>) {
        match self.logs.get(&span) {
            Some(log) => (self.observed.get(&(span, warp, lane)).copied().unwrap_or(0), log.values()),
            None => (0, Vec::new()),
        }
    }

    pub(super) fn register(&mut self, span: crate::PhysicalByteSpan) {
        self.logs.entry(span).or_default();
    }

    pub(super) fn reached(&mut self, span: crate::PhysicalByteSpan, value: u64) -> Vec<u64> {
        let Some(waiting) = self.waiting.get_mut(&span) else { return Vec::new() };
        let mut done = Vec::new();
        waiting.retain(|(target, _)| {
            if value >= *target {
                done.push(*target);
                false
            } else {
                true
            }
        });
        done.sort_unstable();
        done.dedup();
        done
    }

    pub(super) fn wait_for(&mut self, span: crate::PhysicalByteSpan, target: u64, occurrence: u64) {
        let waiting = self.waiting.entry(span).or_default();
        if !waiting.contains(&(target, occurrence)) {
            waiting.push((target, occurrence));
        }
    }
}
