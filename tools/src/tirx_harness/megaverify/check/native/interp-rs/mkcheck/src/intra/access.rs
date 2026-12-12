use super::*;

impl Instance {
    pub(super) fn authorize(&self, p: Participant, span: &Span, class: AccessClass, what: &str, who: &dyn Fn() -> String) -> Result<(), Fault> {
        self.authorize_with(p, span, &self.overlapping_holds(span), &|kind| allows(kind, class), what, who)
    }

    fn overlapping_holds(&self, span: &Span) -> Vec<usize> {
        if self.residual {
            Vec::new()
        } else {
            self.holds.overlapping(span)
        }
    }

    /// A take lists its lanes (often hundreds), and usually `p` took the bytes
    /// itself: its own stamp is looked up first, then every stamp.
    pub(super) fn take_ordered(&self, stamps: &[Stamp], p: Participant) -> bool {
        let own = stamps.partition_point(|t| t.p < p);
        stamps.get(own).is_some_and(|t| t.p == p && self.ordered(*t, p)) || stamps.iter().any(|t| self.ordered(*t, p))
    }

    fn authorize_with(
        &self,
        p: Participant,
        span: &Span,
        overlapping: &[usize],
        permits: &dyn Fn(PermKind) -> bool,
        what: &str,
        who: &dyn Fn() -> String,
    ) -> Result<(), Fault> {
        if self.residual {
            return Ok(());
        }
        let mut covered = SpanSet::default();
        let mut reason: Option<String> = None;
        for hold in overlapping.iter().map(|&i| self.holds.get(i)).filter(|h| permits(h.kind) && h.spans.overlaps(span)) {
            // C1: a root take too authorizes only the accesses ordered after it (A5); a tcgen05 access of Tensor
            // Memory in tcgen05 order.
            if let Some(stamps) = hold.take.as_ref().or(hold.root.as_ref()) {
                if !self.take_ordered(stamps, p) && !(span.storage.0 == PhysicalAccessSpace::Tmem && self.tcgen_after_take(hold, p)) {
                    reason.get_or_insert_with(|| format!(
                        "{what} of {span} by {} in {} does not happen after the take of {} ({}): access before take",
                        who(), self.label, hold.label, kind_name(hold.kind)
                    ));
                    continue;
                }
            }
            if let Some((_, givers)) = &hold.giving {
                if let Some(giver) = givers.iter().find(|g| g.me == p || self.clocks[p as usize].get(g.me, p) >= g.clock.own) {
                    reason.get_or_insert_with(|| format!(
                        "{what} of {span} by {} in {} happens after the give of {} by {}: access after give",
                        who(), self.label, hold.label, self.name(giver.me)
                    ));
                    continue;
                }
            }
            if hold.spans.covers(span) {
                return Ok(());
            }
            covered = covered.union(&hold.spans);
        }
        if covered.covers(span) {
            return Ok(());
        }
        if let Some(reason) = reason {
            return Err(Fault::Error(reason));
        }
        let held = self
            .holds
            .iter()
            .filter(|h| h.spans.overlaps(span))
            .map(|h| format!("{} ({})", h.label, kind_name(h.kind)))
            .collect::<Vec<_>>();
        Err(Fault::Error(format!(
            "{what} of {span} by {} in {}: no permission covers it (overlapping holds: {})",
            who(),
            self.label,
            if held.is_empty() { "none".to_owned() } else { held.join(", ") }
        )))
    }

    /// Whether `authorize` passes for every span of `spans`. When it fails,
    /// `authorize` per span gives the reason.
    pub(super) fn authorized_set(&self, p: Participant, spans: &SpanSet, class: AccessClass) -> bool {
        if self.residual {
            return true;
        }
        let all = spans.runs();
        let (Some(first), Some(last)) = (all.first(), all.last()) else { return true };
        if last.storage != first.storage {
            return false;
        }
        let extent = Span { storage: first.storage, start: first.start, end: last.end() };
        // The usable holds' bytes, joined once at the end (many small holds, such as gathered rows, would make
        // a running union quadratic).
        let mut usable: Vec<&SpanSet> = Vec::new();
        for hold in self.holds.overlapping(&extent).into_iter().map(|i| self.holds.get(i)) {
            if !allows(hold.kind, class) || !hold.spans.overlaps(&extent) {
                continue;
            }
            if hold.take.as_ref().or(hold.root.as_ref()).is_some_and(|stamps| !self.take_ordered(stamps, p))
                && !(extent.storage.0 == PhysicalAccessSpace::Tmem && self.tcgen_after_take(hold, p))
            {
                continue;
            }
            if hold.giving.as_ref().is_some_and(|(_, givers)| givers.iter().any(|g| g.me == p || self.clocks[p as usize].get(g.me, p) >= g.clock.own)) {
                continue;
            }
            if hold.spans.covers_set(spans) {
                return true;
            }
            usable.push(&hold.spans);
        }
        if usable.len() <= 8 {
            let mut covered = SpanSet::default();
            for hold in usable {
                covered = covered.union(hold);
            }
            return covered.covers_set(spans);
        }
        let windows = usable.iter().map(|hold| hold.window(extent.storage, extent.start, extent.end)).collect::<Vec<_>>();
        SpanSet::union_all(&windows).covers_set(spans)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn shadow_access(
        &mut self,
        issuer: Participant,
        stamp: Stamp,
        span: &Span,
        class: AccessClass,
        proxy: Proxy,
        tcgen: Option<TcgenOp>,
        strong: Option<Strong>,
        what: &str,
    ) -> Result<(), Fault> {
        self.shadow_access_set(issuer, stamp, span, &SpanSet::from_spans([*span]), class, proxy, tcgen, strong, what)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn shadow_access_set(
        &mut self,
        issuer: Participant,
        stamp: Stamp,
        span: &Span,
        spans: &SpanSet,
        class: AccessClass,
        proxy: Proxy,
        tcgen: Option<TcgenOp>,
        strong: Option<Strong>,
        what: &str,
    ) -> Result<(), Fault> {
        if spans.is_empty() {
            return Ok(());
        }
        let exact = self.shadow.exact(spans);
        let ids = if exact.is_some() { Vec::new() } else { self.shadow.cover(spans) };
        let access = ShadowAccess {
            owners: &self.owners,
            clocks: &self.clocks,
            states: &self.states,
            seed_sets: &self.seed_sets,
            seeds: &self.seeds,
            observed: &self.observed,
            label: &self.label,
            pipelines: &self.pipelines,
            holds: &self.holds,
            hold_ids: self.next_hold,
            tm: &self.tm,
            fences: &self.fences,
            debts: &self.debts,
            tcgen_unfenced: &self.tcgen_unfenced,
            issuer,
            stamp,
            span: *span,
            class,
            proxy,
            tcgen,
            strong,
            what,
            check_only: self.dry,
            warnings: Default::default(),
            attribution: &self.attribution,
            races: Default::default(),
        };
        let classes = self.shadow.classes.get_mut(&spans.storage().expect("bytes")).expect("covered");
        if let Some(id) = exact {
            // One class covers exactly these bytes: what `cover` returns then (one id, nothing to merge).
            let mut class = classes.slots[id].take().expect("live class");
            let result = access.record(std::iter::once((&class.spans, &mut class.cell)));
            let found = access.warnings.into_inner();
            self.unsettled_races.extend(access.races.into_inner());
            classes.slots[id] = Some(class);
            note_into(&mut self.warnings, &mut self.warning_counts, found);
            let (visited, deferred) = result?;
            self.runs_visited += visited;
            self.unsettled_accesses.extend(deferred);
            return Ok(());
        }
        let mut taken = ids.iter().map(|id| classes.slots[*id].take().expect("live class")).collect::<Vec<_>>();
        let result = access.record(taken.iter_mut().map(|class| (&class.spans, &mut class.cell)));
        let found = access.warnings.into_inner();
        self.unsettled_races.extend(access.races.into_inner());
        for (id, class) in ids.iter().zip(taken) {
            classes.slots[*id] = Some(class);
        }
        note_into(&mut self.warnings, &mut self.warning_counts, found);
        let (visited, deferred) = result?;
        classes.merge(ids);
        self.runs_visited += visited;
        self.unsettled_accesses.extend(deferred);
        Ok(())
    }

    /// A Counter reset under W is a write; a give's RMW or a take's accepted
    /// read under a share is an atomic use (C-reset-order). Every word event is
    /// strong at GPU scope (C-reset and the RMW rules check it).
    pub(crate) fn word_event(&mut self, warp: usize, lane: usize, span: &Span, reset: bool, what: &str, cta: u16) -> Result<WordStamp, Fault> {
        let Some(p) = self.participant(warp, lane) else {
            return Err(Fault::Error(format!("warp {warp} lane {lane} uses a Counter word in {} without entering it", self.label)));
        };
        let who = || format!("warp {warp} lane {lane}");
        let stamp = self.stamp(p, None);
        let class = if reset { AccessClass::Write } else { AccessClass::Atomic };
        if reset {
            self.authorize(p, span, class, what, &who)?;
        } else {
            self.authorize_with(p, span, &self.overlapping_holds(span), &|_| true, what, &who)?;
        }
        self.released_conflict(p, span, what, &who)?;
        self.note_under(p, stamp, span);
        self.shadow_access(p, stamp, span, class, Proxy::Generic, None, Some(Strong { wide: true, cta }), what)?;
        Ok(WordStamp(stamp))
    }

    /// A word event's position in the instance, for one outside any permission: a reset without W, or a take.
    pub(crate) fn word_stamp(&mut self, warp: usize, lane: usize) -> Option<WordStamp> {
        let p = self.participant(warp, lane)?;
        Some(WordStamp(self.stamp(p, None)))
    }

    /// Whether `warp`'s `lane` is ordered after `earlier` within the instance.
    pub(crate) fn word_ordered(&self, earlier: WordStamp, warp: usize, lane: usize) -> bool {
        self.participant(warp, lane).is_some_and(|p| self.ordered(earlier.0, p))
    }

    pub(crate) fn holds_write(&self, span: &Span) -> bool {
        self.overlapping_holds(span).iter().any(|&i| {
            let hold = self.holds.get(i);
            hold.kind == PermKind::Write && hold.spans.covers(span)
        })
    }

    /// Checked, not recorded: the TMA's asynchronous read of the descriptor is recorded.
    pub(crate) fn tensormap_check(&mut self, warp: usize, lane: usize, descriptor: &Span) -> Result<(), Fault> {
        let what = "TMA descriptor read";
        let Some(p) = self.participant(warp, lane) else {
            return Err(Fault::Error(format!("warp {warp} lane {lane} reads a TMA descriptor in {} without entering it", self.label)));
        };
        let who = || format!("warp {warp} lane {lane}");
        self.authorize(p, descriptor, AccessClass::Read, what, &who)?;
        let stamp = self.stamp(p, None);
        self.dry = true;
        let result = self.shadow_access(p, stamp, descriptor, AccessClass::Read, Proxy::TensorMap, None, None, what);
        self.dry = false;
        result
    }

    pub(crate) fn access(
        &mut self,
        warp: usize,
        lane: usize,
        kind: PhysicalAccessKind,
        proxy: Proxy,
        strong: Option<Strong>,
        spans: &[Span],
        what: &str,
    ) -> Result<(), Fault> {
        let _cost = prof::scope(prof::Term::IntraAccess);
        self.tally[0] += 1;
        let Some(p) = self.participant(warp, lane) else {
            return Err(Fault::Error(format!(
                "warp {warp} lane {lane} accesses {} memory without entering it",
                self.label
            )));
        };
        let class = class_of(kind);
        let who = || format!("warp {warp} lane {lane}");
        let stamp = self.stamp(p, None);
        for span in spans {
            let overlapping = self.overlapping_holds(span);
            self.authorize_with(p, span, &overlapping, &|kind| allows(kind, class), what, &who)?;
            self.released_conflict(p, span, what, &who)?;
            self.note_under(p, stamp, span);
            self.shadow_access(p, stamp, span, class, proxy, None, strong, what)?;
            if self.residual {
                continue;
            }
            let holds = || overlapping.iter().map(|&i| self.holds.get(i));
            match class {
                AccessClass::Write if !holds().any(|h| h.kind == PermKind::Write && h.spans.covers(span)) => {
                    self.append_written.push((*span, (stamp.p, stamp.e, stamp.s), self.next_hold));
                }
                AccessClass::Atomic
                    if holds().any(|h| h.kind == PermKind::Append)
                        && !holds().any(|h| matches!(h.kind, PermKind::Write | PermKind::Add) && h.spans.covers(span)) =>
                {
                    self.append_atomic.push((*span, (stamp.p, stamp.e, stamp.s), self.next_hold));
                }
                _ => {}
            }
        }
        Ok(())
    }
}
