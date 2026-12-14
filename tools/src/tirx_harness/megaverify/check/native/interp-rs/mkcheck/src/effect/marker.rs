use std::sync::Arc;

use super::{MarkerKind, PermKind, PhysicalByteSpan, WarpMask, WarpValue};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MkPermission {
    kind: PermKind,
    resource: usize,
    logical_buffer: Arc<str>,
    scope: Arc<str>,
    dtype: Arc<str>,
    shape: Box<[WarpValue<i64>]>,
    ranges: Box<[(WarpValue<i64>, WarpValue<i64>)]>,
    ctas: Option<(WarpValue<i64>, WarpValue<i64>)>,
    /// From the declaration rather than from observed accesses: a raw alias or
    /// a TensorMap access may touch the bytes before any named access does.
    global_spans: Box<[(WarpMask, Box<[PhysicalByteSpan]>)]>,
    view_spans: Box<[(WarpMask, PhysicalByteSpan)]>,
    collection: Option<u64>,
}

impl MkPermission {
    pub(crate) fn new(
        kind: PermKind,
        resource: usize,
        logical_buffer: Arc<str>,
        scope: Arc<str>,
        dtype: Arc<str>,
        shape: impl IntoIterator<Item = WarpValue<i64>>,
        ranges: impl IntoIterator<Item = (WarpValue<i64>, WarpValue<i64>)>,
        ctas: Option<(WarpValue<i64>, WarpValue<i64>)>,
    ) -> Self {
        Self {
            kind,
            resource,
            logical_buffer,
            scope,
            dtype,
            shape: shape.into_iter().collect(),
            ranges: ranges.into_iter().collect(),
            ctas,
            global_spans: Box::new([]),
            view_spans: Box::new([]),
            collection: None,
        }
    }

    pub(crate) fn collection_reference(id: u64) -> Self {
        let mut permission = Self::new(PermKind::Write, usize::MAX, "collection".into(), "collection".into(),
            "".into(), [], [], None);
        permission.collection = Some(id);
        permission
    }

    pub const fn collection(&self) -> Option<u64> {
        self.collection
    }

    pub(crate) fn is_empty_fixed(&self) -> bool {
        self.ranges.iter().any(|(_, extent)| extent[0] <= 0)
    }

    /// For lane-fixed permissions (`at_lane`) only.
    pub(crate) fn coalesce(&mut self, next: &Self) -> bool {
        let fixed = |values: &[WarpValue<i64>]| values.iter().map(|v| v[0]).collect::<Vec<_>>();
        if self.collection.is_some() || next.collection.is_some()
            || self.ranges.len() != 1 || next.ranges.len() != 1
            || self.kind != next.kind || self.resource != next.resource
            || self.logical_buffer != next.logical_buffer || self.scope != next.scope
            || self.dtype != next.dtype || fixed(&self.shape) != fixed(&next.shape)
            || self.ctas.as_ref().map(|(a, b)| (a[0], b[0])) != next.ctas.as_ref().map(|(a, b)| (a[0], b[0]))
            || self.view_spans != next.view_spans
            || self.global_spans.len() > 1 || next.global_spans.len() != self.global_spans.len()
        {
            return false;
        }
        let (lo, extent) = (self.ranges[0].0[0], self.ranges[0].1[0]);
        let (next_lo, next_extent) = (next.ranges[0].0[0], next.ranges[0].1[0]);
        if lo + extent != next_lo {
            return false;
        }
        self.ranges[0].1 = numsim_core::value::splat(extent + next_extent);
        if let (Some((_, spans)), Some((_, more))) = (self.global_spans.first(), next.global_spans.first()) {
            let joined = spans.iter().chain(more.iter()).copied().collect::<Box<[_]>>();
            self.global_spans = Box::new([(WarpMask::ALL, joined)]);
        }
        true
    }

    /// A collected piece keeps the collecting lane's region whichever lane
    /// later uses it.
    pub(crate) fn at_lane(&self, lane: usize) -> Self {
        let fixed = |value: &WarpValue<i64>| numsim_core::value::splat(value[lane]);
        Self {
            kind: self.kind,
            resource: self.resource,
            logical_buffer: self.logical_buffer.clone(),
            scope: self.scope.clone(),
            dtype: self.dtype.clone(),
            shape: self.shape.iter().map(fixed).collect(),
            ranges: self.ranges.iter().map(|(lo, extent)| (fixed(lo), fixed(extent))).collect(),
            ctas: self.ctas.as_ref().map(|(first, end)| (fixed(first), fixed(end))),
            global_spans: self
                .global_spans
                .iter()
                .filter(|(mask, _)| mask.contains(lane))
                .map(|(_, spans)| (WarpMask::ALL, spans.clone()))
                .collect(),
            view_spans: self
                .view_spans
                .iter()
                .filter(|(mask, _)| mask.contains(lane))
                .map(|(_, span)| (WarpMask::ALL, *span))
                .collect(),
            collection: None,
        }
    }

    pub(crate) fn with_view_spans(
        mut self,
        spans: impl IntoIterator<Item = (WarpMask, PhysicalByteSpan)>,
    ) -> Self {
        self.view_spans = spans.into_iter().collect();
        self
    }

    pub(crate) fn with_global_spans(
        mut self,
        spans: impl IntoIterator<Item = (WarpMask, Box<[PhysicalByteSpan]>)>,
    ) -> Self {
        self.global_spans = spans.into_iter().collect();
        self
    }

    pub const fn kind(&self) -> PermKind {
        self.kind
    }

    pub fn logical_buffer(&self) -> &str {
        &self.logical_buffer
    }

    pub fn scope(&self) -> &str {
        &self.scope
    }

    pub fn shape(&self) -> &[WarpValue<i64>] {
        &self.shape
    }

    pub fn ranges(&self) -> &[(WarpValue<i64>, WarpValue<i64>)] {
        &self.ranges
    }

    pub fn ctas(&self) -> Option<&(WarpValue<i64>, WarpValue<i64>)> {
        self.ctas.as_ref()
    }

    pub(crate) fn global_spans(&self, lane: usize) -> &[PhysicalByteSpan] {
        self.global_spans
            .iter()
            .find_map(|(mask, spans)| mask.contains(lane).then_some(spans.as_ref()))
            .unwrap_or(&[])
    }
}

/// The contract class names of megaverify/contracts.py.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Contract {
    Mbarrier,
    NamedBarrier,
    WarpSync,
    BulkGroup,
    CpAsyncGroup,
    Counter,
    Lamport,
    Launch,
    Collection,
    Other,
}

impl Contract {
    pub(crate) fn parse(name: &str) -> Self {
        match name {
            "Mbarrier" => Self::Mbarrier,
            "NamedBarrier" => Self::NamedBarrier,
            "WarpSync" => Self::WarpSync,
            "BulkGroup" => Self::BulkGroup,
            "CpAsyncGroup" => Self::CpAsyncGroup,
            "Counter" => Self::Counter,
            "Lamport" => Self::Lamport,
            "Launch" => Self::Launch,
            "Collection" => Self::Collection,
            _ => Self::Other,
        }
    }
}

/// A contract's `_marker_launch` in megaverify/contracts.py.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Protocol {
    Plain,
    PhysicalGeneration,
    NamedRendezvous,
    WarpRendezvous,
    Bulk,
    CpAsync,
    Counter(CounterKind),
    /// `report`: the take copies with a validity report; `element`: the bytes of an element; `sentinel`: the
    /// value of a not-ready element.
    Lamport { report: bool, element: u8, sentinel: u32 },
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CounterKind {
    Count,
    Sense,
    Publication { ge: bool, unsigned: bool },
}

impl Protocol {
    pub(crate) fn parse(name: &str) -> Self {
        match name {
            "" => Self::Plain,
            "physical_generation" => Self::PhysicalGeneration,
            "named_rendezvous" => Self::NamedRendezvous,
            "warp_rendezvous" => Self::WarpRendezvous,
            "bulk" => Self::Bulk,
            "cp_async" => Self::CpAsync,
            "count" => Self::Counter(CounterKind::Count),
            "sense" => Self::Counter(CounterKind::Sense),
            "publication_ge" => Self::Counter(CounterKind::Publication { ge: true, unsigned: false }),
            "publication_eq" => Self::Counter(CounterKind::Publication { ge: false, unsigned: false }),
            "publication_eq_u32" => Self::Counter(CounterKind::Publication { ge: false, unsigned: true }),
            _ => Self::lamport(name).unwrap_or(Self::Other),
        }
    }
}

impl Protocol {
    /// `lamport_{load,report}:<element>:<sentinel hex>`.
    fn lamport(name: &str) -> Option<Self> {
        let mut parts = name.split(':');
        let report = match parts.next()? {
            "lamport_load" => false,
            "lamport_report" => true,
            _ => return None,
        };
        let element = parts.next()?.parse::<u8>().ok().filter(|e| [1, 2, 4].contains(e))?;
        let sentinel = u32::from_str_radix(parts.next()?, 16).ok()?;
        parts.next().is_none().then_some(Self::Lamport { report, element, sentinel })
    }
}

/// `completion=` of mk.give.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Completion {
    Thread,
    Init,
    Target,
    Tcgen05,
    CpAsync,
    Available,
    Other,
}

impl Completion {
    pub(crate) fn parse(name: &str) -> Self {
        match name {
            "thread" => Self::Thread,
            "init" => Self::Init,
            "target" => Self::Target,
            "tcgen05" => Self::Tcgen05,
            "cp_async" => Self::CpAsync,
            "available" => Self::Available,
            _ => Self::Other,
        }
    }
}

/// `domain=` of mk.link.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Domain {
    Warp,
    Cta,
    Cluster,
    /// `grid`: the lowering accepts no other name.
    Grid,
}

impl Domain {
    pub(crate) fn parse(name: &str) -> Self {
        match name {
            "warp" => Self::Warp,
            "cta" => Self::Cta,
            "cluster" => Self::Cluster,
            _ => Self::Grid,
        }
    }
}

#[derive(Debug)]
pub(crate) struct LinkInfo {
    pub(crate) link: u64,
    pub(crate) site: u64,
    pub(crate) contract: Contract,
    pub(crate) protocol: Protocol,
    pub(crate) completion: Completion,
    pub(crate) domain: Domain,
    pub(crate) contract_name: Box<str>,
    pub(crate) protocol_name: Box<str>,
    pub(crate) completion_name: Box<str>,
    pub(crate) resources: Box<[usize]>,
}

#[derive(Debug)]
pub(crate) struct MarkerInfo {
    pub(crate) kind: MarkerKind,
    pub(crate) task: Option<(Arc<str>, bool)>,
    pub(crate) link: Option<LinkInfo>,
}

#[derive(Clone, Debug)]
pub struct MkMarkerEffect {
    info: Arc<MarkerInfo>,
    values: Box<[WarpValue<i64>]>,
    permissions: Box<[MkPermission]>,
}

impl MkMarkerEffect {
    pub(crate) fn new(
        info: Arc<MarkerInfo>,
        values: impl IntoIterator<Item = WarpValue<i64>>,
        permissions: impl IntoIterator<Item = MkPermission>,
    ) -> Self {
        Self { info, values: values.into_iter().collect(), permissions: permissions.into_iter().collect() }
    }

    pub(crate) fn with_permissions(mut self, permissions: impl IntoIterator<Item = MkPermission>) -> Self {
        self.permissions = permissions.into_iter().collect();
        self
    }

    pub fn kind(&self) -> MarkerKind {
        self.info.kind
    }

    pub(crate) fn name(&self) -> Option<&Arc<str>> {
        self.info.task.as_ref().map(|(name, _)| name)
    }

    pub(crate) fn task_cluster(&self) -> bool {
        self.info.task.as_ref().is_some_and(|(_, cluster)| *cluster)
    }

    pub(crate) fn link_info(&self) -> Option<&LinkInfo> {
        self.info.link.as_ref()
    }

    pub fn link(&self) -> Option<u64> {
        self.link_info().map(|link| link.link)
    }

    pub fn marker_site(&self) -> Option<u64> {
        self.link_info().map(|link| link.site)
    }

    pub(crate) fn contract(&self) -> Option<Contract> {
        self.link_info().map(|link| link.contract)
    }

    pub(crate) fn contract_name(&self) -> Option<&str> {
        self.link_info().map(|link| &*link.contract_name)
    }

    pub(crate) fn protocol(&self) -> Option<Protocol> {
        self.link_info().map(|link| link.protocol)
    }

    pub(crate) fn counter_kind(&self) -> Option<CounterKind> {
        match self.protocol() {
            Some(Protocol::Counter(kind)) => Some(kind),
            _ => None,
        }
    }

    pub(crate) fn completion(&self) -> Option<Completion> {
        self.link_info().map(|link| link.completion)
    }

    pub(crate) fn domain(&self) -> Option<Domain> {
        self.link_info().map(|link| link.domain)
    }

    /// Task item values, or event handoff id followed by link-contract positions.
    pub fn values(&self) -> &[WarpValue<i64>] {
        &self.values
    }

    pub fn permissions(&self) -> &[MkPermission] {
        &self.permissions
    }

    pub fn resources(&self) -> &[usize] {
        self.link_info().map_or(&[], |link| &link.resources)
    }
}
