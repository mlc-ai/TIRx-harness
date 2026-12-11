//! A marker has no effect on execution. The engine resolves each permission
//! to bytes because only it knows where a buffer or a TensorMap's tensor
//! lives; the checker decides what the marker means.

use super::HResult;
use crate::arena::{AllocId, ByteSpan, Space};
use crate::interp::support::{self, lane_int};
use crate::interp::{BufBinding, ExecCtx, ExecError, ExecErrorKind, Flow};
use crate::observe::{LaneValues, MarkerEvent, PermissionEvent, SyncKind};
use crate::semantics::TensorMapDesc;
use crate::program::*;
use crate::value::WarpMask;
use std::collections::BTreeMap;

const MAX_SPANS_PER_LANE: usize = 4096;

type Spans = Vec<(AllocId, ByteSpan)>;

fn values(ctx: &ExecCtx<'_>, o: Operand) -> LaneValues {
    let mut out = [0i64; 32];
    for lane in ctx.warp.active.lanes() {
        out[lane] = lane_int(ctx, o, lane);
    }
    out
}

pub fn marker_begin(ctx: &mut ExecCtx<'_>, marker: MarkerId, operands: &[Operand]) -> HResult {
    if !ctx.observing {
        return Ok(Flow::Next);
    }
    if ctx.warp.marker.is_some() {
        return Err(support::err(ctx, ExecErrorKind::Internal, ctx.warp.active, "marker opened inside another marker"));
    }
    let values = operands.iter().map(|&o| values(ctx, o)).collect();
    let resources = match &ctx.program.markers[marker.0 as usize].link {
        Some(link) => link.resources.iter().map(|r| r.buf.and_then(|b| buffer_bytes(ctx, b)).map(|(alloc, offset, ..)| (alloc, offset))).collect(),
        None => Vec::new(),
    };
    ctx.warp.marker = Some(Box::new(MarkerEvent { marker, values, permissions: Vec::new(), resources }));
    Ok(Flow::Next)
}

pub fn marker_end(ctx: &mut ExecCtx<'_>) -> HResult {
    if !ctx.observing {
        return Ok(Flow::Next);
    }
    let Some(event) = ctx.warp.marker.take() else {
        return Err(support::err(ctx, ExecErrorKind::Internal, ctx.warp.active, "marker end without a marker"));
    };
    let lanes = ctx.warp.active;
    if let Some(shared) = ctx.aux.numerics.clone() {
        super::numerics::marker(ctx, &shared, &event);
    }
    if !lanes.is_empty() {
        support::sync_event(ctx, lanes, SyncKind::Marker(event));
    }
    Ok(Flow::Next)
}

pub fn marker_permission(ctx: &mut ExecCtx<'_>, args: &MarkerPermissionArgs) -> HResult {
    if !ctx.observing || ctx.warp.active.is_empty() {
        return Ok(Flow::Next);
    }
    let lanes = ctx.warp.active;
    let mut shape: Vec<LaneValues> = args.shape.iter().map(|&o| values(ctx, o)).collect();
    let mut ranges: Vec<(LaneValues, LaneValues)> =
        args.ranges.iter().map(|[lo, extent]| (values(ctx, *lo), values(ctx, *extent))).collect();
    let ctas = args.ctas.map(|[first, end]| (values(ctx, first), values(ctx, end)));
    let decl = &ctx.program.permissions[args.perm.0 as usize];
    let mut event = PermissionEvent {
        perm: args.perm,
        lanes,
        shape: Vec::new(),
        ranges: Vec::new(),
        ctas,
        spans: Vec::new(),
        view: Vec::new(),
        name: None,
        error: None,
        unresolved: None,
    };
    match decl.source.clone() {
        PermSource::Buffer { buf, base, itemsize, row_major, layout } => {
            if let Some((alloc, offset, len, space)) = buffer_bytes(ctx, buf) {
                let view = (alloc, offset + base, len.saturating_sub(base), space);
                event.view = vec![(lanes, alloc, ByteSpan::new(view.1, view_len(&shape, itemsize as u64, lanes).unwrap_or(view.2).min(view.2)))];
                match buffer_spans(lanes, view, itemsize as u64, row_major, &shape, &ranges) {
                    Ok(spans) => event.spans = spans,
                    Err(beyond) => event.error = Some(beyond.message(&decl.buffer, view.2)),
                }
                if let (true, None, Some(program)) = (event.spans.is_empty(), &event.error, layout) {
                    event.spans = layout_spans(ctx, program, lanes, (view.0, view.1, view.2), itemsize as u64, &shape, &ranges)?;
                }
            }
        }
        PermSource::Pointer { space, itemsize, row_major, layout } => {
            let Some(address) = args.address else {
                return Err(support::err(ctx, ExecErrorKind::Internal, lanes, "pointer permission without an address"));
            };
            let first = lanes.first().expect("active lanes");
            let Some(base) = support::same_val(ctx, address, lanes) else {
                return Err(support::err(ctx, ExecErrorKind::Unsupported, lanes, "a permission whose lanes name different views"));
            };
            if let Some(len) = view_len(&shape, itemsize as u64, lanes).filter(|&n| n > 0) {
                match support::resolve(ctx, space, base, first, len) {
                    Ok(loc) => {
                        let kind = ctx.arena.get(loc.alloc).space;
                        event.view = vec![(lanes, loc.alloc, ByteSpan::new(loc.offset, len))];
                        match buffer_spans(lanes, (loc.alloc, loc.offset, len, kind), itemsize as u64, row_major, &shape, &ranges) {
                            Ok(spans) => event.spans = spans,
                            Err(beyond) => event.error = Some(beyond.message(&decl.buffer, len)),
                        }
                        if let (true, None, Some(program)) = (event.spans.is_empty(), &event.error, layout) {
                            event.spans = layout_spans(ctx, program, lanes, (loc.alloc, loc.offset, len), itemsize as u64, &shape, &ranges)?;
                        }
                    }
                    // Memory outside the launch's bindings may exist.
                    Err(e) if matches!(e.kind, ExecErrorKind::Unsupported) => event.unresolved = Some(e.message),
                    Err(e) => event.error = Some(e.message),
                }
            }
        }
        PermSource::TensorMap { buf } => {
            let desc = match ctx.buffers[buf.0 as usize] {
                BufBinding::View(v) if v.len >= TensorMapDesc::BYTES as u64 => {
                    decode(ctx, v.alloc, v.offset, lanes)?
                }
                _ => return Err(support::err(ctx, ExecErrorKind::BadAddress, lanes, format!("TensorMap permission on {}: not a bound TensorMap", decl.buffer))),
            };
            tensor_map(ctx, &desc, decl.kind, &decl.buffer, lanes, &mut shape, &mut ranges, &mut event)?;
        }
        PermSource::TensorMapImage => {
            let Some(descriptor) = args.address else {
                return Err(support::err(ctx, ExecErrorKind::Internal, lanes, "TensorMap image permission without a descriptor"));
            };
            let first = lanes.first().expect("active lanes");
            let Some(address) = support::same_val(ctx, descriptor, lanes) else {
                return Err(support::err(ctx, ExecErrorKind::Unsupported, lanes, "a TensorMap image permission whose lanes name different descriptors"));
            };
            let loc = support::resolve(ctx, AddrSpace::Generic, address, first, TensorMapDesc::BYTES as u64)?;
            let desc = decode(ctx, loc.alloc, loc.offset, lanes)?;
            let name = format!("tensor_map_image@{}+{}", loc.alloc.0, loc.offset);
            tensor_map(ctx, &desc, decl.kind, &name, lanes, &mut shape, &mut ranges, &mut event)?;
            event.name = Some(name);
        }
        PermSource::Tmem | PermSource::Collection(_) => {}
    }
    event.shape = shape;
    event.ranges = ranges;
    let Some(open) = ctx.warp.marker.as_mut() else {
        return Err(support::err(ctx, ExecErrorKind::Internal, lanes, "marker permission outside a marker"));
    };
    open.permissions.push(event);
    Ok(Flow::Next)
}

/// `shape` must be lane-uniform.
fn view_len(shape: &[LaneValues], itemsize: u64, lanes: WarpMask) -> Option<u64> {
    let first = lanes.first()?;
    shape.iter().try_fold(itemsize, |n, d| n.checked_mul(u64::try_from(d[first]).ok()?))
}

fn buffer_bytes(ctx: &ExecCtx<'_>, buf: Buf) -> Option<(AllocId, u64, u64, Space)> {
    match ctx.buffers[buf.0 as usize] {
        BufBinding::View(v) => {
            let space = ctx.arena.get(v.alloc).space;
            matches!(space, Space::Global | Space::Shared).then_some((v.alloc, v.offset, v.len, space))
        }
        BufBinding::SharedWindow { offset, len } => Some((ctx.cta.smem, offset as u64, len, Space::Shared)),
        _ => None,
    }
}

/// A lane's row-major rectangle ends past the bytes its view has: (lane, the rectangle's end byte).
struct Beyond(usize, u64);

impl Beyond {
    fn message(&self, buffer: &str, len: u64) -> String {
        format!(
            "permission on {buffer}: lane {}'s bytes end at {} past the {len} bytes of its allocation after the view's offset (out of bounds)",
            self.0, self.1
        )
    }
}

/// The end byte of `lane`'s row-major rectangle, if it ends past `len`.
fn beyond(len: u64, itemsize: u64, shape: &[LaneValues], ranges: &[(LaneValues, LaneValues)], lane: usize) -> Option<u64> {
    let mut last = 0u64;
    for (d, (lo, extent)) in shape.iter().zip(ranges) {
        let (d, lo, extent) = (u64::try_from(d[lane]).ok()?, u64::try_from(lo[lane]).ok()?, u64::try_from(extent[lane]).ok()?);
        last = last.checked_mul(d)?.checked_add(lo.checked_add(extent)?.checked_sub(1)?)?;
    }
    let end = last.checked_add(1)?.checked_mul(itemsize)?;
    (end > len).then_some(end)
}

/// A whole shared buffer covers its backing under every layout (a swizzle
/// permutes bytes inside it).
fn buffer_spans(
    lanes: WarpMask,
    (alloc, offset, len, space): (AllocId, u64, u64, Space),
    itemsize: u64,
    row_major: bool,
    shape: &[LaneValues],
    ranges: &[(LaneValues, LaneValues)],
) -> Result<Vec<(WarpMask, Spans)>, Beyond> {
    if shape.is_empty() || shape.len() != ranges.len() || len == 0 {
        return Ok(Vec::new());
    }
    let mut grouped = BTreeMap::<Spans, WarpMask>::new();
    let mut computed = BTreeMap::<Vec<i64>, Spans>::new();
    for lane in lanes.lanes() {
        // A range outside its shape: the checker reports that lane's range, the other lanes keep theirs.
        if shape.iter().zip(ranges).any(|(d, (lo, extent))| {
            let (d, lo, extent) = (d[lane], lo[lane], extent[lane]);
            extent <= 0 || lo < 0 || lo.saturating_add(extent) > d
        }) {
            continue;
        }
        let whole = shape.iter().zip(ranges).all(|(d, (lo, extent))| lo[lane] == 0 && extent[lane] == d[lane]);
        let spans = if space == Space::Shared && whole {
            vec![(alloc, ByteSpan::new(offset, len))]
        } else if row_major && itemsize > 0 {
            if let Some(end) = beyond(len, itemsize, shape, ranges, lane) {
                return Err(Beyond(lane, end));
            }
            let key = shape.iter().map(|d| d[lane]).chain(ranges.iter().flat_map(|(lo, e)| [lo[lane], e[lane]])).collect::<Vec<_>>();
            match computed.get(&key) {
                Some(spans) => spans.clone(),
                None => {
                    let Some(spans) = row_major_spans(alloc, offset, len, itemsize, shape, ranges, lane) else {
                        return Ok(Vec::new());
                    };
                    computed.insert(key, spans.clone());
                    spans
                }
            }
        } else {
            return Ok(Vec::new());
        };
        let mask = grouped.entry(spans).or_default();
        *mask = mask.or(WarpMask::lane(lane));
    }
    Ok(grouped.into_iter().map(|(spans, mask)| (mask, spans)).collect())
}

const MAX_LAYOUT_ELEMENTS: u64 = 1 << 20;

fn layout_spans(
    ctx: &mut ExecCtx<'_>,
    program: PredId,
    lanes: WarpMask,
    (alloc, offset, len): (AllocId, u64, u64),
    itemsize: u64,
    shape: &[LaneValues],
    ranges: &[(LaneValues, LaneValues)],
) -> Result<Vec<(WarpMask, Spans)>, ExecError> {
    if shape.is_empty() || shape.len() != ranges.len() || itemsize == 0 {
        return Ok(Vec::new());
    }
    let mut grouped = BTreeMap::<Spans, WarpMask>::new();
    let mut computed = BTreeMap::<Vec<i64>, Option<Spans>>::new();
    for lane in lanes.lanes() {
        if ranges.iter().any(|(_, extent)| extent[lane] == 0) {
            continue;
        }
        let key = shape.iter().map(|d| d[lane]).chain(ranges.iter().flat_map(|(lo, e)| [lo[lane], e[lane]])).collect::<Vec<_>>();
        let spans = match computed.get(&key) {
            Some(spans) => spans.clone(),
            None => {
                let region = (program, alloc, offset, len, itemsize, key.clone());
                let spans = match ctx.aux.layout_spans.get(&region) {
                    Some(spans) => spans.clone(),
                    None => {
                        let spans = layout_lane_spans(ctx, program, (alloc, offset, len), itemsize, &key, shape.len())?;
                        ctx.aux.layout_spans.insert(region, spans.clone());
                        spans
                    }
                };
                computed.insert(key, spans.clone());
                spans
            }
        };
        let Some(spans) = spans else { return Ok(Vec::new()) };
        let mask = grouped.entry(spans).or_default();
        *mask = mask.or(WarpMask::lane(lane));
    }
    Ok(grouped.into_iter().map(|(spans, mask)| (mask, spans)).collect())
}

fn layout_lane_spans(
    ctx: &mut ExecCtx<'_>,
    program: PredId,
    (alloc, offset, len): (AllocId, u64, u64),
    itemsize: u64,
    key: &[i64],
    rank: usize,
) -> Result<Option<Spans>, ExecError> {
    let (dims, bounds) = key.split_at(rank);
    let mut axes = Vec::with_capacity(rank);
    let mut count = 1u64;
    for (axis, &dim) in dims.iter().enumerate() {
        let (lo, extent) = (bounds[2 * axis], bounds[2 * axis + 1]);
        if dim < 0 || lo < 0 || extent <= 0 || lo + extent > dim {
            return Ok(None);
        }
        axes.push((dim as u64, lo as u64, extent as u64));
        count = count.saturating_mul(extent as u64);
    }
    if count > MAX_LAYOUT_ELEMENTS {
        return Ok(None);
    }
    let mut flats = Vec::with_capacity(count as usize);
    let mut index = vec![0u64; rank];
    for _ in 0..count {
        let mut flat = 0u64;
        for (axis, &(dim, lo, _)) in axes.iter().enumerate() {
            flat = flat * dim + lo + index[axis];
        }
        flats.push(flat);
        for axis in (0..rank).rev() {
            index[axis] += 1;
            if index[axis] < axes[axis].2 {
                break;
            }
            index[axis] = 0;
        }
    }
    let mut starts = run_layout(ctx, program, &flats)?.into_iter().map(|m| m.saturating_mul(itemsize)).collect::<Vec<_>>();
    starts.sort_unstable();
    starts.dedup();
    let mut spans: Vec<(u64, u64)> = Vec::new();
    for start in starts {
        if start.saturating_add(itemsize) > len {
            return Ok(None);
        }
        match spans.last_mut() {
            Some((_, end)) if *end == start => *end += itemsize,
            _ => spans.push((start, start + itemsize)),
        }
        if spans.len() > MAX_SPANS_PER_LANE {
            return Ok(None);
        }
    }
    Ok(Some(spans.into_iter().map(|(start, end)| (alloc, ByteSpan::new(offset + start, end - start))).collect()))
}

pub(super) fn run_layout(ctx: &mut ExecCtx<'_>, program: PredId, flats: &[u64]) -> Result<Vec<u64>, ExecError> {
    let mut out = Vec::with_capacity(flats.len());
    for chunk in flats.chunks(32) {
        let lanes = WarpMask(if chunk.len() == 32 { u32::MAX } else { (1u32 << chunk.len()) - 1 });
        let result = support::run_subprogram(ctx, program, lanes, |lane| chunk[lane], "layout program")?;
        out.extend((0..chunk.len()).map(|lane| support::lane_val(ctx, Operand::Reg(result), lane)));
    }
    Ok(out)
}

fn row_major_spans(
    alloc: AllocId,
    offset: u64,
    len: u64,
    itemsize: u64,
    shape: &[LaneValues],
    ranges: &[(LaneValues, LaneValues)],
    lane: usize,
) -> Option<Spans> {
    let rank = shape.len();
    let mut dims = Vec::with_capacity(rank);
    let mut lower = Vec::with_capacity(rank);
    let mut extents = Vec::with_capacity(rank);
    for (d, (lo, extent)) in shape.iter().zip(ranges) {
        let (d, lo, extent) = (u64::try_from(d[lane]).ok()?, u64::try_from(lo[lane]).ok()?, u64::try_from(extent[lane]).ok()?);
        if d == 0 || extent == 0 || lo.checked_add(extent)? > d {
            return None;
        }
        dims.push(d);
        lower.push(lo);
        extents.push(extent);
    }
    let mut strides = vec![1u64; rank];
    for axis in (0..rank - 1).rev() {
        strides[axis] = strides[axis + 1].checked_mul(dims[axis + 1])?;
    }
    let mut block_axis = rank - 1;
    while block_axis > 0 && lower[block_axis] == 0 && extents[block_axis] == dims[block_axis] {
        block_axis -= 1;
    }
    let block_bytes = extents[block_axis].checked_mul(strides[block_axis])?.checked_mul(itemsize)?;
    let blocks = extents[..block_axis].iter().try_fold(1u64, |n, &e| n.checked_mul(e))?;
    if blocks > MAX_SPANS_PER_LANE as u64 {
        return None;
    }
    let mut spans: Spans = Vec::with_capacity(blocks as usize);
    for ordinal in 0..blocks {
        let mut rest = ordinal;
        let mut element = lower[block_axis].checked_mul(strides[block_axis])?;
        for axis in (0..block_axis).rev() {
            let coordinate = lower[axis] + rest % extents[axis];
            rest /= extents[axis];
            element = element.checked_add(coordinate.checked_mul(strides[axis])?)?;
        }
        let byte = element.checked_mul(itemsize)?;
        if byte.checked_add(block_bytes)? > len {
            return None;
        }
        let start = offset + byte;
        match spans.last_mut() {
            Some((_, last)) if last.start + last.len == start => last.len += block_bytes,
            _ => spans.push((alloc, ByteSpan::new(start, block_bytes))),
        }
    }
    Some(spans)
}

fn decode(ctx: &ExecCtx<'_>, alloc: AllocId, offset: u64, lanes: WarpMask) -> Result<TensorMapDesc, ExecError> {
    let mut bytes = [0u8; TensorMapDesc::BYTES];
    ctx.arena.read_raw_into(alloc, ByteSpan::new(offset, TensorMapDesc::BYTES as u64), &mut bytes);
    TensorMapDesc::decode(&bytes)
        .map_err(|e| support::err(ctx, ExecErrorKind::BadAddress, lanes, format!("TensorMap permission: {e:?}")))
}

/// A read box owns only its intersection with the map: TMA zero-fills the
/// rest.
fn tensor_map(
    ctx: &ExecCtx<'_>,
    desc: &TensorMapDesc,
    kind: PermKind,
    name: &str,
    lanes: WarpMask,
    shape: &mut Vec<LaneValues>,
    ranges: &mut Vec<(LaneValues, LaneValues)>,
    event: &mut PermissionEvent,
) -> Result<(), ExecError> {
    let rank = desc.rank as usize;
    let dims = &desc.global_dim[..rank];
    let elem_bits = desc.elem.map_or(0, |e| e.bits() as u64);
    let strides: Vec<u64> = (0..rank).map(|axis| if axis == 0 { elem_bits / 8 } else { desc.global_stride[axis - 1] }).collect();
    let (backing_len, injective) = desc
        .global_footprint()
        .map_err(|e| support::err(ctx, ExecErrorKind::BadAddress, lanes, format!("TensorMap permission: {e:?}")))?;
    let first = lanes.first().expect("active lanes");
    let backing = support::resolve(ctx, AddrSpace::Global, desc.global_address, first, backing_len)?;
    event.view = vec![(lanes, backing.alloc, ByteSpan::new(backing.offset, backing_len))];
    if kind != PermKind::Read && !injective {
        event.error = Some(format!("{kind:?} permission on TensorMap '{name}', whose global strides alias distinct coordinates"));
        return Ok(());
    }
    *shape = dims.iter().map(|&d| [d as i64; 32]).collect();
    if ranges.is_empty() {
        *ranges = dims.iter().map(|&d| ([0; 32], [d as i64; 32])).collect();
        event.spans = vec![(lanes, vec![(backing.alloc, ByteSpan::new(backing.offset, backing_len))])];
        return Ok(());
    }
    if ranges.len() != rank {
        event.error = Some(format!(
            "TensorMap permission rank {} disagrees with TensorMap image rank {rank}",
            ranges.len()
        ));
        return Ok(());
    }
    if kind == PermKind::Read {
        for lane in lanes.lanes() {
            for (axis, (lo, extent)) in ranges.iter_mut().enumerate() {
                if extent[lane] < 0 {
                    event.error = Some("TensorMap permission extent is negative".into());
                    return Ok(());
                }
                let bound = dims[axis] as i64;
                let (l, h) = (lo[lane].clamp(0, bound), lo[lane].saturating_add(extent[lane]).clamp(0, bound));
                lo[lane] = l;
                extent[lane] = h - l;
            }
        }
    }
    let mut grouped = BTreeMap::<Spans, WarpMask>::new();
    for lane in lanes.lanes() {
        let mut lower = Vec::with_capacity(rank);
        let mut extents = Vec::with_capacity(rank);
        for (axis, (lo, extent)) in ranges.iter().enumerate() {
            let (Ok(l), Ok(e)) = (u64::try_from(lo[lane]), u64::try_from(extent[lane])) else {
                event.error = Some(format!("TensorMap permission range on dimension {axis} is negative"));
                return Ok(());
            };
            if l.saturating_add(e) > dims[axis] {
                event.error = Some(format!("TensorMap permission range [{l}, {}) on dimension {axis} is outside [0, {})", l.saturating_add(e), dims[axis]));
                return Ok(());
            }
            lower.push(l);
            extents.push(e);
        }
        if extents.contains(&0) {
            continue;
        }
        let Some(spans) = map_region(backing.alloc, backing.offset, &strides, elem_bits, &lower, &extents) else {
            // Without exact bytes accesses fail closed on physical evidence.
            return Ok(());
        };
        let mask = grouped.entry(spans).or_default();
        *mask = mask.or(WarpMask::lane(lane));
    }
    event.spans = grouped.into_iter().map(|(spans, mask)| (mask, spans)).collect();
    Ok(())
}

pub(super) fn map_region(alloc: AllocId, base: u64, strides: &[u64], elem_bits: u64, lower: &[u64], extents: &[u64]) -> Option<Spans> {
    let (inner_bits, row_bits) = (lower[0] * elem_bits, extents[0] * elem_bits);
    if inner_bits % 8 != 0 || row_bits % 8 != 0 {
        return None;
    }
    let rows = extents[1..].iter().try_fold(1u64, |n, &e| n.checked_mul(e))?;
    if rows > MAX_SPANS_PER_LANE as u64 {
        return None;
    }
    let mut spans: Spans = Vec::new();
    for ordinal in 0..rows {
        let mut rest = ordinal;
        let mut offset = inner_bits / 8;
        for axis in 1..lower.len() {
            let coordinate = lower[axis] + rest % extents[axis];
            rest /= extents[axis];
            offset = offset.checked_add(coordinate.checked_mul(strides[axis])?)?;
        }
        let start = base + offset;
        match spans.last_mut() {
            Some((_, last)) if last.start + last.len == start => last.len += row_bits / 8,
            _ => spans.push((alloc, ByteSpan::new(start, row_bits / 8))),
        }
    }
    Some(spans)
}
