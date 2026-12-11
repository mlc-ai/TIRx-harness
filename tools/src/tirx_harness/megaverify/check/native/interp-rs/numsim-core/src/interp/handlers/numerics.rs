//! Reads a reference Task's take and give permissions in logical order (see `crate::numerics`).

use super::marker::{map_region, run_layout};
use crate::arena::addr::{tmem_byte_offset, TMEM_COLS, TMEM_LANES};
use crate::arena::{AllocId, ByteSpan};
use crate::interp::{BufBinding, ExecCtx};
use crate::semantics::TensorMapDesc;
use crate::dtype::Dtype;
use crate::numerics::{read, Gather, Local, NumericRecord, Open, Shared};
use crate::observe::{MarkerEvent, PermissionEvent};
use crate::program::{MarkerKind, PermDecl, PermKind, PermSource};
use crate::value::WarpMask;
use std::collections::BTreeMap;

const MAX_ELEMENTS: u64 = 1 << 24;

struct Region {
    lower: Vec<i64>,
    extent: Vec<i64>,
    itemsize: u32,
    /// The element type when the declaration does not name it (a TensorMap's).
    dtype: Option<String>,
    gather: Gather,
}

fn dtype_name(d: Dtype) -> String {
    match d {
        Dtype::U8 => "uint8", Dtype::U16 => "uint16", Dtype::U32 => "uint32", Dtype::U64 => "uint64",
        Dtype::S8 => "int8", Dtype::S16 => "int16", Dtype::S32 => "int32", Dtype::S64 => "int64",
        Dtype::F16 => "float16", Dtype::BF16 => "bfloat16", Dtype::F32 | Dtype::TF32 => "float32",
        Dtype::F64 => "float64", Dtype::E4M3 => "float8_e4m3fn", Dtype::E5M2 => "float8_e5m2",
        Dtype::UE8M0 => "float8_e8m0fnu",
        other => return format!("{other:?}"),
    }
    .to_string()
}

fn push(gather: &mut Gather, alloc: AllocId, start: u64, len: u64) {
    if let Some((a, s)) = gather.last_mut() {
        if *a == alloc && s.start + s.len == start {
            s.len += len;
            return;
        }
    }
    gather.push((alloc, ByteSpan::new(start, len)));
}

fn region(ctx: &mut ExecCtx<'_>, p: &PermissionEvent, decl: &PermDecl, lane: usize) -> Result<Region, String> {
    let ranges: Vec<(i64, i64)> = p.ranges.iter().map(|(lo, extent)| (lo[lane], extent[lane])).collect();
    if ranges.iter().any(|&(lo, extent)| lo < 0 || extent < 0) {
        return Err(format!("{}: a negative range", decl.buffer));
    }
    let ctas = p.ctas.map(|(first, end)| (first[lane], end[lane]));
    let ranks: Vec<Option<usize>> = match ctas {
        Some((first, end)) if first >= 0 && end > first => (first..end).map(|r| Some(r as usize)).collect(),
        Some(_) => return Err(format!("{}: an empty CTA range", decl.buffer)),
        None => vec![None],
    };
    let (mut lower, mut extent) = match ctas {
        Some((first, end)) => (vec![first], vec![end - first]),
        None => (Vec::new(), Vec::new()),
    };
    let mut gather = Gather::new();
    match &decl.source {
        PermSource::Tmem => {
            let (rows, cols) = match ranges[..] {
                [cols] => ((0, TMEM_LANES as i64), cols),
                [rows, cols] => (rows, cols),
                _ => return Err("a TMEM region is a column interval or a rectangle".into()),
            };
            if rows.0 + rows.1 > TMEM_LANES as i64 || cols.0 + cols.1 > TMEM_COLS as i64 {
                return Err("a TMEM region outside Tensor Memory".into());
            }
            lower.extend([rows.0, cols.0]);
            extent.extend([rows.1, cols.1]);
            for rank in &ranks {
                let alloc = match rank {
                    Some(r) => *ctx.cta.cluster_tmem.get(*r).ok_or("a CTA outside the cluster")?,
                    None => ctx.cta.tmem,
                };
                for row in rows.0..rows.0 + rows.1 {
                    push(&mut gather, alloc, tmem_byte_offset(row as u32, cols.0 as u32), cols.1 as u64 * 4);
                }
            }
            Ok(Region { lower, extent, itemsize: 4, dtype: None, gather })
        }
        PermSource::Buffer { itemsize, row_major, layout, .. } | PermSource::Pointer { itemsize, row_major, layout, .. } => {
            let itemsize = *itemsize as u64;
            let Some(&(_, alloc, view)) = p.view.iter().find(|(mask, ..)| mask.contains(lane)) else {
                return Err(format!("{}: no bytes", decl.buffer));
            };
            let shape: Vec<i64> = p.shape.iter().map(|d| d[lane]).collect();
            if itemsize == 0 || shape.len() != ranges.len() || shape.iter().zip(&ranges).any(|(&d, &(lo, e))| lo + e > d) {
                return Err(format!("{}: a range outside its shape", decl.buffer));
            }
            let count = ranges.iter().map(|&(_, e)| e as u64).product::<u64>();
            if count > MAX_ELEMENTS {
                return Err(format!("{}: {count} elements, more than read", decl.buffer));
            }
            lower.extend(ranges.iter().map(|&(lo, _)| lo));
            extent.extend(ranges.iter().map(|&(_, e)| e));
            let rank = shape.len();
            let mut flats = Vec::with_capacity(count as usize);
            let mut index = vec![0i64; rank];
            for _ in 0..count {
                let mut flat = 0u64;
                for axis in 0..rank {
                    flat = flat * shape[axis] as u64 + (ranges[axis].0 + index[axis]) as u64;
                }
                flats.push(flat);
                for axis in (0..rank).rev() {
                    index[axis] += 1;
                    if index[axis] < ranges[axis].1 {
                        break;
                    }
                    index[axis] = 0;
                }
            }
            let offsets = match layout {
                Some(program) => run_layout(ctx, *program, &flats).map_err(|e| e.message)?,
                None if *row_major => flats,
                None => return Err(format!("{}: no element layout", decl.buffer)),
            };
            for rank in &ranks {
                let alloc = match rank {
                    Some(r) if alloc == ctx.cta.smem => *ctx.cta.cluster_smem.get(*r).ok_or("a CTA outside the cluster")?,
                    Some(_) => return Err(format!("{}: ctas= on memory outside the CTA's shared memory", decl.buffer)),
                    None => alloc,
                };
                for &offset in &offsets {
                    push(&mut gather, alloc, view.start + offset * itemsize, itemsize);
                }
            }
            Ok(Region { lower, extent, itemsize: itemsize as u32, dtype: None, gather })
        }
        // TMA coordinates, innermost first: the values are returned outermost first.
        PermSource::TensorMap { buf } => {
            let BufBinding::View(v) = ctx.buffers[buf.0 as usize] else {
                return Err(format!("{}: not a bound TensorMap", decl.buffer));
            };
            let mut bytes = [0u8; TensorMapDesc::BYTES];
            ctx.arena.read_raw_into(v.alloc, ByteSpan::new(v.offset, TensorMapDesc::BYTES as u64), &mut bytes);
            let desc = TensorMapDesc::decode(&bytes).map_err(|e| format!("{}: {e:?}", decl.buffer))?;
            let elem = desc.elem.ok_or_else(|| format!("{}: no element type", decl.buffer))?;
            let bits = elem.bits() as u64;
            let rank = desc.rank as usize;
            if bits % 8 != 0 || ctas.is_some() || ranges.len() != rank {
                return Err(format!("{}: a TensorMap region of {bits}-bit elements is not read", decl.buffer));
            }
            let Some(&(_, alloc, backing)) = p.view.iter().find(|(mask, ..)| mask.contains(lane)) else {
                return Err(format!("{}: no bytes", decl.buffer));
            };
            let strides: Vec<u64> = (0..rank).map(|a| if a == 0 { bits / 8 } else { desc.global_stride[a - 1] }).collect();
            let lower: Vec<u64> = ranges.iter().map(|&(lo, _)| lo as u64).collect();
            let extents: Vec<u64> = ranges.iter().map(|&(_, e)| e as u64).collect();
            let gather = if extents.contains(&0) {
                Gather::new()
            } else {
                map_region(alloc, backing.start, &strides, bits, &lower, &extents)
                    .ok_or_else(|| format!("{}: too many rows to read", decl.buffer))?
            };
            Ok(Region {
                lower: ranges.iter().rev().map(|&(lo, _)| lo).collect(),
                extent: ranges.iter().rev().map(|&(_, e)| e).collect(),
                itemsize: (bits / 8) as u32,
                dtype: Some(dtype_name(elem)),
                gather,
            })
        }
        other => Err(format!("{}: {other:?} regions are not read", decl.buffer)),
    }
}

/// `region`, remembered by the permission and the operands it was evaluated from.
fn cached(ctx: &mut ExecCtx<'_>, state: &mut Local, p: &PermissionEvent, decl: &PermDecl, lane: usize) -> Result<Region, String> {
    let view = p.view.iter().find(|(mask, ..)| mask.contains(lane)).map_or((-1, -1), |(_, a, s)| (a.0 as i64, s.start as i64));
    let key: Vec<i64> = [p.perm.0 as i64, ctx.cta.smem.0 as i64, ctx.cta.tmem.0 as i64, view.0, view.1]
        .into_iter()
        .chain(p.shape.iter().map(|d| d[lane]))
        .chain([-1])
        .chain(p.ranges.iter().flat_map(|(lo, e)| [lo[lane], e[lane]]))
        .chain([-1])
        .chain(p.ctas.iter().flat_map(|(a, b)| [a[lane], b[lane]]))
        .collect();
    if let Some((lower, extent, itemsize, dtype, gather)) = state.regions.get(&key) {
        return Ok(Region { lower: lower.clone(), extent: extent.clone(), itemsize: *itemsize, dtype: dtype.clone(), gather: gather.clone() });
    }
    let r = region(ctx, p, decl, lane)?;
    state.regions.insert(key, (r.lower.clone(), r.extent.clone(), r.itemsize, r.dtype.clone(), r.gather.clone()));
    Ok(r)
}

/// The lanes of `p` grouped by the region they name.
fn groups(p: &PermissionEvent) -> Vec<(WarpMask, usize)> {
    let mut out = BTreeMap::<Vec<i64>, (WarpMask, usize)>::new();
    for lane in p.lanes.lanes() {
        let view = p.view.iter().find(|(mask, ..)| mask.contains(lane)).map_or((-1, -1), |(_, a, s)| (a.0 as i64, s.start as i64));
        let key = p.shape.iter().map(|d| d[lane])
            .chain(p.ranges.iter().flat_map(|(lo, e)| [lo[lane], e[lane]]))
            .chain(p.ctas.iter().flat_map(|(a, b)| [a[lane], b[lane]]))
            .chain([view.0, view.1])
            .collect();
        let entry = out.entry(key).or_insert((WarpMask(0), lane));
        entry.0 = entry.0.or(WarpMask::lane(lane));
    }
    out.into_values().collect()
}

pub(super) fn marker(ctx: &mut ExecCtx<'_>, shared: &Shared, event: &MarkerEvent) {
    let mut local = std::mem::take(&mut ctx.aux.numerics_local);
    marker_with(ctx, shared, &mut local, event);
    ctx.aux.numerics_local = local;
}

fn marker_with(ctx: &mut ExecCtx<'_>, shared: &Shared, local: &mut Local, event: &MarkerEvent) {
    let program = ctx.program;
    let Some(decl) = program.markers.get(event.marker.0 as usize) else { return };
    let warp = ctx.warp.id.0;
    let cluster = ctx.cta.cluster;
    let take = match decl.kind {
        MarkerKind::TaskEnter => {
            match decl.task.as_ref().filter(|t| !t.reference.is_empty()) {
                Some(t) => {
                    let lane = ctx.warp.active.first().unwrap_or(0);
                    let key = (t.name.clone(), event.values.iter().map(|v| v[lane]).collect::<Vec<_>>());
                    match local.open.get_mut(&warp) {
                        Some(open) if open.key == key => open.active = true,
                        _ => {
                            let open = Open {
                                task: event.marker.0,
                                item: event.values.clone(),
                                key,
                                active: true,
                                ordinal: 0,
                                counts: Default::default(),
                            };
                            local.open.insert(warp, open);
                        }
                    }
                }
                None => {
                    local.open.remove(&warp);
                }
            }
            return;
        }
        MarkerKind::TaskExit => {
            if let Some(open) = local.open.get_mut(&warp) {
                open.active = false;
            }
            return;
        }
        MarkerKind::Take => true,
        MarkerKind::Give => false,
        _ => return,
    };
    if take {
        let mut taken = Vec::new();
        for p in &event.permissions {
            if !p.spans.is_empty() {
                taken.extend(p.spans.iter().flat_map(|(_, spans)| spans.iter().copied()));
            } else if let Some(perm) = program.permissions.get(p.perm.0 as usize) {
                for (_, lane) in groups(p) {
                    if let Ok(r) = cached(ctx, local, p, perm, lane) {
                        taken.extend(r.gather);
                    }
                }
            }
        }
        shared.taken(ctx.arena, cluster, &taken);
    }
    let Some(open) = local.open.get_mut(&warp).filter(|open| open.active) else { return };
    let ordinal = open.ordinal;
    open.ordinal += 1;
    let counter = open.counts.entry(event.marker.0).or_insert(0);
    let count = *counter;
    *counter += 1;
    let (task, items) = (open.task, open.item.clone());
    for (index, p) in event.permissions.iter().enumerate() {
        let Some(perm) = program.permissions.get(p.perm.0 as usize) else { continue };
        // A give's read-only bytes are not its output.
        if !take && perm.kind == PermKind::Read {
            continue;
        }
        let groups = groups(p);
        let Some(&(_, first)) = groups.first() else { continue };
        let mut record = NumericRecord {
            kernel: ctx.aux.kernel,
            cta: ctx.cta.id.0,
            warp,
            task,
            item: items.iter().map(|v| v[first]).collect(),
            link: event.marker.0,
            give: !take,
            held: false,
            count,
            ordinal,
            index: index as u32,
            perm: p.perm.0,
            lanes: groups.iter().fold(0, |m, (lanes, _)| m | lanes.0),
            boxes: Vec::with_capacity(groups.len()),
            itemsize: 0,
            dtype: None,
            data: Err(String::new()),
        };
        let mut gather = Gather::new();
        let mut unread = None;
        for &(_, lane) in &groups {
            match cached(ctx, local, p, perm, lane) {
                Err(reason) => {
                    unread = Some(reason);
                    break;
                }
                Ok(r) => {
                    // A box that continues the previous one along the first axis extends it (row-major order holds).
                    match record.boxes.last_mut() {
                        Some((lower, extent))
                            if !lower.is_empty()
                                && lower[1..] == r.lower[1..]
                                && extent[1..] == r.extent[1..]
                                && lower[0] + extent[0] == r.lower[0] =>
                        {
                            extent[0] += r.extent[0];
                        }
                        _ => record.boxes.push((r.lower, r.extent)),
                    }
                    record.itemsize = r.itemsize;
                    record.dtype = r.dtype;
                    gather.extend(r.gather);
                }
            }
        }
        match (unread, gather.first()) {
            (Some(reason), _) => {
                record.data = Err(reason);
                shared.record(record);
            }
            (None, Some(&(alloc, _))) if !take => {
                shared.stripe(ctx.arena, cluster, alloc).lock().expect("numerics lock").defer(record, gather);
            }
            (None, first) => {
                if let (Some(&(alloc, _)), false) = (first, perm.kind == PermKind::Read) {
                    let held = NumericRecord { held: true, ..record.clone() };
                    shared.stripe(ctx.arena, cluster, alloc).lock().expect("numerics lock").defer(held, gather.clone());
                }
                record.data = Ok(read(ctx.arena, &gather));
                shared.record(record);
            }
        }
    }
}
