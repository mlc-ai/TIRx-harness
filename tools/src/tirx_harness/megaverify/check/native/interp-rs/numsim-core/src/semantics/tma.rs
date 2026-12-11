use super::{OpError, OpResult, TensorMapDesc, TmaBitFragment, TmaFill, TmaPlan, TmaPlanDir};
use crate::arena::ByteSpan;
use crate::dtype::Dtype;
use crate::program::{TmaMode, TmapField};
use numsim_oplib::tma::{
    plan_gather4_g2s, plan_im2col_g2s, plan_im2col_s2g, plan_scatter4_s2g, plan_tiled_g2s, plan_tiled_s2g, table_code,
    table_entry, ByteRun, Fp4SharedLayout, G2sPlan, Im2colMode, S2gPlan, SwizzleAtomicity, TensorMapElementType,
    TensorMapFillMode, TensorMapIm2col, TensorMapImage, TensorMapLayout, INTERLEAVE_LAYOUTS,
    TENSOR_MAP_DESCRIPTOR_BYTES,
};

/// Reserved descriptor-tail byte that carries `l2_promotion`: the image has
/// no such field, and its decoder ignores the tail.
pub(crate) const L2_PROMOTION_BYTE: usize = TENSOR_MAP_DESCRIPTOR_BYTES - 1;

/// Lookups take the first matching row, so `E5M2` (moved as untyped bytes,
/// `CU_TENSOR_MAP_DATA_TYPE_UINT8`) encodes as `U8` and decodes as `U8`.
const ELEM_TYPES: [(Dtype, bool, bool, TensorMapElementType, Option<Fp4SharedLayout>); 22] = {
    use Dtype as D;
    use TensorMapElementType as E;
    [
        (D::Pred, false, false, E::Bool, None),
        (D::U8, false, false, E::U8, None),
        (D::S8, false, false, E::I8, None),
        (D::E4M3, false, false, E::Float8E4M3Fn, None),
        (D::E5M2, false, false, E::U8, None),
        (D::UE8M0, false, false, E::Float8E8M0Fnu, None),
        (D::S16, false, false, E::I16, None),
        (D::U16, false, false, E::U16, None),
        (D::F16, false, false, E::F16, None),
        (D::BF16, false, false, E::Bf16, None),
        (D::S32, false, false, E::I32, None),
        (D::U32, false, false, E::U32, None),
        (D::F32, false, false, E::F32, None),
        (D::TF32, false, false, E::Tf32, None),
        (D::F64, false, false, E::F64, None),
        (D::S64, false, false, E::I64, None),
        (D::U64, false, false, E::U64, None),
        (D::E2M1, false, false, E::Float4E2M1Fn, Some(Fp4SharedLayout::Align8Packed)),
        (D::E2M1, true, false, E::Float4E2M1Fn, Some(Fp4SharedLayout::Align16Padded)),
        (D::U6, false, false, E::U6, None),
        (D::F32, false, true, E::F32Ftz, None),
        (D::TF32, false, true, E::Tf32Ftz, None),
    ]
};

fn elem_to_image(desc: &TensorMapDesc) -> OpResult<(TensorMapElementType, Option<Fp4SharedLayout>)> {
    let Some(elem) = desc.elem else {
        return Err(OpError::invalid("TensorMap has no element type"));
    };
    if desc.fp4_padded && elem != Dtype::E2M1 {
        return Err(OpError::invalid("TensorMap fp4_padded requires elem E2M1"));
    }
    match ELEM_TYPES.iter().find(|row| (row.0, row.1, row.2) == (elem, desc.fp4_padded, desc.elem_ftz)) {
        Some(row) => Ok((row.3, row.4)),
        None if desc.elem_ftz => {
            Err(OpError::invalid(format!("TensorMap elem_ftz requires elem F32 or TF32, not {elem:?}")))
        }
        None => Err(OpError::unsupported(format!("TensorMap element type {elem:?} has no CUtensorMap data type"))),
    }
}

fn elem_from_image(elem: TensorMapElementType, fp4: Option<Fp4SharedLayout>) -> OpResult<(Dtype, bool, bool)> {
    match ELEM_TYPES.iter().find(|row| (row.3, row.4) == (elem, fp4)) {
        Some(row) => Ok((row.0, row.1, row.2)),
        None => Err(OpError::unsupported(format!(
            "TensorMap element type {elem} (shared layout {fp4:?}) is not representable as a Dtype"
        ))),
    }
}

const SWIZZLE_CODES: [(Option<usize>, SwizzleAtomicity); 8] = [
    (None, SwizzleAtomicity::B16),
    (Some(32), SwizzleAtomicity::B16),
    (Some(64), SwizzleAtomicity::B16),
    (Some(128), SwizzleAtomicity::B16),
    (Some(128), SwizzleAtomicity::B32),
    (Some(128), SwizzleAtomicity::B32Flip8),
    (Some(128), SwizzleAtomicity::B64),
    (Some(96), SwizzleAtomicity::B16),
];

fn swizzle_to_image(desc: &TensorMapDesc) -> OpResult<(Option<usize>, SwizzleAtomicity)> {
    let (bytes, implied) = table_entry(&SWIZZLE_CODES, u64::from(desc.swizzle))
        .ok_or_else(|| OpError::invalid(format!("TensorMap swizzle code {} is invalid", desc.swizzle)))?;
    if desc.swizzle_atomicity == 0 {
        return Ok((bytes, implied));
    }
    let explicit = SwizzleAtomicity::from_code(u64::from(desc.swizzle_atomicity)).ok_or_else(|| {
        OpError::invalid(format!("TensorMap swizzle atomicity code {} is invalid", desc.swizzle_atomicity))
    })?;
    if (4..=6).contains(&desc.swizzle) && explicit != implied {
        return Err(OpError::invalid(format!(
            "TensorMap swizzle code {} conflicts with swizzle_atomicity {}",
            desc.swizzle, desc.swizzle_atomicity
        )));
    }
    Ok((bytes, explicit))
}

fn swizzle_from_image(bytes: Option<usize>, atomicity: SwizzleAtomicity) -> OpResult<(u8, u8)> {
    if let Some(code) = table_code(&SWIZZLE_CODES, &(bytes, atomicity)) {
        return Ok((code, 0));
    }
    let width = table_code(&SWIZZLE_CODES, &(bytes, SwizzleAtomicity::B16)).ok_or_else(|| {
        OpError::invalid(format!("TensorMap swizzle {}B has no code", bytes.unwrap_or_default()))
    })?;
    Ok((width, atomicity.code()))
}

/// No range validation: `TensorMapImage::encode` and `materialize` own it.
fn desc_to_image(desc: &TensorMapDesc) -> OpResult<TensorMapImage> {
    let rank = usize::from(desc.rank);
    if !(1..=5).contains(&rank) {
        return Err(OpError::invalid(format!(
            "TensorMap rank must be in 1..=5, got {rank}"
        )));
    }
    let (element_type, fp4_shared_layout) = elem_to_image(desc)?;
    let (swizzle_bytes, swizzle_atomicity) = swizzle_to_image(desc)?;
    let fill_mode = TensorMapFillMode::from_code(u64::from(desc.oob_fill))
        .ok_or_else(|| OpError::invalid(format!("TensorMap OOB fill code {} is invalid", desc.oob_fill)))?;
    if desc.global_stride[4] != 0 {
        return Err(OpError::invalid(
            "TensorMap global_stride[4] must be zero (strides cover dims 1..5)",
        ));
    }
    let to_usize = |value: u64, what: &str| {
        usize::try_from(value).map_err(|_| OpError::invalid(format!("TensorMap {what} {value} does not fit usize")))
    };
    let unused_one = |axis: usize, value: u64| if axis >= rank && value == 0 { 1 } else { value };
    let mut physical_global_shape = [1_usize; 5];
    let mut box_shape = [1_usize; 5];
    let mut element_strides = [1_usize; 5];
    for axis in 0..5 {
        physical_global_shape[axis] =
            to_usize(unused_one(axis, desc.global_dim[axis]), "global dimension")?;
        box_shape[axis] = to_usize(
            unused_one(axis, u64::from(desc.box_dim[axis])),
            "box dimension",
        )?;
        element_strides[axis] = to_usize(
            unused_one(axis, u64::from(desc.element_stride[axis])),
            "element stride",
        )?;
    }
    let mut physical_global_strides = [0_usize; 4];
    for (axis, stride) in physical_global_strides.iter_mut().enumerate() {
        *stride = to_usize(desc.global_stride[axis], "global stride")?;
    }
    Ok(TensorMapImage {
        global_address: desc.global_address,
        rank,
        physical_global_shape,
        physical_global_strides,
        box_shape,
        element_strides,
        element_type,
        interleave_bytes: table_entry(&INTERLEAVE_LAYOUTS, u64::from(desc.interleave))
            .ok_or_else(|| OpError::invalid(format!("TensorMap interleave code {} is invalid", desc.interleave)))?,
        fp4_shared_layout,
        swizzle_bytes,
        swizzle_atomicity,
        fill_mode,
        im2col: desc.im2col,
    })
}

fn image_to_desc(image: &TensorMapImage, l2_promotion: u8) -> OpResult<TensorMapDesc> {
    let rank = u8::try_from(image.rank).map_err(|_| OpError::invalid("TensorMap rank overflow"))?;
    let (swizzle, swizzle_atomicity) =
        swizzle_from_image(image.swizzle_bytes, image.swizzle_atomicity)?;
    let (elem, fp4_padded, elem_ftz) = elem_from_image(image.element_type, image.fp4_shared_layout)?;
    let mut desc = TensorMapDesc {
        global_address: image.global_address,
        rank,
        elem: Some(elem),
        elem_ftz,
        interleave: table_code(&INTERLEAVE_LAYOUTS, &image.interleave_bytes).ok_or_else(|| {
            OpError::invalid(format!("TensorMap interleave {}B has no code", image.interleave_bytes.unwrap_or_default()))
        })?,
        swizzle,
        swizzle_atomicity,
        l2_promotion,
        oob_fill: image.fill_mode.code(),
        fp4_padded,
        im2col: image.im2col,
        ..TensorMapDesc::default()
    };
    for axis in 0..5 {
        desc.global_dim[axis] = image.physical_global_shape[axis] as u64;
        desc.box_dim[axis] = u32::try_from(image.box_shape[axis])
            .map_err(|_| OpError::invalid("TensorMap box dimension overflow"))?;
        desc.element_stride[axis] = u32::try_from(image.element_strides[axis])
            .map_err(|_| OpError::invalid("TensorMap element stride overflow"))?;
    }
    for axis in 0..4 {
        desc.global_stride[axis] = image.physical_global_strides[axis] as u64;
    }
    Ok(desc)
}

pub(super) fn try_encode(desc: &TensorMapDesc) -> OpResult<[u8; 128]> {
    let image = desc_to_image(desc)?;
    let mut bytes = [0_u8; 128];
    image.write_descriptor(&mut bytes)?;
    bytes[L2_PROMOTION_BYTE] = desc.l2_promotion;
    Ok(bytes)
}

pub(super) fn encode(desc: &TensorMapDesc) -> [u8; 128] {
    try_encode(desc).unwrap_or([0; 128])
}

pub(super) fn decode(bytes: &[u8; 128]) -> OpResult<TensorMapDesc> {
    let image = TensorMapImage::decode_descriptor(bytes)?;
    image_to_desc(&image, bytes[L2_PROMOTION_BYTE])
}

/// Cross-field legality is checked when the map is next encoded or planned.
pub(super) fn replace(
    desc: &mut TensorMapDesc,
    field: TmapField,
    ord: Option<u8>,
    value: u64,
) -> OpResult {
    let mut image = desc_to_image(desc)?;
    image.replace_field(field, ord.map(usize::from), value)?;
    *desc = image_to_desc(&image, desc.l2_promotion)?;
    Ok(())
}

pub(super) fn global_footprint(desc: &TensorMapDesc) -> OpResult<(u64, bool)> {
    let image = desc_to_image(desc)?;
    let rank = image.rank;
    let inner_bits = image.interleave_bytes.map_or(image.element_type.bits(), |bytes| bytes * 8);
    let (span, injective) = numsim_oplib::tma::global_footprint(
        &image.physical_global_shape[..rank],
        &image.physical_global_strides[..rank - 1],
        inner_bits,
    )?;
    Ok((span as u64, injective))
}

/// PTX: bytes a TMA `.override::global_address` operand must have accessible
/// from it.
pub(super) const TMA_OVERRIDE_WINDOW_BYTES: u64 = 128 * 1024;

pub(super) fn apply_overrides(
    desc: &mut TensorMapDesc,
    overrides: &[(TmapField, Option<u8>, u64)],
    coords: &[i64],
    accessible: &dyn Fn(u64, u64) -> bool,
) -> OpResult {
    let mut dims: Vec<(u8, u64)> = Vec::new();
    let mut lowers: Vec<(u8, u64)> = Vec::new();
    let mut upper: Option<u64> = None;
    for &(field, ord, value) in overrides {
        if field == TmapField::GlobalAddress && !accessible(value, TMA_OVERRIDE_WINDOW_BYTES) {
            return Err(OpError::invalid(format!(
                "TMA override address {value:#x} requires 128 KiB of accessible memory"
            )));
        }
        match field {
            TmapField::GlobalDim => dims.push((ord.ok_or_else(|| OpError::invalid("GlobalDim override needs an ordinal"))?, value)),
            TmapField::GlobalStride => {
                lowers.push((ord.ok_or_else(|| OpError::invalid("GlobalStride override needs an ordinal"))?, value))
            }
            TmapField::GlobalStrideUpper => {
                if ord.is_some() || upper.replace(value).is_some() {
                    return Err(OpError::invalid("GlobalStrideUpper: exactly one, without an ordinal"));
                }
            }
            _ => replace(desc, field, ord, value)?,
        }
    }
    if dims.is_empty() && lowers.is_empty() && upper.is_none() {
        return Ok(());
    }
    dims.sort_unstable();
    lowers.sort_unstable();
    let ordered = |v: &[(u8, u64)]| v.iter().enumerate().all(|(i, (o, _))| usize::from(*o) == i);
    if !ordered(&dims) || !ordered(&lowers) {
        return Err(OpError::invalid("TMA override ordinals must be 0..rank without gaps or repeats"));
    }
    let rank = usize::from(desc.rank);
    let mut image = desc_to_image(desc)?;
    let as_i64 = |v: u64| i64::try_from(v).map_err(|_| OpError::invalid("TMA override operand out of range"));
    let dims = dims.iter().map(|&(_, v)| as_i64(v)).collect::<OpResult<Vec<_>>>()?;
    let lowers = lowers.iter().map(|&(_, v)| as_i64(v)).collect::<OpResult<Vec<_>>>()?;
    if !dims.is_empty() && coords.iter().any(|&c| c != 0) {
        return Err(OpError::invalid("TMA attribute override requires zero coordinates"));
    }
    let zeros = vec![0i64; rank];
    image.apply_overrides(rank, &dims, &lowers, as_i64(upper.unwrap_or(0))?, &zeros)?;
    *desc = image_to_desc(&image, desc.l2_promotion)?;
    Ok(())
}

fn push_span(spans: &mut Vec<ByteSpan>, start: u64, len: u64) {
    if len == 0 {
        return;
    }
    if let Some(last) = spans.last_mut() {
        if last.end() == start {
            last.len += len;
            return;
        }
    }
    spans.push(ByteSpan::new(start, len));
}

fn offset(base: u64, delta: usize, what: &str) -> OpResult<u64> {
    u64::try_from(delta)
        .ok()
        .and_then(|delta| base.checked_add(delta))
        .ok_or_else(|| OpError::invalid(format!("TMA {what} address overflow")))
}

fn pair_runs(
    primary: &[ByteRun],
    primary_base: u64,
    secondary: &[ByteRun],
    secondary_base: u64,
) -> OpResult<(Vec<ByteSpan>, Vec<ByteSpan>, Vec<ByteSpan>)> {
    let mut sorted = secondary.to_vec();
    sorted.sort_unstable_by_key(|run| run.payload_offset);
    let mut matched_primary = Vec::new();
    let mut matched_secondary = Vec::new();
    let mut unmatched = Vec::new();
    for run in primary {
        let mut done = 0_usize;
        while done < run.byte_len {
            let payload = run.payload_offset + done;
            let remaining = run.byte_len - done;
            let index = sorted.partition_point(|candidate| candidate.payload_offset <= payload);
            let covering = index
                .checked_sub(1)
                .map(|i| sorted[i])
                .filter(|candidate| payload < candidate.payload_offset + candidate.byte_len);
            let primary_start = offset(primary_base, run.byte_offset + done, "plan")?;
            match covering {
                Some(candidate) => {
                    let inside = payload - candidate.payload_offset;
                    let len = remaining.min(candidate.byte_len - inside);
                    push_span(&mut matched_primary, primary_start, len as u64);
                    let secondary_start =
                        offset(secondary_base, candidate.byte_offset + inside, "plan")?;
                    push_span(&mut matched_secondary, secondary_start, len as u64);
                    done += len;
                }
                None => {
                    let next = sorted
                        .get(index)
                        .map_or(usize::MAX, |candidate| candidate.payload_offset);
                    let len = remaining.min(next - payload);
                    push_span(&mut unmatched, primary_start, len as u64);
                    done += len;
                }
            }
        }
    }
    Ok((matched_primary, matched_secondary, unmatched))
}

fn load_plan(
    plan: G2sPlan,
    element_type: TensorMapElementType,
    global_address: u64,
    smem_offset: u64,
) -> OpResult<TmaPlan> {
    let (smem, global, smem_oob_fill) = pair_runs(
        &plan.destination_runs,
        smem_offset,
        &plan.source_runs,
        global_address,
    )?;
    let (fill, fill_pattern) = match plan.fill_mode {
        TensorMapFillMode::Zero => (TmaFill::Zero, Vec::new()),
        TensorMapFillMode::OobNan => {
            if plan.geometry.unit_bytes < 2 || !plan.geometry.unit_bytes.is_multiple_of(2) {
                return Err(OpError::invalid(
                    "TensorMap OOB-NaN fill requires an even floating-point element width",
                ));
            }
            (
                TmaFill::NanRequestZeroFma,
                numsim_oplib::scalar::PTX_OOB_NAN.to_le_bytes().to_vec(),
            )
        }
    };
    Ok(TmaPlan {
        global,
        smem,
        smem_oob_fill,
        bytes: plan.payload_len as u64,
        fill,
        fill_pattern,
        tf32_round: matches!(
            element_type,
            TensorMapElementType::Tf32 | TensorMapElementType::Tf32Ftz
        ),
        global_bits: Vec::new(),
    })
}

fn store_plan(plan: S2gPlan, global_address: u64, smem_offset: u64) -> OpResult<TmaPlan> {
    let mut global_bits = Vec::with_capacity(plan.destination_bits.len());
    for fragment in &plan.destination_bits {
        let run = plan
            .source_runs
            .iter()
            .find(|r| (r.payload_offset..r.payload_offset + r.byte_len).contains(&fragment.payload_offset))
            .ok_or_else(|| OpError::invalid("TMA sub-byte store fragment has no shared source byte"))?;
        let smem = smem_offset + (run.byte_offset + (fragment.payload_offset - run.payload_offset)) as u64;
        let narrow = |v: usize, what: &str| u8::try_from(v).map_err(|_| OpError::invalid(format!("TMA fragment {what} overflow")));
        global_bits.push(TmaBitFragment {
            global: global_address + fragment.byte_offset as u64,
            smem,
            source_shift: narrow(fragment.source_shift, "source shift")?,
            target_shift: narrow(fragment.target_shift, "target shift")?,
            mask: fragment.mask,
        });
    }
    let (global, smem, _) = pair_runs(
        &plan.destination_runs,
        global_address,
        &plan.source_runs,
        smem_offset,
    )?;
    Ok(TmaPlan {
        global,
        smem,
        bytes: plan.payload_len as u64,
        global_bits,
        ..TmaPlan::default()
    })
}

pub(super) fn plan(
    map: &TensorMapDesc,
    dir: TmaPlanDir,
    mode: TmaMode,
    coords: &[i64],
    im2col_offsets: &[i64],
    smem_offset: u64,
) -> OpResult<TmaPlan> {
    cache::plan(map, dir, mode, coords, im2col_offsets, smem_offset)
}

/// Cached per thread (perf: FP4 and partially out-of-bounds boxes bypass the
/// plan cache, and recompiling the transfer template per instruction was
/// ~2.6% of a worker).
fn materialized_layout(
    map: &TensorMapDesc,
    im2col_mode: Option<Im2colMode>,
) -> OpResult<std::rc::Rc<TensorMapLayout>> {
    type Key = (TensorMapDesc, Option<Im2colMode>);
    thread_local! {
        static LAYOUTS: std::cell::RefCell<std::collections::HashMap<Key, std::rc::Rc<TensorMapLayout>>> =
            std::cell::RefCell::new(std::collections::HashMap::new());
    }
    let key = (map.clone(), im2col_mode);
    if let Some(hit) = LAYOUTS.with(|cache| cache.borrow().get(&key).cloned()) {
        return Ok(hit);
    }
    let layout = std::rc::Rc::new(materialize_uncached(map, im2col_mode)?);
    LAYOUTS.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.len() >= 4096 {
            cache.clear();
        }
        cache.insert(key, layout.clone());
    });
    Ok(layout)
}

fn materialize_uncached(map: &TensorMapDesc, im2col_mode: Option<Im2colMode>) -> OpResult<TensorMapLayout> {
    let mut image = desc_to_image(map)?;
    if let Some(im2col_mode) = im2col_mode {
        let wide = im2col_mode != Im2colMode::Spatial;
        match &image.im2col {
            None => image.im2col = Some(TensorMapIm2col { wide, ..TensorMapIm2col::default() }),
            Some(config) if config.wide != wide => {
                return Err(OpError::invalid(
                    "im2col instruction/descriptor layout mismatch (wide)",
                ))
            }
            Some(_) => {}
        }
    }
    image.materialize()
}

fn plan_uncached(
    map: &TensorMapDesc,
    dir: TmaPlanDir,
    mode: TmaMode,
    coords: &[i64],
    im2col_offsets: &[i64],
    smem_offset: u64,
) -> OpResult<TmaPlan> {
    let im2col_mode = match (dir, mode) {
        (_, TmaMode::Tile)
        | (TmaPlanDir::Load, TmaMode::TileGather4)
        | (TmaPlanDir::Store, TmaMode::TileScatter4) => None,
        (TmaPlanDir::Load, TmaMode::Im2col) => Some(Im2colMode::Spatial),
        (TmaPlanDir::Store, TmaMode::Im2col | TmaMode::Im2colNoOffs) => Some(Im2colMode::Spatial),
        (_, TmaMode::Im2colW) => Some(Im2colMode::Wide),
        (TmaPlanDir::Load, TmaMode::Im2colW128) => Some(Im2colMode::Wide128),
        (dir, mode) => {
            return Err(OpError::invalid(format!(
                "TMA {mode:?} is not a valid {dir:?} mode"
            )))
        }
    };
    let layout = materialized_layout(map, im2col_mode)?;
    let layout = &*layout;
    let base =
        usize::try_from(smem_offset).map_err(|_| OpError::invalid("TMA shared offset overflow"))?;
    let element_type = layout.element_type;
    let address = map.global_address;
    let check_rank = |expected: usize| {
        if coords.len() != expected {
            return Err(OpError::invalid(format!(
                "{mode:?} TMA expects {expected} coordinates, got {}",
                coords.len()
            )));
        }
        Ok(())
    };
    match (dir, mode, im2col_mode) {
        (TmaPlanDir::Load, TmaMode::TileGather4, _) => {
            check_rank(5)?;
            let plan = plan_gather4_g2s(layout, coords[0], &coords[1..], base)?;
            load_plan(plan, element_type, address, smem_offset)
        }
        (TmaPlanDir::Store, TmaMode::TileScatter4, _) => {
            check_rank(5)?;
            let plan = plan_scatter4_s2g(layout, coords[0], &coords[1..], base)?;
            store_plan(plan, address, smem_offset)
        }
        (TmaPlanDir::Load, _, None) => {
            check_rank(layout.rank())?;
            let plan = plan_tiled_g2s(layout, coords, base)?;
            load_plan(plan, element_type, address, smem_offset)
        }
        (TmaPlanDir::Store, _, None) => {
            check_rank(layout.rank())?;
            store_plan(plan_tiled_s2g(layout, coords, base)?, address, smem_offset)
        }
        (TmaPlanDir::Load, _, Some(im2col_mode)) => {
            check_rank(layout.rank())?;
            let plan = plan_im2col_g2s(layout, coords, im2col_mode, im2col_offsets, base)?;
            load_plan(plan, element_type, address, smem_offset)
        }
        (TmaPlanDir::Store, _, Some(im2col_mode)) => {
            check_rank(layout.rank())?;
            if !im2col_offsets.is_empty() {
                return Err(OpError::invalid("im2col TMA store takes no im2col offsets"));
            }
            let plan = plan_im2col_s2g(layout, coords, im2col_mode, base)?;
            store_plan(plan, address, smem_offset)
        }
    }
}

mod cache;

#[cfg(test)]
mod tests;
