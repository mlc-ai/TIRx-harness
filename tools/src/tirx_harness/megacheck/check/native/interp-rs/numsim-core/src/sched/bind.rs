use super::partition::sched_error;
use super::{ArgValue, Inputs, Outputs, RunConfig, RunError, RunOutcome, RunStats, RunStatus, Scheduler};
use crate::arena::{AllocId, Arena, ByteSpan, Init, Owner, Space, ValidityPolicy};
use crate::interp::{support, ExecErrorKind, Loaded};
use crate::observe::{Observer, WarpId};
use crate::program::{Instr, LaunchShape, Module, ParamKind, Program};
use crate::site::SiteId;
use std::collections::BTreeMap;

pub(super) fn write_param(arena: &mut Arena, params: AllocId, off: u64, bytes: &[u8]) {
    let v = support::whole(arena, params);
    let _ = arena.write(v, &[ByteSpan::new(off, bytes.len() as u64)], bytes);
}

pub fn resolve_launch(program: &Program, inputs: &Inputs) -> Result<LaunchShape, RunError> {
    resolve_launch_moved(program, inputs, &Moved::default())
}

fn resolve_launch_moved(program: &Program, inputs: &Inputs, moved: &Moved) -> Result<LaunchShape, RunError> {
    let param = |p: crate::program::ParamId| -> Option<i64> { scalar_param_moved(program, inputs, p, moved) };
    let eval = |e: &crate::program::DimExpr, what: &str| -> Result<u32, RunError> {
        let v = e.eval(&param).ok_or_else(|| RunError::BadArg {
            name: what.to_string(),
            message: "cannot evaluate launch extent (missing scalar argument?)".into(),
        })?;
        u32::try_from(v).map_err(|_| RunError::BadArg { name: what.to_string(), message: format!("extent {v} out of range") })
    };
    let t = &program.topology;
    Ok(LaunchShape {
        grid: [eval(&t.grid[0], "grid.x")?, eval(&t.grid[1], "grid.y")?, eval(&t.grid[2], "grid.z")?],
        cluster: t.cluster,
        block: t.block,
        smem_bytes: t.static_smem_bytes + eval(&t.dyn_smem_bytes, "dyn_smem_bytes")?,
    })
}

/// `lens` outlives `bytes`: implicit shapes still need a moved buffer's
/// length after it is bound.
#[derive(Default)]
struct Moved {
    bytes: BTreeMap<String, (Vec<u8>, Option<crate::arena::BitSet>)>,
    lens: BTreeMap<String, usize>,
}

fn scalar_param_moved(program: &Program, inputs: &Inputs, p: crate::program::ParamId, moved: &Moved) -> Option<i64> {
    let slot = program.host_abi.get(p.0 as usize)?;
    match lookup(inputs, slot) {
        // Scalar bits are the parameter's raw bits: sign- or zero-extend by
        // its declared type (an int32 -7 arrives as 0xFFFF_FFF9).
        Some(ArgValue::Scalar(v)) => {
            let v = *v;
            return Some(match slot.dtype {
                Some(t) if t.elem.is_signed_int() && t.elem.bits() < 64 => {
                    let sh = 64 - t.elem.bits();
                    ((v << sh) as i64) >> sh
                }
                Some(t) if t.elem.bits() < 64 => (v & ((1u64 << t.elem.bits()) - 1)) as i64,
                _ => v as i64,
            });
        }
        Some(_) => return None,
        None => {}
    }
    let ParamKind::ImplicitShape { buffer, axis } = slot.kind else { return None };
    let b = program.host_abi.get(buffer.0 as usize)?;
    let nbytes = match lookup_named(inputs, b) {
        Some((name, ArgValue::Buffer { bytes, .. })) => moved.lens.get(name).copied().unwrap_or(bytes.len()),
        Some((_, ArgValue::View { len, .. })) => *len as usize,
        _ => return None,
    };
    let elem = b.dtype.map(|t| t.mem_bytes() as usize).unwrap_or(1).max(1);
    if b.shape.len() <= 1 && axis == 0 {
        return Some((nbytes / elem) as i64);
    }
    let mut other = 1i64;
    for (i, d) in b.shape.iter().enumerate() {
        if i == axis as usize {
            continue;
        }
        other = other.checked_mul(d.eval(&|_| None)?)?;
    }
    if other <= 0 {
        return None;
    }
    Some((nbytes / elem) as i64 / other)
}

fn lookup_named<'a>(inputs: &'a Inputs, slot: &crate::program::ParamSlot) -> Option<(&'a str, &'a ArgValue)> {
    std::iter::once(&slot.name).chain(slot.aliases.iter()).find_map(|n| inputs.args.get_key_value(n)).map(|(k, v)| (k.as_str(), v))
}

fn lookup<'a>(inputs: &'a Inputs, slot: &crate::program::ParamSlot) -> Option<&'a ArgValue> {
    inputs.args.get(&slot.name).or_else(|| slot.aliases.iter().find_map(|a| inputs.args.get(a)))
}

pub fn run(
    module: &Module,
    inputs: &Inputs,
    observer: &mut dyn Observer,
    seed: u64,
) -> Result<RunOutcome, RunError> {
    let config = RunConfig { seed, ..RunConfig::default() };
    run_with_config(module, inputs, observer, &config)
}

fn host_region(
    arena: &mut Arena,
    globals: &mut BTreeMap<String, AllocId>,
    inputs: &Inputs,
    moved: &mut Moved,
    name: &str,
) -> Result<(AllocId, u64, u64), RunError> {
    if let Some(ArgValue::View { target, offset, len }) = inputs.args.get(name) {
        if matches!(inputs.args.get(target), Some(ArgValue::View { .. })) {
            return Err(RunError::BadArg { name: name.into(), message: format!("view target {target} must be a buffer, not a view") });
        }
        let a = host_buffer(arena, globals, inputs, moved, target)?;
        let size = arena.get(a).size;
        if offset.checked_add(*len).is_none_or(|e| e > size) {
            return Err(RunError::BadArg {
                name: name.into(),
                message: format!("view [{offset}, {offset}+{len}) exceeds {target} ({size} bytes)"),
            });
        }
        return Ok((a, *offset, *len));
    }
    let a = host_buffer(arena, globals, inputs, moved, name)?;
    Ok((a, 0, arena.get(a).size))
}

fn host_buffer(
    arena: &mut Arena,
    globals: &mut BTreeMap<String, AllocId>,
    inputs: &Inputs,
    moved: &mut Moved,
    name: &str,
) -> Result<AllocId, RunError> {
    if let Some(&a) = globals.get(name) {
        return Ok(a);
    }
    match inputs.args.get(name) {
        Some(ArgValue::Buffer { bytes, valid }) => {
            let (bytes, valid) = match moved.bytes.remove(name) {
                Some(b) => b,
                None => (bytes.clone(), valid.clone()),
            };
            let size = bytes.len() as u64;
            let init = match valid {
                Some(v) => {
                    if v.len() != size {
                        return Err(RunError::BadArg { name: name.into(), message: "validity length differs from bytes".into() });
                    }
                    Init::BytesWithValidity(bytes, v)
                }
                None => Init::Bytes(bytes),
            };
            let a = arena.alloc(Space::Global, Owner::Launch, name, size, init);
            if let Some(&host) = inputs.host_addrs.get(name) {
                arena.alias_host_range(a, host);
            }
            globals.insert(name.to_string(), a);
            Ok(a)
        }
        Some(_) => Err(RunError::BadArg { name: name.into(), message: "expected a buffer argument".into() }),
        None => Err(RunError::MissingArg(name.into())),
    }
}

/// The allocation order fixes the addresses. A run and
/// [`plan_global_addresses`] share this function, so planned addresses are
/// the ones a run uses.
fn allocate_host(
    module: &Module,
    inputs: &Inputs,
    moved: &mut Moved,
    arena: &mut Arena,
    globals: &mut BTreeMap<String, AllocId>,
    views: &mut BTreeMap<String, (u64, u64)>,
) -> Result<(), RunError> {
    for program in &module.kernels {
        for slot in &program.host_abi {
            if slot.kind == ParamKind::Buffer {
                let name = if inputs.args.contains_key(&slot.name) {
                    slot.name.clone()
                } else {
                    slot.aliases.iter().find(|a| inputs.args.contains_key(*a)).cloned().unwrap_or(slot.name.clone())
                };
                let (a, off, len) = host_region(arena, globals, inputs, moved, &name)?;
                globals.entry(slot.name.clone()).or_insert(a);
                if matches!(inputs.args.get(&name), Some(ArgValue::View { .. })) {
                    views.insert(slot.name.clone(), (off, len));
                }
            }
        }
        for slot in &program.host_abi {
            match (slot.kind, lookup(inputs, slot)) {
                (ParamKind::Pointer, Some(ArgValue::Pointer { target, .. })) => {
                    host_region(arena, globals, inputs, moved, target)?;
                }
                (ParamKind::Pointer, Some(ArgValue::View { target, .. })) => {
                    host_buffer(arena, globals, inputs, moved, target)?;
                }
                (ParamKind::Pointer, Some(ArgValue::Buffer { .. })) => {
                    host_buffer(arena, globals, inputs, moved, &slot.name)?;
                }
                (ParamKind::TensorMap, Some(ArgValue::TensorMapOf { base, .. })) => {
                    host_region(arena, globals, inputs, moved, base)?;
                }
                _ => {}
            }
        }
    }
    // Also buffers no parameter references, e.g. the base array a
    // descriptor image bound to a plain buffer parameter points at.
    for (name, arg) in &inputs.args {
        match arg {
            ArgValue::Buffer { .. } => {
                host_buffer(arena, globals, inputs, moved, name)?;
            }
            ArgValue::View { .. } => {
                host_region(arena, globals, inputs, moved, name)?;
            }
            _ => {}
        }
    }
    Ok(())
}

pub fn plan_global_addresses(module: &Module, inputs: &Inputs) -> Result<BTreeMap<String, u64>, RunError> {
    let mut arena = Arena::new(ValidityPolicy::Allow);
    let mut globals = BTreeMap::new();
    let mut views = BTreeMap::new();
    for program in &module.kernels {
        program.validate().map_err(|e| RunError::InvalidProgram(e.to_string()))?;
    }
    allocate_host(module, inputs, &mut Moved::default(), &mut arena, &mut globals, &mut views)?;
    let mut out = BTreeMap::new();
    for (name, arg) in &inputs.args {
        match arg {
            ArgValue::Buffer { .. } => {
                if let Some(&a) = globals.get(name) {
                    out.insert(name.clone(), arena.get(a).base);
                }
            }
            ArgValue::View { target, offset, .. } => {
                if let Some(&a) = globals.get(target) {
                    out.insert(name.clone(), arena.get(a).base + offset);
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

fn encode_spec(spec: &crate::program::TensorMapSpec, va: u64, scalar: &dyn Fn(crate::program::ParamId) -> Option<i64>) -> Result<Vec<u8>, String> {
    let mut d = crate::semantics::TensorMapDesc::default();
    let ev = |e: &crate::program::DimExpr| e.eval(scalar).ok_or_else(|| "cannot evaluate tensor-map extent".to_string());
    d.global_address = va.wrapping_add(ev(&spec.base_offset)? as u64);
    d.rank = spec.rank;
    d.elem = Some(spec.dtype);
    // The host's raw CUtensorMapDataType, when it says more than `dtype`.
    use crate::dtype::Dtype as D;
    let canonical: Option<u8> = match spec.dtype {
        D::U8 => Some(0),
        D::U16 => Some(1),
        D::U32 => Some(2),
        D::S32 => Some(3),
        D::U64 => Some(4),
        D::S64 => Some(5),
        D::F16 => Some(6),
        D::F32 => Some(7),
        D::F64 => Some(8),
        D::BF16 => Some(9),
        _ => None,
    };
    match spec.force_cu_dtype {
        None => {}
        Some(c) if Some(c) == canonical => {}
        Some(11) => d.elem = Some(D::TF32),
        Some(13) => d.elem = Some(D::E2M1),
        Some(14) => {
            d.elem = Some(D::E2M1);
            d.fp4_padded = true;
        }
        Some(15) => d.elem = Some(D::U6),
        Some(c) => return Err(format!("CUtensorMapDataType {c} for a {:?} tensor map is not modeled", spec.dtype)),
    }
    for (i, e) in spec.global_dim.iter().enumerate().take(5) {
        d.global_dim[i] = ev(e)? as u64;
    }
    for (i, e) in spec.global_stride.iter().enumerate().take(5) {
        d.global_stride[i] = ev(e)? as u64;
    }
    let ev32 = |e: &crate::program::DimExpr, what: &str| -> Result<u32, String> {
        let v = ev(e)?;
        u32::try_from(v).map_err(|_| format!("tensor-map {what} {v} out of range"))
    };
    for (i, b) in spec.box_dim.iter().enumerate().take(5) {
        d.box_dim[i] = ev32(b, "box dim")?;
    }
    for (i, b) in spec.element_stride.iter().enumerate().take(5) {
        d.element_stride[i] = ev32(b, "element stride")?;
    }
    d.interleave = spec.interleave;
    d.swizzle = spec.swizzle;
    d.l2_promotion = spec.l2_promotion;
    d.oob_fill = spec.oob_fill;
    d.try_encode().map(|b| b.to_vec()).map_err(|e| format!("host tensor-map encode failed: {}", e.message))
}

pub fn run_with_config(
    module: &Module,
    inputs: &Inputs,
    observer: &mut dyn Observer,
    config: &RunConfig,
) -> Result<RunOutcome, RunError> {
    run_with_moved(module, inputs, Moved::default(), observer, config)
}

/// Same results as [`run_with_config`]; buffers move instead of being copied.
pub fn run_with_config_owned(
    module: &Module,
    mut inputs: Inputs,
    observer: &mut dyn Observer,
    config: &RunConfig,
) -> Result<RunOutcome, RunError> {
    let mut moved = Moved::default();
    for (name, arg) in inputs.args.iter_mut() {
        if let ArgValue::Buffer { bytes, valid } = arg {
            moved.lens.insert(name.clone(), bytes.len());
            moved.bytes.insert(name.clone(), (std::mem::take(bytes), valid.take()));
        }
    }
    run_with_moved(module, &inputs, moved, observer, config)
}

fn run_with_moved(
    module: &Module,
    inputs: &Inputs,
    mut moved: Moved,
    observer: &mut dyn Observer,
    config: &RunConfig,
) -> Result<RunOutcome, RunError> {
    let mut arena = Arena::new(config.validity);
    let mut globals: BTreeMap<String, AllocId> = BTreeMap::new();
    let mut views: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut outcome = RunOutcome {
        status: RunStatus::Completed,
        failed_kernel: None,
        outputs: Outputs::default(),
        stats: RunStats::default(),
        diagnostics: Vec::new(),
        numerics: Vec::new(),
        subset: config.subset.clone(),
    };
    let mut prepared = Vec::with_capacity(module.kernels.len());
    for program in &module.kernels {
        program.validate().map_err(|e| RunError::InvalidProgram(e.to_string()))?;
        prepared.push(resolve_launch_moved(program, inputs, &moved)?);
    }
    allocate_host(module, inputs, &mut moved, &mut arena, &mut globals, &mut views)?;
    for (k, program) in module.kernels.iter().enumerate() {
        let shape = prepared[k];
        let loaded = Loaded::new(program);
        let params = arena.alloc(Space::Param, Owner::Launch, &format!("params[k{k}]"), loaded.param_bytes, Init::Zeroed);
        let lens = Moved { bytes: BTreeMap::new(), lens: moved.lens.clone() };
        let scalar = |p: crate::program::ParamId| -> Option<i64> { scalar_param_moved(program, inputs, p, &lens) };
        for (i, slot) in program.host_abi.iter().enumerate() {
            let off = loaded.param_offsets[i];
            let arg = lookup(inputs, slot);
            let bytes: Vec<u8> = match (slot.kind, arg) {
                (ParamKind::Buffer, _) => {
                    let off = views.get(&slot.name).map_or(0, |v| v.0);
                    (arena.get(globals[&slot.name]).base + off).to_le_bytes().to_vec()
                }
                (ParamKind::Scalar, Some(ArgValue::Scalar(v))) => v.to_le_bytes().to_vec(),
                (ParamKind::Scalar, None) => return Err(RunError::MissingArg(slot.name.clone())),
                (ParamKind::ImplicitShape { .. }, _) => match scalar_param_moved(program, inputs, crate::program::ParamId(i as u32), &lens) {
                    Some(v) => v.to_le_bytes().to_vec(),
                    None => {
                        return Err(RunError::BadArg {
                            name: slot.name.clone(),
                            message: "cannot derive the implicit shape from the bound buffer".into(),
                        })
                    }
                },
                (ParamKind::Pointer, Some(ArgValue::Pointer { target, offset })) => {
                    let (a, base_off, _) = host_region(&mut arena, &mut globals, inputs, &mut moved, target)?;
                    (arena.get(a).base + base_off + offset).to_le_bytes().to_vec()
                }
                (ParamKind::Pointer, Some(ArgValue::View { target, offset, .. })) => {
                    let a = host_buffer(&mut arena, &mut globals, inputs, &mut moved, target)?;
                    (arena.get(a).base + offset).to_le_bytes().to_vec()
                }
                (ParamKind::Pointer, Some(ArgValue::Buffer { .. })) => {
                    let a = host_buffer(&mut arena, &mut globals, inputs, &mut moved, &slot.name)?;
                    arena.get(a).base.to_le_bytes().to_vec()
                }
                (ParamKind::Pointer, Some(ArgValue::Scalar(v))) => v.to_le_bytes().to_vec(),
                (ParamKind::Pointer, None) => return Err(RunError::MissingArg(slot.name.clone())),
                (ParamKind::TensorMap, Some(ArgValue::TensorMap(b))) => {
                    if b.len() != 128 {
                        return Err(RunError::BadArg { name: slot.name.clone(), message: "tensor map must be 128 bytes".into() });
                    }
                    b.clone()
                }
                (ParamKind::TensorMap, Some(ArgValue::TensorMapOf { base, offset, desc })) => {
                    let (a, base_off, _) = host_region(&mut arena, &mut globals, inputs, &mut moved, base)?;
                    let mut d = desc.clone();
                    d.global_address = arena.get(a).base + base_off + offset;
                    d.encode().to_vec()
                }
                (ParamKind::TensorMap, None) => {
                    let (Some(spec), Some(base)) = (&slot.tensor_map, slot.implicit_base) else {
                        return Err(RunError::MissingArg(slot.name.clone()));
                    };
                    let bname = &program.host_abi[base.0 as usize].name;
                    let a = *globals.get(bname).ok_or_else(|| RunError::MissingArg(bname.clone()))?;
                    let va = arena.get(a).base + views.get(bname).map_or(0, |v| v.0);
                    encode_spec(spec, va, &scalar).map_err(|m| RunError::BadArg { name: slot.name.clone(), message: m })?
                }
                (_, Some(_)) => {
                    return Err(RunError::BadArg { name: slot.name.clone(), message: format!("argument does not match a {:?} parameter", slot.kind) })
                }
            };
            write_param(&mut arena, params, off, &bytes);
        }
        let view_lens: BTreeMap<String, u64> = views.iter().map(|(k, v)| (k.clone(), v.1)).collect();
        let mut sched = Scheduler::with_params(program, k as u32, shape, &mut arena, &globals, &view_lens, params, loaded, config.clone())?;
        let nc_loads = program.code.iter().any(|i| matches!(i, Instr::Load { mods, .. } | Instr::LoadAddr { mods, .. } if mods.nc || mods.metadata));
        arena.set_readonly_tracking(program.requirements.readonly_proxy || nc_loads);
        let status = sched.run(&mut arena, observer);
        arena.set_readonly_tracking(false);
        outcome.stats.instrs += sched.stats.instrs;
        outcome.stats.rounds += sched.stats.rounds;
        outcome.stats.completions += sched.stats.completions;
        outcome.stats.cancelled_cluster_count += sched.stats.cancelled_cluster_count;
        outcome.diagnostics.append(&mut sched.diagnostics);
        outcome.numerics.append(&mut sched.numeric_records);
        if status == RunStatus::Completed {
            if let Some((e, message)) = crate::sync::exit_error(&sched.leftovers()) {
                let err = sched_error(ExecErrorKind::Protocol(e), k as u32, WarpId(u32::MAX), SiteId::NONE, message);
                outcome.status = RunStatus::Error(err);
                outcome.failed_kernel = Some(k as u32);
                break;
            }
            if sched.pending_async_ops() != 0 {
                let e = sched_error(
                    ExecErrorKind::Internal,
                    k as u32,
                    WarpId(u32::MAX),
                    SiteId::NONE,
                    format!("{} async operations never became ready", sched.pending_async_ops()),
                );
                outcome.status = RunStatus::Error(e);
                outcome.failed_kernel = Some(k as u32);
                break;
            }
            if !observer.continue_after_launch() {
                break;
            }
        } else {
            outcome.status = status;
            outcome.failed_kernel = Some(k as u32);
            break;
        }
    }
    // Views first: whole buffers then move out of the arena (copying
    // multi-GB buffers costs seconds).
    for (name, arg) in &inputs.args {
        if let ArgValue::View { target, offset, len } = arg {
            if let Some(&a) = globals.get(target) {
                let al = arena.get(a);
                let (lo, hi) = (*offset as usize, (*offset + *len) as usize);
                let valid = al.valid.slice(*offset, *len);
                outcome.outputs.buffers.insert(name.clone(), (al.bytes[lo..hi].to_vec(), valid));
            }
        }
    }
    let mut uses: BTreeMap<AllocId, usize> = BTreeMap::new();
    for (name, arg) in &inputs.args {
        if let (ArgValue::Buffer { .. }, Some(&a)) = (arg, globals.get(name)) {
            *uses.entry(a).or_default() += 1;
        }
    }
    for (name, arg) in &inputs.args {
        if let (ArgValue::Buffer { .. }, Some(&a)) = (arg, globals.get(name)) {
            let value = if uses[&a] == 1 {
                let al = arena.get_mut(a);
                (std::mem::take(&mut al.bytes), std::mem::take(&mut al.valid))
            } else {
                let al = arena.get(a);
                (al.bytes.clone(), al.valid.clone())
            };
            outcome.outputs.buffers.insert(name.clone(), value);
        }
    }
    Ok(outcome)
}
