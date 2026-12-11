//! No engine types cross the Python boundary.

/// The checker's worker threads allocate and free at a high rate.
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

use numsim_core::arena::{BitSet, ValidityPolicy};
use numsim_core::interp::ExecError;
use numsim_core::observe::NoopObserver;
use numsim_core::program::{Module, ProgramError};
use numsim_core::sched::{self, ArgValue, CompletionPolicy, Inputs, RunConfig, RunError, RunOutcome, RunStatus};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::panic::{self, AssertUnwindSafe};

pub fn decode_module(bytes: &[u8]) -> Result<Module, ProgramError> {
    let first = bytes.iter().copied().find(|b| !b.is_ascii_whitespace());
    let module = if first == Some(b'{') {
        let text = std::str::from_utf8(bytes).map_err(|e| ProgramError::Decode(e.to_string()))?;
        Module::from_json(text)?
    } else {
        Module::from_bytes(bytes)?
    };
    for program in &module.kernels {
        program.validate()?;
    }
    Ok(module)
}

#[derive(Clone, Debug, Default)]
pub struct RunRequest {
    pub config: RunConfig,
    pub outputs: Option<BTreeSet<String>>,
}

/// `invalid_mask` is present when any byte is invalid, and holds 1 for a
/// valid byte.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputBuffer {
    pub bytes: Vec<u8>,
    pub invalid_mask: Option<Vec<u8>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExecuteResult {
    pub status: Value,
    pub outputs: BTreeMap<String, OutputBuffer>,
    pub stats: Value,
    pub diagnostics: Vec<Value>,
    pub run_ms: f64,
    pub numerics: Vec<numsim_core::numerics::NumericRecord>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecuteError {
    Run(String),
    NotImplemented(String),
    Panic(String),
}

impl std::fmt::Display for ExecuteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExecuteError::Run(m) => write!(f, "{m}"),
            ExecuteError::NotImplemented(m) => write!(f, "numsim-core: {m}"),
            ExecuteError::Panic(m) => write!(f, "numsim-core panicked: {m}"),
        }
    }
}

fn run_error(e: RunError) -> ExecuteError {
    ExecuteError::Run(match e {
        RunError::InvalidProgram(m) => format!("invalid program: {m}"),
        RunError::MissingArg(n) => format!("missing argument {n:?}"),
        RunError::BadArg { name, message } => format!("bad argument {name:?}: {message}"),
    })
}

pub fn guarded<T>(f: impl FnOnce() -> Result<T, ExecuteError>) -> Result<T, ExecuteError> {
    match panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(result) => result,
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "unknown panic".to_string());
            if message.contains("not implemented") || message.contains("not yet implemented") {
                Err(ExecuteError::NotImplemented(message))
            } else {
                Err(ExecuteError::Panic(message))
            }
        }
    }
}

fn exec_error_kind(e: &ExecError) -> (String, &'static str) {
    use numsim_core::interp::ExecErrorKind as K;
    use numsim_core::semantics::OpErrorKind;
    let status = match &e.kind {
        K::Budget | K::Unsupported | K::Op(OpErrorKind::Unsupported) => "incomplete",
        _ => "error",
    };
    let kind = match &e.kind {
        K::OutOfBounds => "out_of_bounds".to_string(),
        K::Uninit => "uninitialized_read".to_string(),
        K::Misaligned => "misaligned".to_string(),
        K::BadAddress => "bad_address".to_string(),
        // The legacy kind string of a named-barrier protocol violation.
        K::Protocol(numsim_core::sync::SyncError::Named(_)) => "named_barrier_contract_mismatch".to_string(),
        K::Protocol(_) => "sync_protocol_error".to_string(),
        K::Op(OpErrorKind::Unsupported) => "unsupported".to_string(),
        K::Op(OpErrorKind::Invalid) => "invalid_operand".to_string(),
        K::Trap => "trap".to_string(),
        K::Unsupported => "unsupported".to_string(),
        K::Divergence => "divergence".to_string(),
        K::WarpCollectiveDivergence => "warp_collective_divergence".to_string(),
        K::Budget => "budget_exhausted".to_string(),
        K::Internal => "internal_error".to_string(),
    };
    (kind, status)
}

fn snake(name: &str) -> String {
    let mut out = String::new();
    for (i, c) in name.chars().enumerate() {
        if c.is_ascii_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}

fn protocol_details(error: &numsim_core::sync::SyncError) -> serde_json::Map<String, Value> {
    let mut out = serde_json::Map::new();
    let value = serde_json::to_value(error).unwrap_or(Value::Null);
    let (protocol, inner) = match &value {
        Value::Object(m) if m.len() == 1 => {
            let (k, v) = m.iter().next().unwrap();
            (snake(k), v.clone())
        }
        Value::String(s) => (snake(s), Value::Null),
        _ => ("unknown".to_string(), value.clone()),
    };
    let (name, fields) = match &inner {
        Value::Object(m) if m.len() == 1 => {
            let (k, v) = m.iter().next().unwrap();
            (snake(k), v.clone())
        }
        Value::String(s) => (snake(s), Value::Null),
        other => (String::new(), other.clone()),
    };
    out.insert("protocol".into(), json!(protocol));
    out.insert("error".into(), json!(name));
    if let Value::Object(f) = fields {
        for (k, v) in f {
            out.entry(k).or_insert(v);
        }
    } else if !fields.is_null() {
        out.insert("fields".into(), fields);
    }
    out
}

/// Relies on the arena error message's wording (`... address 0x... ...`).
fn message_address(message: &str) -> Option<u64> {
    let at = message.find("address 0x")? + "address 0x".len();
    let hex: String = message[at..].chars().take_while(|c| c.is_ascii_hexdigit()).collect();
    u64::from_str_radix(&hex, 16).ok()
}

fn exec_error_json(e: &ExecError) -> Value {
    use numsim_core::arena::addr::{classify_generic, decode_shared, Generic};
    use numsim_core::interp::ExecErrorKind as K;
    let (kind, status) = exec_error_kind(e);
    let mut m = serde_json::Map::new();
    let mut message = e.message.clone();
    match &e.kind {
        K::Protocol(sync_error) => {
            let details = protocol_details(sync_error);
            let fields: Vec<String> = details
                .iter()
                .filter(|(k, _)| k.as_str() != "protocol" && k.as_str() != "error")
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            let protocol = details.get("protocol").and_then(Value::as_str).unwrap_or("sync").replace('_', " ");
            let error = details.get("error").and_then(Value::as_str).unwrap_or("").replace('_', " ");
            let plain = match (
                details.get("protocol").and_then(Value::as_str),
                details.get("error").and_then(Value::as_str),
            ) {
                (Some("tcgen"), Some("live_allocations_at_exit")) => Some(match details.get("cta") {
                    Some(cta) => format!("kernel exited with live TMEM allocations (CTA {cta})"),
                    None => "kernel exited with live TMEM allocations".to_string(),
                }),
                _ => None,
            };
            message = if let Some(plain) = plain {
                plain
            } else if fields.is_empty() {
                format!("{protocol} protocol error: {error}")
            } else {
                format!("{protocol} protocol error: {error} ({})", fields.join(", "))
            };
            if !e.message.is_empty() && e.message != format!("{sync_error:?}") {
                message = format!("{message}; {}", e.message);
                m.insert("context".into(), json!(e.message));
            }
            m.extend(details);
        }
        K::BadAddress => {
            if let Some(addr) = message_address(&e.message) {
                m.insert("address".into(), json!(addr));
                let aperture = match classify_generic(addr) {
                    Generic::Shared(sa) => {
                        let (rank, offset) = decode_shared(sa);
                        m.insert("shared_cta_rank".into(), json!(rank));
                        m.insert("shared_offset".into(), json!(offset));
                        Some(format!("generic shared window (CTA rank {rank}, offset {offset})"))
                    }
                    Generic::Local(offset) => Some(format!("generic local window (offset {offset})")),
                    Generic::Param(offset) => Some(format!("kernel parameter window (offset {offset})")),
                    Generic::Global(_) | Generic::Unmapped(_) => None,
                };
                if let Some(aperture) = aperture {
                    m.insert("aperture".into(), json!(aperture));
                    message = format!("{message}; the address decodes into the {aperture}");
                }
            }
        }
        _ => {}
    }
    let base = json!({
        "kind": kind,
        "status": status,
        "message": message,
        "detail": format!("{:?}", e.kind),
        "kernel_index": e.kernel,
        "source": "run_status",
        "site": if e.site.is_none() { Value::Null } else { json!(e.site.0) },
        "warp": e.warp.0,
        "pc": e.pc.0,
        "lanes": format!("{:?}", e.lanes),
    });
    let Value::Object(mut out) = base else { unreachable!() };
    for (k, v) in m {
        out.entry(k).or_insert(v);
    }
    let mut out = Value::Object(out);
    merge_attrs(&mut out, &e.attrs);
    out
}

fn merge_attrs(v: &mut Value, attrs: &std::collections::BTreeMap<String, Value>) {
    if let Value::Object(m) = v {
        for (k, a) in attrs {
            m.entry(k.clone()).or_insert_with(|| a.clone());
        }
    }
}

fn status_json(status: &RunStatus) -> Value {
    match status {
        RunStatus::Completed => json!({"kind": "completed"}),
        RunStatus::Deadlock { blocked } => json!({
            "kind": "deadlock",
            "blocked": blocked
                .iter()
                .map(|(w, r)| json!({"warp": w.0, "resource": serde_json::to_value(r).unwrap_or(Value::Null)}))
                .collect::<Vec<_>>(),
        }),
        RunStatus::Incomplete { reason, site, attrs } => {
            let mut v = json!({
                "kind": "incomplete",
                "reason": reason,
                "site": site.filter(|s| !s.is_none()).map(|s| s.0),
            });
            merge_attrs(&mut v, attrs);
            v
        }
        RunStatus::Error(e) => json!({"kind": "error", "error": exec_error_json(e)}),
    }
}

fn runtime_finding_json(f: &numsim_core::report::Finding) -> Value {
    let kind = serde_json::to_value(&f.kind).unwrap_or(Value::Null);
    let status = serde_json::to_value(f.status).ok().and_then(|v| v.as_str().map(str::to_lowercase));
    let mut m = serde_json::Map::new();
    m.insert("kind".into(), kind);
    m.insert("status".into(), json!(status.unwrap_or_else(|| "error".into())));
    m.insert("message".into(), json!(f.message));
    for (key, value) in &f.attrs {
        m.entry(key.clone()).or_insert_with(|| value.clone());
    }
    if let Some(e) = f.evidence.iter().find(|e| e.bytes.is_some()).or_else(|| f.evidence.first()) {
        m.insert("kernel_index".into(), json!(e.kernel));
        if !e.site.is_none() {
            m.insert("site".into(), json!(e.site.0));
        }
        if let Some(space) = e.space {
            m.insert("space".into(), serde_json::to_value(space).unwrap_or(Value::Null));
        }
        if let Some(alloc) = e.alloc {
            m.insert("allocation".into(), json!(alloc.0));
        }
        if let Some(b) = e.bytes {
            m.insert("byte_offset".into(), json!(b.start));
            m.insert("byte_len".into(), json!(b.len));
        }
        if let Some(buffer) = &e.buffer {
            m.insert("buffer".into(), json!(buffer));
        }
    }
    Value::Object(m)
}

fn diagnostics_of(outcome: &RunOutcome) -> Vec<Value> {
    let mut out = Vec::new();
    let kernel = outcome.failed_kernel;
    match &outcome.status {
        RunStatus::Error(e) => out.push(exec_error_json(e)),
        RunStatus::Deadlock { blocked } => out.push(json!({
            "kind": "deadlock",
            "status": "error",
            "message": "no warp can make progress",
            "source": "run_status",
            "kernel_index": kernel,
            "blocked": blocked.len(),
        })),
        RunStatus::Incomplete { reason, site, attrs } => {
            let mut v = json!({
                "kind": "analysis_incomplete",
                "status": "incomplete",
                "reason": reason,
                "source": "run_status",
                "kernel_index": kernel,
                "site": site.filter(|s| !s.is_none()).map(|s| s.0),
            });
            merge_attrs(&mut v, attrs);
            out.push(v);
        }
        RunStatus::Completed => {}
    }
    out.extend(outcome.diagnostics.iter().map(runtime_finding_json));
    if let Some(subset) = &outcome.subset {
        out.push(json!({
            "kind": "analysis_incomplete",
            "status": "incomplete",
            "reason": "subset_execution",
            "resident_cluster_ids": subset,
        }));
    }
    out
}

fn invalid_mask(valid: &BitSet) -> Option<Vec<u8>> {
    valid.first_clear(0, valid.len())?;
    Some((0..valid.len()).map(|i| u8::from(valid.get(i))).collect())
}

fn outcome_result(mut outcome: RunOutcome, wanted: Option<&BTreeSet<String>>, run_ms: f64) -> ExecuteResult {
    let diagnostics = diagnostics_of(&outcome);
    let numerics = std::mem::take(&mut outcome.numerics);
    let outputs = outcome
        .outputs
        .buffers
        .into_iter()
        .filter(|(name, _)| wanted.is_none_or(|w| w.contains(name)))
        .map(|(name, (bytes, valid))| {
            let invalid_mask = invalid_mask(&valid);
            (name, OutputBuffer { bytes, invalid_mask })
        })
        .collect();
    ExecuteResult {
        status: status_json(&outcome.status),
        outputs,
        stats: json!({
            "instrs": outcome.stats.instrs,
            "rounds": outcome.stats.rounds,
            "completions": outcome.stats.completions,
            "cancelled_cluster_count": outcome.stats.cancelled_cluster_count,
        }),
        diagnostics,
        run_ms,
        numerics,
    }
}

fn ms(start: std::time::Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

pub fn execute_owned(module: &Module, inputs: Inputs, request: &RunRequest) -> Result<ExecuteResult, ExecuteError> {
    guarded(move || {
        let started = std::time::Instant::now();
        let outcome = sched::run_with_config_owned(module, inputs, &mut NoopObserver, &request.config).map_err(run_error)?;
        Ok(outcome_result(outcome, request.outputs.as_ref(), ms(started)))
    })
}

fn execution_error(status: &RunStatus) -> Option<mkcheck::CheckFailure> {
    match status {
        RunStatus::Completed => None,
        RunStatus::Incomplete { reason, .. } => Some(mkcheck::CheckFailure::incomplete(reason.clone())),
        RunStatus::Deadlock { blocked } => Some(mkcheck::CheckFailure::message(format!(
            "deadlock: {} warp(s) blocked forever ({})",
            blocked.len(),
            blocked.iter().take(8).map(|(w, r)| format!("warp {} on {r:?}", w.0)).collect::<Vec<_>>().join(", ")
        ))),
        RunStatus::Error(e) => Some(mkcheck::CheckFailure::message(e.message.clone())),
    }
}

/// Times the interpreter alone: the `engine` term of the cost model (docs/development/porting.md
/// §3.6 of the MegaVerify_examples repository).
fn count_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MKCHECK_COUNT_ONLY").is_some_and(|v| v == "1"))
}

pub fn check_owned(
    module: &Module,
    inputs: Inputs,
    request: &RunRequest,
) -> Result<(ExecuteResult, Vec<mkcheck::LaunchReport>), ExecuteError> {
    guarded(move || {
        let started = std::time::Instant::now();
        if count_only() {
            let outcome = sched::run_with_config_owned(module, inputs, &mut NoopObserver, &request.config).map_err(run_error)?;
            let error = execution_error(&outcome.status);
            let launches = outcome.failed_kernel.map_or(module.kernels.len() as u32, |k| k + 1);
            let reports = (0..launches)
                .map(|k| mkcheck::LaunchReport::unchecked(k, error.as_ref().filter(|_| outcome.failed_kernel == Some(k))))
                .collect();
            return Ok((outcome_result(outcome, request.outputs.as_ref(), ms(started)), reports));
        }
        // The MK checker reads the run's effects (tools/docs/megaverify/effect-contract.md): the adapter turns the engine's
        // callbacks into steps, the checker checks them. MK_EFFECT_PERMUTE delivers the steps in
        // another causal linearization.
        use numsim_core::effect_adapter::EffectAdapter;
        use numsim_core::effect_replay::{Mode, Permuting};
        let mode = std::env::var("MK_EFFECT_PERMUTE").ok().and_then(|m| Mode::parse(&m));
        // Diagnostic: the steps, in the engine's order or MK_EFFECT_PERMUTE's, audited against the delivery
        // contract; the checker reads them in the engine's order.
        if std::env::var_os("MK_EFFECT_AUDIT").is_some() {
            use numsim_core::effect_audit::{EffectAudit, Tee};
            let mode = mode.unwrap_or(Mode::Identity);
            let sink = Tee { first: mkcheck::EffectChecker::new(), second: Permuting::new(EffectAudit::default(), mode) };
            let mut adapter = EffectAdapter::new(sink);
            let outcome = sched::run_with_config_owned(module, inputs, &mut adapter, &request.config).map_err(run_error)?;
            let Tee { first: mut checker, second: permuting } = adapter.sink;
            checker.finish(execution_error(&outcome.status));
            let reports = checker.reports().to_vec();
            let mut result = outcome_result(outcome, request.outputs.as_ref(), ms(started));
            let audit = &permuting.inner;
            let identity = permuting.last.as_ref().map(|(recorded, replayed)| recorded == replayed);
            let summary = json!({
                "tag": std::env::var("MK_EFFECT_AUDIT_TAG").unwrap_or_default(),
                "kernels": module.kernels.iter().map(|k| k.name.clone()).collect::<Vec<_>>(),
                "mode": format!("{mode:?}"),
                "same_as_recorded": identity,
                "steps": audit.steps,
                "rmws": audit.rmws,
                "counts": audit.counts.iter().map(|(k, v)| ((*k).to_string(), json!(v))).collect::<serde_json::Map<_, _>>(),
                "violations": audit.violations.iter().take(3).map(|(k, v)| format!("{k}: {v}")).collect::<Vec<_>>(),
            });
            if let Some(path) = std::env::var_os("MK_EFFECT_AUDIT_LOG") {
                use std::io::Write;
                let path = path.to_string_lossy().replace("{pid}", &std::process::id().to_string());
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                    let _ = writeln!(f, "{summary}");
                }
            }
            if let Some(stats) = result.stats.as_object_mut() {
                stats.insert("effect_audit".into(), summary);
            }
            return Ok((result, reports));
        }
        let (outcome, mut checker) = match mode {
            Some(mode) => {
                let mut adapter = EffectAdapter::new(Permuting::new(mkcheck::EffectChecker::new(), mode));
                let outcome = sched::run_with_config_owned(module, inputs, &mut adapter, &request.config).map_err(run_error)?;
                (outcome, adapter.sink.inner)
            }
            None => {
                let mut adapter = EffectAdapter::new(mkcheck::EffectChecker::new());
                let outcome = sched::run_with_config_owned(module, inputs, &mut adapter, &request.config).map_err(run_error)?;
                (outcome, adapter.sink)
            }
        };
        checker.finish(execution_error(&outcome.status));
        let reports = checker.reports().to_vec();
        Ok((outcome_result(outcome, request.outputs.as_ref(), ms(started)), reports))
    })
}

pub fn bitset_from_mask(mask: &[u8]) -> BitSet {
    let mut set = BitSet::new(mask.len() as u64, true);
    for (i, b) in mask.iter().enumerate() {
        if *b == 0 {
            set.set_range(i as u64, 1, false);
        }
    }
    set
}

pub fn validity_policy(name: &str) -> Option<ValidityPolicy> {
    match name {
        "error" => Some(ValidityPolicy::Error),
        "allow" => Some(ValidityPolicy::Allow),
        "zero_and_report" => Some(ValidityPolicy::ZeroAndReport),
        _ => None,
    }
}

#[cfg(feature = "python")]
mod py {
    use super::*;
    use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::{PyBytes, PyDict, PyString, PyTuple};
    use std::sync::Arc;

    fn to_py_err(e: ExecuteError) -> PyErr {
        match e {
            ExecuteError::Run(m) => PyValueError::new_err(m),
            e @ ExecuteError::NotImplemented(_) => PyNotImplementedError::new_err(e.to_string()),
            e @ ExecuteError::Panic(_) => PyRuntimeError::new_err(e.to_string()),
        }
    }

    #[pyclass(name = "Module", module = "mkcheck_native", frozen)]
    struct PyModuleHandle {
        inner: Arc<Module>,
    }

    #[pymethods]
    impl PyModuleHandle {
        #[getter]
        fn format_version(&self) -> u32 {
            self.inner.format_version
        }
        #[getter]
        fn kernel_names(&self) -> Vec<String> {
            self.inner.kernels.iter().map(|k| k.name.clone()).collect()
        }
        fn __len__(&self) -> usize {
            self.inner.kernels.len()
        }
        fn to_json(&self) -> String {
            self.inner.to_json()
        }
        fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
            PyBytes::new(py, &self.inner.to_bytes())
        }
        fn __repr__(&self) -> String {
            format!("mkcheck_native.Module(kernels={:?})", self.kernel_names())
        }
    }

    #[pyfunction]
    fn load_module(data: &Bound<'_, PyAny>) -> PyResult<PyModuleHandle> {
        let bytes: Vec<u8> = if let Ok(s) = data.cast::<PyString>() {
            s.to_str()?.as_bytes().to_vec()
        } else if let Ok(b) = data.cast::<PyBytes>() {
            b.as_bytes().to_vec()
        } else {
            data.call_method0("tobytes")?.cast::<PyBytes>()?.as_bytes().to_vec()
        };
        let module = decode_module(&bytes).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyModuleHandle { inner: Arc::new(module) })
    }

    fn object_bytes(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
        if let Ok(b) = obj.cast::<PyBytes>() {
            return Ok(b.as_bytes().to_vec());
        }
        // The binder passes a `memoryview` of the host array: one copy,
        // straight from the caller's memory.
        if let Ok(buffer) = pyo3::buffer::PyBuffer::<u8>::get(obj) {
            if buffer.is_c_contiguous() {
                return buffer.to_vec(obj.py());
            }
        }
        if obj.hasattr("tobytes")? {
            return Ok(obj.call_method0("tobytes")?.cast::<PyBytes>()?.as_bytes().to_vec());
        }
        let builtins = obj.py().import("builtins")?;
        Ok(builtins.getattr("bytes")?.call1((obj,))?.cast::<PyBytes>()?.as_bytes().to_vec())
    }

    fn scalar_bits(obj: &Bound<'_, PyAny>) -> PyResult<u64> {
        if let Ok(v) = obj.extract::<u64>() {
            return Ok(v);
        }
        if let Ok(v) = obj.extract::<i64>() {
            return Ok(v as u64);
        }
        Err(PyTypeError::new_err("scalar arguments must be integer bit patterns (canonicalize floats in Python)"))
    }

    fn arg_value(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<ArgValue> {
        if let Ok(t) = obj.cast::<PyTuple>() {
            let tag: String = t.get_item(0)?.extract()?;
            return match (tag.as_str(), t.len()) {
                ("buffer", 2 | 3) => {
                    let bytes = object_bytes(&t.get_item(1)?)?;
                    let valid = if t.len() == 3 && !t.get_item(2)?.is_none() {
                        let mask = object_bytes(&t.get_item(2)?)?;
                        if mask.len() != bytes.len() {
                            return Err(PyValueError::new_err(format!("{name}: validity mask length differs from data")));
                        }
                        Some(bitset_from_mask(&mask))
                    } else {
                        None
                    };
                    Ok(ArgValue::Buffer { bytes, valid })
                }
                ("scalar", 2) => Ok(ArgValue::Scalar(scalar_bits(&t.get_item(1)?)?)),
                ("tensor_map", 2) => Ok(ArgValue::TensorMap(object_bytes(&t.get_item(1)?)?)),
                ("tensor_map_of", 4) => {
                    // A host descriptor image over another argument: the
                    // scheduler re-encodes it against that argument's engine
                    // address.
                    let base: String = t.get_item(1)?.extract()?;
                    let offset: u64 = t.get_item(2)?.extract()?;
                    let image = object_bytes(&t.get_item(3)?)?;
                    let image: [u8; 128] = image
                        .try_into()
                        .map_err(|_| PyValueError::new_err(format!("{name}: tensor map image must be 128 bytes")))?;
                    let desc = numsim_core::semantics::TensorMapDesc::decode(&image)
                        .map_err(|e| PyValueError::new_err(format!("{name}: undecodable tensor map: {e:?}")))?;
                    Ok(ArgValue::TensorMapOf { base, offset, desc })
                }
                ("pointer", 3) => Ok(ArgValue::Pointer { target: t.get_item(1)?.extract()?, offset: t.get_item(2)?.extract()? }),
                ("view", 4) => Ok(ArgValue::View {
                    target: t.get_item(1)?.extract()?,
                    offset: t.get_item(2)?.extract()?,
                    len: t.get_item(3)?.extract()?,
                }),
                _ => Err(PyValueError::new_err(format!("{name}: unknown argument form {tag:?}/{}", t.len()))),
            };
        }
        if obj.is_instance_of::<pyo3::types::PyInt>() {
            return Ok(ArgValue::Scalar(scalar_bits(obj)?));
        }
        Ok(ArgValue::Buffer { bytes: object_bytes(obj)?, valid: None })
    }

    fn json_to_py<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
        let json = py.import("json")?;
        json.call_method1("loads", (value.to_string(),))
    }

    /// `host_addrs` lets a host pointer stored in memory (a pointer table)
    /// resolve to its buffer.
    fn inputs_of(inputs: &Bound<'_, PyDict>, host_addrs: Option<BTreeMap<String, u64>>) -> PyResult<Inputs> {
        let mut args = BTreeMap::new();
        for (key, value) in inputs.iter() {
            let name: String = key.extract()?;
            let arg = arg_value(&name, &value)?;
            args.insert(name, arg);
        }
        Ok(Inputs { args, host_addrs: host_addrs.unwrap_or_default() })
    }

    fn request_of(
        workers: u32,
        seed: u64,
        loop_budget: Option<u64>,
        quantum: Option<u32>,
        max_rounds: Option<u64>,
        validity: &str,
        outputs: Option<Vec<String>>,
    ) -> PyResult<RunRequest> {
        let mut request = RunRequest::default();
        request.config.workers = workers.max(1) as usize;
        request.config.seed = seed;
        request.config.validity = validity_policy(validity)
            .ok_or_else(|| PyValueError::new_err(format!("unknown validity policy {validity:?}")))?;
        if let Some(v) = loop_budget {
            request.config.loop_budget = v;
        }
        if let Some(v) = quantum {
            request.config.quantum = v;
        }
        if let Some(v) = max_rounds {
            request.config.max_rounds = v;
        }
        request.outputs = outputs.map(|names| names.into_iter().collect());
        Ok(request)
    }

    fn result_dict(py: Python<'_>, result: ExecuteResult, invalid: bool) -> PyResult<Bound<'_, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("status", json_to_py(py, &result.status)?)?;
        let outputs = PyDict::new(py);
        let masks = PyDict::new(py);
        for (name, buffer) in &result.outputs {
            outputs.set_item(name, PyBytes::new(py, &buffer.bytes))?;
            if let Some(mask) = &buffer.invalid_mask {
                masks.set_item(name, PyBytes::new(py, mask))?;
            }
        }
        out.set_item("outputs", outputs)?;
        if invalid {
            out.set_item("invalid", masks)?;
        }
        out.set_item("stats", json_to_py(py, &result.stats)?)?;
        out.set_item("diagnostics", json_to_py(py, &Value::Array(result.diagnostics))?)?;
        out.set_item("run_ms", result.run_ms)?;
        let numerics = pyo3::types::PyList::empty(py);
        for r in &result.numerics {
            let entry = PyDict::new(py);
            entry.set_item("kernel", r.kernel)?;
            entry.set_item("cta", r.cta)?;
            entry.set_item("warp", r.warp)?;
            entry.set_item("task", r.task)?;
            entry.set_item("item", &r.item)?;
            entry.set_item("link", r.link)?;
            entry.set_item("give", r.give)?;
            entry.set_item("held", r.held)?;
            entry.set_item("count", r.count)?;
            entry.set_item("ordinal", r.ordinal)?;
            entry.set_item("index", r.index)?;
            entry.set_item("perm", r.perm)?;
            entry.set_item("lanes", r.lanes)?;
            entry.set_item("boxes", &r.boxes)?;
            entry.set_item("itemsize", r.itemsize)?;
            if let Some(dtype) = &r.dtype {
                entry.set_item("dtype", dtype)?;
            }
            match &r.data {
                Ok(bytes) => entry.set_item("data", PyBytes::new(py, bytes))?,
                Err(reason) => entry.set_item("unread", reason)?,
            }
            numerics.append(entry)?;
        }
        out.set_item("numerics", numerics)?;
        Ok(out)
    }

    #[pyfunction]
    #[pyo3(signature = (module, inputs, *, workers=1, seed=0, loop_budget=None, quantum=None,
                        max_rounds=None, validity="zero_and_report", subset=None, host_addrs=None,
                        outputs=None))]
    fn run<'py>(
        py: Python<'py>,
        module: &PyModuleHandle,
        inputs: &Bound<'py, PyDict>,
        workers: u32,
        seed: u64,
        loop_budget: Option<u64>,
        quantum: Option<u32>,
        max_rounds: Option<u64>,
        validity: &str,
        subset: Option<Vec<u32>>,
        host_addrs: Option<BTreeMap<String, u64>>,
        outputs: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inputs = inputs_of(inputs, host_addrs)?;
        let mut request = request_of(workers, seed, loop_budget, quantum, max_rounds, validity, outputs)?;
        request.config.subset = subset;
        let module = Arc::clone(&module.inner);
        let result = py.detach(move || execute_owned(&module, inputs, &request)).map_err(to_py_err)?;
        result_dict(py, result, true)
    }

    #[pyfunction]
    #[pyo3(signature = (module, inputs, *, workers=1, seed=0, loop_budget=None, quantum=None,
                        max_rounds=None, validity="zero_and_report", host_addrs=None, outputs=None,
                        num_sm=None))]
    fn check<'py>(
        py: Python<'py>,
        module: &PyModuleHandle,
        inputs: &Bound<'py, PyDict>,
        workers: u32,
        seed: u64,
        loop_budget: Option<u64>,
        quantum: Option<u32>,
        max_rounds: Option<u64>,
        validity: &str,
        host_addrs: Option<BTreeMap<String, u64>>,
        outputs: Option<Vec<String>>,
        num_sm: Option<u32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inputs = inputs_of(inputs, host_addrs)?;
        let mut request = request_of(workers, seed, loop_budget, quantum, max_rounds, validity, outputs)?;
        // One CTA per SM: `num_sm` CTAs resident at a time (clusters whole);
        // without it every cluster runs at once.
        request.config.max_resident_ctas = num_sm.unwrap_or(u32::MAX);
        // The checker judges the synchronization, not the timing.
        request.config.ascending_warps = true;
        request.config.completions = CompletionPolicy::Eager;
        request.config.passes = 8;
        // Another schedule of the same launch, to test that the verdict does not depend on it (PR #15):
        // MK_SCHED_QUANTUM the warp slice, MK_SCHED_SEED a seeded warp order and completion latency.
        if let Some(quantum) = std::env::var("MK_SCHED_QUANTUM").ok().and_then(|v| v.parse().ok()) {
            request.config.quantum = quantum;
        }
        if let Some(seed) = std::env::var("MK_SCHED_SEED").ok().and_then(|v| v.parse().ok()) {
            request.config.seed = seed;
            request.config.ascending_warps = false;
            request.config.completions = CompletionPolicy::Seeded;
        }
        // A launch that stops making progress is a deadlock (error), also where the interpreter cannot rule out that
        // its structured SIMT or its exit model caused the stall.
        request.config.stall_is_deadlock = true;
        let module = Arc::clone(&module.inner);
        let (result, reports) = py.detach(move || check_owned(&module, inputs, &request)).map_err(to_py_err)?;
        let out = result_dict(py, result, false)?;
        let launches = pyo3::types::PyList::empty(py);
        for report in &reports {
            let entry = PyDict::new(py);
            entry.set_item("kernel", report.kernel)?;
            entry.set_item("verdict", report.verdict())?;
            entry.set_item("errors", &report.errors)?;
            entry.set_item("incomplete", &report.incomplete)?;
            entry.set_item("warnings", &report.warnings)?;
            let counters = PyDict::new(py);
            for (name, value) in &report.counters {
                counters.set_item(*name, *value)?;
            }
            entry.set_item("counters", counters)?;
            launches.append(entry)?;
        }
        out.set_item("launches", launches)?;
        Ok(out)
    }

    #[pyfunction]
    #[pyo3(signature = (module, inputs, *, host_addrs=None))]
    fn plan_global_addresses(
        module: &PyModuleHandle,
        inputs: &Bound<'_, PyDict>,
        host_addrs: Option<BTreeMap<String, u64>>,
    ) -> PyResult<BTreeMap<String, u64>> {
        let inputs = inputs_of(inputs, host_addrs)?;
        let module = Arc::clone(&module.inner);
        guarded(|| sched::plan_global_addresses(&module, &inputs).map_err(run_error)).map_err(to_py_err)
    }

    #[pyfunction]
    fn program_format_version() -> u32 {
        numsim_core::program::FORMAT_VERSION
    }

    #[pymodule]
    fn mkcheck_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<PyModuleHandle>()?;
        m.add_function(wrap_pyfunction!(program_format_version, m)?)?;
        m.add_function(wrap_pyfunction!(load_module, m)?)?;
        m.add_function(wrap_pyfunction!(run, m)?)?;
        m.add_function(wrap_pyfunction!(check, m)?)?;
        m.add_function(wrap_pyfunction!(plan_global_addresses, m)?)?;
        Ok(())
    }
}
