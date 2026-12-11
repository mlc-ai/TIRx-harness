//! Cache residency and eviction are not modeled, so these hints produce no
//! `Access`. Two checks need engine state and are the engine's:
//! `prefetch_valid_addr` must name addressable global memory, and the
//! `applypriority.async.bulk*` forms join the issuing thread's bulk async
//! group.

use super::{Mods, Operands, Resolved};
use crate::semantics::{OpError, OpResult, PtxIo};

mod table;

use table::HINT_OPS;

fn no_op(_io: &mut PtxIo<'_>) -> OpResult {
    Ok(())
}

/// Checked on the address value: the global aperture keeps allocation
/// offsets' alignment.
fn aligned(io: &PtxIo<'_>, alignment: u64, label: &str) -> OpResult {
    for lane in io.mask.lanes() {
        let address = io.srcs[0][lane];
        if !address.is_multiple_of(alignment) {
            return Err(OpError::invalid(format!(
                "{label} requires a {alignment}-byte aligned global address on lane {lane}, got {address:#x}"
            )));
        }
    }
    Ok(())
}

fn applypriority(io: &mut PtxIo<'_>) -> OpResult {
    aligned(io, 128, "applypriority")
}

fn bulk_prefetch(io: &mut PtxIo<'_>) -> OpResult {
    bulk_range(io, 16, "cp.async.bulk.prefetch")
}

fn bulk_applypriority(io: &mut PtxIo<'_>) -> OpResult {
    bulk_range(io, 128, "applypriority.async.bulk")
}

/// The address window itself is not checked.
fn bulk_range(io: &PtxIo<'_>, alignment: u64, label: &str) -> OpResult {
    for lane in io.mask.lanes() {
        let size = io.srcs[1][lane] as u32;
        if !size.is_multiple_of(16) {
            return Err(OpError::invalid(format!("{label} size {size} must be a multiple of 16 on lane {lane}")));
        }
    }
    aligned(io, alignment, label)
}

pub(in crate::semantics) fn resolve(name: &str, mods: &Mods, ops: &Operands) -> OpResult<Option<Resolved>> {
    let Some(&(_, slots)) = HINT_OPS.iter().find(|(op, _)| *op == name) else {
        return Ok(None);
    };
    mods.normalize(slots, name)?;
    if !ops.dst_tys.is_empty() {
        return Err(OpError::unsupported(format!("{name}: a cache hint has no destination")));
    }
    Ok(Some(Resolved::Direct(match name {
        "tirx.ptx.applypriority" if !ops.src_tys.is_empty() => applypriority,
        "tirx.ptx.cp_async_bulk_prefetch" | "tirx.ptx.cp_async_bulk_prefetch_evict_last" => {
            if ops.src_tys.len() < 2 {
                return Err(OpError::unsupported(format!("{name}: expected address and size operands")));
            }
            bulk_prefetch
        }
        "tirx.ptx.applypriority_async_bulk" => {
            if ops.src_tys.len() < 2 {
                return Err(OpError::unsupported(format!("{name}: expected address and size operands")));
            }
            bulk_applypriority
        }
        _ => no_op,
    })))
}

#[cfg(test)]
mod tests {
    use crate::dtype::Ty;
    use crate::semantics::{resolve_ptx, OpErrorKind, PtxIo};
    use crate::program::OpKey;
    use crate::value::WarpMask;

    fn key(name: &str, mods: &[&str]) -> OpKey {
        OpKey { name: name.into(), mods: mods.iter().map(|m| m.to_string()).collect() }
    }

    #[test]
    fn prefetch_and_applypriority_are_validated_no_ops() {
        for (name, mods, srcs) in [
            ("tirx.ptx.prefetch", vec!["global", "L2"], vec![Ty::U64]),
            ("tirx.ptx.prefetch", vec!["tensormap"], vec![Ty::U64]),
            ("tirx.ptx.prefetch", vec!["space=global", "level=L2", "evict=L2::evict_last"], vec![Ty::U64]),
            ("tirx.ptx.prefetchu", vec!["L1"], vec![Ty::U64]),
            ("tirx.ptx.prefetch_valid_addr", vec!["global", "L1::32B", "valid_addr"], vec![Ty::U64]),
            ("tirx.ptx.applypriority", vec!["global", "L2::evict_normal"], vec![Ty::U64, Ty::U32]),
            ("tirx.ptx.cp_async_bulk_prefetch_evict_last", vec!["async", "bulk", "prefetch", "L2", "global", "L2::evict_last"], vec![Ty::U64, Ty::U32]),
        ] {
            let f = resolve_ptx(&key(name, &mods), &[], &srcs).unwrap_or_else(|e| panic!("{name} {mods:?}: {e}"));
            assert!(f.is_direct());
            let srcs_v = vec![[0x1000u64; 32]; srcs.len()];
            let mut dsts = vec![];
            let mut io = PtxIo { dsts: &mut dsts, dst_tys: &[], srcs: &srcs_v, src_tys: &srcs, mask: WarpMask::ALL };
            f.call(&mut io).unwrap();
        }
        let f = resolve_ptx(
            &key("tirx.ptx.cp_async_bulk_prefetch", &["async", "bulk", "prefetch", "L2", "global"]),
            &[],
            &[Ty::U64, Ty::U32],
        )
        .unwrap();
        let run = |addr: u64, size: u64| {
            let srcs = vec![[addr; 32], [size; 32]];
            let mut dsts = vec![];
            let mut io = PtxIo { dsts: &mut dsts, dst_tys: &[], srcs: &srcs, src_tys: &[Ty::U64, Ty::U32], mask: WarpMask(1) };
            f.call(&mut io)
        };
        assert!(run(0x1000, 256).is_ok());
        let g = resolve_ptx(
            &key("tirx.ptx.applypriority_async_bulk", &["api=async", "kind=bulk", "completion=bulk_group", "priority=L2::evict_normal"]),
            &[],
            &[Ty::U64, Ty::U32],
        )
        .unwrap();
        let run_g = |addr: u64, size: u64| {
            let srcs = vec![[addr; 32], [size; 32]];
            let mut dsts = vec![];
            let mut io = PtxIo { dsts: &mut dsts, dst_tys: &[], srcs: &srcs, src_tys: &[Ty::U64, Ty::U32], mask: WarpMask(1) };
            g.call(&mut io)
        };
        assert!(run_g(0x1080, 16).is_ok());
        assert!(run_g(0x1010, 16).unwrap_err().message.contains("128-byte aligned"));
        assert!(run_g(0x1080, 12).unwrap_err().message.contains("multiple of 16"));
        assert_eq!(run(0x1000, 24).unwrap_err().kind, OpErrorKind::Invalid);
        assert_eq!(run(0x1008, 32).unwrap_err().kind, OpErrorKind::Invalid);
        let bad = resolve_ptx(&key("tirx.ptx.prefetch", &["L3"]), &[], &[Ty::U64]).unwrap_err();
        assert_eq!(bad.kind, OpErrorKind::Unsupported);
        assert!(resolve_ptx(&key("tirx.ptx.prefetch_valid_addr", &["global"]), &[], &[Ty::U64]).is_err());
        assert!(resolve_ptx(&key("tirx.ptx.prefetch", &["L2"]), &[Ty::U32], &[Ty::U64]).is_err());
    }
}
