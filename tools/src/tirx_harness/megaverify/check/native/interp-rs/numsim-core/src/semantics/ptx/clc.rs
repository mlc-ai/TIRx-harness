//! The response encoding is `handlers::sync::clc_try_cancel`'s. Word 0 is
//! `u32::MAX` when no cluster was cancelled, not 0: an execution subset can
//! claim cluster 0. `get_first_ctaid` destinations are also read-write
//! sources, ahead of the response.

use super::{Mods, Operands, Resolved};
use crate::semantics::{OpError, OpResult, PtxIo};

type Slot = (&'static str, &'static [&'static str], bool);

const IS_CANCELED: &[Slot] =
    &[("action", &["query_cancel"], false), ("query", &["is_canceled"], false), ("ptype", &["pred"], false), ("type", &["b128"], false)];
const FIRST_CTAID: &[Slot] = &[
    ("action", &["query_cancel"], false),
    ("query", &["get_first_ctaid::x", "get_first_ctaid::y", "get_first_ctaid::z"], false),
    ("dtype", &["b32"], false),
    ("type", &["b128"], false),
];
const FIRST_CTAID_V4: &[Slot] = &[
    ("action", &["query_cancel"], false),
    ("query", &["get_first_ctaid"], false),
    ("vec", &["v4"], false),
    ("dtype", &["b32"], false),
    ("type", &["b128"], false),
];

#[inline]
fn word(ops: &Operands, io: &PtxIo<'_>, lane: usize, i: u32) -> u32 {
    let last = ops.src_tys.len() - 1;
    (ops.src128(io, last, lane) >> (32 * i)) as u32
}

fn first_ctaid(ops: &Operands, io: &PtxIo<'_>, lane: usize) -> OpResult<[u32; 3]> {
    if !canceled(word(ops, io, lane, 0)) {
        return Err(OpError::invalid(
            "clusterlaunchcontrol.query_cancel.get_first_ctaid on the response of a failed try_cancel is undefined",
        ));
    }
    Ok([0, 1, 2].map(|i| word(ops, io, lane, i)))
}

#[inline]
fn canceled(word: u32) -> bool {
    word != u32::MAX
}

pub(in crate::semantics) fn resolve(name: &str, mods: &Mods, ops: &Operands) -> OpResult<Option<Resolved>> {
    let ops = ops.clone();
    Ok(Some(match name {
        "tirx.ptx.clusterlaunchcontrol_query_cancel_is_canceled" => {
            mods.normalize(IS_CANCELED, name)?;
            ops.arity(1, 1, name)?;
            Resolved::Boxed(Box::new(move |io| {
                for lane in io.mask.lanes() {
                    let p = canceled(word(&ops, io, lane, 0));
                    ops.put(io, 0, lane, u64::from(p), 1, false);
                }
                Ok(())
            }))
        }
        "tirx.ptx.clusterlaunchcontrol_query_cancel_get_first_ctaid" => {
            let m = mods.normalize(FIRST_CTAID, name)?;
            ops.arity(1, 2, name)?;
            let axis = match m.get("query") {
                Some("get_first_ctaid::y") => 1,
                Some("get_first_ctaid::z") => 2,
                _ => 0,
            };
            Resolved::Boxed(Box::new(move |io| {
                for lane in io.mask.lanes() {
                    let v = first_ctaid(&ops, io, lane)?[axis];
                    ops.put(io, 0, lane, u64::from(v), 32, false);
                }
                Ok(())
            }))
        }
        "tirx.ptx.clusterlaunchcontrol_query_cancel_get_first_ctaid_v4" => {
            mods.normalize(FIRST_CTAID_V4, name)?;
            // The response is the last source; a `_` destination has no
            // read-write source before it.
            if ops.dst_tys.len() != 4 || ops.src_tys.is_empty() {
                return Err(OpError::unsupported(format!(
                    "{name}: expected 4 dst registers and the response, got {:?} / {:?}",
                    ops.dst_tys, ops.src_tys
                )));
            }
            Resolved::Boxed(Box::new(move |io| {
                for lane in io.mask.lanes() {
                    let [x, y, z] = first_ctaid(&ops, io, lane)?;
                    for (i, v) in [x, y, z, 0].into_iter().enumerate() {
                        ops.put(io, i, lane, u64::from(v), 32, false);
                    }
                }
                Ok(())
            }))
        }
        _ => return Ok(None),
    }))
}

#[cfg(test)]
mod tests {
    use crate::dtype::Ty;
    use crate::semantics::{resolve_ptx, PtxIo};
    use crate::program::OpKey;
    use crate::value::{WarpMask, WarpValue};

    fn key(name: &str, mods: &[&str]) -> OpKey {
        OpKey { name: name.into(), mods: mods.iter().map(|m| m.to_string()).collect() }
    }

    fn try_run(name: &str, mods: &[&str], dsts: &[Ty], srcs: &[Ty], vals: &[WarpValue<u64>]) -> crate::semantics::OpResult<Vec<WarpValue<u64>>> {
        let f = resolve_ptx(&key(name, mods), dsts, srcs).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut out = vec![[0x5555u64; 32]; dsts.iter().map(|t| t.slots() as usize).sum()];
        let mut io = PtxIo { dsts: &mut out, dst_tys: dsts, srcs: vals, src_tys: srcs, mask: WarpMask(0b11) };
        f.call(&mut io)?;
        Ok(out)
    }

    fn run(name: &str, mods: &[&str], dsts: &[Ty], srcs: &[Ty], vals: &[WarpValue<u64>]) -> Vec<WarpValue<u64>> {
        try_run(name, mods, dsts, srcs, vals).unwrap()
    }

    #[test]
    fn query_cancel_decodes_the_no_cluster_sentinel() {
        let mut lo = [6u64; 32];
        lo[0] = 0xffff_ffff;
        lo[1] = 0xffff_ffff;
        let resp = vec![lo, [0u64; 32]];
        let b128 = [Ty::B128];
        let p = run(
            "tirx.ptx.clusterlaunchcontrol_query_cancel_is_canceled",
            &["query_cancel", "is_canceled", "pred", "b128"],
            &[Ty::PRED],
            &b128,
            &resp,
        );
        assert_eq!((p[0][0], p[0][1], p[0][2]), (0, 0, 0x5555));
        let mut cancelled = resp.clone();
        cancelled[0][0] = 6;
        let p = run(
            "tirx.ptx.clusterlaunchcontrol_query_cancel_is_canceled",
            &["query_cancel", "is_canceled", "pred", "b128"],
            &[Ty::PRED],
            &b128,
            &cancelled,
        );
        assert_eq!(p[0][0], 1);
        let mut zero = resp.clone();
        zero[0][0] = 0;
        let p = run(
            "tirx.ptx.clusterlaunchcontrol_query_cancel_is_canceled",
            &["query_cancel", "is_canceled", "pred", "b128"],
            &[Ty::PRED],
            &b128,
            &zero,
        );
        assert_eq!(p[0][0], 1, "base CTA 0 is a cancelled cluster");
        let first = vec![[6u64 | 2 << 32; 32], [1u64; 32]];
        let mut srcs = vec![[7u64; 32]];
        srcs.extend(first.clone());
        for (axis, want) in [("get_first_ctaid::x", 6), ("get_first_ctaid::y", 2), ("get_first_ctaid::z", 1)] {
            let d = run(
                "tirx.ptx.clusterlaunchcontrol_query_cancel_get_first_ctaid",
                &["query_cancel", axis, "b32", "b128"],
                &[Ty::U32],
                &[Ty::U32, Ty::B128],
                &srcs,
            );
            assert_eq!(d[0][0], want, "{axis}");
        }
        let mut srcs4 = vec![[7u64; 32]; 4];
        srcs4.extend(first);
        let d = run(
            "tirx.ptx.clusterlaunchcontrol_query_cancel_get_first_ctaid_v4",
            &["query_cancel", "get_first_ctaid", "v4", "b32", "b128"],
            &[Ty::U32; 4],
            &[Ty::U32, Ty::U32, Ty::U32, Ty::U32, Ty::B128],
            &srcs4,
        );
        assert_eq!((d[0][0], d[1][0], d[2][0], d[3][0]), (6, 2, 1, 0));
        // The failed response (lanes 0 and 1 of `resp`): undefined, an error.
        let mut failed = vec![[7u64; 32]];
        failed.extend(resp);
        let e = try_run(
            "tirx.ptx.clusterlaunchcontrol_query_cancel_get_first_ctaid",
            &["query_cancel", "get_first_ctaid::x", "b32", "b128"],
            &[Ty::U32],
            &[Ty::U32, Ty::B128],
            &failed,
        )
        .unwrap_err();
        assert_eq!(e.kind, crate::semantics::OpErrorKind::Invalid);
        assert!(resolve_ptx(
            &key("tirx.ptx.clusterlaunchcontrol_query_cancel_is_canceled", &["query_cancel", "is_canceled", "b32", "b128"]),
            &[Ty::PRED],
            &[Ty::B128]
        )
        .is_err());
    }
}
