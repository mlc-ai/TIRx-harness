use super::{OpError, OpResult};
use crate::dtype::{Dtype, Ty};
use crate::program::{ReduxOp, ShflMode};
use crate::value::{WarpMask, WarpValue, WARP_SIZE};
use numsim_oplib::warp as lib;

pub(super) fn shfl_sync(
    mode: ShflMode,
    src: &WarpValue<u64>,
    lane: &WarpValue<u64>,
    clamp: &WarpValue<u64>,
    membermask: &WarpValue<u64>,
    active: WarpMask,
) -> OpResult<(WarpValue<u64>, WarpMask)> {
    let mode = match mode {
        ShflMode::Idx => lib::ShuffleMode::Index,
        ShflMode::Up => lib::ShuffleMode::Up,
        ShflMode::Down => lib::ShuffleMode::Down,
        ShflMode::Bfly => lib::ShuffleMode::Xor,
    };
    let selectors: WarpValue<u32> = std::array::from_fn(|l| lane[l] as u32);
    let controls: WarpValue<u32> = std::array::from_fn(|l| clamp[l] as u32);
    let participants: WarpValue<u32> = std::array::from_fn(|l| membermask[l] as u32);
    let (values, in_range) = lib::shfl_sync(active, &participants, src, &selectors, &controls, mode)?;
    let mut valid = WarpMask::NONE;
    for l in active.lanes() {
        if in_range[l] {
            valid = valid.or(WarpMask::lane(l));
        }
    }
    Ok((values, valid))
}

/// The f32 `.NaN` variants are not expressible through `ReduxOp`.
pub(super) fn redux(op: ReduxOp, ty: Ty, src: &WarpValue<u64>, members: WarpMask) -> OpResult<u64> {
    let Some(first) = members.first() else {
        return Err(OpError::invalid("redux.sync with an empty membermask"));
    };
    if !ty.is_scalar() {
        return Err(OpError::unsupported(format!("redux.sync.{ty}")));
    }
    let parts = [members.bits(); WARP_SIZE];
    match ty.elem {
        Dtype::U32 => {
            let values: WarpValue<u32> = std::array::from_fn(|l| src[l] as u32);
            Ok(u64::from(lib::redux_sync_u32(members, &parts, &values, op)?[first]))
        }
        Dtype::S32 => {
            let values: WarpValue<i32> = std::array::from_fn(|l| src[l] as u32 as i32);
            if matches!(op, ReduxOp::And | ReduxOp::Or | ReduxOp::Xor) {
                // Bitwise ops are type-agnostic (`.b32`).
                let bits: WarpValue<u32> = std::array::from_fn(|l| src[l] as u32);
                return Ok(u64::from(lib::redux_sync_u32(members, &parts, &bits, op)?[first]));
            }
            Ok(u64::from(lib::redux_sync_i32(members, &parts, &values, op)?[first] as u32))
        }
        Dtype::F32 => {
            let f_op = match op {
                ReduxOp::Min => lib::ReduxF32Op::Min,
                ReduxOp::Max => lib::ReduxF32Op::Max,
                _ => return Err(OpError::unsupported(format!("redux.sync.{op:?}.f32"))),
            };
            let values: WarpValue<f32> = std::array::from_fn(|l| f32::from_bits(src[l] as u32));
            Ok(u64::from(lib::redux_sync_f32(members, &parts, &values, f_op)?[first].to_bits()))
        }
        other => Err(OpError::unsupported(format!("redux.sync.{op:?}.{other}"))),
    }
}
