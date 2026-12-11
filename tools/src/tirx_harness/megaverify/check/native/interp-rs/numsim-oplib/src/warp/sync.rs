use super::mask::validate_participants;
use crate::scalar::{cuda_canonicalize_nan_f32, ptx_max_f32, ptx_min_f32};
use crate::types::{OpError, OpResult, WarpMask, WarpValue, WARP_SIZE};
use numsim_types::ReduxOp;

fn member_values<T: Copy>(members: u32, values: &WarpValue<T>) -> Vec<T> {
    (0..WARP_SIZE)
        .filter(|lane| members & (1_u32 << lane) != 0)
        .map(|lane| values[lane])
        .collect()
}

fn vote_predicate(
    active_mask: WarpMask,
    member_masks: &WarpValue<u32>,
    predicates: &WarpValue<bool>,
    decide: impl Fn(&[bool]) -> bool,
) -> OpResult<WarpValue<bool>> {
    let members = validate_participants(active_mask, member_masks, "vote.sync")?;
    Ok([decide(&member_values(members, predicates)); WARP_SIZE])
}

pub fn vote_all(
    active_mask: WarpMask,
    member_masks: &WarpValue<u32>,
    predicates: &WarpValue<bool>,
) -> OpResult<WarpValue<bool>> {
    vote_predicate(active_mask, member_masks, predicates, |values| {
        values.iter().copied().all(|value| value)
    })
}

pub fn vote_any(
    active_mask: WarpMask,
    member_masks: &WarpValue<u32>,
    predicates: &WarpValue<bool>,
) -> OpResult<WarpValue<bool>> {
    vote_predicate(active_mask, member_masks, predicates, |values| {
        values.iter().copied().any(|value| value)
    })
}

pub fn vote_uni(
    active_mask: WarpMask,
    member_masks: &WarpValue<u32>,
    predicates: &WarpValue<bool>,
) -> OpResult<WarpValue<bool>> {
    vote_predicate(active_mask, member_masks, predicates, |values| {
        values
            .first()
            .is_none_or(|first| values.iter().all(|value| value == first))
    })
}

pub fn vote_ballot(
    active_mask: WarpMask,
    participant_masks: &WarpValue<u32>,
    predicates: &WarpValue<bool>,
) -> OpResult<WarpValue<u32>> {
    let participant_mask = validate_participants(active_mask, participant_masks, "warp ballot")?;
    let mut result = [0_u32; WARP_SIZE];
    for lane in active_mask.lanes() {
        let mut bits = 0_u32;
        for (source_lane, &predicate) in predicates.iter().enumerate() {
            if participant_mask & (1_u32 << source_lane) != 0 && predicate {
                bits |= 1_u32 << source_lane;
            }
        }
        result[lane] = bits;
    }
    Ok(result)
}

pub fn match_any<T: Copy + PartialEq>(
    active_mask: WarpMask,
    member_masks: &WarpValue<u32>,
    values: &WarpValue<T>,
) -> OpResult<WarpValue<u32>> {
    let members = validate_participants(active_mask, member_masks, "match.sync")?;
    let mut matching = [0_u32; WARP_SIZE];
    for destination_lane in active_mask.lanes() {
        let destination_value = values[destination_lane];
        matching[destination_lane] = (0..WARP_SIZE)
            .filter(|source_lane| members & (1_u32 << source_lane) != 0)
            .filter(|source_lane| destination_value == values[*source_lane])
            .fold(0_u32, |mask, source_lane| mask | (1_u32 << source_lane));
    }
    Ok(matching)
}

pub fn match_all<T: Copy + PartialEq>(
    active_mask: WarpMask,
    member_masks: &WarpValue<u32>,
    values: &WarpValue<T>,
) -> OpResult<(WarpValue<u32>, WarpValue<bool>)> {
    let members = validate_participants(active_mask, member_masks, "match.sync")?;
    let first = WarpMask(members)
        .first()
        .expect("validated member mask is nonempty");
    let all_equal = (first + 1..WARP_SIZE)
        .filter(|lane| members & (1_u32 << lane) != 0)
        .all(|lane| values[first] == values[lane]);
    Ok((
        [if all_equal { members } else { 0 }; WARP_SIZE],
        [all_equal; WARP_SIZE],
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduxF32Op {
    Min,
    Max,
    MinNan,
    MaxNan,
}

fn redux_fold<T: Copy>(
    active_mask: WarpMask,
    member_masks: &WarpValue<u32>,
    values: &WarpValue<T>,
    combine: impl Fn(T, T) -> T,
) -> OpResult<T> {
    let members = validate_participants(active_mask, member_masks, "redux.sync")?;
    let first = WarpMask(members)
        .first()
        .expect("validated member mask is nonempty");
    Ok((first + 1..WARP_SIZE)
        .filter(|lane| members & (1_u32 << lane) != 0)
        .fold(values[first], |accumulator, lane| {
            combine(accumulator, values[lane])
        }))
}

pub fn redux_sync_u32(
    active_mask: WarpMask,
    member_masks: &WarpValue<u32>,
    values: &WarpValue<u32>,
    op: ReduxOp,
) -> OpResult<WarpValue<u32>> {
    let combine = match op {
        ReduxOp::Add => u32::wrapping_add,
        ReduxOp::Min => u32::min,
        ReduxOp::Max => u32::max,
        ReduxOp::And => |lhs: u32, rhs: u32| lhs & rhs,
        ReduxOp::Or => |lhs: u32, rhs: u32| lhs | rhs,
        ReduxOp::Xor => |lhs: u32, rhs: u32| lhs ^ rhs,
    };
    Ok([redux_fold(active_mask, member_masks, values, combine)?; WARP_SIZE])
}

pub fn redux_sync_i32(
    active_mask: WarpMask,
    member_masks: &WarpValue<u32>,
    values: &WarpValue<i32>,
    op: ReduxOp,
) -> OpResult<WarpValue<i32>> {
    let combine: fn(i32, i32) -> i32 = match op {
        ReduxOp::Add => i32::wrapping_add,
        ReduxOp::Min => i32::min,
        ReduxOp::Max => i32::max,
        ReduxOp::And | ReduxOp::Or | ReduxOp::Xor => {
            return Err(OpError::invalid(format!(
                "redux.sync.{op:?}.s32 is not a PTX instruction form"
            )))
        }
    };
    Ok([redux_fold(active_mask, member_masks, values, combine)?; WARP_SIZE])
}

/// The result is NaN-canonicalized here because a single member never calls
/// `combine`.
pub fn redux_sync_f32(
    active_mask: WarpMask,
    member_masks: &WarpValue<u32>,
    values: &WarpValue<f32>,
    op: ReduxF32Op,
) -> OpResult<WarpValue<f32>> {
    let combine = match op {
        ReduxF32Op::Min => |lhs, rhs| ptx_min_f32(lhs, rhs, false, false),
        ReduxF32Op::Max => |lhs, rhs| ptx_max_f32(lhs, rhs, false, false),
        ReduxF32Op::MinNan => |lhs, rhs| ptx_min_f32(lhs, rhs, false, true),
        ReduxF32Op::MaxNan => |lhs, rhs| ptx_max_f32(lhs, rhs, false, true),
    };
    let reduced = redux_fold(active_mask, member_masks, values, combine)?;
    Ok([cuda_canonicalize_nan_f32(reduced); WARP_SIZE])
}

pub fn elect_sync(
    active_mask: WarpMask,
    member_masks: &WarpValue<u32>,
) -> OpResult<(WarpValue<u32>, WarpValue<bool>)> {
    let members = validate_participants(active_mask, member_masks, "elect.sync")?;
    let elected = WarpMask(members)
        .first()
        .ok_or_else(|| OpError::invalid("elect.sync has no participating lane"))?;
    Ok((
        [elected as u32; WARP_SIZE],
        std::array::from_fn(|lane| elected == lane),
    ))
}

pub fn movmatrix_m8n8_trans_b16(
    active_mask: WarpMask,
    values: &WarpValue<u32>,
) -> OpResult<WarpValue<u32>> {
    validate_participants(
        active_mask,
        &[u32::MAX; WARP_SIZE],
        "movmatrix.sync.aligned.m8n8.trans.b16",
    )?;
    let mut transposed = [0_u32; WARP_SIZE];
    for (destination_lane, slot) in transposed.iter_mut().enumerate() {
        let column = destination_lane / 4;
        let row_pair = destination_lane % 4;
        let source_pair = column / 2;
        let source_shift = (column % 2) * 16;
        let source_lane_low = 2 * row_pair * 4 + source_pair;
        let source_lane_high = (2 * row_pair + 1) * 4 + source_pair;
        let low = (values[source_lane_low] >> source_shift) & 0xffff;
        let high = (values[source_lane_high] >> source_shift) & 0xffff;
        *slot = low | (high << 16);
    }
    Ok(transposed)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL: [u32; 32] = [u32::MAX; 32];

    fn from_fn<T>(f: impl FnMut(usize) -> T) -> WarpValue<T> {
        std::array::from_fn(f)
    }

    #[test]
    fn vote_match_and_redux_are_one_instruction_over_the_runtime_member_mask() {
        let ballot = vote_ballot(WarpMask::ALL, &FULL, &from_fn(|lane| lane % 2 == 0)).unwrap();
        assert_eq!(ballot[0], 0x5555_5555);
        let sum = redux_sync_u32(WarpMask::ALL, &FULL, &[1; 32], ReduxOp::Add).unwrap();
        assert_eq!(sum[0], 32);
        let matches = match_any(WarpMask::ALL, &FULL, &from_fn(|lane| (lane % 4) as u32)).unwrap();
        assert_eq!(matches[0], 0x1111_1111);
        assert_eq!(matches[1], 0x2222_2222);
        let iota = from_fn(|lane| lane as u32);
        let sums = redux_sync_u32(WarpMask::ALL, &FULL, &iota, ReduxOp::Add).unwrap();
        let minima = redux_sync_u32(WarpMask::ALL, &FULL, &iota, ReduxOp::Min).unwrap();
        let any = vote_any(WarpMask::ALL, &FULL, &from_fn(|lane| lane == 31)).unwrap();
        for lane in 0..32 {
            assert_eq!(sums[lane], 496);
            assert_eq!(minima[lane], 0);
            assert!(any[lane]);
            assert_eq!(ballot[lane], 0x5555_5555);
        }
        let active = WarpMask((1 << 3) | (1 << 7) | (1 << 12));
        let (leader, elected) = elect_sync(active, &[active.bits(); 32]).unwrap();
        for lane in 0..32 {
            assert_eq!(leader[lane], 3);
            assert_eq!(elected[lane], lane == 3);
        }
    }

    #[test]
    fn vote_variants_use_only_member_lanes() {
        let active = WarpMask(0xff);
        let members = [0xff_u32; 32];
        let predicates = from_fn(|lane| lane < 8 || lane == 20);
        assert_eq!(vote_all(active, &members, &predicates).unwrap(), [true; 32]);
        assert_eq!(vote_uni(active, &members, &predicates).unwrap(), [true; 32]);
        let mixed = from_fn(|lane| lane == 2);
        assert_eq!(vote_uni(active, &members, &mixed).unwrap(), [false; 32]);
        assert_eq!(vote_all(active, &members, &mixed).unwrap(), [false; 32]);
        let ballot = vote_ballot(active, &members, &predicates).unwrap();
        assert_eq!(ballot[0], 0xff);
        assert_eq!(ballot[20], 0);
        let error = vote_any(active, &FULL, &mixed).unwrap_err();
        assert!(error
            .message
            .starts_with("vote.sync participant mask names an inactive lane"));
    }

    #[test]
    fn match_all_reports_mask_and_predicate() {
        let (mask, pred) = match_all(WarpMask::ALL, &FULL, &[5_u64; 32]).unwrap();
        assert_eq!((mask[9], pred[9]), (u32::MAX, true));
        let (mask, pred) =
            match_all(WarpMask::ALL, &FULL, &from_fn(|lane| u64::from(lane == 4))).unwrap();
        assert_eq!((mask[0], pred[0]), (0, false));
    }

    #[test]
    fn redux_variants_cover_bitwise_signed_and_float_nan_rules() {
        let values = from_fn(|lane| 1_u32 << (lane % 4));
        assert_eq!(
            redux_sync_u32(WarpMask::ALL, &FULL, &values, ReduxOp::Or).unwrap()[0],
            0xf
        );
        assert_eq!(
            redux_sync_u32(WarpMask::ALL, &FULL, &values, ReduxOp::And).unwrap()[0],
            0
        );
        assert_eq!(
            redux_sync_u32(WarpMask::ALL, &FULL, &values, ReduxOp::Xor).unwrap()[0],
            0
        );
        let signed = from_fn(|lane| lane as i32 - 16);
        assert_eq!(
            redux_sync_i32(WarpMask::ALL, &FULL, &signed, ReduxOp::Min).unwrap()[0],
            -16
        );
        assert_eq!(
            redux_sync_i32(WarpMask::ALL, &FULL, &signed, ReduxOp::Max).unwrap()[0],
            15
        );
        assert!(redux_sync_i32(WarpMask::ALL, &FULL, &signed, ReduxOp::Xor).is_err());
        let floats = from_fn(|lane| if lane == 5 { f32::NAN } else { lane as f32 });
        assert_eq!(
            redux_sync_f32(WarpMask::ALL, &FULL, &floats, ReduxF32Op::Max).unwrap()[0],
            31.0
        );
        let nan = redux_sync_f32(WarpMask::ALL, &FULL, &floats, ReduxF32Op::MaxNan).unwrap()[0];
        assert_eq!(nan.to_bits(), 0x7fff_ffff);
        let single = WarpMask(1 << 5);
        let only = redux_sync_f32(single, &[1 << 5; 32], &floats, ReduxF32Op::Min).unwrap()[0];
        assert_eq!(only.to_bits(), 0x7fff_ffff);
    }

    #[test]
    fn movmatrix_transposes_and_requires_full_warp() {
        let values = from_fn(|lane| {
            let row = lane / 4;
            let col = (lane % 4) * 2;
            ((row * 8 + col) as u32) | (((row * 8 + col + 1) as u32) << 16)
        });
        let transposed = movmatrix_m8n8_trans_b16(WarpMask::ALL, &values).unwrap();
        for (lane, &word) in transposed.iter().enumerate() {
            let row = lane / 4;
            let col = (lane % 4) * 2;
            assert_eq!(word & 0xffff, (col * 8 + row) as u32);
            assert_eq!(word >> 16, ((col + 1) * 8 + row) as u32);
        }
        assert!(movmatrix_m8n8_trans_b16(WarpMask(0xffff), &values).is_err());
    }
}
