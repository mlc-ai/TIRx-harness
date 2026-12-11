//! Source-lane selection follows the `shfl.sync` pseudocode of the PTX ISA.

use super::mask::warp_collective_divergence_with_detail;
use crate::types::{OpError, OpResult, WarpMask, WarpValue, WARP_SIZE};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShuffleMode {
    Index,
    Up,
    Down,
    Xor,
}

/// PTX requires agreement only among the lanes each member mask names:
/// disjoint subgroups may shuffle at one program point with different masks.
/// A mask may name lanes not executing it; only a value read from such a lane
/// is undefined ([`shuffle_sources`] rejects the read).
fn validate_shuffle_participants(active_mask: WarpMask, participant_masks: &WarpValue<u32>) -> OpResult<()> {
    if active_mask.first().is_none() {
        return Err(OpError::invalid("shfl.sync has no active lane"));
    }
    for lane in active_mask.lanes() {
        let members = participant_masks[lane];
        if members == 0 {
            return Err(OpError::invalid("shfl.sync participant mask must not be zero"));
        }
        if members & (1_u32 << lane) == 0 {
            return Err(warp_collective_divergence_with_detail(
                "shfl.sync",
                active_mask,
                format_args!(" executing lane {lane} is absent from its participant mask"),
            ));
        }
    }
    for lane in active_mask.lanes() {
        let expected = participant_masks[lane];
        for member in WarpMask(expected & active_mask.bits()).lanes() {
            let actual = participant_masks[member];
            if actual != expected {
                return Err(warp_collective_divergence_with_detail(
                    "shfl.sync",
                    active_mask,
                    format_args!(
                        " participant masks disagree: lane {member} has 0x{actual:08x}, expected 0x{expected:08x} from lane {lane}"
                    ),
                ));
            }
        }
    }
    Ok(())
}

pub fn shuffle_sources(
    active_mask: WarpMask,
    participant_masks: &WarpValue<u32>,
    selectors: &WarpValue<u32>,
    controls: &WarpValue<u32>,
    mode: ShuffleMode,
) -> OpResult<(WarpValue<usize>, WarpValue<bool>)> {
    validate_shuffle_participants(active_mask, participant_masks)?;
    let mut source_lanes = [0_usize; WARP_SIZE];
    let mut in_range = [false; WARP_SIZE];
    for lane in active_mask.lanes() {
        let lane5 = lane & 0x1f;
        let selector = selectors[lane] as usize & 0x1f;
        let control = controls[lane] as usize;
        let clamp = control & 0x1f;
        let segment_mask = (control >> 8) & 0x1f;
        let maximum = (lane5 & segment_mask) | (clamp & !segment_mask & 0x1f);
        let minimum = lane5 & segment_mask;
        let (candidate, valid) = match mode {
            ShuffleMode::Up => {
                let candidate = lane5.checked_sub(selector);
                (
                    candidate.unwrap_or(lane5),
                    candidate.is_some_and(|candidate| candidate >= maximum),
                )
            }
            ShuffleMode::Down => {
                let candidate = lane5 + selector;
                (candidate, candidate <= maximum)
            }
            ShuffleMode::Xor => {
                let candidate = lane5 ^ selector;
                (candidate, candidate <= maximum)
            }
            ShuffleMode::Index => {
                let candidate = minimum | (selector & !segment_mask & 0x1f);
                (candidate, candidate <= maximum)
            }
        };
        let source_lane = if valid { candidate } else { lane };
        if participant_masks[lane] & (1_u32 << source_lane) == 0 || !active_mask.contains(source_lane) {
            return Err(OpError::invalid(
                "warp shuffle reads a non-participant lane",
            ));
        }
        source_lanes[lane] = source_lane;
        in_range[lane] = valid;
    }
    Ok((source_lanes, in_range))
}

pub fn shfl_sync<T: Copy + Default>(
    active_mask: WarpMask,
    participant_masks: &WarpValue<u32>,
    values: &WarpValue<T>,
    selectors: &WarpValue<u32>,
    controls: &WarpValue<u32>,
    mode: ShuffleMode,
) -> OpResult<(WarpValue<T>, WarpValue<bool>)> {
    let (source_lanes, in_range) =
        shuffle_sources(active_mask, participant_masks, selectors, controls, mode)?;
    let mut result = [T::default(); WARP_SIZE];
    for lane in active_mask.lanes() {
        result[lane] = values[source_lanes[lane]];
    }
    Ok((result, in_range))
}

#[cfg(test)]
mod tests {
    use super::super::mask::lanes_below;
    use super::*;

    fn iota() -> WarpValue<u32> {
        std::array::from_fn(|lane| lane as u32)
    }

    #[test]
    fn shuffle_and_shuffle_xor_select_lanes_inside_width_groups() {
        let participants = [u32::MAX; 32];
        let values = iota();
        let (shuffled, _) = shfl_sync(
            WarpMask::ALL,
            &participants,
            &values,
            &std::array::from_fn(|lane| 31 - lane as u32),
            &[31; 32],
            ShuffleMode::Index,
        )
        .unwrap();
        let (xored, _) =
            shfl_sync(WarpMask::ALL, &participants, &values, &[1; 32], &[31; 32], ShuffleMode::Xor).unwrap();
        for lane in 0..WARP_SIZE {
            assert_eq!(shuffled[lane], (31 - lane) as u32);
            assert_eq!(xored[lane], (lane ^ 1) as u32);
        }
    }

    #[test]
    fn shuffle_xor_width_allows_later_groups_to_read_earlier_groups() {
        let (result, _) = shfl_sync(
            WarpMask::ALL,
            &[u32::MAX; 32],
            &iota(),
            &[16; 32],
            &[0x100f; 32], // CUDA width 16 lowered to PTX segment/clamp.
            ShuffleMode::Xor,
        )
        .unwrap();
        for lane in 0..16 {
            assert_eq!(result[lane], lane as u32);
            assert_eq!(result[lane + 16], lane as u32);
        }
    }

    #[test]
    fn shuffle_rejects_nonparticipant_sources() {
        let active = lanes_below(16);
        let error =
            shfl_sync(active, &[active.bits(); 32], &iota(), &[31; 32], &[31; 32], ShuffleMode::Index).unwrap_err();
        assert!(error
            .to_string()
            .contains("warp shuffle reads a non-participant lane"));
    }

    #[test]
    fn raw_shuffle_consumes_packed_ptx_control_and_returns_optional_predicate() {
        let (values, predicates) =
            shfl_sync(WarpMask::ALL, &[u32::MAX; 32], &iota(), &[1; 32], &[31; 32], ShuffleMode::Down).unwrap();
        assert_eq!(values[0], 1);
        assert!(predicates[0]);
        assert_eq!(values[31], 31);
        assert!(!predicates[31]);
    }

    #[test]
    fn shuffle_up_out_of_range_keeps_own_value() {
        let (values, predicates) =
            shfl_sync(WarpMask::ALL, &[u32::MAX; 32], &iota(), &[2; 32], &[0; 32], ShuffleMode::Up).unwrap();
        assert_eq!((values[0], predicates[0]), (0, false));
        assert_eq!((values[1], predicates[1]), (1, false));
        assert_eq!((values[5], predicates[5]), (3, true));
    }

    #[test]
    fn inactive_destination_lanes_get_default_and_false() {
        let active = lanes_below(8);
        let (values, predicates) =
            shfl_sync(active, &[0xff; 32], &iota(), &[1; 32], &[7; 32], ShuffleMode::Down).unwrap();
        assert_eq!(values[6], 7);
        assert_eq!((values[7], predicates[7]), (7, false));
        assert_eq!((values[20], predicates[20]), (0, false));
    }
}
