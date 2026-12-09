use crate::types::{OpError, OpResult, WarpMask, WarpValue, WARP_SIZE};

pub fn warp_collective_divergence(operation: &str, active_mask: WarpMask) -> OpError {
    OpError::invalid(format!(
        "{operation} requires all {WARP_SIZE} lanes, got mask 0x{:08x}",
        active_mask.bits()
    ))
}

pub(super) fn warp_collective_divergence_with_detail(
    operation: &str,
    active_mask: WarpMask,
    detail: std::fmt::Arguments<'_>,
) -> OpError {
    OpError::invalid(format!(
        "{operation}{detail}: {}",
        warp_collective_divergence(operation, active_mask).message
    ))
}

pub fn validate_participants(
    active_mask: WarpMask,
    participant_masks: &WarpValue<u32>,
    operation: &str,
) -> OpResult<u32> {
    let first_lane = active_mask
        .first()
        .ok_or_else(|| OpError::invalid(format!("{operation} has no active lane")))?;
    let expected = participant_masks[first_lane];
    if expected == 0 {
        return Err(OpError::invalid(format!(
            "{operation} participant mask must not be zero"
        )));
    }
    if expected & !active_mask.bits() != 0 {
        return Err(warp_collective_divergence_with_detail(
            operation,
            active_mask,
            format_args!(" participant mask names an inactive lane"),
        ));
    }
    for lane in active_mask.lanes() {
        let actual = participant_masks[lane];
        if actual != expected {
            return Err(warp_collective_divergence_with_detail(
                operation,
                active_mask,
                format_args!(
                    " participant masks disagree: lane {lane} has 0x{actual:08x}, expected 0x{expected:08x}"
                ),
            ));
        }
        if actual & (1_u32 << lane) == 0 {
            return Err(warp_collective_divergence_with_detail(
                operation,
                active_mask,
                format_args!(" executing lane {lane} is absent from its participant mask"),
            ));
        }
    }
    Ok(expected)
}

#[cfg(test)]
pub(crate) fn lanes_below(count: usize) -> WarpMask {
    WarpMask::first_n(count as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masked_collectives_reject_invalid_participants() {
        let label = "collective";
        let active = lanes_below(16);
        assert!(validate_participants(active, &[u32::MAX; 32], label).is_err());
        assert!(validate_participants(WarpMask::ALL, &[0; 32], label).is_err());
        let missing_self = [!(1_u32 << 7); 32];
        let error = validate_participants(WarpMask::ALL, &missing_self, label).unwrap_err();
        assert!(error.to_string().contains("executing lane 7 is absent"));
        let inconsistent: WarpValue<u32> =
            std::array::from_fn(|lane| if lane == 7 { !(1_u32 << 0) } else { u32::MAX });
        let error = validate_participants(WarpMask::ALL, &inconsistent, label).unwrap_err();
        assert!(error.to_string().contains("participant masks disagree"));
    }

    #[test]
    fn participant_diagnostics_match_legacy_rendering() {
        let error = validate_participants(WarpMask::NONE, &[1; 32], "vote.sync").unwrap_err();
        assert_eq!(error.message, "vote.sync has no active lane");
        let error = validate_participants(WarpMask::ALL, &[0; 32], "vote.sync").unwrap_err();
        assert_eq!(
            error.message,
            "vote.sync participant mask must not be zero"
        );
        let active = lanes_below(16);
        let error = validate_participants(active, &[u32::MAX; 32], "shfl.sync").unwrap_err();
        assert_eq!(
            error.message,
            "shfl.sync participant mask names an inactive lane: \
             shfl.sync requires all 32 lanes, got mask 0x0000ffff"
        );
        assert_eq!(
            validate_participants(active, &[0xffff; 32], "x").unwrap(),
            0xffff
        );
    }
}
