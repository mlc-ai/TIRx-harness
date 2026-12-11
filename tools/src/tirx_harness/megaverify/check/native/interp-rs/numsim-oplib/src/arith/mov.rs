use crate::scalar::U64x2;
use crate::types::{OpError, OpResult};

pub fn mov_pack_b32(low: u16, high: u16) -> u32 {
    u32::from(low) | (u32::from(high) << 16)
}

pub fn mov_unpack_b32(value: u32) -> (u16, u16) {
    (value as u16, (value >> 16) as u16)
}

pub fn mov_pack_b64(low: u32, high: u32) -> u64 {
    u64::from(low) | (u64::from(high) << 32)
}

pub fn mov_unpack_b64(value: u64) -> (u32, u32) {
    (value as u32, (value >> 32) as u32)
}

pub fn mov_pack_b128(low: u64, high: u64) -> U64x2 {
    [low, high]
}

/// PTX policy bits are opaque and every valid policy is equivalent in a model
/// without cache residency, so all `createpolicy` forms return `0`.
pub fn createpolicy_fraction(fraction: f32) -> OpResult<u64> {
    if !(fraction > 0.0 && fraction <= 1.0) {
        return Err(OpError::invalid("createpolicy fraction must be in (0, 1]"));
    }
    Ok(0)
}

pub fn createpolicy_cvt(_property: u64) -> u64 {
    0
}

pub fn createpolicy_range(primary: u32, total: u32) -> OpResult<u64> {
    if primary > total {
        return Err(OpError::invalid(
            "createpolicy primary size exceeds total size",
        ));
    }
    Ok(0)
}
