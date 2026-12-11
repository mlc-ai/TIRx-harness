use super::super::{OpError, OpResult};
use crate::dtype::{Dtype, Ty};
use crate::value::WarpValue;

pub(super) type Packed = [u64; 4];

#[inline]
pub(super) const fn mask128(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

#[inline]
pub(super) fn check_slots(slots: usize, ty: Ty, what: &str) -> OpResult {
    if ty.lanes == 0 || ty.bits() > crate::dtype::MAX_VALUE_BITS {
        return Err(OpError::invalid(format!("{what}: malformed type {ty}")));
    }
    if slots < ty.slots() as usize {
        return Err(OpError::invalid(format!(
            "{what}: {ty} needs {} slots, got {slots}",
            ty.slots()
        )));
    }
    Ok(())
}

#[inline]
pub(super) fn load(slots: &[WarpValue<u64>], ty: Ty, lane: usize) -> Packed {
    let mut v = [0u64; 4];
    for (i, w) in v.iter_mut().enumerate().take(ty.slots() as usize) {
        *w = slots[i][lane];
    }
    v
}

#[inline]
pub(super) fn store(slots: &mut [WarpValue<u64>], ty: Ty, lane: usize, v: &Packed) {
    for (i, w) in v.iter().enumerate().take(ty.slots() as usize) {
        slots[i][lane] = *w;
    }
}

#[inline]
pub(super) fn get(v: &Packed, idx: usize, bits: u32) -> u128 {
    let off = idx * bits as usize;
    let (word, shift) = (off / 64, off % 64);
    let lo = v[word] as u128;
    let hi = if word + 1 < 4 { (v[word + 1] as u128) << 64 } else { 0 };
    ((lo | hi) >> shift) & mask128(bits)
}

#[inline]
pub(super) fn put(v: &mut Packed, idx: usize, bits: u32, x: u128) {
    let off = idx * bits as usize;
    let (word, shift) = (off / 64, off % 64);
    let two = word + 1 < 4;
    let mut window = v[word] as u128 | if two { (v[word + 1] as u128) << 64 } else { 0 };
    let m = mask128(bits) << shift;
    window = (window & !m) | ((x << shift) & m);
    v[word] = window as u64;
    if two {
        v[word + 1] = (window >> 64) as u64;
    }
}

#[inline]
pub(super) fn sext(x: u128, bits: u32) -> i128 {
    let s = 128 - bits;
    ((x << s) as i128) >> s
}

#[inline]
pub(super) fn int_range(d: Dtype) -> (i128, i128) {
    let w = d.bits();
    if d.is_signed_int() {
        (-(1i128 << (w - 1)), (1i128 << (w - 1)) - 1)
    } else {
        (0, (1i128 << w) - 1)
    }
}

#[inline]
pub(super) fn int_value(d: Dtype, x: u128) -> i128 {
    if d.is_signed_int() {
        sext(x, d.bits())
    } else {
        (x & mask128(d.bits())) as i128
    }
}
