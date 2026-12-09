//! Register encoding: the value's raw bits, little-endian across 64-bit
//! slots, zero-extended. Signed integers are two's complement *of their own
//! width* (not sign-extended); vector lanes are packed, element 0 in the low
//! bits; predicates are 0/1.
//!
//! Writes keep inactive lanes' values: that is how divergent `If` merges
//! named state.

pub use numsim_types::value::*;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RegFile {
    pub regs: Vec<WarpValue<u64>>,
}

impl RegFile {
    pub fn new(count: usize) -> RegFile {
        RegFile {
            regs: vec![[0u64; WARP_SIZE]; count],
        }
    }
    #[inline]
    pub fn get(&self, r: u32) -> &WarpValue<u64> {
        &self.regs[r as usize]
    }
    #[inline]
    pub fn get_mut(&mut self, r: u32) -> &mut WarpValue<u64> {
        &mut self.regs[r as usize]
    }
    #[inline]
    pub fn write_raw(&mut self, r: u32, v: &WarpValue<u64>, mask: WarpMask) {
        let dst = self.get_mut(r);
        for lane in mask.lanes() {
            dst[lane] = v[lane];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn regfile_masked_write() {
        let mut rf = RegFile::new(2);
        rf.write_raw(1, &splat(u64::from(1.5f32.to_bits())), WarpMask::lane(3));
        assert_eq!(rf.get(1)[3], 1.5f32.to_bits() as u64);
        assert_eq!(rf.get(1)[0], 0);
    }
}
