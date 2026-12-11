use serde::{Deserialize, Serialize};
use std::fmt;

pub const WARP_SIZE: usize = 32;

pub type WarpValue<T> = [T; WARP_SIZE];

#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct WarpMask(pub u32);

pub type LaneMask = WarpMask;

impl WarpMask {
    pub const NONE: WarpMask = WarpMask(0);
    pub const ALL: WarpMask = WarpMask(u32::MAX);

    pub const fn first_n(n: u32) -> WarpMask {
        if n >= 32 {
            WarpMask::ALL
        } else {
            WarpMask((1u32 << n) - 1)
        }
    }
    pub const fn lane(i: usize) -> WarpMask {
        WarpMask(1u32 << i)
    }
    pub const fn bits(self) -> u32 {
        self.0
    }
    pub const fn contains(self, lane: usize) -> bool {
        lane < WARP_SIZE && (self.0 >> lane) & 1 == 1
    }
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
    pub const fn is_all(self) -> bool {
        self.0 == u32::MAX
    }
    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }
    pub const fn first(self) -> Option<usize> {
        if self.0 == 0 {
            None
        } else {
            Some(self.0.trailing_zeros() as usize)
        }
    }
    pub const fn and(self, o: WarpMask) -> WarpMask {
        WarpMask(self.0 & o.0)
    }
    pub const fn or(self, o: WarpMask) -> WarpMask {
        WarpMask(self.0 | o.0)
    }
    pub const fn and_not(self, o: WarpMask) -> WarpMask {
        WarpMask(self.0 & !o.0)
    }
    pub const fn not(self) -> WarpMask {
        WarpMask(!self.0)
    }
    pub fn insert(&mut self, lane: usize) -> bool {
        debug_assert!(lane < WARP_SIZE, "lane {lane} out of range");
        let absent = !self.contains(lane);
        self.0 |= 1 << lane;
        absent
    }
    pub fn remove(&mut self, lane: usize) -> bool {
        debug_assert!(lane < WARP_SIZE, "lane {lane} out of range");
        let present = self.contains(lane);
        self.0 &= !(1 << lane);
        present
    }
    pub const fn lanes(self) -> Lanes {
        Lanes(self.0)
    }
    pub fn from_pred(v: &WarpValue<u64>) -> WarpMask {
        let mut m = 0u32;
        for (i, x) in v.iter().enumerate() {
            if *x != 0 {
                m |= 1 << i;
            }
        }
        WarpMask(m)
    }
}

impl IntoIterator for WarpMask {
    type Item = usize;
    type IntoIter = Lanes;

    fn into_iter(self) -> Lanes {
        self.lanes()
    }
}

impl std::ops::BitAnd for WarpMask {
    type Output = WarpMask;
    fn bitand(self, o: WarpMask) -> WarpMask {
        self.and(o)
    }
}

impl std::ops::BitOr for WarpMask {
    type Output = WarpMask;
    fn bitor(self, o: WarpMask) -> WarpMask {
        self.or(o)
    }
}

impl std::ops::BitAndAssign for WarpMask {
    fn bitand_assign(&mut self, o: WarpMask) {
        *self = self.and(o);
    }
}

impl std::ops::BitOrAssign for WarpMask {
    fn bitor_assign(&mut self, o: WarpMask) {
        *self = self.or(o);
    }
}

impl std::ops::Not for WarpMask {
    type Output = WarpMask;
    fn not(self) -> WarpMask {
        WarpMask(!self.0)
    }
}

impl std::ops::Sub for WarpMask {
    type Output = WarpMask;
    fn sub(self, o: WarpMask) -> WarpMask {
        self.and_not(o)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lanes(u32);

impl Iterator for Lanes {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            return None;
        }
        let lane = self.0.trailing_zeros() as usize;
        self.0 &= self.0 - 1;
        Some(lane)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.0.count_ones() as usize;
        (len, Some(len))
    }
}

impl ExactSizeIterator for Lanes {}
impl std::iter::FusedIterator for Lanes {}

impl fmt::Debug for WarpMask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "WarpMask({:#010x})", self.0)
    }
}

impl fmt::Display for WarpMask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#010x}", self.0)
    }
}

pub fn splat<T: Copy>(v: T) -> WarpValue<T> {
    [v; WARP_SIZE]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mask_lanes() {
        let m = WarpMask(0b1010_0001);
        assert_eq!(m.lanes().collect::<Vec<_>>(), vec![0, 5, 7]);
        assert_eq!(WarpMask::first_n(32), WarpMask::ALL);
        assert_eq!(WarpMask::first_n(3).0, 7);
    }
}
