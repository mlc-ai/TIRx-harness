//! The Python lowering serializes these: keep variant names and shapes
//! stable.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum TmapField {
    GlobalAddress,
    Rank,
    BoxDim,
    GlobalDim,
    /// In the `override_global_dim_stride_*` TMA forms this carries only the
    /// *lower* stride operand of dimension `ord`; see `GlobalStrideUpper`.
    GlobalStride,
    /// Upper stride operand of the `override_global_dim_stride_*` TMA forms
    /// (`ord: null`; one per instruction, applies to every overridden
    /// stride): nibble `d` is the high 4 bits above dimension `d`'s 32-bit
    /// lower operand.
    GlobalStrideUpper,
    ElementStride,
    ElemType,
    InterleaveLayout,
    SwizzleMode,
    SwizzleAtomicity,
    FillMode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ReduxOp {
    Add,
    Min,
    Max,
    And,
    Or,
    Xor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum TcShape {
    S32x32b,
    S16x64b,
    S16x128b,
    S16x256b,
    S16x32bx2 { split_off: u32 },
}

impl TcShape {
    pub const fn registers_per_num(self) -> usize {
        match self {
            Self::S16x32bx2 { .. } | Self::S16x64b | Self::S32x32b => 1,
            Self::S16x128b => 2,
            Self::S16x256b => 4,
        }
    }

    pub const fn valid_num(self, num: usize) -> bool {
        let max = match self {
            Self::S16x32bx2 { .. } | Self::S16x64b | Self::S32x32b => 128,
            Self::S16x128b => 64,
            Self::S16x256b => 32,
        };
        num.is_power_of_two() && num <= max
    }
}
