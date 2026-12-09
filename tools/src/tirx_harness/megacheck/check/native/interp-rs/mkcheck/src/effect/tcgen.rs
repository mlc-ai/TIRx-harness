/// A TCGEN access's operand, as the same-warp pipeline pairings name it (PTX
/// ISA 9.7.18.6.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TcgenOperand {
    Shared,
    MmaA,
    MmaScale,
    MmaC,
    MmaD,
    MmaAShift,
    CopyWrite,
    LoadRead,
    StoreWrite,
}

impl From<numsim_core::observe::TcgenRole> for TcgenOperand {
    fn from(role: numsim_core::observe::TcgenRole) -> Self {
        use numsim_core::observe::TcgenRole as Role;
        match role {
            Role::Shared => Self::Shared,
            Role::MmaA => Self::MmaA,
            Role::MmaScale => Self::MmaScale,
            Role::MmaC => Self::MmaC,
            Role::MmaD => Self::MmaD,
            Role::MmaAShift => Self::MmaAShift,
            Role::CopyWrite => Self::CopyWrite,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TcgenAccumulatorDtype {
    F32,
    F16,
    I32,
}

/// PTX orders two MMAs implicitly only when they share this instruction shape
/// and accumulator type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TcgenMmaPipelineClass {
    instruction_shape: [usize; 3],
    accumulator_dtype: TcgenAccumulatorDtype,
}

impl TcgenMmaPipelineClass {
    pub const fn new(m: usize, n: usize, k: usize, accumulator_dtype: TcgenAccumulatorDtype) -> Self {
        Self { instruction_shape: [m, n, k], accumulator_dtype }
    }
}
