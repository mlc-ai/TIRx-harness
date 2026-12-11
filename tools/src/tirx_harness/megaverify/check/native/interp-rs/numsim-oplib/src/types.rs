use std::error::Error;
use std::fmt;

pub use numsim_types::{WarpMask, WarpValue, WARP_SIZE};

/// Chosen where the error is constructed; the message text never decides it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpErrorKind {
    /// Valid PTX outside the modeled domain: fail closed (incomplete).
    Unsupported,
    /// Operand value PTX calls illegal/undefined: kernel error.
    Invalid,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpError {
    pub kind: OpErrorKind,
    pub message: String,
}

impl OpError {
    pub fn unsupported(message: impl Into<String>) -> Self {
        Self { kind: OpErrorKind::Unsupported, message: message.into() }
    }
    pub fn invalid(message: impl Into<String>) -> Self {
        Self { kind: OpErrorKind::Invalid, message: message.into() }
    }
}

impl fmt::Display for OpError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:?}: {}", self.kind, self.message)
    }
}

impl Error for OpError {}

pub type OpResult<T> = Result<T, OpError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_iterates_active_lanes_ascending() {
        let mask = WarpMask(0x8000_0005);
        assert_eq!(mask.lanes().collect::<Vec<_>>(), [0, 2, 31]);
        assert_eq!(mask.first(), Some(0));
        assert_eq!(mask.count(), 3);
    }
}
