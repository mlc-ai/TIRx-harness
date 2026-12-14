//! The state token's layout is private. It encodes the generation, not just
//! the phase parity, so `test_wait` / `try_wait` with a state token can
//! reject a token that names neither the current nor the immediately
//! preceding phase (`InvalidStateToken`, PTX 9.4 §9.7.15.16.19).
//!
//! PTX makes `mbarrier.pending_count` meaningful only for `arrive.noComplete`
//! states, so a token from any other arrive form is rejected.

use super::mbarrier;

const NO_COMPLETE: u64 = 1 << 43;
const PENDING_SHIFT: u32 = 44;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TokenError {
    GenerationOverflow { gen: u64 },
    PendingOverflow { pending: u64 },
    NotNoComplete,
}

pub fn encode(gen: u64, pending_before: u64, no_complete: bool) -> Result<u64, TokenError> {
    if gen >= NO_COMPLETE {
        return Err(TokenError::GenerationOverflow { gen });
    }
    if !no_complete {
        return Ok(gen);
    }
    if pending_before > mbarrier::MAX_COUNT {
        return Err(TokenError::PendingOverflow { pending: pending_before });
    }
    Ok(gen | NO_COMPLETE | (pending_before << PENDING_SHIFT))
}

pub fn generation(token: u64) -> u64 {
    token & (NO_COMPLETE - 1)
}

pub fn pending_count(token: u64) -> Result<u32, TokenError> {
    if token & NO_COMPLETE == 0 {
        return Err(TokenError::NotNoComplete);
    }
    Ok((token >> PENDING_SHIFT) as u32)
}

pub fn check_layout(s: &mbarrier::State, layout_v1: bool) -> Result<bool, mbarrier::Error> {
    if !s.live {
        return Err(mbarrier::Error::Uninitialized);
    }
    Ok(s.layout_v1 == layout_v1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_round_trip() {
        let t = encode(5, 3, true).unwrap();
        assert_eq!(generation(t), 5);
        assert_eq!(pending_count(t), Ok(3));
        let plain = encode(5, 3, false).unwrap();
        assert_eq!(generation(plain), 5);
        assert_eq!(pending_count(plain), Err(TokenError::NotNoComplete));
        assert!(encode(NO_COMPLETE, 0, false).is_err());
        assert!(encode(0, mbarrier::MAX_COUNT + 1, true).is_err());
    }

    #[test]
    fn check_layout_requires_initialized_barrier() {
        let mut s = mbarrier::State::default();
        assert_eq!(check_layout(&s, false), Err(mbarrier::Error::Uninitialized));
        mbarrier::step(&mut s, mbarrier::Cmd::Init { count: 1, layout_v1: true }).unwrap();
        assert_eq!(check_layout(&s, true), Ok(true));
        assert_eq!(check_layout(&s, false), Ok(false));
    }
}
