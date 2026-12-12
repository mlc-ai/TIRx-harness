use crate::types::{OpError, OpResult};

pub fn bulk_byte_len(value: i64, lane: usize, operation: &str) -> OpResult<usize> {
    let byte_len = usize::try_from(value).map_err(|_| {
        OpError::invalid(format!("{operation} byte count is negative on lane {lane}"))
    })?;
    if byte_len == 0 || byte_len % 16 != 0 {
        return Err(OpError::invalid(format!(
            "{operation} byte count {byte_len} must be a positive multiple of 16 on lane {lane}"
        )));
    }
    Ok(byte_len)
}

pub fn validate_bulk_alignment(
    source_address: usize,
    destination_address: usize,
    lane: usize,
    operation: &str,
) -> OpResult<()> {
    if !source_address.is_multiple_of(16) || !destination_address.is_multiple_of(16) {
        return Err(OpError::invalid(format!(
            "{operation} requires 16-byte aligned source and destination addresses on lane {lane}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bulk_size_and_alignment() {
        assert_eq!(bulk_byte_len(32, 0, "cp.async.bulk").unwrap(), 32);
        assert!(bulk_byte_len(0, 3, "cp.async.bulk")
            .unwrap_err()
            .to_string()
            .contains("must be a positive multiple of 16 on lane 3"));
        assert!(bulk_byte_len(-16, 0, "cp.async.bulk").is_err());
        validate_bulk_alignment(16, 32, 0, "cp.async.bulk").unwrap();
        assert!(validate_bulk_alignment(8, 32, 0, "cp.async.bulk").is_err());
    }
}
