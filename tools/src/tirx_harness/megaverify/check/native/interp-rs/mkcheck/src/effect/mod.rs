mod records;
mod marker;
mod tcgen;
mod topology;

use std::fmt;

pub use records::*;
pub use marker::{MkMarkerEffect, MkPermission};
pub(crate) use marker::{Completion, Contract, CounterKind, Domain, LinkInfo, MarkerInfo, Protocol};
pub use numsim_core::{WarpMask, WarpValue, WARP_SIZE};
pub use tcgen::*;
pub use topology::LaunchTopology;

pub use numsim_core::observe::TcgenOp;
pub use numsim_core::program::{MarkerKind, PermKind, Scope as MemoryScope};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PhysicalAccessSpace {
    Global,
    Shared,
    Tmem,
}

impl fmt::Display for PhysicalAccessSpace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Global => "global",
            Self::Shared => "shared",
            Self::Tmem => "tmem",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PhysicalAccessKind {
    Read,
    Write,
    AtomicReadModifyWrite,
}

impl fmt::Display for PhysicalAccessKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Read => "read",
            Self::Write => "write",
            Self::AtomicReadModifyWrite => "atomic_read_modify_write",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryOrder {
    Weak,
    Relaxed,
    Acquire,
    Release,
    AcqRel,
    Sc,
}

impl MemoryOrder {
    pub const fn is_strong(self) -> bool {
        !matches!(self, Self::Weak)
    }

    pub const fn has_acquire(self) -> bool {
        matches!(self, Self::Acquire | Self::AcqRel | Self::Sc)
    }

    pub const fn has_release(self) -> bool {
        matches!(self, Self::Release | Self::AcqRel | Self::Sc)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PhysicalAllocationId(u64);

impl PhysicalAllocationId {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for PhysicalAllocationId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "allocation#{}", self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PhysicalByteSpan {
    allocation: PhysicalAllocationId,
    byte_offset: usize,
    byte_len: usize,
}

impl PhysicalByteSpan {
    pub fn new(allocation: PhysicalAllocationId, byte_offset: usize, byte_len: usize) -> Result<Self, String> {
        if byte_len == 0 {
            return Err("physical byte span must be non-empty".into());
        }
        byte_offset.checked_add(byte_len).ok_or("physical byte span overflows usize")?;
        Ok(Self { allocation, byte_offset, byte_len })
    }

    pub const fn allocation(self) -> PhysicalAllocationId {
        self.allocation
    }

    pub const fn byte_offset(self) -> usize {
        self.byte_offset
    }

    pub const fn byte_len(self) -> usize {
        self.byte_len
    }

    pub const fn byte_end(self) -> usize {
        self.byte_offset + self.byte_len
    }
}

impl fmt::Display for PhysicalByteSpan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:[{}, {})", self.allocation, self.byte_offset, self.byte_end())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckFailure {
    message: String,
    incomplete: bool,
}

impl CheckFailure {
    pub fn message(message: impl Into<String>) -> Self {
        Self { message: message.into(), incomplete: false }
    }

    pub fn incomplete(message: impl Into<String>) -> Self {
        Self { message: message.into(), incomplete: true }
    }

    pub const fn is_incomplete(&self) -> bool {
        self.incomplete
    }
}

impl fmt::Display for CheckFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}


#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DynamicOpId {
    warp: usize,
    site: u64,
    sequence: u64,
}

impl DynamicOpId {
    pub fn new(warp: usize, site: u64, sequence: u64) -> Self {
        Self { warp, site, sequence }
    }

    pub const fn global_warp_id(&self) -> usize {
        self.warp
    }

    /// The step's position in its warp's program order.
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    pub fn same_static_instruction(&self, other: &Self) -> bool {
        self.warp == other.warp && self.site == other.site
    }
}

impl fmt::Display for DynamicOpId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "warp {} site {} #{}", self.warp, self.site, self.sequence)
    }
}

#[derive(Clone, Debug)]
pub struct OperationContext {
    id: DynamicOpId,
    active_mask: WarpMask,
}

impl OperationContext {
    pub fn new(id: DynamicOpId, active_mask: WarpMask) -> Self {
        Self { id, active_mask }
    }

    pub const fn id(&self) -> &DynamicOpId {
        &self.id
    }

    pub const fn active_mask(&self) -> WarpMask {
        self.active_mask
    }
}
