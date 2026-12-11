//! NVIDIA leaves the hardware CUtensorMap layout opaque, so this image is
//! NumSim's own: it keeps the architectural 128-byte object and ordering
//! footprint, but its semantics live in the first 64 bytes (80 for im2col).

use std::fmt;

use super::swizzle::SwizzleAtomicity;
use crate::types::{OpError, OpResult};
use numsim_types::TmapField;

/// Architectural CUtensorMap object size.
pub const TENSOR_MAP_DESCRIPTOR_BYTES: usize = 128;
pub const TENSOR_MAP_PAYLOAD_BYTES: usize = 64;
pub const TENSOR_MAP_MAGIC: u8 = 0xA7;
const TENSOR_MAP_FLAG_MAGIC: u8 = 0x80;
const HOST_ADDRESS_FLAG: u8 = 1 << 5;
pub const MAX_GLOBAL_DIMENSION: u128 = 1_u128 << 32;
pub const MAX_GLOBAL_STRIDE: u128 = 1_u128 << 40;
pub const MAX_BOX_DIMENSION: usize = 256;
pub const MAX_ELEMENT_STRIDE: usize = 8;

pub fn tensor_map_has_magic(byte: u8) -> bool {
    matches!(byte & !0x58, 0xA5..=0xA7)
}

pub fn tensor_map_payload_bytes(tag: u8) -> usize {
    if tag & 0x10 != 0 {
        80
    } else {
        TENSOR_MAP_PAYLOAD_BYTES
    }
}

pub fn analysis_incomplete(kind: &'static str) -> OpError {
    OpError::unsupported(format!("{kind} requires an unmodeled analysis contract"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fp4SharedLayout {
    Align8Packed,
    Align16Padded,
}

const FP4_LAYOUT_CODES: [Option<Fp4SharedLayout>; 3] =
    [None, Some(Fp4SharedLayout::Align8Packed), Some(Fp4SharedLayout::Align16Padded)];

/// The variant order is the PTX `tensormap.replace.fill_mode` encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorMapFillMode {
    Zero,
    /// OOB elements read as `0x7ff7` per 16 bits (CUDA's "NaN request zero
    /// FMA").
    OobNan,
}

impl TensorMapFillMode {
    pub fn from_code(code: u64) -> Option<Self> {
        table_entry(&[Self::Zero, Self::OobNan], code)
    }
    pub const fn code(self) -> u8 {
        self as u8
    }
}

/// Indexed by the PTX `tensormap.replace.interleave_layout` code.
pub const INTERLEAVE_LAYOUTS: [Option<usize>; 3] = [None, Some(16), Some(32)];

/// Indexed by the PTX `tensormap.replace.swizzle_mode` code, which is also the
/// image's swizzle code.
pub const SWIZZLE_MODES: [Option<usize>; 5] = [None, Some(32), Some(64), Some(128), Some(96)];

pub fn table_code<T: PartialEq>(table: &[T], value: &T) -> Option<u8> {
    table.iter().position(|entry| entry == value).map(|code| code as u8)
}

pub fn table_entry<T: Copy>(table: &[T], code: u64) -> Option<T> {
    usize::try_from(code).ok().and_then(|code| table.get(code)).copied()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorMapElementType {
    Float4E2M1Fn,
    U6,
    Bool,
    I8,
    U8,
    Float8E4M3Fn,
    Float8E8M0Fnu,
    I16,
    U16,
    F16,
    Bf16,
    I32,
    U32,
    F32,
    Tf32,
    F64,
    I64,
    U64,
    U32x2,
    F32Ftz,
    Tf32Ftz,
}

impl TensorMapElementType {
    pub const fn bits(self) -> usize {
        match self {
            Self::Float4E2M1Fn => 4,
            Self::U6 => 6,
            Self::Bool | Self::I8 | Self::U8 | Self::Float8E4M3Fn | Self::Float8E8M0Fnu => 8,
            Self::I16 | Self::U16 | Self::F16 | Self::Bf16 => 16,
            Self::I32 | Self::U32 | Self::F32 | Self::Tf32 | Self::F32Ftz | Self::Tf32Ftz => 32,
            Self::F64 | Self::I64 | Self::U64 | Self::U32x2 => 64,
        }
    }

    pub const fn supports_oob_nan(self) -> bool {
        matches!(
            self,
            Self::F16
                | Self::Bf16
                | Self::F32
                | Self::Tf32
                | Self::F64
                | Self::F32Ftz
                | Self::Tf32Ftz
        )
    }

    pub fn image_code(self) -> u8 {
        table_code(&ELEMENT_IMAGE_CODES, &self).expect("every element type has an image code")
    }

    pub fn from_image_code(code: u8) -> OpResult<Self> {
        table_entry(&ELEMENT_IMAGE_CODES, u64::from(code)).ok_or_else(|| {
            OpError::invalid(format!("NumSim TensorMap image has unknown element-type code {code}"))
        })
    }

    /// PTX `tensormap.replace.elemtype` field encoding (not CUtensorMapDataType
    /// nor the private image code).
    pub fn from_ptx_elemtype(value: usize) -> OpResult<Self> {
        Ok(match value {
            0 => Self::U8,
            1 => Self::U16,
            2 => Self::U32,
            3 => Self::I32,
            4 => Self::U64,
            5 => Self::I64,
            6 => Self::F16,
            7 => Self::F32,
            8 => Self::F32Ftz,
            9 => Self::F64,
            10 => Self::Bf16,
            11 => Self::Tf32,
            12 => Self::Tf32Ftz,
            _ => {
                return Err(OpError::unsupported(format!(
                    "TensorMap PTX element type {value} is not modeled"
                )))
            }
        })
    }
}

const ELEMENT_IMAGE_CODES: [TensorMapElementType; 21] = {
    use TensorMapElementType as E;
    [
        E::Float4E2M1Fn,
        E::Bool,
        E::I8,
        E::U8,
        E::Float8E4M3Fn,
        E::Float8E8M0Fnu,
        E::I16,
        E::U16,
        E::F16,
        E::Bf16,
        E::I32,
        E::U32,
        E::F32,
        E::Tf32,
        E::F64,
        E::I64,
        E::U64,
        E::U32x2,
        E::F32Ftz,
        E::Tf32Ftz,
        E::U6,
    ]
};

impl fmt::Display for TensorMapElementType {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Float4E2M1Fn => "float4_e2m1fn",
            Self::U6 => "uint6",
            Self::Bool => "bool",
            Self::I8 => "int8",
            Self::U8 => "uint8",
            Self::Float8E4M3Fn => "float8_e4m3fn",
            Self::Float8E8M0Fnu => "float8_e8m0fnu",
            Self::I16 => "int16",
            Self::U16 => "uint16",
            Self::F16 => "float16",
            Self::Bf16 => "bfloat16",
            Self::I32 => "int32",
            Self::U32 => "uint32",
            Self::F32 => "float32",
            Self::Tf32 => "tf32",
            Self::F64 => "float64",
            Self::I64 => "int64",
            Self::U64 => "uint64",
            Self::U32x2 => "uint32x2",
            Self::F32Ftz => "float32_ftz",
            Self::Tf32Ftz => "tf32_ftz",
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TensorMapIm2col {
    pub lower: [i16; 3],
    pub upper: [i16; 3],
    pub wide: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorMapImage {
    pub global_address: u64,
    pub rank: usize,
    pub physical_global_shape: [usize; 5],
    pub physical_global_strides: [usize; 4],
    pub box_shape: [usize; 5],
    pub element_strides: [usize; 5],
    pub element_type: TensorMapElementType,
    pub interleave_bytes: Option<usize>,
    pub fp4_shared_layout: Option<Fp4SharedLayout>,
    pub swizzle_bytes: Option<usize>,
    pub swizzle_atomicity: SwizzleAtomicity,
    pub fill_mode: TensorMapFillMode,
    pub im2col: Option<TensorMapIm2col>,
}

impl TensorMapImage {
    pub fn encode(&self) -> OpResult<Vec<u8>> {
        if self.rank == 0 || self.rank > 5 {
            return Err(OpError::invalid(format!(
                "NumSim TensorMap image rank must be in 1..=5, got {}",
                self.rank
            )));
        }
        let mut bytes = vec![
            0_u8;
            if self.im2col.is_some() {
                80
            } else {
                TENSOR_MAP_PAYLOAD_BYTES
            }
        ];
        // Bytes 8..16 (a relocation offset, not modeled) stay zero.
        bytes[0..8].copy_from_slice(&self.global_address.to_le_bytes());

        for (axis, dimension) in self.physical_global_shape.iter().copied().enumerate() {
            if dimension == 0 || dimension as u128 > MAX_GLOBAL_DIMENSION {
                return Err(OpError::invalid(format!(
                    "TensorMap global dimension {axis}={dimension} is outside 1..=2^32"
                )));
            }
            let encoded = if dimension as u128 == MAX_GLOBAL_DIMENSION {
                0_u32
            } else {
                u32::try_from(dimension).expect("bounded TensorMap dimension fits u32")
            };
            let start = 16 + axis * 4;
            bytes[start..start + 4].copy_from_slice(&encoded.to_le_bytes());
        }

        let mut encoded_strides = [0_u64; 4];
        for (axis, stride) in self.physical_global_strides.iter().copied().enumerate() {
            if stride as u128 >= MAX_GLOBAL_STRIDE || (stride != 0 && stride % 16 != 0) {
                return Err(OpError::invalid(format!(
                    "TensorMap global stride {axis}={stride} is not zero or a 16-byte multiple below 2^40"
                )));
            }
            encoded_strides[axis] =
                u64::try_from(stride as u128 >> 4).expect("bounded TensorMap stride units fit u64");
        }
        for pair in 0..2 {
            let packed = u128::from(encoded_strides[pair * 2])
                | (u128::from(encoded_strides[pair * 2 + 1]) << 36);
            let start = 36 + pair * 9;
            bytes[start..start + 9].copy_from_slice(&packed.to_le_bytes()[..9]);
        }

        for (axis, dimension) in self.box_shape.iter().copied().enumerate() {
            let limit = if self.im2col.is_some() && axis == 1 {
                1024
            } else {
                MAX_BOX_DIMENSION
            };
            if dimension == 0 || dimension > limit {
                return Err(OpError::invalid(format!(
                    "TensorMap box dimension {axis}={dimension} is outside 1..={limit}"
                )));
            }
            bytes[54 + axis] = ((dimension - 1) & 255) as u8;
        }

        bytes[59] = u8::try_from(self.rank).expect("bounded TensorMap rank fits u8")
            | (self.element_type.image_code() << 3);
        let fp4 = table_code(&FP4_LAYOUT_CODES, &self.fp4_shared_layout).expect("every FP4 layout has a code");
        let swizzle = table_code(&SWIZZLE_MODES, &self.swizzle_bytes).ok_or_else(|| {
            OpError::invalid(format!(
                "NumSim TensorMap image cannot encode {}B swizzle",
                self.swizzle_bytes.unwrap_or_default()
            ))
        })?;
        bytes[60] = fp4
            | ((swizzle & 3) << 2)
            | ((swizzle & 4) << 4)
            | (self.fill_mode.code() << 4)
            | HOST_ADDRESS_FLAG
            | TENSOR_MAP_FLAG_MAGIC;

        let mut encoded_element_strides = 0_u16;
        for (axis, stride) in self.element_strides.iter().copied().enumerate() {
            if stride == 0 || stride > MAX_ELEMENT_STRIDE {
                return Err(OpError::invalid(format!(
                    "TensorMap element stride {axis}={stride} is outside 1..=8"
                )));
            }
            encoded_element_strides |= u16::try_from(stride - 1)
                .expect("bounded TensorMap element stride minus one fits u16")
                << (axis * 3);
        }
        bytes[61..63].copy_from_slice(&encoded_element_strides.to_le_bytes());
        bytes[63] = match table_code(&INTERLEAVE_LAYOUTS, &self.interleave_bytes) {
            Some(code) => TENSOR_MAP_MAGIC - code,
            None => return Err(OpError::invalid("TensorMap interleave must be 16B or 32B")),
        };
        bytes[63] |= self.swizzle_atomicity.tag_bits();
        if let Some(im2col) = &self.im2col {
            bytes[63] |= 0x10;
            for (i, value) in im2col.lower.iter().chain(&im2col.upper).enumerate() {
                bytes[64 + i * 2..66 + i * 2].copy_from_slice(&value.to_le_bytes());
            }
            bytes[76] = ((self.box_shape[1] - 1) >> 8) as u8 | (u8::from(im2col.wide) << 2);
        }
        Ok(bytes)
    }

    pub fn decode(bytes: &[u8]) -> OpResult<Self> {
        if bytes.len() < TENSOR_MAP_PAYLOAD_BYTES
            || bytes.len() != tensor_map_payload_bytes(bytes[63])
        {
            return Err(OpError::invalid(format!(
                "NumSim TensorMap payload length disagrees with format tag: {} bytes",
                bytes.len()
            )));
        }
        if !tensor_map_has_magic(bytes[63]) {
            return Err(OpError::invalid("NumSim TensorMap image has invalid magic"));
        }
        let rank = usize::from(bytes[59] & 0b111);
        if rank == 0 || rank > 5 {
            return Err(OpError::invalid(format!(
                "NumSim TensorMap image rank must be in 1..=5, got {rank}"
            )));
        }
        let element_type = TensorMapElementType::from_image_code(bytes[59] >> 3)?;
        // The tag is 0xA7 minus the interleave code (A5..=A7, checked above).
        let interleave_bytes = INTERLEAVE_LAYOUTS[usize::from(TENSOR_MAP_MAGIC - (bytes[63] & !0x58))];
        let flags = bytes[60];
        if flags & 0x80 != TENSOR_MAP_FLAG_MAGIC {
            return Err(OpError::invalid(
                "NumSim TensorMap image has invalid flag magic",
            ));
        }
        let fp4_shared_layout = table_entry(&FP4_LAYOUT_CODES, u64::from(flags & 0b11)).ok_or_else(|| {
            OpError::invalid(format!("NumSim TensorMap image has unknown FP4 layout code {}", flags & 0b11))
        })?;
        let swizzle_bytes = table_entry(&SWIZZLE_MODES, u64::from(((flags >> 2) & 0b11) | ((flags >> 4) & 4)))
            .ok_or_else(|| OpError::invalid("NumSim TensorMap image has invalid swizzle code"))?;
        let fill_mode = TensorMapFillMode::from_code(u64::from((flags >> 4) & 1)).expect("one-bit fill code");
        let global_address = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let mut physical_global_shape = [0_usize; 5];
        for (axis, dimension) in physical_global_shape.iter_mut().enumerate() {
            let start = 16 + axis * 4;
            let encoded = u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap());
            let decoded = if encoded == 0 {
                MAX_GLOBAL_DIMENSION
            } else {
                u128::from(encoded)
            };
            *dimension = usize::try_from(decoded).map_err(|_| {
                OpError::invalid(format!(
                    "TensorMap global dimension {axis} does not fit usize"
                ))
            })?;
        }
        let mut physical_global_strides = [0_usize; 4];
        let stride_mask = (1_u128 << 36) - 1;
        for pair in 0..2 {
            let start = 36 + pair * 9;
            let mut packed_bytes = [0_u8; 16];
            packed_bytes[..9].copy_from_slice(&bytes[start..start + 9]);
            let packed = u128::from_le_bytes(packed_bytes);
            for item in 0..2 {
                let axis = pair * 2 + item;
                let units = (packed >> (item * 36)) & stride_mask;
                physical_global_strides[axis] = usize::try_from(units << 4).map_err(|_| {
                    OpError::invalid(format!("TensorMap global stride {axis} does not fit usize"))
                })?;
            }
        }
        let mut box_shape = [1_usize; 5];
        for (axis, dimension) in box_shape.iter_mut().enumerate() {
            *dimension = usize::from(bytes[54 + axis]) + 1;
        }
        let im2col = if bytes[63] & 0x10 != 0 {
            if rank < 3
                || bytes[76] & !7 != 0
                || bytes[77..80].iter().any(|b| *b != 0)
                || box_shape[2..].iter().any(|dimension| *dimension != 1)
            {
                return Err(OpError::invalid("invalid im2col TensorMap extension"));
            }
            box_shape[1] += usize::from(bytes[76] & 3) << 8;
            Some(TensorMapIm2col {
                lower: std::array::from_fn(|i| {
                    i16::from_le_bytes(bytes[64 + i * 2..66 + i * 2].try_into().unwrap())
                }),
                upper: std::array::from_fn(|i| {
                    i16::from_le_bytes(bytes[70 + i * 2..72 + i * 2].try_into().unwrap())
                }),
                wide: bytes[76] & 4 != 0,
            })
        } else {
            None
        };
        let encoded_element_strides = u16::from_le_bytes(bytes[61..63].try_into().unwrap());
        let mut element_strides = [1_usize; 5];
        for (axis, stride) in element_strides.iter_mut().enumerate() {
            *stride = usize::from((encoded_element_strides >> (axis * 3)) & 0b111) + 1;
        }
        // An image naming an allocation id plus a byte offset is never
        // written here, so it is outside the model.
        if flags & HOST_ADDRESS_FLAG == 0 || bytes[8..16].iter().any(|byte| *byte != 0) {
            return Err(OpError::unsupported(
                "TensorMap image is relocated to an allocation id, not a global virtual address",
            ));
        }
        Ok(Self {
            global_address,
            rank,
            physical_global_shape,
            physical_global_strides,
            box_shape,
            element_strides,
            element_type,
            interleave_bytes,
            fp4_shared_layout,
            swizzle_bytes,
            swizzle_atomicity: SwizzleAtomicity::from_tag(bytes[63]),
            fill_mode,
            im2col,
        })
    }

    pub fn decode_descriptor(descriptor: &[u8]) -> OpResult<Self> {
        if descriptor.len() < TENSOR_MAP_DESCRIPTOR_BYTES {
            return Err(OpError::invalid(format!(
                "TensorMap descriptor requires {TENSOR_MAP_DESCRIPTOR_BYTES} bytes, but only {} remain",
                descriptor.len()
            )));
        }
        Self::decode(&descriptor[..tensor_map_payload_bytes(descriptor[63])])
    }

    pub fn write_descriptor(&self, descriptor: &mut [u8]) -> OpResult<()> {
        if descriptor.len() < TENSOR_MAP_DESCRIPTOR_BYTES {
            return Err(OpError::invalid(format!(
                "TensorMap descriptor requires {TENSOR_MAP_DESCRIPTOR_BYTES} bytes, but only {} remain",
                descriptor.len()
            )));
        }
        let encoded = self.encode()?;
        descriptor[..encoded.len()].copy_from_slice(&encoded);
        Ok(())
    }

    pub fn replace_global_dimension(&mut self, index: usize, value: usize) -> OpResult<()> {
        if index >= self.physical_global_shape.len() || value as u128 >= MAX_GLOBAL_DIMENSION {
            return Err(OpError::invalid(format!(
                "TensorMap global dimension field {index}={value} is outside descriptor ranges"
            )));
        }
        self.physical_global_shape[index] = if value == 0 {
            usize::try_from(MAX_GLOBAL_DIMENSION)
                .map_err(|_| OpError::invalid("TensorMap dimension 2^32 does not fit usize"))?
        } else {
            value
        };
        Ok(())
    }

    pub fn replace_global_stride(&mut self, index: usize, value: usize) -> OpResult<()> {
        if index >= self.physical_global_strides.len()
            || value as u128 >= MAX_GLOBAL_STRIDE
            || (value != 0 && !value.is_multiple_of(16))
        {
            return Err(OpError::invalid(format!(
                "TensorMap global stride field {index}={value} is outside descriptor ranges"
            )));
        }
        self.physical_global_strides[index] = value;
        Ok(())
    }

    /// Cross-field legality is checked when the updated image is
    /// materialized: several replace instructions may be needed to build a
    /// valid new shape. `GlobalStrideUpper` exists only as a TMA override
    /// operand ([`Self::apply_overrides`]).
    pub fn replace_field(&mut self, field: TmapField, index: Option<usize>, value: u64) -> OpResult<()> {
        use TmapField as F;
        let per_dim = matches!(field, F::BoxDim | F::GlobalDim | F::GlobalStride | F::ElementStride);
        if per_dim != index.is_some() {
            return Err(OpError::invalid(format!(
                "tensormap.replace {field:?} {} an ordinal",
                if per_dim { "requires" } else { "does not take" }
            )));
        }
        // An ordinal outside the descriptor's slots (5 dimensions, 4 stored
        // strides) is an operand error. Ordinals between the current rank and
        // the last slot are legal and kept, as in PTX: kernels rewrite every
        // slot, or raise the rank afterwards.
        let index = index.unwrap_or_default();
        let slots = if field == F::GlobalStride { 4 } else { 5 };
        if per_dim && index >= slots {
            return Err(OpError::invalid(format!(
                "tensormap.replace {field:?} ordinal {index} is outside the descriptor's {slots} slots"
            )));
        }
        let not_modeled = |name: &str| {
            let index = per_dim.then_some(index);
            OpError::unsupported(format!("TensorMap replacement {name}[{index:?}]={value} is not modeled"))
        };
        let size = usize::try_from(value)
            .map_err(|_| OpError::invalid(format!("TensorMap replacement value {value} does not fit usize")))?;
        match field {
            F::GlobalAddress => {
                if !value.is_multiple_of(16) {
                    return Err(OpError::invalid("tensormap.replace global_address must be 16-byte aligned"));
                }
                self.global_address = value;
            }
            F::GlobalDim => self.replace_global_dimension(index, size)?,
            F::GlobalStride => self.replace_global_stride(index, size)?,
            F::BoxDim | F::ElementStride => {
                let (dimensions, limit, name) = if field == F::BoxDim {
                    (&mut self.box_shape, MAX_BOX_DIMENSION, "box_dim")
                } else {
                    (&mut self.element_strides, MAX_ELEMENT_STRIDE, "element_stride")
                };
                if size == 0 || size > limit {
                    return Err(OpError::invalid(format!(
                        "TensorMap {name}[{index}]={value} is outside descriptor ranges (ord 0..4, value 1..={limit})"
                    )));
                }
                dimensions[index] = size;
            }
            F::Rank if size < 5 => self.rank = size + 1,
            F::Rank => return Err(not_modeled("rank")),
            F::InterleaveLayout => {
                self.interleave_bytes = table_entry(&INTERLEAVE_LAYOUTS, value).ok_or_else(|| not_modeled("interleave_layout"))?;
            }
            F::ElemType => {
                self.element_type = TensorMapElementType::from_ptx_elemtype(size)?;
                // Packed FP4 layout belongs to the old element type.
                self.fp4_shared_layout = None;
            }
            F::FillMode => self.fill_mode = TensorMapFillMode::from_code(value).ok_or_else(|| not_modeled("fill_mode"))?,
            F::SwizzleMode => {
                self.swizzle_bytes = table_entry(&SWIZZLE_MODES, value).ok_or_else(|| not_modeled("swizzle_mode"))?;
            }
            F::SwizzleAtomicity => {
                self.swizzle_atomicity = SwizzleAtomicity::from_code(value).ok_or_else(|| {
                    OpError::invalid(format!("tensormap.replace swizzle_atomicity value {value} is invalid"))
                })?;
            }
            F::GlobalStrideUpper => {
                return Err(OpError::invalid(
                    "GlobalStrideUpper is an override operand: use TensorMapDesc::apply_overrides",
                ))
            }
        }
        Ok(())
    }

    /// The caller applies the address part, to a copy: the source descriptor
    /// is not mutated.
    pub fn apply_overrides(
        &mut self,
        rank: usize,
        dimensions: &[i64],
        lower_strides: &[i64],
        upper_strides: i64,
        coordinates: &[i64],
    ) -> OpResult<()> {
        if dimensions.is_empty() {
            if !lower_strides.is_empty() || upper_strides != 0 {
                return Err(OpError::invalid(
                    "TMA stride override requires dimension override",
                ));
            }
            return Ok(());
        }
        if dimensions.len() != rank || lower_strides.len() != rank - 1 || coordinates.len() != rank
        {
            return Err(OpError::invalid(
                "TMA override rank/operand counts disagree",
            ));
        }
        if coordinates.iter().any(|coordinate| *coordinate != 0) {
            return Err(OpError::invalid(
                "TMA attribute override requires zero coordinates",
            ));
        }
        for (axis, &dimension) in dimensions.iter().enumerate() {
            if !(1..=255).contains(&dimension) {
                return Err(OpError::invalid(
                    "TMA override dimension must be a nonzero 8-bit value",
                ));
            }
            self.replace_global_dimension(axis, dimension as usize)?;
        }
        let upper = u16::try_from(upper_strides)
            .map_err(|_| OpError::invalid("TMA upper strides must fit 16 bits"))?;
        if u32::from(upper) >> (4 * (rank - 1)) != 0 {
            return Err(OpError::invalid(
                "TMA upper strides have nonzero unused bits",
            ));
        }
        for (axis, &lower) in lower_strides.iter().enumerate() {
            let lower = u32::try_from(lower)
                .map_err(|_| OpError::invalid("TMA lower stride must fit 32 bits"))?;
            let high = u64::from((upper >> (4 * axis)) & 15);
            let stride = usize::try_from((u64::from(lower) | (high << 32)) << 4)
                .map_err(|_| OpError::invalid("TMA stride does not fit usize"))?;
            self.replace_global_stride(axis, stride)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "descriptor_tests.rs"]
mod tests;
