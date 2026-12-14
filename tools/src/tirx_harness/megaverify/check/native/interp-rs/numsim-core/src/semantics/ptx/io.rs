use super::super::{OpError, OpResult, PtxIo};
use crate::dtype::Ty;

macro_rules! each_lane {
    ($io:ident, |$lane:ident| $body:expr) => {
        for $lane in 0..$crate::value::WARP_SIZE {
            if $io.mask.contains($lane) {
                $body;
            }
        }
    };
}
pub(super) use each_lane;

#[inline(always)]
pub(super) fn f32_of(value: u64) -> f32 {
    f32::from_bits(value as u32)
}

#[inline(always)]
pub(super) fn bits32(value: f32) -> u64 {
    u64::from(value.to_bits())
}

#[inline]
pub(super) fn f32_at(io: &PtxIo<'_>, src: usize, lane: usize) -> f32 {
    f32_of(io.srcs[src][lane])
}

pub(in crate::semantics) type Slot = (&'static str, &'static [&'static str], bool);

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::semantics) struct Mods {
    pub pairs: Vec<(String, String)>,
}

impl Mods {
    pub fn parse(mods: &[String]) -> Mods {
        Mods {
            pairs: mods
                .iter()
                .filter(|m| !m.is_empty())
                .map(|m| match m.split_once('=') {
                    Some((slot, token)) => (slot.to_string(), token.to_string()),
                    None => (String::new(), m.clone()),
                })
                .collect(),
        }
    }
    pub fn get(&self, slot: &str) -> Option<&str> {
        self.pairs.iter().find(|(s, _)| s == slot).map(|(_, t)| t.as_str())
    }
    pub fn has(&self, token: &str) -> bool {
        self.pairs.iter().any(|(_, t)| t == token)
    }
    pub fn req(&self, slot: &str, op: &str) -> OpResult<&str> {
        self.get(slot)
            .ok_or_else(|| OpError::unsupported(format!("{op}: missing modifier slot `{slot}` in {:?}", self.pairs)))
    }
    pub fn normalize(&self, slots: &[Slot], op: &str) -> OpResult<Mods> {
        let mut assigned: Vec<Option<String>> = vec![None; slots.len()];
        let mut cursor = 0usize;
        for (slot, token) in &self.pairs {
            let index = if slot.is_empty() {
                (cursor..slots.len())
                    .find(|&i| assigned[i].is_none() && slots[i].1.contains(&token.as_str()))
                    .ok_or_else(|| OpError::unsupported(format!("{op}: unmodeled modifier `{token}`")))?
            } else {
                let i = slots
                    .iter()
                    .position(|(s, _, _)| s == slot)
                    .ok_or_else(|| OpError::unsupported(format!("{op}: unmodeled modifier {slot}={token}")))?;
                if !slots[i].1.contains(&token.as_str()) {
                    return Err(OpError::unsupported(format!("{op}: {slot}={token} outside {:?}", slots[i].1)));
                }
                i
            };
            if assigned[index].is_some() {
                return Err(OpError::unsupported(format!("{op}: repeated modifier slot {}", slots[index].0)));
            }
            assigned[index] = Some(token.clone());
            cursor = index + 1;
        }
        let mut pairs = Vec::new();
        for ((name, _, optional), token) in slots.iter().zip(assigned) {
            match token {
                Some(token) => pairs.push((name.to_string(), token)),
                None if !optional => {
                    return Err(OpError::unsupported(format!("{op}: missing modifier slot `{name}`")))
                }
                None => {}
            }
        }
        Ok(Mods { pairs })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::semantics) struct Operands {
    pub dst_tys: Vec<Ty>,
    pub src_tys: Vec<Ty>,
    pub dst_off: Vec<usize>,
    pub src_off: Vec<usize>,
}

impl Operands {
    pub fn new(dst_tys: &[Ty], src_tys: &[Ty]) -> Operands {
        let offsets = |tys: &[Ty]| {
            let mut at = 0usize;
            tys.iter()
                .map(|ty| {
                    let here = at;
                    at += ty.slots() as usize;
                    here
                })
                .collect::<Vec<_>>()
        };
        Operands {
            dst_off: offsets(dst_tys),
            src_off: offsets(src_tys),
            dst_tys: dst_tys.to_vec(),
            src_tys: src_tys.to_vec(),
        }
    }
    pub fn arity(&self, dsts: usize, srcs: usize, op: &str) -> OpResult<()> {
        if self.dst_tys.len() != dsts || self.src_tys.len() != srcs {
            return Err(OpError::unsupported(format!(
                "{op}: expected {dsts} dst / {srcs} src registers, got {:?} / {:?}",
                self.dst_tys, self.src_tys
            )));
        }
        Ok(())
    }
    #[inline]
    pub fn src(&self, io: &PtxIo<'_>, i: usize, lane: usize) -> u64 {
        io.srcs[self.src_off[i]][lane]
    }
    #[inline]
    pub fn src128(&self, io: &PtxIo<'_>, i: usize, lane: usize) -> u128 {
        let off = self.src_off[i];
        let lo = io.srcs[off][lane] as u128;
        if self.src_tys[i].slots() > 1 {
            lo | ((io.srcs[off + 1][lane] as u128) << 64)
        } else {
            lo
        }
    }
    #[inline]
    pub fn put(&self, io: &mut PtxIo<'_>, i: usize, lane: usize, bits: u64, ptx_bits: u32, signed: bool) {
        let ty = self.dst_tys[i];
        let carrier = ty.bits().min(64);
        let mut value = if ptx_bits >= 64 { bits } else { bits & ((1u64 << ptx_bits) - 1) };
        if signed && ptx_bits < 64 && ptx_bits > 0 && (value >> (ptx_bits - 1)) & 1 == 1 {
            value |= !0u64 << ptx_bits;
        }
        if carrier < 64 {
            value &= (1u64 << carrier) - 1;
        }
        io.dsts[self.dst_off[i]][lane] = value;
        if ty.slots() > 1 {
            let negative = signed && ptx_bits > 0 && ptx_bits <= 64 && (value >> 63) & 1 == 1;
            io.dsts[self.dst_off[i] + 1][lane] = if negative { u64::MAX } else { 0 };
        }
    }
    #[inline]
    pub fn put128(&self, io: &mut PtxIo<'_>, i: usize, lane: usize, bits: u128) {
        let off = self.dst_off[i];
        io.dsts[off][lane] = bits as u64;
        if self.dst_tys[i].slots() > 1 {
            io.dsts[off + 1][lane] = (bits >> 64) as u64;
        }
    }
}
