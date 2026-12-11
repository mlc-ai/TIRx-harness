//! Every instruction that can produce a finding or an event has a site; pure
//! ALU instructions use `SiteId::NONE`.

use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SiteId(pub u32);

impl SiteId {
    pub const NONE: SiteId = SiteId(u32::MAX);
    pub const fn is_none(self) -> bool {
        self.0 == u32::MAX
    }
}

impl fmt::Display for SiteId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_none() {
            f.write_str("s?")
        } else {
            write!(f, "s{}", self.0)
        }
    }
}

/// 1-based lines and columns; 0 = unknown.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Span {
    #[serde(deserialize_with = "crate::program::required")]
    pub file: Option<String>,
    pub line: u32,
    pub col: u32,
    pub end_line: u32,
    pub end_col: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "SiteInfoWire", into = "SiteInfoWire")]
pub struct SiteInfo {
    pub kind: String,
    /// Innermost first.
    pub spans: Vec<Span>,
    pub op_name: String,
    pub text: String,
    pub dtype: Option<String>,
    pub buffers: Vec<Option<String>>,
}

impl SiteInfo {
    pub fn buffer(&self) -> Option<&str> {
        self.buffers.first().and_then(|b| b.as_deref())
    }
    pub fn buffer_of(&self, operand: u8) -> Option<&str> {
        self.buffers.get(operand as usize).and_then(|b| b.as_deref())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SiteInfoWire {
    kind: String,
    spans: Vec<Span>,
    op_name: String,
    text: String,
    #[serde(deserialize_with = "crate::program::required")]
    dtype: Option<String>,
    #[serde(default)]
    buffer: Option<String>,
    #[serde(default)]
    buffers: Option<Vec<Option<String>>>,
}

impl From<SiteInfoWire> for SiteInfo {
    fn from(w: SiteInfoWire) -> SiteInfo {
        let buffers = match (w.buffers, w.buffer) {
            (Some(b), _) => b,
            (None, Some(b)) => vec![Some(b)],
            (None, None) => Vec::new(),
        };
        SiteInfo { kind: w.kind, spans: w.spans, op_name: w.op_name, text: w.text, dtype: w.dtype, buffers }
    }
}

impl From<SiteInfo> for SiteInfoWire {
    fn from(s: SiteInfo) -> SiteInfoWire {
        let buffer = s.buffer().map(str::to_string);
        SiteInfoWire { kind: s.kind, spans: s.spans, op_name: s.op_name, text: s.text, dtype: s.dtype, buffer, buffers: Some(s.buffers) }
    }
}
