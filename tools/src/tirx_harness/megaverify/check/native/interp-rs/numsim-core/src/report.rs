//! Status rules: `Error` requires proof; `Review` is one precise advisory;
//! `Incomplete` means coverage cannot support a claim and is never success.

use crate::arena::{AllocId, ByteSpan, Space};
use crate::observe::Actor;
use crate::site::SiteId;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Status {
    Error,
    Review,
    Incomplete,
}

/// The snake_case serde name is the stable public identifier.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FindingKind {
    DataRace,
    ProxyRace,
    AsyncRace,
    UninitRead,
    OutOfBounds,
    Misaligned,
    Trap,
    RuntimeError,
    Deadlock,
    NonConfluent,
    AsyncLifetime,
    TmemLifetimeReview,
    ScopeMismatch,
    UndeclaredProtocolWord,
    CrossCtaAsyncOrder,
    AliasStaleRead,
    SignalWriteNotRecorded,
    SignalProtocolError,
    BarrierMismatch,
    MbarrierMisuse,
    AsyncGroupMisuse,
    TmemMisuse,
    RegPoolMisuse,
    UnwaitedAsync,
    BudgetExhausted,
    Unsupported,
    /// Escape hatch for a new kind during development; must be promoted
    /// to a real variant before merge.
    Other(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Evidence {
    pub role: String,
    pub kernel: u32,
    pub site: SiteId,
    pub actor: Option<Actor>,
    pub buffer: Option<String>,
    pub space: Option<Space>,
    pub alloc: Option<AllocId>,
    /// Allocation-relative.
    pub bytes: Option<ByteSpan>,
    pub detail: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Finding {
    pub kind: FindingKind,
    pub status: Status,
    pub message: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub attrs: BTreeMap<String, serde_json::Value>,
    pub sites: Vec<SiteId>,
    pub evidence: Vec<Evidence>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Clean,
    Review,
    Incomplete,
    Error,
}

impl Verdict {
    pub fn of(findings: &[Finding]) -> Verdict {
        let mut v = Verdict::Clean;
        for f in findings {
            let fv = match f.status {
                Status::Error => Verdict::Error,
                Status::Incomplete => Verdict::Incomplete,
                Status::Review => Verdict::Review,
            };
            if fv > v {
                v = fv;
            }
        }
        v
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Report {
    pub tool: String,
    pub launch: u32,
    pub verdict: Verdict,
    pub findings: Vec<Finding>,
    pub coverage: Vec<(String, u64)>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub meta: BTreeMap<String, serde_json::Value>,
}

impl Report {
    pub fn new(tool: &str, findings: Vec<Finding>) -> Report {
        Report { tool: tool.to_string(), launch: 0, verdict: Verdict::of(&findings), findings, coverage: Vec::new(), meta: BTreeMap::new() }
    }
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("Report is serializable")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn verdict_order() {
        let f = |status| Finding {
            kind: FindingKind::DataRace,
            status,
            message: String::new(),
            attrs: BTreeMap::new(),
            sites: vec![],
            evidence: vec![],
        };
        assert_eq!(Verdict::of(&[]), Verdict::Clean);
        assert_eq!(Verdict::of(&[f(Status::Review), f(Status::Incomplete)]), Verdict::Incomplete);
        assert_eq!(Verdict::of(&[f(Status::Error), f(Status::Incomplete)]), Verdict::Error);
        let j = Report::new("racecheck", vec![f(Status::Review)]).to_json();
        assert!(j.contains("\"data_race\""));
    }
}
