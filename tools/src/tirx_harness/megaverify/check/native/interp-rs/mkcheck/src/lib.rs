//! The MK checker: it reads the engine's effects (tools/docs/megaverify/effect-contract.md) and checks the program's decomposition
//! into Tile instances. Each instance checks itself with private clocks (`intra`); between instances only shares move
//! (`inter`), never those clocks or accesses.

mod asynchronous;
mod cert;
mod checker;
mod counter;
mod counter_link;
mod effect;
mod events;
mod fasthash;
mod generation;
mod inter;
mod lamport;
mod intra;
mod launch;
mod launcher;
mod lifetime;
mod link;
mod memory;
mod payload;
mod pdl;
mod pipeline;
mod placement;
mod prof;
mod region;
mod report;
mod state;
mod step;
mod synchronization;
mod word_history;

pub use checker::EffectChecker;
pub use effect::CheckFailure;
pub use launch::LaunchReport;
pub(crate) use effect::*;
use state::*;
