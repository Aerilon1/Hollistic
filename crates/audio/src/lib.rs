//! The logic of the engine's `audio` and `audio_bus` command modules, below the
//! engine so that editing the commands' `Session` code does not recompile it (and the other way
//! round). The engine modules keep the `CommandSpec`s, the `*_p` parsers, the analysis jobs and
//! everything that touches a `Session`; this crate holds what needs only project / time / effects
//! / render types:
//!
//! * [`meter`]: the preview loudness meter's snapshot slot (`audio.meter`).
//! * [`measure`]: measuring a comp's mix (`audio.analyzeLoudness`, `audio.normalize`).
//! * [`normalize`]: Normalize Audio's planning (clip groups, the gain, the measuring copy, the
//!   result).
//! * [`eq`]: `audio.eqPreset`'s EQ lookup and the preset write.
//! * [`bus`]: track / master audio buses (`audio.bus.*`, `audio.duck`).
//!
//! A refusal is a [`Fault`]; the engine turns it into its `EngineError` with the command name.

pub mod bus;
pub mod eq;
pub mod measure;
pub mod meter;
pub mod normalize;
pub mod record;
pub mod voice; // Hollistic: Clean Up Voice // Hollistic: Record Voice-Over (the take, the WAV, a synthetic microphone)

/// Why a step of an audio command failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    /// The composition (or its edit) is gone.
    NoComp,
    /// Bad parameters, with the message the command reports.
    Bad(String),
}

impl Fault {
    /// A `Bad` fault.
    pub fn bad(msg: impl Into<String>) -> Self {
        Fault::Bad(msg.into())
    }
}

/// The crate's result.
pub type Result<T> = std::result::Result<T, Fault>;
