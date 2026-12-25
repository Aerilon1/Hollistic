//! The first-run setup guide's bookkeeping (`Prefs::setup`), kept with the other settings
//! (so a portable folder carries it). Not a Settings page: `setup.firstRun` reads and writes it.

use serde::{Deserialize, Serialize};

/// The guide's version: raise it when the guide has something new to show everyone once more.
pub const GUIDE_VERSION: u32 = 1;

/// What the setup guide remembers.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SetupPrefs {
    /// The guide version last finished or dismissed (0: never shown).
    pub guide_done: u32,
}

impl SetupPrefs {
    /// The guide should show (it was never finished, or a newer one exists).
    pub fn guide_due(&self) -> bool {
        self.guide_done < GUIDE_VERSION
    }
}
