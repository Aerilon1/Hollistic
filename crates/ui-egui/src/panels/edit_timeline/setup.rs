//! Project Setup and the sequences seen (Hollistic: the Export window is `export.rs`) (split out of `panels/edit_timeline.rs`; a pure move).

use super::*;

// ---------------------------------------------------------------- Project Setup

/// Size and rate presets: (label, width, height, fps).
pub(super) const PRESETS: &[(&str, u32, u32, f64)] = &[
    ("HD 1080p · 30 fps", 1920, 1080, 30.0),
    ("HD 1080p · 60 fps", 1920, 1080, 60.0),
    ("HD 1080p · 24 fps", 1920, 1080, 24.0),
    ("4K UHD · 30 fps", 3840, 2160, 30.0),
    ("4K UHD · 60 fps", 3840, 2160, 60.0),
    ("Vertical 1080×1920 · 30 fps", 1080, 1920, 30.0),
    ("Square 1080×1080 · 30 fps", 1080, 1080, 30.0),
    ("HD 720p · 30 fps", 1280, 720, 30.0),
];
pub(super) const RATES: &[f64] = &[23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0];
pub(super) const SAMPLE_RATES: &[u32] = &[44_100, 48_000, 96_000];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct SetupDraft {
    pub(super) name: String,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) fps: f64,
    pub(super) minutes: f64,
    pub(super) background: [f32; 3],
    pub(super) sample_rate: u32,
    pub(super) classic: bool,
    /// Settings ▸ Editing's defaults for the new sequence's tracks, ripple and default
    /// transition. Never saved with the draft: they are read from the prefs when the dialog first
    /// draws (`seed`), so the Settings page and the dialog agree.
    #[serde(skip)]
    pub(super) video_tracks: u32,
    #[serde(skip)]
    pub(super) audio_tracks: u32,
    #[serde(skip)]
    pub(super) ripple: String,
    #[serde(skip)]
    pub(super) transition_s: f64,
    #[serde(skip)]
    pub(super) seeded: bool,
}

impl SetupDraft {
    /// The editing fields from Settings ▸ Editing.
    pub(super) fn seed(&mut self, e: &effectcraft_engine::prefs_editing::EditingPrefs) {
        self.video_tracks = e.video_tracks;
        self.audio_tracks = e.audio_tracks;
        self.ripple = e.ripple.clone();
        self.transition_s = e.transition_s;
        self.seeded = true;
    }

    /// The `prefs.set` values that make Settings ▸ Editing match this draft (the
    /// dialog remembers its last tracks, ripple and transition there); empty when it already does.
    pub(super) fn pref_changes(&self, e: &effectcraft_engine::prefs_editing::EditingPrefs) -> serde_json::Map<String, Value> {
        let mut m = serde_json::Map::new();
        if self.video_tracks != e.video_tracks {
            m.insert("editing.videoTracks".into(), json!(self.video_tracks));
        }
        if self.audio_tracks != e.audio_tracks {
            m.insert("editing.audioTracks".into(), json!(self.audio_tracks));
        }
        if self.ripple != e.ripple {
            m.insert("editing.ripple".into(), json!(self.ripple));
        }
        if (self.transition_s - e.transition_s).abs() > 1e-9 {
            m.insert("editing.transitionS".into(), json!(self.transition_s));
        }
        m
    }
}

impl Default for SetupDraft {
    fn default() -> Self {
        SetupDraft {
            name: "Sequence 1".into(),
            width: 1920,
            height: 1080,
            fps: 30.0,
            minutes: 1.0,
            background: [0.0, 0.0, 0.0],
            sample_rate: 48_000,
            classic: false,
            video_tracks: 2,
            audio_tracks: 2,
            ripple: "off".into(),
            transition_s: 1.0,
            seeded: false,
        }
    }
}

pub(super) fn setup_id() -> egui::Id {
    egui::Id::unique("edit-project-setup")
}
pub(super) fn setup_last_id() -> egui::Id {
    egui::Id::unique("edit-project-setup-last")
}
fn setup_off_id() -> egui::Id {
    egui::Id::unique("edit-project-setup-off")
}
pub(super) fn setup_seen_id() -> egui::Id {
    egui::Id::unique("edit-project-setup-seen")
}
/// Whether the open Project Setup was shown over an empty project.
pub(super) fn setup_empty_id() -> egui::Id {
    egui::Id::unique("edit-project-setup-empty")
}

/// The project File ▸ New Project just made doesn't open Project Setup (a new project made
/// over the control channel's `engine.execute`, which opens no dialogs).
pub fn skip_setup(app: &EffectcraftApp, ctx: &egui::Context) {
    let n = app.session.journal.len();
    ctx.data_mut(|d| d.insert_temp(setup_seen_id(), n));
}

/// Open the Project Setup dialog (File ▸ New ▸ Project Setup…, the empty viewer's button).
pub fn open_setup(ctx: &egui::Context) {
    let last: SetupDraft = ctx.data_mut(|d| d.get_persisted(setup_last_id())).unwrap_or_default();
    ctx.data_mut(|d| d.insert_temp(setup_id(), last));
}

/// What `open_editing_for_new_sequence` compares with the next frame.
#[derive(Clone)]
struct SequencesSeen {
    ids: Vec<u64>,
    journal: usize,
    path: Option<String>,
}

fn sequences_seen_id() -> egui::Id {
    egui::Id::unique("edit-sequences-seen")
}

/// A sequence that starts (Project Setup, New Sequence, New Sequence from Footage)
/// opens the Editing workspace, from any built-in workspace. A project loaded from disk, a
/// sequence that was already in the project, and a workspace the user saved under their own name
/// are left alone.
pub(super) fn open_editing_for_new_sequence(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let now = SequencesSeen { ids: super::project_seq::sequence_ids(&app.session.project), journal: app.session.journal.len(), path: app.session.path.clone() };
    let prev = ctx.data(|d| d.get_temp::<SequencesSeen>(sequences_seen_id()));
    ctx.data_mut(|d| d.insert_temp(sequences_seen_id(), now.clone()));
    let Some(prev) = prev else { return };
    // Opening a project from disk changes the path to the file's.
    if prev.path != now.path && now.path.is_some() {
        return;
    }
    let Some(active) = app.session.active_comp_id() else { return };
    if !now.ids.contains(&active.0) || prev.ids.contains(&active.0) {
        return;
    }
    let from = prev.journal.min(app.session.journal.len());
    let started = app.session.journal[from..].iter().any(|(c, _)| matches!(c.as_str(), "sequence.new" | "sequence.fromFootage" | "project.setup"));
    if started && app.ui.workspace != "Editing" && crate::dock::WORKSPACES.contains(&app.ui.workspace.as_str()) {
        app.set_workspace("Editing");
    }
}

/// The old "Show Project Setup for new projects" choice lived in egui memory
/// (`setup_off_id`). It is read once into Settings ▸ Editing and then forgotten; the size, rate and
/// name the dialog remembers (`setup_last_id`) stay in memory.
pub(super) fn migrate_setup_memory(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let Some(old) = ctx.data_mut(|d| d.get_persisted::<bool>(setup_off_id())) else { return };
    ctx.data_mut(|d| d.remove::<bool>(setup_off_id()));
    if old && app.session.prefs.editing.show_setup_for_new {
        let r = app.session.execute("prefs.set", json!({"key": "editing.showSetupForNew", "value": false}));
        if let Err(e) = r {
            app.ui.status = e.to_string();
        }
    }
}
