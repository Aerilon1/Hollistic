//! Settings ▸ Editing (`Prefs::editing`): what a new sequence starts with (tracks,
//! ripple, auto-crossfade, the default transition and its curve), how long a still lasts in a
//! sequence, whether File ▸ New Project asks Project Setup first, and the automatic Frame Mix of
//! clips whose frame rate differs from the sequence's. Before this the Project Setup dialog kept
//! its choices in egui memory (lost with the UI state, invisible to agents).
//!
//! The defaults are what a sequence got before the page existed (two video and two audio tracks,
//! Ripple Off, a 1 s Smooth transition, still length from Settings ▸ Import ▸ Still Duration):
//! changing a default would change every `sequence.new {}` an agent or a test makes.

use effectcraft_project::edit_sequence::{EditLayout, FadeCurve, RippleMode};
use effectcraft_sequence_edit::ClipFit;
use effectcraft_time::Tick;
use serde::{Deserialize, Serialize};

/// The Ripple choices of the page: (label, value). The values are what `sequence.settings` takes.
pub const RIPPLE_CHOICES: &[(&str, &str)] = &[("Off", "off"), ("Per Track", "track"), ("All Tracks", "all")];

/// The default fade / transition curves: (label, value) of [`FadeCurve`].
pub const CURVE_CHOICES: &[(&str, &str)] = &[("Linear", "linear"), ("Smooth", "smooth"), ("Fast", "fast"), ("Slow", "slow"), ("Sharp", "sharp")];

/// Scale Clips to Sequence: (label, value) of [`ClipFit`].
pub const SCALE_CHOICES: &[(&str, &str)] = &[("None", "none"), ("Fit", "fit"), ("Fill", "fill")];

/// The most tracks of one kind a new sequence starts with (lanes past 64 are not addressable).
pub const MAX_TRACKS: u32 = 32;

/// The Editing page.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct EditingPrefs {
    /// Video tracks of a new sequence (V1 … Vn).
    pub video_tracks: u32,
    /// Audio tracks of a new sequence (A1 … An).
    pub audio_tracks: u32,
    /// `off | track | all`: what moves when a clip is deleted or trimmed.
    pub ripple: String,
    /// Dropping a clip a little over another on its track makes a crossfade.
    pub auto_crossfade: bool,
    /// Length of new transitions, in seconds.
    pub transition_s: f64,
    /// Curve of new transitions and fades: `linear | smooth | fast | slow | sharp`.
    pub transition_curve: String,
    /// How long a still image or solid lasts as a clip, in seconds; 0 follows Settings ▸ Import ▸
    /// Still Duration.
    pub still_s: f64,
    /// File ▸ New Project opens Project Setup first.
    pub show_setup_for_new: bool,
    /// A footage clip whose frame rate differs from its sequence's gets Frame Blending ▸ Frame Mix.
    pub blend_mismatched: bool,
    /// `none | fit | fill`: how a clip whose picture size differs from its
    /// sequence's is scaled when it is added in the Edit view.
    pub scale_clips: String,
    /// A Type-tool layer left empty when its edit ends is removed (one Undo brings it
    /// back). Applies to a session with a settings store (the app); headless sessions keep
    /// upstream's behaviour (the layer stays).
    pub remove_empty_text: bool,
}

impl Default for EditingPrefs {
    fn default() -> Self {
        EditingPrefs {
            video_tracks: 2,
            audio_tracks: 2,
            ripple: "off".into(),
            auto_crossfade: true,
            transition_s: 1.0,
            transition_curve: "smooth".into(),
            still_s: 0.0,
            show_setup_for_new: true,
            blend_mismatched: true, // Hollistic: mismatched clips get Smooth Motion ▸ Blend
            scale_clips: "fit".into(),
            remove_empty_text: true,
        }
    }
}

impl EditingPrefs {
    /// Put every value inside its range and every choice on a known one.
    pub fn normalize(&mut self) {
        self.video_tracks = self.video_tracks.clamp(1, MAX_TRACKS);
        self.audio_tracks = self.audio_tracks.clamp(1, MAX_TRACKS);
        let d = EditingPrefs::default();
        if !RIPPLE_CHOICES.iter().any(|(_, v)| *v == self.ripple) {
            self.ripple = d.ripple;
        }
        if !CURVE_CHOICES.iter().any(|(_, v)| *v == self.transition_curve) {
            self.transition_curve = d.transition_curve;
        }
        if !SCALE_CHOICES.iter().any(|(_, v)| *v == self.scale_clips) {
            self.scale_clips = d.scale_clips;
        }
        if !self.transition_s.is_finite() {
            self.transition_s = d.transition_s;
        }
        self.transition_s = self.transition_s.clamp(0.04, 60.0);
        if !self.still_s.is_finite() {
            self.still_s = d.still_s;
        }
        self.still_s = self.still_s.clamp(0.0, 86_400.0);
    }

    /// The ripple mode (`Off` for anything unknown).
    pub fn ripple_mode(&self) -> RippleMode {
        match self.ripple.as_str() {
            "track" => RippleMode::Track,
            "all" => RippleMode::All,
            _ => RippleMode::Off,
        }
    }

    /// How a clip of another size is scaled ([`ClipFit::Fit`] for anything unknown).
    pub fn clip_fit(&self) -> ClipFit {
        ClipFit::from_id(&self.scale_clips).unwrap_or(ClipFit::Fit)
    }

    /// The default transition / fade curve ([`FadeCurve::Smooth`] for anything unknown).
    pub fn curve(&self) -> FadeCurve {
        FadeCurve::from_id(&self.transition_curve).unwrap_or(FadeCurve::Smooth)
    }

    /// The layout a new sequence starts with.
    pub fn layout(&self) -> EditLayout {
        let mut e = EditLayout { video_tracks: vec![], audio_tracks: vec![], ..EditLayout::default() };
        e.ensure(false, self.video_tracks.clamp(1, MAX_TRACKS) as u16 - 1);
        e.ensure(true, self.audio_tracks.clamp(1, MAX_TRACKS) as u16 - 1);
        e.ripple = self.ripple_mode();
        e.auto_crossfade = self.auto_crossfade;
        e.default_transition = Tick::from_seconds_f64(self.transition_s.clamp(0.04, 60.0));
        e.default_fade_curve = self.curve();
        e
    }

    /// How long a still image or solid lasts as a clip: this page's length, else `import_s` (Settings
    /// ▸ Import ▸ Still Duration). Never under a frame's worth.
    pub fn still_seconds(&self, import_s: f64) -> f64 {
        (if self.still_s > 0.0 { self.still_s } else { import_s }).max(0.04)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefs::Prefs;
    use serde_json::json;

    /// A `prefs.json` written before the page existed loads the defaults, which are what a new
    /// sequence got before.
    #[test]
    fn an_old_prefs_file_without_editing_loads_the_defaults() {
        let p = Prefs::from_json(r#"{"version": 5, "general": {"language": "en"}}"#);
        assert_eq!(p.editing, EditingPrefs::default());
        let l = p.editing.layout();
        assert_eq!(l, EditLayout::default(), "the defaults make the layout a sequence always had");
        assert!(p.editing.show_setup_for_new && p.editing.blend_mismatched, "Hollistic: Smooth Motion for mismatched clips is on");
    }

    /// Every field survives a save and a load, through `prefs.set` like the Settings page writes it.
    #[test]
    fn every_field_round_trips_through_prefs_set() {
        let mut s = crate::Session::default();
        for (k, v) in [
            ("editing.videoTracks", json!(4)),
            ("editing.audioTracks", json!(3)),
            ("editing.ripple", json!("all")),
            ("editing.autoCrossfade", json!(false)),
            ("editing.transitionS", json!(0.5)),
            ("editing.transitionCurve", json!("sharp")),
            ("editing.stillS", json!(7.5)),
            ("editing.showSetupForNew", json!(false)),
            ("editing.blendMismatched", json!(false)),
            ("editing.scaleClips", json!("fill")),
            ("editing.removeEmptyText", json!(false)),
        ] {
            s.execute("prefs.set", json!({"key": k, "value": v})).unwrap_or_else(|e| panic!("{k}: {e}"));
        }
        let want = EditingPrefs {
            video_tracks: 4,
            audio_tracks: 3,
            ripple: "all".into(),
            auto_crossfade: false,
            transition_s: 0.5,
            transition_curve: "sharp".into(),
            still_s: 7.5,
            show_setup_for_new: false,
            blend_mismatched: false,
            scale_clips: "fill".into(),
            remove_empty_text: false,
        };
        assert_eq!(s.prefs.editing, want);
        let back = Prefs::from_json(&s.prefs.to_json());
        assert_eq!(back.editing, want);
        // Reset Editing puts the page back.
        s.execute("prefs.reset", json!({"page": "editing"})).unwrap();
        assert_eq!(s.prefs.editing, EditingPrefs::default());
    }

    /// A choice must be one of the page's, a number is clamped, and a bad page object falls back.
    #[test]
    fn bad_values_are_refused_or_corrected() {
        let mut s = crate::Session::default();
        assert!(s.execute("prefs.set", json!({"key": "editing.ripple", "value": "sideways"})).is_err());
        assert!(s.execute("prefs.set", json!({"key": "editing.transitionCurve", "value": "wobbly"})).is_err());
        // Hollistic: a number outside the dialog's range is refused, naming the range.
        let e = s.execute("prefs.set", json!({"key": "editing.videoTracks", "value": 900})).unwrap_err().to_string();
        assert!(e.contains(&format!("1 to {MAX_TRACKS}")), "{e}");
        assert!(s.execute("prefs.set", json!({"key": "editing.audioTracks", "value": 0})).is_err());
        s.execute("prefs.set", json!({"key": "editing.videoTracks", "value": MAX_TRACKS})).unwrap();
        assert_eq!(s.prefs.editing.video_tracks, MAX_TRACKS);
        // A page object that names a bad choice is corrected, not kept.
        s.execute("prefs.set", json!({"key": "editing", "value": {"ripple": "x", "transitionCurve": "y"}})).unwrap();
        assert_eq!((s.prefs.editing.ripple.as_str(), s.prefs.editing.transition_curve.as_str()), ("off", "smooth"));
        let p = Prefs::from_json(r#"{"editing": {"videoTracks": "many"}}"#);
        assert_eq!(p.editing, EditingPrefs::default());
    }

    /// The layout a new sequence gets follows the page.
    #[test]
    fn the_layout_follows_the_page() {
        let e = EditingPrefs {
            video_tracks: 3,
            audio_tracks: 1,
            ripple: "track".into(),
            auto_crossfade: false,
            transition_s: 0.5,
            transition_curve: "fast".into(),
            ..EditingPrefs::default()
        }
        .layout();
        assert_eq!(e.video_tracks.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(), ["V1", "V2", "V3"]);
        assert_eq!(e.audio_tracks.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(), ["A1"]);
        assert_eq!((e.ripple, e.auto_crossfade, e.default_fade_curve), (RippleMode::Track, false, FadeCurve::Fast));
        assert_eq!(e.default_transition, Tick::from_seconds_f64(0.5));
    }

    /// A still lasts the page's length, or the Import page's when the page says 0.
    #[test]
    fn the_still_length_falls_back_to_the_import_page() {
        let mut e = EditingPrefs::default();
        assert_eq!(e.still_seconds(5.0), 5.0);
        e.still_s = 2.0;
        assert_eq!(e.still_seconds(5.0), 2.0);
        e.still_s = 0.0;
        assert_eq!(e.still_seconds(0.0), 0.04, "never under a frame's worth");
    }
}
