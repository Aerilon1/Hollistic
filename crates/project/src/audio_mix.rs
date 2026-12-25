//! Audio settings of an export: Output Module ▸ Loudness.
//!
//! [`LoudnessNorm`] is the Output Module's loudness normalisation: Off, or a target in LUFS with a
//! true-peak ceiling and a cap on the gain. The export measures the exact audio it writes, applies
//! one gain and, only when that gain would push the true peak over the ceiling, a true-peak
//! limiter (`effectcraft-export`'s `loudness` module). Off by default everywhere (decision D-N1:
//! no template turns it on).
//!
//! [`AudioBus`]: a comp's master bus and a sequence's track buses are hidden Null
//! layers ([`crate::Layer::audio_bus`]) whose audio effects and Audio Levels process a sum of
//! clips (the mixdown is in `effectcraft-render`'s `audio_bus.rs`).

use serde::{Deserialize, Serialize};

/// Streaming services (−14 LUFS).
pub const STREAMING: f64 = -14.0;
/// Podcasts (−16 LUFS).
pub const PODCAST: f64 = -16.0;
/// EBU R128 broadcast (−23 LUFS).
pub const BROADCAST: f64 = -23.0;
/// The range a custom target is clamped to (LUFS).
pub const TARGET_RANGE: (f64, f64) = (-40.0, -5.0);
/// The range of the true-peak ceiling (dBTP).
pub const CEILING_RANGE: (f64, f64) = (-9.0, 0.0);
/// The range of the gain cap (dB).
pub const MAX_GAIN_RANGE: (f64, f64) = (0.0, 40.0);

/// Off, or normalise to a target loudness (LUFS).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum LoudnessMode {
    #[default]
    Off,
    Target(f64),
}

/// Output Module ▸ Loudness.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LoudnessNorm {
    pub mode: LoudnessMode,
    /// True-peak ceiling, dBTP (decision D-N2: −1.0).
    pub true_peak: f64,
    /// The largest gain the normalisation applies, dB (decision D-N2: +20).
    pub max_gain_db: f64,
}

impl Default for LoudnessNorm {
    fn default() -> Self {
        LoudnessNorm { mode: LoudnessMode::Off, true_peak: -1.0, max_gain_db: 20.0 }
    }
}

impl LoudnessNorm {
    /// Normalisation is off (the Output Module leaves the field out of saved projects).
    pub fn is_off(&self) -> bool {
        self.mode == LoudnessMode::Off
    }

    /// The target in LUFS, when on.
    pub fn target(&self) -> Option<f64> {
        match self.mode {
            LoudnessMode::Off => None,
            LoudnessMode::Target(t) => Some(t),
        }
    }

    /// A target clamped to [`TARGET_RANGE`] (a non-finite value turns normalisation off).
    pub fn target_mode(lufs: f64) -> LoudnessMode {
        if lufs.is_finite() { LoudnessMode::Target(lufs.clamp(TARGET_RANGE.0, TARGET_RANGE.1)) } else { LoudnessMode::Off }
    }

    /// The preset name of a target ("Streaming", "Podcast", "Broadcast"), if it is one.
    pub fn preset_name(lufs: f64) -> Option<&'static str> {
        [(STREAMING, "Streaming"), (PODCAST, "Podcast"), (BROADCAST, "Broadcast")].into_iter().find(|(v, _)| (v - lufs).abs() < 1e-9).map(|(_, n)| n)
    }

    /// The Output Module summary row ("-14 LUFS, -1.0 dBTP ceiling"), when on.
    pub fn describe(&self) -> Option<String> {
        let t = self.target()?;
        let mut s = format!("{} LUFS, {:.1} dBTP ceiling", fmt_lufs(t), self.true_peak);
        if (self.max_gain_db - 20.0).abs() > 1e-9 {
            s.push_str(&format!(", max gain +{} dB", fmt_lufs(self.max_gain_db)));
        }
        Some(s)
    }
}

/// A loudness value without a needless ".0" ("-14", "-14.5").
fn fmt_lufs(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 { format!("{}", v.round() as i64) } else { format!("{v:.1}") }
}

// ---------------------------------------------------------------- buses

/// Which sum a bus layer processes: the clips of one audio track of a sequence
/// (0-based, A1 = 0), or the whole comp (the master, after the tracks).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AudioBus {
    Track(u16),
    Master,
}

impl AudioBus {
    /// The name a new bus layer gets ("A1 Bus", "Master Audio"; decision D-T4).
    pub fn layer_name(self) -> String {
        match self {
            AudioBus::Track(n) => format!("A{} Bus", u32::from(n) + 1),
            AudioBus::Master => "Master Audio".into(),
        }
    }
}

/// The stack index of `comp`'s bus layer for `key`: the first one in stack order (a duplicate
/// made by paste or Duplicate is inert).
pub fn bus_index(comp: &crate::Comp, key: AudioBus) -> Option<usize> {
    comp.layers.iter().position(|l| l.audio_bus == Some(key))
}

/// Whether the layer at stack index `i` is a bus the mixdown uses: the first of its key, and for a
/// track bus a sequence that has that audio track (a comp converted back from a sequence keeps
/// its track buses inert, decision D-T8).
pub fn is_live(comp: &crate::Comp, i: usize) -> bool {
    let Some(key) = comp.layers.get(i).and_then(|l| l.audio_bus) else { return false };
    let first = bus_index(comp, key) == Some(i);
    first
        && match key {
            AudioBus::Master => true,
            AudioBus::Track(n) => comp.edit.as_ref().is_some_and(|e| usize::from(n) < e.audio_tracks.len()),
        }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use crate::render_queue::OutputModule;

    #[test]
    fn old_modules_load_as_off_and_off_is_not_saved() {
        // A module saved before this setting (and a template's JSON) has no `loudness` key.
        let j = serde_json::to_value(OutputModule::default()).unwrap();
        assert!(j.get("loudness").is_none(), "Off is left out: {j}");
        let back: OutputModule = serde_json::from_value(j).unwrap();
        assert!(back.loudness.is_off());
        let bare: OutputModule = serde_json::from_str(r#"{"format": "Wav"}"#).unwrap();
        assert_eq!(bare.loudness, LoudnessNorm::default());
        assert_eq!((bare.loudness.true_peak, bare.loudness.max_gain_db), (-1.0, 20.0));
    }

    #[test]
    fn a_round_trip_keeps_target_ceiling_and_cap() {
        let om = OutputModule { loudness: LoudnessNorm { mode: LoudnessMode::Target(-14.0), true_peak: -2.0, max_gain_db: 12.0 }, ..OutputModule::default() };
        let j = serde_json::to_value(&om).unwrap();
        assert!(j.get("loudness").is_some());
        let back: OutputModule = serde_json::from_value(j).unwrap();
        assert_eq!(back.loudness, om.loudness);
        // A partial object fills the rest from the defaults.
        let part: LoudnessNorm = serde_json::from_str(r#"{"mode": {"Target": -16.0}}"#).unwrap();
        assert_eq!(part, LoudnessNorm { mode: LoudnessMode::Target(-16.0), ..LoudnessNorm::default() });
    }

    #[test]
    fn describe_names_target_and_ceiling_only_when_on() {
        let off = OutputModule { format: crate::render_queue::OutputFormat::Wav, ..OutputModule::default() };
        assert!(!off.describe().iter().any(|(k, _)| *k == "Loudness"));
        let on = OutputModule { loudness: LoudnessNorm { mode: LoudnessMode::Target(-14.0), ..LoudnessNorm::default() }, ..off };
        assert!(on.describe().contains(&("Loudness", "-14 LUFS, -1.0 dBTP ceiling".to_string())), "{:?}", on.describe());
        assert_eq!(LoudnessNorm::target_mode(-60.0), LoudnessMode::Target(-40.0));
        assert_eq!(LoudnessNorm::target_mode(f64::NAN), LoudnessMode::Off);
        assert_eq!(LoudnessNorm::preset_name(-16.0), Some("Podcast"));
    }

    fn tiny_project() -> (crate::Project, crate::ItemId) {
        let mut p = crate::Project::default();
        let mut comp = crate::Comp::new(64, 64, effectcraft_time::FrameRate::new(25, 1), effectcraft_time::Tick::from_seconds_f64(4.0));
        let l = crate::build::layer(&mut p, &comp, "Null 1", crate::LayerSource::Null, (64, 64), None);
        comp.layers.push(l);
        let tracks = vec![crate::edit_sequence::Track::new("A1"), crate::edit_sequence::Track::new("A2")];
        comp.edit = Some(crate::edit_sequence::EditLayout { audio_tracks: tracks, ..Default::default() });
        let cid = p.add_item("Seq", effectcraft_color::Label::Sandstone, None, crate::ItemKind::Comp(comp.into()));
        (p, cid)
    }

    #[test]
    fn an_old_project_loads_without_buses_or_pan_and_saves_the_same() {
        let (p, _) = tiny_project();
        let saved = serde_json::to_string(&p).unwrap();
        assert!(!saved.contains("audio_bus"), "no bus key: {saved}");
        assert!(!saved.contains("\"pan\""), "no pan key: {saved}");
        let back: crate::Project = serde_json::from_str(&saved).unwrap();
        assert_eq!(serde_json::to_string(&back).unwrap(), saved);
        let c = back.items.values().find_map(|i| if let crate::ItemKind::Comp(c) = &i.kind { Some(c.clone()) } else { None }).unwrap();
        assert!(c.layers.iter().all(|l| l.audio_bus.is_none()));
        assert!(c.edit.as_ref().unwrap().audio_tracks.iter().all(|t| t.pan == 0.0));
    }

    #[test]
    fn a_bus_layer_and_a_panned_track_round_trip() {
        let (mut p, cid) = tiny_project();
        let c = p.comp_mut(cid).unwrap();
        c.layers[0].audio_bus = Some(AudioBus::Track(1));
        c.edit.as_mut().unwrap().audio_tracks[1].pan = -35.0;
        let j = serde_json::to_value(&*c).unwrap();
        assert_eq!(j["layers"][0]["audio_bus"], serde_json::json!({"track": 1}));
        assert_eq!(serde_json::to_value(AudioBus::Master).unwrap(), serde_json::json!("master"));
        let back: crate::Comp = serde_json::from_value(j).unwrap();
        assert_eq!(back.layers[0].audio_bus, Some(AudioBus::Track(1)));
        assert_eq!(back.edit.as_ref().unwrap().audio_tracks[1].pan, -35.0);
        assert!(is_live(&back, 0));
        assert_eq!(AudioBus::Track(1).layer_name(), "A2 Bus");
    }

    #[test]
    fn only_the_first_bus_of_a_key_is_live_and_track_buses_need_their_track() {
        let (mut p, cid) = tiny_project();
        let c = p.comp_mut(cid).unwrap();
        let mut dup = c.layers[0].clone();
        dup.id = crate::LayerId(9999);
        c.layers.push(dup);
        for l in &mut c.layers {
            l.audio_bus = Some(AudioBus::Master);
        }
        assert!(is_live(c, 0) && !is_live(c, 1), "the duplicate is inert");
        c.layers[0].audio_bus = Some(AudioBus::Track(5));
        assert!(!is_live(c, 0), "no A6 track");
        c.layers[0].audio_bus = Some(AudioBus::Track(0));
        assert!(is_live(c, 0));
        c.edit = None;
        assert!(!is_live(c, 0), "a converted comp's track bus is inert");
        assert!(is_live(c, 1), "the master keeps working");
    }
}
