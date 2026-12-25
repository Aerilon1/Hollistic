//! The Auto Captions popover's remembered choices (`Prefs::captions`). Not a
//! Settings page: the popover writes them with `prefs.set {key: "captions", value}` when you
//! press Generate and opens with them next time. The Length is not kept (it follows the
//! composition's shape or its caption track).

use serde::{Deserialize, Serialize};

/// What the Auto Captions popover remembers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CaptionPrefs {
    /// `auto` (Detect) or a Whisper language code.
    pub language: String,
    /// A recogniser model; empty: the default.
    pub model: String,
    /// Exact word timing (the aligner).
    pub align: bool,
    /// Keep fillers and repeats.
    pub verbatim: bool,
    /// Show quoted speech whole in its own look (new tracks; off unless
    /// chosen).
    pub quotes: bool,
    /// `none | colour | karaoke | supersize`; empty: the track's own.
    pub highlight: String,
    /// The popover's Advanced section is open.
    pub advanced_open: bool,
    /// `fast` or `accurate`; empty: automatic (accurate on the GPU).
    pub quality: String,
}

impl Default for CaptionPrefs {
    fn default() -> Self {
        CaptionPrefs {
            language: "auto".into(),
            model: String::new(),
            align: true,
            verbatim: false,
            quotes: false,
            highlight: String::new(),
            advanced_open: false,
            quality: String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefs::Prefs;
    use serde_json::json;

    /// A `prefs.json` written before the field existed loads with the defaults.
    #[test]
    fn an_old_prefs_file_without_captions_loads() {
        let p = Prefs::from_json(r#"{"version": 5, "general": {"language": "en"}}"#);
        assert_eq!(p.captions, CaptionPrefs::default());
        assert_eq!(p.captions.language, "auto");
        assert!(p.captions.align && !p.captions.quotes && !p.captions.verbatim);
    }

    /// A partly written object keeps the rest at the defaults, and the choices survive a round trip.
    #[test]
    fn the_choices_are_set_with_prefs_set_and_round_trip() {
        let mut s = crate::Session::default();
        s.execute("prefs.set", json!({"key": "captions", "value": {"language": "ja", "model": "small", "highlight": "karaoke"}})).unwrap();
        assert_eq!((s.prefs.captions.language.as_str(), s.prefs.captions.model.as_str(), s.prefs.captions.highlight.as_str()), ("ja", "small", "karaoke"));
        assert!(s.prefs.captions.align, "unnamed fields keep their defaults");
        let back = Prefs::from_json(&s.prefs.to_json());
        assert_eq!(back.captions, s.prefs.captions);
    }

    #[test]
    fn a_bad_value_falls_back_to_the_defaults() {
        let p = Prefs::from_json(r#"{"captions": {"language": 5}}"#);
        assert_eq!(p.captions, CaptionPrefs::default());
    }
}
