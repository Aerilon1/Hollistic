//! Translate to English: the second caption track that shows the English
//! translation of another track's speech, stacked above it. The engine's `captions.translate`
//! recognises with Whisper's translate task and uses these to make or find the track; none of it
//! needs a `Session`.

use effectcraft_project::caption_theme::CaptionTheme;
use effectcraft_project::captions::{Anchor, CaptionTrack, Captions, Placement, SourceKey, SpeakerOpts, Task};
use effectcraft_project::{Comp, Project};

use crate::stream;

/// The Whisper model translations use (`large-v3-turbo` wasn't trained for translation).
pub const MODEL: &str = "large-v3";
/// Whisper models that can translate.
pub const MODELS: &[&str] = &["large-v3", "medium"];
/// `large-v3`'s download, for the message when it isn't there (MB).
pub const MODEL_MB: u32 = 3087;
/// What the reply notes about the translated words' times.
pub const TIMING_NOTE: &str = "word times come from Whisper's attention, not the aligner";

/// The language `track`'s words are in: a translating track's are English; else the language
/// most of its clips' transcripts were recognised in (`""` when none is known).
pub fn track_language(p: &Project, comp: &Comp, track: &CaptionTrack) -> String {
    if track.task == Task::Translate {
        return "en".into();
    }
    let mut seen: Vec<String> = vec![];
    for l in &comp.layers {
        if let Some((key, t)) = stream::clip_transcript(p, l)
            && stream::feeds(track, l, key)
            && !t.language.is_empty()
        {
            seen.push(t.language.to_ascii_lowercase());
        }
    }
    if (track.sources.is_empty() || track.sources.contains(&SourceKey::Mix))
        && let Some(m) = comp.captions.as_ref().and_then(|c| c.mix.as_ref()).filter(|m| !m.language.is_empty())
    {
        seen.push(m.language.to_ascii_lowercase());
    }
    crate::speech::vote(&seen).unwrap_or_default()
}

/// Why `track` can't be translated to English (`None`: it can).
pub fn cannot_translate(p: &Project, comp: &Comp, track: &CaptionTrack) -> Option<&'static str> {
    if track.task == Task::Translate {
        return Some("this track is already a translation");
    }
    if track_language(p, comp, track) == "en" {
        return Some("the captions are already in English");
    }
    None
}

/// The translating track already made from `sources` (re-running replaces its words, not the track).
/// Else one made from some of them (a clip was added or removed since): the
/// caller gives it `sources`, so a re-run never stacks a second translation on top of the first.
pub fn existing(caps: &Captions, sources: &[SourceKey]) -> Option<u64> {
    let translating = || caps.tracks.iter().filter(|t| t.task == Task::Translate);
    translating().find(|t| t.sources == sources).or_else(|| translating().find(|t| t.sources.iter().any(|k| sources.contains(k)))).map(|t| t.id)
}

/// How far (a fraction of the comp height) a block of `lines` lines of `theme` reaches, with the
/// gap the sync leaves between stacked rows (0.3 of the font size).
pub(crate) fn block_height(theme: &CaptionTheme, lines: u8) -> f64 {
    let size = theme.text.size.max(0.0);
    let lines = f64::from(lines.clamp(1, 4));
    size * (lines * theme.text.leading.clamp(0.5, 3.0) + 0.3)
}

/// `pl` moved one block of `height` (comp heights) up, so a track placed there stacks above one
/// placed at `pl` without overlapping it (a top-anchored track goes below it instead).
pub fn moved_up(pl: &Placement, height: f64) -> Placement {
    let anchor = match pl.anchor {
        Anchor::Bottom | Anchor::Top => pl.anchor,
        Anchor::Centre => Anchor::Custom((0.5 - height).max(0.0)),
        Anchor::Custom(f) => Anchor::Custom((f - height).max(0.0)),
    };
    let margin_y = match pl.anchor {
        Anchor::Bottom | Anchor::Top => (pl.margin_y + height).min(0.45),
        _ => pl.margin_y,
    };
    Placement { anchor, margin_y, ..*pl }
}

/// The translating track of `src`: its mode, rules, look and format, `task: Translate`, reading
/// `sources`, placed one block above `src` (the theme's own placement too, when it has one).
/// What hangs off the original words (hand splits, deleted captions, theme and emphasis marks,
/// speakers) stays with `src`: the translation has other words at other times.
pub fn translation_track(src: &CaptionTrack, id: u64, sources: Vec<SourceKey>) -> CaptionTrack {
    let height = block_height(src.track_theme(), src.rules.lines);
    let mut t = src.clone();
    t.id = id;
    t.name = format!("{} (English)", src.name);
    t.task = Task::Translate;
    t.sources = sources;
    t.placement = moved_up(&src.placement, height);
    for theme in t.themes.values_mut() {
        if let Some(pl) = theme.layout.placement.as_mut() {
            *pl = moved_up(pl, height);
        }
    }
    t.hidden.clear();
    t.breaks.clear();
    t.marks.clear();
    t.emphasis.clear();
    t.speakers.clear();
    t.speaker_ids.clear();
    t.own.clear();
    t.speaker_opts = SpeakerOpts::default();
    t
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_project::captions::{Break, Mode, Transcript, Word};
    use effectcraft_project::{ItemId, LayerId};
    use effectcraft_time::Tick;

    fn key() -> SourceKey {
        SourceKey::Footage { item: ItemId(7), track: 0 }
    }

    /// A bottom track's translation sits one block higher (its margin grows by the block); a
    /// centred or custom one moves its anchor up; a top one goes below.
    #[test]
    fn the_translation_is_placed_one_block_up() {
        let src = CaptionTrack::new(3, Mode::Long, 1920, 1080);
        let t = translation_track(&src, 9, vec![key()]);
        let theme = src.track_theme();
        let block = theme.text.size * (f64::from(src.rules.lines) * theme.text.leading + 0.3);
        assert!(block > 0.05 && block < 0.3, "{block}");
        assert_eq!(t.placement.anchor, Anchor::Bottom);
        assert!((t.placement.margin_y - (src.placement.margin_y + block)).abs() < 1e-9);
        let c = moved_up(&Placement { anchor: Anchor::Custom(0.65), ..src.placement }, 0.1);
        assert_eq!(c.anchor, Anchor::Custom(0.65 - 0.1));
        assert_eq!(c.margin_y, src.placement.margin_y);
        assert_eq!(moved_up(&Placement { anchor: Anchor::Centre, ..src.placement }, 0.1).anchor, Anchor::Custom(0.4));
        let top = moved_up(&Placement { anchor: Anchor::Top, ..src.placement }, 0.1);
        assert_eq!(top.anchor, Anchor::Top);
        assert!(top.margin_y > src.placement.margin_y);
        assert!(moved_up(&Placement { margin_y: 0.4, ..src.placement }, 0.3).margin_y <= 0.45, "kept inside the frame");
    }

    /// The translation keeps the source's mode, rules and look, reads Translate from its own
    /// sources, and leaves the hand edits on the original words behind.
    #[test]
    fn the_translation_track_copies_the_look_not_the_hand_edits() {
        let mut src = CaptionTrack::new(3, Mode::Short, 1080, 1920);
        src.name = "Interview".into();
        src.breaks.push(Break { source: key(), before: Tick::from_seconds_f64(1.0), split: true });
        src.exclude.push(LayerId(5));
        let t = translation_track(&src, 9, vec![key()]);
        assert_eq!((t.id, t.name.as_str(), t.task, t.mode), (9, "Interview (English)", Task::Translate, Mode::Short));
        assert_eq!((&t.rules, &t.themes, &t.theme, &t.exclude), (&src.rules, &src.themes, &src.theme, &src.exclude));
        assert_eq!(t.sources, vec![key()]);
        assert!(t.breaks.is_empty() && t.hidden.is_empty() && t.marks.is_empty() && t.emphasis.is_empty());
        assert_eq!(src.task, Task::Transcribe, "the source is untouched");
    }

    /// Re-running finds the translating track made from the same sources; another set of sources
    /// or a transcribing track doesn't count.
    #[test]
    fn an_existing_translation_is_found_by_its_sources() {
        let src = CaptionTrack::new(3, Mode::Long, 1920, 1080);
        let mut caps = Captions { tracks: vec![src.clone()], ..Default::default() };
        assert_eq!(existing(&caps, &[key()]), None);
        caps.tracks.push(translation_track(&src, 9, vec![key()]));
        assert_eq!(existing(&caps, &[key()]), Some(9));
        assert_eq!(existing(&caps, &[SourceKey::Mix]), None);
        // A clip added (or removed) since: the same track.
        let other = SourceKey::Footage { item: ItemId(8), track: 0 };
        assert_eq!(existing(&caps, &[key(), other]), Some(9));
        assert_eq!(existing(&caps, &[other]), None, "a translation of other clips isn't this one");
    }

    /// The comp's translations: one per source, a re-run's covered spans replace what was there.
    #[test]
    fn a_new_translation_replaces_the_spans_it_covers() {
        let s = Tick::from_seconds_f64;
        let tr = |w: &str, a: f64, b: f64| Transcript { words: vec![Word::new(w, s(a), s(a + 0.5))], covered: vec![(s(a), s(b))], ..Default::default() };
        let mut caps = Captions::default();
        caps.put_translation(key(), &tr("hello", 0.0, 2.0));
        caps.put_translation(key(), &tr("later", 3.0, 5.0));
        caps.put_translation(key(), &tr("again", 0.0, 2.0));
        assert_eq!(caps.translations.len(), 1);
        let words: Vec<&str> = caps.translation(key()).unwrap().words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(words, ["again", "later"]);
    }

    /// Files from earlier versions load with no translations and transcribing tracks; a save keeps
    /// both and writes neither when unused.
    #[test]
    fn old_files_load_without_translations_and_new_ones_keep_them() {
        let old: Captions = serde_json::from_str(r#"{"tracks": [{"id": 1, "name": "Captions", "mode": "long"}]}"#).unwrap();
        assert!(old.translations.is_empty());
        assert_eq!(old.tracks[0].task, Task::Transcribe);
        let plain = serde_json::to_string(&old).unwrap();
        assert!(!plain.contains("translations") && !plain.contains("\"task\""), "{plain}");
        let mut caps = old.clone();
        caps.tracks.push(translation_track(&old.tracks[0], 2, vec![key()]));
        caps.put_translation(key(), &Transcript { words: vec![Word::new("hello", Tick::ZERO, Tick::from_seconds_f64(0.5))], ..Default::default() });
        let back: Captions = serde_json::from_str(&serde_json::to_string(&caps).unwrap()).unwrap();
        assert_eq!(back, caps);
        assert_eq!(back.tracks[1].task, Task::Translate);
    }
}
