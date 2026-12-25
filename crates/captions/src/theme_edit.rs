//! Thin commands — theme editing helpers of `captions.setTheme` / `editTheme` and the
//! theme library commands: free keys, merge patches and the patch schema. Moved from the engine's
//! `commands/captions/library.rs`; they need no `Session`.

use effectcraft_project::caption_theme::CaptionTheme;
use effectcraft_project::captions::CaptionTrack;
use serde_json::{Map, Value};

/// `id`, else `id-2`, `id-3`, …: the first key the track's themes don't have.
pub fn free_key(t: &CaptionTrack, id: &str) -> String {
    if !t.themes.contains_key(id) {
        return id.to_string();
    }
    (2u32..).map(|n| format!("{id}-{n}")).find(|k| !t.themes.contains_key(k)).unwrap_or_else(|| id.to_string())
}

/// RFC 7386 merge patch: objects merge key by key, `null` removes a key, anything else replaces.
pub fn merge_patch(dst: &mut Value, patch: &Value) {
    let Value::Object(pm) = patch else {
        *dst = patch.clone();
        return;
    };
    if !dst.is_object() {
        *dst = Value::Object(Map::new());
    }
    if let Value::Object(dm) = dst {
        for (k, v) in pm {
            if v.is_null() {
                dm.remove(k);
            } else {
                merge_patch(dm.entry(k.clone()).or_insert(Value::Null), v);
            }
        }
    }
}

/// A theme with every part a file may leave out set: the keys a `captions.editTheme` patch may
/// name (any other is refused, at any depth).
pub fn schema() -> Value {
    use effectcraft_project::caption_theme::{
        Background, BoxKind, CharAnim, CharKind, Idle, IdleKind, Motion, PastKind, PastWords, Reveal, Transition, TransitionKind, WordIn,
    };
    use effectcraft_project::captions::{HAnchor, Placement};
    let mut t = CaptionTheme::default();
    t.text.variations = vec![("wght".into(), 400.0)];
    t.text.hide_quote_marks = true;
    t.text.small_caps = true;
    t.background.kind = BoxKind::Lines;
    t.active.motion = Some(Motion::Bounce);
    t.active.tint = true;
    t.future.colour = Some([1.0; 4]);
    t.emphasis.colour = Some([1.0; 4]);
    t.emphasis.weight = Some("Bold".into());
    t.emphasis.background = Some(Background { kind: BoxKind::Lines, ..Background::default() });
    t.animation.past = PastWords { kind: PastKind::Dim, colour: Some([1.0; 4]), ..PastWords::default() };
    t.animation.idle = Idle { kind: IdleKind::Float, ..Idle::default() };
    t.animation.reveal = Some(Reveal::default());
    t.animation.word_in = Some(WordIn::default());
    t.animation.character = CharAnim { kind: CharKind::Typewriter, ..CharAnim::default() };
    t.animation.transition = Transition { kind: TransitionKind::Crossfade, ..Transition::default() };
    t.layout.lines = Some(2);
    t.layout.words_per_page = Some(3);
    t.layout.max_duration = Some(3.0);
    t.layout.linger = Some(0.5);
    t.layout.placement = Some(Placement { h_anchor: HAnchor::Right, ..Placement::default() });
    serde_json::to_value(&t).unwrap_or_default()
}

/// The first key of `patch` that `schema` doesn't have, as a dotted path (`fill` is replaced whole,
/// and a value the schema holds as a plain value, such as an anchor, isn't looked into).
pub fn unknown_key(patch: &Map<String, Value>, schema: &Value, path: &str) -> Option<String> {
    for (k, v) in patch {
        let at = if path.is_empty() { k.clone() } else { format!("{path}.{k}") };
        let Some(sv) = schema.get(k) else { return Some(at) };
        if k != "fill"
            && sv.is_object()
            && let Some(o) = v.as_object()
            && let Some(bad) = unknown_key(o, sv, &at)
        {
            return Some(bad);
        }
    }
    None
}

/// The key of a copy of theme `base`: `<base>-<n>`, the first the track and `taken` don't have.
pub fn fork_key(t: &CaptionTrack, taken: &std::collections::BTreeSet<String>, base: &str) -> String {
    (1u32..).map(|n| format!("{base}-{n}")).find(|k| !t.themes.contains_key(k) && !taken.contains(k)).unwrap_or_else(|| format!("{base}-edited"))
}

/// "<Name> (edited)" (once).
pub fn edited_name(name: &str) -> String {
    let name = if name.trim().is_empty() { "Track" } else { name };
    if name.ends_with(" (edited)") { name.to_string() } else { format!("{name} (edited)") }
}

/// `captions.generate {theme}`: the library theme `id` copied in (when the track
/// has no copy of it yet), or the track's own theme `id`, becomes the track's theme. `copy` is the
/// library's (looked up before the job: the store isn't the project's). Whether it was found.
pub fn put_track_theme(t: &mut CaptionTrack, id: &str, copy: Option<&CaptionTheme>) -> bool {
    if let Some(k) = t.themes.iter().find(|(_, x)| x.library_id.as_deref() == Some(id)).map(|(k, _)| k.clone()) {
        t.theme = k;
    } else if let Some(c) = copy {
        let key = free_key(t, id);
        t.themes.insert(key.clone(), c.clone());
        t.theme = key;
    } else if t.themes.contains_key(id) {
        t.theme = id.to_string();
    } else {
        return false;
    }
    true
}
