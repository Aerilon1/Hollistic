//! Hollistic: the Transcript panel (Window ▸ Transcript) edits the video by its words with no
//! captions: the clips' own transcripts in paragraphs, Transcribe for a clip without one, Cut from
//! video / Keep only this / Delete, Remove fillers and pauses, Find and Highlights (egui_kittest).

#[allow(unused_imports)]
use crate::common::DockTest as _;
#[allow(unused_imports)]
use effectcraft_ui_egui::dock::WorkspaceExt as _;
use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::project::{Footage, FootageKind, ItemId};
use effectcraft_engine::render::{FootageSource, Image};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Modifiers, pos2};
use egui_kittest::Harness;
use serde_json::{Value, json};

struct Silent;
impl FootageSource for Silent {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
}

/// Footage of `secs` seconds with sound.
struct Media(f64);
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(self.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// Three paragraphs (pauses over a second between them).
const TALK: &[(&str, f64, f64)] = &[
    ("Welcome", 0.2, 0.6),
    ("um", 0.7, 0.95),
    ("to", 1.0, 1.1),
    ("the", 1.15, 1.25),
    ("show.", 1.3, 1.8),
    ("Today", 4.0, 4.3),
    ("we", 4.35, 4.45),
    ("talk", 4.5, 4.8),
    ("about", 4.85, 5.1),
    ("rivers", 5.15, 5.6),
    ("and", 5.65, 5.8),
    ("valleys.", 5.85, 6.4),
    ("They", 8.6, 8.8),
    ("take", 8.85, 9.1),
    ("years.", 9.15, 9.6),
];

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let at = centre_of(h, id);
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn has(h: &Harness<'_, EffectcraftApp>, id: &str) -> bool {
    h.state().auto.find(id).is_some()
}

fn text_of(h: &Harness<'_, EffectcraftApp>, id: &str) -> String {
    h.state().auto.find(id).map(|e| e.label.clone()).unwrap_or_default()
}

fn centre_of(h: &Harness<'_, EffectcraftApp>, id: &str) -> egui::Pos2 {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}"));
    pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0)
}

fn word_id(para: usize, word: usize) -> String {
    format!("transcript.word.{para}.{word}")
}

fn key(h: &mut Harness<'_, EffectcraftApp>, key: egui::Key) {
    for pressed in [true, false] {
        h.event(Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: Modifiers::NONE });
    }
    h.run_steps(3);
}

/// Press at `from`, move to `to` in a few frames, release.
fn drag(h: &mut Harness<'_, EffectcraftApp>, from: egui::Pos2, to: egui::Pos2) {
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    for k in 1..=4 {
        h.event(Event::PointerMoved(from + (to - from) * (k as f32 / 4.0)));
        h.step();
    }
    h.event(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

/// Select the words from `a` to `b` (paragraph, word) by dragging over them.
fn select(h: &mut Harness<'_, EffectcraftApp>, a: (usize, usize), b: (usize, usize)) {
    let (from, to) = (centre_of(h, &word_id(a.0, a.1)), centre_of(h, &word_id(b.0, b.1)));
    drag(h, from, to);
}

/// The app with the Transcript panel open on a sequence playing `words` (seconds of `secs`
/// footage) at 0 s, transcribed unless `words` is empty, without captions. Returns the clip too.
fn harness_with(words: &[(&str, f64, f64)], secs: f64) -> (Harness<'static, EffectcraftApp>, u64) {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media(secs))), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": secs.max(30.0)})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/ui/transcript-panel.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    if !words.is_empty() {
        let w: Vec<Value> = words.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
        s.execute("captions.setTranscript", json!({"item": item, "words": w, "covered": [[0, secs]]})).unwrap();
    }
    let clip = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1200.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    let ctx = h.ctx.clone();
    h.state_mut().ui.dock.toggle_stacked(PanelKind::EffectsPresets);
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "transcript"})).unwrap();
    h.run_steps(4);
    (h, clip)
}

fn harness() -> (Harness<'static, EffectcraftApp>, u64) {
    harness_with(TALK, 10.0)
}

/// The words `transcript.words` lists, joined.
fn listed(h: &mut Harness<'_, EffectcraftApp>) -> String {
    let r = h.state_mut().session.execute("transcript.words", json!({"text": true})).unwrap();
    r["paragraphs"].as_array().unwrap().iter().map(|p| p["text"].as_str().unwrap().to_string()).collect::<Vec<_>>().join(" ")
}

fn no_captions(h: &Harness<'_, EffectcraftApp>) -> bool {
    h.state().session.active_comp().unwrap().captions.as_ref().is_none_or(|c| c.tracks.is_empty())
}

#[test]
fn the_panel_shows_the_clips_words_in_paragraphs_without_captions() {
    let (h, _) = harness();
    assert!(no_captions(&h));
    assert_eq!(text_of(&h, &word_id(0, 0)), "Welcome");
    assert_eq!(text_of(&h, "transcript.para.1"), "Today we talk about rivers and valleys.");
    assert!(has(&h, "transcript.para.2") && !has(&h, "transcript.para.3"), "three paragraphs: a pause of a second or more starts one");
    assert!(!has(&h, "transcript.transcribe"), "everything is transcribed");
}

/// A clip without a transcript: the panel says so and offers Transcribe (which makes no captions).
#[test]
fn a_clip_without_a_transcript_offers_transcribe() {
    let (h, _) = harness_with(&[], 10.0);
    assert!(has(&h, "transcript.transcribe"));
    assert!(text_of(&h, "transcript.status").starts_with("Transcribe your clips"), "{}", text_of(&h, "transcript.status"));
    assert!(!has(&h, &word_id(0, 0)));
}

/// The bar's Keep only this cuts the rest of the clip in one undo step; Cut from video takes the
/// dragged words out. No caption track is made.
#[test]
fn keep_only_this_and_cut_from_video_edit_the_clip_without_captions() {
    let (mut h, _) = harness();
    select(&mut h, (1, 0), (1, 2));
    assert!(has(&h, "transcript.bar.cut") && has(&h, "transcript.bar.keepOnly") && has(&h, "transcript.bar.copy"));
    let undo = h.state().session.history.undo.len();
    click(&mut h, "transcript.bar.keepOnly");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    assert_eq!(listed(&mut h), "Today we talk", "only the dragged words are left");
    assert!(!has(&h, "transcript.bar.keepOnly"), "the bar closed");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(3);
    select(&mut h, (1, 0), (1, 1));
    click(&mut h, "transcript.bar.cut");
    assert_eq!(listed(&mut h), "Welcome um to the show. talk about rivers and valleys. They take years.");
    assert!(no_captions(&h));
}

/// Delete with words selected cuts them from the video (not the selected clip), one undo step.
#[test]
fn delete_cuts_the_selected_words() {
    let (mut h, clip) = harness();
    h.state_mut().session.execute("layer.select", json!({"layers": [clip]})).unwrap();
    h.run_steps(2);
    select(&mut h, (0, 1), (0, 1));
    let undo = h.state().session.history.undo.len();
    key(&mut h, egui::Key::Delete);
    assert_eq!(listed(&mut h), "Welcome to the show. Today we talk about rivers and valleys. They take years.", "`um` is cut");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    // Delete again, nothing selected: the panel has the keyboard, so no clip is deleted.
    key(&mut h, egui::Key::Delete);
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "nothing else happened");
    assert!(h.state().session.active_comp().unwrap().layers.iter().any(|l| l.caption.is_none()), "the clip is still there");
}

/// Remove fillers / Remove pauses open their dialogs with the clip under the selected words selected.
#[test]
fn remove_fillers_and_pauses_open_their_dialogs_scoped_to_the_clip() {
    let (mut h, clip) = harness();
    select(&mut h, (0, 0), (0, 2));
    click(&mut h, "transcript.removeFillers");
    assert!(has(&h, "cleanup.fillers.cancel"), "the dialog opened");
    assert_eq!(h.state().session.state.selected_layers.iter().map(|l| l.0).collect::<Vec<_>>(), vec![clip]);
    click(&mut h, "cleanup.fillers.cancel");
    click(&mut h, "transcript.removePauses");
    assert!(has(&h, "cleanup.silence.cancel"), "Remove Silence's dialog too");
}

/// Find moves the playhead to the match.
#[test]
fn find_jumps_to_the_match() {
    let (mut h, _) = harness();
    click(&mut h, "transcript.find");
    h.event(Event::Text("rivers".into()));
    h.run_steps(2);
    key(&mut h, egui::Key::Enter);
    let now = h.state().session.time().seconds();
    assert!((now - 5.15).abs() < 0.05, "at `rivers`: {now}");
}

/// A talk with one strong stretch among dull sentences (no captions); its first word's time.
fn highlights_harness() -> (Harness<'static, EffectcraftApp>, f64) {
    let mut words: Vec<(String, f64, f64)> = vec![];
    let mut t = 0.0;
    let mut say = |words: &mut Vec<(String, f64, f64)>, text: &str, n: usize, len: f64, gap: f64| {
        for _ in 0..n {
            for w in text.split_whitespace() {
                words.push((w.to_string(), t, t + len));
                t += len + gap;
            }
            t += 0.6;
        }
    };
    let dull = "and so we went over there and it was fine i guess.";
    say(&mut words, dull, 4, 0.4, 0.35);
    say(&mut words, "In 1969 Neil Armstrong walked on the Moon while 400000 engineers in Houston held their breath.", 4, 0.28, 0.06);
    say(&mut words, dull, 5, 0.4, 0.35);
    let strong_at = words[48].1;
    let refs: Vec<(&str, f64, f64)> = words.iter().map(|(w, a, b)| (w.as_str(), *a, *b)).collect();
    let (h, _) = harness_with(&refs, 150.0);
    (h, strong_at)
}

/// Highlights lists the strong stretch first; Preview plays it, New sequence makes a copy cut to
/// it in one undo step; an edit that moves the words drops the list.
#[test]
fn highlights_list_preview_and_send_a_stretch_without_captions() {
    let (mut h, strong_at) = highlights_harness();
    let master = h.state().session.active_comp_id();
    click(&mut h, "transcript.findHighlights");
    assert!(text_of(&h, "transcript.highlight.0").starts_with("In 1969"), "{}", text_of(&h, "transcript.highlight.0"));
    click(&mut h, "transcript.highlight.0.preview");
    let now = h.state().session.time().seconds();
    assert!((now - strong_at).abs() < 1.0, "Preview starts at the stretch: {now} vs {strong_at}");
    if h.state().playback.playing {
        let ctx = h.ctx.clone();
        effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "playback.toggle", json!({})).unwrap();
        h.run_steps(2);
    }
    // A cut before the stretch moves its words: the list goes.
    let clips: Vec<u64> = h.state().session.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_none()).map(|l| l.id.0).collect();
    h.state_mut().session.execute("edit.applyCuts", json!({"layers": clips, "ranges": [[0.0, 5.0]]})).unwrap();
    h.run_steps(4);
    assert!(!has(&h, "transcript.highlight.0"), "a cut drops the list");
    click(&mut h, "transcript.findHighlights");
    let undo = h.state().session.history.undo.len();
    click(&mut h, "transcript.highlight.0.send");
    assert_ne!(h.state().session.active_comp_id(), master, "the copy is open");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
}

/// The Captions panel's Open Transcript button shows this panel.
#[test]
fn the_captions_panel_opens_the_transcript_panel() {
    let (mut h, _) = harness();
    h.state_mut().session.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "captions"})).unwrap();
    h.run_steps(4);
    assert!(!has(&h, &word_id(0, 0)), "the Captions panel is in front");
    click(&mut h, "captions.transcript.openTranscript");
    assert!(has(&h, &word_id(0, 0)), "the Transcript panel is in front");
}

/// Delete belongs to the focused panel: with the Timeline focused it deletes
/// the selected clip and does not also cut the words still selected in the Transcript panel.
#[test]
fn delete_in_the_timeline_leaves_the_selected_words_alone() {
    let (mut h, clip) = harness();
    select(&mut h, (1, 0), (1, 1));
    assert!(has(&h, "transcript.bar.cut"), "words are selected");
    h.state_mut().session.execute("layer.select", json!({"layers": [clip]})).unwrap();
    h.state_mut().ui.focused = PanelKind::Timeline;
    h.run_steps(2);
    let undo = h.state().session.history.undo.len();
    key(&mut h, egui::Key::Delete);
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one edit: the clip's delete, not also a word cut");
    let comp = h.state().session.active_comp().unwrap();
    assert!(comp.layer(effectcraft_engine::project::LayerId(clip)).is_none(), "the selected clip is deleted");
}

/// The selection is of one sequence's words: opening another sequence drops
/// it (it was kept by index, and Delete cut the other sequence's words at those places).
#[test]
fn another_sequence_does_not_inherit_the_selection() {
    let (mut h, _) = harness();
    select(&mut h, (1, 0), (1, 1));
    assert!(has(&h, "transcript.bar.cut"), "words are selected");
    let master = h.state().session.active_comp_id();
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "edit.rangeToSequence", json!({"start": 0.0, "end": 9.7})).unwrap();
    h.run_steps(4);
    assert_ne!(h.state().session.active_comp_id(), master, "the copy is open");
    assert!(has(&h, &word_id(1, 1)), "the copy has the same words");
    assert!(!has(&h, "transcript.bar.cut"), "no selection in the copy");
    let undo = h.state().session.history.undo.len();
    h.state_mut().ui.focused = PanelKind::Transcript;
    key(&mut h, egui::Key::Delete);
    assert_eq!(h.state().session.history.undo.len(), undo, "Delete cut nothing");
}
