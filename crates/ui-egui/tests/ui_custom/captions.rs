//! The Captions panel (Window ▸ Captions) lists a track's captions, switches mode,
//! scope and selects a caption's layer when its row is clicked (egui_kittest).

#[allow(unused_imports)]
use crate::common::DockTest as _;
#[allow(unused_imports)]
use effectcraft_ui_egui::dock::WorkspaceExt as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use effectcraft_engine::Session;
use effectcraft_engine::captions::speech::{self, RWord, Recognised, Recognizer, Request};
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

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(10.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// Two hours of footage for the timing test (`Media` is ten seconds, so
/// only nine of the 20 000 words were ever captioned).
struct TwoHours;
impl effectcraft_engine::Importer for TwoHours {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage { duration: Tick::from_seconds_f64(7300.0), ..Media.probe(path)? })
    }
}

const WORDS: &[(&str, f64, f64)] = &[
    ("Welcome", 0.2, 0.6),
    ("to", 0.65, 0.75),
    ("the", 0.8, 0.9),
    ("show.", 0.95, 1.4),
    ("Today", 1.8, 2.1),
    ("we", 2.15, 2.25),
    ("talk", 2.3, 2.6),
    ("about", 2.65, 2.9),
    ("rivers", 2.95, 3.4),
    ("and", 3.45, 3.6),
    ("valleys.", 3.65, 3.95),
    ("They", 5.1, 5.3),
    ("take", 5.35, 5.6),
    ("millions", 5.65, 6.1),
    ("of", 6.15, 6.25),
    ("years.", 6.3, 6.8),
];

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    let at = pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0);
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

/// The Captions panel's tab `name` (transcript | style | settings).
fn tab(h: &mut Harness<'_, EffectcraftApp>, name: &str) {
    click(h, &format!("captions.panel.tab.{name}"));
}

/// Wheel over the panel until the control `id` is well
/// inside the panel (the panel is at the window's bottom; a control under the fold can't be clicked).
/// Where the Captions panel shows: upstream's default right column has a frame per
/// group (the panel opens in Effects & Presets' frame, the top 40 %), not the fork's old
/// accordion that ran to the window's bottom and scrolled as one.
fn panel_area(h: &Harness<'_, EffectcraftApp>) -> egui::Rect {
    let r = h.state().auto.find("panel.Captions").map(|e| e.rect).unwrap_or([1300.0, 66.0, 296.0, 1124.0]);
    egui::Rect::from_min_size(pos2(r[0], r[1]), egui::vec2(r[2], r[3]))
}

fn reach(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    for _ in 0..30 {
        let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
        let area = panel_area(h);
        if e.rect[1] + e.rect[3] < area.bottom() - 4.0 {
            return;
        }
        let at = area.center();
        h.event(Event::PointerMoved(at));
        h.step();
        h.event(Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: egui::vec2(0.0, -200.0),
            modifiers: Modifiers::NONE,
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
        });
        h.run_steps(2);
    }
    panic!("{id} never came on screen");
}

fn caption_count(h: &Harness<'_, EffectcraftApp>) -> usize {
    h.state().session.active_comp().map(|c| c.layers.iter().filter(|l| l.caption.is_some()).count()).unwrap_or(0)
}

fn rows(h: &Harness<'_, EffectcraftApp>) -> usize {
    (0..64).take_while(|i| h.state().auto.find(&format!("captions.panel.block.{i}")).is_some()).count()
}

#[test]
fn captions_panel_lists_switches_mode_and_selects() {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/ui/captions-panel.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = WORDS.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 12]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    // (Tall enough for the panel's settings rows and a few captions below them.)
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1200.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    // The footage file doesn't exist: dismiss the missing-footage notice.
    h.state_mut().dialog = None;
    let ctx = h.ctx.clone();
    // (Effects & Presets heads the right column, open: collapse it so the Captions panel has room.)
    h.state_mut().ui.dock.toggle_stacked(effectcraft_ui_egui::dock::PanelKind::EffectsPresets);
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "captions"})).unwrap();
    h.run_steps(4);

    let long = caption_count(&h);
    assert!(long >= 2, "long captions: {long}");
    // (the panel opens on the Transcript tab: a row per caption; the look and the
    // length are on the other tabs.)
    assert_eq!(rows(&h), long, "one row per caption");
    assert!(!has(&h, "captions.style.target") && !has(&h, "captions.settings.length.single"));

    tab(&mut h, "settings");
    click(&mut h, "captions.settings.length.single");
    tab(&mut h, "transcript");
    // Single word: one layer per phrase, a Source Text hold key per word.
    let info = h.state_mut().session.execute("captions.info", json!({})).unwrap();
    assert_eq!(info["tracks"][0]["mode"], "single");
    let single = caption_count(&h);
    assert!(single > long, "phrases: {single} vs {long} long captions");
    assert_eq!(rows(&h), single);
    // One undo step brings the long captions back.
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(3);
    assert_eq!(caption_count(&h), long);

    // Quote captions — the Quotes switch turns finding quotes on and off
    // (a new track starts with it off).
    let quotes = |h: &mut Harness<'_, EffectcraftApp>| h.state_mut().session.execute("captions.info", json!({})).unwrap()["tracks"][0]["quote"]["auto"].clone();
    assert_eq!(quotes(&mut h), false);
    tab(&mut h, "style");
    click(&mut h, "captions.style.rule");
    assert_eq!(quotes(&mut h), true);
    click(&mut h, "captions.style.rule");
    assert_eq!(quotes(&mut h), false);

    // The "Edits apply to" switch left the panel (the Style tab says what an edit
    // applies to); `captions.setScope` stays for scripts.
    assert!(!has(&h, "captions.panel.scope.this"));
    tab(&mut h, "transcript");

    click(&mut h, "captions.panel.block.1");
    let comp = h.state().session.active_comp().unwrap();
    let mut caps: Vec<_> = comp.layers.iter().filter(|l| l.caption.is_some()).collect();
    caps.sort_by_key(|l| l.in_point);
    let second = caps[1].id;
    assert_eq!(h.state().session.state.selected_layers.clone(), vec![second], "clicking a row selects its caption");
    let t = h.state().session.time();
    assert!(t >= caps[1].in_point && t < caps[1].out_point, "the playhead moves into the caption");
}

/// The Captions panel's Theme list shows the library's themes; picking Punch runs
/// `captions.applyTheme {theme: "punch", target: "track"}` (the track's theme becomes a copy of
/// the library's), and editing it afterwards shows the "Modified" state with its two buttons.
#[test]
fn picking_a_theme_in_the_captions_panel_applies_it() {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/ui/captions-theme.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = WORDS.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 12]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1200.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    let ctx = h.ctx.clone();
    h.state_mut().ui.dock.toggle_stacked(effectcraft_ui_egui::dock::PanelKind::EffectsPresets);
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "captions"})).unwrap();
    h.run_steps(4);

    let info = |h: &mut Harness<'_, EffectcraftApp>| h.state_mut().session.execute("captions.info", json!({})).unwrap()["tracks"][0].clone();
    assert_eq!(info(&mut h)["theme"], "track");
    // Open the list, pick Punch (the Style tab).
    // (the gallery: its More… popup shows every theme.)
    tab(&mut h, "style");
    click(&mut h, "captions.style.more");
    assert!(has(&h, "looks.more.punch"), "the list offers the built-in themes");
    assert!(has(&h, "looks.more.neon"));
    click(&mut h, "looks.more.punch");
    let t = info(&mut h);
    assert_eq!(t["theme"], "punch");
    assert_eq!(t["themes"]["punch"]["libraryId"], "punch");
    // `modified` is left out of the JSON while it is false.
    assert_eq!(t["themes"]["punch"]["modified"].as_bool(), None);
    // An edit marks it modified; the panel then offers Update from library.
    h.state_mut().session.execute("captions.setTheme", json!({"stroke": {"width": 0.02}})).unwrap();
    h.run_steps(3);
    assert!(has(&h, "captions.style.update") && has(&h, "captions.style.saveBack"));
    click(&mut h, "captions.style.update");
    let t = info(&mut h);
    assert_eq!((t["themes"]["punch"]["modified"].as_bool(), t["themes"]["punch"]["stroke"]["width"].as_f64()), (None, Some(0.008)));
}

/// Edit ▸ Captions ▸ Export / Import Captions… go through the file dialogs (a
/// cancelled dialog changes nothing).
#[test]
fn caption_file_dialogs() {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/ui/captions-dialogs.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = WORDS.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 12]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    let ctx = h.ctx.clone();
    let dir = std::env::temp_dir().join(format!("ec-ui-captions-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    // Export: the name picked decides the format.
    let vtt = dir.join("out.vtt").to_string_lossy().to_string();
    let pick = vtt.clone();
    h.state_mut().hooks.pick_save_file = Some(Box::new(move |name: &str, ext: &str| {
        assert_eq!((name, ext), ("Master.srt", "srt"));
        Some(pick.clone())
    }));
    // The menu entry reaches the frontend through an event: run a frame.
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "captions.exportDialog", json!({})).unwrap();
    h.run_steps(3);
    let text = std::fs::read_to_string(&vtt).unwrap();
    assert!(text.starts_with("WEBVTT") && text.contains("Welcome to the show."), "{text}");
    // Cancelled: nothing written, no undo step.
    h.state_mut().hooks.pick_save_file = Some(Box::new(|_: &str, _: &str| None));
    let n = h.state().session.history.undo.len();
    std::fs::remove_file(&vtt).unwrap();
    // (since v0.10.0 a frontend command's own answer, here "cancelled", is the command's result)
    let cancelled = |r: Result<serde_json::Value, String>| assert!(r.as_ref().is_ok() || r.as_ref().is_err_and(|e| e == "cancelled"), "{r:?}");
    cancelled(effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "captions.exportDialog", json!({})));
    h.run_steps(3);
    assert!(!std::path::Path::new(&vtt).exists());
    h.state_mut().hooks.pick_files = Some(Box::new(|_: &[&str]| vec![]));
    cancelled(effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "captions.importDialog", json!({})));
    h.run_steps(3);
    assert_eq!(h.state().session.history.undo.len(), n);

    // Import: an SRT becomes a second caption track.
    let srt = dir.join("in.srt").to_string_lossy().to_string();
    std::fs::write(&srt, "1\n00:00:01,000 --> 00:00:02,000\nHello there.\n\n2\n00:00:03,000 --> 00:00:04,500\nGeneral Kenobi.\n").unwrap();
    let pick = srt.clone();
    h.state_mut().hooks.pick_files = Some(Box::new(move |exts: &[&str]| {
        assert_eq!(exts, ["srt", "vtt", "txt"]); // A .txt is a script
        vec![pick.clone()]
    }));
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "captions.importDialog", json!({})).unwrap();
    h.run_steps(3);
    let info = h.state_mut().session.execute("captions.info", json!({})).unwrap();
    assert_eq!(info["tracks"].as_array().map(Vec::len), Some(2), "{info}");

    let _ = std::fs::remove_dir_all(dir);
}

/// The caption colours are sRGB like every colour in the project: a fill typed in
/// the picker is stored as typed (egui's own button read and stored linear values) and keeps its
/// alpha.
#[test]
fn a_picked_caption_fill_keeps_its_srgb_value() {
    use egui_kittest::kittest::Queryable;
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/ui/captions-colour.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = WORDS.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 12]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    s.execute("captions.setStyle", json!({"fill": [1.0, 1.0, 1.0, 0.5]})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1200.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    let ctx = h.ctx.clone();
    h.state_mut().ui.dock.toggle_stacked(effectcraft_ui_egui::dock::PanelKind::EffectsPresets);
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "captions"})).unwrap();
    h.run_steps(4);
    tab(&mut h, "style");
    click(&mut h, "captions.style.fill");
    click(&mut h, "captions.style.fill.colour");
    let hex = h.get_by_role_and_label(egui::accesskit::Role::TextInput, "#").rect().center();
    h.event(Event::PointerMoved(hex));
    h.event(Event::PointerButton { pos: hex, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: hex, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
    for pressed in [true, false] {
        h.event(Event::Key { key: egui::Key::A, physical_key: None, pressed, repeat: false, modifiers: Modifiers::COMMAND });
    }
    h.step();
    h.event(Event::Text("336699".into()));
    h.run_steps(3);
    let info = h.state_mut().session.execute("captions.info", json!({})).unwrap();
    let fill: Vec<f64> = info["tracks"][0]["style"]["fill"].as_array().expect("fill").iter().filter_map(Value::as_f64).collect();
    let want = [0x33, 0x66, 0x99].map(|b| f64::from(b as f32 / 255.0));
    assert_eq!(fill, [want[0], want[1], want[2], 0.5], "stored as typed, alpha kept");
}

// ---------------------------------------------------------------- Captions UI quick wins

/// A footage source with sound, so the recogniser has speech pieces to hear.
struct Tone;
impl FootageSource for Tone {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, item: ItemId, f: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.audio_track(item, f, 0, t, frames, rate)
    }
    fn audio_track(&self, _: ItemId, _: &Footage, _: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        Some(
            (0..frames)
                .flat_map(|i| {
                    let v = 0.14 * ((t.seconds() * f64::from(rate) + i as f64) as f32 * 0.3).sin();
                    [v, v]
                })
                .collect(),
        )
    }
}

/// A recogniser that waits (while `hold` is set) and then hears the words of [`WORDS`]. It stops
/// early when the job is cancelled.
struct Mock {
    hold: Arc<AtomicBool>,
}
impl Recognizer for Mock {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
    fn recognise(&self, _: &Request, progress: &dyn Fn(f64, &str) -> bool) -> Result<Recognised, String> {
        let t0 = std::time::Instant::now();
        while self.hold.load(Ordering::Relaxed) {
            if !progress(0.3, "Recognising speech") {
                return Err("cancelled".into());
            }
            if t0.elapsed() > std::time::Duration::from_secs(30) {
                return Err("the test recogniser timed out".into());
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let words = WORDS.iter().map(|(w, a, b)| RWord { text: (*w).to_string(), start: *a, end: *b, conf: 0.9 }).collect();
        Ok(Recognised { words, language: "en".into(), engine: "mock".into(), ..Default::default() })
    }
    fn align(&self, _: &std::path::Path, _: &[String], _: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        Ok(vec![])
    }
}

/// The process has one recogniser: tests that install theirs take turns, and remove it at the end.
struct Turn(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);
impl Drop for Turn {
    fn drop(&mut self) {
        speech::install(None);
    }
}

/// A sequence with one clip that has sound and no transcript, and the app on it. (
/// split off `job_harness` so the popover tests can install a recogniser of their own.)
fn sequence_harness() -> (Turn, Harness<'static, EffectcraftApp>) {
    let turn = Turn(crate::common::turn());
    let mut s = Session { footage: Arc::new(Tone), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/ui/captions-job.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1200.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    (turn, h)
}

/// [`sequence_harness`] with the mock recogniser installed (after the first frames: the app
/// installs the ML worker's then).
fn job_harness(hold: bool) -> (Turn, Arc<AtomicBool>, Harness<'static, EffectcraftApp>) {
    let (turn, h) = sequence_harness();
    let hold = Arc::new(AtomicBool::new(hold));
    speech::install(Some(Arc::new(Mock { hold: hold.clone() })));
    (turn, hold, h)
}

fn start_job(h: &mut Harness<'_, EffectcraftApp>) {
    h.state_mut().session.execute("captions.generate", json!({"model": "mock", "language": "en", "wait": false})).unwrap();
}

/// Run frames until the background tasks are done (and a few more, for what follows).
fn wait_idle(h: &mut Harness<'_, EffectcraftApp>) {
    for _ in 0..500 {
        if h.state().session.tasks.is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        h.run_steps(1);
    }
    assert!(h.state().session.tasks.is_empty(), "the job didn't finish");
}

/// The running job shows in the Captions panel with its elapsed time and a Cancel
/// button; Cancel ends it as cancelled and the comp gets no caption track.
#[test]
fn the_progress_row_cancels_the_job() {
    let (_turn, _hold, mut h) = job_harness(true);
    let ctx = h.ctx.clone();
    h.state_mut().ui.dock.toggle_stacked(PanelKind::EffectsPresets);
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "captions"})).unwrap();
    start_job(&mut h);
    h.run_steps(6);
    assert!(h.state().auto.find("captions.panel.cancel").is_some(), "the progress row has a Cancel button");
    click(&mut h, "captions.panel.cancel");
    wait_idle(&mut h);
    let rec = h.state().session.job_log.last().cloned().expect("the job was recorded");
    assert_eq!((rec.kind.as_str(), rec.status.as_str()), ("captions", "cancelled"));
    assert!(h.state().session.active_comp().unwrap().captions.is_none(), "no caption track");
    h.run_steps(3);
    assert!(h.state().auto.find("captions.panel.cancel").is_none(), "the row is gone");
}

/// The Captions panel comes up when Auto Captions starts, without taking the focus.
#[test]
fn starting_auto_captions_raises_the_panel() {
    let (_turn, hold, mut h) = job_harness(true);
    h.state_mut().close_panel(PanelKind::Captions);
    h.run_steps(2);
    assert!(!h.state().ui.dock.contains(PanelKind::Captions));
    let focused = h.state().ui.focused;
    start_job(&mut h);
    h.run_steps(4);
    assert!(h.state().ui.dock.contains(PanelKind::Captions), "the panel came up");
    assert_eq!(h.state().ui.focused, focused, "the focus stays");
    hold.store(false, Ordering::Relaxed);
    wait_idle(&mut h);
}

/// The finished message says what was made; a click on it shows the Captions panel,
/// letting it expire doesn't.
#[test]
fn the_finished_message_says_what_was_made_and_a_click_shows_the_panel() {
    for click_it in [true, false] {
        let (_turn, _hold, mut h) = job_harness(false);
        h.state_mut().use_manual_clock(); // No wall-clock 4 s to beat under load
        start_job(&mut h);
        wait_idle(&mut h);
        h.state_mut().ui.status.clear();
        h.run_steps(1);
        let toast = h.state().auto.find("toast").expect("a toast").label.clone();
        assert!(toast.contains(" on “Captions”") && toast.ends_with(" — click to show"), "{toast}");
        assert!(toast.starts_with(|c: char| c.is_ascii_digit()), "{toast}");
        h.state_mut().close_panel(PanelKind::Captions);
        h.run_steps(1);
        assert!(!h.state().ui.dock.contains(PanelKind::Captions));
        if click_it {
            click(&mut h, "toast");
            assert!(h.state().ui.dock.contains(PanelKind::Captions), "the click showed the panel");
            assert_eq!(h.state().ui.focused, PanelKind::Captions);
        } else {
            // Past its 4 s.
            h.state_mut().clock_mut().advance(4.5);
            h.run_steps(4);
            assert!(h.state().auto.find("toast").is_none(), "expired");
            assert!(!h.state().ui.dock.contains(PanelKind::Captions), "an expired message shows nothing");
        }
    }
}

/// The "click to show" window is timed on the app clock, as the toast
/// is. egui's frame time runs at its own pace (here 0.25 s a frame, on a real app's start it is
/// ahead by the start-up), so a job that finished after many frames lost its " — click to show".
#[test]
fn the_click_to_show_window_runs_on_the_app_clock() {
    let (_turn, _hold, mut h) = job_harness(false);
    h.state_mut().use_manual_clock();
    // Frames pass (egui time 5 s further) while the app clock stands still.
    h.run_steps(20);
    start_job(&mut h);
    wait_idle(&mut h);
    h.state_mut().ui.status.clear();
    h.run_steps(1);
    let toast = h.state().auto.find("toast").expect("a toast").label.clone();
    assert!(toast.ends_with(" — click to show"), "{toast}");
    // Past its 4 s on the app clock it is gone, however few frames ran.
    h.state_mut().clock_mut().advance(4.5);
    h.run_steps(2);
    assert!(h.state().auto.find("toast").is_none(), "expired on the app clock");
}

/// Edit ▸ Captions ▸ Export works on the active composition and the track the panel
/// shows (here the second), and offers `<comp name>.srt`.
#[test]
fn export_uses_the_panels_current_track_and_the_comp_name() {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "My: Talk", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/ui/captions-export.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = WORDS.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 12]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let dir = std::env::temp_dir().join(format!("ec-ui-captions-export-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let srt = dir.join("in.srt").to_string_lossy().to_string();
    std::fs::write(&srt, "1\n00:00:01,000 --> 00:00:02,000\nHello there.\n\n2\n00:00:03,000 --> 00:00:04,500\nGeneral Kenobi.\n").unwrap();
    s.execute("captions.import", json!({"path": srt})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1200.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    let ctx = h.ctx.clone();
    h.state_mut().ui.dock.toggle_stacked(PanelKind::EffectsPresets);
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "captions"})).unwrap();
    h.run_steps(4);
    // The panel on the second track.
    click(&mut h, "captions.panel.track");
    click(&mut h, "captions.panel.track.1");
    h.run_steps(3);
    let out = dir.join("out.srt").to_string_lossy().to_string();
    let offered = Arc::new(std::sync::Mutex::new(String::new()));
    let (pick, seen) = (out.clone(), offered.clone());
    h.state_mut().hooks.pick_save_file = Some(Box::new(move |name: &str, ext: &str| {
        assert_eq!(ext, "srt");
        *seen.lock().unwrap() = name.to_string();
        Some(pick.clone())
    }));
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "captions.exportDialog", json!({})).unwrap();
    h.run_steps(3);
    assert_eq!(*offered.lock().unwrap(), "My_ Talk.srt", "the comp's name, made safe for a file name");
    let text = std::fs::read_to_string(&out).unwrap();
    assert!(text.contains("General Kenobi.") && !text.contains("Welcome"), "the second track: {text}");
    let _ = std::fs::remove_dir_all(dir);
}

// ---------------------------------------------------------------- popover and entry points

/// A recogniser that remembers what it was asked, and hears the words of [`WORDS`].
#[derive(Default)]
struct Rec {
    seen: std::sync::Mutex<Vec<Request>>,
    /// The models it was asked to pre-warm.
    prewarmed: std::sync::Mutex<Vec<String>>,
}
impl Recognizer for Rec {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
    fn recognise(&self, req: &Request, _: &dyn Fn(f64, &str) -> bool) -> Result<Recognised, String> {
        self.seen.lock().unwrap_or_else(|e| e.into_inner()).push(req.clone());
        let words = WORDS.iter().map(|(w, a, b)| RWord { text: (*w).to_string(), start: *a, end: *b, conf: 0.9 }).collect();
        Ok(Recognised { words, language: req.language.clone().unwrap_or_else(|| "en".into()), engine: "rec".into(), ..Default::default() })
    }
    fn align(&self, _: &std::path::Path, _: &[String], _: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        Ok(vec![])
    }
    fn models(&self) -> Vec<(String, bool, u32)> {
        vec![("small".into(), true, 967)]
    }
    fn prewarm(&self, model: &str) {
        self.prewarmed.lock().unwrap_or_else(|e| e.into_inner()).push(model.to_string());
    }
}

fn rec_harness() -> (Turn, Arc<Rec>, Harness<'static, EffectcraftApp>) {
    let (turn, mut h) = sequence_harness();
    let rec = Arc::new(Rec::default());
    speech::install(Some(rec.clone() as Arc<dyn Recognizer>));
    h.run_steps(2);
    (turn, rec, h)
}

fn seen(rec: &Rec) -> Vec<Request> {
    rec.seen.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

fn press(h: &mut Harness<'_, EffectcraftApp>, key: egui::Key, modifiers: Modifiers) {
    for pressed in [true, false] {
        h.event(Event::Key { key, physical_key: None, pressed, repeat: false, modifiers });
    }
    h.run_steps(3);
}

fn has(h: &Harness<'_, EffectcraftApp>, id: &str) -> bool {
    h.state().auto.find(id).is_some()
}

fn label_of(h: &Harness<'_, EffectcraftApp>, id: &str) -> Option<String> {
    h.state().auto.find(id).map(|e| e.label.clone())
}

fn right_click(h: &mut Harness<'_, EffectcraftApp>, at: egui::Pos2) {
    for pressed in [true, false] {
        h.event(Event::PointerMoved(at));
        h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

fn right_click_on(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let at = centre(h, id);
    right_click(h, at);
}

fn menu_has(h: &Harness<'_, EffectcraftApp>, label: &str) -> bool {
    egui_kittest::kittest::Queryable::query_by_label(h, label).is_some()
}

fn menu_pick(h: &mut Harness<'_, EffectcraftApp>, label: &str) {
    egui_kittest::kittest::Queryable::get_by_label(&*h, label).click();
    h.run_steps(3);
}

fn centre(h: &Harness<'_, EffectcraftApp>, id: &str) -> egui::Pos2 {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0)
}

fn first_clip(h: &Harness<'_, EffectcraftApp>) -> u64 {
    h.state().session.active_comp().and_then(|c| c.layers.iter().find(|l| l.clip.is_some())).map(|l| l.id.0).expect("a clip")
}

/// The Edit toolbar's Captions button opens the popover under itself (no
/// selection: the whole sequence); Escape closes it without starting a job.
#[test]
fn the_toolbar_button_opens_the_popover_under_it_and_escape_closes_it() {
    let (_turn, rec, mut h) = rec_harness();
    // `clip.add` selected the clip: nothing selected here.
    h.state_mut().session.state.selected_layers.clear();
    h.run_steps(2);
    assert!(!has(&h, "captions.popover"));
    click(&mut h, "edit.toolbar.captions");
    // The popover's first frame is egui's sizing pass (600 points wide, so the screen edge pushes it
    // left); `find` also reads the frame before, so step past it.
    h.run_steps(2);
    let pop = h.state().auto.find("captions.popover").expect("the popover opened").clone();
    let btn = h.state().auto.find("edit.toolbar.captions").expect("the button").clone();
    assert!(pop.rect[1] >= btn.rect[1] + btn.rect[3] - 0.5, "under the button: {pop:?} / {btn:?}");
    assert!((pop.rect[0] - btn.rect[0]).abs() < 2.0, "at its left edge: {pop:?} / {btn:?}");
    assert!(has(&h, "captions.popover.what.all") && !has(&h, "captions.popover.what.given"), "no selection: the whole sequence");
    press(&mut h, egui::Key::Escape, Modifiers::NONE);
    assert!(!has(&h, "captions.popover"), "Escape closed it");
    assert!(h.state().session.tasks.is_empty() && seen(&rec).is_empty(), "and started nothing");
}

/// The toolbar names the selected clips; a click outside closes the popover.
#[test]
fn the_toolbar_button_captions_the_selection_and_a_click_outside_closes_it() {
    let (_turn, _rec, mut h) = rec_harness();
    let id = first_clip(&h);
    h.state_mut().session.execute("layer.select", json!({"layers": [id]})).unwrap();
    h.run_steps(2);
    click(&mut h, "edit.toolbar.captions");
    assert_eq!(label_of(&h, "captions.popover.what.given").as_deref(), Some("Selected clips"));
    let outside = pos2(20.0, 1150.0);
    h.event(Event::PointerMoved(outside));
    h.step();
    h.event(Event::PointerButton { pos: outside, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.event(Event::PointerButton { pos: outside, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    assert!(!has(&h, "captions.popover"), "a click outside closed it");
}

/// Generate sends the choices made (language, model, look, length, names
/// and terms) to the recogniser and the track, and remembers them.
#[test]
fn generate_sends_the_chosen_params_and_remembers_them() {
    let (_turn, rec, mut h) = rec_harness();
    click(&mut h, "edit.toolbar.captions");
    click(&mut h, "captions.popover.advanced");
    click(&mut h, "captions.popover.language.ja");
    click(&mut h, "captions.popover.model.small");
    click(&mut h, "captions.popover.look.karaoke");
    click(&mut h, "captions.popover.length.short");
    click(&mut h, "captions.popover.vocabulary");
    h.event(Event::Text("Kaito, Mirei".into()));
    h.run_steps(2);
    click(&mut h, "captions.popover.generate");
    assert!(!has(&h, "captions.popover"), "Generate closed it");
    wait_idle(&mut h);
    let asked = seen(&rec);
    assert_eq!(asked.len(), 1, "one recognition");
    assert_eq!((asked[0].model.as_str(), asked[0].language.as_deref()), ("small", Some("ja")));
    assert_eq!(asked[0].hotwords, ["Kaito", "Mirei"]);
    let info = h.state_mut().session.execute("captions.info", json!({})).unwrap();
    assert_eq!(info["vocabulary"], json!(["Kaito", "Mirei"]));
    assert_eq!((info["tracks"][0]["mode"].as_str(), info["tracks"][0]["style"]["highlight"].as_str()), (Some("short"), Some("karaoke")));
    let remembered = h.state().session.prefs.captions.clone();
    assert_eq!((remembered.language.as_str(), remembered.model.as_str(), remembered.highlight.as_str()), ("ja", "small", "karaoke"));
    assert!(remembered.advanced_open);
}

/// Edit ▸ Captions ▸ Auto Captions... (the command the menu rows and Alt+C run)
/// opens the popover, not a form; Alt+C does the same; a call with a choice still runs.
#[test]
fn the_menu_command_and_alt_c_open_the_popover_not_a_form() {
    let (_turn, _rec, mut h) = rec_harness();
    let ctx = h.ctx.clone();
    let r = effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "captions.generate", json!({})).unwrap();
    h.run_steps(3);
    assert_eq!(r["popover"], "captions");
    assert!(has(&h, "captions.popover"));
    assert!(h.state().dialog.is_none(), "no form");
    press(&mut h, egui::Key::Escape, Modifiers::NONE);
    assert!(!has(&h, "captions.popover"));
    press(&mut h, egui::Key::C, Modifiers::ALT);
    assert!(has(&h, "captions.popover"), "Alt+C opened it");
    press(&mut h, egui::Key::Escape, Modifiers::NONE);
    let started = effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "captions.generate", json!({"mode": "long", "wait": false}));
    h.run_steps(2);
    assert!(started.is_ok() && !has(&h, "captions.popover"), "{started:?}");
    wait_idle(&mut h);
}

/// Opening the popover runs `captions.prewarm` once (the speech models load while
/// the choices are made), not again on the frames after.
#[test]
fn opening_the_popover_prewarms_the_speech_models() {
    let (_turn, rec, mut h) = rec_harness();
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "captions.generate", json!({})).unwrap();
    h.run_steps(4);
    assert!(has(&h, "captions.popover"));
    let ran = h.state().session.journal.iter().filter(|(id, _)| id == "captions.prewarm").count();
    assert_eq!(ran, 1, "once, when it opened");
    assert_eq!(rec.prewarmed.lock().unwrap_or_else(|e| e.into_inner()).len(), 1);
    press(&mut h, egui::Key::Escape, Modifiers::NONE);
    assert!(!has(&h, "captions.popover"));
}

/// The clip menu's Auto Captions… and an audio header's Caption This Track… open
/// the popover for that clip / that track.
#[test]
fn the_clip_menu_and_the_audio_header_open_the_popover_for_their_clips() {
    let (_turn, _rec, mut h) = rec_harness();
    let id = first_clip(&h);
    right_click_on(&mut h, &format!("edit.clip.{id}.video"));

    assert!(menu_has(&h, "Auto Captions…"), "the clip menu has the row");
    menu_pick(&mut h, "Auto Captions…");
    assert_eq!(label_of(&h, "captions.popover.what.given").as_deref(), Some("This clip"));
    press(&mut h, egui::Key::Escape, Modifiers::NONE);
    let hdr = h.state().auto.find("edit.track.a.0").expect("the audio header").clone();
    right_click(&mut h, pos2(hdr.rect[0] + 30.0, hdr.rect[1] + hdr.rect[3] / 2.0));
    assert!(menu_has(&h, "Caption This Track…"), "the audio header has the row");
    menu_pick(&mut h, "Caption This Track…");
    assert_eq!(label_of(&h, "captions.popover.what.given").as_deref(), Some("This track"));
    press(&mut h, egui::Key::Escape, Modifiers::NONE);
    let v = h.state().auto.find("edit.track.v.0").expect("the video header").clone();
    right_click(&mut h, pos2(v.rect[0] + 30.0, v.rect[1] + v.rect[3] / 2.0));
    assert!(menu_has(&h, "Delete Track") && !menu_has(&h, "Caption This Track…"), "a video header has no such row");
}

/// Home ▸ right-click a recent project ▸ Open and Add Captions opens the project
/// and the popover for the whole of it.
#[test]
fn a_recent_project_opens_with_the_popover() {
    let (_turn, _rec, mut h) = rec_harness();
    let dir = std::env::temp_dir().join(format!("ec-ui-captions-home-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("Talk.ecproj").to_string_lossy().to_string();
    h.state_mut().session.execute("file.saveAs", json!({"path": path})).unwrap();
    h.state_mut().session.prefs.push_recent(&path);
    h.state_mut().ui.start_screen = true;
    h.run_steps(3);
    right_click_on(&mut h, "home.recent.0");

    assert!(menu_has(&h, "Open and Add Captions"), "the recent row's menu");
    menu_pick(&mut h, "Open and Add Captions");
    h.run_steps(3);
    assert!(h.state().session.active_comp().is_some(), "the project opened");
    assert!(!h.state().ui.start_screen, "Home is left");
    assert!(has(&h, "captions.popover"), "the popover opened");
    assert!(has(&h, "captions.popover.what.all"), "for the whole sequence");
    let _ = std::fs::remove_dir_all(dir);
}

// ---------------------------------------------------------------- 1000 (the Transcript tab)

/// (text, start, end, confidence): three sentences with long pauses between (three Long captions),
/// a filler in the first and doubted words in the first two.
const TALK: &[(&str, f64, f64, f64)] = &[
    ("Welcome", 0.2, 0.6, 1.0),
    ("um", 0.7, 0.95, 1.0),
    ("to", 1.0, 1.1, 1.0),
    ("the", 1.15, 1.25, 1.0),
    ("show.", 1.3, 1.8, 0.3),
    ("Today", 4.0, 4.3, 1.0),
    ("we", 4.35, 4.45, 1.0),
    ("talk", 4.5, 4.8, 1.0),
    ("about", 4.85, 5.1, 1.0),
    ("rivers", 5.15, 5.6, 0.2),
    ("and", 5.65, 5.8, 1.0),
    ("valleys.", 5.85, 6.4, 1.0),
    ("They", 8.6, 8.8, 1.0),
    ("take", 8.85, 9.1, 1.0),
    ("years.", 9.15, 9.6, 1.0),
];

/// The app on a captioned clip (`TALK`, Long) with the Captions panel open: a sequence, or a classic
/// composition. Returns the clip's layer id too.
fn talk_harness(sequence: bool) -> (Harness<'static, EffectcraftApp>, u64) {
    talk_harness_in(sequence, None)
}

/// [`talk_harness`] with a settings store (the theme library's user themes).
fn talk_harness_in(sequence: bool, config: Option<Arc<dyn effectcraft_engine::config::ConfigStore>>) -> (Harness<'static, EffectcraftApp>, u64) {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), config, ..Default::default() };
    if sequence {
        s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    } else {
        s.execute("comp.new", json!({"name": "Main", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
        s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    }
    let item = s.execute("file.import", json!({"paths": ["/ui/captions-transcript.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = TALK.iter().map(|(w, a, b, c)| json!({"text": w, "start": a, "end": b, "conf": c})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 10]]})).unwrap();
    let clip = if sequence {
        s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap()
    } else {
        s.execute("layer.addItem", json!({"item": item})).unwrap()["layer"].as_u64().unwrap()
    };
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1200.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    let ctx = h.ctx.clone();
    h.state_mut().ui.dock.toggle_stacked(PanelKind::EffectsPresets);
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "captions"})).unwrap();
    h.run_steps(4);
    (h, clip)
}

fn word_id(block: usize, word: usize) -> String {
    format!("captions.transcript.word.{block}.{word}")
}

fn text_of(h: &Harness<'_, EffectcraftApp>, id: &str) -> String {
    h.state().auto.find(id).map(|e| e.label.clone()).unwrap_or_default()
}

fn centre_of(h: &Harness<'_, EffectcraftApp>, id: &str) -> egui::Pos2 {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}"));
    pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0)
}

/// Caption layers, by time.
fn caption_layers(h: &Harness<'_, EffectcraftApp>) -> Vec<u64> {
    let mut v: Vec<_> = h.state().session.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_some()).map(|l| (l.in_point, l.id.0)).collect();
    v.sort();
    v.into_iter().map(|x| x.1).collect()
}

fn info_blocks(h: &mut Harness<'_, EffectcraftApp>) -> Vec<Value> {
    h.state_mut().session.execute("captions.info", json!({})).unwrap()["tracks"][0]["blocks"].as_array().cloned().unwrap_or_default()
}

fn type_text(h: &mut Harness<'_, EffectcraftApp>, text: &str) {
    h.event(Event::Text(text.into()));
    h.run_steps(2);
}

fn key(h: &mut Harness<'_, EffectcraftApp>, key: egui::Key, modifiers: Modifiers) {
    for pressed in [true, false] {
        h.event(Event::Key { key, physical_key: None, pressed, repeat: false, modifiers });
    }
    h.run_steps(2);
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

/// Two clicks in one frame: a double click. The events go straight into the frame's input: the
/// harness's queued events each get a frame of their own, 0.25 s apart, past egui's 0.3 s
/// double-click delay.
fn double_click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let at = centre_of(h, id);
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false, true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    }
    h.run_steps(3);
}

/// The panel opens on the Transcript tab (a row per caption, the look on another tab), switching
/// tabs keeps the track picked, "+ New track" adds one in one undo step.
#[test]
fn the_panel_opens_on_the_transcript_and_switching_tabs_keeps_the_track() {
    let (mut h, _) = talk_harness(true);
    for id in [
        "captions.panel.tab.transcript",
        "captions.panel.tab.style",
        "captions.panel.tab.settings",
        "captions.panel.track",
        "captions.panel.newTrack",
        "captions.panel.show",
    ] {
        assert!(has(&h, id), "{id}");
    }
    assert_eq!(rows(&h), 3, "the Transcript tab: a row per caption");
    assert!(!has(&h, "captions.style.target"), "the look is on the Style tab");
    tab(&mut h, "style");
    assert!(has(&h, "captions.style.target") && rows(&h) == 0);
    tab(&mut h, "settings");
    assert!(has(&h, "captions.settings.length.long") && has(&h, "captions.settings.export"));
    tab(&mut h, "transcript");
    assert_eq!(rows(&h), 3);

    // + New track: one more track, one undo step.
    let undo = h.state().session.history.undo.len();
    click(&mut h, "captions.panel.newTrack");
    let tracks = h.state_mut().session.execute("captions.info", json!({})).unwrap()["tracks"].as_array().map(Vec::len);
    assert_eq!(tracks, Some(2));
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(3);

    // An imported SRT is a second track with two captions; pick it, change tabs, it stays.
    let dir = std::env::temp_dir().join(format!("ec-ui-transcript-tabs-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let srt = dir.join("in.srt").to_string_lossy().to_string();
    std::fs::write(&srt, "1\n00:00:01,000 --> 00:00:02,000\nHello there.\n\n2\n00:00:03,000 --> 00:00:04,500\nGeneral Kenobi.\n").unwrap();
    h.state_mut().session.execute("captions.import", json!({"path": srt})).unwrap();
    h.run_steps(3);
    click(&mut h, "captions.panel.track");
    click(&mut h, "captions.panel.track.1");
    assert_eq!(rows(&h), 2, "the imported track's captions");
    tab(&mut h, "style");
    tab(&mut h, "settings");
    tab(&mut h, "transcript");
    assert_eq!(rows(&h), 2, "the track survived the tab changes");
    let _ = std::fs::remove_dir_all(dir);
}

/// The Show captions eye hides the track's captions: the caption lane in a sequence, the captions'
/// video switches in a classic composition; a later sync leaves it as it is.
#[test]
fn the_eye_hides_the_captions_in_both_views() {
    for sequence in [false, true] {
        let (mut h, _) = talk_harness(sequence);
        let hidden = |h: &Harness<'_, EffectcraftApp>| {
            let c = h.state().session.active_comp().unwrap();
            match &c.edit {
                Some(e) => e.video_tracks.iter().any(|t| t.captions.is_some() && t.off),
                None => c.layers.iter().filter(|l| l.caption.is_some()).all(|l| !l.switches.video),
            }
        };
        assert!(!hidden(&h), "shown to begin with (sequence: {sequence})");
        click(&mut h, "captions.panel.show");
        assert!(hidden(&h), "the eye hides the captions (sequence: {sequence})");
        // A restyle re-syncs the captions: they stay hidden.
        h.state_mut().session.execute("captions.setStyle", json!({"uppercase": true})).unwrap();
        h.run_steps(2);
        assert!(hidden(&h), "the sync keeps it (sequence: {sequence})");
        click(&mut h, "captions.panel.show");
        assert!(!hidden(&h), "and shows them again (sequence: {sequence})");
    }
}

/// The words are on the tab, the playing word follows the playhead, a filler is struck through,
/// and a click on a word jumps there and selects its caption.
#[test]
fn the_transcript_follows_the_playing_word_strikes_fillers_and_jumps_on_a_click() {
    let (mut h, _) = talk_harness(true);
    assert_eq!(rows(&h), 3);
    assert_eq!(text_of(&h, &word_id(0, 0)), "Welcome");
    assert_eq!(text_of(&h, &word_id(0, 1)), "um [filler]", "the filler is struck through");
    assert_eq!(text_of(&h, &word_id(0, 2)), "to");
    assert_eq!(text_of(&h, &word_id(1, 4)), "rivers");
    // The playing word moves with the playhead.
    h.state_mut().session.execute("time.set", json!({"time": 0.75})).unwrap();
    h.run_steps(3);
    assert_eq!(text_of(&h, "captions.transcript.playing"), "um");
    let first = h.state().auto.find("captions.transcript.playing").map(|e| e.rect);
    h.state_mut().session.execute("time.set", json!({"time": 5.2})).unwrap();
    h.run_steps(3);
    assert_eq!(text_of(&h, "captions.transcript.playing"), "rivers");
    assert_ne!(h.state().auto.find("captions.transcript.playing").map(|e| e.rect), first);
    // Click "the": the playhead goes to its start, its caption is selected.
    click(&mut h, &word_id(0, 3));
    let t = h.state().session.time().seconds();
    // The playhead is on frames: "the" starts at 1.15 s, inside frame 35 at 30 fps (1.1667 s).
    assert!((t - 35.0 / 30.0).abs() < 1e-6, "the frame at the word's start: {t}");
    assert_eq!(h.state().session.state.selected_layers.iter().map(|l| l.0).collect::<Vec<_>>(), vec![caption_layers(&h)[0]]);
}

/// Drag over three words, Theme ▸ Quote Gradient: one undo step, the words' caption says its theme
/// comes from words.
#[test]
fn dragging_over_words_and_choosing_a_theme_is_one_undo_step() {
    let (mut h, _) = talk_harness(true);
    let (a, b) = (centre_of(&h, &word_id(1, 0)), centre_of(&h, &word_id(1, 2)));
    drag(&mut h, a, b);
    assert!(has(&h, "captions.transcript.bar.theme"), "the bar is over the selection");
    for id in ["captions.transcript.bar.split", "captions.transcript.bar.merge", "captions.transcript.bar.delete", "captions.transcript.bar.copy"] {
        assert!(has(&h, id), "{id}");
    }
    let undo = h.state().session.history.undo.len();
    click(&mut h, "captions.transcript.bar.theme");
    click(&mut h, "captions.transcript.bar.theme.quote-gradient");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    let blocks = info_blocks(&mut h);
    assert!(blocks.iter().any(|b| b["themeFrom"] == "words"), "{blocks:?}");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert!(info_blocks(&mut h).iter().all(|b| b["themeFrom"] == "track"));
}

/// The bar's Emphasis toggle emphasises the words dragged over in one undo step, and
/// again removes it; the Settings tab's Formatting choices run `captions.setFormat`.
#[test]
fn the_emphasis_toggle_emphasises_the_selected_words_in_one_undo_step() {
    let (mut h, _) = talk_harness(true);
    let (a, b) = (centre_of(&h, &word_id(1, 0)), centre_of(&h, &word_id(1, 1)));
    drag(&mut h, a, b);
    assert!(has(&h, "captions.transcript.bar.emphasis"), "the bar has an Emphasis button");
    let on = |h: &mut Harness<'_, EffectcraftApp>| -> Vec<String> {
        info_blocks(h)
            .iter()
            .flat_map(|b| b["words"].as_array().cloned().unwrap_or_default())
            .filter(|w| w["emphasis"] == true)
            .map(|w| w["text"].as_str().unwrap_or("").to_string())
            .collect()
    };
    assert!(on(&mut h).is_empty());
    let undo = h.state().session.history.undo.len();
    click(&mut h, "captions.transcript.bar.emphasis");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    assert_eq!(on(&mut h), ["Today", "we"]);
    // The selection stays: the same button takes it off again.
    click(&mut h, "captions.transcript.bar.emphasis");
    assert!(on(&mut h).is_empty(), "toggled back");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(on(&mut h), ["Today", "we"]);
}

#[test]
fn the_formatting_choices_in_settings_run_set_format() {
    let (mut h, _) = talk_harness(true);
    tab(&mut h, "settings");
    for id in [
        "captions.settings.format.numbers.digits",
        "captions.settings.format.profanity.mask",
        "captions.settings.format.punctuation.endOfSentence",
        "captions.settings.format.ass",
        "captions.settings.importAlign",
    ] {
        assert!(has(&h, id), "{id}");
    }
    let undo = h.state().session.history.undo.len();
    click(&mut h, "captions.settings.format.punctuation.off");
    assert_eq!(h.state().session.history.undo.len(), undo + 1);
    assert_eq!(h.state_mut().session.execute("captions.info", json!({})).unwrap()["tracks"][0]["format"]["punctuation"], "off");
    assert!(info_blocks(&mut h).iter().all(|b| !b["text"].as_str().unwrap_or("").contains('.')), "no full stops are shown");
}

/// Find "Today", Replace with "Yesterday", Replace all: one `captions.replace`, one undo step.
#[test]
fn replace_all_from_the_tab() {
    let (mut h, _) = talk_harness(true);
    click(&mut h, "captions.transcript.find");
    type_text(&mut h, "Today");
    click(&mut h, "captions.transcript.replace");
    type_text(&mut h, "Yesterday");
    assert!(has(&h, "captions.transcript.next") && has(&h, "captions.transcript.prev"));
    let undo = h.state().session.history.undo.len();
    click(&mut h, "captions.transcript.replaceAll");
    assert!(info_blocks(&mut h)[1]["text"].as_str().unwrap_or("").starts_with("Yesterday we talk"), "{:?}", info_blocks(&mut h));
    assert_eq!(h.state().session.history.undo.len(), undo + 1);
}

/// "Next uncertain word" visits the doubtful words in order ("show." of the first caption, "rivers"
/// of the second), then wraps.
#[test]
fn next_uncertain_word_visits_each_doubtful_word_in_order() {
    let (mut h, _) = talk_harness(true);
    let layers = caption_layers(&h);
    let selected = |h: &Harness<'_, EffectcraftApp>| h.state().session.state.selected_layers.iter().map(|l| l.0).collect::<Vec<_>>();
    click(&mut h, "captions.transcript.nextUncertain");
    assert_eq!(selected(&h), vec![layers[0]], "show.");
    let t = h.state().session.time().seconds();
    assert!((0.99..=2.3).contains(&t), "0.3 s before the word, then playing: {t}");
    click(&mut h, "captions.transcript.nextUncertain");
    assert_eq!(selected(&h), vec![layers[1]], "rivers");
    click(&mut h, "captions.transcript.nextUncertain");
    assert_eq!(selected(&h), vec![layers[0]], "and round again");
}

/// Editing a word with "Always spell it this way" ticked adds the new spelling to the vocabulary
/// (and the edit still goes through `captions.editText`); without it the vocabulary stays.
#[test]
fn always_spell_it_this_way_adds_the_word_to_the_vocabulary() {
    let (mut h, _) = talk_harness(true);
    let vocabulary =
        |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().unwrap().captions.as_ref().map(|c| c.vocabulary.clone()).unwrap_or_default();
    double_click(&mut h, &word_id(1, 0));
    assert!(has(&h, "captions.transcript.edit") && has(&h, "captions.transcript.spell"), "the editor opened");
    key(&mut h, egui::Key::A, Modifiers::COMMAND);
    type_text(&mut h, "Todai we talk about rivers and valleys.");
    click(&mut h, "captions.transcript.spell");
    assert!(has(&h, "captions.transcript.edit"), "ticking the box doesn't end the edit");
    key(&mut h, egui::Key::Enter, Modifiers::NONE);
    assert!(info_blocks(&mut h)[1]["text"].as_str().unwrap_or("").starts_with("Todai we talk"), "{:?}", info_blocks(&mut h)[1]);
    assert_eq!(vocabulary(&h), vec!["Todai".to_string()]);
    // The same without the tick: the vocabulary is as it was.
    double_click(&mut h, &word_id(1, 1));
    key(&mut h, egui::Key::A, Modifiers::COMMAND);
    type_text(&mut h, "Todai wee talk about rivers and valleys.");
    key(&mut h, egui::Key::Enter, Modifiers::NONE);
    assert!(info_blocks(&mut h)[1]["text"].as_str().unwrap_or("").starts_with("Todai wee talk"));
    assert_eq!(vocabulary(&h), vec!["Todai".to_string()]);
}

/// 1000 (item 7) — a two-hour Single-word track (about 20 000 captions): `captions.info`
/// within 30 ms, the first frame of the tab (building the height table) and a frame while
/// scrolling (budget 4 ms). Run by hand with the app closed:
/// `cargo test -p effectcraft-ui-egui --profile gate --test ui_custom -- captions::transcript_tab_two_hours --ignored --nocapture`.
#[test]
#[ignore = "timing"]
fn transcript_tab_two_hours() {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(TwoHours)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Long", "width": 1920, "height": 1080, "frameRate": 30, "duration": 7300})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/ui/captions-two-hours.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = (0..20_000).map(|i| json!({"text": format!("word{i}"), "start": i as f64 * 0.36, "end": i as f64 * 0.36 + 0.3})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 7200]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "single"})).unwrap();
    let t0 = std::time::Instant::now();
    let info = s.execute("captions.info", json!({})).unwrap();
    let info_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let n = info["tracks"][0]["blocks"].as_array().map_or(0, Vec::len);
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1200.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    let ctx = h.ctx.clone();
    h.state_mut().ui.dock.toggle_stacked(PanelKind::EffectsPresets);
    // The same frames with the panel still closed: what the rest of the app costs with this many captions.
    let mut base = vec![];
    for _ in 0..10 {
        let t0 = std::time::Instant::now();
        h.step();
        base.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    base.sort_by(f64::total_cmp);
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "captions"})).unwrap();
    let t0 = std::time::Instant::now();
    h.step();
    let first_ms = t0.elapsed().as_secs_f64() * 1000.0;
    h.run_steps(2);
    let mut frames = vec![];
    for k in 0..40 {
        h.event(Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: egui::vec2(0.0, -8.0 - k as f32),
            modifiers: Modifiers::NONE,
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
        });
        let t0 = std::time::Instant::now();
        h.step();
        frames.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    frames.sort_by(f64::total_cmp);
    println!(
        "{n} captions: captions.info {info_ms:.1} ms (budget 30), first frame (height table) {first_ms:.1} ms, scrolling frame median {:.2} ms (budget 4; the same frame with the panel closed: {:.2} ms)",
        frames[frames.len() / 2],
        base[base.len() / 2]
    );
    assert!(n > 5_000, "{n}: 20 000 words make about 10 000 Single-word captions");
}

/// Sixty Long captions, a sentence each, of plain, wide and narrow letters (so some estimated
/// heights are off until laid out), on a sequence with the Captions panel open.
fn long_harness() -> Harness<'static, EffectcraftApp> {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(TwoHours)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Long", "width": 1920, "height": 1080, "frameRate": 30, "duration": 600})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/ui/captions-long.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let mut words: Vec<Value> = vec![];
    for i in 0..60 {
        let text = match i % 3 {
            0 => format!("Sentence {i} carries a good number of plain words so that its text wraps."),
            1 => format!("WWWWMM {i} MMWWWW WWMMWW MMMMWW WWWWWW MMWWMM WWMM."),
            _ => format!("ill {i} lil iil lli ilil lill."),
        };
        let t0 = i as f64 * 6.0;
        for (k, w) in text.split(' ').enumerate() {
            let a = t0 + k as f64 * 0.3;
            words.push(json!({"text": w, "start": a, "end": a + 0.25}));
        }
    }
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 400]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1200.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    let ctx = h.ctx.clone();
    // (Editing docks Captions in the left group; the old Default needed Effects & Presets folded.)
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "captions"})).unwrap();
    h.run_steps(4);
    h
}

fn rect_of(h: &Harness<'_, EffectcraftApp>, id: &str) -> Option<egui::Rect> {
    h.state().auto.find(id).map(|e| egui::Rect::from_min_size(pos2(e.rect[0], e.rect[1]), egui::vec2(e.rect[2], e.rect[3])))
}

/// The captions drawn now, inside the list: (index, row rect, the height of its laid-out text).
fn drawn_rows(h: &Harness<'_, EffectcraftApp>) -> Vec<(usize, egui::Rect, f32)> {
    let list = rect_of(h, "captions.transcript.list").expect("the list");
    (0..200)
        .filter_map(|i| {
            let r = rect_of(h, &format!("captions.panel.block.{i}"))?;
            let text = rect_of(h, &format!("captions.transcript.text.{i}"))?;
            // (Half a point of float rounding: the last row ends exactly at the list's bottom.)
            (r.top() >= list.top() - 0.5 && r.bottom() <= list.bottom() + 0.5).then_some((i, r, text.height()))
        })
        .collect()
}

/// Heights are estimated until a caption is laid out; scrolling to the end shows
/// every caption at its laid-out height (its row as tall as its text plus the padding, rows one
/// after another).
#[test]
fn scrolling_to_the_end_shows_every_caption_at_its_laid_out_height() {
    let mut h = long_harness();
    let check = |h: &Harness<'_, EffectcraftApp>, what: &str| {
        let rows = drawn_rows(h);
        assert!(rows.len() >= 2, "{what}: {} rows drawn", rows.len());
        for (i, r, text_h) in &rows {
            let want = (text_h + 6.0).max(32.0);
            assert!((r.height() - want).abs() < 0.6, "{what}: caption {i} is {} tall, its text needs {want}", r.height());
        }
        for w in rows.windows(2) {
            assert!((w[1].1.top() - w[0].1.bottom() - 2.0).abs() < 0.6, "{what}: rows {} and {} follow each other", w[0].0, w[1].0);
        }
        rows.last().map_or(0, |r| r.0)
    };
    check(&h, "first frames");
    let list = rect_of(&h, "captions.transcript.list").unwrap();
    let mut last = 0;
    for _ in 0..80 {
        h.event(Event::PointerMoved(list.center()));
        h.event(Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: egui::vec2(0.0, -6.0),
            modifiers: Modifiers::NONE,
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
        });
        h.run_steps(3);
        last = check(&h, "scrolling");
    }
    let blocks = info_blocks(&mut h).len();
    assert_eq!(last + 1, blocks, "scrolled to the last caption");
}

/// A drag from the first caption held below the list scrolls it and extends the
/// selection to captions that were off screen.
#[test]
fn a_drag_below_the_list_scrolls_and_extends_the_selection() {
    let mut h = long_harness();
    let shown = drawn_rows(&h).last().map(|r| r.0).expect("rows");
    assert!(shown < 30, "most captions are off screen: {shown}");
    let from = centre_of(&h, &word_id(0, 0));
    let list = rect_of(&h, "captions.transcript.list").unwrap();
    let below = pos2(from.x, list.bottom() + 80.0);
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    for k in 1..=4 {
        h.event(Event::PointerMoved(from + (below - from) * (k as f32 / 4.0)));
        h.step();
    }
    for _ in 0..40 {
        h.step();
    }
    h.event(Event::PointerButton { pos: below, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    let now = drawn_rows(&h).last().map(|r| r.0).unwrap_or(0);
    assert!(now > shown + 3, "the list scrolled: last caption shown {shown}, now {now}");
    click(&mut h, "captions.transcript.bar.theme");
    click(&mut h, "captions.transcript.bar.theme.quote-gradient");
    let themed: Vec<usize> = info_blocks(&mut h).iter().enumerate().filter(|(_, b)| b["themeFrom"] == "words").map(|(i, _)| i).collect();
    assert!(themed.first() == Some(&0) && themed.last().is_some_and(|l| *l > shown), "the selection reached past caption {shown}: {themed:?}");
}

/// "Transcribe N s more" continues the track the panel shows (the second of two
/// Long tracks), not the first of that length.
#[test]
fn transcribe_more_continues_the_track_shown() {
    let (_turn, _rec, mut h) = rec_harness();
    let item = h
        .state()
        .session
        .project
        .items
        .iter()
        .find(|(_, i)| matches!(i.kind, effectcraft_engine::project::ItemKind::Footage(_)))
        .map(|(id, _)| id.0)
        .expect("the footage");
    let words: Vec<Value> = WORDS.iter().take(4).map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    h.state_mut().session.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 2]]})).unwrap();
    h.state_mut().session.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    h.state_mut().session.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let second = h.state_mut().session.execute("captions.info", json!({})).unwrap()["tracks"][1]["name"].as_str().unwrap().to_string();
    let ctx = h.ctx.clone();
    h.state_mut().ui.dock.toggle_stacked(PanelKind::EffectsPresets);
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "captions"})).unwrap();
    h.run_steps(4);
    click(&mut h, "captions.panel.track");
    click(&mut h, "captions.panel.track.1");
    tab(&mut h, "settings");
    reach(&mut h, "captions.settings.transcribeMore");
    click(&mut h, "captions.settings.transcribeMore");
    wait_idle(&mut h);
    h.state_mut().ui.status.clear();
    h.run_steps(1);
    let toast = h.state().auto.find("toast").expect("a toast").label.clone();
    assert!(toast.contains(&format!("on \u{201c}{second}\u{201d}")), "the second track: {toast}");
}

/// A precomp with sound can't be captioned from outside: the popover says to
/// open it and caption inside (no Generate), and the Layer view's menu has the row, disabled.
#[test]
fn a_precomp_with_sound_says_to_caption_inside() {
    let (_turn, _rec, mut h) = rec_harness();
    let inner = h.state().session.active_comp_id().unwrap().0;
    let outer =
        h.state_mut().session.execute("comp.new", json!({"name": "Outer", "width": 1920, "height": 1080, "duration": 20})).unwrap()["comp"].as_u64().unwrap();
    h.state_mut().session.execute("sequence.convert", json!({"comp": outer, "on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let pre = h.state_mut().session.execute("layer.addItem", json!({"comp": outer, "item": inner, "time": 0.0})).unwrap()["layer"].as_u64().unwrap();
    h.run_steps(3);
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "captions.openPopover", json!({"comp": outer, "layers": [pre], "of": "clip"})).unwrap();
    h.run_steps(3);
    let note = label_of(&h, "captions.popover.precomp").expect("the popover says why");
    assert!(note.contains("open it and caption inside"), "{note}");
    assert!(!has(&h, "captions.popover.generate"), "nothing to generate");
    press(&mut h, egui::Key::Escape, Modifiers::NONE);
}

/// The Transcript tab's first frame, the frame after an edit and a scrolling frame
/// on a two-hour Single-word track (about 10 000 captions; the filler scan on its thread). Run by
/// hand: `cargo test -p effectcraft-ui-egui --profile gate --test ui_custom -- captions::transcript_first_frame_two_hours --ignored --nocapture`.
/// The two-hour sequence with a Single-word caption track (about 10 000 captions, from 20 000
/// words) in a 1600 × 1200 window. shared by the tests below.
fn two_hours_session() -> Session {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(TwoHours)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Long", "width": 1920, "height": 1080, "frameRate": 30, "duration": 7300})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/ui/captions-two-hours-1005.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = (0..20_000).map(|i| json!({"text": format!("word{i}"), "start": i as f64 * 0.36, "end": i as f64 * 0.36 + 0.3})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 7200]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "single"})).unwrap();
    s
}

/// Zoomed out to the whole two-hour sequence the Edit timeline draws about one caption bar
/// per pixel column, not every one of the ~10 000 (drawing them all was most of each playing UI
/// frame); only the drawn bars are registered, and zoomed in every bar in view draws.
#[test]
fn a_zoomed_out_caption_track_draws_about_one_bar_per_pixel() {
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1200.0)).build_eframe(|_| EffectcraftApp::new(two_hours_session()));
    h.run_steps(4);
    h.state_mut().dialog = None;
    h.run_steps(2);
    let captions = h.state().session.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_some()).count();
    assert!(captions > 9_000, "{captions} captions");
    let (drawn, skipped) = effectcraft_ui_egui::panels::edit_timeline::cull::last_frame();
    assert!(drawn < 2_000, "{drawn} bars drawn, {skipped} skipped, {captions} captions");
    println!("zoomed out: {drawn} bars drawn, {skipped} skipped, {captions} captions");
    assert!(drawn + skipped > captions, "every bar was considered: {drawn} + {skipped}");
    let rects = h.state().auto.query("edit.clip.").iter().filter(|e| e.id.ends_with(".video")).count();
    assert!(rects <= drawn, "only the drawn bars are registered: {rects}");
    h.state_mut().ui.timeline.pps = Some(400.0);
    h.run_steps(2);
    let (drawn, skipped) = effectcraft_ui_egui::panels::edit_timeline::cull::last_frame();
    assert!(drawn > 0 && skipped == 0, "zoomed in: {drawn} drawn, {skipped} skipped");
}

#[test]
#[ignore = "timing"]
fn transcript_first_frame_two_hours() {
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1200.0)).build_eframe(|_| EffectcraftApp::new(two_hours_session()));
    h.run_steps(4);
    h.state_mut().dialog = None;
    let ctx = h.ctx.clone();
    h.state_mut().ui.dock.toggle_stacked(PanelKind::EffectsPresets);
    let ms = |t0: std::time::Instant| t0.elapsed().as_secs_f64() * 1000.0;
    let mut base = vec![];
    for _ in 0..10 {
        let t0 = std::time::Instant::now();
        h.step();
        base.push(ms(t0));
    }
    base.sort_by(f64::total_cmp);
    // The frame after an edit with the panel closed: what the rest of the app costs.
    let layer = h.state().session.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_some()).nth(4_000).map(|l| l.id.0).unwrap();
    h.state_mut().session.execute("captions.editText", json!({"layer": layer, "text": "closed"})).unwrap();
    let t0 = std::time::Instant::now();
    h.step();
    let edited_closed = ms(t0);
    h.run_steps(2);
    // `captions.info` built cold (the panel's first frame shares the session's copy).
    let t0 = std::time::Instant::now();
    h.state_mut().session.execute("captions.info", json!({})).unwrap();
    let info = ms(t0);
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "captions"})).unwrap();
    let t0 = std::time::Instant::now();
    h.step();
    let first = ms(t0);
    h.run_steps(4);
    // An edit of one caption: the frame after it builds what the tab shows again.
    let layer = info_blocks(&mut h)[5_000]["layer"].as_u64().unwrap();
    h.state_mut().session.execute("captions.editText", json!({"layer": layer, "text": "edited"})).unwrap();
    let t0 = std::time::Instant::now();
    h.step();
    let edited = ms(t0);
    let mut frames = vec![];
    for k in 0..40 {
        h.event(Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: egui::vec2(0.0, -8.0 - k as f32),
            modifiers: Modifiers::NONE,
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
        });
        let t0 = std::time::Instant::now();
        h.step();
        frames.push(ms(t0));
    }
    frames.sort_by(f64::total_cmp);
    println!(
        "Transcript tab, two hours: captions.info cold {info:.1} ms, first frame {first:.1} ms (budget 50), the frame after an edit {edited:.1} ms (the panel closed: {edited_closed:.1} ms), scrolling frame median {:.2} ms (the panel closed: {:.2} ms)",
        frames[frames.len() / 2],
        base[base.len() / 2]
    );
}

/// A `captions.info` build that fails (a panic, through the engine's test hook)
/// shows its error in the panel instead of an empty track list; the next revision shows the
/// captions again.
#[test]
fn a_failing_caption_info_shows_its_error_in_the_panel() {
    let (mut h, _) = talk_harness(true);
    // Without the Timeline: the Edit view's caption lane also reads `captions.info`
    // and would take the one failure the hook arms (the panel then reads the value it did not get).
    h.state_mut().close_panel(effectcraft_ui_egui::dock::PanelKind::Timeline);
    h.run_steps(3);
    assert!(rows(&h) > 0);
    // fix-flaky 19 — every build fails until the test lets go (a one-shot failure could be
    // taken by another reader of `captions.info`, or lost when another revision landed).
    effectcraft_engine::commands::captions::fail_info_builds(true);
    h.state_mut().session.execute("captions.setStyle", json!({"size": 0.05})).unwrap();
    h.run_steps(3);
    let e = label_of(&h, "captions.panel.error").expect("the error line");
    assert!(e.contains("captions.info"), "{e}");
    assert_eq!(rows(&h), 0, "no captions listed");
    assert!(!has(&h, "captions.panel.generate"), "not shown as a comp without captions");
    effectcraft_engine::commands::captions::fail_info_builds(false);
    h.state_mut().session.execute("captions.setStyle", json!({"size": 0.06})).unwrap();
    h.run_steps(3);
    assert!(!has(&h, "captions.panel.error"));
    assert!(rows(&h) > 0, "the captions again");
}

/// After a jump to the end (the captions above it keep their estimated heights),
/// scrolling back up 20 rows moves the captions on screen by the scrolled amount only: one laid
/// out as it comes into view above them doesn't push them down. also when a
/// new revision that leaves the transcript as it was (an edit elsewhere, a job's result) lands in
/// the frames that scroll: under load in the gate one did now and then, and the view jumped.
#[test]
fn scrolling_up_after_a_jump_to_the_end_moves_only_by_the_scroll() {
    let mut h = long_harness();
    let last = *caption_layers(&h).last().expect("captions");
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::panels::captions::transcript::reveal(&ctx, last);
    h.run_steps(4);
    let list = rect_of(&h, "captions.transcript.list").expect("the list");
    let tops =
        |h: &Harness<'_, EffectcraftApp>| -> std::collections::BTreeMap<usize, f32> { drawn_rows(h).into_iter().map(|(i, r, _)| (i, r.top())).collect() };
    let start = tops(&h);
    let first = *start.keys().next().expect("rows");
    assert!(first > 30, "at the end: {start:?}");
    const STEP: f32 = 40.0;
    for k in 0..20 {
        let before = tops(&h);
        h.event(Event::PointerMoved(list.center()));
        h.step();
        h.input_mut().events.push(Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: egui::vec2(0.0, STEP),
            modifiers: Modifiers::NONE,
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
        });
        for _ in 0..4 {
            // Every other step a new revision (an edit elsewhere, a job's result) in each frame.
            if k % 2 == 1 {
                h.state_mut().session.bump();
            }
            h.step();
        }
        let after = tops(&h);
        for (i, y) in &after {
            if let Some(y0) = before.get(i) {
                assert!((y - y0 - STEP).abs() < 1.0, "step {k}: caption {i} moved {} for {STEP} scrolled", y - y0);
            }
        }
    }
    let now = *tops(&h).keys().next().expect("rows");
    assert!(now + 10 < first, "scrolled up past the estimated rows: first shown {first}, now {now}");
}

/// Words dragged over from one speaker's caption into another's: the bar's
/// Theme ▸ is enabled (it was off for a selection over two sources) and themes both in one undo
/// step (one `captions.applyTheme` with a span per source).
#[test]
fn a_selection_over_two_speakers_is_themed_from_the_bar_in_one_step() {
    let (mut h, _) = talk_harness(true);
    let s = &mut h.state_mut().session;
    let second = s.execute("file.import", json!({"paths": ["/ui/captions-second.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> =
        [("Hello", 0.2, 0.5), ("there", 0.55, 0.9), ("friends.", 0.95, 1.4)].iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": second, "words": words, "covered": [[0, 5]]})).unwrap();
    s.execute("clip.add", json!({"item": second, "lane": 1, "time": 11})).unwrap();
    h.run_steps(4);
    // (the import opened its dialog)
    h.state_mut().dialog = None;
    h.run_steps(4);
    let blocks = info_blocks(&mut h);
    let k = blocks.iter().position(|b| b["source"] != blocks[0]["source"]).expect("a caption of the second clip");
    assert!(k > 0, "{blocks:?}");
    let (a, b) = (centre_of(&h, &word_id(k - 1, 0)), centre_of(&h, &word_id(k, 1)));
    drag(&mut h, a, b);
    let undo = h.state().session.history.undo.len();
    click(&mut h, "captions.transcript.bar.theme");
    click(&mut h, "captions.transcript.bar.theme.quote-gradient");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    let blocks = info_blocks(&mut h);
    for i in [k - 1, k] {
        assert_eq!(blocks[i]["themeFrom"], "words", "caption {i}: {}", blocks[i]);
    }
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert!(info_blocks(&mut h).iter().all(|b| b["themeFrom"] == "track"), "one undo restores both");
}

// ---------------------------------------------------------------- Style and Settings tabs

/// Scroll the Style tab (the wheel over the Captions panel) until `id` is on screen.
fn scroll_to(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    for _ in 0..20 {
        let screen = panel_area(h); // The panel's frame, not the window
        let Some(e) = h.state().auto.find(id).cloned() else { return };
        if e.rect[1] >= screen.top() && e.rect[1] + e.rect[3] <= screen.bottom() - 4.0 {
            return;
        }
        let banner = h.state().auto.find("captions.style.target").map(|b| pos2(b.rect[0] + 20.0, b.rect[1] + 60.0)).unwrap_or(screen.center());
        h.event(Event::PointerMoved(banner));
        h.event(Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: egui::vec2(0.0, -80.0),
            modifiers: Modifiers::NONE,
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
        });
        h.run_steps(3);
    }
}

fn track_info(h: &mut Harness<'_, EffectcraftApp>) -> Value {
    h.state_mut().session.execute("captions.info", json!({})).unwrap()["tracks"][0].clone()
}

/// The banner says what an edit applies to: the whole track, the selected
/// captions (selected anywhere: here by `layer.select`, as the timeline does), the words selected
/// in the Transcript.
#[test]
fn the_style_banner_says_what_an_edit_applies_to() {
    let (mut h, _) = talk_harness(true);
    tab(&mut h, "style");
    assert_eq!(text_of(&h, "captions.style.target"), "Applying to: whole track");
    let layers = caption_layers(&h);
    h.state_mut().session.execute("layer.select", json!({"layers": &layers[..2]})).unwrap();
    h.run_steps(3);
    assert_eq!(text_of(&h, "captions.style.target"), "Applying to: 2 captions");
    // "Whole track" next to a caption selection deselects it.
    click(&mut h, "captions.style.wholeTrack");
    h.run_steps(3);
    assert_eq!(text_of(&h, "captions.style.target"), "Applying to: whole track");
    assert!(!h.state().auto.find("captions.style.wholeTrack").is_some(), "no link when the whole track is the target");
    h.state_mut().session.execute("layer.select", json!({"layers": &layers[..2]})).unwrap();
    h.run_steps(3);
    // Words selected in the Transcript come first.
    tab(&mut h, "transcript");
    let (a, b) = (centre_of(&h, &word_id(1, 0)), centre_of(&h, &word_id(1, 2)));
    drag(&mut h, a, b);
    tab(&mut h, "style");
    assert_eq!(text_of(&h, "captions.style.target"), "Applying to: 3 words");
}

/// A word selection is by place in the track shown, so it is
/// dropped when the panel shows another track (the Style tab would have edited that track's
/// words in the same places).
#[test]
fn a_word_selection_does_not_follow_to_another_track() {
    let (mut h, _) = talk_harness(true);
    let (a, b) = (centre_of(&h, &word_id(1, 0)), centre_of(&h, &word_id(1, 2)));
    drag(&mut h, a, b);
    click(&mut h, "captions.panel.newTrack");
    tab(&mut h, "style");
    assert_eq!(text_of(&h, "captions.style.target"), "Applying to: whole track");
    tab(&mut h, "transcript");
    let (a, b) = (centre_of(&h, &word_id(1, 0)), centre_of(&h, &word_id(1, 1)));
    drag(&mut h, a, b);
    click(&mut h, "captions.panel.track");
    click(&mut h, "captions.panel.track.0");
    tab(&mut h, "style");
    assert_eq!(text_of(&h, "captions.style.target"), "Applying to: whole track");
}

/// A gallery tile applies its theme to the target: with nothing selected the
/// track's theme, in one undo step; with words selected, only them.
#[test]
fn a_gallery_tile_applies_its_theme_to_the_target() {
    let (mut h, _) = talk_harness(true);
    tab(&mut h, "style");
    assert!(has(&h, "looks.tile.classic"), "the gallery shows the themes");
    let undo = h.state().session.history.undo.len();
    click(&mut h, "looks.tile.classic");
    assert_eq!(track_info(&mut h)["theme"], "classic");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(2);
    assert_eq!(track_info(&mut h)["theme"], "track");
    // Words: only they get it (a word mark), the track keeps its own.
    tab(&mut h, "transcript");
    let (a, b) = (centre_of(&h, &word_id(1, 0)), centre_of(&h, &word_id(1, 2)));
    drag(&mut h, a, b);
    tab(&mut h, "style");
    click(&mut h, "looks.tile.classic");
    let t = track_info(&mut h);
    assert_eq!(t["theme"], "track");
    let marks = t["marks"].as_array().cloned().unwrap_or_default();
    assert_eq!(marks.len(), 1, "{marks:?}");
    let blocks = t["blocks"].as_array().cloned().unwrap_or_default();
    assert!(blocks.iter().any(|b| b["theme"] == "classic" && b["themeFrom"] == "words"), "{blocks:?}");
    assert!(blocks.iter().any(|b| b["theme"] == "track"), "the other captions keep the track's");
}

/// A size drag in the Text section is one undo step and re-renders the
/// captions; with words selected it forks a copy for them only.
#[test]
fn a_size_drag_is_one_undo_step() {
    let (mut h, _) = talk_harness(true);
    tab(&mut h, "style");
    let size = |h: &mut Harness<'_, EffectcraftApp>| track_info(h)["themes"]["track"]["text"]["size"].as_f64().unwrap_or(0.0);
    let doc_size = |h: &Harness<'_, EffectcraftApp>| {
        let comp = h.state().session.active_comp().unwrap();
        let l = comp.layers.iter().find(|l| l.caption.is_some()).unwrap();
        match &l.props.prop("text/sourceText").unwrap().value {
            effectcraft_engine::keyframe::Value::Text(d) => d.size,
            _ => 0.0,
        }
    };
    click(&mut h, "captions.style.text");
    let (before, before_doc) = (size(&mut h), doc_size(&h));
    let undo = h.state().session.history.undo.len();
    let at = centre_of(&h, "captions.style.text.size");
    drag(&mut h, at, at + egui::vec2(60.0, 0.0));
    let after = size(&mut h);
    assert!(after > before, "{before} → {after}");
    assert!(doc_size(&h) > before_doc, "the captions re-render at the new size");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "the drag is one undo step");
    assert!(h.state().session.history.merge_key.is_none(), "the next drag is a step of its own");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(size(&mut h), before);
}

/// A size typed into the field ends its undo step, so a second typed size is a
/// step of its own (it used to fold into the first, and undo took both back).
#[test]
fn a_typed_size_is_an_undo_step_of_its_own() {
    let (mut h, _) = talk_harness(true);
    tab(&mut h, "style");
    click(&mut h, "captions.style.text");
    let size = |h: &mut Harness<'_, EffectcraftApp>| track_info(h)["themes"]["track"]["text"]["size"].as_f64().unwrap_or(0.0);
    let undo = h.state().session.history.undo.len();
    for (n, px) in [(1, "60"), (2, "70")] {
        click(&mut h, "captions.style.text.size");
        key(&mut h, egui::Key::A, Modifiers::COMMAND);
        type_text(&mut h, px);
        key(&mut h, egui::Key::Enter, Modifiers::NONE);
        assert!(h.state().session.history.merge_key.is_none(), "the typed value ended its step");
        assert_eq!(h.state().session.history.undo.len(), undo + n, "{px}: a step of its own");
    }
    let h_px = f64::from(h.state().session.active_comp().map_or(1080, |c| c.height));
    assert!((size(&mut h) * h_px - 70.0).abs() < 0.01, "{}", size(&mut h) * h_px);
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(2);
    assert!((size(&mut h) * h_px - 60.0).abs() < 0.01, "undo takes back only the second: {}", size(&mut h) * h_px);
}

/// "Make this the track style" gives the whole track the theme
/// the selected words have; it isn't offered while they have the track's own.
#[test]
fn make_this_the_track_style_gives_the_track_the_selections_theme() {
    let (mut h, _) = talk_harness(true);
    let (a, b) = (centre_of(&h, &word_id(1, 0)), centre_of(&h, &word_id(1, 2)));
    drag(&mut h, a, b);
    tab(&mut h, "style");
    assert!(!has(&h, "captions.style.makeTrack"), "the words have the track's theme");
    click(&mut h, "looks.tile.classic");
    assert_eq!(track_info(&mut h)["theme"], "track");
    h.run_steps(2);
    let undo = h.state().session.history.undo.len();
    click(&mut h, "captions.style.makeTrack");
    assert_eq!(track_info(&mut h)["theme"], "classic", "the track has the words' theme");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
}

/// The Animation section's Page in list offers the page kinds; a section stays
/// open while the panel shows another tab.
#[test]
fn the_page_in_list_offers_the_kinds_and_a_section_stays_open() {
    let (mut h, _) = talk_harness(true);
    tab(&mut h, "style");
    assert!(!has(&h, "captions.style.animation.pageIn"), "the section starts closed");
    scroll_to(&mut h, "captions.style.animation");
    click(&mut h, "captions.style.animation");
    scroll_to(&mut h, "captions.style.animation.pageIn");
    click(&mut h, "captions.style.animation.pageIn");
    for k in ["cut", "fade", "pop", "scaleIn", "slideUp", "blurIn", "dropIn", "bounce", "wipe", "trackingIn", "typewriter", "build"] {
        assert!(has(&h, &format!("captions.style.animation.pageIn.{k}")), "{k}");
    }
    click(&mut h, "captions.style.animation.pageIn.pop");
    assert_eq!(track_info(&mut h)["themes"]["track"]["animation"]["pageIn"]["kind"], "pop");
    tab(&mut h, "transcript");
    tab(&mut h, "style");
    scroll_to(&mut h, "captions.style.animation.pageIn");
    assert!(has(&h, "captions.style.animation.pageIn"), "the section is still open");
}

/// Typing "inter" in the font list keeps the families with "inter" in their name;
/// picking Inter (bundled, always there) sets the theme's font.
#[test]
fn the_font_picker_filters_and_picks() {
    let (mut h, _) = talk_harness(true);
    h.state_mut().session.execute("captions.setTheme", json!({"text": {"font": "Not A Real Font"}})).unwrap();
    h.run_steps(2);
    tab(&mut h, "style");
    click(&mut h, "captions.style.text");
    click(&mut h, "captions.font");
    assert!(has(&h, "captions.font.search"), "the list is open");
    click(&mut h, "captions.font.search");
    type_text(&mut h, "inter");
    h.run_steps(2);
    let shown: Vec<String> = h.state().auto.query("captions.font.").iter().map(|e| e.id.clone()).filter(|id| id != "captions.font.search").collect();
    assert!(!shown.is_empty() && shown.iter().all(|id| id.to_lowercase().contains("inter")), "{shown:?}");
    click(&mut h, "captions.font.Inter");
    assert_eq!(track_info(&mut h)["themes"]["track"]["text"]["font"], "Inter");
    assert!(!has(&h, "captions.font.search"), "a pick closes the list");
}

/// Save as Theme… adds a user theme the gallery shows; Update from library undoes
/// the edits made since (clears `modified`).
#[test]
fn save_as_theme_and_update_from_library() {
    let cfg: Arc<dyn effectcraft_engine::config::ConfigStore> = Arc::new(effectcraft_engine::config::MemoryConfig::default());
    let (mut h, _) = talk_harness_in(true, Some(cfg));
    tab(&mut h, "style");
    click(&mut h, "captions.style.save");
    click(&mut h, "captions.style.save.name");
    key(&mut h, egui::Key::A, Modifiers::COMMAND);
    type_text(&mut h, "My Look");
    click(&mut h, "captions.style.save.ok");
    let looks = h.state_mut().session.execute("looks.list", json!({"kind": "captionTheme"})).unwrap();
    let mine = looks["looks"].as_array().unwrap().iter().find(|l| l["name"] == "My Look").cloned().expect("the user theme");
    let id = mine["id"].as_str().unwrap().to_string();
    h.run_steps(4);
    click(&mut h, "captions.style.more");
    assert!(has(&h, &format!("looks.more.{id}")), "the gallery shows it");
    key(&mut h, egui::Key::Escape, Modifiers::NONE);
    assert_eq!(track_info(&mut h)["themes"]["track"]["libraryId"], json!(id));
    // An edit makes it modified; Update from library takes the library's again.
    h.state_mut().session.execute("captions.setTheme", json!({"stroke": {"width": 0.02}})).unwrap();
    h.run_steps(3);
    assert_eq!(track_info(&mut h)["themes"]["track"]["modified"], true);
    click(&mut h, "captions.style.update");
    assert_eq!(track_info(&mut h)["themes"]["track"]["modified"].as_bool(), None, "not modified (left out of the JSON)");
}

/// The Names and terms field saves through `captions.vocabulary` when it loses the
/// keyboard; a Characters per line drag is one `captions.setRules` step.
#[test]
fn the_settings_tab_saves_names_and_rules() {
    let (mut h, _) = talk_harness(true);
    tab(&mut h, "settings");
    click(&mut h, "captions.settings.vocabulary");
    type_text(&mut h, "Kaito, Mirei");
    click(&mut h, "captions.settings.length.long");
    let info = h.state_mut().session.execute("captions.info", json!({})).unwrap();
    assert_eq!(info["vocabulary"], json!(["Kaito", "Mirei"]));
    let undo = h.state().session.history.undo.len();
    let at = centre_of(&h, "captions.settings.maxChars");
    drag(&mut h, at, at - egui::vec2(120.0, 0.0));
    let max = track_info(&mut h)["rules"]["maxChars"].as_u64().unwrap_or(0);
    assert!(max < 42, "{max}");
    assert_eq!(h.state().session.history.undo.len(), undo + 1);
}

/// The Auto Captions popover shows the theme strip (the most used themes, More…);
/// the theme picked is the captioned track's.
#[test]
fn the_popover_shows_the_theme_strip_and_generate_uses_it() {
    let (_turn, _rec, mut h) = rec_harness();
    click(&mut h, "edit.toolbar.captions");
    assert!(has(&h, "captions.popover.theme.more"));
    let tiles = h.state().auto.query("captions.popover.theme.").iter().filter(|e| e.id != "captions.popover.theme.more").count();
    assert!((1..=6).contains(&tiles), "at most six themes: {tiles}");
    click(&mut h, "captions.popover.theme.classic");
    click(&mut h, "captions.popover.generate");
    wait_idle(&mut h);
    let t = track_info(&mut h);
    assert_eq!(t["theme"], "classic", "{}", t["theme"]);
}

// ---------------------------------------------------------------- the Edit view's caption lane

/// The caption lane's header menu has Generate for New Clips: it recognises the clips
/// that have no transcript yet and captions them on that lane's track, which keeps its length; a
/// second go finds nothing new to recognise.
#[test]
fn the_caption_lanes_menu_generates_for_clips_without_a_transcript() {
    let (_turn, rec, mut h) = rec_harness();
    h.state_mut().session.execute("captions.addTrack", json!({"mode": "short"})).unwrap();
    h.run_steps(3);
    let lane = h.state().session.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.iter().position(|t| t.captions.is_some()).expect("a caption lane");
    let hdr = h.state().auto.find(&format!("edit.track.v.{lane}")).expect("the lane's header").rect;
    let at = pos2(hdr[0] + 60.0, hdr[1] + hdr[3] / 2.0);
    right_click(&mut h, at);
    menu_pick(&mut h, "Generate for New Clips");
    wait_idle(&mut h);
    let asked = seen(&rec).len();
    assert!(asked >= 1, "the clip without a transcript was recognised (in pieces)");
    assert!(caption_count(&h) > 0, "and captioned");
    let info = h.state_mut().session.execute("captions.info", json!({})).unwrap();
    assert_eq!((info["tracks"].as_array().map(Vec::len), info["tracks"][0]["mode"].as_str()), (Some(1), Some("short")), "on the lane's track, with its length");
    right_click(&mut h, at);
    menu_pick(&mut h, "Generate for New Clips");
    wait_idle(&mut h);
    assert_eq!(seen(&rec).len(), asked, "nothing new to recognise the second time");
}

/// `captions.exportDialog {track}` exports that track, not the one the panel shows.
#[test]
fn the_export_dialog_takes_the_lanes_own_track() {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Talk", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/ui/captions-lane-export.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = WORDS.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 12]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let dir = std::env::temp_dir().join(format!("ec-ui-captions-lane-export-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let srt = dir.join("in.srt").to_string_lossy().to_string();
    std::fs::write(&srt, "1\n00:00:01,000 --> 00:00:02,000\nHello there.\n").unwrap();
    s.execute("captions.import", json!({"path": srt})).unwrap();
    let second = s.execute("captions.info", json!({})).unwrap()["tracks"][1]["id"].as_u64().unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1200.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    let ctx = h.ctx.clone();
    h.state_mut().ui.dock.toggle_stacked(PanelKind::EffectsPresets);
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "captions"})).unwrap();
    h.run_steps(4);
    let out = dir.join("out.srt").to_string_lossy().to_string();
    let pick = out.clone();
    h.state_mut().hooks.pick_save_file = Some(Box::new(move |_: &str, _: &str| Some(pick.clone())));
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "captions.exportDialog", json!({"track": second})).unwrap();
    h.run_steps(3);
    let text = std::fs::read_to_string(&out).unwrap();
    assert!(text.contains("Hello there") && !text.contains("Welcome"), "the second track, not the panel's first: {text}");
    let _ = std::fs::remove_dir_all(dir);
}

/// A classic composition captioned word by word (`n` words: about `n` Single-word captions) with
/// the Captions panel open.
fn words_harness(n: usize) -> Harness<'static, EffectcraftApp> {
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let item = s.execute("file.import", json!({"paths": ["/ui/captions-words.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let step = 9.5 / n as f64;
    let words: Vec<Value> =
        (0..n).map(|i| json!({"text": format!("w{i}"), "start": 0.1 + i as f64 * step, "end": 0.1 + i as f64 * step + step * 0.8})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 10]]})).unwrap();
    s.execute("layer.addItem", json!({"item": item})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "single"})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1200.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    let ctx = h.ctx.clone();
    h.state_mut().ui.dock.toggle_stacked(PanelKind::EffectsPresets);
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "captions"})).unwrap();
    h.run_steps(4);
    h
}

fn track_ids(h: &Harness<'_, EffectcraftApp>) -> Vec<u64> {
    h.state().session.active_comp().and_then(|c| c.captions.as_ref()).map(|c| c.tracks.iter().map(|t| t.id).collect()).unwrap_or_default()
}

/// Where layer `id`'s Position is on screen.
fn on_screen(h: &Harness<'_, EffectcraftApp>, id: u64) -> egui::Pos2 {
    let p = position(h, id);
    effectcraft_ui_egui::panels::viewer::comp_to_screen(&h.ctx, [p[0] as f32, p[1] as f32]).expect("the viewer")
}

fn position(h: &Harness<'_, EffectcraftApp>, id: u64) -> [f64; 3] {
    let l = h.state().session.active_comp().unwrap().layer(effectcraft_engine::project::LayerId(id)).unwrap().clone();
    match l.props.prop("transform/position").map(|p| p.value.clone()) {
        Some(effectcraft_engine::keyframe::Value::Vec3(v)) => v,
        Some(effectcraft_engine::keyframe::Value::Vec2([x, y])) => [x, y, 0.0],
        v => panic!("no position: {v:?}"),
    }
}

fn overridden(h: &Harness<'_, EffectcraftApp>, id: u64) -> bool {
    let c = h.state().session.active_comp().unwrap();
    c.layer(effectcraft_engine::project::LayerId(id))
        .and_then(|l| l.caption.as_ref())
        .is_some_and(|m| m.overrides.contains(&effectcraft_engine::project::captions::Field::Position))
}

fn placement_of(h: &Harness<'_, EffectcraftApp>) -> effectcraft_engine::project::captions::Placement {
    h.state().session.active_comp().unwrap().captions.as_ref().unwrap().tracks[0].placement
}

/// A drag with `modifiers` held.
fn drag_with(h: &mut Harness<'_, EffectcraftApp>, from: egui::Pos2, to: egui::Pos2, modifiers: Modifiers) {
    h.event(Event::ModifiersChanged(modifiers));
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers });
    h.step();
    for k in 1..=6 {
        h.event(Event::PointerMoved(from + (to - from) * (k as f32 / 6.0)));
        h.step();
    }
    h.event(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers });
    h.step();
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(3);
}

/// A classic comp with the playhead on its first caption and the viewer drawn.
fn viewer_harness() -> (Harness<'static, EffectcraftApp>, Vec<u64>) {
    let (mut h, _) = talk_harness(false);
    h.state_mut().session.execute("time.set", json!({"time": 1.0})).unwrap();
    h.run_steps(4);
    let caps = caption_layers(&h);
    (h, caps)
}

/// Dragging a caption up moves the whole track (its placement; no caption gets a
/// Position of its own) in one undo step; Alt-drag moves only that caption.
#[test]
fn dragging_a_caption_moves_its_track_and_alt_drag_only_it() {
    let (mut h, caps) = viewer_harness();
    let before = placement_of(&h);
    let others: Vec<[f64; 3]> = caps.iter().map(|id| position(&h, *id)).collect();
    let from = on_screen(&h, caps[0]);
    // (the press selects the caption: select it first, so the drag is the only step)
    h.state_mut().session.execute("layer.select", json!({"layers": [caps[0]]})).unwrap();
    h.run_steps(2);
    let undo = h.state().session.history.undo.len();
    drag_with(&mut h, from, from - egui::vec2(0.0, 120.0), Modifiers::NONE);
    let after = placement_of(&h);
    assert_ne!(after.anchor, before.anchor, "the track's placement moved");
    assert!(matches!(after.anchor, effectcraft_engine::project::captions::Anchor::Custom(_)));
    assert!(caps.iter().all(|id| !overridden(&h, *id)), "no caption has a Position of its own");
    assert!(caps.iter().zip(&others).all(|(id, p)| position(&h, *id)[1] < p[1] - 10.0), "every caption went up");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(3);
    assert_eq!(placement_of(&h).anchor, before.anchor, "one undo puts the track back");
    h.state_mut().session.execute("edit.redo", json!({})).unwrap();
    h.run_steps(3);

    // Alt-drag: only this caption.
    let placed = placement_of(&h);
    let others: Vec<[f64; 3]> = caps.iter().map(|id| position(&h, *id)).collect();
    let undo = h.state().session.history.undo.len();
    let from = on_screen(&h, caps[0]);
    drag_with(&mut h, from, from + egui::vec2(80.0, -60.0), Modifiers::ALT);
    assert_eq!(placement_of(&h), placed, "the track stays");
    assert!(overridden(&h, caps[0]), "the caption keeps its own Position");
    assert!(caps[1..].iter().all(|id| !overridden(&h, *id)));
    assert!(position(&h, caps[0])[0] > others[0][0] + 10.0);
    assert!(caps[1..].iter().zip(&others[1..]).all(|(id, p)| position(&h, *id) == *p), "the others stay");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    assert!(!h.state().session.state.captions_this, "the edit scope is back to All");
    // A hidden track's captions aren't dragged (upstream: a Video-off layer has no handles).
    h.state_mut().session.execute("captions.setVisible", json!({"visible": false})).unwrap();
    h.run_steps(3);
    let placed = placement_of(&h);
    let (from, was) = (on_screen(&h, caps[0]), position(&h, caps[0]));
    drag_with(&mut h, from, from - egui::vec2(0.0, 100.0), Modifiers::NONE);
    assert_eq!(placement_of(&h), placed, "a hidden track stays");
    assert_eq!(position(&h, caps[0]), was);
}

/// Two clicks in one frame at `at`.
fn double_click_at(h: &mut Harness<'_, EffectcraftApp>, at: egui::Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false, true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    }
    h.run_steps(3);
}

/// Double-click a caption, type, Enter: the caption (and the transcript) has the
/// new text in one undo step; Esc changes nothing; a plain text layer still edits upstream's way.
#[test]
fn double_clicking_a_caption_edits_its_text_in_place() {
    let (mut h, caps) = viewer_harness();
    let old = info_blocks(&mut h)[0]["text"].as_str().unwrap_or("").to_string();
    let at = on_screen(&h, caps[0]);
    double_click_at(&mut h, at);
    assert!(has(&h, "viewer.caption.edit"), "the inline field");
    assert!(h.state().session.state.text_edit.is_none(), "not upstream's text edit");
    let undo = h.state().session.history.undo.len();
    type_text(&mut h, "Hello there friend");
    key(&mut h, egui::Key::Enter, Modifiers::NONE);
    h.run_steps(2);
    assert!(!has(&h, "viewer.caption.edit"), "closed");
    assert_eq!(info_blocks(&mut h)[0]["text"].as_str(), Some("Hello there friend"));
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(3);
    assert_eq!(info_blocks(&mut h)[0]["text"].as_str(), Some(old.as_str()));
    // Esc: nothing changes.
    let at = on_screen(&h, caps[0]);
    double_click_at(&mut h, at);
    assert!(has(&h, "viewer.caption.edit"));
    let undo = h.state().session.history.undo.len();
    type_text(&mut h, "Never mind");
    key(&mut h, egui::Key::Escape, Modifiers::NONE);
    h.run_steps(2);
    assert!(!has(&h, "viewer.caption.edit"));
    assert_eq!(info_blocks(&mut h)[0]["text"].as_str(), Some(old.as_str()));
    assert_eq!(h.state().session.history.undo.len(), undo);
    // Ctrl+Enter splits at the caret ("Welcome u|m": before "um").
    let n = caption_count(&h);
    let at = on_screen(&h, caps[0]);
    double_click_at(&mut h, at);
    key(&mut h, egui::Key::Home, Modifiers::NONE);
    for _ in 0..9 {
        key(&mut h, egui::Key::ArrowRight, Modifiers::NONE);
    }
    h.event(Event::ModifiersChanged(Modifiers::COMMAND));
    key(&mut h, egui::Key::Enter, Modifiers::COMMAND);
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(2);
    assert_eq!(caption_count(&h), n + 1, "split");
    assert_eq!(info_blocks(&mut h)[0]["text"].as_str(), Some("Welcome"));
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(3);
    // A text layer of its own (high up, away from the captions): upstream's text edit.
    let text = h.state_mut().session.execute("layer.newText", json!({"text": "Title", "position": [960, 200], "size": 90})).unwrap()["layer"].as_u64().unwrap();
    h.run_steps(3);
    let at = on_screen(&h, text);
    double_click_at(&mut h, at);
    assert!(h.state().session.state.text_edit.is_some(), "upstream's text edit");
    assert!(!has(&h, "viewer.caption.edit"));
    h.state_mut().session.execute("text.endEdit", json!({})).unwrap();
    // A precomp still opens on a double-click.
    let main = h.state().session.active_comp_id().unwrap().0;
    let inner =
        h.state_mut().session.execute("comp.new", json!({"name": "Inner", "width": 400, "height": 300, "frameRate": 30, "duration": 30})).unwrap()["comp"]
            .as_u64()
            .unwrap();
    h.state_mut().session.execute("comp.open", json!({"comp": main})).unwrap();
    let pre = h.state_mut().session.execute("layer.addItem", json!({"item": inner})).unwrap()["layer"].as_u64().unwrap();
    h.run_steps(3);
    let at = on_screen(&h, pre);
    double_click_at(&mut h, at);
    assert_eq!(h.state().session.active_comp_id().map(|c| c.0), Some(inner), "the precomp opened");
}

/// The selected caption's track shows a width handle on either side of its line
/// box and its safe zone; dragging the right one in narrows the lines in one undo step; with nothing
/// selected neither shows.
#[test]
fn the_width_handle_narrows_the_lines_and_the_safe_zone_shows_while_selected() {
    let (mut h, caps) = viewer_harness();
    let track = track_ids(&h)[0];
    h.state_mut().session.execute("captions.setPlacement", json!({"safeZone": "tiktok"})).unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": [caps[1]]})).unwrap();
    h.state_mut().session.execute("time.set", json!({"time": 5.0})).unwrap();
    h.run_steps(4);
    let right = format!("viewer.captionHandle.{track}.width.right");
    assert!(has(&h, &right) && has(&h, &format!("viewer.captionHandle.{track}.width.left")), "the width handle");
    assert_eq!(label_of(&h, "viewer.caption.safeZone").as_deref(), Some("tiktok"), "the safe zone");
    let width_of = |h: &Harness<'_, EffectcraftApp>| {
        let l = h.state().session.active_comp().unwrap().layer(effectcraft_engine::project::LayerId(caps[1])).unwrap().clone();
        effectcraft_engine::captions::sync::layer_text(&l)
    };
    let (before, text_before) = (placement_of(&h).max_width, width_of(&h));
    let undo = h.state().session.history.undo.len();
    let from = centre(&h, &right);
    let left = centre(&h, &format!("viewer.captionHandle.{track}.width.left"));
    drag_with(&mut h, from, from + (left - from) * 0.4, Modifiers::NONE);
    let after = placement_of(&h).max_width;
    assert!(after < before * 0.8, "{before} → {after}");
    let text_after = width_of(&h);
    assert!(text_after.len() < text_before.len(), "re-segmented by width: {text_before:?} → {text_after:?}");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    // Nothing selected: no handle, no safe zone.
    h.state_mut().session.execute("edit.deselectAll", json!({})).unwrap();
    h.run_steps(4);
    assert!(!has(&h, &right) && !has(&h, "viewer.caption.safeZone"));
}

/// The eye hides the track; captions made later (a resegment) are hidden too and
/// the eye still reads hidden; undo hides them again after showing.
#[test]
fn hidden_captions_stay_hidden_after_a_resegment() {
    let (mut h, _) = talk_harness(false);
    click(&mut h, "captions.panel.show");
    let shown = |h: &Harness<'_, EffectcraftApp>| {
        h.state().session.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_some()).map(|l| l.switches.video).collect::<Vec<_>>()
    };
    assert!(shown(&h).iter().all(|v| !v));
    let n = caption_count(&h);
    h.state_mut().session.execute("captions.resegment", json!({"mode": "single"})).unwrap();
    h.run_steps(3);
    assert!(caption_count(&h) > n);
    assert!(shown(&h).iter().all(|v| !v), "the new captions are hidden");
    // The eye reads hidden: a click shows them all.
    click(&mut h, "captions.panel.show");
    assert!(shown(&h).iter().all(|v| *v));
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(2);
    assert!(shown(&h).iter().all(|v| !v), "one undo hides them again");
}

// ---------------------------------------------------------------- speakers

/// The three captions of [`TALK`] with speakers 1, 2, 1, as `captions.setSpeaker` gives them.
fn with_speakers(h: &mut Harness<'_, EffectcraftApp>) {
    let blocks = info_blocks(h);
    for (k, b) in blocks.iter().enumerate() {
        let (first, last) = (b["words"].as_array().and_then(|w| w.first()).cloned().unwrap(), b["words"].as_array().and_then(|w| w.last()).cloned().unwrap());
        let words = json!({"source": b["source"], "from": first["media"][0], "to": last["media"][0]});
        h.state_mut().session.execute("captions.setSpeaker", json!({"words": words, "speaker": if k == 1 { 2 } else { 1 }})).unwrap();
    }
    h.run_steps(4);
}

fn speaker_of_block(h: &mut Harness<'_, EffectcraftApp>, block: usize) -> Option<u64> {
    info_blocks(h)[block]["words"][0]["speaker"].as_u64()
}

#[test]
fn the_transcript_names_the_speaker_of_each_caption_and_moves_a_caption_to_another() {
    let (mut h, _) = talk_harness(true);
    assert!(!has(&h, "captions.transcript.speaker.0"), "no speakers, no labels");
    with_speakers(&mut h);
    assert_eq!(label_of(&h, "captions.transcript.speaker.0").as_deref(), Some("Speaker 1"));
    assert_eq!(label_of(&h, "captions.transcript.speaker.1").as_deref(), Some("Speaker 2"));
    // The label opens the caption's menu: move it to the other speaker, one undo step.
    click(&mut h, "captions.transcript.speaker.0");
    assert!(has(&h, "captions.transcript.speaker.0.1") && has(&h, "captions.transcript.speaker.0.2") && has(&h, "captions.transcript.speaker.0.new"));
    let undo = h.state().session.history.undo.len();
    click(&mut h, "captions.transcript.speaker.0.2");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    assert_eq!(speaker_of_block(&mut h, 0), Some(2));
    assert_eq!(label_of(&h, "captions.transcript.speaker.0").as_deref(), Some("Speaker 2"));
    // A new speaker for the third caption: the track gets a third.
    click(&mut h, "captions.transcript.speaker.2");
    click(&mut h, "captions.transcript.speaker.2.new");
    assert_eq!(speaker_of_block(&mut h, 2), Some(3));
    let info = h.state_mut().session.execute("captions.info", json!({})).unwrap();
    assert_eq!(info["tracks"][0]["speakers"].as_array().map(Vec::len), Some(3));
}

/// The talk with a fourth caption "They paid $5." (Digits), as a harness.
fn talk_with_a_joined_number() -> Harness<'static, EffectcraftApp> {
    let (mut h, _) = talk_harness(true);
    let item = h
        .state()
        .session
        .project
        .items
        .iter()
        .find(|(_, i)| matches!(i.kind, effectcraft_engine::project::ItemKind::Footage(_)))
        .map(|(id, _)| id.0)
        .expect("the footage");
    let words: Vec<Value> = TALK
        .iter()
        .take(12)
        .map(|(w, a, b, c)| json!({"text": w, "start": a, "end": b, "conf": c}))
        .chain(
            [("They", 8.6, 8.8), ("paid", 8.85, 9.1), ("five", 9.15, 9.4), ("dollars.", 9.45, 9.8)]
                .iter()
                .map(|(w, a, b)| json!({"text": w, "start": a, "end": b})),
        )
        .collect();
    h.state_mut().session.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 10]]})).unwrap();
    h.state_mut().session.execute("captions.setFormat", json!({"numbers": "digits"})).unwrap();
    h.run_steps(4);
    assert_eq!(info_blocks(&mut h)[2]["text"].as_str().map(|t| t.split_whitespace().collect::<Vec<_>>().join(" ")).as_deref(), Some("They paid $5."));
    h
}

/// The label menu moves all of a caption's words, also the rest of a joined item
/// at its end ("five dollars." shown as "$5.": the move ended at "five", so "dollars." kept its
/// speaker).
#[test]
fn the_label_menu_moves_every_word_of_a_caption_ending_in_a_joined_number() {
    let mut h = talk_with_a_joined_number();
    with_speakers(&mut h);
    click(&mut h, "captions.transcript.speaker.2");
    click(&mut h, "captions.transcript.speaker.2.2");
    // Every word of the caption is speaker 2 now: the joined number's words shown one by one again.
    h.state_mut().session.execute("captions.setFormat", json!({"numbers": "asSpoken"})).unwrap();
    let b = &info_blocks(&mut h)[2];
    let got: Vec<(String, Option<u64>)> =
        b["words"].as_array().unwrap().iter().map(|w| (w["text"].as_str().unwrap_or("").to_string(), w["speaker"].as_u64())).collect();
    assert_eq!(got.iter().map(|g| g.1).collect::<Vec<_>>(), vec![Some(2); 4], "{got:?}");
}

/// The selection bar's Speaker menu on "paid $5." gives all four transcript words
/// of the caption "They paid five dollars." the speaker, the joined number's last word too (the
/// span ended at "five").
#[test]
fn the_selection_bar_reaches_the_last_word_of_a_selected_joined_number() {
    let mut h = talk_with_a_joined_number();
    with_speakers(&mut h);
    let (a, b) = (centre_of(&h, &word_id(2, 1)), centre_of(&h, &word_id(2, 2)));
    drag(&mut h, a, b);
    click(&mut h, "captions.transcript.bar.speaker");
    click(&mut h, "captions.transcript.bar.speaker.2");
    // The joined number's words shown one by one again: "They" stays 1, the three others are 2.
    h.state_mut().session.execute("captions.setFormat", json!({"numbers": "asSpoken"})).unwrap();
    let got: Vec<(String, Option<u64>)> = info_blocks(&mut h)
        .iter()
        .flat_map(|b| b["words"].as_array().cloned().unwrap_or_default())
        .map(|w| (w["text"].as_str().unwrap_or("").to_string(), w["speaker"].as_u64()))
        .filter(|w| ["They", "paid", "five", "dollars."].contains(&w.0.as_str()))
        .collect();
    assert_eq!(got.iter().map(|g| g.1).collect::<Vec<_>>(), [Some(1), Some(2), Some(2), Some(2)], "{got:?}");
}

/// A caption without a layer (deleted, shown with Show hidden) moves by its
/// words: the label menu's span reaches the joined number's last word too (`mediaLast`).
#[test]
fn the_label_menu_of_a_hidden_caption_moves_every_word_of_its_joined_number() {
    let mut h = talk_with_a_joined_number();
    with_speakers(&mut h);
    let gone = caption_layers(&h)[2];
    h.state_mut().session.execute("edit.clear", json!({"layers": [gone]})).unwrap();
    h.run_steps(4);
    let b = &info_blocks(&mut h)[2];
    assert!(b["layer"].is_null() && b["hidden"] == true, "{b}");
    menu_pick(&mut h, "Show hidden");
    h.run_steps(4);
    click(&mut h, "captions.transcript.speaker.2");
    click(&mut h, "captions.transcript.speaker.2.2");
    h.state_mut().session.execute("captions.setFormat", json!({"numbers": "asSpoken"})).unwrap();
    let b = &info_blocks(&mut h)[2];
    let got: Vec<(String, Option<u64>)> =
        b["words"].as_array().unwrap().iter().map(|w| (w["text"].as_str().unwrap_or("").to_string(), w["speaker"].as_u64())).collect();
    assert_eq!(got.iter().map(|g| g.1).collect::<Vec<_>>(), vec![Some(2); 4], "{got:?}");
}

#[test]
fn the_label_menu_renames_a_speaker() {
    let (mut h, _) = talk_harness(true);
    with_speakers(&mut h);
    click(&mut h, "captions.transcript.speaker.0");
    assert!(has(&h, "captions.transcript.speaker.rename"));
    key(&mut h, egui::Key::A, Modifiers::COMMAND);
    type_text(&mut h, "Ana");
    key(&mut h, egui::Key::Enter, Modifiers::NONE);
    h.run_steps(3);
    let info = h.state_mut().session.execute("captions.info", json!({})).unwrap();

    assert_eq!(info["tracks"][0]["speakers"][0]["name"], json!("Ana"));
    assert_eq!(label_of(&h, "captions.transcript.speaker.0").as_deref(), Some("Ana"));
    assert_eq!(label_of(&h, "captions.transcript.speaker.2").as_deref(), Some("Ana"), "the same speaker in the third caption");
}

#[test]
fn the_selection_bar_gives_the_selected_words_a_speaker() {
    let (mut h, _) = talk_harness(true);
    with_speakers(&mut h);
    let (a, b) = (centre_of(&h, &word_id(1, 0)), centre_of(&h, &word_id(1, 1)));
    drag(&mut h, a, b);
    assert!(has(&h, "captions.transcript.bar.speaker"), "the bar has a Speaker menu");
    click(&mut h, "captions.transcript.bar.speaker");
    assert!(has(&h, "captions.transcript.bar.speaker.1") && has(&h, "captions.transcript.bar.speaker.new"));
    let undo = h.state().session.history.undo.len();
    click(&mut h, "captions.transcript.bar.speaker.1");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    // The caption breaks where the speaker changes: "Today we" are speaker 1 now, the rest 2.
    let blocks = info_blocks(&mut h);
    assert_eq!(blocks.len(), 4, "one more caption");
    let of = |b: usize| blocks[b]["words"].as_array().unwrap().iter().map(|w| w["speaker"].as_u64()).collect::<Vec<_>>();
    assert_eq!(of(1), [Some(1), Some(1)]);
    assert!(of(2).iter().all(|s| *s == Some(2)) && of(2).len() == 5, "{:?}", of(2));
}

/// A voice model that hears one voice, and waits (while `hold` is set) for a cancel.
struct OneVoice {
    hold: Arc<AtomicBool>,
}
impl Recognizer for OneVoice {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
    fn recognise(&self, _: &Request, _: &dyn Fn(f64, &str) -> bool) -> Result<Recognised, String> {
        Err("not used".into())
    }
    fn align(&self, _: &std::path::Path, _: &[String], _: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        Ok(vec![])
    }
    fn speaker_embed(&self, _: &std::path::Path, spans: &[[f64; 2]], progress: &dyn Fn(f64, &str) -> bool) -> Result<Vec<Vec<f32>>, String> {
        let t0 = std::time::Instant::now();
        while self.hold.load(Ordering::Relaxed) {
            if !progress(0.3, "") || t0.elapsed() > std::time::Duration::from_secs(30) {
                return Err("cancelled".into());
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        Ok(spans.iter().map(|_| vec![1.0, 0.0]).collect())
    }
}

#[test]
fn find_speakers_in_settings_shows_progress_and_labels_the_transcript() {
    let _turn = Turn(crate::common::turn());
    let (mut h, _) = talk_harness(true);
    let hold = Arc::new(AtomicBool::new(true));
    speech::install(Some(Arc::new(OneVoice { hold: hold.clone() })));
    tab(&mut h, "settings");
    assert!(has(&h, "captions.settings.findSpeakers"));
    assert!(!has(&h, "captions.settings.speakers.break"), "the options come with speakers");
    reach(&mut h, "captions.settings.findSpeakers");
    click(&mut h, "captions.settings.findSpeakers");
    h.run_steps(6);
    assert!(has(&h, "captions.panel.cancel"), "the progress row shows the job");
    // Cancel changes nothing.
    click(&mut h, "captions.panel.cancel");
    wait_idle(&mut h);
    assert_eq!(h.state().session.job_log.last().map(|r| r.status.as_str()), Some("cancelled"));
    assert_eq!(speaker_of_block(&mut h, 0), None);
    // Run it through.
    hold.store(false, Ordering::Relaxed);
    let undo = h.state().session.history.undo.len();
    h.run_steps(3);
    reach(&mut h, "captions.settings.findSpeakers");
    click(&mut h, "captions.settings.findSpeakers");
    wait_idle(&mut h);
    h.run_steps(4);
    let log: Vec<_> = h.state().session.job_log.iter().map(|r| (r.kind.clone(), r.status.clone(), r.message.clone())).collect();
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step: {log:?}");
    assert_eq!(speaker_of_block(&mut h, 0), Some(1));
    // The options appear; Names before prefixes the caption, the break option is on.
    assert!(has(&h, "captions.settings.speakers.break") && has(&h, "captions.settings.speakers.dashes"));
    reach(&mut h, "captions.settings.speakers.label.prefix");
    click(&mut h, "captions.settings.speakers.label.prefix");
    assert!(info_blocks(&mut h)[0]["text"].as_str().unwrap_or("").starts_with("Speaker 1: "), "{:?}", info_blocks(&mut h)[0]["text"]);
    reach(&mut h, "captions.settings.speakers.break");
    click(&mut h, "captions.settings.speakers.break");
    let info = h.state_mut().session.execute("captions.info", json!({})).unwrap();
    assert_eq!(info["tracks"][0]["speakerOpts"], json!({"label": "prefix", "breakOnChange": false, "dashes": false}));
    tab(&mut h, "transcript");
    assert_eq!(label_of(&h, "captions.transcript.speaker.0").as_deref(), Some("Speaker 1"));
}

/// The Transcript tab has Find Speakers and, once there are speakers, the
/// Names choice, on its buttons row (no row of its own: a short panel keeps its captions).
#[test]
fn the_transcript_tab_finds_and_names_speakers_on_its_buttons_row() {
    let (mut h, _) = talk_harness(true);
    let y = |h: &Harness<'_, EffectcraftApp>, id: &str| h.state().auto.find(id).map(|e| e.rect[1]).unwrap_or_else(|| panic!("no {id}"));
    assert_eq!(y(&h, "captions.transcript.findSpeakers"), y(&h, "captions.transcript.openTranscript"), "on the buttons row");
    assert!(!has(&h, "captions.transcript.speakers.label.prefix"), "Names comes with speakers");
    with_speakers(&mut h);
    let undo = h.state().session.history.undo.len();
    click(&mut h, "captions.transcript.speakers.label.prefix");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    let info = h.state_mut().session.execute("captions.info", json!({})).unwrap();
    assert_eq!(info["tracks"][0]["speakerOpts"]["label"], json!("prefix"));
}

#[test]
fn the_style_tab_has_a_rule_row_per_speaker() {
    let (mut h, _) = talk_harness(true);
    tab(&mut h, "style");
    assert!(!has(&h, "captions.style.speaker.1"), "no speakers, no rows");
    with_speakers(&mut h);
    assert!(has(&h, "captions.style.speaker.1") && has(&h, "captions.style.speaker.2"));
    click(&mut h, "captions.style.speaker.2");
    let info = h.state_mut().session.execute("captions.info", json!({})).unwrap();
    let rules = info["tracks"][0]["autoRules"].as_array().cloned().unwrap_or_default();
    assert!(rules.iter().any(|r| r["kind"] == json!({"speaker": 2}) && r["theme"].is_string()), "{rules:?}");
    assert_eq!(info["tracks"][0]["blocks"][1]["themeFrom"], json!("rule"));
    assert!(has(&h, "captions.style.speaker.2.theme"), "the rule's theme can be changed");
    click(&mut h, "captions.style.speaker.2");
    let info = h.state_mut().session.execute("captions.info", json!({})).unwrap();
    assert!(info["tracks"][0]["autoRules"].as_array().is_none_or(|r| r.iter().all(|x| x["kind"] != json!({"speaker": 2}))));
}

/// A control under the fold (Clear, the last row) is
/// reached with the wheel and works; before, a panel shorter than the tab couldn't reach it.
#[test]
fn the_settings_tab_scrolls_to_its_lower_controls() {
    let (mut h, _) = talk_harness(true);
    with_speakers(&mut h);
    tab(&mut h, "settings");
    let y = |h: &Harness<'_, EffectcraftApp>| h.state().auto.find("captions.settings.clear").map(|e| e.rect[1]).expect("Clear");
    let before = y(&h);
    assert!(before > panel_area(&h).bottom(), "Clear starts under the fold of the panel: {before}");
    reach(&mut h, "captions.settings.clear");
    assert!(y(&h) < before, "the tab scrolled");
    click(&mut h, "captions.settings.clear");
    assert!(h.state().session.active_comp().is_some_and(|c| c.captions.as_ref().is_none_or(|x| x.tracks.is_empty())), "Clear removed the track");
}

/// Names before, the break and the dashes (which
/// need the break off).
#[test]
fn the_speaker_options_in_settings_run_set_speaker_options() {
    let (mut h, _) = talk_harness(true);
    with_speakers(&mut h);
    tab(&mut h, "settings");
    let opts = |h: &mut Harness<'_, EffectcraftApp>| h.state_mut().session.execute("captions.info", json!({})).unwrap()["tracks"][0]["speakerOpts"].clone();
    assert_eq!(opts(&mut h), json!({"label": "off", "breakOnChange": true, "dashes": false}));
    let undo = h.state().session.history.undo.len();
    reach(&mut h, "captions.settings.speakers.label.prefix");
    click(&mut h, "captions.settings.speakers.label.prefix");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    reach(&mut h, "captions.settings.speakers.break");
    click(&mut h, "captions.settings.speakers.break");
    reach(&mut h, "captions.settings.speakers.dashes");
    click(&mut h, "captions.settings.speakers.dashes");
    assert_eq!(opts(&mut h), json!({"label": "prefix", "breakOnChange": false, "dashes": true}));
}

// ---------------------------------------------------------------- Translate to English

/// A recogniser without large-v3 (and one that has it): Translate to English asks for nothing it
/// can't run.
struct NoLarge(bool);
impl Recognizer for NoLarge {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
    fn recognise(&self, req: &Request, _: &dyn Fn(f64, &str) -> bool) -> Result<Recognised, String> {
        let words = vec![RWord { text: "Hello.".into(), start: 0.3, end: 0.8, conf: 0.9 }];
        Ok(Recognised { words, language: req.language.clone().unwrap_or_default(), engine: "whisper large-v3 fast".into(), ..Default::default() })
    }
    fn align(&self, _: &std::path::Path, _: &[String], _: &str) -> Result<Vec<Option<(f64, f64, f32)>>, String> {
        Ok(vec![])
    }
    fn models(&self) -> Vec<(String, bool, u32)> {
        vec![("large-v3".into(), self.0, 3087)]
    }
}

/// Settings ▸ Translate to English…: without large-v3 it says so and opens AI Add-ons
/// (nothing downloads); with it a second track appears; on English captions it does nothing.
#[test]
fn translate_to_english_in_settings_asks_for_the_model_and_makes_a_track() {
    let _turn = Turn(crate::common::turn());
    let (mut h, _) = talk_harness(true);
    speech::install(Some(Arc::new(NoLarge(false))));
    tab(&mut h, "settings");
    reach(&mut h, "captions.settings.translate");
    click(&mut h, "captions.settings.translate");
    h.run_steps(4);
    assert!(h.state().ui.status.contains("large-v3") && h.state().ui.status.contains("3.1 GB"), "{}", h.state().ui.status);
    assert_eq!(h.state().dialog, Some(effectcraft_ui_egui::Dialog::Addons), "AI Add-ons opened");
    h.state_mut().dialog = None;
    let tracks = |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().and_then(|c| c.captions.as_ref()).map_or(0, |c| c.tracks.len());
    assert_eq!(tracks(&h), 1);
    // With the model (a fresh window): the job makes
    // the English track.
    drop(h);
    let (mut h, _) = talk_harness(true);
    speech::install(Some(Arc::new(NoLarge(true))));
    tab(&mut h, "settings");
    reach(&mut h, "captions.settings.translate");
    click(&mut h, "captions.settings.translate");
    wait_idle(&mut h);
    assert_eq!(tracks(&h), 2, "{}", h.state().ui.status);
    // The English track's Settings have no Recognise again / Find Speakers /
    // Transcribe N s more (they refuse a translation); the source track keeps them.
    for (i, translation) in [(1, true), (0, false)] {
        click(&mut h, "captions.panel.track");
        click(&mut h, &format!("captions.panel.track.{i}"));
        tab(&mut h, "settings");
        h.run_steps(3);
        assert!(has(&h, "captions.settings.translate"), "track {i}");
        for id in ["captions.settings.again", "captions.settings.findSpeakers"] {
            assert_eq!(has(&h, id), !translation, "{id} on track {i}");
        }
        if translation {
            assert!(!has(&h, "captions.settings.transcribeMore"));
        }
    }
    // English captions: the button is there but disabled (a click does nothing).
    let item = h.state().session.project.items.values().find(|i| matches!(i.kind, effectcraft_engine::project::ItemKind::Footage(_))).map(|i| i.id.0).unwrap();
    let words: Vec<Value> = TALK.iter().map(|(w, a, b, c)| json!({"text": w, "start": a, "end": b, "conf": c})).collect();
    h.state_mut().session.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 10]], "language": "en"})).unwrap();
    let english = h.state().session.active_comp().unwrap().captions.as_ref().unwrap().tracks[1].id;
    h.state_mut().session.execute("captions.clear", json!({"track": english})).unwrap();
    h.run_steps(3);
    tab(&mut h, "settings");
    reach(&mut h, "captions.settings.translate");
    h.state_mut().ui.status.clear();
    click(&mut h, "captions.settings.translate");
    wait_idle(&mut h);
    assert_eq!(tracks(&h), 1, "nothing translated");
    assert!(h.state().ui.status.is_empty(), "{}", h.state().ui.status);
}

/// The comp points (a grid of `step` px) where a click picks caption `id` now.
fn page_hits(h: &Harness<'_, EffectcraftApp>, id: u64, step: usize) -> Vec<[f64; 2]> {
    let s = &h.state().session;
    let comp = s.active_comp().unwrap();
    let ectx = effectcraft_engine::render::EvalCtx::new(&s.project, s.active_comp_id().unwrap(), comp, s.time());
    let mut v = vec![];
    for y in (0..comp.height as usize).step_by(step) {
        for x in (0..comp.width as usize).step_by(step) {
            let p = [x as f64, y as f64];
            if effectcraft_ui_egui::panels::edit_viewer::caption_at(h.state(), &ectx, p) == Some(effectcraft_engine::project::LayerId(id)) {
                v.push(p);
            }
        }
    }
    v
}

/// The hit nearest the middle of `v` (a point that picks the page).
fn middle_hit(v: &[[f64; 2]]) -> [f64; 2] {
    let n = v.len().max(1) as f64;
    let c = [v.iter().map(|p| p[0]).sum::<f64>() / n, v.iter().map(|p| p[1]).sum::<f64>() / n];
    let d = |p: &[f64; 2]| (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2);
    v.iter().copied().min_by(|p, q| d(p).total_cmp(&d(q))).unwrap_or(c)
}

/// [`words_harness`] (12 Single-word pages) with a Push Up transition and the playhead half way
/// through the one from the second page to the third: (harness, the old page, the new page).
fn push_up_harness() -> (Harness<'static, EffectcraftApp>, u64, u64) {
    let mut h = words_harness(12);
    h.state_mut().session.execute("captions.setAnimation", json!({"transition": {"kind": "pushUp", "frames": 12, "ease": "linear"}})).unwrap();
    h.run_steps(4);
    let caps = caption_layers(&h);
    let (a, b) = (caps[1], caps[2]);
    let layer = |id: u64| h.state().session.active_comp().unwrap().layer(effectcraft_engine::project::LayerId(id)).unwrap().clone();
    let (out_a, in_b) = (layer(a).out_point.seconds(), layer(b).in_point.seconds());
    assert!(out_a > in_b + 0.1, "the pages overlap: {out_a} > {in_b}");
    h.state_mut().session.execute("time.set", json!({"time": (out_a + in_b) / 2.0})).unwrap();
    h.run_steps(4);
    (h, a, b)
}

fn comp_screen(h: &Harness<'_, EffectcraftApp>, p: [f64; 2]) -> egui::Pos2 {
    effectcraft_ui_egui::panels::viewer::comp_to_screen(&h.ctx, [p[0] as f32, p[1] as f32]).expect("the viewer")
}

/// During a Push Up transition
/// two pages are on screen at once; a press picks the page under the pointer, so an
/// Alt-drag moves that page and no other.
#[test]
fn during_a_push_up_a_drag_picks_the_page_under_the_pointer() {
    let (mut h, a, b) = push_up_harness();
    let (ha, hb) = (page_hits(&h, a, 6), page_hits(&h, b, 6));
    assert!(!ha.is_empty() && !hb.is_empty(), "both pages are on screen: {} and {} points", ha.len(), hb.len());
    let (pa, pb) = (middle_hit(&ha), middle_hit(&hb));
    assert!(pa[1] < pb[1], "the old page is pushed up over the new one: {pa:?} {pb:?}");
    for (id, other, p) in [(a, b, pa), (b, a, pb)] {
        let was = position(&h, other);
        let from = comp_screen(&h, p);
        drag_with(&mut h, from, from + egui::vec2(60.0, -30.0), Modifiers::ALT);
        assert_eq!(h.state().session.state.selected_layers.iter().map(|l| l.0).collect::<Vec<_>>(), vec![id], "the page under the pointer is picked");
        assert!(overridden(&h, id), "and moved alone");
        assert_eq!(position(&h, other), was, "the other page stays");
    }
}

/// A whole-track drag that starts on a page in the middle of its Push Up moved the
/// track by the drag plus the page's push (the anchor was taken from the box where the animation
/// had it): the caption now lands where the drag says.
#[test]
fn a_track_drag_during_a_push_up_moves_by_the_drag_only() {
    let (mut h, a, _) = push_up_harness();
    h.state_mut().session.execute("layer.select", json!({"layers": [a]})).unwrap();
    h.run_steps(2);
    let was = position(&h, a)[1];
    let hits = page_hits(&h, a, 4);
    assert!(!hits.is_empty(), "the old page is on screen");
    let p = middle_hit(&hits);
    assert!(p[1] < was - 10.0, "pushed up: {p:?} above {was}");
    let (from, to) = (comp_screen(&h, p), comp_screen(&h, [p[0], p[1] - 40.0]));
    drag_with(&mut h, from, to, Modifiers::NONE);
    let now = position(&h, a)[1];
    assert!((now - (was - 40.0)).abs() < 4.0, "40 px up: {was} → {now}");
}

/// Ctrl+Enter with the caret after `n` characters of the single-line editor `h` just opened.
fn split_at_char(h: &mut Harness<'_, EffectcraftApp>, n: usize) {
    key(h, egui::Key::Home, Modifiers::NONE);
    for _ in 0..n {
        key(h, egui::Key::ArrowRight, Modifiers::NONE);
    }
    h.event(Event::ModifiersChanged(Modifiers::COMMAND));
    key(h, egui::Key::Enter, Modifiers::COMMAND);
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(2);
}

/// Fixing the caption's first word away and then splitting keeps the correction and splits
/// before the word under the caret, in the Transcript's editor and in the viewer's field.
#[test]
fn splitting_while_editing_keeps_the_typed_text_and_splits_at_the_caret_word() {
    // The Transcript: "Today we talk about rivers and valleys." loses "Today ".
    let (mut h, _) = talk_harness(true);
    double_click(&mut h, &word_id(1, 0));
    key(&mut h, egui::Key::A, Modifiers::COMMAND);
    type_text(&mut h, "we talk about rivers and valleys.");
    split_at_char(&mut h, "we talk ".chars().count());
    let blocks = info_blocks(&mut h);
    assert_eq!(blocks[1]["text"].as_str(), Some("we talk"), "{blocks:?}");
    assert_eq!(blocks[2]["text"].as_str(), Some("about rivers and valleys."), "{blocks:?}");
    // Backspace at the start merges with the caption before and keeps the typed correction.
    let (mut h, _) = talk_harness(true);
    let before = info_blocks(&mut h);
    double_click(&mut h, &word_id(2, 0));
    key(&mut h, egui::Key::A, Modifiers::COMMAND);
    type_text(&mut h, "take years.");
    key(&mut h, egui::Key::Home, Modifiers::NONE);
    key(&mut h, egui::Key::Backspace, Modifiers::NONE);
    let after = info_blocks(&mut h);
    let status = format!("{} edit open: {}", h.state().ui.status, has(&h, "captions.transcript.edit"));
    assert_eq!(after.len(), before.len() - 1, "merged ({status}): {:?}", after.iter().map(|b| b["text"].clone()).collect::<Vec<_>>());
    let first = before[1]["text"].as_str().unwrap_or("");
    // (The caption's lines may break anywhere.)
    let joined = after[1]["text"].as_str().unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ");
    assert_eq!(joined, format!("{first} take years."), "{status}: {after:?}");

    // The viewer's inline field.
    let (mut h, caps) = viewer_harness();
    let old = info_blocks(&mut h)[0]["text"].as_str().unwrap_or("").to_string();
    let rest: Vec<&str> = old.split_whitespace().skip(1).collect();
    assert!(rest.len() >= 2, "the fixture caption has words to spare: {old}");
    let at = on_screen(&h, caps[0]);
    double_click_at(&mut h, at);
    key(&mut h, egui::Key::A, Modifiers::COMMAND);
    type_text(&mut h, &rest.join(" "));
    split_at_char(&mut h, rest[0].chars().count() + 1);
    let blocks = info_blocks(&mut h);
    assert_eq!(blocks[0]["text"].as_str(), Some(rest[0]), "{blocks:?}");
    assert!(blocks[1]["text"].as_str().unwrap_or("").starts_with(rest[1]), "{blocks:?}");
}

/// A large retype (more than half the caption's words added) used to detach
/// the caption, and the split / merge that followed ran on the transcript's words and lost it. Now
/// Ctrl+Enter keeps the typed text in the two halves, and Backspace at the start keeps both texts.
#[test]
fn a_large_retype_then_split_or_merge_keeps_the_typed_text() {
    let typed = "They say it takes so many years.";
    // "They take years." retyped with seven words, split before "so".
    let (mut h, _) = talk_harness(true);
    double_click(&mut h, &word_id(2, 0));
    key(&mut h, egui::Key::A, Modifiers::COMMAND);
    type_text(&mut h, typed);
    split_at_char(&mut h, "They say it takes ".chars().count());
    let flat = |v: &Value| v["text"].as_str().unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ");
    let blocks = info_blocks(&mut h);
    let texts: Vec<String> = blocks.iter().map(flat).collect();
    assert_eq!(texts.get(2..).map(<[String]>::to_vec).unwrap_or_default(), ["They say it takes", "so many years."], "{}", h.state().ui.status);
    // Backspace at the start: merged with the caption before, the typed text kept.
    let (mut h, _) = talk_harness(true);
    let before = info_blocks(&mut h);
    double_click(&mut h, &word_id(2, 0));
    key(&mut h, egui::Key::A, Modifiers::COMMAND);
    type_text(&mut h, typed);
    key(&mut h, egui::Key::Home, Modifiers::NONE);
    key(&mut h, egui::Key::Backspace, Modifiers::NONE);
    let after = info_blocks(&mut h);
    assert_eq!(after.len(), before.len() - 1, "merged: {}", h.state().ui.status);
    assert_eq!(flat(&after[1]), format!("{} {typed}", flat(&before[1])));
}

/// The test above stays attached (a clip transcript), so it never reaches a caption
/// that detaches. Imported captions on the comp's mix detach on any edit: Ctrl+Enter after an
/// edit splits the typed text, Backspace at the start keeps both texts.
#[test]
fn an_edit_that_detaches_then_split_or_merge_keeps_the_typed_text() {
    let harness = || {
        let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
        s.execute("comp.new", json!({"name": "Main", "width": 1920, "height": 1080, "frameRate": 30, "duration": 20})).unwrap();
        s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
        let dir = std::env::temp_dir().join(format!("ec-ui-2238-review-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let srt = dir.join("in.srt").to_string_lossy().to_string();
        std::fs::write(&srt, "1\n00:00:01,000 --> 00:00:03,000\none two three four\n\n2\n00:00:04,000 --> 00:00:06,000\nfive six\n").unwrap();
        s.execute("captions.import", json!({"path": srt})).unwrap();
        let _ = std::fs::remove_dir_all(dir);
        let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1200.0)).build_eframe(|_| EffectcraftApp::new(s));
        h.run_steps(4);
        h.state_mut().dialog = None;
        let ctx = h.ctx.clone();
        h.state_mut().ui.dock.toggle_stacked(PanelKind::EffectsPresets);
        effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "captions"})).unwrap();
        h.run_steps(4);
        h
    };
    let flat = |v: &Value| v["text"].as_str().unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ");
    // Ctrl+Enter before "gamma".
    let mut h = harness();
    double_click(&mut h, &word_id(0, 0));
    key(&mut h, egui::Key::A, Modifiers::COMMAND);
    type_text(&mut h, "alpha beta gamma delta epsilon");
    split_at_char(&mut h, "alpha beta ".chars().count());
    let texts: Vec<String> = info_blocks(&mut h).iter().map(flat).collect();
    assert_eq!(texts, ["alpha beta", "gamma delta epsilon", "five six"], "{}", h.state().ui.status);
    // Backspace at the start of the second caption: merged with the first, both texts kept.
    let mut h = harness();
    double_click(&mut h, &word_id(1, 0));
    key(&mut h, egui::Key::A, Modifiers::COMMAND);
    type_text(&mut h, "x y z");
    key(&mut h, egui::Key::Home, Modifiers::NONE);
    key(&mut h, egui::Key::Backspace, Modifiers::NONE);
    let texts: Vec<String> = info_blocks(&mut h).iter().map(flat).collect();
    assert_eq!(texts, ["one two three four x y z"], "{}", h.state().ui.status);
}

/// The Transcript menu's "Split in the middle" on a detached caption with the
/// speaker's name ("Speaker 2: alpha beta gamma") sent `at` = the shown words / 2, a word of the
/// name, and the split failed (only the status line said so). It splits its own words now.
#[test]
fn split_in_the_middle_splits_a_named_detached_caption() {
    let (mut h, _) = talk_harness(true);
    with_speakers(&mut h);
    h.state_mut().session.execute("captions.setSpeakerOptions", json!({"label": "prefix"})).unwrap();
    let layer = caption_layers(&h)[1];
    let cid = h.state().session.active_comp_id().unwrap();
    h.state_mut()
        .session
        .edit("Detach", None, |p, _| Ok(effectcraft_engine::captions::sync::detach(p, cid, effectcraft_engine::project::LayerId(layer), "alpha beta gamma")))
        .unwrap();
    h.run_steps(4);
    let flat = |v: &Value| v["text"].as_str().unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ");
    assert_eq!(flat(&info_blocks(&mut h)[1]), "Speaker 2: alpha beta gamma");
    right_click_on(&mut h, &word_id(1, 0));
    menu_pick(&mut h, "Split in the middle");
    let texts: Vec<String> = info_blocks(&mut h).iter().map(flat).collect();
    assert_eq!(texts.get(1..3).map(<[String]>::to_vec).unwrap_or_default(), ["Speaker 2: alpha", "beta gamma"], "{}", h.state().ui.status);
}

/// The popover opened from the Captions panel (docked at the window's right edge) stays inside the window.
#[test]
fn the_popover_from_the_panel_stays_inside_the_window() {
    let (mut h, _) = talk_harness(true);
    tab(&mut h, "settings");
    click(&mut h, "captions.panel.generate");
    h.run_steps(4);
    let pop = h.state().auto.find("captions.popover").expect("the popover opened").clone();
    let screen = h.ctx.content_rect();
    assert!(pop.rect[0] + pop.rect[2] <= screen.right() + 0.5 && pop.rect[0] >= -0.5, "inside the window: {pop:?} / {screen:?}");
    assert!(pop.rect[1] + pop.rect[3] <= screen.bottom() + 0.5, "and above the bottom: {pop:?}");
}

// ---------------------------------------------------------------- 2234 (theme tiles, Position, Rename)

/// Hollistic: a theme tile shows the theme's own colours (a drawn sample, not a
/// rendered thumbnail), with or without captions in the comp.
#[test]
fn a_theme_tile_carries_the_themes_colours() {
    let (_turn, _rec, mut h) = rec_harness();
    click(&mut h, "edit.toolbar.captions");
    let ctx = h.ctx.clone();
    let listing = effectcraft_ui_egui::panels::looks::listing(h.state_mut(), &ctx);
    let comic = listing.rows.iter().find(|r| r.id == "comic").expect("the Comic theme is listed");
    let s = comic.swatch.expect("a theme tile has colours");
    assert!(s.text.r() > 180 && s.text.g() > 150 && s.text.b() < 120, "Comic's yellow text: {:?}", s.text);
    let classic = listing.rows.iter().find(|r| r.id == "classic").and_then(|r| r.swatch).expect("Classic has colours");
    assert_ne!(classic.text, s.text, "two themes, two samples");
}

/// A click into the speaker menu's own Rename box keeps the menu open and
/// the box focused; the typed name and Enter rename the speaker.
#[test]
fn clicking_into_the_rename_box_keeps_the_menu_open() {
    let (mut h, _) = talk_harness(true);
    with_speakers(&mut h);
    click(&mut h, "captions.transcript.speaker.0");
    assert!(has(&h, "captions.transcript.speaker.rename"), "the menu is open");
    click(&mut h, "captions.transcript.speaker.rename");
    assert!(has(&h, "captions.transcript.speaker.rename"), "a click into its own field leaves it open");
    key(&mut h, egui::Key::A, Modifiers::COMMAND);
    type_text(&mut h, "Ana");
    key(&mut h, egui::Key::Enter, Modifiers::NONE);
    assert_eq!(label_of(&h, "captions.transcript.speaker.0").as_deref(), Some("Ana"));
}

/// A right-click in a caption lane's empty space offers the
/// caption rows (Auto Captions…, Import Captions…, Captions Panel), not the gap menu with its New
/// and Fill with Black Solid rows; a video track's empty space keeps the gap menu.
#[test]
fn the_caption_lanes_empty_space_offers_caption_rows() {
    let _turn = crate::common::turn();
    let mut s = Session { footage: Arc::new(Silent), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1920, "height": 1080, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/ui/captions-lane-menu.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<Value> = WORDS.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 12]]})).unwrap();
    let clip = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let last = s.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_some()).max_by_key(|l| l.in_point).unwrap().id.0;
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    let cap = h.state().auto.find(&format!("edit.clip.{last}.video")).expect("the last caption").rect;
    let at = pos2(cap[0] + cap[2] + 30.0, cap[1] + cap[3] / 2.0);
    // The import opened Interpret Footage (`Media`'s alpha is unlabeled and Settings say Ask User),
    // a dialog that takes the first click: Escape closes it.
    h.event(Event::Key { key: egui::Key::Escape, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    right_click(&mut h, at);
    assert!(menu_has(&h, "Auto Captions…") && menu_has(&h, "Import Captions…") && menu_has(&h, "Captions Panel"), "the caption rows");
    assert!(!menu_has(&h, "Fill with Black Color Clip") && !menu_has(&h, "Close Gap"), "no gap menu on the caption lane");
    menu_pick(&mut h, "Captions Panel");
    assert!(has(&h, "panel.Captions"), "the Captions panel opened");
    let v = h.state().auto.find(&format!("edit.clip.{clip}.video")).expect("the clip").rect;
    right_click(&mut h, pos2(v[0] + v[2] + 30.0, v[1] + v[3] / 2.0));
    assert!(menu_has(&h, "Fill with Black Color Clip") && !menu_has(&h, "Captions Panel"), "a video track keeps the gap menu");
}
