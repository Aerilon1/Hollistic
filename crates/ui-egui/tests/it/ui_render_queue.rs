//! Render Queue panel input: choosing a Render Settings template from an item's menu.

use effectcraft_engine::Session;
use effectcraft_engine::project::render_queue::{OutputFormat, RenderQuality, RenderStatus};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Modifiers, Pos2, pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;
use std::cell::RefCell;
use std::rc::Rc;

fn click_at(h: &mut Harness<'_, EffectcraftApp>, p: Pos2) {
    h.input_mut().events.push(Event::PointerMoved(p));
    h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

/// The Render Settings menu is taller than the room below the item, so it is moved up to fit
/// the window; its entries must still take the click instead of the menu closing on the press.
#[test]
fn render_settings_template_applies_from_a_menu_moved_to_fit_the_window() {
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    s.execute("renderQueue.add", json!({})).unwrap();
    let id = s.project.render_queue[0].id;
    assert_eq!(s.project.render_queue[0].settings.name, "Best Settings");
    // The menu lists templates only: enough of them to be taller than the room.
    for k in 0..40 {
        s.execute("renderQueue.saveTemplate", json!({"kind": "renderSettings", "name": format!("Template {k}"), "item": id})).unwrap();
    }
    let mut app = Some(EffectcraftApp::new(s));
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| app.take().expect("app"));
    // Twirl the item open, as clicking its twirl does.
    h.ctx.data_mut(|d| d.insert_temp(egui::Id::unique("rq-ui"), (vec![id], None::<u64>)));
    h.state_mut().show_panel(PanelKind::RenderQueue);
    h.run_steps(4);
    let dd = h.state().auto.find(&format!("renderQueue.item.{id}.renderSettings")).expect("Render Settings menu").clone();
    let dd_center = pos2(dd.rect[0] + dd.rect[2] / 2.0, dd.rect[1] + dd.rect[3] / 2.0);
    click_at(&mut h, dd_center);
    let entry = h.query_by_label_contains("Draft Settings").expect("the Draft Settings entry").rect();
    assert!(entry.max.y < dd_center.y, "the menu was moved up to fit the window (entry {entry:?}, menu button at {dd_center:?})");
    click_at(&mut h, entry.center());
    let it = &h.state().session.project.render_queue[0];
    assert_eq!(it.settings.name, "Draft Settings");
    assert_eq!(it.settings.quality, RenderQuality::Draft);
    assert_eq!(it.settings.resolution, 0.5);
    assert!(h.query_by_label_contains("Quality: Draft").is_none(), "the menu closed after the choice");
}

fn click_with(h: &mut Harness<'_, EffectcraftApp>, p: Pos2, modifiers: Modifiers) {
    h.input_mut().events.push(Event::ModifiersChanged(modifiers));
    h.input_mut().events.push(Event::PointerMoved(p));
    h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: true, modifiers });
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: false, modifiers });
    h.step();
    h.input_mut().events.push(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(2);
}

/// Clicking the Output To file name opens a save dialog (at the current output, for
/// the module's extension) and the chosen file becomes the output, as After Effects' Output
/// Movie To; Alt-click still edits the name template in place.
#[test]
fn clicking_the_output_file_name_opens_the_save_dialog() {
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    s.execute("renderQueue.add", json!({})).unwrap();
    let id = s.project.render_queue[0].id;
    let expected_default = s.resolve_output(&s.project.render_queue[0]).unwrap();
    let ext = s.project.render_queue[0].output.format.extension();
    let mut app = EffectcraftApp::new(s);
    let asked: Rc<RefCell<Vec<(String, String)>>> = Rc::default();
    let log = asked.clone();
    let chosen = std::env::temp_dir().join(format!("chosen.{ext}")).to_string_lossy().to_string();
    let answer = chosen.clone();
    app.hooks.pick_save_file = Some(Box::new(move |name: &str, ext: &str| {
        log.borrow_mut().push((name.to_string(), ext.to_string()));
        Some(answer.clone())
    }));
    let mut app = Some(app);
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| app.take().expect("app"));
    h.ctx.data_mut(|d| d.insert_temp(egui::Id::unique("rq-ui"), (vec![id], None::<u64>)));
    h.state_mut().show_panel(PanelKind::RenderQueue);
    h.run_steps(4);
    let path = h.state().auto.find(&format!("renderQueue.item.{id}.outputPath")).expect("the output file name").clone();
    let at = pos2(path.rect[0] + 20.0, path.rect[1] + path.rect[3] / 2.0);
    click_with(&mut h, at, Modifiers::NONE);
    assert_eq!(*asked.borrow(), [(expected_default, ext.to_string())], "the dialog opened at the current output");
    assert_eq!(h.state().session.project.render_queue[0].output.output, chosen);
    let editing = |h: &Harness<'_, EffectcraftApp>| h.ctx.data(|d| d.get_temp::<(u64, String)>(egui::Id::unique("rq-edit-output")));
    assert_eq!(editing(&h), None, "no inline editor");
    // Alt-click edits the template text instead.
    click_with(&mut h, at, Modifiers::ALT);
    assert_eq!(asked.borrow().len(), 1, "Alt-click does not open the dialog");
    assert_eq!(editing(&h).map(|(item, _)| item), Some(id), "the template editor is open");
}

/// A finished item whose export noted footage that failed to decode shows a
/// warning glyph after its status and its notes as lines under the row; a clean item shows
/// neither.
#[test]
fn a_finished_item_shows_its_notes_and_a_warning() {
    use effectcraft_engine::render_queue::ItemNotes;
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    s.execute("renderQueue.add", json!({})).unwrap();
    let id = s.project.render_queue[0].id;
    let failed = r"12 frames of D:\clips\a.mp4 failed to decode and rendered without it";
    s.render_notes.insert(id, ItemNotes { notes: vec![failed.into(), "Rendered on the CPU".into()], warning: true });
    let mut app = Some(EffectcraftApp::new(s));
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| app.take().expect("app"));
    h.state_mut().show_panel(PanelKind::RenderQueue);
    h.run_steps(4);
    let row = h.state().auto.find("renderQueue.item.1.row").expect("the item's row").clone();
    let status = h.state().auto.find("renderQueue.item.1.status").expect("the status").clone();
    let glyph = h.state().auto.find("renderQueue.item.1.warning").expect("the warning glyph").clone();
    assert_eq!(glyph.label, "Rendered, with problems: see the notes below");
    assert!(glyph.rect[0] >= status.rect[0] && glyph.rect[0] + glyph.rect[2] <= status.rect[0] + status.rect[2] + 0.5, "the glyph sits in the Status column");
    let notes = h.state().auto.find("renderQueue.item.1.notes").expect("the notes").clone();
    assert_eq!(notes.label, format!("{failed}\nRendered on the CPU"));
    assert!(notes.rect[1] >= row.rect[1] + row.rect[3] - 0.5, "the notes are under the row");
    // Informational notes only (no warning): the lines, no glyph.
    h.state_mut().session.render_notes.insert(id, ItemNotes { notes: vec!["Rendered on the CPU".into()], warning: false });
    h.run_steps(3);
    assert!(h.state().auto.query("renderQueue.item.1.warning").is_empty(), "no glyph without a warning");
    assert!(h.state().auto.find("renderQueue.item.1.notes").is_some());
    // No notes: neither.
    h.state_mut().session.render_notes.clear();
    h.run_steps(3);
    assert!(h.state().auto.query("renderQueue.item.1.notes").is_empty() && h.state().auto.query("renderQueue.item.1.warning").is_empty());
}

/// The panel's Loudness dropdown sets the module's loudness (−14 LUFS
/// (Streaming)); the ceiling is greyed until it is on, then its slider and number set it.
#[test]
fn the_panel_sets_loudness_streaming() {
    use effectcraft_engine::project::audio_mix::LoudnessMode;
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "C", "width": 64, "height": 36, "frameRate": 24, "duration": 2})).unwrap();
    s.execute("renderQueue.add", json!({"comp": "C", "format": "wav"})).unwrap();
    let mut h = maximized(s, 1600.0, 1000.0);
    let ceiling = center(&h, "renderQueue.item.1.truePeak");
    click_at(&mut h, ceiling);
    assert_eq!(h.state().session.project.render_queue[0].output.loudness.true_peak, -1.0, "greyed while loudness is off");
    let dd = center(&h, "renderQueue.item.1.loudness");
    click_at(&mut h, dd);
    let entry = h.query_by_label_contains("−14 LUFS (Streaming)").expect("the Streaming entry").rect();
    click_at(&mut h, entry.center());
    let om = &h.state().session.project.render_queue[0].output;
    assert_eq!(om.loudness.mode, LoudnessMode::Target(-14.0));
    assert_eq!(om.loudness.true_peak, -1.0);
    h.run_steps(2);
    type_into(&mut h, "renderQueue.item.1.truePeak.value", "-2");
    assert_eq!(h.state().session.project.render_queue[0].output.loudness.true_peak, -2.0);
}

// ---------------------------------------------------------------- The settings panel

fn maximized(s: Session, w: f32, height: f32) -> Harness<'static, EffectcraftApp> {
    let mut app = Some(EffectcraftApp::new(s));
    let mut h = Harness::builder().with_size(egui::vec2(w, height)).build_eframe(|_| app.take().expect("app"));
    h.state_mut().show_panel(PanelKind::RenderQueue);
    h.state_mut().ui.maximized = Some(PanelKind::RenderQueue);
    h.run_steps(4);
    h
}

fn rect_of(h: &Harness<'_, EffectcraftApp>, id: &str) -> egui::Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("{id} is registered"));
    egui::Rect::from_min_size(pos2(e.rect[0], e.rect[1]), egui::vec2(e.rect[2], e.rect[3]))
}

fn center(h: &Harness<'_, EffectcraftApp>, id: &str) -> Pos2 {
    rect_of(h, id).center()
}

fn shown(h: &Harness<'_, EffectcraftApp>, id: &str) -> bool {
    h.state().auto.find(id).is_some()
}

/// Click a hot number, type `text` over it and press Enter.
fn type_into(h: &mut Harness<'_, EffectcraftApp>, id: &str, text: &str) {
    let at = center(h, id);
    click_at(h, at);
    h.input_mut().events.push(Event::Text(text.to_string()));
    h.step();
    h.input_mut().events.push(Event::Key { key: egui::Key::Enter, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn queue_session(n: usize) -> Session {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "C", "width": 1920, "height": 1080, "frameRate": 24, "duration": 10})).unwrap();
    for _ in 0..n {
        s.execute("renderQueue.add", json!({"comp": "C"})).unwrap();
    }
    s
}

/// Item 1: the first checked item not yet done is open, the others closed; a twirl keeps its choice
/// and the rule follows the queue's order for items not twirled.
#[test]
fn the_first_checked_item_is_open_by_default() {
    let opened = |h: &Harness<'_, EffectcraftApp>| [1, 2, 3].map(|n| shown(h, &format!("renderQueue.item.{n}.settings")));
    // A queue of three with the first unchecked opens only the second.
    let mut s = queue_session(3);
    s.execute("renderQueue.setRender", json!({"index": 1, "render": false})).unwrap();
    let mut h = maximized(s, 1600.0, 2600.0);
    assert_eq!(opened(&h), [false, true, false]);
    assert!(!shown(&h, "renderQueue.item.1.format"), "a closed item draws no settings");
    // Twirling the third keeps it open.
    let tw = center(&h, "renderQueue.item.3.twirl");
    click_at(&mut h, tw);
    h.run_steps(2);
    assert_eq!(opened(&h), [false, true, true]);
    // Checking the first moves the default there; the second closes, the twirled third stays.
    h.state_mut().session.execute("renderQueue.setRender", json!({"index": 1, "render": true})).unwrap();
    h.run_steps(3);
    assert_eq!(opened(&h), [true, false, true]);
    // Closing the default-open item opens nothing else.
    let tw = center(&h, "renderQueue.item.1.twirl");
    click_at(&mut h, tw);
    h.run_steps(2);
    assert_eq!(opened(&h), [false, false, true]);

    // A finished first item leaves the next queued one open.
    let mut s = queue_session(3);
    std::sync::Arc::make_mut(&mut s.project).render_queue[0].status = RenderStatus::Done;
    let mut h = maximized(s, 1600.0, 2600.0);
    assert_eq!(opened(&h), [false, true, false]);
    // Moving an item re-applies the rule.
    h.state_mut().session.execute("renderQueue.move", json!({"index": 3, "to": 1})).unwrap();
    h.run_steps(3);
    assert_eq!(opened(&h), [true, false, false]);
    assert_eq!(h.state().session.project.render_queue[0].id, 3);
}

/// Items 3 and 6: a slider drag shows its value locally and dispatches once on release: the bitrate
/// is written, Auto goes off, a finished item is queued again, and one undo restores all of it.
#[test]
fn a_bitrate_slider_drag_writes_once_on_release() {
    let mut s = queue_session(1);
    {
        let p = std::sync::Arc::make_mut(&mut s.project);
        p.render_queue[0].status = RenderStatus::Done;
    }
    let name = s.project.render_queue[0].output.name.clone();
    let mut h = maximized(s, 1600.0, 1000.0);
    let track = rect_of(&h, "renderQueue.item.1.bitrate");
    let y = track.center().y;
    // On a log scale from 1 to 200 Mbps.
    let at = |mbps: f64| track.min.x + track.width() * ((mbps.ln() / 200f64.ln()) as f32);
    let (from, to) = (pos2(at(5.0), y), pos2(at(40.0), y));
    h.input_mut().events.push(Event::PointerMoved(from));
    h.input_mut().events.push(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    let before = std::sync::Arc::as_ptr(&h.state().session.project);
    for k in 1..=8 {
        h.input_mut().events.push(Event::PointerMoved(from + (to - from) * (k as f32 / 8.0)));
        h.step();
    }
    assert!(std::ptr::eq(before, std::sync::Arc::as_ptr(&h.state().session.project)), "nothing dispatched during the drag");
    assert!(h.state().session.project.render_queue[0].output.bitrate_auto);
    h.input_mut().events.push(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    let it = &h.state().session.project.render_queue[0];
    assert_eq!(it.output.bitrate_kbps, 40_000);
    assert!(!it.output.bitrate_auto, "a slider change turns Auto off");
    assert_eq!(it.status, RenderStatus::Queued, "a finished item edited goes back to Queued");
    assert_eq!(it.output.name, "Custom");
    assert!(h.state_mut().session.undo());
    let it = &h.state().session.project.render_queue[0];
    assert!(it.output.bitrate_auto, "one undo step");
    assert_eq!(it.status, RenderStatus::Done);
    assert_eq!(it.output.name, name);
}

/// Item 3: the number beside the slider takes the engine's whole range (past the slider's ends) and
/// clamps what is outside it; the Auto box shows Auto's value and goes back to it.
#[test]
fn the_typed_bitrate_is_clamped_to_the_engines_range() {
    let s = queue_session(1);
    let mut h = maximized(s, 1600.0, 1000.0);
    let label = h.state().auto.find("renderQueue.item.1.bitrate.value").unwrap().label.parse::<f64>().unwrap();
    // Hollistic: H.264 Auto at 1080p24: 12 Mbps × (24 / 30) ^ log2 1.5.
    assert!((label - 10.532).abs() < 0.01, "on Auto it shows what Auto picked: {label}");
    let om = |h: &Harness<'_, EffectcraftApp>| h.state().session.project.render_queue[0].output.clone();
    type_into(&mut h, "renderQueue.item.1.bitrate.value", "350");
    assert_eq!((om(&h).bitrate_kbps, om(&h).bitrate_auto), (350_000, false), "past the slider's end");
    type_into(&mut h, "renderQueue.item.1.bitrate.value", "9000");
    assert_eq!(om(&h).bitrate_kbps, 500_000);
    type_into(&mut h, "renderQueue.item.1.bitrate.value", "0.001");
    assert_eq!(om(&h).bitrate_kbps, 50);
    assert!(h.state_mut().session.undo());
    assert_eq!(om(&h).bitrate_kbps, 500_000, "undo restores it");
    h.run_steps(3);
    let auto = center(&h, "renderQueue.item.1.bitrate.auto");
    click_at(&mut h, auto);
    assert!(om(&h).bitrate_auto, "the box turns Auto on");
    h.run_steps(2);
    click_at(&mut h, auto);
    assert_eq!((om(&h).bitrate_auto, om(&h).bitrate_kbps), (false, 10_532), "and off, from the value Auto picked");
}

/// Item 2: the Video section follows the format; HEVC / AV1's rate control swaps Bitrate and Quality,
/// and a setting another one turns off is greyed (no effect), not gone.
#[test]
fn a_format_change_swaps_the_video_section() {
    let s = queue_session(1);
    let mut h = maximized(s, 1600.0, 1200.0);
    let id = |k: &str| format!("renderQueue.item.1.{k}");
    let shows = |h: &Harness<'_, EffectcraftApp>, keys: &[&str]| keys.iter().filter(|k| shown(h, &id(k))).map(|k| k.to_string()).collect::<Vec<_>>();
    let all = [
        "encoder",
        "bitrate",
        "quality",
        "keyframes",
        "profile",
        "level",
        "rateControl",
        "proresProfile",
        "webmCodec",
        "channels",
        "color",
        "loop",
        "skipExisting",
        "chapters",
        "audioChannels",
        "resolution",
        "renderQuality",
    ];
    let set = |h: &mut Harness<'_, EffectcraftApp>, p: serde_json::Value| {
        let mut p = p;
        p["index"] = json!(1);
        h.state_mut().session.execute("renderQueue.setOutputModule", p).unwrap();
        h.run_steps(3);
    };
    assert_eq!(
        shows(&h, &all),
        ["encoder", "bitrate", "channels", "chapters", "audioChannels", "resolution", "renderQuality"],
        "H.264 has no rate control, profile, level or key frames"
    );
    set(&mut h, json!({"format": "hevc", "rateControl": "bitrate"}));
    assert_eq!(shows(&h, &all[..7]), ["encoder", "bitrate", "keyframes", "profile", "level", "rateControl"]);
    set(&mut h, json!({"rateControl": "quality"}));
    assert_eq!(
        shows(&h, &all[..7]),
        ["encoder", "quality", "keyframes", "profile", "level", "rateControl"],
        "the slider shows only in the Bitrate rate control"
    );
    set(&mut h, json!({"format": "prores"}));
    assert_eq!(shows(&h, &all[..12]), ["proresProfile", "channels", "color"]);
    set(&mut h, json!({"format": "webm", "webmCodec": "vp9"}));
    assert_eq!(shows(&h, &all[..9]), ["quality", "keyframes", "rateControl", "webmCodec"]);
    assert!(shown(&h, &id("opusBitrate")) && shown(&h, &id("opusTuning")));
    set(&mut h, json!({"webmBitrate": true}));
    assert!(shown(&h, &id("bitrate")) && !shown(&h, &id("quality")) && !shown(&h, &id("bitrate.auto")), "WebM's target bitrate has no Auto");
    type_into(&mut h, &id("bitrate.value"), "12");
    assert_eq!(h.state().session.project.render_queue[0].output.bitrate_kbps, 12_000);
    set(&mut h, json!({"format": "png"}));
    assert_eq!(shows(&h, &all), ["channels", "color", "skipExisting", "resolution", "renderQuality"]);
    assert!(!shown(&h, &id("sampleRate")));
    set(&mut h, json!({"format": "gif"}));
    assert!(shown(&h, &id("loop")));
    set(&mut h, json!({"format": "wav"}));
    assert_eq!(shows(&h, &all), ["audioChannels"], "audio only: no picture settings");
    // Greyed: Color until the channels have alpha.
    set(&mut h, json!({"format": "prores", "channels": "rgb"}));
    let before = h.state().session.project.render_queue[0].output.alpha_mode;
    let color = center(&h, &id("color"));
    click_at(&mut h, color);
    assert_eq!(h.state().session.project.render_queue[0].output.alpha_mode, before);
    assert!(h.query_by_label_contains("Premultiplied (Matted)").is_none(), "a greyed dropdown doesn't open");
}

/// Item 7: at the panel's narrow and wide sizes, with several items open, no two controls overlap,
/// nothing runs out of the panel and each item starts below the settings of the one before.
#[test]
fn the_settings_fit_at_narrow_and_wide_sizes() {
    for w in [480.0, 760.0, 1000.0, 1600.0, 2400.0] {
        let mut s = queue_session(0);
        for p in [
            json!({"format": "h264"}),
            json!({"format": "webm", "webmBitrate": true}),
            json!({"format": "prores", "channels": "rgba"}),
            json!({"format": "png"}),
        ] {
            let mut p = p;
            p["comp"] = json!("C");
            s.execute("renderQueue.add", p).unwrap();
        }
        let ids: Vec<u64> = s.project.render_queue.iter().map(|i| i.id).collect();
        let mut app = Some(EffectcraftApp::new(s));
        let mut h = Harness::builder().with_size(egui::vec2(w, 6000.0)).build_eframe(|_| app.take().expect("app"));
        h.ctx.data_mut(|d| d.insert_temp(egui::Id::unique("rq-ui"), (ids, None::<u64>)));
        h.state_mut().show_panel(PanelKind::RenderQueue);
        h.state_mut().ui.maximized = Some(PanelKind::RenderQueue);
        h.run_steps(4);
        let list = rect_of(&h, "renderQueue.drop");
        let mut bottom = 0.0f32;
        for n in 1..=4 {
            let prefix = format!("renderQueue.item.{n}.");
            let row = rect_of(&h, &format!("{prefix}row"));
            assert!(row.min.y >= bottom - 0.5, "{w}: item {n} starts below the one before");
            let area = rect_of(&h, &format!("{prefix}settings"));
            assert!(area.min.y >= row.max.y - 0.5);
            bottom = area.max.y;
            let controls: Vec<(String, egui::Rect)> = h
                .state()
                .auto
                .query(&prefix)
                .into_iter()
                .filter(|e| !["row", "twirl", "render", "status", "settings", "notes", "warning"].contains(&e.id.trim_start_matches(&prefix)))
                .map(|e| (e.id.clone(), egui::Rect::from_min_size(pos2(e.rect[0], e.rect[1]), egui::vec2(e.rect[2], e.rect[3]))))
                .collect();
            assert!(controls.len() > 15, "{w}: item {n} has controls");
            for (k, (id, r)) in controls.iter().enumerate() {
                assert!(r.min.x >= list.min.x && r.max.x <= list.max.x - 6.0, "{w}: {id} {r:?} runs out of {list:?}");
                assert!(r.min.y >= area.min.y && r.max.y <= area.max.y, "{w}: {id} {r:?} runs out of {area:?}");
                for (other, q) in &controls[k + 1..] {
                    assert!(!r.shrink(1.0).intersects(q.shrink(1.0)), "{w}: {id} {r:?} overlaps {other} {q:?}");
                }
            }
        }
    }
}

/// Item 8: an open panel doesn't rebuild its model (measure the comp, list the templates) per frame;
/// an edit rebuilds it once.
#[test]
fn an_open_panel_rebuilds_only_when_the_project_changes() {
    let s = queue_session(1);
    let mut h = maximized(s, 1600.0, 1000.0);
    let builds = |h: &Harness<'_, EffectcraftApp>| h.ctx.data(|d| d.get_temp::<u64>(egui::Id::unique("rq-settings-builds"))).unwrap_or(0);
    let start = builds(&h);
    assert!(start >= 1);
    h.run_steps(10);
    assert_eq!(builds(&h), start, "no rebuild per frame");
    h.state_mut().session.execute("renderQueue.setOutputModule", json!({"index": 1, "bitrate": 12_000})).unwrap();
    h.run_steps(5);
    assert_eq!(builds(&h), start + 1, "one rebuild for the edit");
    assert!(h.state().auto.find("renderQueue.item.1.bitrate.value").is_some_and(|e| e.label == "12"), "the row shows the new value");
}

/// Item 7: sections collapse and the summary line says what's written and, when knowable, its size.
#[test]
fn sections_collapse_and_the_summary_estimates_the_size() {
    let mut s = queue_session(1);
    s.execute("renderQueue.setOutputModule", json!({"index": 1, "bitrate": 40_000, "audio": "off"})).unwrap();
    s.execute("renderQueue.setRenderSettings", json!({"index": 1, "timeSpan": "comp"})).unwrap();
    let mut h = maximized(s, 1600.0, 1000.0);
    let summary = |h: &Harness<'_, EffectcraftApp>| h.state().auto.find("renderQueue.item.1.summary").unwrap().label.clone();
    assert!(summary(&h).contains("1920×1080 · 24 fps · 240 frames · 10.00 s"), "{}", summary(&h));
    assert!(summary(&h).ends_with("≈ 50.0 MB"), "40 Mbps × 10 s: {}", summary(&h));
    h.state_mut().session.execute("renderQueue.setOutputModule", json!({"index": 1, "format": "prores"})).unwrap();
    h.run_steps(3);
    assert!(!summary(&h).contains('≈'), "no number for ProRes, never a guess: {}", summary(&h));
    let head = center(&h, "renderQueue.item.1.section.video");
    assert!(shown(&h, "renderQueue.item.1.proresProfile"));
    click_at(&mut h, head);
    h.run_steps(2);
    assert!(!shown(&h, "renderQueue.item.1.proresProfile"), "the section closed");
    assert!(shown(&h, "renderQueue.item.1.resolution"), "the others stay");
}

/// An exporter that holds a render open until told to finish, and writes every format.
struct HeldExporter(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl effectcraft_engine::render_queue::Exporter for HeldExporter {
    fn formats(&self) -> Vec<OutputFormat> {
        OutputFormat::ALL.to_vec()
    }
    fn export(
        &self,
        job: &effectcraft_engine::render_queue::ExportJob,
        progress: &mut dyn FnMut(u64, u64) -> bool,
    ) -> Result<effectcraft_engine::render_queue::ExportResult, String> {
        while !self.0.load(std::sync::atomic::Ordering::Relaxed) {
            if !progress(0, 10) {
                return Err("cancelled".into());
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        Ok(effectcraft_engine::render_queue::ExportResult { path: job.path.to_string(), frames: 10, ..Default::default() })
    }
}

/// Item 7: while the queue renders the panel is read-only (the twirl still works); with an exporter
/// the Format dropdown lists its formats and picking one swaps the Video section.
#[test]
fn the_settings_are_read_only_while_rendering() {
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut s = queue_session(1);
    s.exporter = Some(std::sync::Arc::new(HeldExporter(done.clone())));
    s.execute("renderQueue.setOutputModule", json!({"index": 1, "bitrate": 10_000})).unwrap();
    let mut h = maximized(s, 1600.0, 1000.0);
    // Idle: the dropdown works.
    let dd = center(&h, "renderQueue.item.1.format");
    click_at(&mut h, dd);
    let entry = h.query_by_label_contains("ProRes").expect("the ProRes entry").rect();
    click_at(&mut h, entry.center());
    h.run_steps(2);
    assert_eq!(h.state().session.project.render_queue[0].output.format, OutputFormat::ProRes);
    assert!(shown(&h, "renderQueue.item.1.proresProfile") && !shown(&h, "renderQueue.item.1.bitrate"));
    h.state_mut().session.execute("renderQueue.setOutputModule", json!({"index": 1, "format": "h264"})).unwrap();
    h.run_steps(3);

    h.state_mut().session.execute("renderQueue.render", json!({"wait": false})).unwrap();
    h.run_steps(3);
    assert!(h.state().session.is_rendering());
    click_at(&mut h, dd);
    assert!(h.query_by_label_contains("ProRes").is_none(), "the dropdown doesn't open");
    let track = rect_of(&h, "renderQueue.item.1.bitrate");
    click_at(&mut h, track.left_center() + egui::vec2(track.width() / 2.0, 0.0));
    assert_eq!(h.state().session.project.render_queue[0].output.bitrate_kbps, 10_000, "the slider doesn't move");
    let tw = center(&h, "renderQueue.item.1.twirl");
    click_at(&mut h, tw);
    h.run_steps(2);
    assert!(!shown(&h, "renderQueue.item.1.settings"), "the twirl still works");
    done.store(true, std::sync::atomic::Ordering::Relaxed);
    for _ in 0..200 {
        h.step();
        if !h.state().session.is_rendering() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(!h.state().session.is_rendering());
}

/// A number clicked and left as it was isn't an edit. Its text is the value rounded to
/// its decimals, so sending it back turned Auto off, moved a fixed bitrate and pinned the comp's rate.
#[test]
fn a_number_left_as_it_was_changes_nothing() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "C", "width": 1920, "height": 1080, "frameRate": 29.97, "duration": 10})).unwrap();
    s.execute("renderQueue.add", json!({"comp": "C"})).unwrap();
    let mut h = maximized(s, 1600.0, 1000.0);
    let leave = |h: &mut Harness<'_, EffectcraftApp>, id: &str| {
        let at = center(h, id);
        click_at(h, at);
        h.input_mut().events.push(Event::Key { key: egui::Key::Enter, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
        h.run_steps(3);
    };
    let before = std::sync::Arc::as_ptr(&h.state().session.project);
    leave(&mut h, "renderQueue.item.1.bitrate.value");
    leave(&mut h, "renderQueue.item.1.frameRate.value");
    assert!(std::ptr::eq(before, std::sync::Arc::as_ptr(&h.state().session.project)), "nothing dispatched");
    let auto = center(&h, "renderQueue.item.1.bitrate.auto");
    click_at(&mut h, auto);
    let kbps = h.state().session.project.render_queue[0].output.bitrate_kbps;
    assert_eq!(kbps, 11_993, "Auto's value, more exact than the 12 shown");
    h.run_steps(2);
    leave(&mut h, "renderQueue.item.1.bitrate.value");
    assert_eq!(h.state().session.project.render_queue[0].output.bitrate_kbps, kbps);
}

/// Tab skips greyed numbers (one took the typing and could never give it back), and a
/// locked height (the width rules while the aspect is locked) takes no typing.
#[test]
fn greyed_numbers_take_no_typing() {
    let mut s = queue_session(1);
    s.execute("renderQueue.setOutputModule", json!({"index": 1, "resize": true})).unwrap();
    let item = s.project.render_queue[0].id;
    let mut h = maximized(s, 1600.0, 1000.0);
    let typing = |h: &Harness<'_, EffectcraftApp>, row: &'static str, param: &'static str| {
        h.ctx.data(|d| d.get_temp::<String>(egui::Id::unique(("rq-settings", item, row)).with(param).with("editing"))).is_some()
    };
    let key = |h: &mut Harness<'_, EffectcraftApp>, key: egui::Key| {
        h.input_mut().events.push(Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
        h.input_mut().events.push(Event::Key { key, physical_key: None, pressed: false, repeat: false, modifiers: Modifiers::NONE });
        h.run_steps(4);
    };
    let at = center(&h, "renderQueue.item.1.resizeSize.resizeWidth");
    click_at(&mut h, at);
    assert!(typing(&h, "resizeSize", "resizeWidth"), "the field took the click");
    h.run_steps(2);
    key(&mut h, egui::Key::Tab);
    assert!(!typing(&h, "resizeSize", "resizeWidth") && !typing(&h, "resizeSize", "resizeHeight"), "the locked height is no stop");
    // From the frame rate, forward past Start / End (greyed: Time Span isn't Custom).
    let at = center(&h, "renderQueue.item.1.frameRate.value");
    click_at(&mut h, at);
    assert!(typing(&h, "frameRate", "value"), "the field took the click");
    h.run_steps(2);
    key(&mut h, egui::Key::Tab);
    assert!(!typing(&h, "customSpan", "start") && !typing(&h, "customSpan", "end"), "greyed: no stop");
    assert!(typing(&h, "resizeSize", "resizeWidth"), "the next live number has the typing");
    key(&mut h, egui::Key::Escape);
    let height = |h: &Harness<'_, EffectcraftApp>| h.state().session.project.render_queue[0].output.resize.height;
    type_into(&mut h, "renderQueue.item.1.resizeSize.resizeHeight", "720");
    assert_eq!(height(&h), 1080, "the width rules");
    h.state_mut().session.execute("renderQueue.setOutputModule", json!({"index": 1, "resize": {"lockAspect": false}})).unwrap();
    h.run_steps(3);
    type_into(&mut h, "renderQueue.item.1.resizeSize.resizeHeight", "720");
    assert_eq!(height(&h), 720);
}

/// A greyed row says why under the pointer, over its label and over its control.
#[test]
fn a_greyed_row_says_why() {
    let s = queue_session(1);
    let mut h = maximized(s, 1600.0, 1000.0);
    let control = center(&h, "renderQueue.item.1.pulldown");
    let label = pos2(rect_of(&h, "renderQueue.item.1.pulldown").min.x - 40.0, control.y);
    for at in [control, label] {
        h.input_mut().events.push(Event::PointerMoved(at));
        h.run_steps(40);
        assert!(h.query_by_label_contains("Needs Field Render").is_some(), "at {at:?}");
        h.input_mut().events.push(Event::PointerMoved(pos2(5.0, 5.0)));
        h.run_steps(4);
    }
}
