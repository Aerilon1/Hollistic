//! The Footage panel as a trim window: its keys apply only while it has the focus,
//! frame / timecode fields, the buttons, File ▸ Import ▸ Import and Trim... and the "open the trim
//! window after importing video" setting. The footage is a generated 23.976 fps image sequence
//! (a project item with a length; no files), so nothing is decoded.

use std::sync::Arc;

use effectcraft_engine::commands::footage_marks::marked_frames;
use effectcraft_engine::project::{Footage, FootageKind, ItemId, ItemKind};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_engine::{Importer, Session};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use effectcraft_ui_egui::panels::trim_window;
use egui::{Event, Key, Modifiers};
use egui_kittest::Harness;
use serde_json::json;

const FPS: FrameRate = FrameRate { num: 24000, den: 1001 };
/// Frames of the generated sequence.
const FRAMES: i64 = 96;

fn sequence(path: &str) -> Footage {
    Footage {
        path: path.into(),
        kind: FootageKind::Sequence,
        width: 64,
        height: 36,
        frame_rate: FPS,
        duration: FPS.tick_of(FRAMES),
        has_video: true,
        codec: "PNG".into(),
        ..Default::default()
    }
}

/// A 30 fps "Main" comp whose only layer ("Box") starts at 2 s, and the 23.976 fps sequence "seq".
fn session() -> (Session, ItemId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    s.execute("layer.newSolid", json!({"name": "Box", "color": "#ff0000", "width": 40, "height": 40})).unwrap();
    let cid = s.active_comp_id().unwrap();
    s.edit("in point", None, |p, _| {
        if let Some(l) = p.comp_mut(cid).and_then(|c| c.layers.first_mut()) {
            l.in_point = Tick::from_seconds_f64(2.0);
        }
        Ok(())
    })
    .unwrap();
    let item = s
        .edit("add", None, |p, _| {
            Ok(p.add_item("seq", effectcraft_engine::color::Label::Lavender, None, ItemKind::Footage(sequence("/generated/seq_0001.png"))))
        })
        .unwrap();
    (s, item)
}

fn harness(s: Session) -> Harness<'static, EffectcraftApp> {
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(3);
    h
}

fn key(h: &mut Harness<'_, EffectcraftApp>, key: Key, modifiers: Modifiers) {
    h.input_mut().events.push(Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers });
    h.input_mut().events.push(Event::Key { key, physical_key: None, pressed: false, repeat: false, modifiers });
    h.run_steps(2);
}

fn click_id(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let [x, y, w, hh] = h.state().auto.find(id).unwrap_or_else(|| panic!("{id} is registered")).rect;
    let p = egui::pos2(x + w / 2.0, y + hh / 2.0);
    h.input_mut().events.push(Event::PointerMoved(p));
    h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

/// Open `item` in the Footage panel with the focus, and give the panel the whole window so its
/// rows are on screen.
fn open_maximized(h: &mut Harness<'_, EffectcraftApp>, item: ItemId) {
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "footage.open", json!({"item": item.0})).unwrap();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.maximizePanel", json!({"panel": "footage"})).unwrap();
    h.run_steps(4);
    h.state_mut().ui.focused = PanelKind::Footage;
}

fn marks(h: &Harness<'_, EffectcraftApp>, item: ItemId) -> Option<(i64, i64)> {
    match h.state().session.project.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) => marked_frames(f),
        _ => None,
    }
}

fn panel_frame(h: &Harness<'_, EffectcraftApp>) -> i64 {
    let v = h.state().session.state.footage_panel.clone().unwrap();
    FPS.frame_at(v.time)
}

fn comp_frame(h: &Harness<'_, EffectcraftApp>) -> i64 {
    let s = &h.state().session;
    s.active_comp().unwrap().frame_rate.frame_at(s.time())
}

fn box_in_point(h: &Harness<'_, EffectcraftApp>) -> Tick {
    h.state().session.active_comp().unwrap().layers[0].in_point
}

fn panel_item(h: &Harness<'_, EffectcraftApp>) -> Option<u64> {
    h.state().session.state.footage_panel.as_ref().map(|v| v.item.0)
}

// ---------------------------------------------------------------- keys

#[test]
fn the_footage_panels_keys_act_on_its_footage_only_while_it_has_the_focus() {
    let (s, item) = session();
    let mut h = harness(s);
    h.state_mut().session.execute("layer.select", json!({"layers": ["Box"]})).unwrap();
    h.state_mut().session.execute("time.set", json!({"frame": 5})).unwrap();
    open_maximized(&mut h, item);
    let in_point = box_in_point(&h);

    // I / O mark the panel's footage, not the layer; the comp's playhead stays.
    h.state_mut().session.execute("footage.setTime", json!({"frame": 12})).unwrap();
    key(&mut h, Key::I, Modifiers::NONE);
    assert_eq!(marks(&h, item), Some((12, FRAMES - 1)), "I sets the In mark at the panel's frame");
    assert_eq!(box_in_point(&h), in_point, "the layer's in point is untouched");
    assert_eq!(comp_frame(&h), 5, "so is the comp's time");
    h.state_mut().session.execute("footage.setTime", json!({"frame": 47})).unwrap();
    key(&mut h, Key::O, Modifiers::NONE);
    assert_eq!(marks(&h, item), Some((12, 47)), "O sets the Out mark");

    // Home / End go to the footage's start and end, not the comp's.
    key(&mut h, Key::Home, Modifiers::NONE);
    assert_eq!((panel_frame(&h), comp_frame(&h)), (0, 5), "Home: the footage start");
    key(&mut h, Key::End, Modifiers::NONE);
    assert_eq!((panel_frame(&h), comp_frame(&h)), (FRAMES - 1, 5), "End: the footage end");
    // Shift+I / Shift+O go to the marks.
    key(&mut h, Key::I, Modifiers::SHIFT);
    assert_eq!(panel_frame(&h), 12, "Shift+I: the In mark");
    key(&mut h, Key::O, Modifiers::SHIFT);
    assert_eq!(panel_frame(&h), 47, "Shift+O: the Out mark's last frame");

    // The arrows step the footage one frame, with Shift ten.
    key(&mut h, Key::ArrowRight, Modifiers::NONE);
    assert_eq!(panel_frame(&h), 48);
    key(&mut h, Key::ArrowLeft, Modifiers::SHIFT);
    assert_eq!(panel_frame(&h), 38);
    key(&mut h, Key::ArrowLeft, Modifiers::NONE);
    assert_eq!(panel_frame(&h), 37);
    key(&mut h, Key::ArrowRight, Modifiers::SHIFT);
    assert_eq!(panel_frame(&h), 47);
    assert_eq!(comp_frame(&h), 5, "the comp's playhead never moved");

    // Alt+X clears the marks.
    key(&mut h, Key::X, Modifiers::ALT);
    assert_eq!(marks(&h, item), None);
}

#[test]
fn the_same_keys_keep_their_global_meaning_in_the_timeline() {
    let (s, item) = session();
    let mut h = harness(s);
    h.state_mut().session.execute("layer.select", json!({"layers": ["Box"]})).unwrap();
    h.state_mut().session.execute("footage.open", json!({"item": item.0})).unwrap();
    h.state_mut().session.execute("footage.setIn", json!({"item": item.0, "frame": 20})).unwrap();
    h.state_mut().session.execute("footage.setTime", json!({"frame": 30})).unwrap();
    h.run_steps(3);
    // The Footage panel is open, but the Timeline has the focus.
    h.state_mut().ui.focused = PanelKind::Timeline;
    let in_point = box_in_point(&h);
    key(&mut h, Key::I, Modifiers::NONE);
    assert_eq!(comp_frame(&h), 60, "I goes to the selected layer's in point (2 s at 30 fps)");
    assert_eq!(box_in_point(&h), in_point);
    assert_eq!(marks(&h, item), Some((20, FRAMES - 1)), "the footage's marks are as they were");
    key(&mut h, Key::Home, Modifiers::NONE);
    assert_eq!((comp_frame(&h), panel_frame(&h)), (0, 30), "Home goes to the comp's start");
    key(&mut h, Key::ArrowRight, Modifiers::NONE);
    assert_eq!((comp_frame(&h), panel_frame(&h)), (1, 30), "the arrows step the comp");
    // Alt+X is the Footage panel's key: elsewhere it does nothing.
    key(&mut h, Key::X, Modifiers::ALT);
    assert_eq!(marks(&h, item), Some((20, FRAMES - 1)));
    // And back in the panel it does.
    h.state_mut().ui.focused = PanelKind::Footage;
    key(&mut h, Key::X, Modifiers::ALT);
    assert_eq!(marks(&h, item), None);
}

#[test]
fn shuttle_rates_and_frames_follow_the_edit_views_steps() {
    use trim_window::{frame_after, next_rate};
    // L again: 1×, 2×, 4×; J from forward restarts backwards; K stops.
    let mut r = 0;
    for want in [1, 2, 4, 4] {
        r = next_rate(r, "forward");
        assert_eq!(r, want);
    }
    assert_eq!(next_rate(4, "reverse"), -1);
    assert_eq!(next_rate(-1, "reverse"), -2);
    assert_eq!(next_rate(-2, "reverse"), -4);
    assert_eq!(next_rate(-4, "reverse"), -4);
    assert_eq!(next_rate(-4, "forward"), 1);
    assert_eq!(next_rate(2, "stop"), 0);
    // Whole frames from the wall clock: 23.976 fps, 1× / 2× / backwards.
    assert_eq!(frame_after(10, 1, 0.0, 23.976), 10);
    assert_eq!(frame_after(10, 1, 0.04, 23.976), 10, "not yet a whole frame");
    assert_eq!(frame_after(10, 1, 0.05, 23.976), 11);
    assert_eq!(frame_after(10, 1, 1.0, 23.976), 33);
    assert_eq!(frame_after(10, 2, 1.0, 23.976), 57);
    assert_eq!(frame_after(100, -1, 1.0, 23.976), 77);
    assert_eq!(frame_after(100, -4, 0.0, 23.976), 100);
}

#[test]
fn the_shuttle_plays_the_footage_in_whole_frames_and_k_stops_it() {
    let (s, item) = session();
    let mut h = harness(s);
    open_maximized(&mut h, item);
    h.state_mut().session.execute("footage.setTime", json!({"frame": 10})).unwrap();
    h.run_steps(2);
    key(&mut h, Key::L, Modifiers::NONE);
    assert!(trim_window::playing(&h.ctx), "L plays forward");
    let started = panel_frame(&h);
    std::thread::sleep(std::time::Duration::from_millis(400));
    h.run_steps(3);
    assert!(panel_frame(&h) > started, "the footage advanced: {} -> {}", started, panel_frame(&h));
    key(&mut h, Key::K, Modifiers::NONE);
    assert!(!trim_window::playing(&h.ctx), "K stops");
    let stopped = panel_frame(&h);
    std::thread::sleep(std::time::Duration::from_millis(150));
    h.run_steps(2);
    assert_eq!(panel_frame(&h), stopped, "and it stays");
    // J runs backwards from here, and a scrub elsewhere stops it.
    key(&mut h, Key::J, Modifiers::NONE);
    assert!(trim_window::playing(&h.ctx));
    h.state_mut().session.execute("footage.setTime", json!({"frame": 80})).unwrap();
    h.run_steps(3);
    assert!(!trim_window::playing(&h.ctx), "moving the time by hand ends the shuttle");
    assert_eq!(panel_frame(&h), 80);
}

// ---------------------------------------------------------------- fields and rows

#[test]
fn the_fields_jump_to_an_exact_frame_and_timecode_and_the_span_is_in_frames() {
    let (s, item) = session();
    let mut h = harness(s);
    open_maximized(&mut h, item);
    // The rows are on screen: strip, both fields, the buttons.
    for id in [
        "footage.strip",
        "footage.frameField",
        "footage.timecodeField",
        "footage.clearInOut",
        "footage.addToComp",
        "footage.newComp",
        "footage.makeSubclip",
        "footage.importWhole",
    ] {
        assert!(h.state().auto.find(id).is_some(), "{id} is registered");
    }
    // Typing frame 37 lands on frame 37 of the 23.976 file; +/- are relative.
    trim_window::commit_frame(h.state_mut(), "37").unwrap();
    assert_eq!(panel_frame(&h), 37);
    trim_window::commit_frame(h.state_mut(), "+3").unwrap();
    assert_eq!(panel_frame(&h), 40);
    trim_window::commit_frame(h.state_mut(), "-40").unwrap();
    assert_eq!(panel_frame(&h), 0);
    assert!(trim_window::commit_frame(h.state_mut(), "soon").is_err());
    // A timecode at the file's rate (24ths).
    trim_window::commit_timecode(h.state_mut(), "0:00:02:05").unwrap();
    assert_eq!(panel_frame(&h), 53);
    assert!(trim_window::commit_timecode(h.state_mut(), "later").is_err());
    // In at 12 and Out at 47 make 36 frames.
    h.state_mut().session.execute("footage.setIn", json!({"item": item.0, "frame": 12})).unwrap();
    h.state_mut().session.execute("footage.setOut", json!({"item": item.0, "frame": 47})).unwrap();
    let view = h.state().session.state.footage_panel.clone().unwrap();
    let (a, b) = trim_window::marked_frames(&view, FPS, FRAMES - 1);
    assert_eq!((a, b, b - a + 1), (12, 47, 36));
    // Unmarked: the whole file.
    h.state_mut().session.execute("footage.clearInOut", json!({})).unwrap();
    let view = h.state().session.state.footage_panel.clone().unwrap();
    assert_eq!(trim_window::marked_frames(&view, FPS, FRAMES - 1), (0, FRAMES - 1));
}

#[test]
fn each_button_runs_its_command_with_the_marks() {
    let (s, item) = session();
    let mut h = harness(s);
    open_maximized(&mut h, item);
    h.state_mut().session.execute("footage.setIn", json!({"item": item.0, "frame": 12})).unwrap();
    h.state_mut().session.execute("footage.setOut", json!({"item": item.0, "frame": 47})).unwrap();
    h.run_steps(2);

    // Add to Composition: a layer as long as the marked range (36 frames of 23.976 = 1.5 s at 30 fps).
    let layers = h.state().session.active_comp().unwrap().layers.len();
    click_id(&mut h, "footage.addToComp");
    let comp = h.state().session.active_comp().unwrap().clone();
    assert_eq!(comp.layers.len(), layers + 1, "{}", h.state().ui.status);
    let l = comp.layers.iter().find(|l| l.source.item() == Some(item)).expect("a layer of the footage");
    assert!(((l.out_point - l.in_point).seconds() - 1.5).abs() < 0.04, "{:?}", l.out_point - l.in_point);
    assert_eq!(FPS.frame_at(l.layer_time(l.in_point)), 12, "it starts at the In mark");

    // New Composition: a comp as long as the range.
    let comps = h.state().session.project.comps().count();
    click_id(&mut h, "footage.newComp");
    assert_eq!(h.state().session.project.comps().count(), comps + 1, "{}", h.state().ui.status);
    let newest = h.state().session.project.comps().max_by_key(|(id, _)| id.0).map(|(_, c)| c.duration);
    assert_eq!(newest, Some(FPS.tick_of(36)));

    // Make Subclip: a footage item of its own that keeps the marks. (the Footage panel shares
    // the viewer's frame, where the new comp came to the front: bring it back.)
    open_maximized(&mut h, item);
    let items = h.state().session.project.items.len();
    click_id(&mut h, "footage.makeSubclip");
    // Through its name prompt (OK keeps the offered name).
    click_id(&mut h, "form.ok");
    assert_eq!(h.state().session.project.items.len(), items + 1, "{}", h.state().ui.status);
    let sub = h.state().session.project.items.values().find(|i| i.name.starts_with("seq [")).expect("the subclip").id;
    assert_eq!(marks(&h, sub), Some((12, 47)));

    // Import Whole Clip: the marks go and the window closes.
    click_id(&mut h, "footage.importWhole");
    assert_eq!(marks(&h, item), None);
    assert!(h.state().session.state.footage_panel.is_none());
}

// ---------------------------------------------------------------- Import and Trim

/// Reports every file as a 4 s (96 frames), 23.976 fps movie named after the file.
struct Probe;
impl Importer for Probe {
    fn probe(&self, path: &str) -> Result<Footage, String> {
        // Opaque: Interpret Unlabeled Alpha As = Ask User would open the Interpret Footage form over the window.
        Ok(Footage { kind: FootageKind::Video, codec: "SYN".into(), alpha: effectcraft_engine::project::AlphaMode::Ignore, ..sequence(path) })
    }
}

fn importing() -> Harness<'static, EffectcraftApp> {
    let mut s = Session { importer: Some(Arc::new(Probe)), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    harness(s)
}

fn item_named(h: &Harness<'_, EffectcraftApp>, name: &str) -> u64 {
    h.state().session.project.find_by_name(name).unwrap_or_else(|| panic!("no item {name}")).id.0
}

#[test]
fn import_and_trim_opens_each_clip_in_turn_and_skip_the_rest_ends_it() {
    let mut h = importing();
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "file.importAndTrim", json!({"paths": ["/media/a.mov", "/media/b.mov", "/media/c.mov"]})).unwrap();
    h.run_steps(3);
    let (a, b, c) = (item_named(&h, "a.mov"), item_named(&h, "b.mov"), item_named(&h, "c.mov"));
    assert_eq!(panel_item(&h), Some(a), "the first clip opens in the Footage panel");
    assert_eq!(trim_window::queue(&h.ctx).next.iter().copied().collect::<Vec<_>>(), [b, c]);
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.maximizePanel", json!({"panel": "footage"})).unwrap();
    h.run_steps(4);
    // Done with a (Import Whole Clip): the second opens.
    click_id(&mut h, "footage.importWhole");
    h.run_steps(2);
    assert_eq!(panel_item(&h), Some(b), "the window opens a second time");
    // Skip the rest: c never opens, b stays.
    click_id(&mut h, "footage.skipRest");
    h.run_steps(2);
    assert_eq!(panel_item(&h), Some(b));
    let q = trim_window::queue(&h.ctx);
    assert!(q.next.is_empty() && q.waiting.is_empty(), "{q:?}");
    click_id(&mut h, "footage.importWhole");
    h.run_steps(3);
    assert_eq!(panel_item(&h), None, "nothing follows");
    assert_ne!(Some(c), panel_item(&h));
}

#[test]
fn a_background_import_opens_the_window_when_its_items_exist() {
    let mut h = importing();
    let ctx = h.ctx.clone();
    let r = effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "file.importAndTrim", json!({"paths": ["/media/long.mov"], "background": true})).unwrap();
    assert!(r["job"].is_string(), "{r}");
    for _ in 0..200 {
        h.step();
        if panel_item(&h).is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(panel_item(&h), Some(item_named(&h, "long.mov")));
}

#[test]
fn settings_decide_whether_a_plain_import_opens_the_trim_window() {
    let mut h = importing();
    let ctx = h.ctx.clone();
    // Off (the default): nothing opens.
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "file.import", json!({"paths": ["/media/a.mov"]})).unwrap();
    h.run_steps(3);
    assert_eq!(panel_item(&h), None);
    // Clips longer than 60 s: a 4 s clip stays out, then in with a 2 s threshold.
    h.state_mut().session.execute("prefs.set", json!({"key": "import.openTrimWindow", "value": "longer"})).unwrap();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "file.import", json!({"paths": ["/media/b.mov"]})).unwrap();
    h.run_steps(3);
    assert_eq!(panel_item(&h), None, "4 s is not longer than 60 s");
    h.state_mut().session.execute("prefs.set", json!({"key": "import.trimLongerThan", "value": 2})).unwrap();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "file.import", json!({"paths": ["/media/c.mov"]})).unwrap();
    h.run_steps(3);
    assert_eq!(panel_item(&h), Some(item_named(&h, "c.mov")));
    // Always: even a short one.
    h.state_mut().session.execute("footage.close", json!({})).unwrap();
    // A frame ends the queue that opened the closed window (it would drop what an import queues at once).
    h.run_steps(2);
    h.state_mut().session.execute("prefs.set", json!({"key": "import.trimLongerThan", "value": 600})).unwrap();
    h.state_mut().session.execute("prefs.set", json!({"key": "import.openTrimWindow", "value": "always"})).unwrap();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "file.import", json!({"paths": ["/media/d.mov"]})).unwrap();
    h.run_steps(3);
    assert_eq!(panel_item(&h), Some(item_named(&h, "d.mov")));
}

#[test]
fn the_menus_and_settings_carry_the_trim_window_rows() {
    let entries = effectcraft_engine::menus::entries();
    let at = |command: &str| entries.iter().find(|(_, e)| e.command == command).map(|(path, e)| (path.join(" > "), e.label.clone()));
    assert_eq!(at("file.importAndTrim"), Some(("File > Import".into(), "Import and Trim...".into())));
    assert_eq!(at("footage.open"), Some(("File".into(), "Trim...".into())));
    assert_eq!(at("footage.makeSubclip"), Some(("File".into(), "Make Subclip".into())));
    // The Import page offers the pref beside Automatically Reload Footage.
    use effectcraft_engine::prefs::{Item, Kind, pages};
    let page = pages().into_iter().find(|p| p.id == "import").expect("the Import page");
    let keys: Vec<&str> = page.items.iter().filter_map(|i| if let Item::Setting { key, .. } = i { Some(*key) } else { None }).collect();
    assert!(keys.contains(&"import.autoReloadFootage") && keys.contains(&"import.openTrimWindow") && keys.contains(&"import.trimLongerThan"), "{keys:?}");
    let choices = page.items.iter().find_map(|i| match i {
        Item::Setting { key, kind: Kind::Choice(c), .. } if *key == "import.openTrimWindow" => Some(c.iter().map(|(l, v)| (*l, *v)).collect::<Vec<_>>()),
        _ => None,
    });
    assert_eq!(choices, Some(vec![("Off", "off"), ("Clips longer than", "longer"), ("Always", "always")]));
}

// ---------------------------------------------------------------- the Footage scope

/// Rebinding Footage ▸ Set In to Q makes Q set the mark with the Footage panel focused, I no longer
/// does there, and I keeps its global meaning (the layer's in point) elsewhere.
#[test]
fn rebinding_set_in_in_the_footage_scope_leaves_the_global_i_alone() {
    let (s, item) = session();
    let mut h = harness(s);
    h.state_mut().session.execute("layer.select", json!({"layers": ["Box"]})).unwrap();
    open_maximized(&mut h, item);
    h.state_mut().session.execute("shortcuts.set", json!({"command": "Footage: footage.setIn", "keys": ["Q"]})).unwrap();
    h.run_steps(2);
    h.state_mut().session.execute("footage.setTime", json!({"frame": 12})).unwrap();
    key(&mut h, Key::I, Modifiers::NONE);
    assert_eq!(marks(&h, item), None, "I no longer marks in the Footage panel");
    assert_eq!(comp_frame(&h), 0, "and it does not go to the layer either");
    key(&mut h, Key::Q, Modifiers::NONE);
    assert_eq!(marks(&h, item), Some((12, FRAMES - 1)), "Q sets the In mark");
    // Elsewhere: Q does nothing, I still goes to the layer's in point.
    h.state_mut().ui.focused = PanelKind::Timeline;
    h.state_mut().session.execute("footage.setTime", json!({"frame": 30})).unwrap();
    key(&mut h, Key::Q, Modifiers::NONE);
    assert_eq!(marks(&h, item), Some((12, FRAMES - 1)));
    key(&mut h, Key::I, Modifiers::NONE);
    assert_eq!(comp_frame(&h), 60, "I is still Go to Layer In Point");
}

/// Space plays and pauses the footage (not the comp preview) while the Footage panel
/// has the focus; K held + L steps a frame forward, K held + J a frame back.
#[test]
fn space_and_a_held_k_work_in_the_footage_panel() {
    let (s, item) = session();
    let mut h = harness(s);
    open_maximized(&mut h, item);
    h.state_mut().session.execute("footage.setTime", json!({"frame": 10})).unwrap();
    h.run_steps(2);
    key(&mut h, Key::Space, Modifiers::NONE);
    assert!(trim_window::playing(&h.ctx), "Space plays the footage");
    assert!(!h.state().playback.playing, "the comp preview stays stopped");
    key(&mut h, Key::Space, Modifiers::NONE);
    assert!(!trim_window::playing(&h.ctx), "Space pauses it");
    assert!(!h.state().playback.playing);
    // K held + L / J: one frame.
    h.state_mut().session.execute("footage.setTime", json!({"frame": 20})).unwrap();
    h.run_steps(2);
    h.event(Event::Key { key: Key::K, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.step();
    key(&mut h, Key::L, Modifiers::NONE);
    assert_eq!(panel_frame(&h), 21, "K held + L steps a frame on");
    key(&mut h, Key::J, Modifiers::NONE);
    key(&mut h, Key::J, Modifiers::NONE);
    assert_eq!(panel_frame(&h), 19, "K held + J steps back");
    h.event(Event::Key { key: Key::K, physical_key: None, pressed: false, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
    assert!(!trim_window::playing(&h.ctx), "nothing is playing");
    // Elsewhere Space is still the comp preview.
    h.state_mut().ui.focused = PanelKind::Timeline;
    key(&mut h, Key::Space, Modifiers::NONE);
    assert!(!trim_window::playing(&h.ctx));
    assert!(h.state().playback.playing, "Space plays the comp preview outside the Footage panel");
}

/// With the Footage panel focused each routed row of the scope is what `trim_window::keys`
/// does for the first global command it mirrors, and `target` says nothing outside the panel.
#[test]
fn every_footage_row_is_what_the_panel_does_for_its_mirror() {
    use effectcraft_engine::shortcuts::binding_key;
    use effectcraft_engine::shortcuts_edit::{FOOTAGE_SCOPE, ROWS};
    let (s, item) = session();
    let mut h = harness(s);
    open_maximized(&mut h, item);
    for r in ROWS.iter().filter(|r| r.scope == FOOTAGE_SCOPE && r.routed) {
        let got = trim_window::target(h.state(), r.mirrors[0], &json!({}));
        let want = binding_key(r.command, &r.params_value());
        assert_eq!(got.map(|(to, p)| binding_key(to, &p)), Some(want), "{} -> {} {}", r.mirrors[0], r.command, r.params);
    }
    h.state_mut().ui.focused = PanelKind::Timeline;
    assert!(trim_window::target(h.state(), "time.layerIn", &json!({})).is_none());
}
