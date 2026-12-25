//! The Curves panel (Window ▸ Curves, egui_kittest).
//!
//! Its Ease tab (the former Curve Editor panel): opened by command and menu, handle
//! drags ease the selected keys live in one undo step, presets and Read, copy / paste of
//! cubic-bezier / linear() / GSAP, user presets, scope, links from the Graph Editor and Effect
//! Controls. These open the panel and switch to the Ease tab (`harness`).
//!
//! Its Graph tab, in a sequence's Edit view (the end of the file): opened from
//! Window ▸ Curves, Shift+F3, the Inspector's ease thumbnail, Edit Speed Curve and the clip menu;
//! dragging a Bezier handle sets the key's ease, a time-remap key is edited, value / speed switch,
//! and the key menu works there as in the layer timeline's graph.

#[allow(unused_imports)]
use crate::common::DockTest as _;
use effectcraft_engine::Session;
use effectcraft_engine::project::LayerId;
use effectcraft_keyframe::curve::{self, Bezier};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
#[allow(unused_imports)]
use effectcraft_ui_egui::dock::WorkspaceExt as _;
use effectcraft_ui_egui::panels::curve_editor;
use effectcraft_ui_egui::panels::curves::CurvesTab;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT as _, Queryable as _};
use serde_json::{Value, json};

/// A 4 s comp with a Box layer whose Opacity has keys at 0, 1 and 2 s; the first pair selected.
fn harness() -> (Harness<'static, EffectcraftApp>, LayerId, u64) {
    let mut s = Session { config: Some(std::sync::Arc::new(effectcraft_engine::config::MemoryConfig::default())), ..Default::default() };
    s.execute("comp.new", json!({"name": "Curves", "width": 320, "height": 180, "frameRate": 30, "duration": 4})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    s.execute("layer.newSolid", json!({"name": "Box", "color": "#e04020", "width": 80, "height": 80})).unwrap();
    let id = s.active_comp().unwrap().layers[0].id;
    for (t, v) in [(0.0, 0.0), (1.0, 100.0), (2.0, 20.0)] {
        s.execute("prop.addKey", json!({"layer": id.0, "path": "transform/opacity", "time": t, "value": v})).unwrap();
    }
    let uid = s.active_comp().unwrap().layer(id).unwrap().props.prop("transform/opacity").unwrap().uid;
    s.execute("layer.select", json!({"layers": [id.0]})).unwrap();
    s.execute("keys.select", json!({"keys": [{"layer": id.0, "prop": uid, "time": 0.0}, {"layer": id.0, "prop": uid, "time": 1.0}]})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1680.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(3);
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "curveEditor"})).unwrap();
    h.state_mut().ui.maximized = Some(PanelKind::CurveEditor);
    h.run_steps(4);
    // The panel opens on its Graph tab; these tests are about the Ease tab.
    click(&mut h, "curves.tab.ease");
    assert_eq!(h.state().ui.curves.tab, CurvesTab::Ease);
    (h, id, uid)
}

fn centre(h: &Harness<'_, EffectcraftApp>, id: &str) -> Pos2 {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0)
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn click_at(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let at = centre(h, id);
    click_at(h, at);
}

/// Show a tab of the side column (`presets`, the default, or `advanced`).
fn tab(h: &mut Harness<'_, EffectcraftApp>, name: &str) {
    click(h, &format!("curveEditor.tab.{name}"));
}

fn press(h: &mut Harness<'_, EffectcraftApp>, key: egui::Key) {
    h.event(Event::Key { key, physical_key: Some(key), pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::Key { key, physical_key: Some(key), pressed: false, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

/// The ease of the first pair as `curves.read` reports it.
fn read(h: &mut Harness<'_, EffectcraftApp>) -> Value {
    h.state_mut().session.execute("curves.read", json!({})).unwrap()
}

/// The curve two Linear keys read back as: each side plays at one sixth (`LINEAR_SIDE_INFLUENCE`).
const LINEAR_KEYS: Bezier = [1.0 / 6.0, 1.0 / 6.0, 5.0 / 6.0, 5.0 / 6.0];

fn bezier(h: &mut Harness<'_, EffectcraftApp>) -> Bezier {
    serde_json::from_value(read(h)["bezier"].clone()).expect("a bezier")
}

fn near(a: Bezier, b: Bezier, tol: f64) -> bool {
    a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() <= tol)
}

fn apply_curves(h: &Harness<'_, EffectcraftApp>) -> usize {
    h.state().session.history.undo.iter().filter(|(l, _)| l == "Apply Curve").count()
}

/// Press at `from`, move to `to` in steps, release; returns the project revisions seen mid-drag.
fn drag(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2, modifiers: Modifiers) -> Vec<u64> {
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::ModifiersChanged(modifiers));
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers });
    h.step();
    let mut revisions = vec![];
    for i in 1..=12 {
        h.event(Event::PointerMoved(from + (to - from) * (i as f32 / 12.0)));
        h.step();
        revisions.push(h.state().session.revision);
    }
    h.event(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers });
    h.step();
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(3);
    revisions
}

#[test]
fn the_panel_opens_by_command_and_by_the_ease_preset_menu_entry() {
    let (mut h, ..) = harness();
    assert!(h.state().ui.dock.contains(PanelKind::CurveEditor));
    assert!(h.state().auto.find("curveEditor.canvas").is_some() && h.state().auto.find("curveEditor.handle1").is_some());
    assert_eq!(PanelKind::from_name("curveEditor"), Some(PanelKind::CurveEditor));
    assert_eq!(PanelKind::ALL.len(), 23); // 1750 Transitions, 2460 Library; Speech Studio and Lip Flap removed, then 9 panels (step 6), then 9 merged into others (§5), then AI Engine (step 11)
    // Close it; Animation ▸ Keyframe Assistant ▸ Ease Preset… (the old dialog's entry) opens it again.
    h.state_mut().close_panel(PanelKind::CurveEditor);
    h.run_steps(3);
    assert!(!h.state().ui.dock.contains(PanelKind::CurveEditor));
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "keys.easePreset", json!({})).unwrap();
    h.run_steps(3);
    assert!(h.state().ui.dock.contains(PanelKind::CurveEditor), "the entry opens the panel instead of the dialog");
    assert!(h.state().dialog.is_none());
    // With a preset in the parameters the command still runs (automation).
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "keys.easePreset", json!({"preset": "easeInOut"})).unwrap();
    assert!(near(bezier(&mut h), [0.42, 0.0, 0.58, 1.0], 1e-6));
}

#[test]
fn dragging_a_handle_eases_the_keys_live_in_one_undo_step() {
    let (mut h, _, _) = harness();
    assert!(near(bezier(&mut h), LINEAR_KEYS, 1e-6), "linear keys");
    let before = apply_curves(&h);
    let from = centre(&h, "curveEditor.handle1");
    let canvas = rect(&h, "curveEditor.canvas");
    let to = from + vec2(0.3 * canvas.width(), -0.4 * canvas.width());
    let revisions = drag(&mut h, from, to, Modifiers::NONE);
    assert!(revisions.windows(2).any(|w| w[1] > w[0]) && revisions.last() > revisions.first(), "the keys change while dragging: {revisions:?}");
    let b = bezier(&mut h);
    assert!(b[0] > 0.45 && b[1] > 0.5, "handle 1 moved up and right: {b:?}");
    assert!((b[2] - 5.0 / 6.0).abs() < 1e-6 && (b[3] - 5.0 / 6.0).abs() < 1e-6, "handle 2 untouched: {b:?}");
    assert_eq!(apply_curves(&h), before + 1, "one undo step per drag");
    // The panel shows what the keys now play.
    let w = curve_editor::working_bezier(&h.ctx).unwrap();
    assert!(near(w, b, 1e-6), "{w:?} vs {b:?}");
    // One undo undoes the whole drag.
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(3);
    assert!(near(bezier(&mut h), LINEAR_KEYS, 1e-6));
    assert!(near(curve_editor::working_bezier(&h.ctx).unwrap(), LINEAR_KEYS, 1e-6), "the panel re-read the keys");
    // A second drag is a second undo step; Shift snaps the handle to the grid.
    let from = centre(&h, "curveEditor.handle2");
    // (off the diagonal, which reads back as linear: the undo shows the canvas on its own
    // range again, and the canvas is no longer square.)
    let to = from + vec2(-0.2 * canvas.width(), 0.25 * canvas.height());
    drag(&mut h, from, to, Modifiers { shift: true, ..Default::default() });
    let b = bezier(&mut h);
    for v in [b[2], b[3]] {
        assert!(((v / 0.05).round() * 0.05 - v).abs() < 1e-6, "snapped to 0.05: {b:?}");
    }
    assert_eq!(apply_curves(&h), before + 1);
}

#[test]
fn overshoot_numeric_fields_and_revert() {
    let (mut h, ..) = harness();
    let from = centre(&h, "curveEditor.handle2");
    let canvas = rect(&h, "curveEditor.canvas");
    // Up beyond 1: the ease overshoots.
    drag(&mut h, from, from + vec2(0.0, -0.5 * canvas.width()), Modifiers::NONE);
    assert!(bezier(&mut h)[3] > 1.05, "overshoot is allowed: {:?}", bezier(&mut h));
    // Revert undoes the panel's changes since the selection was read.
    click(&mut h, "curveEditor.revert");
    assert!(near(bezier(&mut h), LINEAR_KEYS, 1e-6));
    assert_eq!(apply_curves(&h), 0);
    // Live off: a drag only edits the working curve; Apply puts it on the keys.
    click(&mut h, "curveEditor.live");
    let from = centre(&h, "curveEditor.handle1");
    drag(&mut h, from, from + vec2(0.0, -0.25 * canvas.width()), Modifiers::NONE);
    assert!(near(bezier(&mut h), LINEAR_KEYS, 1e-6), "not applied yet");
    let w = curve_editor::working_bezier(&h.ctx).unwrap();
    assert!(w[1] > 0.5, "{w:?}");
    click(&mut h, "curveEditor.apply");
    assert!(near(bezier(&mut h), w, 1e-6));
    assert_eq!(apply_curves(&h), 1);
}

#[test]
fn presets_apply_by_click_and_by_number_key_and_read_shows_them_back() {
    let (mut h, ..) = harness();
    let list = h.state_mut().session.execute("curves.presets", json!({})).unwrap();
    let all = list["presets"].as_array().unwrap().clone();
    // The first group is open: its presets are keys 1.., and its rows are clickable.
    let first_group = all[0]["group"].as_str().unwrap().to_string();
    let in_group: Vec<&Value> = all.iter().filter(|p| p["group"] == first_group.as_str() && p["kind"] == "bezier").collect();
    let expect = |p: &Value| -> Bezier { serde_json::from_value(p["bezier"].clone()).unwrap() };
    // Key 2 (key 1 is Linear: it makes the keys linear).
    press(&mut h, egui::Key::Num2);
    assert!(near(bezier(&mut h), expect(in_group[1]), 2e-3), "key 2 applies the second preset shown: {:?}", bezier(&mut h));
    assert_eq!(apply_curves(&h), 1);
    // Clicking a row applies it too.
    let row = format!("curveEditor.preset.{}", in_group[3]["name"].as_str().unwrap());
    click(&mut h, &row);
    assert!(near(bezier(&mut h), expect(in_group[3]), 2e-3), "clicking a preset applies it");
    // Read: edit the working curve without applying (Live off), then Read brings the keys' curve back.
    click(&mut h, "curveEditor.live");
    let from = centre(&h, "curveEditor.handle1");
    drag(&mut h, from, from + vec2(40.0, 10.0), Modifiers::NONE);
    assert!(!near(curve_editor::working_bezier(&h.ctx).unwrap(), expect(in_group[3]), 1e-3));
    tab(&mut h, "advanced");
    click(&mut h, "curveEditor.read");
    assert!(near(curve_editor::working_bezier(&h.ctx).unwrap(), expect(in_group[3]), 2e-3), "Read shows the preset back");
}

#[test]
fn a_built_in_preset_by_name_round_trips_through_read() {
    let (mut h, ..) = harness();
    h.state_mut().session.execute("curves.apply", json!({"preset": "easeInOut"})).unwrap();
    h.run_steps(3);
    assert!(near(curve_editor::working_bezier(&h.ctx).unwrap(), [0.42, 0.0, 0.58, 1.0], 1e-6), "the panel follows the keys");
    let r = read(&mut h);
    assert!(r["samples"].as_array().is_some_and(|s| s.len() > 8), "the pair's progress is drawn behind");
}

#[test]
fn copy_and_paste_round_trip_in_every_form() {
    let (mut h, ..) = harness();
    h.state_mut().session.execute("curves.apply", json!({"preset": "easeInOut"})).unwrap();
    h.run_steps(3);
    let want: Bezier = [0.42, 0.0, 0.58, 1.0];
    let copied = |h: &Harness<'_, EffectcraftApp>| h.ctx.data(|d| d.get_temp::<String>(egui::Id::unique(curve_editor::COPIED_ID))).unwrap_or_default();
    tab(&mut h, "advanced");
    for (button, prefix, tol) in [("copyCubic", "cubic-bezier(", 1e-6), ("copyLinear", "linear(", 0.01), ("copyGsap", "CustomEase.create(", 1e-6)] {
        h.state_mut().session.execute("curves.apply", json!({"preset": "easeInOut"})).unwrap();
        h.run_steps(3);
        click(&mut h, &format!("curveEditor.{button}"));
        let text = copied(&h);
        assert!(text.starts_with(prefix), "{button}: {text}");
        // Something else on the keys, then paste what was copied (Ctrl+V with the panel focused).
        h.state_mut().session.execute("curves.apply", json!({"preset": "easeOutBack"})).unwrap();
        h.run_steps(3);
        assert!(!near(bezier(&mut h), want, 1e-3));
        h.state_mut().show_panel(PanelKind::CurveEditor);
        h.event(Event::Paste(text.clone()));
        h.run_steps(3);
        assert!(near(bezier(&mut h), want, tol), "{button}: pasted {text} -> {:?}", bezier(&mut h));
    }
    // Text that is no curve changes nothing.
    h.event(Event::Paste("hello".into()));
    h.run_steps(3);
    assert!(near(bezier(&mut h), want, 0.01));
}

#[test]
fn user_presets_save_and_delete() {
    let (mut h, ..) = harness();
    h.state_mut().session.execute("curves.apply", json!({"bezier": [0.2, 0.0, 0.1, 1.3]})).unwrap();
    h.run_steps(3);
    click(&mut h, "curveEditor.saveOpen");
    click(&mut h, "curveEditor.saveName");
    h.event(Event::Text("My Snap".into()));
    h.run_steps(2);
    click(&mut h, "curveEditor.save");
    let names = |h: &mut Harness<'_, EffectcraftApp>| -> Vec<String> {
        h.state_mut().session.execute("curves.presets", json!({})).unwrap()["presets"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["builtIn"] == false)
            .map(|p| p["name"].as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!(names(&mut h), vec!["My Snap".to_string()]);
    let saved = h.state_mut().session.execute("curves.presets", json!({"group": "User"})).unwrap();
    let b: Bezier = serde_json::from_value(saved["presets"][0]["bezier"].clone()).unwrap();
    assert!(near(b, [0.2, 0.0, 0.1, 1.3], 1e-6));
    // It is listed under User with its row and can be applied; Delete removes it.
    h.run_steps(3);
    assert!(h.state().auto.find("curveEditor.preset.My Snap").is_some());
    tab(&mut h, "advanced");
    click(&mut h, "curveEditor.delete");
    assert!(names(&mut h).is_empty());
    h.run_steps(3);
    assert!(h.state().auto.find("curveEditor.preset.My Snap").is_none());
}

#[test]
fn whole_selection_scope_bounces_and_reverse_flips_the_ease() {
    let (mut h, id, uid) = harness();
    // Reverse: ease in becomes ease out (applies live).
    h.state_mut().session.execute("curves.apply", json!({"preset": "easeIn"})).unwrap();
    h.run_steps(3);
    click(&mut h, "curveEditor.reverse");
    assert!(near(bezier(&mut h), curve::reverse([0.42, 0.0, 1.0, 1.0]), 2e-3));
    // Bounce needs the whole selection; the panel applies it so and the keys gain pieces.
    tab(&mut h, "advanced");
    click(&mut h, "curveEditor.scope.whole");
    h.state_mut().show_panel(PanelKind::CurveEditor);
    let keys = |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().unwrap().layer(id).unwrap().props.find(uid).unwrap().keys.len();
    let n = keys(&h);
    h.state_mut().session.execute("curves.apply", json!({"preset": "easeOutBounce", "scope": "whole"})).unwrap();
    assert!(keys(&h) > n, "bounce inserted keyframes");
}

#[test]
fn the_graph_editor_and_effect_controls_link_to_the_panel() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Links", "width": 320, "height": 180, "frameRate": 30, "duration": 4})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    s.execute("layer.newSolid", json!({"name": "Box", "color": "#e04020", "width": 80, "height": 80})).unwrap();
    let id = s.active_comp().unwrap().layers[0].id;
    s.execute("effect.apply", json!({"layers": [id.0], "effect": "Slider Control"})).unwrap();
    for (t, v) in [(0.0, 0.0), (1.0, 100.0)] {
        s.execute("prop.addKey", json!({"layer": id.0, "path": "effects/#1/slider", "time": t, "value": v})).unwrap();
    }
    let uid = s.active_comp().unwrap().layer(id).unwrap().props.prop("effects/#1/slider").unwrap().uid;
    s.execute("curves.apply", json!({"bezier": [0.1, 0.0, 0.2, 1.0]})).ok();
    s.execute("layer.select", json!({"layers": [id.0]})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1680.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    // Effect Controls: a thumbnail next to the animated property; a click selects the pair and opens the panel.
    h.state_mut().show_panel(PanelKind::EffectControls);
    h.run_steps(3);
    let thumb = format!("effectControls.prop.{uid}.curve");
    assert!(h.state().auto.find(&thumb).is_some(), "the animated property shows its curve");
    assert!(!h.state().ui.dock.contains(PanelKind::CurveEditor));
    click(&mut h, &thumb);
    assert!(h.state().ui.dock.contains(PanelKind::CurveEditor), "the thumbnail opens the Curve Editor");
    assert_eq!(h.state().ui.focused, PanelKind::CurveEditor);
    assert_eq!(h.state().ui.curves.tab, CurvesTab::Ease, "on the Ease tab");
    assert_eq!(h.state().session.state.selected_keys.len(), 2, "on that property's pair");
    h.run_steps(3);
    assert!(h.state().auto.find("curveEditor.canvas").is_some());
}

#[test]
fn stretch_and_per_dimension_edits_use_the_panel_controls() {
    let (mut h, id, uid) = harness();
    // Stretch the selected pair to 1 frame (seconds -> frames, then the button).
    tab(&mut h, "advanced");
    click(&mut h, "curveEditor.stretch.frames");
    click(&mut h, "curveEditor.stretchApply");
    let times = |h: &Harness<'_, EffectcraftApp>| -> Vec<f64> {
        h.state().session.active_comp().unwrap().layer(id).unwrap().props.find(uid).unwrap().keys.iter().map(|k| k.time.seconds()).collect()
    };
    let t = times(&h);
    assert!((t[1] - 1.0 / 30.0).abs() < 1e-4, "the second key is one frame after the first: {t:?}");
    // A two-dimensional property: choose the Y dimension and apply a preset to it only.
    let s = &mut h.state_mut().session;
    for (time, v) in [(0.0, [0.0, 0.0]), (1.0, [100.0, 200.0])] {
        s.execute("prop.addKey", json!({"layer": id.0, "path": "transform/scale", "time": time, "value": v})).unwrap();
    }
    let scale = s.active_comp().unwrap().layer(id).unwrap().props.prop("transform/scale").unwrap().uid;
    s.execute("keys.select", json!({"keys": [{"layer": id.0, "prop": scale, "time": 0.0}, {"layer": id.0, "prop": scale, "time": 1.0}]})).unwrap();
    h.run_steps(3);
    assert!(h.state().auto.find("curveEditor.dim.1").is_some(), "dimension buttons for a 2D property");
    click(&mut h, "curveEditor.dim.1");
    tab(&mut h, "presets");
    let name = "curveEditor.preset.Ease In Out";
    click(&mut h, name);
    let r = read(&mut h);
    let per: Vec<Option<Bezier>> = r["perDim"].as_array().unwrap().iter().map(|p| serde_json::from_value(p["bezier"].clone()).ok()).collect();
    assert!(near(per[0].unwrap(), LINEAR_KEYS, 1e-6), "X is untouched: {per:?}");
    assert!(near(per[1].unwrap(), [0.42, 0.0, 0.58, 1.0], 2e-3), "Y has the preset: {per:?}");
    assert_eq!(r["separated"], true);
}

#[test]
fn flow_files_and_the_ease_presets_library_import_through_the_buttons() {
    let (mut h, ..) = harness();
    let dir = std::env::temp_dir().join(format!("ec-curve-flow-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("lib.flow").to_string_lossy().to_string();
    let (save, open) = (file.clone(), file.clone());
    h.state_mut().hooks.pick_save_file = Some(Box::new(move |_, _| Some(save.clone())));
    h.state_mut().hooks.pick_files = Some(Box::new(move |_| vec![open.clone()]));
    h.state_mut().session.execute("curves.savePreset", json!({"name": "Punch", "bezier": [0.9, 0.0, 0.1, 1.0], "tags": ["ui"]})).unwrap();
    h.state_mut().session.execute("curves.savePreset", json!({"name": "Soft", "bezier": [0.3, 0.1, 0.6, 1.0]})).unwrap();
    h.run_steps(3);
    tab(&mut h, "advanced");
    click(&mut h, "curveEditor.exportFlow");
    let text = std::fs::read_to_string(&file).unwrap();
    assert!(text.contains("Punch") && text.contains("Soft"), "{text}");
    for n in ["Punch", "Soft"] {
        h.state_mut().session.execute("curves.deletePreset", json!({"name": n})).unwrap();
    }
    h.run_steps(2);
    click(&mut h, "curveEditor.importFlow");
    let names: Vec<String> = h.state_mut().session.execute("curves.presets", json!({"group": "User"})).unwrap()["presets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["name"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(names, vec!["Punch".to_string(), "Soft".to_string()]);
    // The tag filter lists only the tagged preset.
    h.run_steps(3);
    click(&mut h, "curveEditor.tag.ui");
    tab(&mut h, "presets");
    assert!(h.state().auto.find("curveEditor.preset.Punch").is_some() && h.state().auto.find("curveEditor.preset.Soft").is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Every interactive widget of the panel (with keys selected, a user preset, a 2D property so the
/// dimension buttons show) has an automation id covering it.
#[test]
#[cfg(debug_assertions)] // egui records widget types (and has `Style::debug`) only in debug builds
fn every_widget_of_the_panel_has_an_automation_id() {
    let (mut h, id, _) = harness();
    h.state_mut().session.execute("curves.savePreset", json!({"name": "Mine", "bezier": [0.2, 0.2, 0.8, 0.8], "tags": ["ui"], "favourite": true})).unwrap();
    let s = &mut h.state_mut().session;
    for (time, v) in [(0.0, [0.0, 0.0]), (1.0, [100.0, 200.0])] {
        s.execute("prop.addKey", json!({"layer": id.0, "path": "transform/scale", "time": time, "value": v})).unwrap();
    }
    let scale = s.active_comp().unwrap().layer(id).unwrap().props.prop("transform/scale").unwrap().uid;
    s.execute("keys.select", json!({"keys": [{"layer": id.0, "prop": scale, "time": 0.0}, {"layer": id.0, "prop": scale, "time": 1.0}]})).unwrap();
    h.ctx.all_styles_mut(|st| st.debug.show_interactive_widgets = true);
    // Bump the preset list (the panel re-reads on a library change only).
    h.state_mut().close_panel(PanelKind::CurveEditor);
    h.run_steps(2);
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "curveEditor"})).unwrap();
    h.state_mut().ui.maximized = Some(PanelKind::CurveEditor);
    h.run_steps(4);
    // Both tabs of the side column, and the save form open.
    for want in ["curveEditor.preset.Mine.star", "curveEditor.handle2"] {
        assert!(h.state().auto.find(want).is_some(), "{want}");
    }
    assert_eq!(uncovered(&h), Vec::<String>::new(), "widgets without an automation id on the Presets tab");
    click(&mut h, "curveEditor.saveOpen");
    assert_eq!(uncovered(&h), Vec::<String>::new(), "widgets without an automation id in the save form");
    tab(&mut h, "advanced");
    assert_eq!(uncovered(&h), Vec::<String>::new(), "widgets without an automation id on the Advanced tab");
    for want in ["curveEditor.dim.1", "curveEditor.tag.ui", "curveEditor.handle2"] {
        assert!(h.state().auto.find(want).is_some(), "{want}");
    }
}

/// The interactive widgets in the Curve Editor that no automation id covers.
#[cfg(debug_assertions)]
fn uncovered(h: &Harness<'_, EffectcraftApp>) -> Vec<String> {
    let ctx = h.ctx.clone();
    let screen = ctx.content_rect();
    let widgets: Vec<(Rect, String)> = ctx.viewport(|v| {
        let w = &v.this_pass.widgets;
        let mut out = vec![];
        for (layer, rects) in w.layers() {
            if layer.order == egui::Order::Tooltip || layer.order == egui::Order::Debug {
                continue;
            }
            for r in rects {
                if !(r.sense.senses_click() || r.sense.senses_drag()) || !r.enabled {
                    continue;
                }
                let ir = r.interact_rect.intersect(screen);
                let info = w.info(r.id);
                if ir.width() < 2.0 || ir.height() < 2.0 || info.is_some_and(|i| i.role == egui::Role::Label) {
                    continue;
                }
                out.push((ir, info.and_then(|i| i.label.clone()).unwrap_or_default()));
            }
        }
        out
    });
    let panel = rect(h, "panel.CurveEditor");
    let elements: Vec<Rect> = h.state().auto.previous.iter().map(|e| Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))).collect();
    let covered = |w: Rect| {
        elements.iter().any(|e| {
            let i = e.intersect(w);
            i.width() > 0.0 && i.height() > 0.0 && i.area() >= 0.5 * w.area().min(e.area()) && e.area() <= 40.0 * w.area().max(64.0)
        })
    };
    assert!(!widgets.is_empty());
    widgets.iter().filter(|(r, _)| panel.contains(r.center()) && !covered(*r)).map(|(r, l)| format!("{r:?} {l:?}")).collect()
}

#[test]
#[ignore = "writes PNG snapshots for a visual check"]
fn curve_editor_snapshot() {
    let _turn = crate::common::turn();
    let (mut h, ..) = harness();
    h.state_mut().session.execute("curves.apply", json!({"bezier": [0.34, 1.56, 0.64, 1.0]})).unwrap();
    // Docked beside the Timeline, as it opens.
    h.state_mut().ui.maximized = None;
    h.run_steps(4);
    let from = centre(&h, "curveEditor.handle1");
    drag(&mut h, from, from + vec2(20.0, -6.0), Modifiers::NONE);
    let img = h.render().expect("render");
    let out = std::env::var("CURVE_EDITOR_SNAPSHOT").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/test-out/curve_editor.png").into());
    if let Some(d) = std::path::Path::new(&out).parent() {
        std::fs::create_dir_all(d).unwrap();
    }
    img.save(&out).unwrap();
}

/// The panel's own whole-selection apply retimes the keys between (so the
/// selection's times change): Revert still undoes it, as it does any other curve change.
#[test]
fn revert_undoes_a_whole_selection_apply_that_retimed_the_keys() {
    let (mut h, id, uid) = harness();
    let times = |h: &Harness<'_, EffectcraftApp>| -> Vec<f64> {
        h.state().session.active_comp().unwrap().layer(id).unwrap().props.find(uid).unwrap().keys.iter().map(|k| k.time.seconds()).collect()
    };
    // Select all three keys, the selection listed last key first (as a shift-click upward does).
    let k = |t: f64| json!({"layer": id.0, "prop": uid, "time": t});
    h.state_mut().session.execute("keys.select", json!({"keys": [k(2.0), k(1.0), k(0.0)]})).unwrap();
    h.run_steps(3);
    let before = times(&h);
    tab(&mut h, "advanced");
    click(&mut h, "curveEditor.scope.whole");
    tab(&mut h, "presets");
    click(&mut h, "curveEditor.preset.Ease In");
    assert_eq!(apply_curves(&h), 1);
    assert!((times(&h)[1] - before[1]).abs() > 1e-3, "the middle key was retimed: {:?}", times(&h));
    click(&mut h, "curveEditor.revert");
    assert_eq!(apply_curves(&h), 0, "Revert undid the panel's apply");
    assert_eq!(times(&h), before);
}

/// Only plain Ctrl+C / Ctrl+V belong to the panel: Ctrl+Shift+C is still
/// Layer > Pre-compose with the Curve Editor focused.
#[test]
fn ctrl_shift_c_still_precomposes_with_the_panel_focused() {
    let (mut h, ..) = harness();
    h.state_mut().show_panel(PanelKind::CurveEditor);
    h.run_steps(2);
    let mods = Modifiers { ctrl: true, shift: true, command: true, ..Default::default() };
    // (since v0.10.0 a clipboard event reads the modifiers where it is in its frame's events:
    // the Shift goes in the same frame)
    h.input_mut().events.push(Event::ModifiersChanged(mods));
    h.input_mut().events.push(Event::Copy);
    h.step();
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(2);
    let copied = h.ctx.data(|d| d.get_temp::<String>(egui::Id::unique(curve_editor::COPIED_ID)));
    assert_eq!(copied, None, "the curve was not copied");
    assert!(h.state().dialog.is_some(), "Pre-compose opened its dialog");
}

/// With the undo history full (32 steps by default), an apply drops the
/// oldest step and the depth stays the same: Revert still undoes the panel's changes.
#[test]
fn revert_works_with_a_full_undo_history() {
    let (mut h, id, uid) = harness();
    h.state_mut().session.prefs.general.undo_levels = 3;
    for t in [0.5, 1.5, 2.5, 3.5] {
        h.state_mut().session.execute("prop.addKey", json!({"layer": id.0, "path": "transform/rotation", "time": t, "value": t * 10.0})).unwrap();
    }
    assert_eq!(h.state().session.history.undo.len(), 3, "the history is full");
    // Read the pair afresh, then drag a handle and Revert.
    h.state_mut().session.execute("keys.select", json!({"keys": []})).unwrap();
    h.run_steps(2);
    let k = |t: f64| json!({"layer": id.0, "prop": uid, "time": t});
    h.state_mut().session.execute("keys.select", json!({"keys": [k(0.0), k(1.0)]})).unwrap();
    h.run_steps(3);
    let from = centre(&h, "curveEditor.handle1");
    let canvas = rect(&h, "curveEditor.canvas");
    drag(&mut h, from, from + vec2(0.2 * canvas.width(), -0.3 * canvas.width()), Modifiers::NONE);
    assert!(!near(bezier(&mut h), LINEAR_KEYS, 1e-3), "the drag eased the keys");
    click(&mut h, "curveEditor.revert");
    assert!(near(bezier(&mut h), LINEAR_KEYS, 1e-6), "Revert undid the drag: {:?}", bezier(&mut h));
    assert_eq!(apply_curves(&h), 0);
}

/// Bounce (inserted keys) from the preset list, then Revert: the keys are as
/// they were.
#[test]
fn revert_undoes_a_bounce_from_the_preset_list() {
    let (mut h, id, uid) = harness();
    let count = |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().unwrap().layer(id).unwrap().props.find(uid).unwrap().keys.len();
    let n = count(&h);
    tab(&mut h, "advanced");
    click(&mut h, "curveEditor.scope.whole");
    tab(&mut h, "presets");
    click(&mut h, "curveEditor.search");
    h.event(Event::Text("Bounce Out".into()));
    h.run_steps(3);
    click(&mut h, "curveEditor.preset.Bounce Out");
    assert!(count(&h) > n, "bounce inserted keyframes");
    click(&mut h, "curveEditor.revert");
    assert_eq!(count(&h), n, "Revert removed them");
    assert_eq!(apply_curves(&h), 0);
}

/// A curve typed in the text field is what Paste applies (it used to read only the
/// clipboard, say "Nothing to paste" and drop the typed text).
#[test]
fn the_paste_button_applies_a_curve_typed_in_the_field() {
    let (mut h, ..) = harness();
    tab(&mut h, "advanced");
    click(&mut h, "curveEditor.text");
    h.event(Event::Key { key: egui::Key::A, physical_key: Some(egui::Key::A), pressed: true, repeat: false, modifiers: Modifiers::COMMAND });
    h.step();
    h.event(Event::Text("cubic-bezier(0.4, 0.2, 0.7, 0.5)".into()));
    h.run_steps(2);
    click(&mut h, "curveEditor.paste");
    assert!(near(bezier(&mut h), [0.4, 0.2, 0.7, 0.5], 1e-6), "{:?}", bezier(&mut h));
    assert_eq!(apply_curves(&h), 1);
    // Afterwards the field shows the keys' curve again.
    h.state_mut().session.execute("curves.apply", json!({"preset": "easeInOut"})).unwrap();
    h.run_steps(3);
    click(&mut h, "curveEditor.paste");
    assert!(near(bezier(&mut h), [0.42, 0.0, 0.58, 1.0], 1e-6), "nothing typed: the clipboard (empty here) is used, the keys keep their curve");
}

/// A harness with an empty 320x180 comp in a window `w` wide.
fn where_harness(w: f32) -> Harness<'static, EffectcraftApp> {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Where", "width": 320, "height": 180, "frameRate": 30, "duration": 4})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let mut h = Harness::builder().with_size(vec2(w, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(3);
    h
}

fn panel_rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let r = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).rect;
    Rect::from_min_size(pos2(r[0], r[1]), vec2(r[2], r[3]))
}

#[test]
fn the_panel_opens_left_of_the_viewer_above_the_timeline() {
    for (window, want) in [(1680.0, None), (2600.0, Some(0.4))] {
        let mut h = where_harness(window);
        let viewer_before = panel_rect(&h, "panel.Composition");
        h.state_mut().show_panel(PanelKind::CurveEditor);
        h.run_steps(3);
        let (curve, viewer, timeline) = (panel_rect(&h, "panel.CurveEditor"), panel_rect(&h, "panel.Composition"), panel_rect(&h, "panel.Timeline"));
        let dock = &h.state().ui.dock;
        // In the Editing workspace the viewer is the top row's middle frame.
        assert_eq!(dock.path_of(PanelKind::CurveEditor).as_deref(), Some("abaa"));
        assert_eq!(dock.path_of(PanelKind::Composition).as_deref(), Some("abab"));
        assert!(curve.max.y < timeline.min.y, "the Curve Editor ({curve:?}) is above the Timeline ({timeline:?})");
        assert!(curve.max.x <= viewer.min.x + 1.0 && (curve.min.y - viewer.min.y).abs() < 1.0, "left of the viewer: {curve:?} vs {viewer:?}");
        // 40% of the viewer group's old width, at least 520 px (the panel body is a few px inside the group).
        let expect = match want {
            Some(f) => viewer_before.width() * f,
            None => 520.0,
        };
        assert!(expect >= 520.0 && (curve.width() - expect).abs() < 16.0, "{window}: width {} vs {expect}", curve.width());
        // Already open: showing it again brings it forward and does not move or resize it.
        let tree = h.state().ui.dock.clone();
        h.state_mut().show_panel(PanelKind::CurveEditor);
        h.run_steps(2);
        assert_eq!(h.state().ui.dock, tree);
    }
}

#[test]
fn the_panel_falls_back_to_the_right_of_the_timeline_without_a_viewer() {
    let mut h = where_harness(1680.0);
    h.state_mut().close_panel(PanelKind::Composition);
    h.state_mut().close_panel(PanelKind::Layer);
    h.state_mut().show_panel(PanelKind::CurveEditor);
    h.run_steps(3);
    let dock = &h.state().ui.dock;
    let (c, t) = (dock.path_of(PanelKind::CurveEditor).unwrap_or_default(), dock.path_of(PanelKind::Timeline).unwrap_or_default());
    assert!(c.ends_with('b') && t.ends_with('a') && c[..c.len() - 1] == t[..t.len() - 1], "right of the Timeline: {c} vs {t}");
    let (curve, timeline) = (panel_rect(&h, "panel.CurveEditor"), panel_rect(&h, "panel.Timeline"));
    assert!((curve.width() - 700.0).abs() < 16.0, "700 wide: {curve:?}");
    assert!(curve.min.x >= timeline.max.x - 1.0 && (curve.min.y - timeline.min.y).abs() < 1.0, "beside the Timeline: {curve:?} vs {timeline:?}");
}

/// The height of the Curves panel's tab row, above the Ease tab's editor.
const TAB_ROW: f32 = 28.0;

/// Resize the window so the maximized Curves panel's Ease tab (under the tab row) is `size`;
/// returns the Ease tab's rect.
fn panel_size(h: &mut Harness<'_, EffectcraftApp>, size: egui::Vec2) -> Rect {
    let want = size + vec2(0.0, TAB_ROW);
    for _ in 0..3 {
        let panel = rect(h, "panel.CurveEditor");
        let window = h.ctx.content_rect().size();
        h.set_size(want + (window - panel.size()));
        h.run_steps(4);
    }
    let panel = rect(h, "panel.CurveEditor");
    Rect::from_min_max(pos2(panel.min.x, panel.min.y + TAB_ROW), panel.max)
}

#[test]
#[ignore = "writes PNG snapshots for a visual check"]
fn curve_editor_snapshot_sizes() {
    let _turn = crate::common::turn();
    let (mut h, id, uid) = harness();
    h.state_mut().session.execute("curves.apply", json!({"bezier": [0.34, 1.56, 0.64, 1.0]})).unwrap();
    let dir = std::env::var("CURVE_EDITOR_SNAPSHOT_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/test-out").into());
    std::fs::create_dir_all(&dir).unwrap();
    h.state_mut().session.execute("curves.savePreset", json!({"name": "Snappy", "bezier": [0.9, 0.0, 0.1, 1.0], "favourite": true})).unwrap();
    h.state_mut().session.execute("keys.select", json!({"keys": []})).unwrap();
    h.run_steps(2);
    h.state_mut()
        .session
        .execute("keys.select", json!({"keys": [{"layer": id.0, "prop": uid, "time": 0.0}, {"layer": id.0, "prop": uid, "time": 1.0}]}))
        .unwrap();
    h.run_steps(3);
    // A recent pick (key 3), then the overshoot curve back.
    press(&mut h, egui::Key::Num3);
    h.state_mut().session.execute("curves.apply", json!({"bezier": [0.34, 1.56, 0.64, 1.0]})).unwrap();
    h.run_steps(3);
    let shot = |h: &mut Harness<'_, EffectcraftApp>, name: String| {
        let panel = rect(h, "panel.CurveEditor");
        let img = h.render().expect("render");
        let crop = image::imageops::crop_imm(&img, panel.min.x as u32, panel.min.y as u32, panel.width() as u32, panel.height() as u32).to_image();
        crop.save(format!("{dir}/curve_editor_{name}.png")).unwrap();
    };
    for (w, ht) in [(570.0, 540.0), (600.0, 500.0), (900.0, 500.0), (1400.0, 500.0), (500.0, 800.0)] {
        panel_size(&mut h, vec2(w, ht));
        shot(&mut h, format!("{w}x{ht}"));
        tab(&mut h, "advanced");
        shot(&mut h, format!("{w}x{ht}_advanced"));
        tab(&mut h, "presets");
    }
    panel_size(&mut h, vec2(570.0, 540.0));
    click(&mut h, "curveEditor.saveOpen");
    shot(&mut h, "570x540_save".into());
    click(&mut h, "curveEditor.saveCancel");
    click(&mut h, "curveEditor.group");
    shot(&mut h, "570x540_groups".into());
    click(&mut h, "curveEditor.group.CSS");
    shot(&mut h, "570x540_css".into());
    click(&mut h, "curveEditor.group");
    click(&mut h, "curveEditor.group.All");
    // A pick's message shows on the slim row for a while.
    click(&mut h, "curveEditor.preset.Ease In");
    shot(&mut h, "570x540_note".into());
    click(&mut h, "curveEditor.side");
    shot(&mut h, "570x540_hidden".into());
}

/// B3. Dragging a handle inside the range shown keeps the canvas and its scale: the canvas
/// rect and the other (untouched) handle stay put on screen from the press to the release, and the
/// dragged handle stays under the pointer. Dragged outside, the range grows to keep the handle in
/// view (it used to widen by 0.5 each side the moment a handle was grabbed, and change the canvas
/// size with it), and the release keeps it (no jump).
#[test]
fn a_handle_drag_inside_the_range_keeps_the_canvas_mapping() {
    let (mut h, ..) = harness();
    let canvas = rect(&h, "curveEditor.canvas");
    let other = centre(&h, "curveEditor.handle2");
    let from = centre(&h, "curveEditor.handle1");
    let still = |h: &Harness<'_, EffectcraftApp>, when: &str| {
        assert_eq!(rect(h, "curveEditor.canvas"), canvas, "{when}: the canvas moved");
        let o = centre(h, "curveEditor.handle2");
        assert!(o.distance(other) < 0.01, "{when}: the scale changed (the other handle moved from {other:?} to {o:?})");
    };
    // Up and right, staying inside the canvas (linear: handle 1 sits on y = 0).
    let to = from + vec2(0.25 * canvas.width(), -0.6 * canvas.height());
    assert!(canvas.contains(to));
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(2);
    still(&h, "pressed");
    assert_eq!(apply_curves(&h), 0, "grabbing a handle without moving it changes nothing");
    for i in 1..=10 {
        let at = from + (to - from) * (i as f32 / 10.0);
        h.event(Event::PointerMoved(at));
        h.run_steps(2);
        still(&h, &format!("step {i}"));
        let hp = centre(&h, "curveEditor.handle1");
        assert!(hp.distance(at) < 0.5, "step {i}: the handle ({hp:?}) follows the pointer ({at:?})");
    }
    h.event(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    still(&h, "released");
    assert!(curve_editor::working_bezier(&h.ctx).unwrap()[1] > 0.5, "the drag edited the curve");
    // Far above the canvas: the range grows while the handle is out, and stays on release.
    let from = centre(&h, "curveEditor.handle1");
    let to = pos2(from.x, canvas.min.y - 0.5 * canvas.height());
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    for i in 1..=10 {
        h.event(Event::PointerMoved(from + (to - from) * (i as f32 / 10.0)));
        h.run_steps(2);
    }
    let grown = centre(&h, "curveEditor.handle2");
    assert!(grown.y > other.y + 5.0, "the range grew to show the handle ({grown:?} vs {other:?})");
    let top = centre(&h, "curveEditor.handle1");
    assert!(canvas.expand(1.0).contains(top), "the dragged handle stays in view: {top:?} in {canvas:?}");
    h.event(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(4);
    assert!(centre(&h, "curveEditor.handle2").distance(grown) < 0.01, "no jump on release");
    assert!(bezier(&mut h)[1] > 1.3, "the keys overshoot: {:?}", bezier(&mut h));
}

/// B1. The canvas fills what the side column leaves: beside it when the panel is wider than
/// 1.3× its height, else above it with at least 55% of the height; hiding the column gives the
/// canvas the whole panel.
#[test]
fn the_canvas_follows_the_panel_size() {
    let (mut h, ..) = harness();
    for (w, ht) in [(570.0, 540.0), (600.0, 500.0), (900.0, 500.0), (1400.0, 500.0), (500.0, 800.0)] {
        let panel = panel_size(&mut h, vec2(w, ht));
        assert!((panel.width() - w).abs() < 2.0 && (panel.height() - ht).abs() < 2.0, "panel {panel:?}");
        let c = rect(&h, "curveEditor.canvas");
        let tabs = rect(&h, "curveEditor.tab.presets");
        assert!(panel.contains_rect(c) && panel.contains_rect(tabs), "{w}x{ht}: {c:?} {tabs:?} in {panel:?}");
        if w > 1.3 * ht {
            assert!(c.width() >= 0.55 * w && c.height() >= 0.8 * ht, "{w}x{ht}: beside, canvas {c:?}");
            assert!(tabs.min.x > c.max.x, "{w}x{ht}: the side column is beside the canvas");
        } else {
            assert!(c.height() >= 0.55 * ht - 0.5 && c.width() >= 0.9 * w, "{w}x{ht}: stacked, canvas {c:?}");
            assert!(tabs.min.y > c.max.y, "{w}x{ht}: the side column is under the canvas");
        }
        // The slim row is under the canvas and inside the panel.
        for id in ["curveEditor.live", "curveEditor.apply", "curveEditor.revert", "curveEditor.side"] {
            let r = rect(&h, id);
            assert!(panel.contains_rect(r) && r.min.y >= c.max.y, "{w}x{ht}: {id} {r:?}");
        }
        click(&mut h, "curveEditor.side");
        let full = rect(&h, "curveEditor.canvas");
        assert!(full.width() >= 0.9 * w && full.height() >= 0.85 * ht, "{w}x{ht}: hidden column, canvas {full:?}");
        click(&mut h, "curveEditor.side");
        assert_eq!(rect(&h, "curveEditor.canvas"), c);
    }
}

/// B2. Presets is the default tab; a control of the hidden tab resolves to that tab's
/// button (one click shows it, the same click again reaches it); the tab is kept for the session;
/// keys 1–9 apply the presets on either tab and with the side column hidden.
#[test]
fn the_side_tabs_switch_and_keys_apply_presets_on_either_tab() {
    let (mut h, ..) = harness();
    let list = h.state_mut().session.execute("curves.presets", json!({})).unwrap();
    let all = list["presets"].as_array().unwrap().clone();
    let first_group = all[0]["group"].as_str().unwrap().to_string();
    let in_group: Vec<Bezier> = all
        .iter()
        .filter(|p| p["group"] == first_group.as_str() && p["kind"] == "bezier")
        .map(|p| serde_json::from_value(p["bezier"].clone()).unwrap())
        .collect();
    let advanced = rect(&h, "curveEditor.tab.advanced");
    assert_eq!(rect(&h, "curveEditor.paste"), advanced, "Paste waits on the Advanced tab");
    assert!(h.state().auto.find("curveEditor.paste").unwrap().label.contains("hidden"));
    assert_ne!(rect(&h, "curveEditor.search"), rect(&h, "curveEditor.tab.presets"));
    click(&mut h, "curveEditor.paste");
    assert_ne!(rect(&h, "curveEditor.paste"), advanced, "the click showed the Advanced tab");
    assert_eq!(rect(&h, "curveEditor.search"), rect(&h, "curveEditor.tab.presets"), "the search waits on the Presets tab");
    // Key 3 on the Advanced tab: the third preset of the list.
    press(&mut h, egui::Key::Num3);
    assert!(near(bezier(&mut h), in_group[2], 2e-3), "key 3 on the Advanced tab: {:?}", bezier(&mut h));
    // The tab is kept when the panel is closed and opened again.
    h.state_mut().close_panel(PanelKind::CurveEditor);
    h.run_steps(2);
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "curveEditor"})).unwrap();
    h.state_mut().ui.maximized = Some(PanelKind::CurveEditor);
    h.run_steps(4);
    assert_ne!(rect(&h, "curveEditor.paste"), rect(&h, "curveEditor.tab.advanced"), "still on the Advanced tab");
    // Hidden column: its ids wait on the toggle, and the keys still apply presets.
    click(&mut h, "curveEditor.side");
    let side = rect(&h, "curveEditor.side");
    for id in ["curveEditor.paste", "curveEditor.search", "curveEditor.reverse", "curveEditor.tab.presets"] {
        assert_eq!(rect(&h, id), side, "{id}");
    }
    press(&mut h, egui::Key::Num4);
    assert!(near(bezier(&mut h), in_group[3], 2e-3), "key 4 with the column hidden: {:?}", bezier(&mut h));
    click(&mut h, "curveEditor.reverse");
    assert_ne!(rect(&h, "curveEditor.reverse"), side, "the click showed the column");
    assert!(near(bezier(&mut h), in_group[3], 2e-3), "the reveal click didn't reverse the curve");
}

/// B2. Every `curveEditor.*` id resolves whichever tab is shown, and with the side
/// column hidden (with a user preset, a tag, a favourite, a recent pick and a 2D property).
#[test]
fn every_curve_editor_id_resolves_whichever_tab_is_shown() {
    let (mut h, id, _) = harness();
    h.state_mut().session.execute("curves.savePreset", json!({"name": "Mine", "bezier": [0.2, 0.2, 0.8, 0.8], "tags": ["ui"], "favourite": true})).unwrap();
    let s = &mut h.state_mut().session;
    for (time, v) in [(0.0, [0.0, 0.0]), (1.0, [100.0, 200.0])] {
        s.execute("prop.addKey", json!({"layer": id.0, "path": "transform/scale", "time": time, "value": v})).unwrap();
    }
    let scale = s.active_comp().unwrap().layer(id).unwrap().props.prop("transform/scale").unwrap().uid;
    s.execute("keys.select", json!({"keys": [{"layer": id.0, "prop": scale, "time": 0.0}, {"layer": id.0, "prop": scale, "time": 1.0}]})).unwrap();
    h.run_steps(3);
    // Key 1 picks the first preset shown: the user's own, listed first.
    press(&mut h, egui::Key::Num1);
    let ids = |h: &Harness<'_, EffectcraftApp>| -> std::collections::BTreeSet<String> {
        h.state().auto.previous.iter().filter(|e| e.id.starts_with("curveEditor.")).map(|e| e.id.clone()).collect()
    };
    let presets = ids(&h);
    for want in
        ["curveEditor.fav.Mine", "curveEditor.recent.Mine", "curveEditor.dim.1", "curveEditor.tag.ui", "curveEditor.preset.Mine.star", "curveEditor.paste"]
    {
        assert!(presets.contains(want), "{want} in {presets:?}");
    }
    tab(&mut h, "advanced");
    assert_eq!(ids(&h), presets, "the same ids on the Advanced tab");
    click(&mut h, "curveEditor.side");
    assert_eq!(ids(&h), presets, "the same ids with the side column hidden");
}

/// The ids shown inside a rect.
fn inside(h: &Harness<'_, EffectcraftApp>, prefix: &str, area: Rect) -> Vec<(String, Rect)> {
    h.state()
        .auto
        .previous
        .iter()
        .filter(|e| e.id.starts_with(prefix) && !e.id.ends_with(".star"))
        .map(|e| (e.id.clone(), Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))))
        .filter(|(_, r)| r.intersects(area))
        .collect()
}

/// Under the canvas (the user's default panel, about 570x540) the presets are a dense
/// tile grid: at least 12 presets without scrolling, no tile cut at the foot, the recent pick
/// first with the numbered tiles unchanged after it, a group list that filters the grid, and the
/// save form behind a "+" in the header.
#[test]
fn the_stacked_column_shows_a_tile_grid_with_a_group_filter() {
    let (mut h, ..) = harness();
    let panel = panel_size(&mut h, vec2(570.0, 540.0));
    let list = h.state_mut().session.execute("curves.presets", json!({})).unwrap();
    let all = list["presets"].as_array().unwrap().clone();
    let css: Vec<&Value> = all.iter().filter(|p| p["group"] == "CSS").collect();
    let expect = |p: &Value| -> Bezier { serde_json::from_value(p["bezier"].clone()).unwrap() };
    let view = rect(&h, "curveEditor.tiles");
    assert!(panel.contains_rect(view), "{view:?} in {panel:?}");
    let tiles = inside(&h, "curveEditor.preset.", view);
    assert!(tiles.len() >= 12, "{} tiles in view: {tiles:?}", tiles.len());
    for (id, r) in &tiles {
        assert!(view.contains_rect(*r), "{id} is cut at the edge: {r:?} in {view:?}");
        assert!((118.0..=150.0).contains(&r.width()) && (22.0..=27.0).contains(&r.height()), "{id}: {r:?}");
    }
    assert!(tiles.iter().filter(|(_, r)| (r.min.y - view.min.y).abs() < 0.5).count() >= 4, "4 columns");
    // Key 2 then makes a recent pick: it leads the grid, and key 2 still means the same tile.
    press(&mut h, egui::Key::Num2);
    assert!(near(bezier(&mut h), expect(css[1]), 2e-3));
    let first = format!("curveEditor.recent.{}", css[1]["name"].as_str().unwrap());
    let r = rect(&h, &first);
    assert!((r.min.x - view.min.x).abs() < 0.5 && (r.min.y - view.min.y).abs() < 0.5, "{first} is the first tile: {r:?}");
    h.state_mut().session.execute("curves.apply", json!({"preset": "linear"})).unwrap();
    h.run_steps(3);
    press(&mut h, egui::Key::Num2);
    assert!(near(bezier(&mut h), expect(css[1]), 2e-3), "key 2 still applies the same preset");
    // The group list: closed, its entries wait on it; the first click opens it, the next picks.
    let group = rect(&h, "curveEditor.group");
    assert_eq!(rect(&h, "curveEditor.group.CSS"), group);
    click(&mut h, "curveEditor.group.CSS");
    assert_ne!(rect(&h, "curveEditor.group.CSS"), group, "the list is open");
    click(&mut h, "curveEditor.group.CSS");
    let shown = inside(&h, "curveEditor.preset.", rect(&h, "curveEditor.tiles"));
    let names: Vec<String> = shown.iter().map(|(id, _)| id.trim_start_matches("curveEditor.preset.").to_string()).collect();
    let want: Vec<String> = css.iter().map(|p| p["name"].as_str().unwrap().to_string()).collect();
    assert_eq!(names, want, "only the CSS presets");
    assert!(h.state().auto.find(&first).is_none(), "a group filter hides the lead tiles");
    press(&mut h, egui::Key::Num4);
    assert!(near(bezier(&mut h), expect(css[3]), 2e-3), "key 4 in the CSS group");
    click(&mut h, "curveEditor.group");
    click(&mut h, "curveEditor.group.All");
    assert!(inside(&h, "curveEditor.preset.", rect(&h, "curveEditor.tiles")).len() >= 12);
    // Save: the "+" in the header opens the form over the tiles.
    let plus = rect(&h, "curveEditor.saveOpen");
    assert_eq!(rect(&h, "curveEditor.saveName"), plus, "the form is closed");
    assert!(plus.max.y <= rect(&h, "curveEditor.tab.presets").max.y + 1.0, "the + is in the tab header");
    click(&mut h, "curveEditor.saveOpen");
    click(&mut h, "curveEditor.saveName");
    h.event(Event::Text("Tile Snap".into()));
    h.run_steps(2);
    click(&mut h, "curveEditor.save");
    assert!(h.state().auto.find("curveEditor.preset.Tile Snap").is_some(), "saved and listed");
    assert_eq!(rect(&h, "curveEditor.saveName"), rect(&h, "curveEditor.saveOpen"), "the form closed");
    // The message shows on the slim row for a while, not as a row of the column.
    let status = h.state().auto.find("curveEditor.status").unwrap().clone();
    assert!(status.rect[1] < view.min.y, "the status is under the canvas");
}

/// Clicking a tile makes it a recent pick, but the grid only moves once the pointer leaves
/// it: the tile clicked stays under the pointer.
#[test]
fn a_clicked_tile_stays_under_the_pointer_until_it_leaves_the_grid() {
    let (mut h, ..) = harness();
    panel_size(&mut h, vec2(570.0, 540.0));
    let list = h.state_mut().session.execute("curves.presets", json!({})).unwrap();
    let all = list["presets"].as_array().unwrap().clone();
    let name = all.iter().find(|p| p["group"] == "CSS").and_then(|p| p["name"].as_str()).unwrap().to_string();
    let id = format!("curveEditor.preset.{name}");
    let before = rect(&h, &id);
    click(&mut h, &id);
    assert_eq!(rect(&h, &id), before, "the grid held still under the pointer");
    assert!(h.state().auto.find(&format!("curveEditor.recent.{name}")).is_none(), "no lead tile yet");
    h.event(Event::PointerMoved(pos2(5.0, 5.0)));
    h.run_steps(3);
    let lead = rect(&h, &format!("curveEditor.recent.{name}"));
    let view = rect(&h, "curveEditor.tiles");
    assert!((lead.min.x - view.min.x).abs() < 0.5 && (lead.min.y - view.min.y).abs() < 0.5, "then it leads the grid: {lead:?}");
}

/// Every id resolves on either tab and with the column hidden.
#[test]
fn every_curve_editor_id_resolves_in_the_stacked_layout() {
    let (mut h, id, uid) = harness();
    h.state_mut().session.execute("curves.savePreset", json!({"name": "Mine", "bezier": [0.2, 0.2, 0.8, 0.8], "tags": ["ui"], "favourite": true})).unwrap();
    // A new selection re-reads the library.
    h.state_mut().session.execute("keys.select", json!({"keys": []})).unwrap();
    h.run_steps(2);
    let k = |t: f64| json!({"layer": id.0, "prop": uid, "time": t});
    h.state_mut().session.execute("keys.select", json!({"keys": [k(0.0), k(1.0)]})).unwrap();
    h.run_steps(3);
    panel_size(&mut h, vec2(570.0, 540.0));
    press(&mut h, egui::Key::Num3);
    let ids = |h: &Harness<'_, EffectcraftApp>| -> std::collections::BTreeSet<String> {
        h.state().auto.previous.iter().filter(|e| e.id.starts_with("curveEditor.")).map(|e| e.id.clone()).collect()
    };
    let presets = ids(&h);
    for want in ["curveEditor.fav.Mine", "curveEditor.fav.Mine.star", "curveEditor.group", "curveEditor.group.CSS", "curveEditor.tiles", "curveEditor.paste"] {
        assert!(presets.contains(want), "{want} in {presets:?}");
    }
    assert!(presets.iter().any(|i| i.starts_with("curveEditor.recent.")), "a recent pick: {presets:?}");
    tab(&mut h, "advanced");
    assert_eq!(ids(&h), presets, "the same ids on the Advanced tab");
    click(&mut h, "curveEditor.side");
    assert_eq!(ids(&h), presets, "the same ids with the side column hidden");
}

/// Review of B. A field edit's gesture ends when its field goes away with the Advanced tab:
/// the panel follows the keys again (it kept the typed curve and ignored new selections).
#[test]
fn a_field_edit_ends_when_its_tab_is_hidden() {
    let (mut h, id, uid) = harness();
    tab(&mut h, "advanced");
    click(&mut h, "curveEditor.y1");
    h.event(Event::Key { key: egui::Key::A, physical_key: Some(egui::Key::A), pressed: true, repeat: false, modifiers: Modifiers::COMMAND });
    h.step();
    h.event(Event::Text("0.5".into()));
    h.run_steps(2);
    assert!((bezier(&mut h)[1] - 0.5).abs() < 1e-6, "the typed y1 is live: {:?}", bezier(&mut h));
    tab(&mut h, "presets");
    h.state_mut().session.execute("curves.apply", json!({"preset": "easeInOut"})).unwrap();
    h.run_steps(3);
    assert!(near(curve_editor::working_bezier(&h.ctx).unwrap(), [0.42, 0.0, 0.58, 1.0], 1e-6), "the panel follows the keys");
    let k = |t: f64| json!({"layer": id.0, "prop": uid, "time": t});
    h.state_mut().session.execute("keys.select", json!({"keys": [k(1.0), k(2.0)]})).unwrap();
    h.run_steps(3);
    assert!(near(curve_editor::working_bezier(&h.ctx).unwrap(), LINEAR_KEYS, 1e-6), "and the selection");
}

/// Review of B3. The range a drag left stays after the release, but an undo of that drag
/// shows the curve on its own range again (it stayed zoomed out until a new selection).
#[test]
fn an_undo_after_a_drag_out_of_range_restores_the_range() {
    let (mut h, ..) = harness();
    let canvas = rect(&h, "curveEditor.canvas");
    let other = centre(&h, "curveEditor.handle2");
    let from = centre(&h, "curveEditor.handle1");
    drag(&mut h, from, pos2(from.x, canvas.min.y - canvas.height()), Modifiers::NONE);
    assert!(bezier(&mut h)[1] > 2.0 && centre(&h, "curveEditor.handle2").y > other.y + 50.0, "the range grew");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(3);
    assert!(near(bezier(&mut h), LINEAR_KEYS, 1e-6));
    assert!(centre(&h, "curveEditor.handle2").distance(other) < 0.01, "the range is back: {:?} vs {other:?}", centre(&h, "curveEditor.handle2"));
}

/// Review of B1. Small, narrow and short panels: the side column never runs past the
/// panel (a 200x150 or 330x240 panel put it beside a sliver of canvas, off the panel's left
/// edge), stays reachable when there is room for a row of presets, and the "+" never covers a tab.
#[test]
fn small_panels_keep_every_control_inside() {
    let (mut h, ..) = harness();
    for (w, ht, column) in
        [(200.0, 150.0, false), (330.0, 240.0, true), (420.0, 330.0, true), (240.0, 600.0, true), (1600.0, 200.0, true), (300.0, 1000.0, true)]
    {
        let panel = panel_size(&mut h, vec2(w, ht)).expand(1.0);
        let shown = |h: &Harness<'_, EffectcraftApp>, id: &str| !h.state().auto.find(id).unwrap().label.contains("hidden");
        assert_eq!(shown(&h, "curveEditor.tab.presets"), column, "{w}x{ht}: the side column is shown");
        let mut ids = vec!["curveEditor.canvas", "curveEditor.side", "curveEditor.apply", "curveEditor.revert", "curveEditor.status"];
        if column {
            ids.extend([
                "curveEditor.tab.presets",
                "curveEditor.tab.advanced",
                "curveEditor.reverse",
                "curveEditor.flipY",
                "curveEditor.search",
                "curveEditor.saveOpen",
            ]);
            let (plus, adv) = (rect(&h, "curveEditor.saveOpen"), rect(&h, "curveEditor.tab.advanced"));
            assert!(!plus.intersects(adv), "{w}x{ht}: the + ({plus:?}) covers the Advanced tab ({adv:?})");
        }
        for id in ids {
            let r = rect(&h, id);
            assert!(panel.contains_rect(r), "{w}x{ht}: {id} {r:?} runs past the panel {panel:?}");
        }
        // The canvas never shrinks to nothing.
        let c = rect(&h, "curveEditor.canvas");
        assert!(c.width() >= 60.0 && c.height() >= 60.0, "{w}x{ht}: canvas {c:?}");
    }
}

/// Review of B2. Keys 1–9 wait while a text field of the panel has the keyboard (the
/// search, the save form's name).
#[test]
fn number_keys_wait_while_a_field_of_the_panel_is_typed_in() {
    let (mut h, ..) = harness();
    panel_size(&mut h, vec2(570.0, 540.0));
    click(&mut h, "curveEditor.search");
    press(&mut h, egui::Key::Num3);
    assert!(near(bezier(&mut h), LINEAR_KEYS, 1e-6) && apply_curves(&h) == 0, "key 3 in the search");
    click(&mut h, "curveEditor.saveOpen");
    press(&mut h, egui::Key::Num3);
    assert!(near(bezier(&mut h), LINEAR_KEYS, 1e-6) && apply_curves(&h) == 0, "key 3 in the save form");
    // Out of the fields (Escape leaves the name field), key 3 applies again.
    press(&mut h, egui::Key::Escape);
    press(&mut h, egui::Key::Num3);
    assert_eq!(apply_curves(&h), 1, "key 3 with no field focused");
}

/// Review of B2. Under the canvas a message shows on the slim row for a few seconds, and
/// the same message again shows anew (a second "Not a curve" said nothing).
#[test]
fn the_same_message_again_shows_anew_on_the_slim_row() {
    let (mut h, ..) = harness();
    panel_size(&mut h, vec2(570.0, 540.0));
    let says = |h: &Harness<'_, EffectcraftApp>| h.query_by_label_contains("Not a curve").is_some();
    h.state_mut().show_panel(PanelKind::CurveEditor);
    h.event(Event::Paste("hello".into()));
    h.run_steps(3);
    assert!(says(&h), "the message shows");
    h.run_steps(300);
    assert!(!says(&h), "and goes after a few seconds");
    h.event(Event::Paste("hello".into()));
    h.run_steps(3);
    assert!(says(&h), "the same message shows again");
}

/// Review of B2. Beside the canvas on the Advanced tab the slim row shows a message too:
/// the tab's own line for it is at the foot of its scrolling list, out of view in a short panel.
#[test]
fn a_message_shows_on_the_slim_row_beside_the_advanced_tab() {
    let (mut h, ..) = harness();
    panel_size(&mut h, vec2(1600.0, 200.0));
    tab(&mut h, "advanced");
    h.state_mut().show_panel(PanelKind::CurveEditor);
    h.event(Event::Paste("hello".into()));
    h.run_steps(3);
    let row = rect(&h, "curveEditor.status");
    assert!(h.query_all_by_label_contains("Not a curve").any(|n| row.expand(2.0).contains(n.rect().center())), "on the slim row {row:?}");
}

/// Since v0.10.0 a press in an Effect Controls row selects the property and all
/// its keys; on the Curve Editor thumbnail it mustn't, or the thumbnail opens the first pair
/// instead of the one at the current time (a property with more than two keys).
#[test]
fn the_effect_controls_thumbnail_opens_the_pair_at_the_current_time() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Thumb", "width": 320, "height": 180, "frameRate": 30, "duration": 4})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    s.execute("layer.newSolid", json!({"name": "Box", "color": "#e04020", "width": 80, "height": 80})).unwrap();
    let id = s.active_comp().unwrap().layers[0].id;
    s.execute("effect.apply", json!({"layers": [id.0], "effect": "Slider Control"})).unwrap();
    for (t, v) in [(0.0, 0.0), (1.0, 100.0), (2.0, 20.0)] {
        s.execute("prop.addKey", json!({"layer": id.0, "path": "effects/#1/slider", "time": t, "value": v})).unwrap();
    }
    let uid = s.active_comp().unwrap().layer(id).unwrap().props.prop("effects/#1/slider").unwrap().uid;
    s.execute("layer.select", json!({"layers": [id.0]})).unwrap();
    s.execute("keys.select", json!({"keys": []})).unwrap();
    s.execute("time.set", json!({"time": 1.5})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1680.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().show_panel(PanelKind::EffectControls);
    h.run_steps(3);
    click(&mut h, &format!("effectControls.prop.{uid}.curve"));
    let mut times: Vec<f64> = h.state().session.state.selected_keys.iter().map(|k| k.time.seconds()).collect();
    times.sort_by(f64::total_cmp);
    assert_eq!(times, [1.0, 2.0], "the pair at the current time (1.5 s)");
}

// ------------------------------------------------------------------ the Graph tab

/// A 10 s sequence in the Edit view with a solid clip (0-4 s) whose Opacity has Bezier keys at 0,
/// 1 and 2 s, and a Slider Control with keys at 0 and 1 s; the clip is selected and no key is.
/// Returns the harness, the clip and Opacity's and the slider's uids.
fn edit_harness() -> (Harness<'static, EffectcraftApp>, LayerId, u64, u64) {
    let mut s = Session { config: Some(std::sync::Arc::new(effectcraft_engine::config::MemoryConfig::default())), ..Default::default() };
    s.execute("project.setup", json!({"name": "Seq", "width": 320, "height": 180, "frameRate": 30, "duration": 10, "kind": "sequence"})).unwrap();
    let id =
        s.execute("clip.addLayer", json!({"kind": "solid", "color": "#e04020", "lane": 0, "time": 0.0, "duration": 4.0})).unwrap()["layer"].as_u64().unwrap();
    for (t, v) in [(0.0, 0.0), (1.0, 100.0), (2.0, 20.0)] {
        s.execute("prop.addKey", json!({"layer": id, "path": "transform/opacity", "time": t, "value": v})).unwrap();
    }
    s.execute("effect.apply", json!({"layers": [id], "effect": "Slider Control"})).unwrap();
    for (t, v) in [(0.0, 0.0), (1.0, 100.0)] {
        s.execute("prop.addKey", json!({"layer": id, "path": "effects/#1/slider", "time": t, "value": v})).unwrap();
    }
    let l = s.active_comp().unwrap().layer(LayerId(id)).unwrap().clone();
    let (opacity, slider) = (l.props.prop("transform/opacity").unwrap().uid, l.props.prop("effects/#1/slider").unwrap().uid);
    s.execute("layer.select", json!({"layers": [id]})).unwrap();
    s.execute("keys.selectAll", json!({})).unwrap();
    s.execute("keys.interpolation", json!({"interpolation": "bezier"})).unwrap();
    s.execute("keys.select", json!({"keys": []})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    assert!(effectcraft_ui_egui::panels::edit_timeline::edit_view(h.state()), "the Edit view");
    (h, LayerId(id), opacity, slider)
}

fn invoke(h: &mut Harness<'_, EffectcraftApp>, cmd: &str, params: Value) {
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, cmd, params).unwrap_or_else(|e| panic!("{cmd}: {e}"));
    h.run_steps(4);
}

fn has(h: &Harness<'_, EffectcraftApp>, id: &str) -> bool {
    h.state().auto.find(id).is_some()
}

fn prop_keys(h: &Harness<'_, EffectcraftApp>, layer: LayerId, uid: u64) -> Vec<effectcraft_keyframe::Keyframe> {
    h.state().session.active_comp().unwrap().layer(layer).unwrap().props.find(uid).unwrap().keys.clone()
}

/// Open Curves on its Graph tab, maximized.
fn open_graph(h: &mut Harness<'_, EffectcraftApp>) {
    invoke(h, "window.panel", json!({"panel": "curveEditor"}));
    h.state_mut().ui.maximized = Some(PanelKind::CurveEditor);
    h.run_steps(3);
    if h.state().ui.curves.tab != CurvesTab::Graph {
        click(h, "curves.tab.graph");
    }
    assert!(has(h, "curves.graph"), "the Graph tab draws its graph");
}

fn right_click_at(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    for pressed in [true, false] {
        h.event(Event::PointerMoved(at));
        h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

#[test]
fn curves_opens_from_the_window_menu_and_shift_f3_in_the_edit_view() {
    let (mut h, _, opacity, _) = edit_harness();
    // Window ▸ Curves.
    let entries = effectcraft_engine::menus::entries();
    let (path, e) = entries
        .iter()
        .find(|(p, e)| {
            p.first().map(String::as_str) == Some("Window")
                && e.command == "window.panel"
                && e.params.get("panel").and_then(Value::as_str) == Some("curveEditor")
        })
        .expect("a Window entry");
    assert_eq!((path.len(), e.label.as_str()), (1, "Curves"));
    assert_eq!(PanelKind::CurveEditor.title(), "Curves");
    assert_eq!(PanelKind::from_name("Curves"), Some(PanelKind::CurveEditor));
    assert_eq!(PanelKind::from_name("Curve Editor"), Some(PanelKind::CurveEditor), "the old name still opens it");
    // Shift+F3 with the Edit timeline focused: Curves on the Graph tab (the Edit view stays).
    assert!(!h.state().ui.dock.contains(PanelKind::CurveEditor));
    h.state_mut().ui.focused = PanelKind::Timeline;
    h.run_steps(2);
    let shift = Modifiers { shift: true, ..Default::default() };
    h.event(Event::Key { key: egui::Key::F3, physical_key: Some(egui::Key::F3), pressed: true, repeat: false, modifiers: shift });
    h.step();
    h.event(Event::Key { key: egui::Key::F3, physical_key: Some(egui::Key::F3), pressed: false, repeat: false, modifiers: shift });
    h.run_steps(4);
    assert!(h.state().ui.dock.contains(PanelKind::CurveEditor), "Shift+F3 opens Curves: {}", h.state().ui.status);
    assert_eq!(h.state().ui.curves.tab, CurvesTab::Graph);
    assert!(effectcraft_ui_egui::panels::edit_timeline::edit_view(h.state()), "the sequence stays in the Edit view");
    // Nothing selected but the clip: every animated property of it shows.
    assert!(has(&h, &format!("curves.graph.key.{opacity}.0.0")) && has(&h, &format!("curves.graph.key.{opacity}.0.2")), "Opacity's keys are drawn");
    assert!(has(&h, "curves.ruler") && has(&h, "curves.tab.ease"));
}

#[test]
fn the_ease_thumbnail_opens_curves_on_the_ease_tab_in_the_edit_view() {
    let (mut h, layer, _, slider) = edit_harness();
    h.state_mut().show_panel(PanelKind::EffectControls);
    h.run_steps(3);
    click(&mut h, &format!("effectControls.prop.{slider}.curve"));
    h.run_steps(3);
    assert!(h.state().ui.dock.contains(PanelKind::CurveEditor), "the thumbnail opens Curves");
    assert_eq!(h.state().ui.curves.tab, CurvesTab::Ease);
    assert!(has(&h, "curveEditor.canvas") && has(&h, "curveEditor.handle1"), "the ease editor shows the pair");
    let sel = h.state().session.state.selected_keys.clone();
    assert_eq!(sel.len(), 2);
    assert!(sel.iter().all(|k| k.layer == layer && k.prop == slider));
    // A preset eases the pair (one engine command, as in the layer view).
    invoke(&mut h, "keys.easePreset", json!({"preset": "easeInOut"}));
    let k = &prop_keys(&h, layer, slider)[0];
    assert!(k.out_ease[0].influence > 0.3, "eased: {:?}", k.out_ease);
    // The Graph tab shows the same keys selected, with their handles.
    click(&mut h, "curves.tab.graph");
    assert!(has(&h, &format!("curves.graph.handle.{slider}.0.0.out")), "the selected key's out handle");
}

#[test]
fn dragging_a_bezier_handle_in_curves_sets_the_keys_ease_in_one_undo_step() {
    let (mut h, layer, opacity, _) = edit_harness();
    h.state_mut().session.execute("keys.select", json!({"keys": [{"layer": layer.0, "prop": opacity, "time": 1.0}]})).unwrap();
    open_graph(&mut h);
    h.state_mut().ui.curves.view.graph_mode = "value".into();
    h.run_steps(3);
    let id = format!("curves.graph.handle.{opacity}.0.1.out");
    assert!(has(&h, &id), "the selected key's out handle");
    let before = prop_keys(&h, layer, opacity)[1].out_ease[0];
    let undo = h.state().session.history.undo.len();
    let from = centre(&h, &id);
    drag(&mut h, from, from + vec2(60.0, 0.0), Modifiers::NONE);
    let after = prop_keys(&h, layer, opacity)[1].out_ease[0];
    assert!(after.influence > before.influence + 0.05, "a longer handle: {before:?} -> {after:?}");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    // The engine reports the new ease on the key (`layer.tree`).
    let tree = h.state_mut().session.execute("layer.tree", json!({"layer": layer.0})).unwrap();
    assert!(tree.to_string().contains("Opacity"), "{tree:.300}");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert!((prop_keys(&h, layer, opacity)[1].out_ease[0].influence - before.influence).abs() < 1e-9, "one undo undoes the drag");
}

#[test]
fn curves_switches_between_the_value_and_speed_graphs() {
    let (mut h, ..) = edit_harness();
    open_graph(&mut h);
    // A button that does not fit sits in the "»" menu.
    let press = |h: &mut Harness<'_, EffectcraftApp>, id: &str| {
        let on_bar = format!("curves.graph.{id}");
        if h.state().auto.find(&on_bar).is_some_and(|e| e.rect[2] > 0.0) {
            click(h, &on_bar);
        } else {
            click(h, "curves.graph.more");
            click(h, &format!("curves.graph.more.{id}"));
        }
        h.run_steps(3);
    };
    press(&mut h, "speedGraph");
    assert_eq!(h.state().ui.curves.view.graph_mode, "speed");
    let (lo, _) = h.state().ui.curves.view.graph_range.expect("a range");
    assert!(lo <= 0.0, "the speed graph starts at 0: {lo}");
    press(&mut h, "valueGraph");
    assert_eq!(h.state().ui.curves.view.graph_mode, "value");
    let (lo, hi) = h.state().ui.curves.view.graph_range.expect("a range");
    assert!(lo > -50.0 && (100.0..200.0).contains(&hi), "Opacity and the slider, 0..100: {lo}..{hi}");
}

#[test]
fn the_key_menu_works_in_curves() {
    let (mut h, layer, opacity, _) = edit_harness();
    open_graph(&mut h);
    let at = centre(&h, &format!("curves.graph.key.{opacity}.0.1"));
    right_click_at(&mut h, at);
    click(&mut h, "graph.menu.key.linear");
    let k = prop_keys(&h, layer, opacity);
    assert_eq!((k[1].in_interp, k[1].out_interp), (effectcraft_keyframe::Interp::Linear, effectcraft_keyframe::Interp::Linear), "the clicked key");
    assert_eq!(k[0].out_interp, effectcraft_keyframe::Interp::Bezier, "the others are as they were");
}

/// A sequence in the Edit view with a precomp clip (0-4 s) on V1, selected.
fn remap_harness() -> (Harness<'static, EffectcraftApp>, LayerId) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Seq", "width": 320, "height": 180, "frameRate": 30, "duration": 10, "kind": "sequence"})).unwrap();
    let master = s.active_comp_id().unwrap().0;
    let inner = s.execute("comp.new", json!({"name": "Inner", "width": 160, "height": 90, "frameRate": 30, "duration": 4, "open": false})).unwrap()["comp"]
        .as_u64()
        .unwrap();
    s.execute("comp.open", json!({"comp": master})).unwrap();
    s.execute("clip.add", json!({"item": inner, "lane": 0, "time": 0})).unwrap();
    let id = s.active_comp().unwrap().layers.iter().find(|l| l.source.item().map(|i| i.0) == Some(inner)).unwrap().id;
    s.execute("layer.select", json!({"layers": [id.0]})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    assert!(effectcraft_ui_egui::panels::edit_timeline::edit_view(h.state()));
    (h, id)
}

fn remap_uid(h: &Harness<'_, EffectcraftApp>, layer: LayerId) -> u64 {
    h.state().session.active_comp().unwrap().layer(layer).unwrap().props.get("timeRemap").expect("Time Remap is on").uid
}

#[test]
fn edit_speed_curve_opens_curves_on_the_time_remap_curve_and_a_key_can_be_edited() {
    let (mut h, layer) = remap_harness();
    invoke(&mut h, "timeline.editSpeedCurve", json!({"layer": layer.0}));
    h.run_steps(3);
    assert!(effectcraft_ui_egui::panels::edit_timeline::edit_view(h.state()), "the sequence stays in the Edit view");
    assert!(h.state().ui.dock.contains(PanelKind::CurveEditor), "Curves is open");
    assert_eq!((h.state().ui.curves.tab, h.state().ui.curves.view.graph_mode.as_str()), (CurvesTab::Graph, "speed"));
    let uid = remap_uid(&h, layer);
    assert_eq!(h.state().session.state.selected_props, vec![(layer, uid)]);
    assert!(has(&h, &format!("curves.graph.key.{uid}.0.0")), "the time-remap curve's keys are drawn");
    let (lo, hi) = h.state().ui.curves.view.graph_range.expect("a range");
    assert!(lo <= 100.0 && hi >= 100.0, "the 100 % line is in view: {lo}..{hi}");
    // Edit a time-remap key: add one in the middle, then drag it up in the value graph.
    h.state_mut().session.execute("prop.addKey", json!({"layer": layer.0, "prop": uid, "time": 2.0, "value": 1.0})).unwrap();
    h.state_mut().ui.curves.view.graph_mode = "value".into();
    h.run_steps(4);
    let id = format!("curves.graph.key.{uid}.0.1");
    assert!(has(&h, &id), "the new key is drawn");
    let before = prop_keys(&h, layer, uid)[1].value.components()[0];
    let from = centre(&h, &id);
    drag(&mut h, from, from + vec2(0.0, -80.0), Modifiers { shift: true, ..Default::default() });
    let k = &prop_keys(&h, layer, uid)[1];
    assert!(k.value.components()[0] > before + 0.1, "the key's source time went up: {before} -> {:?}", k.value);
    assert!((k.time.seconds() - 2.0).abs() < 1e-6, "Shift kept it at its time");
}

#[test]
fn the_clip_menu_edit_speed_curve_opens_curves() {
    let (mut h, layer) = remap_harness();
    // A tall window: the clip menu is long, and a row past the screen's edge can't be clicked.
    h.set_size(vec2(1600.0, 2000.0));
    h.run_steps(4);
    let at = centre(&h, &format!("edit.clip.{}.video", layer.0));
    right_click_at(&mut h, at);
    // The clip menu's row (a popup's: the Inspector may name things alike).
    let in_popup = |n: &egui_kittest::Node<'_>| {
        let mut up = n.accesskit_node().parent();
        while let Some(p) = up {
            if matches!(p.role(), egui::accesskit::Role::Menu | egui::accesskit::Role::MenuListPopup) {
                return true;
            }
            up = p.parent();
        }
        false
    };
    let rows: Vec<String> = h.query_all_by_label_contains("Speed").filter(in_popup).map(|n| n.accesskit_node().label().unwrap_or_default()).collect();
    let row = h.query_all_by_label_contains("Edit Speed Curve").rfind(in_popup).unwrap_or_else(|| panic!("no menu row: {rows:?}")).rect();
    click_at(&mut h, row.center());
    h.run_steps(5);
    let remap = h.state().session.active_comp().unwrap().layer(layer).unwrap().props.get("timeRemap").is_some();
    assert!(h.state().ui.dock.contains(PanelKind::CurveEditor), "Curves is open: status {:?}, remap {remap}, row {row:?}", h.state().ui.status);
    assert_eq!(h.state().ui.curves.view.graph_mode, "speed");
    let uid = remap_uid(&h, layer);
    assert_eq!(h.state().session.state.selected_props, vec![(layer, uid)]);
}
