//! Dialogs and lists: Escape on an open list keeps the dialog, the
//! Edit timeline's clip menu scrolls, a Project-panel selection adds every item, Edit Speed Curve
//! works from the Edit view, the Tracker panel scrolls, Find focuses the Project search.

use effectcraft_engine::Session;
use effectcraft_ui_egui::dock::PanelKind;
use effectcraft_ui_egui::{Dialog, EffectcraftApp};
use egui::{Event, Key, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

const FPS: f64 = 30.0;

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn has(h: &Harness<'_, EffectcraftApp>, id: &str) -> bool {
    h.state().auto.find(id).is_some()
}

fn click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn right_click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    for pressed in [true, false] {
        h.event(Event::PointerMoved(at));
        h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

fn key(h: &mut Harness<'_, EffectcraftApp>, k: Key) {
    h.event(Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::Key { key: k, physical_key: None, pressed: false, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

fn wheel(h: &mut Harness<'_, EffectcraftApp>, at: Pos2, dy: f32) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: vec2(0.0, dy),
        modifiers: Modifiers::NONE,
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Wheel,
    });
    h.run_steps(2);
}

fn menu_row<'a>(h: &'a Harness<'_, EffectcraftApp>, label: &'a str) -> Option<egui_kittest::Node<'a>> {
    egui_kittest::kittest::Queryable::query_all_by_label(h, label).last()
}

fn menu_pick(h: &mut Harness<'_, EffectcraftApp>, labels: &[&str]) {
    for l in labels {
        egui_kittest::kittest::Queryable::query_all_by_label(h, l).last().unwrap_or_else(|| panic!("no menu row {l}")).click();
        h.run_steps(3);
    }
}

// ----------------------------------------------------------------------------- item 1

/// Escape with a combo list open closes the list, not the dialog; the second Escape closes it.
#[test]
fn escape_on_an_open_list_keeps_project_setup_open() {
    let _turn = crate::common::turn();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(Session::default()));
    h.run_steps(3);
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::panels::edit_timeline::open_setup(&ctx);
    h.run_steps(3);
    assert!(has(&h, "edit.setup.preset"), "Project Setup is open");
    {
        let at = rect(&h, "edit.setup.preset").center();
        click(&mut h, at);
    }

    assert!(effectcraft_ui_egui::widgets::any_menu_open(&ctx), "the Preset list is open");
    key(&mut h, Key::Escape);
    assert!(has(&h, "edit.setup.preset"), "the dialog stays");
    assert!(!effectcraft_ui_egui::widgets::any_menu_open(&ctx), "the list closed");
    key(&mut h, Key::Escape);
    assert!(!has(&h, "edit.setup.create"), "the second Escape closes the dialog");
}

// ----------------------------------------------------------------------------- the Edit view

fn x_of(h: &Harness<'_, EffectcraftApp>, t: f64) -> f32 {
    let e = h.state().auto.find("edit.ruler").unwrap().clone();
    let (start, pps) = e.label.split_once(',').map(|(a, b)| (a.parse::<f64>().unwrap(), b.parse::<f64>().unwrap())).unwrap();
    e.rect[0] + 6.0 + ((t - start) * pps) as f32
}

/// Master sequence (30 s) with precomps A, B, C, D (4 s each) in the Project panel; D placed at
/// 0 s on V1. Returns (harness, [a, b, c, d]).
fn edit_harness(height: f32) -> (Harness<'static, EffectcraftApp>, [u64; 4]) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": FPS, "duration": 30})).unwrap();
    let master = s.active_comp_id().unwrap().0;
    let mut ids = [0u64; 4];
    for (i, name) in ["A", "B", "C", "D"].iter().enumerate() {
        ids[i] = s.execute("comp.new", json!({"name": name, "width": 160, "height": 90, "frameRate": FPS, "duration": 4, "open": false})).unwrap()["comp"]
            .as_u64()
            .unwrap();
    }
    s.execute("comp.open", json!({"comp": master})).unwrap();
    s.execute("clip.add", json!({"item": ids[3], "lane": 0, "time": 0})).unwrap();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, height)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    (h, ids)
}

fn item_spans(h: &Harness<'_, EffectcraftApp>, items: &[u64]) -> Vec<(u64, f64, f64)> {
    let c = h.state().session.active_comp().unwrap();
    let mut v: Vec<(u64, f64, f64)> = c
        .layers
        .iter()
        .filter_map(|l| l.source.item().map(|i| i.0).filter(|i| items.contains(i)).map(|i| (i, l.in_point.seconds(), l.out_point.seconds())))
        .collect();
    v.sort_by(|a, b| a.1.total_cmp(&b.1));
    v
}

fn select_items(h: &mut Harness<'_, EffectcraftApp>, items: &[u64]) {
    h.state_mut().session.state.project_selection = items.iter().map(|i| effectcraft_engine::project::ItemId(*i)).collect();
    h.run_steps(2);
}

fn drag(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2) {
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    for k in 1..=12 {
        h.event(Event::PointerMoved(from + (to - from) * (k as f32 / 12.0)));
        h.step();
    }
    h.event(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

// ----------------------------------------------------------------------------- item 2

/// The clip menu is taller than a short window: it scrolls, and its last row is reachable.
#[test]
fn the_edit_clip_menu_scrolls_to_its_last_row() {
    let _turn = crate::common::turn();
    let (mut h, ids) = edit_harness(640.0);
    let id = h.state().session.active_comp().unwrap().layers.iter().find(|l| l.source.item().map(|i| i.0) == Some(ids[3])).unwrap().id.0;
    {
        let at = rect(&h, &format!("edit.clip.{id}.video")).center();
        right_click(&mut h, at);
    }

    let screen_h = 640.0;
    let anchor = egui_kittest::kittest::Queryable::query_all_by_label_contains(&h, "Duplicate").last().expect("the clip menu is open").rect().center();
    for _ in 0..40 {
        if menu_row(&h, "Show in Media").is_some_and(|n| n.rect().max.y <= screen_h - 4.0) {
            break;
        }
        wheel(&mut h, anchor, -120.0);
    }
    let row = menu_row(&h, "Show in Media").expect("the row exists").rect();
    assert!(row.max.y <= screen_h - 4.0, "Show in Media is on screen after scrolling: {row:?}");
    click(&mut h, row.center());
    assert!(menu_row(&h, "Show in Media").is_none(), "the click ran the row and closed the menu");
}

// ----------------------------------------------------------------------------- item 3

/// Add to Composition on a selected item adds every selected item.
#[test]
fn add_to_composition_adds_the_whole_selection() {
    let _turn = crate::common::turn();
    let (mut h, [a, b, c, _]) = edit_harness(1000.0);
    select_items(&mut h, &[a, b, c]);
    {
        let at = rect(&h, &format!("project.item.{b}.name")).center();
        right_click(&mut h, at);
    }

    menu_pick(&mut h, &["Add to Timeline"]);
    let layers = h.state().session.active_comp().unwrap().layers.iter().filter_map(|l| l.source.item().map(|i| i.0)).collect::<Vec<_>>();
    for it in [a, b, c] {
        assert_eq!(layers.iter().filter(|i| **i == it).count(), 1, "item {it} was added once: {layers:?}");
    }
}

/// New Sequence from Footage on a selection makes one sequence with every selected item end to end.
#[test]
fn new_sequence_from_footage_holds_the_whole_selection() {
    let _turn = crate::common::turn();
    let (mut h, [a, b, c, _]) = edit_harness(1000.0);
    select_items(&mut h, &[a, b, c]);
    let master = h.state().session.active_comp_id();
    {
        let at = rect(&h, &format!("project.item.{a}.name")).center();
        right_click(&mut h, at);
    }

    menu_pick(&mut h, &["New Timeline from Media"]);
    assert_ne!(h.state().session.active_comp_id(), master, "the new sequence is open");
    let spans = item_spans(&h, &[a, b, c]);
    assert_eq!(spans.len(), 3, "{spans:?}");
    assert_eq!(spans.iter().map(|s| s.0).collect::<Vec<_>>(), vec![a, b, c], "in selection order");
    for w in spans.windows(2) {
        assert!((w[0].2 - w[1].1).abs() < 1e-6, "butted: {spans:?}");
    }
}

/// A selection dragged to a track of the Edit timeline lands end to end from the drop point.
#[test]
fn dragging_a_selection_to_the_edit_timeline_adds_every_item_end_to_end() {
    let _turn = crate::common::turn();
    let (mut h, [a, b, c, _]) = edit_harness(1000.0);
    select_items(&mut h, &[a, b, c]);
    let from = rect(&h, &format!("project.item.{a}.name")).center();
    let v2 = rect(&h, "edit.track.v.1");
    let to = pos2(x_of(&h, 10.0), v2.center().y);
    drag(&mut h, from, to);
    let spans = item_spans(&h, &[a, b, c]);
    assert_eq!(spans.len(), 3, "{spans:?}");
    assert_eq!(spans.iter().map(|s| s.0).collect::<Vec<_>>(), vec![a, b, c], "in selection order");
    let near = |x: f64, y: f64| (x - y).abs() <= 1.0 / FPS + 1e-6;
    assert!(near(spans[0].1, 10.0) && near(spans[0].2, 14.0), "{spans:?}");
    assert!(near(spans[1].1, 14.0) && near(spans[2].1, 18.0) && near(spans[2].2, 22.0), "{spans:?}");
}

// ----------------------------------------------------------------------------- item 4

/// Layer > Time > Edit Speed Curve from the Edit view opens the speed graph. in the
/// Curves panel; the sequence stays in the Edit view (it used to switch to the Layer view).
#[test]
fn edit_speed_curve_from_the_edit_view_opens_the_curves_speed_graph() {
    let _turn = crate::common::turn();
    let (mut h, ids) = edit_harness(1000.0);
    let id = h.state().session.active_comp().unwrap().layers.iter().find(|l| l.source.item().map(|i| i.0) == Some(ids[3])).unwrap().id.0;
    h.state_mut().session.execute("layer.select", json!({"layers": [id]})).unwrap();
    h.run_steps(2);
    assert!(effectcraft_ui_egui::panels::edit_timeline::edit_view(h.state()));
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "timeline.editSpeedCurve", json!({"layer": id})).unwrap();
    h.run_steps(3);
    assert!(effectcraft_ui_egui::panels::edit_timeline::edit_view(h.state()), "the sequence stays in the Edit view");
    assert!(effectcraft_ui_egui::dock::WorkspaceExt::is_open(&h.state().ui.dock, PanelKind::CurveEditor), "Curves is open");
    let curves = &h.state().ui.curves;
    assert!(curves.tab == effectcraft_ui_egui::panels::curves::CurvesTab::Graph && curves.view.graph_mode == "speed", "Curves shows the speed graph");
}

// ----------------------------------------------------------------------------- item 5

/// A short Tracker panel scrolls, and Apply is reachable.
#[test]
fn the_tracker_panel_scrolls_to_apply() {
    let _turn = crate::common::turn();
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Track", "width": 640, "height": 360, "duration": 2})).unwrap();
    s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080"})).unwrap();
    s.execute("layer.newSolid", json!({"name": "Target", "width": 80, "height": 80})).unwrap();
    s.execute("layer.select", json!({"layers": ["Plate"]})).unwrap();
    let mut app = EffectcraftApp::new(s);
    app.show_panel(PanelKind::Tracker);
    let mut h = Harness::builder().with_size(vec2(1600.0, 420.0)).build_eframe(|_| app);
    h.run_steps(4);
    {
        let at = rect(&h, "tracker.trackMotion").center();
        click(&mut h, at);
    }

    h.run_steps(2);
    let top = rect(&h, "tracker.motionSource").center();
    let apply0 = rect(&h, "tracker.apply");
    eprintln!("tracker: apply {apply0:?}, source {top:?}");
    for _ in 0..30 {
        if h.state().dialog.is_some() {
            break;
        }
        // Scroll until Apply is inside the panel (its view ends near y 203 here), then click it
        // without a wheel in that step. the panel grew past the view by more
        // than Apply's overhang, so scrolling to the end carries Apply out at the top, and a click
        // while the area still scrolls doesn't land.
        let at = rect(&h, "tracker.apply").center();
        if at.y > 190.0 {
            wheel(&mut h, top, -40.0);
        } else {
            click(&mut h, at);
        }
    }
    assert_eq!(h.state().dialog, Some(Dialog::TrackApply), "Apply was reached and clicked");
}

/// File > Find gives the Project panel's search the keyboard.
#[test]
fn find_focuses_the_project_search() {
    let _turn = crate::common::turn();
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "duration": 4})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "app.find", json!({})).unwrap();
    h.run_steps(2);
    h.event(Event::Text("zz".into()));
    h.run_steps(2);
    assert_eq!(h.state().ui.project_search, "zz");
}

// -----------------------------------------------------------------------------

/// Footage for the review's tests: `*.wav` is 3 s of sound only, `*.glb` a 3D model, anything else
/// 4 s of picture with sound.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> Result<effectcraft_engine::project::Footage, String> {
        use effectcraft_engine::project::{Footage, FootageKind};
        use effectcraft_engine::time::{FrameRate, Tick};
        let (kind, video, audio, secs) = if path.ends_with(".wav") {
            (FootageKind::Audio, false, true, 3.0)
        } else if path.ends_with(".glb") {
            (FootageKind::Model, true, false, 4.0)
        } else {
            (FootageKind::Video, true, true, 4.0)
        };
        Ok(Footage {
            path: path.to_string(),
            kind,
            width: 320,
            height: 180,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(secs),
            has_video: video,
            has_audio: audio,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// [`edit_harness`] with `paths` imported (in this order) after the four precomps.
fn media_harness(paths: &[&str]) -> (Harness<'static, EffectcraftApp>, [u64; 4], Vec<u64>) {
    let (mut h, ids) = edit_harness(1000.0);
    let s = &mut h.state_mut().session;
    s.importer = Some(std::sync::Arc::new(Media));
    let items: Vec<u64> = paths.iter().map(|p| s.execute("file.import", json!({"paths": [p]})).unwrap()["items"][0].as_u64().unwrap()).collect();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(4);
    h.state_mut().dialog = None; // the import's form
    h.run_steps(2);
    (h, ids, items)
}

/// Item 1 for Export: Escape on the open Output Module list keeps the dialog; a second Escape
/// closes it.
#[test]
fn escape_on_an_open_list_keeps_export_open() {
    let _turn = crate::common::turn();
    let (mut h, _) = edit_harness(1000.0);
    let ctx = h.ctx.clone();
    {
        let at = rect(&h, "edit.toolbar.export").center();
        click(&mut h, at);
    }
    h.run_steps(4);
    assert!(has(&h, "edit.export.ok"), "the Export dialog is open");
    {
        let at = rect(&h, "edit.export.format").center();
        click(&mut h, at);
    }
    assert!(effectcraft_ui_egui::widgets::any_menu_open(&ctx), "the Format list is open");
    key(&mut h, Key::Escape);
    h.run_steps(2);
    assert!(has(&h, "edit.export.ok"), "the dialog stays");
    assert!(!effectcraft_ui_egui::widgets::any_menu_open(&ctx), "the list closed");
    key(&mut h, Key::Escape);
    h.run_steps(2);
    assert!(!has(&h, "edit.export.ok"), "the second Escape closes the dialog");
}

/// Item 1 for Remove Filler Words (a clip with sound; no transcript or speech model is needed to
/// open it): Escape on the open Join list keeps the dialog; a second Escape closes it.
#[test]
fn escape_on_an_open_list_keeps_remove_filler_words_open() {
    let _turn = crate::common::turn();
    let (mut h, _, items) = media_harness(&["/m/talk.mp4"]);
    h.state_mut().session.execute("clip.add", json!({"item": items[0], "lane": 0, "time": 10})).unwrap();
    h.run_steps(2);
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "edit.removeFillersDialog", json!({})).unwrap();
    h.run_steps(4);
    assert!(has(&h, "cleanup.fillers.cancel"), "the dialog is open");
    {
        let at = rect(&h, "cleanup.fillers.join").center();
        click(&mut h, at);
    }
    assert!(effectcraft_ui_egui::widgets::any_menu_open(&ctx), "the Join list is open");
    key(&mut h, Key::Escape);
    h.run_steps(2);
    assert!(has(&h, "cleanup.fillers.cancel"), "the dialog stays");
    assert!(!effectcraft_ui_egui::widgets::any_menu_open(&ctx), "the list closed");
    key(&mut h, Key::Escape);
    h.run_steps(2);
    assert!(!has(&h, "cleanup.fillers.cancel"), "the second Escape closes the dialog");
}

/// Item 3, insert mode (Ripple on): a dropped selection goes in end to end from the drop point,
/// pushing the clip it lands in; one Undo takes the whole drop back.
#[test]
fn a_selection_dropped_in_insert_mode_goes_in_end_to_end_and_undoes_in_one_step() {
    let _turn = crate::common::turn();
    let (mut h, [a, b, c, d]) = edit_harness(1000.0);
    h.state_mut().session.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    h.run_steps(2);
    let before = h.state().session.active_comp().unwrap().layers.len();
    select_items(&mut h, &[a, b, c]);
    let from = rect(&h, &format!("project.item.{a}.name")).center();
    let v1 = rect(&h, "edit.track.v.0");
    let to = pos2(x_of(&h, 2.0), v1.center().y);
    drag(&mut h, from, to);
    let near = |x: f64, y: f64| (x - y).abs() <= 1.0 / FPS + 1e-6;
    let spans = item_spans(&h, &[a, b, c]);
    assert_eq!(spans.iter().map(|s| s.0).collect::<Vec<_>>(), vec![a, b, c], "{spans:?}");
    assert!(near(spans[0].1, 2.0) && near(spans[1].1, 6.0) && near(spans[2].1, 10.0) && near(spans[2].2, 14.0), "summed spans: {spans:?}");
    let ds = item_spans(&h, &[d]);
    assert!(ds.iter().any(|s| near(s.1, 0.0) && near(s.2, 2.0)) && ds.iter().any(|s| near(s.1, 14.0) && near(s.2, 16.0)), "D split and pushed: {ds:?}");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(2);
    assert_eq!(h.state().session.active_comp().unwrap().layers.len(), before, "one Undo takes the whole drop back");
    assert!(item_spans(&h, &[a, b, c]).is_empty());
    let ds = item_spans(&h, &[d]);
    assert!(ds.len() == 1 && near(ds[0].1, 0.0) && near(ds[0].2, 4.0), "D whole again: {ds:?}");
}

/// Item 3, overwrite mode with sound-only footage in the selection: every item lands end to end
/// in selection order over the clip it lands on.
#[test]
fn a_mixed_selection_dropped_in_overwrite_mode_lands_end_to_end() {
    let _turn = crate::common::turn();
    let (mut h, [_, _, _, d], items) = media_harness(&["/m/a.mp4", "/m/b.wav", "/m/c.mp4"]);
    select_items(&mut h, &items);
    let from = rect(&h, &format!("project.item.{}.name", items[0])).center();
    let v1 = rect(&h, "edit.track.v.0");
    let to = pos2(x_of(&h, 2.0), v1.center().y);
    drag(&mut h, from, to);
    let near = |x: f64, y: f64| (x - y).abs() <= 1.0 / FPS + 1e-6;
    let spans = item_spans(&h, &items);
    assert_eq!(spans.iter().map(|s| s.0).collect::<Vec<_>>(), items, "{spans:?}");
    assert!(near(spans[0].1, 2.0) && near(spans[1].1, 6.0) && near(spans[2].1, 9.0) && near(spans[2].2, 13.0), "{spans:?}");
    let ds = item_spans(&h, &[d]);
    assert!(ds.len() == 1 && near(ds[0].1, 0.0) && near(ds[0].2, 2.0), "D overwritten from 2 s: {ds:?}");
}

/// A 3D model in a dragged selection stays out (it can't be a clip) instead of
/// failing the whole drop.
#[test]
fn a_3d_model_in_a_dropped_selection_is_left_out() {
    let _turn = crate::common::turn();
    let (mut h, _, items) = media_harness(&["/m/a.mp4", "/m/m.glb", "/m/c.mp4"]);
    select_items(&mut h, &items);
    let from = rect(&h, &format!("project.item.{}.name", items[0])).center();
    let v2 = rect(&h, "edit.track.v.1");
    let to = pos2(x_of(&h, 10.0), v2.center().y);
    drag(&mut h, from, to);
    let spans = item_spans(&h, &items);
    assert_eq!(spans.iter().map(|s| s.0).collect::<Vec<_>>(), vec![items[0], items[2]], "status `{}`: {spans:?}", h.state().ui.status);
    assert!((spans[0].2 - spans[1].1).abs() < 1e-6, "butted: {spans:?}");
}

/// The viewer's Edit-view clip menu (the same rows plus the viewer's own) scrolls in
/// a short window too, and its Show in Media is reachable.
#[test]
fn the_viewer_clip_menu_scrolls_to_reveal_in_project() {
    let _turn = crate::common::turn();
    let (mut h, ids) = edit_harness(640.0);
    let id = h.state().session.active_comp().unwrap().layers.iter().find(|l| l.source.item().map(|i| i.0) == Some(ids[3])).unwrap().id.0;
    h.state_mut().session.execute("layer.select", json!({"layers": [id]})).unwrap();
    h.run_steps(2);
    {
        let c = rect(&h, "viewer.comp");
        right_click(&mut h, c.center());
    }
    assert!(menu_row(&h, "Copy Frame to Clipboard").is_some(), "the viewer's menu is open");
    let screen_h = 640.0;
    let anchor = egui_kittest::kittest::Queryable::query_all_by_label_contains(&h, "Duplicate").last().expect("the clip rows are in it").rect().center();
    for _ in 0..40 {
        if menu_row(&h, "Show in Media").is_some_and(|n| n.rect().max.y <= screen_h - 4.0) {
            break;
        }
        wheel(&mut h, anchor, -120.0);
    }
    let row = menu_row(&h, "Show in Media").expect("the row exists").rect();
    assert!(row.max.y <= screen_h - 4.0, "Show in Media is on screen after scrolling: {row:?}");
    let copy = menu_row(&h, "Copy Frame to Clipboard").expect("the viewer's row").rect();
    assert!(copy.max.y <= screen_h, "the viewer's own rows stay on screen: {copy:?}");
    click(&mut h, row.center());
    assert!(menu_row(&h, "Show in Media").is_none(), "the click ran the row and closed the menu");
}
