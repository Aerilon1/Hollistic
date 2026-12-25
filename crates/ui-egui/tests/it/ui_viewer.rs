//! Headless checks for the Composition viewer's interaction parity: bottom bar order, region of
//! interest drawing, rulers and guides, snapping, the shape Pen and motion-path key drags
//! (egui_kittest, UI logic only).

use crate::gpu_test::RenderSerial;
use effectcraft_engine::Session;
use effectcraft_engine::commands::shape_tool::PaintKind;
use effectcraft_engine::project::LayerId;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::state::Tool;
use egui::{Event, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

fn app() -> EffectcraftApp {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "View", "width": 640, "height": 360, "duration": 4})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080", "width": 640, "height": 360})).unwrap();
    s.execute("layer.newSolid", json!({"name": "Box", "color": "#e04020", "width": 80, "height": 80})).unwrap();
    s.execute("edit.deselectAll", json!({})).unwrap();
    EffectcraftApp::new(s)
}

fn harness() -> Harness<'static, EffectcraftApp> {
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| app());
    h.run_steps(3);
    h
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}"));
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn click(h: &mut Harness<'_, EffectcraftApp>, p: Pos2) {
    h.input_mut().events.push(Event::PointerMoved(p));
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() });
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() });
    h.run_steps(2);
}

fn drag(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2) {
    h.input_mut().events.push(Event::PointerMoved(from));
    h.input_mut().events.push(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() });
    h.step();
    for i in 1..=8 {
        h.input_mut().events.push(Event::PointerMoved(from + (to - from) * (i as f32 / 8.0)));
        h.step();
    }
    h.input_mut().events.push(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() });
    h.run_steps(2);
}

/// Frame stepping is optional, and consumes the whole wheel gesture including its
/// smoothed tail. Ctrl/Cmd+wheel still zooms.
#[test]
fn mouse_wheel_over_the_monitor_scrubs_frames() {
    let mut h = harness();
    h.state_mut().session.execute("prefs.set", json!({"key": "general.viewerWheelScrubbing", "value": true})).unwrap();
    let p = rect(&h, "viewer.area").center();
    h.input_mut().events.push(Event::PointerMoved(p));
    h.step();
    let t0 = h.state().session.time();
    let line = |dy: f32, modifiers: egui::Modifiers| Event::MouseWheel {
        unit: egui::MouseWheelUnit::Line,
        delta: vec2(0.0, dy),
        modifiers,
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Wheel,
    };
    let z0 = h.state().ui.viewer.zoom;
    h.input_mut().events.push(line(1.0, egui::Modifiers::NONE));
    h.step();
    let t1 = h.state().session.time();
    for _ in 0..20 {
        assert_eq!(h.state().ui.viewer.zoom, z0, "frame wheel must never zoom");
        h.step();
    }
    assert!(t1 > t0, "wheel up advanced the playhead ({t0:?} -> {t1:?})");
    h.input_mut().events.push(line(-2.0, egui::Modifiers::NONE));
    h.step();
    assert!(h.state().session.time() < t1, "two lines back moves before the single line forward");
    let z0 = h.state().ui.viewer.zoom;
    let t2 = h.state().session.time();
    let mods = egui::Modifiers { ctrl: true, command: true, ..Default::default() };
    h.input_mut().events.push(line(3.0, mods));
    h.step();
    assert_eq!(h.state().session.time(), t2, "Ctrl+wheel must not scrub");
    assert_ne!(h.state().ui.viewer.zoom, z0, "Ctrl+wheel still zooms");
}

#[test]
fn mouse_wheel_zooms_by_default_without_stepping_frames() {
    let mut h = harness();
    assert!(!h.state().session.prefs.general.viewer_wheel_scrubbing);
    let p = rect(&h, "viewer.area").center();
    h.input_mut().events.push(Event::PointerMoved(p));
    h.step();
    let t0 = h.state().session.time();
    let z0 = h.state().ui.viewer.zoom;
    h.input_mut().events.push(Event::MouseWheel {
        unit: egui::MouseWheelUnit::Line,
        delta: vec2(0.0, 1.0),
        modifiers: egui::Modifiers::NONE,
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Wheel,
    });
    h.run_steps(20);
    assert_eq!(h.state().session.time(), t0);
    assert_ne!(h.state().ui.viewer.zoom, z0);
}

/// Comp pixel → screen point.
fn screen(h: &Harness<'_, EffectcraftApp>, p: [f32; 2]) -> Pos2 {
    let c = rect(h, "viewer.comp");
    let z = c.width() / 640.0;
    c.min + vec2(p[0] * z, p[1] * z)
}

fn selection_harness() -> Harness<'static, EffectcraftApp> {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Selection", "width": 640, "height": 360, "duration": 4})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    for name in ["Back", "Front"] {
        s.execute("layer.newSolid", json!({"name": name, "color": "#406080", "width": 80, "height": 80})).unwrap();
    }
    s.execute("edit.deselectAll", json!({})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(move |_| EffectcraftApp::new(s));
    h.run_steps(3);
    h
}

#[test]
fn viewer_click_selects_the_painted_group_inside_a_shape_layer() {
    let mut h = harness();
    let (layer, left, right) = {
        let s = &mut h.state_mut().session;
        let left = s.execute("shape.newShape", json!({"kind": "rect", "position": [200, 150], "size": [100, 100], "fill": "#ff8800"})).unwrap();
        let layer = left["layer"].as_u64().unwrap();
        let right = s
            .execute(
                "shape.newShape",
                json!({
                    "layer": layer,
                    "kind": "ellipse",
                    "position": [260, 150],
                    "size": [100, 100],
                    "fill": "#0088ff"
                }),
            )
            .unwrap();
        s.execute("edit.deselectAll", json!({})).unwrap();
        (LayerId(layer), left["group"].as_u64().unwrap(), right["group"].as_u64().unwrap())
    };
    h.run_steps(3);

    for (point, group) in [([200.0, 150.0], left), ([260.0, 150.0], right), ([230.0, 150.0], right)] {
        let target = screen(&h, point);
        click(&mut h, target);
        assert_eq!(h.state().session.state.selected_layers, [layer]);
        assert_eq!(h.state().session.state.selected_props, [(layer, group)]);
    }

    let s = &mut h.state_mut().session;
    let group = s.active_comp().unwrap().layer(layer).unwrap().props.find_group(right).unwrap();
    let opacity = group.sub("transform").unwrap().get("opacity").unwrap().uid;
    s.execute("prop.set", json!({"layer": layer.0, "prop": opacity, "value": 0.0})).unwrap();
    h.run_steps(40);
    let overlap = screen(&h, [230.0, 150.0]);
    click(&mut h, overlap);
    assert_eq!(h.state().session.state.selected_props, [(layer, left)], "transparent front paint does not intercept the pick");
}

#[test]
fn viewer_click_selects_a_group_on_its_projecting_stroke_cap() {
    let mut h = harness();
    let (layer, group) = {
        let s = &mut h.state_mut().session;
        let path = s.execute("shape.newPath", json!({"vertices": [[200, 120], [300, 220]], "fill": false, "stroke": "#0088ff", "strokeWidth": 40})).unwrap();
        let layer = LayerId(path["layer"].as_u64().unwrap());
        let group = path["group"].as_u64().unwrap();
        let shape_layer = s.active_comp().unwrap().layer(layer).unwrap();
        let cap = shape_layer.props.find_group(group).unwrap().prop("contents/stroke/cap").unwrap().uid;
        s.execute("prop.set", json!({"layer": layer.0, "prop": cap, "value": 2})).unwrap();
        s.execute("shape.newShape", json!({"layer": layer.0, "kind": "rect", "position": [230, 155], "size": [10, 10], "fill": "#ff8800"})).unwrap();
        s.execute("edit.deselectAll", json!({})).unwrap();
        (layer, group)
    };
    h.run_steps(3);

    // The usual layer bounds reach x=320, but the diagonal projecting cap reaches beyond them.
    let cap = screen(&h, [324.0, 220.0]);
    click(&mut h, cap);
    assert_eq!(h.state().session.state.selected_props, [(layer, group)]);
}

#[test]
fn viewer_click_skips_hidden_and_unsoloed_layers() {
    for switch in ["video", "solo"] {
        let mut h = selection_harness();
        let comp = h.state().session.active_comp().unwrap();
        let (front, back) = (comp.layers[0].id, comp.layers[1].id);
        let at = screen(&h, [320.0, 180.0]);
        click(&mut h, at);
        assert_eq!(h.state().session.state.selected_layers, vec![front]);
        let s = &mut h.state_mut().session;
        let (target, value) = if switch == "video" { (front, false) } else { (back, true) };
        s.execute("layer.setSwitch", json!({"layers": [target.0], "switch": switch, "value": value})).unwrap();
        s.execute("edit.deselectAll", json!({})).unwrap();
        h.run_steps(40); // Start a new click rather than a double-click.
        click(&mut h, at);
        assert_eq!(h.state().session.state.selected_layers, vec![back], "{switch}");
    }
}

#[test]
fn viewer_marquee_skips_hidden_and_unsoloed_layers() {
    for switch in ["video", "solo"] {
        let mut h = selection_harness();
        let comp = h.state().session.active_comp().unwrap();
        let (front, back) = (comp.layers[0].id, comp.layers[1].id);
        let (target, value) = if switch == "video" { (front, false) } else { (back, true) };
        h.state_mut().session.execute("layer.setSwitch", json!({"layers": [target.0], "switch": switch, "value": value})).unwrap();
        h.run_steps(3);
        let (from, to) = (screen(&h, [250.0, 110.0]), screen(&h, [390.0, 250.0]));
        drag(&mut h, from, to);
        assert_eq!(h.state().session.state.selected_layers, vec![back], "{switch}");
    }
}

#[test]
fn viewer_click_does_not_pick_through_hidden_or_locked_solo_layers() {
    for switch in ["video", "lock"] {
        let mut h = selection_harness();
        let front = h.state().session.active_comp().unwrap().layers[0].id;
        let s = &mut h.state_mut().session;
        s.execute("layer.setSwitch", json!({"layers": [front.0], "switch": "solo", "value": true})).unwrap();
        s.execute("layer.setSwitch", json!({"layers": [front.0], "switch": switch, "value": switch == "lock"})).unwrap();
        h.run_steps(3);
        let at = screen(&h, [320.0, 180.0]);
        click(&mut h, at);
        assert!(h.state().session.state.selected_layers.is_empty(), "{switch}");
    }
}

/// Solo is not time-dependent (as in After Effects): outside the soloed layer's in-out range the
/// viewer shows nothing, so neither the soloed layer nor the others can be picked.
#[test]
fn viewer_click_picks_nothing_while_the_solo_layer_is_inactive() {
    let mut h = selection_harness();
    let comp = h.state().session.active_comp().unwrap();
    let (front, back) = (comp.layers[0].id, comp.layers[1].id);
    let s = &mut h.state_mut().session;
    s.execute("layer.setSwitch", json!({"layers": [front.0], "switch": "solo", "value": true})).unwrap();
    let cid = s.active_comp_id().unwrap();
    std::sync::Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().layer_mut(front).unwrap().in_point = effectcraft_engine::time::Tick::from_seconds_f64(1.0);
    h.run_steps(3);
    let at = screen(&h, [320.0, 180.0]);
    click(&mut h, at);
    assert!(h.state().session.state.selected_layers.is_empty(), "{back:?} stays excluded by solo");
}

/// A click, left or right, selects the topmost layer under the pointer, even over a selected
/// layer behind it; a drag still moves a selected layer behind others.
#[test]
fn viewer_click_selects_the_topmost_layer_and_a_drag_moves_the_selected_one() {
    let mut h = selection_harness();
    let comp = h.state().session.active_comp().unwrap();
    let (front, back) = (comp.layers[0].id, comp.layers[1].id);
    h.state_mut().session.execute("layer.select", json!({"layers": [back.0]})).unwrap();
    h.run_steps(3);
    let at = screen(&h, [320.0, 180.0]);
    click(&mut h, at);
    assert_eq!(h.state().session.state.selected_layers, vec![front], "a click selects the layer in front of the selected one (#1535)");
    // A right-click selects what a left click would, so the menu acts on the layer in front,
    // here where both layers cover the pointer and the layer behind is selected.
    h.state_mut().session.execute("layer.select", json!({"layers": [back.0]})).unwrap();
    h.run_steps(3);
    for pressed in [true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Default::default() });
        h.step();
    }
    h.run_steps(2);
    assert_eq!(h.state().session.state.selected_layers, vec![front], "a right-click selects the layer in front");
    h.key_press(egui::Key::Escape);
    h.run_steps(3);
    h.state_mut().session.execute("layer.select", json!({"layers": [back.0]})).unwrap();
    h.run_steps(40);
    let (front0, back0) = (position_and_anchor(&h, front).0, position_and_anchor(&h, back).0);
    drag(&mut h, at, at + vec2(60.0, 0.0));
    assert_eq!(h.state().session.state.selected_layers, vec![back]);
    assert_eq!(position_and_anchor(&h, front).0, front0, "the layer in front stays");
    assert!(position_and_anchor(&h, back).0[0] > back0[0] + 10.0, "the selected layer behind moves");
    h.state_mut().session.execute("edit.deselectAll", json!({})).unwrap();
    h.run_steps(40);
    let at = screen(&h, [300.0, 180.0]);
    click(&mut h, at);
    assert_eq!(h.state().session.state.selected_layers, vec![front], "nothing selected: the topmost layer");
}

/// A click, left or right, on a path of the selected layer, where a layer in front covers it, stays
/// on that path's layer rather than selecting the layer in front, so a double-click there
/// free-transforms the path (#1535 keeps this from `pick`).
#[test]
fn viewer_double_click_on_a_covered_path_of_the_selected_layer_free_transforms_it() {
    let mut h = selection_harness();
    let comp = h.state().session.active_comp().unwrap();
    let back = comp.layers[1].id;
    let s = &mut h.state_mut().session;
    s.execute("layer.select", json!({"layers": [back.0]})).unwrap();
    // In Back's own space (80×80): its top edge runs through comp (320, 150), under Front.
    s.execute("mask.new", json!({"layer": back.0, "vertices": [[10, 10], [70, 10], [70, 70], [10, 70]], "closed": true})).unwrap();
    h.run_steps(40);
    let at = screen(&h, [320.0, 150.0]);
    h.input_mut().events.push(Event::PointerMoved(at));
    h.step();
    // A right-click there acts on the path's layer too, as a left click does.
    for pressed in [true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Default::default() });
        h.step();
    }
    h.run_steps(2);
    assert_eq!(h.state().session.state.selected_layers, vec![back], "a right-click on the path keeps its layer");
    h.key_press(egui::Key::Escape);
    h.run_steps(40);
    // Two clicks a frame apart: the first selects as a click does, the second double-clicks.
    for _ in 0..2 {
        for pressed in [true, false] {
            h.input_mut().events.push(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() });
        }
        h.step();
    }
    h.run_steps(3);
    assert_eq!(h.state().session.state.selected_layers, vec![back], "the path's layer stays selected");
    assert_eq!(h.state().session.state.selected_vertices.len(), 4, "all the path's points are selected");
    assert!(h.state().auto.find("viewer.freeTransform.handle.0").is_some(), "the free-transform box is up");
}

/// A double-click where a precomp layer covers the selected layer opens the precomp: like a single
/// click, it acts on the topmost layer, which its first click selects.
#[test]
fn viewer_double_click_opens_the_topmost_layer_over_a_selected_one() {
    let mut s = Session::default();
    let inner = s.execute("comp.new", json!({"name": "Inner", "width": 80, "height": 80, "duration": 4})).unwrap()["comp"].as_u64().unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    s.execute("comp.new", json!({"name": "Main", "width": 640, "height": 360, "duration": 4})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    s.execute("layer.newSolid", json!({"name": "Back", "color": "#406080", "width": 200, "height": 200})).unwrap();
    s.execute("layer.addItem", json!({"item": "Inner"})).unwrap();
    let back = s.active_comp().unwrap().layers[1].id;
    s.execute("layer.select", json!({"layers": [back.0]})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(move |_| EffectcraftApp::new(s));
    h.run_steps(40);
    let at = screen(&h, [320.0, 180.0]);
    h.input_mut().events.push(Event::PointerMoved(at));
    h.step();
    // Two clicks a frame apart: the first selects as a click does, the second double-clicks.
    for _ in 0..2 {
        for pressed in [true, false] {
            h.input_mut().events.push(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() });
        }
        h.step();
    }
    h.run_steps(3);
    assert_eq!(h.state().session.active_comp_id().map(|c| c.0), Some(inner), "the precomp in front opens");
}

/// Each composition keeps its Resolution, saved with the project as in After Effects: chosen for
/// comp A in the viewer's popup, it is still A's after showing comp B, costs no undo step, keeps
/// A's cached frames and is read back from the saved file.
#[test]
fn each_comp_keeps_its_viewer_resolution() {
    use effectcraft_ui_egui::state::Resolution;
    let mut h = harness();
    let a = h.state().session.active_comp_id().unwrap();
    let content = |h: &Harness<'_, EffectcraftApp>, c| {
        let s = h.state();
        s.frames.content_of(&s.session.project, s.session.revision, c)
    };
    let (before, steps) = (content(&h, a), h.state().session.history.undo.len());
    for id in ["viewer.resolution", "viewer.resolutionItem.2"] {
        let at = rect(&h, id).center();
        click(&mut h, at);
    }
    assert_eq!(h.state().viewer_res(), Resolution::Half);
    assert_eq!(h.state().session.project.comp(a).unwrap().resolution, Resolution::Half);
    assert_eq!(h.state().session.history.undo.len(), steps, "no undo step");
    assert_eq!(content(&h, a), before, "the comp's cached frames stay valid");
    // Comp B starts at Auto and gets its own (here through the control channel's `ui.set`).
    h.state_mut().session.execute("comp.new", json!({"name": "Other", "width": 320, "height": 180, "duration": 2})).unwrap();
    h.state_mut().session.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    h.run_steps(3);
    let b = h.state().session.active_comp_id().unwrap();
    assert_ne!(a, b);
    assert_eq!(h.state().viewer_res(), Resolution::Auto);
    let (req, _reply) = effectcraft_ui_egui::control::ControlRequest::new("ui.set", json!({"viewer": {"res": "quarter"}}));
    let ctx = h.ctx.clone();
    let now = h.state().now();
    let _ = effectcraft_ui_egui::control::handle(h.state_mut(), &ctx, &req, now);
    assert_eq!(h.state().viewer_res(), Resolution::Quarter);
    let ctx = h.ctx.clone();
    assert_eq!(effectcraft_ui_egui::control::inspect(h.state(), &ctx)["ui"]["viewer"]["res"], json!("Quarter"));
    // Back to comp A: its resolution again.
    h.state_mut().session.open_comp(a);
    h.run_steps(3);
    assert_eq!(h.state().viewer_res(), Resolution::Half);
    assert!(h.state().viewer_scale(1.0, 1.0) == 0.5);
    // Saved and opened again.
    let path = std::env::temp_dir().join(format!("ec-viewer-res-{}.ecproj", std::process::id()));
    h.state_mut().session.execute("file.saveAs", json!({"path": path.to_string_lossy()})).unwrap();
    let mut s = Session::default();
    s.execute("file.open", json!({"path": path.to_string_lossy()})).unwrap();
    let _ = std::fs::remove_file(&path);
    s.open_comp(b);
    let app = EffectcraftApp::new(s);
    assert_eq!(app.viewer_res(), Resolution::Quarter);
    assert_eq!(app.session.project.comp(a).unwrap().resolution, Resolution::Half);
}

/// Hollistic: the bar's visible set, in order, and nothing else: the region of
/// interest, channels and snapshots are in the "…" menu; exposure and Fast Previews are gone.
#[test]
fn bottom_bar_shows_the_hollistic_set() {
    let h = harness();
    let order = ["viewer.magnification", "viewer.resolution", "viewer.transparency", "viewer.masks", "viewer.grid", "viewer.more", "viewer.timecode"];
    let xs: Vec<f32> = order.iter().map(|id| rect(&h, id).min.x).collect();
    assert!(xs.windows(2).all(|w| w[0] < w[1]), "{xs:?}");
    let mag = &h.state().auto.find("viewer.magnification").unwrap().label;
    assert_eq!(mag, "Magnification");
    for gone in ["viewer.fastPreviews", "viewer.roi", "viewer.channel", "viewer.resetExposure", "viewer.exposure", "viewer.snapshot", "viewer.showSnapshot"] {
        assert!(h.state().auto.find(gone).is_none(), "{gone} left the bar");
    }
}

/// Hollistic: Preview quality is Auto / Full / Half / Quarter, and folds in Fast Previews.
#[test]
fn preview_quality_offers_four_sizes_and_faster_dragging() {
    use effectcraft_ui_egui::state::Resolution;
    let mut h = harness();
    let at = rect(&h, "viewer.resolution").center();
    click(&mut h, at);
    let labels: Vec<String> = (0..6).filter_map(|i| h.state().auto.find(&format!("viewer.resolutionItem.{i}")).map(|e| e.label.clone())).collect();
    assert_eq!(labels, ["Auto", "Full", "Half", "Quarter", "Faster while dragging"]);
    let at = rect(&h, "viewer.resolutionItem.3").center();
    click(&mut h, at);
    assert_eq!(h.state().viewer_res(), Resolution::Quarter);
    for want in ["adaptive", "off"] {
        let at = rect(&h, "viewer.resolution").center();
        click(&mut h, at);
        let at = rect(&h, "viewer.resolutionItem.5").center();
        click(&mut h, at);
        assert_eq!(h.state().session.state.viewer.fast_previews.id(), want);
    }
}

/// Opens the viewer's "…" menu and clicks its row `i`.
fn more_item(h: &mut Harness<'_, EffectcraftApp>, i: usize) {
    let at = rect(h, "viewer.more").center();
    click(h, at);
    let at = rect(h, &format!("viewer.moreItem.{i}")).center();
    click(h, at);
}

#[test]
fn region_of_interest_is_drawn_in_the_viewer() {
    let mut h = harness();
    more_item(&mut h, 0);
    assert!(h.state().ui.viewer.roi_draw);
    let (a, b) = (screen(&h, [100.0, 50.0]), screen(&h, [300.0, 250.0]));
    drag(&mut h, a, b);
    let r = h.state().session.state.region_of_interest.expect("roi");
    assert!((r[0] - 100.0).abs() <= 2.0 && (r[1] - 50.0).abs() <= 2.0 && (r[2] - 200.0).abs() <= 3.0 && (r[3] - 200.0).abs() <= 3.0, "{r:?}");
    assert!(!h.state().ui.viewer.roi_draw);
    h.run_steps(3);
    assert!(h.state().auto.find("viewer.regionOfInterest").is_some());
    // The menu row clears it again.
    more_item(&mut h, 0);
    assert!(h.state().session.state.region_of_interest.is_none());
}

#[test]
fn rulers_make_guides_and_guides_move() {
    let mut h = harness();
    h.state_mut().ui.viewer.rulers = true;
    h.run_steps(3);
    let top = rect(&h, "viewer.ruler.top");
    let to = screen(&h, [0.0, 120.0]);
    drag(&mut h, pos2(to.x + 200.0, top.center().y), pos2(to.x + 200.0, to.y));
    let g = h.state().session.active_comp().unwrap().guides.clone();
    assert_eq!(g.len(), 1);
    assert!(!g[0].vertical && (g[0].position - 120.0).abs() <= 2.0, "{g:?}");
    // Drag the guide down with the Selection tool.
    let from = pos2(screen(&h, [500.0, 0.0]).x, screen(&h, [0.0, g[0].position as f32]).y);
    let to2 = pos2(from.x, screen(&h, [0.0, 200.0]).y);
    drag(&mut h, from, to2);
    let g = h.state().session.active_comp().unwrap().guides.clone();
    assert!((g[0].position - 200.0).abs() <= 2.0, "{g:?}");
}

#[test]
fn layer_drag_snaps_to_comp_centre_and_ctrl_disables() {
    let mut h = harness();
    let box_id = h.state().session.active_comp().unwrap().layers[0].id;
    h.state_mut().session.execute("prop.set", json!({"layer": box_id.0, "path": "transform/position", "value": [100, 100, 0]})).unwrap();
    h.run_steps(2);
    // Grab the box at its centre and drop it 3 px from the comp centre: it snaps there.
    let from = screen(&h, [100.0, 100.0]);
    let to = screen(&h, [323.0, 182.0]);
    drag(&mut h, from, to);
    let pos = |h: &Harness<'_, EffectcraftApp>| {
        let l = h.state().session.active_comp().unwrap().layer(box_id).unwrap().clone();
        l.props.prop("transform/position").unwrap().value.as_vec3()
    };
    let p = pos(&h);
    assert!((p[0] - 320.0).abs() < 0.01 && (p[1] - 180.0).abs() < 0.01, "{p:?}");
    // Snapping off: the same drag lands where the pointer is.
    h.state_mut().session.execute("view.snapping", json!({"value": false})).unwrap();
    h.state_mut().session.execute("prop.set", json!({"layer": box_id.0, "path": "transform/position", "value": [100, 100, 0]})).unwrap();
    h.run_steps(2);
    drag(&mut h, from, to);
    let p = pos(&h);
    assert!((p[0] - 320.0).abs() > 1.0, "{p:?}");
}

#[test]
fn the_viewer_projects_a_selected_3d_layers_motion_path() {
    let mut h = harness();
    let layer = h.state().session.active_comp().unwrap().layers[0].id.0;
    let s = &mut h.state_mut().session;
    s.execute("layer.setSwitch", json!({"layers": [layer], "switch": "threeD", "value": true})).unwrap();
    s.execute("layer.select", json!({"layers": [layer]})).unwrap();
    s.execute("prop.addKey", json!({"layer": layer, "path": "transform/position", "time": 0.0, "value": [220.0, 130.0, 0.0]})).unwrap();
    s.execute("prop.addKey", json!({"layer": layer, "path": "transform/position", "time": 1.0, "value": [220.0, 130.0, 220.0]})).unwrap();
    h.run_steps(3);

    let first = rect(&h, &format!("viewer.motionPath.{layer}.0")).center();
    let last = rect(&h, &format!("viewer.motionPath.{layer}.1")).center();
    assert!(first.distance(last) > 5.0, "a change in depth projects away from the first key");
    h.state_mut().session.execute("prefs.set", json!({"key": "composition.motionPath", "value": "none"})).unwrap();
    h.run_steps(3);
    assert!(h.state().auto.find(&format!("viewer.motionPath.{layer}.0")).is_none());
}

/// A dragged layer's feature nearest the pointer snaps to other layers' edges; Cmd/Ctrl
/// held during the drag turns snapping on while the Snapping checkbox is off (and off while it
/// is on), and the Tools bar's Snapping options turn Snap Edges Extended off, so an edge only
/// snaps along the layer.
#[test]
fn layer_drag_snaps_to_other_layers_edges_ctrl_toggles_and_options_apply() {
    let mut h = harness();
    let box_id = h.state().session.active_comp().unwrap().layers[0].id;
    // A 100×100 target at x 450–550, y 50–150.
    let target = h.state_mut().session.execute("layer.newSolid", json!({"name": "Target", "color": "#20e040", "width": 100, "height": 100})).unwrap()["layer"]
        .as_u64()
        .unwrap();
    let place = |h: &mut Harness<'_, EffectcraftApp>| {
        let s = &mut h.state_mut().session;
        s.execute("prop.set", json!({"layer": target, "path": "transform/position", "value": [500, 100, 0]})).unwrap();
        s.execute("prop.set", json!({"layer": box_id.0, "path": "transform/position", "value": [100, 250, 0]})).unwrap();
        s.execute("edit.deselectAll", json!({})).unwrap();
        h.run_steps(2);
    };
    let pos = |h: &Harness<'_, EffectcraftApp>| {
        let l = h.state().session.active_comp().unwrap().layer(box_id).unwrap().clone();
        l.props.prop("transform/position").unwrap().value.as_vec3()
    };
    // Grab the box by its top right corner (140, 210) and drop it 3 px left of the target's
    // left edge, well below the target: the corner lands on the edge's line (x 450).
    let ctrl = egui::Modifiers { ctrl: true, command: true, ..Default::default() };
    let drop = |h: &mut Harness<'_, EffectcraftApp>, mods: egui::Modifiers| {
        place(h);
        let (from, to) = (screen(h, [138.0, 212.0]), screen(h, [445.0, 232.0]));
        hold_drag(h, from, to, mods);
        pos(h)
    };
    let snapped = |p: [f64; 3]| (p[0] - 410.0).abs() < 0.01;
    let p = drop(&mut h, Default::default());
    assert!(snapped(p), "snapping on: {p:?}");
    let p = drop(&mut h, ctrl);
    assert!(!snapped(p), "Ctrl turns it off: {p:?}");
    h.state_mut().session.execute("view.snapping", json!({"value": false})).unwrap();
    let p = drop(&mut h, Default::default());
    assert!(!snapped(p), "snapping off: {p:?}");
    let p = drop(&mut h, ctrl);
    assert!(snapped(p), "Ctrl turns it on: {p:?}");
    h.state_mut().session.execute("view.snapping", json!({"value": true})).unwrap();
    // Snapping options ▸ Snap Edges Extended off (View ▸ Snapping options; Hollistic has no header
    // checkbox): below the target its edge no longer snaps.
    h.state_mut().session.execute("view.snappingOptions", json!({"edgesExtended": false})).unwrap();
    assert!(!h.state().session.state.snap_features.edges_extended);
    let p = drop(&mut h, Default::default());
    assert!(!snapped(p), "edges not extended: {p:?}");
}

/// A dragged layer's edge midpoints snap to another layer's on both axes, side by side and
/// stacked, with Snap Edges Extended on and off.
#[test]
fn layer_drag_snaps_to_other_layers_midpoints() {
    let mut h = harness();
    let box_id = h.state().session.active_comp().unwrap().layers[0].id;
    // A 100×100 target at x 450–550, y 50–150, centre (500, 100).
    let target = h.state_mut().session.execute("layer.newSolid", json!({"name": "Target", "color": "#20e040", "width": 100, "height": 100})).unwrap()["layer"]
        .as_u64()
        .unwrap();
    // Grab the 80×80 box (at x 60–140, y 210–290) by the feature at `grab` and take that feature
    // to `to`: returns where the box's centre lands.
    let drop = |h: &mut Harness<'_, EffectcraftApp>, grab: [f32; 2], to: [f32; 2]| {
        let s = &mut h.state_mut().session;
        s.execute("prop.set", json!({"layer": target, "path": "transform/position", "value": [500, 100, 0]})).unwrap();
        s.execute("prop.set", json!({"layer": box_id.0, "path": "transform/position", "value": [100, 250, 0]})).unwrap();
        s.execute("edit.deselectAll", json!({})).unwrap();
        h.run_steps(2);
        let (from, to) = (screen(h, grab), screen(h, to));
        hold_drag(h, from, to, Default::default());
        let l = h.state().session.active_comp().unwrap().layer(box_id).unwrap().clone();
        let p = l.props.prop("transform/position").unwrap().value.as_vec3();
        [p[0], p[1]]
    };
    let near = |p: [f64; 2], x: f64, y: f64| (p[0] - x).abs() < 0.01 && (p[1] - y).abs() < 0.01;
    for extended in [true, false] {
        h.state_mut().session.execute("view.snappingOptions", json!({"edgesExtended": extended})).unwrap();
        // Side by side: the box's left midpoint onto the target's right midpoint (550, 100).
        let p = drop(&mut h, [60.5, 250.0], [553.0, 102.0]);
        assert!(near(p, 590.0, 100.0), "left to right midpoint, extended {extended}: {p:?}");
        // Stacked: the box's top midpoint onto the target's bottom midpoint (500, 150).
        let p = drop(&mut h, [100.0, 210.5], [502.0, 153.0]);
        assert!(near(p, 500.0, 190.0), "top to bottom midpoint, extended {extended}: {p:?}");
    }
}

/// With a shape layer selected the Rectangle tool draws a new group into its Contents (After
/// Effects' behaviour); with nothing selected it draws a new shape layer.
#[test]
fn shape_tool_draws_into_the_selected_shape_layer() {
    let mut h = harness();
    let l = h.state_mut().session.execute("layer.newShape", json!({"kind": "rect", "size": [100, 100], "position": [320, 180]})).unwrap()["layer"]
        .as_u64()
        .unwrap();
    h.state_mut().ui.tool = Tool::Rectangle;
    h.run_steps(2);
    let n0 = h.state().session.active_comp().unwrap().layers.len();
    let (a, b) = (screen(&h, [100.0, 100.0]), screen(&h, [200.0, 160.0]));
    drag(&mut h, a, b);
    let comp = h.state().session.active_comp().unwrap().clone();
    assert_eq!(comp.layers.len(), n0, "no new layer");
    let contents = comp.layer(LayerId(l)).unwrap().props.sub("contents").unwrap().clone();
    let names: Vec<&str> = contents.groups().map(|g| g.name.as_str()).collect();
    assert_eq!(names, ["Rectangle 2", "Rectangle 1"]);
    // Placed where it was drawn (centred near comp (150, 130)), in the layer's space: the layer
    // sits at the comp centre.
    let g = contents.groups().next().unwrap();
    let at = g.sub("transform").unwrap().get("position").unwrap().value.components();
    assert!((at[0] + 170.0).abs() < 8.0 && (at[1] + 50.0).abs() < 8.0, "{at:?}");
    // Nothing selected: a new shape layer.
    h.state_mut().session.execute("edit.deselectAll", json!({})).unwrap();
    let (a, b) = (screen(&h, [400.0, 250.0]), screen(&h, [500.0, 300.0]));
    drag(&mut h, a, b);
    let comp = h.state().session.active_comp().unwrap();
    assert_eq!(comp.layers.len(), n0 + 1);
    assert!(matches!(comp.layers[0].source, effectcraft_engine::project::LayerSource::Shape));
    assert_ne!(comp.layers[0].id, LayerId(l));
}

/// With a shape layer selected and a shape tool active, the Tools bar's Tool Creates Mask makes
/// the tool draw a mask on the layer (and hides Fill and Stroke); Tool Creates Shape draws
/// shapes again.
#[test]
fn tool_creates_mask_draws_a_mask_on_the_selected_shape_layer() {
    let mut h = harness();
    let l = h.state_mut().session.execute("layer.newShape", json!({"kind": "rect", "size": [100, 100], "position": [320, 180]})).unwrap()["layer"]
        .as_u64()
        .unwrap();
    h.state_mut().ui.tool = Tool::Star;
    h.run_steps(2);
    assert!(h.state().auto.find("header.fill").is_some());
    let at = rect(&h, "header.createsMask").center();
    click(&mut h, at);
    assert!(h.state().session.state.shape_tool.creates_mask);
    assert!(h.state().auto.find("header.fill").is_none(), "no Fill or Stroke for masks");
    let (a, b) = (screen(&h, [100.0, 100.0]), screen(&h, [200.0, 200.0]));
    drag(&mut h, a, b);
    let layer = h.state().session.active_comp().unwrap().layer(LayerId(l)).unwrap().clone();
    let masks = layer.props.sub("masks").unwrap();
    assert_eq!(masks.groups().count(), 1, "a mask");
    assert_eq!(masks.groups().next().unwrap().get("path").unwrap().value.as_path().unwrap().vertices.len(), 10, "a star");
    assert_eq!(layer.props.sub("contents").unwrap().groups().count(), 1, "no new shape");
    let at = rect(&h, "header.createsShape").center();
    click(&mut h, at);
    assert!(!h.state().session.state.shape_tool.creates_mask);
}

// ---- the shape tools' drag ghost

/// Run frames until the viewer's background frame has landed, so the comp is painted (and not
/// still black) before the drag begins: the ghost is then the only thing that changes.
/// The tests that render frames through kittest's wgpu renderer (`h.render()`) take
/// turns: several wgpu devices rendering at once in one test process crashed it now and then
/// (STATUS_ACCESS_VIOLATION in about one run in four on one test machine's GPU driver).
/// — the binary-wide turn (`crate::turn`), shared with every other rendering test.
fn render_turn() -> crate::gpu_test::Guard {
    crate::turn::turn()
}

fn settle_viewer(h: &mut Harness<'_, EffectcraftApp>) {
    for _ in 0..600 {
        h.step();
        if h.state().frames.inflight() == 0 && h.state().frames.last_ms.lock().map(|v| *v > 0.0).unwrap_or(false) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    h.run_steps(4);
}

/// Press at `from`, drag to `to` with `mods` held and return the frame drawn with the button still
/// down — what the user sees mid-drag, before anything is committed. egui only takes modifiers
/// from [`egui::Event::ModifiersChanged`], so they are set before the press and stay set.
fn mid_drag(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2, mods: egui::Modifiers) -> image::RgbaImage {
    h.input_mut().events.push(Event::ModifiersChanged(mods));
    h.input_mut().events.push(Event::PointerMoved(from));
    h.input_mut().events.push(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: mods });
    h.step();
    for i in 1..=8 {
        h.input_mut().events.push(Event::PointerMoved(from + (to - from) * (i as f32 / 8.0)));
        h.step();
    }
    h.render_serialized().expect("the mid-drag frame")
}

/// Release the button where the drag left it.
fn release(h: &mut Harness<'_, EffectcraftApp>, at: Pos2, mods: egui::Modifiers) {
    h.input_mut().events.push(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: mods });
    h.run_steps(2);
}

/// The pixel at a comp point of a rendered frame.
fn px_at(img: &image::RgbaImage, h: &Harness<'_, EffectcraftApp>, p: [f32; 2]) -> [u8; 3] {
    let s = screen(h, p);
    let p = img.get_pixel(s.x.round() as u32, s.y.round() as u32).0;
    [p[0], p[1], p[2]]
}

/// How different two pixels are, summed over the channels.
fn delta(a: [u8; 3], b: [u8; 3]) -> u32 {
    (0..3).map(|i| (a[i] as i32 - b[i] as i32).unsigned_abs()).sum()
}

/// The Tools-bar Fill as bytes, the colour a filled ghost carries.
fn fill_rgb(h: &Harness<'_, EffectcraftApp>) -> [u8; 3] {
    let c = h.state().session.state.shape_tool.fill.color;
    std::array::from_fn(|i| (c[i].clamp(0.0, 1.0) * 255.0).round() as u8)
}

/// The shape tools show the shape they will draw under the cursor while the drag is still going:
/// filled with the Tools bar's Fill, so it reads at any zoom where the 1 px outline it replaces was
/// invisible, and in the tool's own form — only the Rectangle fills the corner of the box.
#[test]
fn shape_drag_ghost_shows_the_tools_own_shape_while_dragging() {
    let _turn = render_turn();
    let (from, to) = ([140.0, 100.0], [400.0, 300.0]);
    let centre = [270.0, 200.0];
    // 4 comp px inside the box's top-left corner: inside a rectangle, outside every other kind
    // (a rounded corner of 20 px arcs past this point).
    let corner = [144.0, 104.0];
    for (tool, fills_corner) in [(Tool::Rectangle, true), (Tool::RoundedRect, false), (Tool::Ellipse, false), (Tool::Polygon, false), (Tool::Star, false)] {
        let mut h = harness();
        h.state_mut().ui.tool = tool;
        settle_viewer(&mut h);
        let (a, b) = (screen(&h, from), screen(&h, to));
        let before = h.render_serialized().expect("the frame before the drag");
        let mid = mid_drag(&mut h, a, b, egui::Modifiers::default());
        let fill = fill_rgb(&h);

        // Drawn while the button is down, and painted with the Fill rather than left to a hairline.
        let was = px_at(&before, &h, centre);
        let now = px_at(&mid, &h, centre);
        assert!(delta(was, now) > 30, "{tool:?}: no ghost drawn mid-drag ({was:?} → {now:?})");
        assert!(delta(now, fill) < delta(was, fill), "{tool:?}: the ghost is not the Fill colour ({now:?} vs {was:?})");

        // The tool's own form: only the Rectangle reaches the corner of its box.
        let was_c = px_at(&before, &h, corner);
        let now_c = px_at(&mid, &h, corner);
        assert_eq!(delta(was_c, now_c) > 30, fills_corner, "{tool:?}: the ghost is not drawn in its own shape");

        release(&mut h, b, egui::Modifiers::default());
    }
}

/// The ghost and the shape the release commits share one normalisation, so nothing it shows is a
/// lie: Shift squares the box and Ctrl/Cmd draws it from the press point (as in After Effects), both live.
#[test]
fn shape_drag_ghost_normalises_the_same_way_as_the_release() {
    let _turn = render_turn();
    let from = [140.0f64, 100.0];
    let to = [400.0f64, 260.0];
    // (mods, centre, size): Shift squares the box from its top-left, Ctrl/Cmd centres it on the press.
    for (mods, centre, size) in [
        (egui::Modifiers::default(), [270.0, 180.0], [260.0, 160.0]),
        (egui::Modifiers::SHIFT, [270.0, 230.0], [260.0, 260.0]),
        (egui::Modifiers::COMMAND, [140.0, 100.0], [520.0, 320.0]),
        (egui::Modifiers { shift: true, ..egui::Modifiers::COMMAND }, [140.0, 100.0], [520.0, 520.0]),
    ] {
        let mut h = harness();
        h.state_mut().ui.tool = Tool::Ellipse;
        settle_viewer(&mut h);
        let (a, b) = (screen(&h, from.map(|v| v as f32)), screen(&h, to.map(|v| v as f32)));
        let before = h.render_serialized().expect("the frame before the drag");
        // Measured with the button down, so this is the ghost and not the committed shape.
        let mid = mid_drag(&mut h, a, b, mods);
        let on = [centre[0] as f32 + size[0] as f32 / 4.0, centre[1] as f32 + size[1] as f32 / 4.0];
        assert!(delta(px_at(&before, &h, on), px_at(&mid, &h, on)) > 30, "{mods:?}: the ghost is not where it will land");
        release(&mut h, b, mods);

        // And the shape it commits is that box: a new shape layer carries the position, its
        // group sits at its own centre's origin.
        let comp = h.state().session.active_comp().unwrap().clone();
        let layer = comp.layers.first().expect("a new shape layer").clone();
        assert!(matches!(layer.source, effectcraft_engine::project::LayerSource::Shape), "{mods:?}: no shape layer");
        let at = layer.transform().unwrap().get("position").unwrap().value.components();
        assert!((at[0] - centre[0]).abs() < 1.0 && (at[1] - centre[1]).abs() < 1.0, "{mods:?}: at {at:?}, not {centre:?}");
        let group = layer.props.sub("contents").unwrap().groups().next().unwrap().clone();
        let path = group.sub("contents").unwrap().sub("ellipse").unwrap();
        let s = path.get("size").unwrap().value.components();
        assert!((s[0] - size[0]).abs() < 1.0 && (s[1] - size[1]).abs() < 1.0, "{mods:?}: sized {s:?}, not {size:?}");
    }
}

/// The ghost says where the shape lands: a mask on the selected layer is drawn in the mask colour
/// and not painted with the Fill, where a shape drawn into the selected shape layer is.
#[test]
fn shape_drag_ghost_shows_where_the_shape_will_land() {
    let _turn = render_turn();
    let (from, to) = ([140.0, 100.0], [400.0, 300.0]);
    let centre = [270.0, 200.0];

    // Nothing selected: the shape becomes a new layer, painted with the Fill.
    let mut h = harness();
    h.state_mut().ui.tool = Tool::Ellipse;
    settle_viewer(&mut h);
    let (a, b) = (screen(&h, from), screen(&h, to));
    let shape_mid = mid_drag(&mut h, a, b, egui::Modifiers::default());
    let shape_px = px_at(&shape_mid, &h, centre);
    let fill = fill_rgb(&h);
    assert!(delta(shape_px, fill) < delta(shape_px, [0xff, 0xc0, 0x00]), "a shape ghost is painted with the Fill, not the mask colour");
    release(&mut h, b, egui::Modifiers::default());

    // A solid selected: the same drag is a mask on it, in the mask colour.
    let mut h = harness();
    let plate = h.state().session.active_comp().unwrap().layers.iter().find(|l| l.name == "Box").unwrap().id;
    h.state_mut().session.execute("layer.select", json!({"layers": [plate.0]})).unwrap();
    h.state_mut().ui.tool = Tool::Ellipse;
    settle_viewer(&mut h);
    let (a, b) = (screen(&h, from), screen(&h, to));
    let mask_mid = mid_drag(&mut h, a, b, egui::Modifiers::default());
    let mask_px = px_at(&mask_mid, &h, centre);
    assert!(delta(mask_px, shape_px) > 20, "a mask ghost must not look like the shape ghost ({mask_px:?} vs {shape_px:?})");
    release(&mut h, b, egui::Modifiers::default());
    let comp = h.state().session.active_comp().unwrap();
    assert_eq!(comp.layer(plate).unwrap().props.sub("masks").unwrap().groups().count(), 1, "the drag drew a mask");
}

/// Dragging a layer moves its picture while the button is still down. Every pointer move replaces
/// the comp's content identity, so the exact frame on screen is re-rendered at every step: waiting
/// for it would freeze the viewer on the last completed frame for the whole drag.
#[test]
fn a_layer_drag_moves_the_picture_while_the_button_is_down() {
    let _turn = render_turn();
    let mut h = harness();
    let box_ = h.state().session.active_comp().unwrap().layers.iter().find(|l| l.name == "Box").unwrap().id;
    h.state_mut().session.execute("layer.select", json!({"layers": [box_.0]})).unwrap();
    settle_viewer(&mut h);
    let from = screen(&h, [320.0, 180.0]);
    let to = screen(&h, [520.0, 180.0]);
    h.input_mut().events.push(Event::PointerMoved(from));
    h.input_mut().events.push(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() });
    h.step();
    // Where the layer is not (yet): the plate behind it.
    let plate = px_at(&h.render_serialized().unwrap(), &h, [440.0, 200.0]);

    // Drag in small steps, still holding the button, and give the renders a chance to land.
    let mut moved = false;
    for i in 1..=40 {
        let p = from + (to - from) * (i as f32 / 40.0);
        h.input_mut().events.push(Event::PointerMoved(p));
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(15));
        // 30 comp px behind the pointer: inside the layer, well away from its outline, its anchor
        // icon and where it started.
        let at = px_at(&h.render_serialized().expect("mid-drag frame"), &h, [320.0 + 200.0 * (i as f32 / 40.0) - 30.0, 200.0]);
        if i >= 30 && delta(at, plate) > 30 {
            moved = true;
            break;
        }
    }
    assert!(moved, "the layer's pixels did not follow the pointer while the button was down");
    h.input_mut().events.push(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() });
    h.run_steps(2);
}

/// Clicking the word "Fill" opens Fill Options: a radial gradient in Multiply at 40% paints the
/// next shape drawn.
#[test]
fn fill_options_paint_the_next_shape() {
    let mut h = harness();
    h.state_mut().ui.tool = Tool::Ellipse;
    h.run_steps(2);
    let at = rect(&h, "header.fillOptions").center();
    click(&mut h, at);
    let at = rect(&h, "header.fillOptions.radial").center();
    click(&mut h, at);
    let at = rect(&h, "header.fillOptions.blend").center();
    click(&mut h, at);
    let at = h.get_by_label("Multiply").rect().center();
    click(&mut h, at);
    let at = rect(&h, "header.fillOptions.opacity").center();
    click(&mut h, at);
    h.input_mut().events.push(Event::Text("40".into()));
    h.step();
    h.input_mut().events.push(Event::Key { key: egui::Key::Enter, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() });
    h.run_steps(2);
    let fill = h.state().session.state.shape_tool.fill.clone();
    assert_eq!((fill.kind, fill.blend, fill.opacity), (PaintKind::Radial, effectcraft_engine::color::BlendMode::Multiply, 40.0));
    h.input_mut().events.push(Event::Key { key: egui::Key::Escape, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() });
    h.run_steps(3);
    assert!(h.state().auto.find("header.fillOptions.radial").is_none(), "closed");
    let (a, b) = (screen(&h, [100.0, 100.0]), screen(&h, [220.0, 160.0]));
    drag(&mut h, a, b);
    let layer = h.state().session.active_comp().unwrap().layers[0].clone();
    let g = layer.props.sub("contents").unwrap().groups().next().unwrap().sub("contents").unwrap().clone();
    assert_eq!(g.groups().map(|x| x.match_id.as_str()).collect::<Vec<_>>(), ["ellipse", "gfill"]);
    let gfill = g.groups().find(|x| x.match_id == "gfill").unwrap();
    let multiply = effectcraft_engine::color::BlendMode::ALL.iter().position(|m| *m == effectcraft_engine::color::BlendMode::Multiply).unwrap() as u32;
    assert_eq!(gfill.get("type").unwrap().value, effectcraft_keyframe::Value::Enum(1));
    assert_eq!(gfill.get("blend").unwrap().value, effectcraft_keyframe::Value::Enum(multiply));
    assert_eq!(gfill.get("opacity").unwrap().value.as_f64(), 40.0);
}

/// With a shape layer selected, Fill Options' None switches its fill off and Solid Color turns
/// it back on, and the Fill swatch shows the layer's kind.
#[test]
fn fill_options_change_the_selected_shape_layer() {
    let mut h = harness();
    let l = h.state_mut().session.execute("layer.newShape", json!({"kind": "rect", "size": [100, 100], "position": [320, 180]})).unwrap()["layer"]
        .as_u64()
        .unwrap();
    h.run_steps(2);
    let fill_on = |h: &Harness<'_, EffectcraftApp>| {
        let layer = h.state().session.active_comp().unwrap().layer(LayerId(l)).unwrap().clone();
        layer.props.group("contents/group/contents/fill").unwrap().enabled
    };
    assert!(fill_on(&h));
    for (kind, on) in [("none", false), ("solid", true)] {
        let at = rect(&h, "header.fillOptions").center();
        click(&mut h, at);
        let at = rect(&h, &format!("header.fillOptions.{kind}")).center();
        click(&mut h, at);
        h.input_mut().events.push(Event::Key { key: egui::Key::Escape, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() });
        h.run_steps(3);
        assert_eq!(fill_on(&h), on, "{kind}");
        assert_eq!(h.state().session.state.shape_tool.fill.kind.id(), kind);
    }
}

/// Path tools hide the layer transform box, while path vertices remain editable.
#[test]
fn path_editing_hides_layer_bounds_and_keeps_corner_vertices_editable() {
    for mask in [false, true] {
        let mut h = harness();
        let vertices = [[200.0, 100.0], [400.0, 100.0], [400.0, 260.0], [200.0, 260.0]];
        let (layer, uid, kind) = if mask {
            let layer = layer_id(&h, "Plate");
            h.state_mut().session.execute("layer.select", json!({"layers": [layer]})).unwrap();
            let r = h
                .state_mut()
                .session
                .execute("mask.new", json!({"layer": layer, "vertices": vertices, "outTangents": [[40, 0], [0, 0], [0, 0], [0, 0]], "closed": true}))
                .unwrap();
            (layer, r["mask"].as_u64().unwrap(), "mask")
        } else {
            let r = h.state_mut().session.execute("shape.newPath", json!({"vertices": vertices, "outTangents": [[40, 0], [0, 0], [0, 0], [0, 0]], "closed": true, "fill": false, "stroke": "#ffffff", "strokeWidth": 4})).unwrap();
            (r["layer"].as_u64().unwrap(), r["path"].as_u64().unwrap(), "shapePath")
        };
        h.state_mut().session.state.selected_vertices.clear();
        h.run_steps(2);
        let handle = format!("viewer.handle.{layer}.0");
        assert!(h.state().auto.find(&handle).is_some(), "ordinary layer selection has transform handles (mask={mask})");
        for tool in [Tool::Pen, Tool::PenAdd, Tool::PenDelete, Tool::PenConvert, Tool::MaskFeather] {
            h.state_mut().ui.tool = tool;
            h.run_steps(2);
            assert!(h.state().auto.find(&handle).is_none(), "{tool:?}: hide the layer box");
            assert!(h.state().auto.find(&format!("viewer.{kind}.{uid}.vertex.0")).is_some(), "{tool:?}: keep the path point");
        }
        h.state_mut().ui.tool = Tool::Selection;
        h.run_steps(2);
        let vertex = format!("viewer.{kind}.{uid}.vertex.0");
        let from = rect(&h, &vertex).center();
        click(&mut h, from);
        h.run_steps(2); // The automation registry also keeps the preceding frame's elements.
        assert!(h.state().auto.find(&handle).is_none(), "selecting a vertex starts path editing (mask={mask})");
        let position = h.state().session.active_comp().unwrap().layer(LayerId(layer)).unwrap().props.prop("transform/position").unwrap().value.clone();
        let path = |h: &Harness<'_, EffectcraftApp>| {
            h.state()
                .session
                .active_comp()
                .unwrap()
                .layer(LayerId(layer))
                .unwrap()
                .props
                .find_group(uid)
                .unwrap()
                .get("path")
                .unwrap()
                .value
                .as_path()
                .unwrap()
                .clone()
        };
        let before = path(&h);
        drag(&mut h, from, from + vec2(15.0, 12.0));
        assert_ne!(path(&h).vertices[0], before.vertices[0], "the corner vertex can still be moved");
        assert_eq!(path(&h).vertices[1..], before.vertices[1..]);
        assert_eq!(h.state().session.active_comp().unwrap().layer(LayerId(layer)).unwrap().props.prop("transform/position").unwrap().value, position);
        h.state_mut().session.execute("edit.undo", json!({})).unwrap();
        h.run_steps(2);
        assert_eq!(path(&h), before, "moving the vertex undoes in one step");
        let z = rect(&h, "viewer.comp").width() / 640.0;
        let tangent = rect(&h, &vertex).center() + vec2(40.0 * z, 0.0);
        drag(&mut h, tangent, tangent + vec2(0.0, 20.0));
        assert_ne!(path(&h).out_tangents[0], before.out_tangents[0], "the Bézier handle is still editable");
        assert_eq!(path(&h).vertices, before.vertices, "a tangent drag does not move the path points");
        h.state_mut().session.execute("edit.undo", json!({})).unwrap();
        h.run_steps(2);
        assert_eq!(path(&h), before, "the tangent drag undoes in one step");
        h.state_mut().ui.tool = Tool::Rotate;
        h.run_steps(2);
        assert!(h.state().auto.find(&handle).is_some(), "a layer transform tool restores the box");
        h.state_mut().ui.tool = Tool::Selection;
        h.state_mut().session.state.selected_vertices.clear();
        h.run_steps(2);
        assert!(h.state().auto.find(&handle).is_some(), "ending vertex selection restores the box");
    }
}

/// The eye hides a layer's pixels, not the controls of a selected AV layer: a hidden shape
/// layer keeps its transform box, anchor and shape path, and its handles still scale it.
#[test]
fn hidden_shape_layer_keeps_its_controls_and_can_still_scale() {
    let mut h = harness();
    let (layer, path) = {
        let r = h
            .state_mut()
            .session
            .execute(
                "shape.newPath",
                json!({
                    "vertices": [[200.0, 100.0], [400.0, 100.0], [400.0, 260.0], [200.0, 260.0]],
                    "closed": true,
                    "fill": false,
                    "stroke": "#ffffff",
                    "strokeWidth": 4
                }),
            )
            .unwrap();
        (r["layer"].as_u64().unwrap(), r["path"].as_u64().unwrap())
    };
    h.state_mut().session.execute("layer.select", json!({"layers": [layer]})).unwrap();
    h.state_mut().session.state.selected_vertices.clear();
    h.state_mut().session.execute("layer.setSwitch", json!({"layers": [layer], "switch": "video", "value": false})).unwrap();
    h.run_steps(2);
    let shown = h.state().session.active_comp().unwrap().layer(LayerId(layer)).unwrap().clone();
    assert!(!shown.switches.video);
    assert!(shown.source.is_av());
    assert_eq!(h.state().session.state.selected_layers, vec![LayerId(layer)]);
    assert!(h.state().auto.find(&format!("viewer.handle.{layer}.0")).is_some(), "a hidden shape keeps its transform box");
    assert!(h.state().auto.find(&format!("viewer.anchor.{layer}")).is_some(), "and its anchor");
    assert!(h.state().auto.find(&format!("viewer.shapePath.{path}.vertex.0")).is_some(), "and its shape path");
    let scale = |h: &Harness<'_, EffectcraftApp>| {
        h.state().session.active_comp().unwrap().layer(LayerId(layer)).unwrap().props.prop("transform/scale").unwrap().value.as_vec3()
    };
    let before = scale(&h);
    let from = rect(&h, &format!("viewer.handle.{layer}.5")).center();
    drag(&mut h, from, from + vec2(24.0, 0.0));
    assert_ne!(scale(&h), before, "a hidden layer's handle still scales it");
}

/// Shift-dragging a selected mask vertex keeps it to the axis it moves along most, as a
/// Shift-dragged layer does; without Shift it moves freely.
#[test]
fn shift_drag_keeps_a_mask_vertex_to_one_axis() {
    let mut h = harness();
    let plate = layer_id(&h, "Plate");
    let corners = [[100.0, 60.0], [500.0, 60.0], [500.0, 300.0], [100.0, 300.0]];
    let mask = {
        let s = &mut h.state_mut().session;
        s.execute("layer.select", json!({"layers": [plate]})).unwrap();
        let m = s.execute("mask.new", json!({"layer": plate, "vertices": corners, "closed": true})).unwrap()["mask"].as_u64().unwrap();
        s.execute("mask.selectVertices", json!({"vertices": [{"layer": plate, "mask": m, "index": 0}]})).unwrap();
        m
    };
    h.run_steps(2);
    let vertex = format!("viewer.mask.{mask}.vertex.0");
    let before = mask_path(&h, "Plate").vertices[0];
    let from = rect(&h, &vertex).center();
    drag_path(&mut h, &[from, from + vec2(30.0, 8.0)], egui::Modifiers::SHIFT);
    let shifted = mask_path(&h, "Plate").vertices[0];
    assert!(shifted[0] > before[0], "it moved along x: {before:?} -> {shifted:?}");
    assert_eq!(shifted[1], before[1], "and not along y");
    let from = rect(&h, &vertex).center();
    drag_path(&mut h, &[from, from + vec2(30.0, 8.0)], egui::Modifiers::NONE);
    let free = mask_path(&h, "Plate").vertices[0];
    assert!(free[0] > shifted[0] && free[1] > shifted[1], "without Shift both axes move: {shifted:?} -> {free:?}");
}

/// A mask vertex dragged against the edge of the Composition panel pans the view, and the
/// vertex keeps moving while the pointer is held there, as in After Effects.
#[test]
fn a_vertex_held_at_the_viewer_edge_pans_the_view() {
    let mut h = harness();
    let plate = layer_id(&h, "Plate");
    let corners = [[100.0, 60.0], [500.0, 60.0], [500.0, 300.0], [100.0, 300.0]];
    let mask = {
        let s = &mut h.state_mut().session;
        s.execute("layer.select", json!({"layers": [plate]})).unwrap();
        let m = s.execute("mask.new", json!({"layer": plate, "vertices": corners, "closed": true})).unwrap()["mask"].as_u64().unwrap();
        s.execute("mask.selectVertices", json!({"vertices": [{"layer": plate, "mask": m, "index": 0}]})).unwrap();
        m
    };
    h.run_steps(2);
    let pan0 = h.state().ui.viewer.pan;
    let from = rect(&h, &format!("viewer.mask.{mask}.vertex.0")).center();
    let edge = pos2(2.0, from.y);
    h.input_mut().events.push(Event::PointerMoved(from));
    h.input_mut().events.push(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() });
    h.step();
    for i in 1..=6 {
        h.input_mut().events.push(Event::PointerMoved(from + (edge - from) * (i as f32 / 6.0)));
        h.step();
    }
    let reached = mask_path(&h, "Plate").vertices[0];
    for _ in 0..20 {
        h.step();
    }
    h.input_mut().events.push(Event::PointerButton { pos: edge, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() });
    h.run_steps(2);
    let pan = h.state().ui.viewer.pan;
    assert!(pan[0] > pan0[0] && pan[1] == pan0[1], "the view panned right to show more on the left: {pan0:?} -> {pan:?}");
    let after = mask_path(&h, "Plate").vertices[0];
    assert!(after[0] < reached[0], "the vertex kept moving left with the view: {reached:?} -> {after:?}");
    // Back inside the view, nothing pans.
    let still = h.state().ui.viewer.pan;
    let mid = rect(&h, "viewer.comp").center();
    drag(&mut h, mid, mid + vec2(5.0, 0.0));
    assert_eq!(h.state().ui.viewer.pan, still);
}

/// A hidden masked layer keeps its mask path and vertices, and they remain editable.
#[test]
fn hidden_masked_layer_keeps_its_mask_path_editable() {
    let mut h = harness();
    let plate = layer_id(&h, "Plate");
    let corners = [[100.0, 60.0], [500.0, 60.0], [500.0, 300.0], [100.0, 300.0]];
    let mask = {
        let s = &mut h.state_mut().session;
        s.execute("layer.select", json!({"layers": [plate]})).unwrap();
        let m = s.execute("mask.new", json!({"layer": plate, "vertices": corners, "closed": true})).unwrap()["mask"].as_u64().unwrap();
        s.state.selected_vertices.clear();
        s.execute("layer.setSwitch", json!({"layers": [plate], "switch": "video", "value": false})).unwrap();
        m
    };
    h.run_steps(2);
    assert!(h.state().auto.find(&format!("viewer.handle.{plate}.0")).is_some(), "a hidden masked layer keeps its transform box");
    let vertex = format!("viewer.mask.{mask}.vertex.0");
    assert!(h.state().auto.find(&vertex).is_some(), "and its mask path");
    let before = mask_path(&h, "Plate");
    let from = rect(&h, &vertex).center();
    drag(&mut h, from, from + vec2(15.0, 12.0));
    let after = mask_path(&h, "Plate");
    assert_ne!(after.vertices[0], before.vertices[0], "the hidden layer's mask vertex can still be moved");
    assert_eq!(after.vertices[1..], before.vertices[1..]);
}

#[test]
fn path_tools_keep_bounds_on_layers_without_visible_paths() {
    let mut h = harness();
    let layer = layer_id(&h, "Box");
    h.state_mut().session.execute("layer.select", json!({"layers": [layer]})).unwrap();
    h.state_mut().ui.tool = Tool::Pen;
    h.run_steps(2);
    let handle = format!("viewer.handle.{layer}.0");
    assert!(h.state().auto.find(&handle).is_some(), "a layer without a path keeps its box");
    h.state_mut().session.execute("mask.new", json!({"layer": layer, "vertices": [[0, 0], [80, 0], [80, 80]], "closed": true})).unwrap();
    h.run_steps(2);
    assert!(h.state().auto.find(&handle).is_none());
    h.state_mut().ui.viewer.show_masks = false;
    h.run_steps(2);
    assert!(h.state().auto.find(&handle).is_some(), "hidden paths do not suppress the layer controls");
}

#[test]
fn shape_pen_draws_a_closed_shape_layer() {
    let mut h = harness();
    h.state_mut().ui.tool = Tool::Pen;
    h.run_steps(2);
    let n0 = h.state().session.active_comp().unwrap().layers.len();
    for p in [[200.0, 100.0], [400.0, 120.0], [300.0, 260.0], [200.0, 100.0]] {
        let at = screen(&h, p);
        click(&mut h, at);
    }
    let comp = h.state().session.active_comp().unwrap().clone();
    assert_eq!(comp.layers.len(), n0 + 1);
    let l = &comp.layers[0];
    assert!(matches!(l.source, effectcraft_engine::project::LayerSource::Shape));
    let g = l.props.sub("contents").unwrap().groups().next().unwrap();
    assert_eq!(g.name, "Shape 1");
    let path = g.sub("contents").unwrap().groups().next().unwrap();
    let sp = path.get("path").unwrap().value.as_path().unwrap().clone();
    assert_eq!(sp.vertices.len(), 3);
    assert!(sp.closed);
    assert!((sp.vertices[0][0] - (200.0 - 320.0)).abs() < 1.5, "{:?}", sp.vertices);
    // G cycles the Pen slot: Add Vertex, Delete Vertex, Convert Vertex, Mask Feather, Pen.
    let ctx = h.ctx.clone();
    let mut seen = vec![];
    for _ in 0..5 {
        effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "tool.pen", json!({})).unwrap();
        seen.push(h.state().ui.tool);
    }
    assert_eq!(seen, vec![Tool::PenAdd, Tool::PenDelete, Tool::PenConvert, Tool::MaskFeather, Tool::Pen]);
    // Add Vertex on the first segment.
    h.state_mut().ui.tool = Tool::PenAdd;
    h.run_steps(2);
    let at = screen(&h, [300.0, 110.0]);
    click(&mut h, at);
    let comp = h.state().session.active_comp().unwrap().clone();
    let sp = comp.layers[0]
        .props
        .sub("contents")
        .unwrap()
        .groups()
        .next()
        .unwrap()
        .sub("contents")
        .unwrap()
        .groups()
        .next()
        .unwrap()
        .get("path")
        .unwrap()
        .value
        .as_path()
        .unwrap()
        .clone();
    assert_eq!(sp.vertices.len(), 4);
}

/// Fit New Layers to Work Area with the playhead past the work area: the Pen's new shape layer
/// spans the work area and the playhead moves into it, so the path and its vertex controls show
/// and the closing click lands.
#[test]
fn pen_draws_on_a_layer_fitted_to_the_work_area_past_the_playhead() {
    let mut h = harness();
    let s = &mut h.state_mut().session;
    s.execute("prefs.set", json!({"key": "general.fitNewLayersToWorkArea", "value": true})).unwrap();
    s.execute("comp.workArea", json!({"start": 1, "end": 2})).unwrap();
    s.set_time(effectcraft_engine::time::Tick::from_seconds_f64(3.0));
    h.state_mut().ui.tool = Tool::Pen;
    h.run_steps(2);
    let n0 = h.state().session.active_comp().unwrap().layers.len();
    for p in [[200.0, 100.0], [400.0, 120.0], [300.0, 260.0]] {
        let at = screen(&h, p);
        click(&mut h, at);
    }
    let l = h.state().session.active_comp().unwrap().layers[0].clone();
    let t = h.state().session.time();
    assert!(l.in_point <= t && t < l.out_point, "the playhead is on the new layer: {t:?} in {:?}..{:?}", l.in_point, l.out_point);
    assert_eq!((l.in_point.seconds().round(), l.out_point.seconds().round()), (1.0, 2.0), "the layer keeps the work area");
    let path = l.props.sub("contents").unwrap().groups().next().unwrap().sub("contents").unwrap().groups().next().unwrap().clone();
    assert!(h.state().auto.find(&format!("viewer.shapePath.{}.vertex.0", path.uid)).is_some(), "the Pen's vertex controls show");
    let at = screen(&h, [200.0, 100.0]);
    click(&mut h, at);
    let comp = h.state().session.active_comp().unwrap().clone();
    assert_eq!(comp.layers.len(), n0 + 1);
    let sp = comp.layers[0].props.find_group(path.uid).unwrap().get("path").unwrap().value.as_path().unwrap().clone();
    assert_eq!(sp.vertices.len(), 3);
    assert!(sp.closed, "the click on the first vertex closes the path");
}

/// The harness with the Box layer selected and its Position keyed from (100, 100) at 0 s to `end`
/// at 2 s, so its motion path shows, and the playhead at `at` s. Snapping is off so a keyframe drag
/// ends where the pointer does, not on a nearby edge or centre.
fn box_with_motion_path(end: [f64; 2], at: f64) -> (Harness<'static, EffectcraftApp>, LayerId) {
    let mut h = harness();
    let box_id: LayerId = h.state().session.active_comp().unwrap().layers[0].id;
    let s = &mut h.state_mut().session;
    s.execute("layer.select", json!({"layers": [box_id.0]})).unwrap();
    s.execute("prop.addKey", json!({"layer": box_id.0, "path": "transform/position", "time": 0.0, "value": [100, 100, 0]})).unwrap();
    s.execute("prop.addKey", json!({"layer": box_id.0, "path": "transform/position", "time": 2.0, "value": [end[0], end[1], 0.0]})).unwrap();
    s.execute("view.snapping", json!({"value": false})).unwrap();
    s.set_time(effectcraft_engine::time::Tick::from_seconds_f64(at));
    (h, box_id)
}

#[test]
fn motion_path_key_drag_edits_that_key() {
    let (mut h, box_id) = box_with_motion_path([500.0, 100.0], 1.0);
    h.run_steps(3);
    assert!(h.state().auto.find(&format!("viewer.motionPath.{}.1", box_id.0)).is_some());
    let from = screen(&h, [500.0, 100.0]);
    let to2 = screen(&h, [500.0, 300.0]);
    drag(&mut h, from, to2);
    let l = h.state().session.active_comp().unwrap().layer(box_id).unwrap().clone();
    let k = &l.props.prop("transform/position").unwrap().keys;
    let v1 = k[1].value.as_vec3();
    assert!((v1[1] - 300.0).abs() < 2.0 && (v1[0] - 500.0).abs() < 2.0, "{v1:?}");
    assert_eq!(k[0].value.as_vec3(), [100.0, 100.0, 0.0]);
}

/// Select every key of the given properties of `layer` (match paths, e.g. `transform/position`).
fn select_keys_of(h: &mut Harness<'_, EffectcraftApp>, layer: LayerId, paths: &[&str]) {
    select_keys_of_layers(h, &[layer], paths);
}

/// [`select_keys_of`] for several layers at once.
fn select_keys_of_layers(h: &mut Harness<'_, EffectcraftApp>, layers: &[LayerId], paths: &[&str]) {
    let comp = h.state().session.active_comp().unwrap().clone();
    let mut entries = vec![];
    for layer in layers {
        let props = &comp.layer(*layer).unwrap().props;
        for path in paths {
            let p = props.prop(path).unwrap_or_else(|| panic!("no {path}"));
            entries.extend(p.keys.iter().map(|k| json!({"layer": layer.0, "prop": p.uid, "time": k.time.seconds()})));
        }
    }
    h.state_mut().session.execute("keys.select", json!({"keys": entries})).unwrap();
    h.run_steps(2);
}

/// With all Position keys of a motion path selected, dragging one of them moves every one of
/// them by the same offset, as in After Effects. A selected key of another property (Scale) stays,
/// and dragging a key that is not selected still moves only that key.
#[test]
fn dragging_a_selected_motion_path_key_moves_all_selected_position_keys() {
    let (mut h, box_id) = box_with_motion_path([500.0, 100.0], 1.0);
    let s = &mut h.state_mut().session;
    s.execute("prop.addKey", json!({"layer": box_id.0, "path": "transform/position", "time": 1.0, "value": [300, 250, 0]})).unwrap();
    s.execute("prop.addKey", json!({"layer": box_id.0, "path": "transform/scale", "time": 0.0, "value": [100, 100, 100]})).unwrap();
    s.execute("prop.addKey", json!({"layer": box_id.0, "path": "transform/scale", "time": 2.0, "value": [150, 150, 100]})).unwrap();
    let position = |h: &Harness<'_, EffectcraftApp>, path: &str| -> Vec<[f64; 3]> {
        let l = h.state().session.active_comp().unwrap().layer(box_id).unwrap().clone();
        l.props.prop(path).unwrap().keys.iter().map(|k| k.value.as_vec3()).collect()
    };
    h.run_steps(3);
    let before = position(&h, "transform/position");
    assert_eq!(before.len(), 3);
    let scale_before = position(&h, "transform/scale");
    select_keys_of(&mut h, box_id, &["transform/position", "transform/scale"]);
    let (from, to) = (screen(&h, [500.0, 100.0]), screen(&h, [540.0, 220.0]));
    drag(&mut h, from, to);
    let after = position(&h, "transform/position");
    for (i, (b, a)) in before.iter().zip(&after).enumerate() {
        assert!((a[0] - b[0] - 40.0).abs() < 2.0 && (a[1] - b[1] - 120.0).abs() < 2.0, "Position key {i} moved from {b:?} to {a:?}, not by (40, 120)");
        assert_eq!(a[2], b[2], "Position key {i} keeps its Z");
    }
    assert_eq!(position(&h, "transform/scale"), scale_before, "the Scale keys are not Position keys");
    // Only the grabbed key moves when it is not part of the selection.
    select_keys_of(&mut h, box_id, &["transform/scale"]);
    let (from, to) = (screen(&h, [540.0, 220.0]), screen(&h, [540.0, 100.0]));
    drag(&mut h, from, to);
    let last = position(&h, "transform/position");
    assert!((last[2][1] - before[2][1]).abs() < 2.0, "the grabbed key moved: {:?}", last[2]);
    assert_eq!(last[..2], after[..2], "the keys outside the selection stay");
}

/// The keys of a child layer follow in comp space: under a parent rotated by 90 degrees the
/// stored offset is the drag offset turned back by that rotation, equal for every selected key, and
/// one undo restores them all.
#[test]
fn selected_motion_path_keys_under_a_rotated_parent_follow_the_pointer_and_undo_together() {
    let (mut h, box_id) = box_with_motion_path([500.0, 100.0], 1.0);
    let plate = layer_id(&h, "Plate");
    let s = &mut h.state_mut().session;
    s.execute("prop.set", json!({"layer": plate, "path": "transform/rotation", "value": 90})).unwrap();
    s.execute("layer.setParent", json!({"layers": [box_id.0], "parent": plate, "compensate": false})).unwrap();
    s.execute("prop.addKey", json!({"layer": box_id.0, "path": "transform/position", "time": 1.0, "value": [300, 250, 0]})).unwrap();
    s.execute("layer.select", json!({"layers": [box_id.0]})).unwrap();
    h.run_steps(3);
    let keys = |h: &Harness<'_, EffectcraftApp>| -> Vec<[f64; 3]> {
        let l = h.state().session.active_comp().unwrap().layer(box_id).unwrap().clone();
        l.props.prop("transform/position").unwrap().keys.iter().map(|k| k.value.as_vec3()).collect()
    };
    let before = keys(&h);
    select_keys_of(&mut h, box_id, &["transform/position"]);
    let from = rect(&h, &format!("viewer.motionPath.{}.2", box_id.0)).center();
    let z = rect(&h, "viewer.comp").width() / 640.0;
    drag(&mut h, from, from + vec2(40.0, 120.0) * z);
    let after = keys(&h);
    // A comp offset (40, 120) is (120, -40) in the space of a parent turned by 90 degrees.
    for (i, (b, a)) in before.iter().zip(&after).enumerate() {
        assert!((a[0] - b[0] - 120.0).abs() < 2.0 && (a[1] - b[1] + 40.0).abs() < 2.0, "key {i} moved from {b:?} to {a:?}, not by (120, -40)");
    }
    assert!(h.state_mut().session.undo());
    assert_eq!(keys(&h), before, "one undo takes back the whole drag");
}

/// The same with Separate Dimensions on, where the dots stand for X and Y Position keys.
#[test]
fn dragging_a_selected_separated_motion_path_key_moves_all_selected_x_and_y_keys() {
    let (mut h, box_id) = box_with_motion_path([500.0, 100.0], 3.0);
    let s = &mut h.state_mut().session;
    s.execute("prop.separateDimensions", json!({"layer": box_id.0, "value": true})).unwrap();
    for (path, value) in [("transform/positionX", 300), ("transform/positionY", 250)] {
        s.execute("prop.addKey", json!({"layer": box_id.0, "path": path, "time": 1.0, "value": value})).unwrap();
    }
    h.run_steps(3);
    let axis = |h: &Harness<'_, EffectcraftApp>, path: &str| -> Vec<f64> {
        let l = h.state().session.active_comp().unwrap().layer(box_id).unwrap().clone();
        l.props.prop(path).unwrap().keys.iter().map(|k| k.value.as_f64()).collect()
    };
    let (x0, y0) = (axis(&h, "transform/positionX"), axis(&h, "transform/positionY"));
    assert_eq!((x0.len(), y0.len()), (3, 3));
    select_keys_of(&mut h, box_id, &["transform/positionX", "transform/positionY"]);
    let (from, to) = (screen(&h, [x0[2] as f32, y0[2] as f32]), screen(&h, [x0[2] as f32 + 40.0, y0[2] as f32 + 120.0]));
    drag(&mut h, from, to);
    for (name, before, d) in [("X", &x0, 40.0), ("Y", &y0, 120.0)] {
        let after = axis(&h, if name == "X" { "transform/positionX" } else { "transform/positionY" });
        for (i, (b, a)) in before.iter().zip(&after).enumerate() {
            assert!((a - b - d).abs() < 2.0, "{name} Position key {i} moved from {b} to {a}, not by {d}");
        }
    }
}

/// Grabbing a dot of which only the X key is selected keeps the other selected X keys in the
/// selection: they follow, and the dot's Y key moves with its X key.
#[test]
fn dragging_a_partly_selected_separated_dot_keeps_the_selected_x_keys() {
    let (mut h, box_id) = box_with_motion_path([500.0, 100.0], 3.0);
    let s = &mut h.state_mut().session;
    s.execute("prop.separateDimensions", json!({"layer": box_id.0, "value": true})).unwrap();
    for (path, value) in [("transform/positionX", 300), ("transform/positionY", 250)] {
        s.execute("prop.addKey", json!({"layer": box_id.0, "path": path, "time": 1.0, "value": value})).unwrap();
    }
    h.run_steps(3);
    let axis = |h: &Harness<'_, EffectcraftApp>, path: &str| -> Vec<f64> {
        let l = h.state().session.active_comp().unwrap().layer(box_id).unwrap().clone();
        l.props.prop(path).unwrap().keys.iter().map(|k| k.value.as_f64()).collect()
    };
    let (x0, y0) = (axis(&h, "transform/positionX"), axis(&h, "transform/positionY"));
    select_keys_of(&mut h, box_id, &["transform/positionX"]);
    let (from, to) = (screen(&h, [x0[2] as f32, y0[2] as f32]), screen(&h, [x0[2] as f32 + 40.0, y0[2] as f32 + 120.0]));
    drag(&mut h, from, to);
    let (x1, y1) = (axis(&h, "transform/positionX"), axis(&h, "transform/positionY"));
    for (i, (b, a)) in x0.iter().zip(&x1).enumerate() {
        assert!((a - b - 40.0).abs() < 2.0, "X Position key {i} moved from {b} to {a}, not by 40");
    }
    assert!((y1[2] - y0[2] - 120.0).abs() < 2.0, "the dot's Y key moves with its X key: {} to {}", y0[2], y1[2]);
    assert_eq!(y1[..2], y0[..2], "the Y keys outside the dot were not selected");
}

/// A parent's and its child's Position keys selected together: the parent's move already
/// carries the child, so the child's own keys must not move on top of it.
#[test]
fn selected_child_keys_do_not_add_the_move_their_selected_parent_already_gives() {
    let (mut h, box_id) = box_with_motion_path([500.0, 100.0], 1.0);
    let plate = LayerId(layer_id(&h, "Plate"));
    let s = &mut h.state_mut().session;
    s.execute("prop.addKey", json!({"layer": plate.0, "path": "transform/position", "time": 0.0, "value": [320, 180, 0]})).unwrap();
    s.execute("prop.addKey", json!({"layer": plate.0, "path": "transform/position", "time": 2.0, "value": [320, 300, 0]})).unwrap();
    s.execute("layer.setParent", json!({"layers": [box_id.0], "parent": plate.0, "compensate": false})).unwrap();
    s.execute("layer.select", json!({"layers": [box_id.0, plate.0]})).unwrap();
    h.run_steps(3);
    let keys = |h: &Harness<'_, EffectcraftApp>, layer: LayerId| -> Vec<[f64; 3]> {
        let l = h.state().session.active_comp().unwrap().layer(layer).unwrap().clone();
        l.props.prop("transform/position").unwrap().keys.iter().map(|k| k.value.as_vec3()).collect()
    };
    let (plate_before, box_before) = (keys(&h, plate), keys(&h, box_id));
    select_keys_of_layers(&mut h, &[box_id, plate], &["transform/position"]);
    let from = rect(&h, &format!("viewer.motionPath.{}.1", plate.0)).center();
    let z = rect(&h, "viewer.comp").width() / 640.0;
    drag(&mut h, from, from + vec2(40.0, -60.0) * z);
    for (i, (b, a)) in plate_before.iter().zip(keys(&h, plate)).enumerate() {
        assert!((a[0] - b[0] - 40.0).abs() < 2.0 && (a[1] - b[1] + 60.0).abs() < 2.0, "parent key {i} moved from {b:?} to {a:?}, not by (40, -60)");
    }
    for (i, (b, a)) in box_before.iter().zip(keys(&h, box_id)).enumerate() {
        assert!((a[0] - b[0]).abs() < 2.0 && (a[1] - b[1]).abs() < 2.0, "child key {i} moved from {b:?} to {a:?}: the parent carries it");
    }
    // The same drag grabbing the child's dot: the parent's keys still move by the drag, the child's stay.
    assert!(h.state_mut().session.undo());
    assert_eq!((keys(&h, plate), keys(&h, box_id)), (plate_before.clone(), box_before.clone()), "one undo takes back the whole drag");
    h.run_steps(2);
    let from = rect(&h, &format!("viewer.motionPath.{}.0", box_id.0)).center();
    drag(&mut h, from, from + vec2(40.0, -60.0) * z);
    for (i, (b, a)) in plate_before.iter().zip(keys(&h, plate)).enumerate() {
        assert!(
            (a[0] - b[0] - 40.0).abs() < 2.0 && (a[1] - b[1] + 60.0).abs() < 2.0,
            "parent key {i} moved from {b:?} to {a:?}, not by (40, -60), child dot grabbed"
        );
    }
    for (i, (b, a)) in box_before.iter().zip(keys(&h, box_id)).enumerate() {
        assert!((a[0] - b[0]).abs() < 2.0 && (a[1] - b[1]).abs() < 2.0, "child key {i} moved from {b:?} to {a:?}, child dot grabbed");
    }
}

#[test]
fn dragging_selected_motion_keys_compensates_ancestors_at_each_key_time() {
    use effectcraft_engine::commands::expr_tools::eval_ctx;
    use effectcraft_engine::keyframe::Value;
    use effectcraft_engine::project::{Layer, Property};
    use effectcraft_engine::render::{EvalCtx, ExprHost};

    struct DrivenParent;
    impl ExprHost for DrivenParent {
        fn eval(&self, ctx: &EvalCtx<'_>, layer: &Layer, prop: &Property, value: &Value) -> Result<Value, String> {
            let [x, y, z] = value.as_vec3();
            let factor = if prop.match_id == "scale" {
                let position = ctx.position(layer, layer.transform().unwrap());
                1.0 + (position[0] - 400.0).max(0.0) / 80.0
            } else {
                2.0
            };
            Ok(Value::Vec3([x * factor, y, z]))
        }
    }

    let (mut h, child) = box_with_motion_path([430.0, 200.0], 1.5);
    let parent = LayerId(layer_id(&h, "Plate"));
    let s = &mut h.state_mut().session;
    s.expr = Some(std::sync::Arc::new(DrivenParent));
    let middle = s.execute("layer.newNull", json!({"name": "Middle"})).unwrap()["layer"].as_u64().unwrap();
    for path in ["transform/anchor", "transform/position"] {
        s.execute("prop.set", json!({"layer": middle, "path": path, "value": [0, 0, 0]})).unwrap();
    }
    s.execute("layer.setParent", json!({"layers": [middle], "parent": parent.0, "compensate": false})).unwrap();
    s.execute("layer.setParent", json!({"layers": [child.0], "parent": middle, "compensate": false})).unwrap();
    s.execute("layer.timing", json!({"layers": [child.0], "start": 0.5})).unwrap();
    let l = s.active_comp().unwrap().layer(child).unwrap();
    let child_times: Vec<_> = l.props.prop("transform/position").unwrap().keys.iter().map(|k| l.comp_time(k.time)).collect();
    for (time, x, angle) in [(child_times[0], 140, 0), (child_times[1], 200, 90)] {
        s.execute("prop.addKey", json!({"layer": parent.0, "path": "transform/position", "time": time.seconds(), "timeBase": "comp", "value": [x, 180, 0]}))
            .unwrap();
        s.execute("prop.addKey", json!({"layer": parent.0, "path": "transform/rotation", "time": time.seconds(), "timeBase": "comp", "value": angle})).unwrap();
    }
    s.execute("prop.setExpression", json!({"layer": parent.0, "path": "transform/position", "expression": "[value[0] * 2, value[1], value[2]]"})).unwrap();
    s.execute(
        "prop.setExpression",
        json!({"layer": parent.0, "path": "transform/scale", "expression": "[value[0] * (1 + Math.max(transform.position[0] - 400, 0) / 80), value[1], value[2]]"}),
    )
    .unwrap();
    s.execute("layer.select", json!({"layers": [child.0, parent.0]})).unwrap();
    let parent_position = s.active_comp().unwrap().layer(parent).unwrap().props.prop("transform/position").unwrap();
    let parent_key = json!({"layer": parent.0, "prop": parent_position.uid, "time": parent_position.keys[1].time.seconds()});
    select_keys_of(&mut h, child, &["transform/position"]);
    h.state_mut().session.execute("keys.select", json!({"keys": [parent_key], "add": true})).unwrap();
    h.run_steps(3);

    let world_positions = |h: &Harness<'_, EffectcraftApp>| {
        let s = &h.state().session;
        let (cid, comp) = (s.active_comp_id().unwrap(), s.active_comp().unwrap());
        let child = comp.layer(child).unwrap();
        child_times
            .iter()
            .map(|&time| {
                let ctx = eval_ctx(s, cid, comp, time);
                let anchor = ctx.v3(child, child.transform().unwrap(), "anchor", [0.0; 3]);
                ctx.world_matrix(child).apply(anchor.into())
            })
            .collect::<Vec<_>>()
    };
    let before = world_positions(&h);
    let z = rect(&h, "viewer.comp").width() / 640.0;
    for grabbed in [parent, child] {
        if grabbed == child {
            // The parent doesn't move at the playhead. The child's second key must still follow
            // the pointer because the drawn marker uses its own motion-path key time.
            h.state_mut().session.set_time(child_times[0]);
            h.run_steps(3);
        }
        let dot = format!("viewer.motionPath.{}.1", grabbed.0);
        let from = rect(&h, &dot).center();
        let to = from + vec2(40.0, -25.0) * z;
        drag(&mut h, from, to);
        if grabbed == child {
            assert!(rect(&h, &dot).center().distance(to) < 2.0, "the grabbed child marker must follow the pointer");
        }
        // The parent stays put at the first key. At the second it is rotated and moves and scales
        // through its expressions. Both child keys must travel by the same comp-space distance.
        for (start, end) in before.iter().zip(world_positions(&h)) {
            let d = end - *start;
            assert!((d.x - 40.0).abs() < 2.0 && (d.y + 25.0).abs() < 2.0, "child key moved by {d:?}, expected (40, -25)");
        }
        assert!(h.state_mut().session.undo());
        assert_eq!(world_positions(&h), before);
    }
}

#[test]
fn pen_tools_insert_a_key_at_the_editable_frame_dot_under_an_animated_parent() {
    use effectcraft_engine::commands::expr_tools::eval_ctx;
    use effectcraft_engine::time::Tick;

    let (mut h, child) = box_with_motion_path([500.0, 100.0], 1.0);
    let parent = layer_id(&h, "Plate");
    let s = &mut h.state_mut().session;
    s.execute("layer.setParent", json!({"layers": [child.0], "parent": parent, "compensate": false})).unwrap();
    for (time, angle) in [(0.0, 0), (1.0, 180), (2.0, 0)] {
        s.execute("prop.addKey", json!({"layer": parent, "path": "transform/rotation", "time": time, "value": angle})).unwrap();
    }
    let comp = s.active_comp().unwrap();
    let time = comp.frame_rate.snap_nearest(Tick::from_seconds_f64(1.0));
    let ectx = eval_ctx(s, s.active_comp_id().unwrap(), comp, time);
    let layer = comp.layer(child).unwrap();
    let anchor = ectx.v3(layer, layer.transform().unwrap(), "anchor", [0.0; 3]);
    let world = ectx.world_matrix(layer).apply(anchor.into());
    // Both child keys have the same parent rotation. The exact midpoint is on the other side
    // of the parent's anchor from where interpolation between the endpoint transforms puts it.
    h.run_steps(3);
    let at = screen(&h, [world.x as f32, world.y as f32]);
    for tool in [Tool::Pen, Tool::PenAdd] {
        h.state_mut().ui.tool = tool;
        h.run_steps(2);
        click(&mut h, at);
        let keys = &h.state().session.active_comp().unwrap().layer(child).unwrap().props.prop("transform/position").unwrap().keys;
        assert_eq!(keys.len(), 3, "{tool:?} should insert a motion-path key");
        assert_eq!(keys[1].time, time, "{tool:?} should insert at the chosen frame");
        // Add Vertex commits on release, after that frame's overlays were gathered. The previous
        // frame can still report the old second key under the same index.
        let id = format!("viewer.motionPath.{}.1", child.0);
        let marker = h.state().auto.elements.iter().find(|e| e.id == id).unwrap_or_else(|| panic!("{tool:?} did not draw the new key"));
        let [x, y, width, height] = marker.rect;
        let center = pos2(x + width * 0.5, y + height * 0.5);
        assert!(center.distance(at) < 1.0, "{tool:?} moved the new key from {at:?} to {center:?}");
        assert!(h.state_mut().session.undo());
    }
}

/// Roving keys change their times when the keys around them move. The selected keys still
/// all move by the drag offset, not the key that sits at an old time.
#[test]
fn dragging_selected_motion_path_keys_with_roving_keys_between_moves_every_key() {
    let (mut h, box_id) = box_with_motion_path([500.0, 100.0], 1.0);
    let s = &mut h.state_mut().session;
    s.execute("prop.addKey", json!({"layer": box_id.0, "path": "transform/position", "time": 1.0, "value": [150, 100, 0]})).unwrap();
    s.execute("prop.addKey", json!({"layer": box_id.0, "path": "transform/position", "time": 3.0, "value": [600, 100, 0]})).unwrap();
    let uid = s.active_comp().unwrap().layer(box_id).unwrap().props.prop("transform/position").unwrap().uid;
    let entries: Vec<_> = [1.0, 2.0].iter().map(|t| json!({"layer": box_id.0, "prop": uid, "time": t})).collect();
    s.execute("keys.select", json!({"keys": entries})).unwrap();
    s.execute("keys.interpolation", json!({"roving": true})).unwrap();
    h.run_steps(3);
    let keys = |h: &Harness<'_, EffectcraftApp>| -> Vec<(f64, [f64; 3])> {
        let l = h.state().session.active_comp().unwrap().layer(box_id).unwrap().clone();
        l.props.prop("transform/position").unwrap().keys.iter().map(|k| (k.time.seconds(), k.value.as_vec3())).collect()
    };
    let before = keys(&h);
    assert!((before[1].0 - 1.0).abs() > 0.1, "the roving key was retimed along the path: {before:?}");
    select_keys_of(&mut h, box_id, &["transform/position"]);
    // One big pointer step: the key that sits at an old time after the first write is a neighbour.
    let (from, to) = (screen(&h, [100.0, 100.0]), screen(&h, [100.0, 350.0]));
    h.input_mut().events.push(Event::PointerMoved(from));
    h.input_mut().events.push(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() });
    h.step();
    h.input_mut().events.push(Event::PointerMoved(to));
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() });
    h.run_steps(2);
    let after = keys(&h);
    assert_eq!(after.len(), 4);
    for (i, (b, a)) in before.iter().zip(&after).enumerate() {
        assert!((a.1[0] - b.1[0]).abs() < 2.0 && (a.1[1] - b.1[1] - 250.0).abs() < 2.0, "key {i} moved from {:?} to {:?}, not by (0, 250)", b.1, a.1);
    }
}

/// The layers a key drag takes along are no snap targets: a layer edge next to the grabbed
/// key does not pull the key back and forth while the edge itself moves with the drag.
#[test]
fn dragged_along_layers_are_not_snap_targets_of_a_motion_path_key_drag() {
    let (mut h, box_id) = box_with_motion_path([500.0, 100.0], 1.0);
    // A 100×100 layer whose left edge, x 102, is 4 px from where the grabbed key is dragged to.
    let target = h.state_mut().session.execute("layer.newSolid", json!({"name": "Target", "color": "#20e040", "width": 100, "height": 100})).unwrap()["layer"]
        .as_u64()
        .unwrap();
    let s = &mut h.state_mut().session;
    for t in [0.0, 2.0] {
        s.execute("prop.addKey", json!({"layer": target, "path": "transform/position", "time": t, "value": [152, 100, 0]})).unwrap();
    }
    s.execute("view.snapping", json!({"value": true})).unwrap();
    s.execute("layer.select", json!({"layers": [box_id.0]})).unwrap();
    h.run_steps(3);
    select_keys_of_layers(&mut h, &[box_id, LayerId(target)], &["transform/position"]);
    let (from, to) = (screen(&h, [100.0, 100.0]), screen(&h, [106.0, 100.0]));
    hold_drag(&mut h, from, to, Default::default());
    let l = h.state().session.active_comp().unwrap().layer(box_id).unwrap().clone();
    let key = l.props.prop("transform/position").unwrap().keys[0].value.as_vec3();
    assert!((key[0] - 106.0).abs() < 0.5 && (key[1] - 100.0).abs() < 0.5, "the key lands where the pointer is: {key:?}");
}

/// The first mask path of layer `name`.
fn mask_path(h: &Harness<'_, EffectcraftApp>, name: &str) -> effectcraft_engine::keyframe::ShapePath {
    let l = h.state().session.active_comp().unwrap().layers.iter().find(|l| l.name == name).unwrap().clone();
    l.masks().unwrap().groups().next().unwrap().get("path").unwrap().value.as_path().unwrap().clone()
}

/// A Shift-click with the Pen puts the next point straight below, beside or diagonal to the
/// one before it; without Shift it goes where it was clicked.
#[test]
fn pen_shift_click_draws_a_straight_segment() {
    let mut h = harness();
    let plate = layer_id(&h, "Plate");
    h.state_mut().session.execute("layer.select", json!({"layers": [plate]})).unwrap();
    h.state_mut().session.execute("view.snapping", json!({"value": false})).unwrap();
    h.state_mut().ui.tool = Tool::Pen;
    h.run_steps(2);
    let first = screen(&h, [100.0, 60.0]);
    click(&mut h, first);
    let shift_click = |h: &mut Harness<'_, EffectcraftApp>, p: Pos2| {
        let shift = egui::Modifiers::SHIFT;
        h.input_mut().events.push(Event::ModifiersChanged(shift));
        h.input_mut().events.push(Event::PointerMoved(p));
        h.step();
        h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: true, modifiers: shift });
        h.step();
        h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: false, modifiers: shift });
        h.input_mut().events.push(Event::ModifiersChanged(egui::Modifiers::NONE));
        h.run_steps(2);
    };
    let down = screen(&h, [112.0, 250.0]);
    shift_click(&mut h, down);
    let free = screen(&h, [300.0, 290.0]);
    click(&mut h, free);
    let drawn = mask_path(&h, "Plate");
    let near = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() < 1.0 && (a[1] - b[1]).abs() < 1.0;
    assert_eq!(drawn.vertices.len(), 3, "{drawn:?}");
    assert!(near(drawn.vertices[1], [100.0, 250.0]), "straight down: {drawn:?}");
    assert!(near(drawn.vertices[2], [300.0, 290.0]), "no Shift, no constraint: {drawn:?}");
}

/// Drawing a mask with the Pen, moving a point and undoing take one action back per undo; a
/// double-click on a point selects all of them in a free-transform box, and dragging inside it
/// (or, once the box is gone, dragging a point) moves the whole mask.
#[test]
fn pen_mask_undoes_step_by_step_and_double_click_moves_the_whole_mask() {
    let mut h = harness();
    let plate = layer_id(&h, "Plate");
    h.state_mut().session.execute("layer.select", json!({"layers": [plate]})).unwrap();
    h.state_mut().session.execute("view.snapping", json!({"value": false})).unwrap();
    h.state_mut().ui.tool = Tool::Pen;
    h.run_steps(2);
    let corners = [[100.0, 60.0], [500.0, 60.0], [500.0, 300.0], [100.0, 300.0]];
    for p in corners.iter().chain([&corners[0]]) {
        let at = screen(&h, [p[0] as f32, p[1] as f32]);
        click(&mut h, at);
    }
    let drawn = mask_path(&h, "Plate");
    let near = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() < 1.0 && (a[1] - b[1]).abs() < 1.0;
    assert!(drawn.closed && drawn.vertices.len() == 4 && drawn.vertices.iter().zip(&corners).all(|(v, c)| near(*v, *c)), "{drawn:?}");
    h.state_mut().ui.tool = Tool::Selection;
    h.run_steps(2);
    // Move one point: one undo step puts it back, the next reopens the path, the next removes the
    // last point.
    let (from, to) = (screen(&h, [500.0, 60.0]), screen(&h, [520.0, 80.0]));
    drag(&mut h, from, to);
    let moved = mask_path(&h, "Plate");
    assert!(near(moved.vertices[1], [520.0, 80.0]) && moved.vertices[0] == drawn.vertices[0], "{moved:?}");
    let undo = |h: &mut Harness<'_, EffectcraftApp>| {
        h.state_mut().session.execute("edit.undo", json!({})).unwrap();
        h.run_steps(2);
        mask_path(h, "Plate")
    };
    assert_eq!(undo(&mut h), drawn);
    assert!(!undo(&mut h).closed);
    assert_eq!(undo(&mut h).vertices.len(), 3);
    for _ in 0..3 {
        h.state_mut().session.execute("edit.redo", json!({})).unwrap();
    }
    h.run_steps(2);
    // Double-click a point: all of them selected, in a free-transform box.
    let at = screen(&h, [100.0, 300.0]);
    h.input_mut().events.push(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false, true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() });
    }
    h.run_steps(3);
    assert_eq!(h.state().session.state.selected_vertices.len(), 4);
    assert!(h.state().auto.find("viewer.freeTransform.handle.0").is_some(), "the free-transform box is up");
    // Dragging inside the box moves the whole mask.
    let (from, to) = (screen(&h, [300.0, 120.0]), screen(&h, [310.0, 130.0]));
    drag(&mut h, from, to);
    let path = mask_path(&h, "Plate");
    assert!(path.vertices.iter().zip(&moved.vertices).all(|(v, c)| near(*v, [c[0] + 10.0, c[1] + 10.0])), "{path:?}");
    // A click away ends the box; the points stay selected and dragging one moves them all.
    let away = screen(&h, [600.0, 340.0]);
    click(&mut h, away);
    h.run_steps(2);
    assert!(h.state().auto.find("viewer.freeTransform.handle.0").is_none());
    let (from, to) = (screen(&h, [110.0, 310.0]), screen(&h, [100.0, 300.0]));
    drag(&mut h, from, to);
    let back = mask_path(&h, "Plate");
    assert!(back.vertices.iter().zip(&moved.vertices).all(|(v, c)| near(*v, *c)), "{back:?}");
}

/// Clicking away from a mask's path, even on its own layer, deselects the mask's points;
/// the layer stays selected.
#[test]
fn clicking_off_a_mask_deselects_its_points() {
    let mut h = harness();
    let plate = layer_id(&h, "Plate");
    let s = &mut h.state_mut().session;
    s.execute("layer.select", json!({"layers": [plate]})).unwrap();
    s.execute("mask.new", json!({"layer": plate, "vertices": [[100.0, 60.0], [500.0, 60.0], [500.0, 300.0], [100.0, 300.0]], "closed": true})).unwrap();
    h.state_mut().ui.tool = Tool::Selection;
    h.run_steps(2);
    let at = screen(&h, [500.0, 60.0]);
    click(&mut h, at);
    assert_eq!(h.state().session.state.selected_vertices.len(), 1, "a click on a point selects it");
    let away = screen(&h, [200.0, 250.0]);
    click(&mut h, away);
    assert!(h.state().session.state.selected_vertices.is_empty(), "a click off the path deselects its points");
    assert_eq!(h.state().session.state.selected_layers, vec![LayerId(plate)], "the layer stays selected");
}

/// A straight two-key motion path shows Bezier handles at both keys, and dragging one pulls the
/// path into a curve.
#[test]
fn a_straight_motion_path_has_handles_to_curve_it() {
    let (mut h, box_id) = box_with_motion_path([400.0, 100.0], 1.0);
    h.run_steps(3);
    let (out0, in1) = (format!("viewer.motionPath.{}.0.out", box_id.0), format!("viewer.motionPath.{}.1.in", box_id.0));
    assert!(h.state().auto.find(&in1).is_some(), "the second key has a handle");
    // The first key's auto-Bezier handle lies a sixth of the way along the path, as After Effects
    // puts it: drag it down 150 px.
    let from = rect(&h, &out0).center();
    assert!(from.distance(screen(&h, [150.0, 100.0])) < 2.0, "{from:?}");
    let to = screen(&h, [150.0, 250.0]);
    drag(&mut h, from, to);
    let p = h.state().session.active_comp().unwrap().layer(box_id).unwrap().props.prop("transform/position").unwrap().clone();
    assert!(!p.keys[0].spatial_auto);
    let t = p.keys[0].spatial_out;
    assert!((t[0] - 50.0).abs() < 2.0 && (t[1] - 150.0).abs() < 2.0, "{t:?}");
    let mid = p.value_at(effectcraft_engine::time::Tick::from_seconds_f64(1.0)).as_vec3();
    assert!(mid[1] > 130.0, "the path curves: {mid:?}");
}

#[test]
fn mask_feather_tool_adds_and_drags_feather_points() {
    let mut h = harness();
    // A mask on the Box (80×80 at the comp centre, comp 280…360 × 140…220): layer 10…70.
    let (box_id, mask) = {
        let s = &mut h.state_mut().session;
        let b = s.active_comp().unwrap().layers.iter().find(|l| l.name == "Box").unwrap().id;
        let m = s.execute("mask.new", json!({"layer": b.0, "vertices": [[10, 10], [70, 10], [70, 70], [10, 70]], "closed": true})).unwrap()["mask"]
            .as_u64()
            .unwrap();
        s.execute("layer.select", json!({"layers": [b.0]})).unwrap();
        (b, m)
    };
    h.state_mut().ui.tool = Tool::MaskFeather;
    h.run_steps(3);
    // Press on the top edge (comp 320,150) and drag 12 px up: an outer feather point of ≈12 px.
    let from = screen(&h, [320.0, 150.0]);
    let z = rect(&h, "viewer.comp").width() / 640.0;
    drag(&mut h, from, from - vec2(0.0, 12.0 * z));
    let pts = h.state_mut().session.execute("mask.featherPoint.list", json!({"layer": box_id.0, "mask": mask})).unwrap();
    let r = pts["points"][0]["radius"].as_f64().unwrap();
    assert!((r - 12.0).abs() < 1.5, "{pts}");
    assert_eq!(pts["points"][0]["segment"], json!(0));
    // The handle is registered; dragging it inwards makes it an inner feather point.
    h.run_steps(2);
    let handle = rect(&h, &format!("viewer.mask.{mask}.feather.0")).center();
    let to = screen(&h, [320.0, 160.0]);
    drag(&mut h, handle, to);
    let pts = h.state_mut().session.execute("mask.featherPoint.list", json!({"layer": box_id.0, "mask": mask})).unwrap();
    let r = pts["points"][0]["radius"].as_f64().unwrap();
    assert!((r + 10.0).abs() < 1.5, "{pts}");
    assert_eq!(pts["points"].as_array().unwrap().len(), 1);
    // One drag = one undo step each.
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    let pts = h.state_mut().session.execute("mask.featherPoint.list", json!({"layer": box_id.0, "mask": mask})).unwrap();
    assert!(pts["points"][0]["radius"].as_f64().unwrap() > 0.0);
}

#[test]
fn region_of_interest_resizes_by_its_handles() {
    let mut h = harness();
    h.state_mut().session.execute("view.setRegionOfInterest", json!({"rect": [100, 50, 200, 200]})).unwrap();
    h.run_steps(3);
    // Bottom-right corner (handle 2) to (400, 300): the top-left stays.
    let c = rect(&h, "viewer.regionOfInterest.handle.2").center();
    let to = screen(&h, [400.0, 300.0]);
    drag(&mut h, c, to);
    let r = h.state().session.state.region_of_interest.expect("roi");
    assert!((r[0] - 100.0).abs() <= 1.0 && (r[1] - 50.0).abs() <= 1.0 && (r[2] - 300.0).abs() <= 2.0 && (r[3] - 250.0).abs() <= 2.0, "{r:?}");
    // The left edge (handle 7) only moves x.
    h.run_steps(2);
    let c = rect(&h, "viewer.regionOfInterest.handle.7").center();
    let to = pos2(screen(&h, [150.0, 0.0]).x, c.y + 40.0);
    drag(&mut h, c, to);
    let r = h.state().session.state.region_of_interest.expect("roi");
    assert!((r[0] - 150.0).abs() <= 1.0 && (r[1] - 50.0).abs() <= 1.0 && (r[2] - 250.0).abs() <= 2.0 && (r[3] - 250.0).abs() <= 2.0, "{r:?}");
}

#[test]
fn pan_behind_snaps_the_anchor_point() {
    let mut h = harness();
    let box_id = h.state().session.active_comp().unwrap().layers[0].id;
    h.state_mut().session.execute("prop.set", json!({"layer": box_id.0, "path": "transform/position", "value": [100, 100, 0]})).unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": [box_id.0]})).unwrap();
    h.state_mut().ui.tool = Tool::PanBehind;
    h.run_steps(2);
    // Drag the anchor (at the box centre) to 3 px from the comp centre: it snaps there, and the
    // position follows so the box doesn't move.
    let (from, to) = (screen(&h, [100.0, 100.0]), screen(&h, [323.0, 182.0]));
    hold_drag(&mut h, from, to, Default::default());
    let (p, a) = position_and_anchor(&h, box_id);
    assert!((p[0] - 320.0).abs() < 0.01 && (p[1] - 180.0).abs() < 0.01, "anchor point snapped to the comp centre: {p:?}");
    assert!((a[0] - 260.0).abs() < 0.01 && (a[1] - 120.0).abs() < 0.01, "{a:?}");
}

/// Pan Behind snaps the anchor to its own layer's corners, edge midpoints and centre
/// (only the anchor itself is left out: the box stays put while the anchor moves).
#[test]
fn pan_behind_snaps_the_anchor_to_its_own_layer() {
    let mut h = harness();
    let box_id = h.state().session.active_comp().unwrap().layers[0].id;
    h.state_mut().session.execute("prop.set", json!({"layer": box_id.0, "path": "transform/position", "value": [100, 100, 0]})).unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": [box_id.0]})).unwrap();
    h.state_mut().ui.tool = Tool::PanBehind;
    h.run_steps(2);
    // The 80×80 box spans (60, 60)–(140, 140). Its anchor, dragged to 3 px from the top-left
    // corner, lands on it.
    let (from, to) = (screen(&h, [100.0, 100.0]), screen(&h, [63.0, 62.0]));
    hold_drag(&mut h, from, to, Default::default());
    let (p, a) = position_and_anchor(&h, box_id);
    assert!(a[0].abs() < 0.01 && a[1].abs() < 0.01, "anchor point snapped to the corner: {a:?}");
    assert!((p[0] - 60.0).abs() < 0.01 && (p[1] - 60.0).abs() < 0.01, "the box stays put: {p:?}");
    // And back to near the centre: it snaps there.
    let (from, to) = (screen(&h, [61.0, 61.0]), screen(&h, [103.0, 98.0]));
    hold_drag(&mut h, from, to, Default::default());
    let (p, a) = position_and_anchor(&h, box_id);
    assert!((a[0] - 40.0).abs() < 0.01 && (a[1] - 40.0).abs() < 0.01, "anchor point snapped to the centre: {a:?}");
    assert!((p[0] - 100.0).abs() < 0.01 && (p[1] - 100.0).abs() < 0.01, "{p:?}");
}

/// With Pan Behind, Alt-drag moves the anchor point alone (the layer shifts, its
/// position stays), Shift keeps the move to one axis, and Ctrl+double-clicking the tool's button
/// centres the anchor point in the layer content.
#[test]
fn pan_behind_alt_moves_the_anchor_alone_shift_constrains_and_the_tool_button_centres_it() {
    let mut h = harness();
    let box_id = h.state().session.active_comp().unwrap().layers[0].id;
    h.state_mut().session.execute("prop.set", json!({"layer": box_id.0, "path": "transform/position", "value": [100, 100, 0]})).unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": [box_id.0]})).unwrap();
    h.state_mut().session.execute("view.snapping", json!({"value": false})).unwrap();
    h.state_mut().ui.tool = Tool::PanBehind;
    h.run_steps(2);
    let close = |a: [f64; 3], b: [f64; 2]| (a[0] - b[0]).abs() < 0.01 && (a[1] - b[1]).abs() < 0.01;
    // Alt: the anchor point moves by the drag, Position stays.
    let (from, to) = (screen(&h, [100.0, 100.0]), screen(&h, [120.0, 105.0]));
    hold_drag(&mut h, from, to, egui::Modifiers::ALT);
    let (p, a) = position_and_anchor(&h, box_id);
    assert!(close(a, [60.0, 45.0]) && close(p, [100.0, 100.0]), "Alt moves the anchor point alone: {a:?} {p:?}");
    // Shift: the move keeps to the axis dragged along most (Position compensates).
    h.state_mut().session.execute("prop.set", json!({"layer": box_id.0, "path": "transform/anchor", "value": [40, 40, 0]})).unwrap();
    h.run_steps(2);
    let (from, to) = (screen(&h, [100.0, 100.0]), screen(&h, [130.0, 110.0]));
    hold_drag(&mut h, from, to, egui::Modifiers::SHIFT);
    let (p, a) = position_and_anchor(&h, box_id);
    assert!(close(a, [70.0, 40.0]) && close(p, [130.0, 100.0]), "Shift keeps to x: {a:?} {p:?}");
    // Ctrl+double-click the tool's button: Center Anchor Point in Layer Content (the layer stays).
    let ctrl = egui::Modifiers { ctrl: true, command: true, ..Default::default() };
    let b = rect(&h, "tools.PanBehind").center();
    h.input_mut().events.push(Event::ModifiersChanged(ctrl));
    h.input_mut().events.push(Event::PointerMoved(b));
    h.step();
    for _ in 0..2 {
        h.input_mut().events.push(Event::PointerButton { pos: b, button: egui::PointerButton::Primary, pressed: true, modifiers: ctrl });
        h.input_mut().events.push(Event::PointerButton { pos: b, button: egui::PointerButton::Primary, pressed: false, modifiers: ctrl });
    }
    h.run_steps(2);
    h.input_mut().events.push(Event::ModifiersChanged(Default::default()));
    h.step();
    let (p, a) = position_and_anchor(&h, box_id);
    assert!(close(a, [40.0, 40.0]) && close(p, [100.0, 100.0]), "anchor point centred: {a:?} {p:?}");
}

/// Drag from `from` to `to` with `modifiers` held, holding the end point a frame (the viewer's
/// gestures apply the pointer of the previous frame).
fn hold_drag(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2, modifiers: egui::Modifiers) {
    h.input_mut().events.push(Event::ModifiersChanged(modifiers));
    h.input_mut().events.push(Event::PointerMoved(from));
    h.input_mut().events.push(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers });
    h.step();
    for i in 1..=10 {
        h.input_mut().events.push(Event::PointerMoved(from + (to - from) * (i.min(8) as f32 / 8.0)));
        h.step();
    }
    h.input_mut().events.push(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers });
    h.run_steps(2);
    h.input_mut().events.push(Event::ModifiersChanged(Default::default()));
    h.step();
}

/// A layer's Position and Anchor Point.
fn position_and_anchor(h: &Harness<'_, EffectcraftApp>, layer: LayerId) -> ([f64; 3], [f64; 3]) {
    let l = h.state().session.active_comp().unwrap().layer(layer).unwrap().clone();
    (l.props.prop("transform/position").unwrap().value.as_vec3(), l.props.prop("transform/anchor").unwrap().value.as_vec3())
}

#[test]
fn reference_axes_toggle_from_the_3d_settings() {
    let mut h = harness();
    // A 3D layer makes the axes relevant.
    let box_id = h.state().session.active_comp().unwrap().layers[0].id;
    h.state_mut().session.execute("layer.setSwitch", json!({"layers": [box_id.0], "switch": "threeD", "value": true})).unwrap();
    h.run_steps(3);
    assert!(h.state().auto.find("viewer.referenceAxes").is_some(), "on by default (Settings ▸ 3D)");
    // Issue #64: one compass, not two.
    assert_eq!(h.state().auto.query("viewer.referenceAxes").len(), 1);
    // Hollistic: the guides menu no longer offers them; Settings ▸ 3D does.
    let g = rect(&h, "viewer.grid").center();
    click(&mut h, g);
    h.run_steps(2);
    assert!(h.state().auto.find("viewer.gridItem.3").is_some() && h.state().auto.find("viewer.gridItem.4").is_none(), "safe zones, grid, guides, rulers");
    click(&mut h, g);
    h.state_mut().session.prefs.three_d.show_reference_axes = false;
    h.run_steps(3);
    assert!(h.state().auto.find("viewer.referenceAxes").is_none());
}

/// Drag with `button` from `from` to `to` in steps, then release.
fn drag_with(h: &mut Harness<'_, EffectcraftApp>, button: egui::PointerButton, from: Pos2, to: Pos2) {
    h.input_mut().events.push(Event::PointerMoved(from));
    h.input_mut().events.push(Event::PointerButton { pos: from, button, pressed: true, modifiers: Default::default() });
    h.step();
    for i in 1..=8 {
        h.input_mut().events.push(Event::PointerMoved(from + (to - from) * (i as f32 / 8.0)));
        h.step();
    }
    h.input_mut().events.push(Event::PointerButton { pos: to, button, pressed: false, modifiers: Default::default() });
    h.run_steps(3);
}

#[test]
fn middle_and_hand_drags_pan_the_viewer_and_the_pan_stays_after_release() {
    let mut h = harness();
    let c = rect(&h, "viewer.comp").center();
    let before = h.state().ui.viewer.pan;
    // Middle-button drag with the Selection tool: pans, and stays panned after the release.
    drag_with(&mut h, egui::PointerButton::Middle, c, c + vec2(120.0, 60.0));
    let after = h.state().ui.viewer.pan;
    assert!((after[0] - before[0] - 120.0).abs() < 1.0 && (after[1] - before[1] - 60.0).abs() < 1.0, "{before:?} → {after:?}");
    assert_eq!(h.state().ui.tool, Tool::Selection, "the tool is unchanged");
    // The Hand tool's primary drag keeps its pan too.
    h.state_mut().ui.tool = Tool::Hand;
    h.run_steps(2);
    let c = rect(&h, "viewer.comp").center();
    drag_with(&mut h, egui::PointerButton::Primary, c, c - vec2(50.0, 30.0));
    let end = h.state().ui.viewer.pan;
    assert!((end[0] - after[0] + 50.0).abs() < 1.0 && (end[1] - after[1] + 30.0).abs() < 1.0, "{after:?} → {end:?}");
}

/// A middle-drag over a layer pans the view and leaves the layer alone, selected or not,
/// with any tool, and adds no undo step.
#[test]
fn middle_drag_over_a_layer_pans_and_leaves_the_layer_where_it_is() {
    let mut h = harness();
    let id = layer_named(&h, "Box");
    let c = rect(&h, "viewer.comp").center();
    for (select, tool) in [(false, Tool::Selection), (true, Tool::Selection), (true, Tool::Rotate), (true, Tool::Type)] {
        let selection = if select { json!({"layers": [id.0]}) } else { json!({"layers": []}) };
        h.state_mut().session.execute("layer.select", selection).unwrap();
        h.state_mut().ui.tool = tool;
        h.state_mut().ui.viewer.pan = [0.0, 0.0];
        h.run_steps(2);
        let (p0, steps) = (position_of(&h, id), h.state().session.history.undo.len());
        drag_with(&mut h, egui::PointerButton::Middle, c, c + vec2(120.0, 60.0));
        let pan = h.state().ui.viewer.pan;
        assert!((pan[0] - 120.0).abs() < 1.0 && (pan[1] - 60.0).abs() < 1.0, "{select} {tool:?}: {pan:?}");
        assert_eq!(position_of(&h, id), p0, "{select} {tool:?}: the layer stays");
        assert_eq!(h.state().session.history.undo.len(), steps, "{select} {tool:?}: no undo step");
    }
}

/// A left drag whose release the viewer never saw (the panel wasn't drawn on that frame)
/// leaves its move gesture stored. A middle press must not run it.
#[test]
fn middle_drag_does_not_run_a_gesture_left_over_from_a_missed_release() {
    let mut h = harness();
    let id = layer_named(&h, "Box");
    h.state_mut().session.execute("layer.select", json!({"layers": [id.0]})).unwrap();
    h.run_steps(2);
    let c = rect(&h, "viewer.comp").center();
    let p = egui::PointerButton::Primary;
    h.input_mut().events.push(Event::PointerMoved(c));
    h.input_mut().events.push(Event::PointerButton { pos: c, button: p, pressed: true, modifiers: Default::default() });
    h.step();
    for i in 1..=4 {
        h.input_mut().events.push(Event::PointerMoved(c + vec2(10.0 * i as f32, 0.0)));
        h.step();
    }
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "layer.openLayer", json!({"layer": id.0})).unwrap();
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: c + vec2(40.0, 0.0), button: p, pressed: false, modifiers: Default::default() });
    h.run_steps(2);
    h.state_mut().show_panel(effectcraft_ui_egui::dock::PanelKind::Composition);
    h.run_steps(3);
    let c = rect(&h, "viewer.comp").center();
    let p0 = position_of(&h, id);
    drag_with(&mut h, egui::PointerButton::Middle, c, c + vec2(120.0, 60.0));
    assert_eq!(position_of(&h, id), p0, "the stored move didn't run");
}

fn layer_named(h: &Harness<'_, EffectcraftApp>, name: &str) -> LayerId {
    h.state().session.active_comp().unwrap().layers.iter().find(|l| l.name == name).unwrap().id
}

fn position_of(h: &Harness<'_, EffectcraftApp>, id: LayerId) -> [f64; 3] {
    h.state().session.active_comp().unwrap().layer(id).unwrap().props.prop("transform/position").unwrap().value.as_vec3()
}

/// A Spacebar press or release (`repeat`: the keyboard's auto-repeat while it is held).
fn space(h: &mut Harness<'_, EffectcraftApp>, pressed: bool, repeat: bool) {
    h.input_mut().events.push(Event::Key { key: egui::Key::Space, physical_key: None, pressed, repeat, modifiers: Default::default() });
    h.step();
}

/// A Spacebar tap starts and stops the preview when it is released; held, Spacebar is the
/// Hand tool, so a drag pans the viewer and neither starts nor stops the preview. Auto-repeat
/// while it is held toggles nothing more, and a space typed in a text field doesn't preview.
#[test]
fn spacebar_taps_preview_and_held_spacebar_pans_the_viewer() {
    let mut h = harness();
    let playing = |h: &Harness<'_, EffectcraftApp>| h.state().playback.playing;
    let tap = |h: &mut Harness<'_, EffectcraftApp>| {
        space(h, true, false);
        space(h, false, false);
    };
    space(&mut h, true, false);
    assert!(!playing(&h), "the press alone doesn't play");
    space(&mut h, false, false);
    assert!(playing(&h), "the release does");
    tap(&mut h);
    assert!(!playing(&h), "another tap stops");
    // Held with auto-repeat: one toggle, on the release.
    space(&mut h, true, false);
    for _ in 0..5 {
        space(&mut h, true, true);
    }
    assert!(!playing(&h));
    space(&mut h, false, false);
    assert!(playing(&h));
    tap(&mut h);

    // Held and dragged: pans the viewer (the Box under the pointer stays), and plays nothing.
    let box_pos = |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().unwrap().layers[0].props.prop("transform/position").unwrap().value.clone();
    let (pos, before) = (box_pos(&h), h.state().ui.viewer.pan);
    let c = rect(&h, "viewer.comp").center();
    space(&mut h, true, false);
    drag_with(&mut h, egui::PointerButton::Primary, c, c + vec2(80.0, 40.0));
    space(&mut h, false, false);
    let after = h.state().ui.viewer.pan;
    assert!((after[0] - before[0] - 80.0).abs() < 1.0 && (after[1] - before[1] - 40.0).abs() < 1.0, "{before:?} → {after:?}");
    assert_eq!(box_pos(&h), pos);
    assert!(!playing(&h), "a Spacebar drag doesn't start the preview");
    // Nor stop one.
    tap(&mut h);
    let c = rect(&h, "viewer.comp").center();
    space(&mut h, true, false);
    drag_with(&mut h, egui::PointerButton::Primary, c, c - vec2(30.0, 0.0));
    space(&mut h, false, false);
    assert!(playing(&h), "a Spacebar drag doesn't stop the preview");
    tap(&mut h);
    assert!(!playing(&h));

    // In a text field Spacebar types.
    let search = rect(&h, "project.search").center();
    click(&mut h, search);
    tap(&mut h);
    assert!(!playing(&h), "a space typed in the Project search doesn't preview");
}

fn layer_id(h: &Harness<'_, EffectcraftApp>, name: &str) -> u64 {
    h.state().session.active_comp().unwrap().layers.iter().find(|l| l.name == name).unwrap().id.0
}

fn key(h: &mut Harness<'_, EffectcraftApp>, key: egui::Key, modifiers: egui::Modifiers) {
    h.input_mut().events.push(Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers });
    h.input_mut().events.push(Event::Key { key, physical_key: None, pressed: false, repeat: false, modifiers });
    h.run_steps(2);
}

/// Drag through `path` with `modifiers` held (press at the first point, release at the last).
fn drag_path(h: &mut Harness<'_, EffectcraftApp>, path: &[Pos2], modifiers: egui::Modifiers) {
    h.input_mut().events.push(Event::ModifiersChanged(modifiers));
    h.input_mut().events.push(Event::PointerMoved(path[0]));
    h.input_mut().events.push(Event::PointerButton { pos: path[0], button: egui::PointerButton::Primary, pressed: true, modifiers });
    h.step();
    for w in path.windows(2) {
        for i in 1..=6 {
            h.input_mut().events.push(Event::PointerMoved(w[0] + (w[1] - w[0]) * (i as f32 / 6.0)));
            h.step();
        }
    }
    let end = *path.last().unwrap();
    h.input_mut().events.push(Event::PointerButton { pos: end, button: egui::PointerButton::Primary, pressed: false, modifiers });
    h.run_steps(2);
    // The keys come up after the button, as a hand does.
    h.input_mut().events.push(Event::ModifiersChanged(Default::default()));
    h.step();
}

/// Issue #63: a bounding-box handle scales about the anchor point so the grabbed corner follows
/// the pointer, relative to the scale the drag began with: dragging through the anchor and back
/// out recovers (it used to stick at 0), edges scale one axis, Shift keeps the proportions.
#[test]
fn handle_drags_scale_about_the_anchor_and_follow_the_pointer() {
    let mut h = harness();
    let box_id = h.state().session.active_comp().unwrap().layers[0].id;
    let set = |h: &mut Harness<'_, EffectcraftApp>, path: &str, v: serde_json::Value| {
        h.state_mut().session.execute("prop.set", json!({"layer": box_id.0, "path": path, "value": v})).unwrap();
    };
    let scale = |h: &Harness<'_, EffectcraftApp>| {
        let l = h.state().session.active_comp().unwrap().layer(box_id).unwrap().clone();
        l.props.prop("transform/scale").unwrap().value.as_vec3()
    };
    let close = |a: [f64; 3], b: [f64; 2]| (a[0] - b[0]).abs() < 1.0 && (a[1] - b[1]).abs() < 1.0;
    h.state_mut().session.execute("layer.select", json!({"layers": [box_id.0]})).unwrap();
    // The 80×80 box is centred at (320, 180) with its anchor in the middle.
    h.state_mut().session.execute("view.snapping", json!({"value": false})).unwrap();
    h.run_steps(2);
    let undo0 = h.state().session.history.undo.len();
    // Bottom-right corner (360, 220) to (400, 260): twice as far from the anchor.
    let corner = rect(&h, &format!("viewer.handle.{}.2", box_id.0)).center();
    let path = [corner, screen(&h, [400.0, 260.0])];
    drag_path(&mut h, &path, Default::default());
    assert!(close(scale(&h), [200.0, 200.0]), "{:?}", scale(&h));
    assert_eq!(h.state().session.history.undo.len(), undo0 + 1, "one undo step per drag");
    // Through the anchor (scale ≈ 0) and back out to 1.5×: the layer follows, nothing sticks.
    set(&mut h, "transform/scale", json!([100, 100, 100]));
    h.run_steps(2);
    let corner = rect(&h, &format!("viewer.handle.{}.2", box_id.0)).center();
    let path = [corner, screen(&h, [320.0, 180.0]), screen(&h, [300.0, 170.0]), screen(&h, [380.0, 240.0])];
    drag_path(&mut h, &path, Default::default());
    assert!(close(scale(&h), [150.0, 150.0]), "{:?}", scale(&h));
    // Past the anchor the layer flips, as in After Effects.
    set(&mut h, "transform/scale", json!([100, 100, 100]));
    h.run_steps(2);
    let corner = rect(&h, &format!("viewer.handle.{}.2", box_id.0)).center();
    let path = [corner, screen(&h, [280.0, 140.0])];
    drag_path(&mut h, &path, Default::default());
    assert!(close(scale(&h), [-100.0, -100.0]), "{:?}", scale(&h));
    // The right edge (handle 5) scales x only.
    set(&mut h, "transform/scale", json!([100, 100, 100]));
    h.run_steps(2);
    let edge = rect(&h, &format!("viewer.handle.{}.5", box_id.0)).center();
    let path = [edge, screen(&h, [380.0, 200.0])];
    drag_path(&mut h, &path, Default::default());
    assert!(close(scale(&h), [150.0, 100.0]), "{:?}", scale(&h));
    // Shift on a corner keeps the proportions: the pointer's place along the diagonal.
    set(&mut h, "transform/scale", json!([100, 100, 100]));
    h.run_steps(2);
    let corner = rect(&h, &format!("viewer.handle.{}.2", box_id.0)).center();
    let path = [corner, screen(&h, [400.0, 230.0])];
    drag_path(&mut h, &path, egui::Modifiers::SHIFT);
    assert!(close(scale(&h), [162.5, 162.5]), "{:?}", scale(&h));
}

/// With several layers selected, a handle drag scales all of them by the same ratio, each
/// about its own anchor point, in one undo step.
#[test]
fn handle_drags_scale_every_selected_layer() {
    let mut h = harness();
    let layers = h.state().session.active_comp().unwrap().layers.iter().map(|l| l.id).collect::<Vec<_>>();
    let (box_id, plate) = (layers[0], layers[1]);
    let scale = |h: &Harness<'_, EffectcraftApp>, id: LayerId| {
        let l = h.state().session.active_comp().unwrap().layer(id).unwrap().clone();
        l.props.prop("transform/scale").unwrap().value.as_vec3()
    };
    h.state_mut().session.execute("prop.set", json!({"layer": plate.0, "path": "transform/scale", "value": [50, 50, 100]})).unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": [box_id.0, plate.0]})).unwrap();
    h.state_mut().session.execute("view.snapping", json!({"value": false})).unwrap();
    h.run_steps(2);
    let undo0 = h.state().session.history.undo.len();
    // The box's bottom-right corner (360, 220) to (400, 260): twice the box's size.
    let corner = rect(&h, &format!("viewer.handle.{}.2", box_id.0)).center();
    let to = screen(&h, [400.0, 260.0]);
    drag_path(&mut h, &[corner, to], Default::default());
    let (b, p) = (scale(&h, box_id), scale(&h, plate));
    assert!((b[0] - 200.0).abs() < 1.0 && (b[1] - 200.0).abs() < 1.0, "{b:?}");
    assert!((p[0] - 100.0).abs() < 1.0 && (p[1] - 100.0).abs() < 1.0, "the other layer doubles too: {p:?}");
    assert_eq!(h.state().session.history.undo.len(), undo0 + 1, "one undo step");
}

/// With snapping on, a dragged handle snaps to the comp's corners and edges (and other
/// layers'), so a layer scales exactly to the comp; Shift keeps the proportions and still lands
/// on the comp's size.
#[test]
fn handle_drags_snap_to_the_comp_edges() {
    let mut h = harness();
    let box_id = h.state().session.active_comp().unwrap().layers[0].id.0;
    let scale = |h: &Harness<'_, EffectcraftApp>, id: u64| {
        let l = h.state().session.active_comp().unwrap().layer(LayerId(id)).unwrap().clone();
        l.props.prop("transform/scale").unwrap().value.as_vec3()
    };
    let close = |a: [f64; 3], b: [f64; 2]| (a[0] - b[0]).abs() < 0.01 && (a[1] - b[1]).abs() < 0.01;
    let drag_handle = |h: &mut Harness<'_, EffectcraftApp>, id: u64, handle: usize, to: [f32; 2], mods: egui::Modifiers| {
        h.state_mut().session.execute("prop.set", json!({"layer": id, "path": "transform/scale", "value": [100, 100, 100]})).unwrap();
        h.state_mut().session.execute("layer.select", json!({"layers": [id]})).unwrap();
        h.run_steps(2);
        let from = rect(h, &format!("viewer.handle.{id}.{handle}")).center();
        let to = screen(h, to);
        drag_path(h, &[from, to], mods);
        scale(h, id)
    };
    // The 80×80 box at the comp centre: its bottom right corner (360, 220) dropped 3 px inside
    // the comp's (640, 360) lands on it, its right edge 3 px inside the comp's right edge too.
    let s = drag_handle(&mut h, box_id, 2, [637.0, 357.0], Default::default());
    assert!(close(s, [800.0, 450.0]), "{s:?}");
    let s = drag_handle(&mut h, box_id, 5, [637.0, 200.0], Default::default());
    assert!(close(s, [800.0, 100.0]), "{s:?}");
    // Snapping off: where the pointer is.
    h.state_mut().session.execute("view.snapping", json!({"value": false})).unwrap();
    let s = drag_handle(&mut h, box_id, 2, [637.0, 357.0], Default::default());
    assert!(s[0] < 795.0, "{s:?}");
    h.state_mut().session.execute("view.snapping", json!({"value": true})).unwrap();
    // A comp-shaped layer at 110 % Shift-scaled down by its corner to 3 px outside the comp's:
    // the comp's size exactly.
    let wide = h.state_mut().session.execute("layer.newSolid", json!({"name": "Wide", "color": "#20e040", "width": 640, "height": 360})).unwrap()["layer"]
        .as_u64()
        .unwrap();
    h.state_mut().session.execute("prop.set", json!({"layer": wide, "path": "transform/scale", "value": [110, 110, 100]})).unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": [wide]})).unwrap();
    h.run_steps(2);
    let path = [rect(&h, &format!("viewer.handle.{wide}.2")).center(), screen(&h, [643.0, 362.0])];
    drag_path(&mut h, &path, egui::Modifiers::SHIFT);
    let s = scale(&h, wide);
    assert!(close(s, [100.0, 100.0]), "{s:?}");
}

/// Each bounding-box handle shows the resize cursor along the direction it scales, turning with
/// the layer (every handle showed the north-west / south-east cursor).
#[test]
fn handle_cursors_follow_each_handle_and_the_layer_rotation() {
    use egui::CursorIcon::{ResizeHorizontal as H, ResizeNeSw as NeSw, ResizeNwSe as NwSe, ResizeVertical as V};
    let mut h = harness();
    let box_id = h.state().session.active_comp().unwrap().layers[0].id.0;
    let set = |h: &mut Harness<'_, EffectcraftApp>, path: &str, v: serde_json::Value| {
        h.state_mut().session.execute("prop.set", json!({"layer": box_id, "path": path, "value": v})).unwrap();
        h.run_steps(2);
    };
    let cursors = |h: &mut Harness<'_, EffectcraftApp>| {
        (0..8)
            .map(|i| {
                let c = rect(h, &format!("viewer.handle.{box_id}.{i}")).center();
                h.input_mut().events.push(Event::PointerMoved(c));
                h.run_steps(2);
                h.output().platform_output.cursor_icon
            })
            .collect::<Vec<_>>()
    };
    h.state_mut().session.execute("layer.select", json!({"layers": [box_id]})).unwrap();
    // A wide box: its corners still take the diagonal cursors.
    set(&mut h, "transform/scale", json!([300, 100, 100]));
    // Corners clockwise from the top left, then the top, right, bottom and left edges.
    assert_eq!(cursors(&mut h), [NwSe, NeSw, NwSe, NeSw, V, H, V, H]);
    set(&mut h, "transform/rotation", json!(90));
    assert_eq!(cursors(&mut h), [NeSw, NwSe, NeSw, NwSe, H, V, H, V], "turned a quarter");
    set(&mut h, "transform/rotation", json!(45));
    assert_eq!(cursors(&mut h), [V, H, V, H, NeSw, NwSe, NeSw, NwSe], "turned an eighth");
}

/// The arrow keys over the Composition panel nudge the selected layer 1 pixel at the viewer's
/// magnification (half a comp pixel at 200 %), Shift+arrow 10, one undo step each.
#[test]
fn arrow_keys_nudge_the_selected_layer_at_the_viewer_magnification() {
    let mut h = harness();
    let box_id = h.state().session.active_comp().unwrap().layers[0].id;
    h.state_mut().session.execute("prop.set", json!({"layer": box_id.0, "path": "transform/position", "value": [100, 100, 0]})).unwrap();
    h.state_mut().session.execute("view.snapping", json!({"value": false})).unwrap();
    h.run_steps(2);
    let at = screen(&h, [100.0, 100.0]);
    click(&mut h, at);
    assert_eq!(h.state().session.state.selected_layers, vec![box_id]);
    let pos = |h: &Harness<'_, EffectcraftApp>| {
        h.state().session.active_comp().unwrap().layer(box_id).unwrap().props.prop("transform/position").unwrap().value.as_vec3()
    };
    let ppp = h.ctx.pixels_per_point();
    h.state_mut().ui.viewer.zoom = Some(1.0 / ppp);
    h.run_steps(2);
    let undo = h.state().session.history.undo.len();
    // Sideways nudges are Ctrl+arrows (the plain ones step frames).
    key(&mut h, egui::Key::ArrowRight, egui::Modifiers::COMMAND);
    key(&mut h, egui::Key::ArrowDown, egui::Modifiers::SHIFT);
    assert_eq!(pos(&h), [101.0, 110.0, 0.0]);
    assert_eq!(h.state().session.history.undo.len(), undo + 2, "one undo step per press");
    h.state_mut().ui.viewer.zoom = Some(2.0 / ppp);
    h.run_steps(2);
    key(&mut h, egui::Key::ArrowLeft, egui::Modifiers::COMMAND);
    key(&mut h, egui::Key::ArrowUp, egui::Modifiers::NONE);
    assert_eq!(pos(&h), [100.5, 109.5, 0.0], "sub-pixel steps when zoomed in");
}

/// With mask points selected the arrow keys move the points, not the layer: 1 pixel at the
/// viewer's magnification in comp space (half a layer pixel on a layer scaled to 200 %), 10 with
/// Shift, one undo step each.
#[test]
fn arrow_keys_nudge_the_selected_mask_points() {
    let mut h = harness();
    let plate = layer_id(&h, "Plate");
    let corners = [[100.0, 60.0], [500.0, 60.0], [500.0, 300.0], [100.0, 300.0]];
    let s = &mut h.state_mut().session;
    s.execute("layer.select", json!({"layers": [plate]})).unwrap();
    s.execute("prop.set", json!({"layer": plate, "path": "transform/scale", "value": [200, 200, 100]})).unwrap();
    s.execute("mask.new", json!({"layer": plate, "vertices": corners, "closed": true})).unwrap();
    let mask = s.active_comp().unwrap().layer(LayerId(plate)).unwrap().masks().unwrap().groups().next().unwrap().uid;
    s.execute("mask.selectVertices", json!({"vertices": [{"layer": plate, "mask": mask, "index": 1}, {"layer": plate, "mask": mask, "index": 2}]})).unwrap();
    let ppp = h.ctx.pixels_per_point();
    h.state_mut().ui.viewer.zoom = Some(1.0 / ppp);
    h.run_steps(2);
    let pos = |h: &Harness<'_, EffectcraftApp>| {
        h.state().session.active_comp().unwrap().layer(LayerId(plate)).unwrap().props.prop("transform/position").unwrap().value.as_vec3()
    };
    let (pos0, undo) = (pos(&h), h.state().session.history.undo.len());
    // Sideways nudges are Ctrl+Left / Right in the fork (plain Left / Right step frames).
    key(&mut h, egui::Key::ArrowRight, egui::Modifiers::COMMAND);
    key(&mut h, egui::Key::ArrowDown, egui::Modifiers::SHIFT);
    let path = mask_path(&h, "Plate");
    let near = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6;
    assert!(near(path.vertices[1], [500.5, 65.0]) && near(path.vertices[2], [500.5, 305.0]), "{:?}", path.vertices);
    assert_eq!(path.vertices[0], corners[0], "unselected points stay");
    assert_eq!(pos(&h), pos0, "the layer stays");
    assert_eq!(h.state().session.history.undo.len(), undo + 2, "one undo step per press");
}

/// A comp wider than the GPU's texture limit at Full resolution shows its frame (averaged down
/// into a texture the renderer accepts) instead of failing the upload (11000×2200).
#[test]
fn full_resolution_frames_wider_than_the_texture_limit_fit() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Wide", "width": 2400, "height": 400, "duration": 1})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080"})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    // (egui's font atlas needs 1024.)
    h.input_mut().max_texture_side = Some(1024);
    h.state_mut().session.execute("view.res.full", json!({})).unwrap();
    let full = |h: &mut Harness<'_, EffectcraftApp>| h.state_mut().viewer_pixels().is_some_and(|px| px.size == [2400, 400]);
    for _ in 0..400 {
        h.step();
        if full(&mut h) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(full(&mut h), "the full-size frame is shown (and stays readable): {:?}", h.state().viewer_res());
    assert_eq!(h.state().viewer_texture_size(), Some([800, 134]), "2400×400 averaged by 3");
}

/// ⌘/Ctrl-drag in the Layer panel resizes the Roto Brush (as in After Effects) without
/// painting, the next stroke uses the new size, and the tool options show the Diameter.
#[test]
fn roto_brush_ctrl_drag_resizes_the_brush() {
    let mut h = harness();
    let id = h.state().session.active_comp().unwrap().layers.iter().find(|l| l.name == "Box").unwrap().id.0;
    h.state_mut().session.execute("layer.select", json!({"layers": [id]})).unwrap();
    h.state_mut().ui.layer_panel = Some(id);
    h.state_mut().show_panel(effectcraft_ui_egui::dock::PanelKind::Layer);
    h.state_mut().ui.tool = Tool::RotoBrush;
    h.run_steps(3);
    assert!(h.state().auto.find("header.roto.diameter").is_some(), "the Diameter field");
    let canvas = rect(&h, "layerPanel.canvas");
    let zoom = canvas.width() / 80.0;
    let c = canvas.center();
    h.input_mut().events.push(Event::ModifiersChanged(egui::Modifiers::COMMAND));
    drag(&mut h, c, c + vec2(20.0 * zoom, 0.0));
    h.input_mut().events.push(Event::ModifiersChanged(egui::Modifiers::NONE));
    h.run_steps(2);
    let dia = h.state().session.state.roto.diameter;
    assert!((dia - 40.0).abs() <= 1.0, "a 20 px drag makes a 40 px brush: {dia}");
    let strokes = |h: &Harness<'_, EffectcraftApp>| {
        let l = h.state().session.active_comp().unwrap().layer(LayerId(id)).unwrap().clone();
        let roto = effectcraft_engine::effects::roto::ID;
        let g = l
            .effects()
            .and_then(|fx| fx.groups().find(|g| matches!(&g.kind, effectcraft_engine::project::GroupKind::Effect { effect } if effect == roto)).cloned());
        g.map(|g| effectcraft_engine::effects::roto::data(&effectcraft_engine::effects::flatten_params(&g, &mut |p| p.value.clone())).strokes.clone())
            .unwrap_or_default()
    };
    assert!(strokes(&h).is_empty(), "resizing paints nothing");
    drag(&mut h, c - vec2(10.0 * zoom, 0.0), c + vec2(10.0 * zoom, 0.0));
    let s = strokes(&h);
    assert_eq!(s.len(), 1);
    assert!((s[0].radius - dia / 2.0).abs() < 1e-6, "{} vs {dia}", s[0].radius);
}

/// The Pen slot's tools work on a motion path as in After Effects: Add Vertex (and the
/// Pen) add a keyframe where the path is clicked, Convert Vertex switches a keyframe between
/// Linear and Auto Bezier, Delete Vertex removes it; the pointer is the tool's pen.
#[test]
fn vertex_tools_edit_motion_path_keyframes() {
    let (mut h, box_id) = box_with_motion_path([500.0, 100.0], 3.0);
    let keys = |h: &Harness<'_, EffectcraftApp>| {
        h.state().session.active_comp().unwrap().layer(box_id).unwrap().props.prop("transform/position").unwrap().keys.clone()
    };
    h.state_mut().ui.tool = Tool::PenAdd;
    h.run_steps(3);
    let mid = screen(&h, [300.0, 100.0]);
    h.input_mut().events.push(Event::PointerMoved(mid));
    h.step();
    assert_eq!(h.output().platform_output.cursor_icon, egui::CursorIcon::None, "the pen is painted in place of the system pointer");
    click(&mut h, mid);
    let k = keys(&h);
    assert_eq!(k.len(), 3, "Add Vertex adds a keyframe on the path");
    let v = k[1].value.as_vec3();
    assert!((v[0] - 300.0).abs() < 10.0 && (v[1] - 100.0).abs() < 1.0, "{v:?}");
    assert!((k[1].time.seconds() - 1.0).abs() < 0.1, "{:?}", k[1].time);
    // Convert Vertex: the new key's handles go (Linear), then come back (Auto Bezier).
    h.state_mut().ui.tool = Tool::PenConvert;
    let at = screen(&h, [v[0] as f32, v[1] as f32]);
    click(&mut h, at);
    let k = keys(&h);
    assert!(!k[1].spatial_auto && k[1].spatial_in == [0.0; 3] && k[1].spatial_out == [0.0; 3], "Linear");
    click(&mut h, at);
    assert!(keys(&h)[1].spatial_auto, "Auto Bezier");
    // Delete Vertex removes it.
    h.state_mut().ui.tool = Tool::PenDelete;
    click(&mut h, at);
    assert_eq!(keys(&h).len(), 2);
    // The Pen adds one too.
    h.state_mut().ui.tool = Tool::Pen;
    let quarter = screen(&h, [200.0, 100.0]);
    click(&mut h, quarter);
    assert_eq!(keys(&h).len(), 3);
}

/// With Separate Dimensions on, X and Y Position move the layer, while the combined Position keeps
/// the keys it had before separating, so the motion path has to follow X and Y. Each gets a key the
/// other lacks, and X's lies past the combined Position's last key: a square shows on the X/Y route
/// at every key time of either axis only when the path spans and samples both. A frame dot between
/// keys lies on that route too, and Add Vertex there keys both X and Y. A layer separated before it
/// is animated has a path too.
#[test]
fn separated_motion_path_follows_x_and_y_position() {
    use effectcraft_engine::time::Tick;
    // The playhead past the last key keeps the layer itself away from the dot Add Vertex clicks.
    let (mut h, box_id) = box_with_motion_path([500.0, 100.0], 3.0);
    let s = &mut h.state_mut().session;
    s.execute("prop.separateDimensions", json!({"layer": box_id.0, "value": true})).unwrap();
    s.execute("prop.addKey", json!({"layer": box_id.0, "path": "transform/positionY", "time": 1.0, "value": 250})).unwrap();
    s.execute("prop.addKey", json!({"layer": box_id.0, "path": "transform/positionX", "time": 2.5, "value": 450})).unwrap();
    h.run_steps(3);
    let comp = h.state().session.active_comp().unwrap().clone();
    let props = &comp.layer(box_id).unwrap().props;
    let prop = |path: &str| props.prop(path).unwrap_or_else(|| panic!("no {path}")).clone();
    let (x, y, combined) = (prop("transform/positionX"), prop("transform/positionY"), prop("transform/position"));
    let route = |t: Tick| [x.value_at(t).as_f64() as f32, y.value_at(t).as_f64() as f32];
    // Keys land on the nearest frame (2 s is 2.002 s at 29.97 fps): compare at the keys' own times.
    let key_times = [0.0, 1.0, 2.0, 2.5].map(|s| comp.frame_rate.snap_nearest(Tick::from_seconds_f64(s)));
    for (i, t) in key_times.into_iter().enumerate() {
        let at = rect(&h, &format!("viewer.motionPath.{}.{i}", box_id.0)).center();
        assert!(at.distance(screen(&h, route(t))) < 1.0, "key square {i} at {at:?} is off the X/Y route at {}s", t.seconds());
    }
    assert!(h.state().auto.find(&format!("viewer.motionPath.{}.4", box_id.0)).is_none(), "one square per X or Y key time");
    // The viewer puts a frame dot every comp frame from the first key; this one is 15 frames in.
    // The combined Position runs straight along y 100 there, well away from the X/Y route.
    let t = Tick(comp.frame_duration().0 * 15);
    let on_route = route(t);
    let stale = combined.value_at(t).as_vec3();
    assert!((stale[1] - f64::from(on_route[1])).abs() > 50.0, "the routes must differ here: {stale:?} vs {on_route:?}");
    h.state_mut().ui.tool = Tool::PenAdd;
    h.run_steps(2);
    let at = screen(&h, on_route);
    click(&mut h, at);
    let props = &h.state().session.active_comp().unwrap().layer(box_id).unwrap().props;
    for path in ["transform/positionX", "transform/positionY"] {
        let times: Vec<f64> = props.prop(path).unwrap().keys.iter().map(|k| k.time.seconds()).collect();
        assert!(times.iter().any(|s| (s - t.seconds()).abs() < 1e-6), "Add Vertex on the X/Y route keys {path} at {}s: {times:?}", t.seconds());
    }
    assert_eq!(props.prop("transform/position").unwrap().keys.len(), 2, "the unused combined Position gets no key");
    // Separated before it is animated, the Plate's combined Position has no keys at all: whether it
    // has a motion path has to depend on X and Y Position's keys alone.
    let plate = layer_id(&h, "Plate");
    let s = &mut h.state_mut().session;
    s.execute("layer.select", json!({"layers": [plate]})).unwrap();
    s.execute("prop.separateDimensions", json!({"layer": plate, "value": true})).unwrap();
    for (time, value) in [(0.0, 100), (2.0, 500)] {
        s.execute("prop.addKey", json!({"layer": plate, "path": "transform/positionX", "time": time, "value": value})).unwrap();
    }
    h.run_steps(3);
    assert!(h.state().auto.find(&format!("viewer.motionPath.{plate}.1")).is_some(), "X Position's second key has its square");
}

/// At 100 % (and 200 %) on a scaled display the frame's corner sits on a physical pixel, so
/// every comp pixel covers whole screen pixels instead of being blended with its neighbour.
#[test]
fn frame_sits_on_the_physical_pixel_grid() {
    for ppp in [1.0f32, 1.25, 1.5] {
        let mut s = Session::default();
        s.execute("comp.new", json!({"name": "Grid", "width": 301, "height": 201, "duration": 1})).unwrap();
        s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
        let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).with_pixels_per_point(ppp).build_eframe(move |_| EffectcraftApp::new(s));
        h.run_steps(3);
        for (mag, pan) in [(1.0f32, [0.3f32, 0.37]), (2.0, [-0.45, 0.2])] {
            h.state_mut().ui.viewer.zoom = Some(mag / ppp);
            h.state_mut().ui.viewer.pan = pan;
            h.run_steps(2);
            let c = rect(&h, "viewer.comp");
            for v in [c.min.x * ppp, c.min.y * ppp] {
                assert!((v - v.round()).abs() < 1e-3, "ppp {ppp}, {mag}×: corner at {v} physical px");
            }
            assert!((c.width() * ppp - 301.0 * mag).abs() < 1e-2, "ppp {ppp}, {mag}×: {} physical px wide", c.width() * ppp);
        }
    }
}

/// Magnification ▸ Fit up to 100% keeps fitting as the panel changes size (Maximize Panel), like
/// Fit, and never magnifies past 100%.
#[test]
fn fit_up_to_100_follows_the_maximized_panel() {
    use effectcraft_ui_egui::dock::PanelKind;
    let pick = |h: &mut Harness<'_, EffectcraftApp>| {
        let at = rect(h, "viewer.magnification").center();
        click(h, at);
        let at = rect(h, "viewer.magnification.1").center();
        click(h, at);
        assert_eq!(h.state().ui.viewer.zoom, None, "a fit mode, not a fixed magnification");
        assert!(h.state().ui.viewer.fit_up_to_100);
        h.run_steps(2);
    };
    // A comp larger than the panel: it fills the docked panel, then the maximized one.
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| {
        let mut s = Session::default();
        s.execute("comp.new", json!({"name": "Big", "width": 3840, "height": 2160, "duration": 4})).unwrap();
        s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
        EffectcraftApp::new(s)
    });
    h.run_steps(3);
    pick(&mut h);
    let docked = rect(&h, "viewer.comp").width();
    h.state_mut().toggle_maximize(PanelKind::Composition);
    h.run_steps(3);
    let area = rect(&h, "viewer.area");
    let maximized = rect(&h, "viewer.comp");
    assert!(maximized.width() > docked + 100.0, "{docked} -> {}", maximized.width());
    assert!(area.contains_rect(maximized), "{maximized:?} in {area:?}");
    h.state_mut().toggle_maximize(PanelKind::Composition);
    h.run_steps(3);
    assert_eq!(rect(&h, "viewer.comp").width(), docked, "and back when the panel is restored");
    // A comp smaller than the panel stops at 100%.
    let mut h = harness();
    pick(&mut h);
    let ppp = h.ctx.pixels_per_point();
    assert!(rect(&h, "viewer.comp").width() <= 640.0 / ppp + 0.01);
    h.state_mut().toggle_maximize(PanelKind::Composition);
    h.run_steps(3);
    assert!((rect(&h, "viewer.comp").width() - 640.0 / ppp).abs() < 0.01);
}

/// The Rotation tool keeps counting past a full turn, as in After Effects: going round the anchor
/// 1.5 turns clockwise gives 540° (1x +180.0°), going back 2 turns gives −180°, with no jump a
/// revolution back where the pointer crosses the left of the anchor. One drag is one undo step.
#[test]
fn rotate_tool_counts_revolutions_both_ways() {
    let mut h = harness();
    let box_id = h.state().session.active_comp().unwrap().layers[0].id;
    h.state_mut().session.execute("layer.select", json!({"layers": [box_id.0]})).unwrap();
    h.state_mut().ui.tool = Tool::Rotate;
    h.run_steps(2);
    let rotation = |h: &Harness<'_, EffectcraftApp>| {
        h.state().session.active_comp().unwrap().layer(box_id).unwrap().props.prop("transform/rotation").unwrap().value.as_f64()
    };
    let center = screen(&h, [320.0, 180.0]);
    // Inside the 80 px box, so the drag starts on it (not on the Plate behind).
    let r = (screen(&h, [350.0, 180.0]) - center).x;
    let at = |deg: f64| center + vec2((deg.to_radians().cos() as f32) * r, (deg.to_radians().sin() as f32) * r);
    let undo_before = h.state().session.history.undo.len();
    // Press on the box, right of its anchor; then go round in 10° steps.
    let press = center + vec2(r * 0.3, 0.0);
    h.input_mut().events.push(Event::PointerMoved(press));
    h.input_mut().events.push(Event::PointerButton { pos: press, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() });
    h.step();
    let mut seen = vec![];
    let mut walk = |h: &mut Harness<'_, EffectcraftApp>, degs: Vec<f64>| {
        for d in degs {
            h.input_mut().events.push(Event::PointerMoved(at(d)));
            h.step();
            seen.push(rotation(h));
        }
    };
    walk(&mut h, (0..=54).map(|i| i as f64 * 10.0).collect());
    // The gesture applies the previous frame's pointer: hold a frame.
    h.step();
    let cw = rotation(&h);
    assert!((cw - 540.0).abs() < 1.0, "1.5 turns clockwise: {cw}");
    walk(&mut h, (1..=72).map(|i| 540.0 - i as f64 * 10.0).collect());
    let end = at(-180.0);
    h.input_mut().events.push(Event::PointerButton { pos: end, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() });
    h.run_steps(2);
    let ccw = rotation(&h);
    assert!((ccw + 180.0).abs() < 1.0, "back two turns: {ccw}");
    assert!(seen.windows(2).all(|w| (w[1] - w[0]).abs() <= 20.0), "no jump: {seen:?}");
    assert_eq!(h.state().session.history.undo.len(), undo_before + 1, "one drag, one undo step");
}

/// A harness whose Box is a child of Plate (anchor 320,180) with `plate` set on Plate first, at
/// parent-space position (200, 120). Returns the two layers' ids.
fn rotate_child_harness(plate: serde_json::Value) -> (Harness<'static, EffectcraftApp>, u64, u64) {
    let mut h = harness();
    let (parent, child) = (layer_id(&h, "Plate"), layer_id(&h, "Box"));
    let s = &mut h.state_mut().session;
    for (path, value) in plate.as_object().unwrap() {
        s.execute("prop.set", json!({"layer": parent, "path": format!("transform/{path}"), "value": value})).unwrap();
    }
    s.execute("layer.setParent", json!({"layers": [child], "parent": parent, "compensate": false})).unwrap();
    s.execute("prop.set", json!({"layer": child, "path": "transform/position", "value": [200.0, 120.0]})).unwrap();
    s.execute("layer.select", json!({"layers": [child]})).unwrap();
    h.state_mut().ui.tool = Tool::Rotate;
    h.run_steps(2);
    (h, parent, child)
}

/// Goes round comp point `pivot` with the Rotation tool, 10° clockwise a frame for 400°, starting
/// inside the 80 px box to its right. The rotations of `layers` on each frame, from the pointer's
/// first move on.
fn rotate_round(h: &mut Harness<'static, EffectcraftApp>, pivot: [f32; 2], layers: &[u64]) -> Vec<Vec<f64>> {
    let center = screen(h, pivot);
    let r = (screen(h, [pivot[0] + 30.0, pivot[1]]) - center).x;
    let at = |deg: f64| center + vec2((deg.to_radians().cos() as f32) * r, (deg.to_radians().sin() as f32) * r);
    let press = center + vec2(r * 0.3, 0.0);
    h.input_mut().events.push(Event::PointerMoved(press));
    h.input_mut().events.push(Event::PointerButton { pos: press, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() });
    h.step();
    let mut seen = vec![];
    for i in 0..=40 {
        h.input_mut().events.push(Event::PointerMoved(at(i as f64 * 10.0)));
        h.step();
        let comp = h.state().session.active_comp().unwrap();
        seen.push(layers.iter().map(|l| comp.layer(LayerId(*l)).unwrap().props.prop("transform/rotation").unwrap().value.as_f64()).collect());
    }
    let end = at(400.0);
    h.input_mut().events.push(Event::PointerButton { pos: end, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() });
    h.run_steps(2);
    seen
}

/// Layer `i` of `rotate_round` turned by `step`° on every frame once the drag was under way.
fn assert_turns_by(seen: &[Vec<f64>], i: usize, step: f64) {
    let v: Vec<f64> = seen.iter().map(|f| f[i]).collect();
    let live: Vec<f64> = v.iter().copied().skip_while(|x| *x == v[0]).collect();
    assert!(live.len() > 30, "layer {i} hardly turned: {v:?}");
    assert!(live.windows(2).all(|w| (w[1] - w[0] - step).abs() < 0.5), "layer {i} should turn {step}° a frame: {v:?}");
}

/// A child of a moved parent turns about its anchor where it shows, not about its raw
/// Position read as comp pixels.
#[test]
fn rotate_tool_turns_a_child_of_a_moved_parent_smoothly() {
    let (mut h, _, child) = rotate_child_harness(json!({"position": [420.0, 240.0]}));
    assert_turns_by(&rotate_round(&mut h, [300.0, 180.0], &[child]), 0, 10.0);
}

/// Under a mirrored parent the value runs opposite to the pointer, so the layer on screen
/// still follows it.
#[test]
fn rotate_tool_follows_the_pointer_under_a_flipped_parent() {
    let (mut h, _, child) = rotate_child_harness(json!({"scale": [-100.0, 100.0]}));
    assert_turns_by(&rotate_round(&mut h, [440.0, 120.0], &[child]), 0, -10.0);
}

/// A parent's rotation offsets the angle but not the turn.
#[test]
fn rotate_tool_turns_a_child_of_a_rotated_parent_smoothly() {
    let (mut h, _, child) = rotate_child_harness(json!({"rotation": 90.0}));
    assert_turns_by(&rotate_round(&mut h, [380.0, 60.0], &[child]), 0, 10.0);
}

/// A parent's pixel aspect isn't inherited by its child, so it doesn't move the pivot either.
#[test]
fn rotate_tool_ignores_a_parents_pixel_aspect() {
    let mut h = harness();
    let child = layer_id(&h, "Box");
    let s = &mut h.state_mut().session;
    let parent = s.execute("layer.newSolid", json!({"name": "Wide", "color": "#000000", "width": 100, "height": 100, "pixelAspect": 2.0})).unwrap()["layer"]
        .as_u64()
        .unwrap();
    s.execute("layer.setSwitch", json!({"layers": [parent], "switch": "video", "value": false})).unwrap();
    s.execute("prop.set", json!({"layer": parent, "path": "transform/position", "value": [500.0, 300.0]})).unwrap();
    s.execute("layer.setParent", json!({"layers": [child], "parent": parent, "compensate": false})).unwrap();
    s.execute("prop.set", json!({"layer": child, "path": "transform/position", "value": [100.0, 60.0]})).unwrap();
    s.execute("layer.select", json!({"layers": [child]})).unwrap();
    h.state_mut().ui.tool = Tool::Rotate;
    h.run_steps(2);
    assert_turns_by(&rotate_round(&mut h, [550.0, 310.0], &[child]), 0, 10.0);
}

/// Every selected layer turns the same way on screen, whichever way its own parent is
/// flipped: the value of a layer whose parent is mirrored relative to the grabbed one's runs opposite.
#[test]
fn rotate_tool_turns_a_mixed_selection_the_same_way_on_screen() {
    let (mut h, plate, child) = rotate_child_harness(json!({"scale": [-100.0, 100.0]}));
    let s = &mut h.state_mut().session;
    let new = |s: &mut Session, name: &str| {
        s.execute("layer.newSolid", json!({"name": name, "color": "#00ff00", "width": 20, "height": 20})).unwrap()["layer"].as_u64().unwrap()
    };
    let (free, sibling) = (new(s, "Free"), new(s, "Sibling"));
    s.execute("layer.setParent", json!({"layers": [sibling], "parent": plate, "compensate": false})).unwrap();
    s.execute("prop.set", json!({"layer": free, "path": "transform/rotation", "value": 15.0})).unwrap();
    s.execute("layer.select", json!({"layers": [child, free, sibling]})).unwrap();
    h.run_steps(2);
    let seen = rotate_round(&mut h, [440.0, 120.0], &[child, free, sibling]);
    assert_turns_by(&seen, 0, -10.0);
    assert_turns_by(&seen, 1, 10.0);
    assert_turns_by(&seen, 2, -10.0);
}

/// A 3D child turns about its anchor as the camera shows it, and with its value running
/// opposite under a flipped parent.
#[test]
fn rotate_tool_turns_a_3d_child_about_its_anchor_through_the_camera() {
    let (mut h, _, child) = rotate_child_harness(json!({"scale": [-100.0, 100.0]}));
    let s = &mut h.state_mut().session;
    s.execute("layer.setSwitch", json!({"layers": [child], "switch": "threeD", "value": true})).unwrap();
    let cam = s.execute("layer.newCamera", json!({"name": "Cam", "type": "oneNode"})).unwrap()["layer"].as_u64().unwrap();
    let at = s.active_comp().unwrap().layer(LayerId(cam)).unwrap().props.prop("transform/position").unwrap().value.as_vec3();
    // One comp-plane unit to the right moves everything in the comp plane one pixel to the left.
    s.execute("prop.set", json!({"layer": cam, "path": "transform/position", "value": [at[0] + 100.0, at[1], at[2]]})).unwrap();
    s.execute("layer.select", json!({"layers": [child]})).unwrap();
    h.run_steps(2);
    assert_turns_by(&rotate_round(&mut h, [340.0, 120.0], &[child]), 0, -10.0);
}

/// Mask vertices multi-select with the Selection tool: Shift-click adds a vertex to the
/// selection and Shift-clicking it again removes it; a plain click collapses to one.
#[test]
fn mask_shift_click_toggles_vertices() {
    use egui::Modifiers;
    let mut h = harness();
    let plate = layer_id(&h, "Plate");
    h.state_mut().session.execute("layer.select", json!({"layers": [plate]})).unwrap();
    h.state_mut()
        .session
        .execute("mask.new", json!({"layer": plate, "vertices": [[100.0, 60.0], [500.0, 60.0], [500.0, 300.0], [100.0, 300.0]], "closed": true}))
        .unwrap();
    h.state_mut().ui.tool = Tool::Selection;
    h.run_steps(2);
    let (p0, p1) = (screen(&h, [100.0, 60.0]), screen(&h, [500.0, 60.0]));
    let shift_click = |h: &mut Harness<'_, EffectcraftApp>, p: Pos2| {
        h.input_mut().events.push(Event::ModifiersChanged(Modifiers::SHIFT));
        h.step();
        h.input_mut().events.push(Event::PointerMoved(p));
        h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::SHIFT });
        h.step();
        h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::SHIFT });
        h.step();
        h.input_mut().events.push(Event::ModifiersChanged(Modifiers::NONE));
        h.run_steps(2);
    };
    click(&mut h, p0);
    assert_eq!(h.state().session.state.selected_vertices.len(), 1, "plain click selects one vertex");
    shift_click(&mut h, p1);
    assert_eq!(h.state().session.state.selected_vertices.len(), 2, "shift-click adds a second vertex");
    shift_click(&mut h, p1);
    assert_eq!(h.state().session.state.selected_vertices.len(), 1, "shift-click again removes it");
}

/// Dragging a marquee from empty viewer area selects the mask vertices inside it, additive
/// with Shift, without moving the layer.
#[test]
fn mask_marquee_selects_vertices() {
    let mut h = harness();
    let plate = layer_id(&h, "Plate");
    let bx = layer_id(&h, "Box");
    // A full-frame layer behind leaves no empty area to start a marquee from: remove it.
    h.state_mut().session.execute("layer.select", json!({"layers": [plate]})).unwrap();
    h.state_mut().session.execute("edit.clear", json!({"layers": [plate]})).unwrap();
    assert_eq!(h.state().session.active_comp().unwrap().layers.len(), 1);
    h.state_mut().session.execute("layer.select", json!({"layers": [bx]})).unwrap();
    h.state_mut()
        .session
        .execute("mask.new", json!({"layer": bx, "vertices": [[10.0, 10.0], [70.0, 10.0], [70.0, 70.0], [10.0, 70.0]], "closed": true}))
        .unwrap();
    h.state_mut().ui.tool = Tool::Selection;
    h.state_mut().session.execute("mask.selectVertices", json!({"vertices": []})).unwrap();
    h.run_steps(2);
    // Mask vertices are layer-local; map vertex 0 to comp space (no rotation, uniform scale).
    let (pp, aa) = {
        let l = h.state().session.active_comp().unwrap().layer(LayerId(bx)).unwrap().clone();
        (l.props.prop("transform/position").unwrap().value.as_vec3(), l.props.prop("transform/anchor").unwrap().value.as_vec3())
    };
    let v0 = [10.0 - aa[0] + pp[0], 10.0 - aa[1] + pp[1]];
    let pos = |h: &Harness<'_, EffectcraftApp>| {
        h.state().session.active_comp().unwrap().layer(LayerId(bx)).unwrap().props.prop("transform/position").unwrap().value.as_vec3()
    };
    let before = pos(&h);
    // Drag a box around the top-left vertex only, starting/ending on empty area.
    let (from, to) = (screen(&h, [(v0[0] - 90.0) as f32, (v0[1] - 50.0) as f32]), screen(&h, [(v0[0] + 10.0) as f32, (v0[1] + 10.0) as f32]));
    drag(&mut h, from, to);
    let sel = &h.state().session.state.selected_vertices;
    assert_eq!(sel.len(), 1, "marquee selects the enclosed vertex: {sel:?}");
    assert_eq!(sel[0].index, 0);
    assert_eq!(pos(&h), before, "the layer does not move under a vertex marquee");
    // Shift-marquee adds the vertices it encloses.
    let v1 = [70.0 - aa[0] + pp[0], 10.0 - aa[1] + pp[1]];
    let (from, to) = (screen(&h, [(v1[0] - 10.0) as f32, (v1[1] - 50.0) as f32]), screen(&h, [(v1[0] + 60.0) as f32, (v1[1] + 50.0) as f32]));
    h.input_mut().events.push(Event::ModifiersChanged(egui::Modifiers::SHIFT));
    h.step();
    h.input_mut().events.push(Event::PointerMoved(from));
    h.input_mut().events.push(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: egui::Modifiers::SHIFT });
    h.step();
    for i in 1..=8 {
        h.input_mut().events.push(Event::PointerMoved(from + (to - from) * (i as f32 / 8.0)));
        h.step();
    }
    h.input_mut().events.push(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: egui::Modifiers::SHIFT });
    h.step();
    h.input_mut().events.push(Event::ModifiersChanged(egui::Modifiers::NONE));
    h.run_steps(2);
    let sel = &h.state().session.state.selected_vertices;
    assert_eq!(sel.len(), 2, "shift-marquee adds: {sel:?}");
}

/// A null's video switch off hides it in the Composition viewer, as in After Effects: its box
/// and handles go even while it is selected and a click on its box doesn't pick it; the eye back
/// on brings them back.
#[test]
fn null_eye_hides_it_in_the_viewer() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Nulls", "width": 640, "height": 360, "duration": 4})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let n = s.execute("layer.newNull", json!({})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [n]})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(move |_| EffectcraftApp::new(s));
    h.run_steps(3);
    let handle = format!("viewer.handle.{n}.0");
    assert!(h.state().auto.find(&handle).is_some(), "a shown null has handles");
    // Its video off (`layer.setSwitch` video, which the layer timeline's eye and later a Switches
    // menu row ran; a clip's menu row is Clip ▸ Hide Clip Video now).
    let eye = |h: &mut Harness<'_, EffectcraftApp>, on: bool| {
        h.state_mut().session.execute("layer.setSwitch", json!({"layers": [n], "switch": "video", "value": on})).unwrap();
        h.run_steps(2);
    };
    eye(&mut h, false);
    assert!(!h.state().session.active_comp().unwrap().layer(LayerId(n)).unwrap().switches.video);
    h.run_steps(2);
    assert!(h.state().auto.find(&handle).is_none(), "a hidden null has no handles");
    // A click on its box doesn't pick it.
    h.state_mut().session.execute("edit.deselectAll", json!({})).unwrap();
    h.run_steps(40); // A new click, not a double-click.
    let centre = screen(&h, [320.0, 180.0]);
    click(&mut h, centre);
    assert!(h.state().session.state.selected_layers.is_empty());
    // The eye back on: selectable again, with its handles.
    h.run_steps(40);
    eye(&mut h, true);
    assert!(h.state().session.active_comp().unwrap().layer(LayerId(n)).unwrap().switches.video);
    h.run_steps(40);
    click(&mut h, centre);
    assert_eq!(h.state().session.state.selected_layers, vec![LayerId(n)]);
    h.run_steps(2);
    assert!(h.state().auto.find(&handle).is_some(), "handles back with the eye on");
}

/// A null stays visible after deselection, without selection handles.
#[test]
fn unselected_null_keeps_its_outline() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Nulls", "width": 640, "height": 360, "duration": 4})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let n = s.execute("layer.newNull", json!({})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [n]})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(move |_| EffectcraftApp::new(s));
    h.run_steps(3);
    // Use the selected box's actual geometry, so transformed nulls use the same outline.
    let corners: Vec<Pos2> = (0..4).map(|i| rect(&h, &format!("viewer.handle.{n}.{i}")).center()).collect();
    fn count(shape: &egui::Shape, corners: &[Pos2]) -> usize {
        match shape {
            egui::Shape::Path(p) => usize::from(p.closed && p.points == corners),
            egui::Shape::Vec(v) => v.iter().map(|s| count(s, corners)).sum(),
            _ => 0,
        }
    }
    let outlines = |h: &Harness<'_, EffectcraftApp>| h.output().shapes.iter().map(|s| count(&s.shape, &corners)).sum::<usize>();
    assert_eq!(outlines(&h), 1, "one selected outline");
    h.state_mut().session.execute("edit.deselectAll", json!({})).unwrap();
    h.run_steps(3);
    assert_eq!(outlines(&h), 1, "deselection keeps the null visible");
    assert!(h.state().auto.find(&format!("viewer.handle.{n}.0")).is_none());
    assert!(h.state().auto.find(&format!("viewer.anchor.{n}")).is_none());
    h.state_mut().ui.viewer.show_layer_controls = false;
    h.run_steps(2);
    assert_eq!(outlines(&h), 0, "Show Layer Controls hides the outline");
    h.state_mut().ui.viewer.show_layer_controls = true;
    h.state_mut().session.execute("layer.setSwitch", json!({"layers": [n], "switch": "video", "value": false})).unwrap();
    h.run_steps(2);
    assert_eq!(outlines(&h), 0, "the Video switch hides an unselected null too");
    h.state_mut().session.execute("layer.setSwitch", json!({"layers": [n], "switch": "video", "value": true})).unwrap();
    h.run_steps(2);
    assert_eq!(outlines(&h), 1, "the Video switch restores the outline");
    // Solo scope matches picking: a soloed AV layer hides unsoloed nulls, even outside its range.
    let solid = h.state_mut().session.execute("layer.newSolid", json!({"name": "Solo", "color": "#406080", "width": 40, "height": 40})).unwrap()["layer"]
        .as_u64()
        .unwrap();
    h.state_mut().session.execute("layer.setSwitch", json!({"layers": [solid], "switch": "solo", "value": true})).unwrap();
    h.state_mut().session.execute("edit.deselectAll", json!({})).unwrap();
    h.run_steps(3);
    assert_eq!(outlines(&h), 0, "an unsoloed null follows solo scope");
    let cid = h.state().session.active_comp_id().unwrap();
    std::sync::Arc::make_mut(&mut h.state_mut().session.project).comp_mut(cid).unwrap().layer_mut(LayerId(solid)).unwrap().out_point =
        effectcraft_engine::time::Tick::ZERO;
    h.run_steps(2);
    assert_eq!(outlines(&h), 0, "an inactive soloed layer still sets solo scope");
    h.state_mut().session.execute("layer.setSwitch", json!({"layers": [n], "switch": "solo", "value": true})).unwrap();
    h.run_steps(2);
    assert_eq!(outlines(&h), 1, "a soloed null keeps its outline");
}

/// Zooming the viewer all the way in and out (wheel notches, pinches, the View menu's
/// Zoom In / Out, Fit, 100 %) on a large comp with text never crashes, and the zoom stays in range.
#[test]
fn zooming_the_viewer_to_its_limits_never_crashes() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Big", "width": 3840, "height": 2160, "duration": 4})).unwrap();
    s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080"})).unwrap();
    s.execute("layer.newText", json!({"text": "Zoom", "size": 200})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(3);
    let p = rect(&h, "viewer.area").center();
    h.input_mut().events.push(Event::PointerMoved(p));
    h.step();
    let wheel = |dy: f32| Event::MouseWheel {
        unit: egui::MouseWheelUnit::Line,
        delta: vec2(0.0, dy),
        modifiers: egui::Modifiers::NONE,
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Wheel,
    };
    let in_range = |h: &Harness<'_, EffectcraftApp>| h.state().ui.viewer.zoom.is_none_or(|z| z.is_finite() && (0.009..=32.1).contains(&z));
    for dy in [5.0, -5.0] {
        for _ in 0..40 {
            h.input_mut().events.push(wheel(dy));
            h.step();
            assert!(in_range(&h), "{:?}", h.state().ui.viewer.zoom);
        }
    }
    for z in [8.0, 0.05, f32::INFINITY, f32::NAN, 0.0] {
        h.input_mut().events.push(Event::Zoom(z));
        h.step();
        assert!(in_range(&h), "pinch {z}: {:?}", h.state().ui.viewer.zoom);
    }
    let ctx = h.ctx.clone();
    for (id, n) in [("view.zoomIn", 30), ("view.zoomOut", 60), ("view.fit", 1), ("view.actualSize", 1)] {
        for _ in 0..n {
            let _ = effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, id, json!({}));
            h.step();
            assert!(in_range(&h), "{id}: {:?}", h.state().ui.viewer.zoom);
        }
    }
    h.run_steps(3);
}

/// Ctrl+= / Ctrl+- zoom the focused viewer in and out, as Zoom In / Zoom Out do.
#[test]
fn ctrl_plus_and_minus_zoom_the_viewer() {
    let mut h = harness();
    h.state_mut().show_panel(effectcraft_ui_egui::dock::PanelKind::Composition);
    h.run_steps(3);
    let zoom = |h: &Harness<'_, EffectcraftApp>| h.state().ui.viewer.zoom.unwrap_or(0.0);
    let z0 = zoom(&h);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Equals);
    h.run_steps(2);
    let z1 = zoom(&h);
    assert!(z1 > z0, "Ctrl+= zooms in: {z0} -> {z1}");
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Minus);
    h.run_steps(2);
    assert!(zoom(&h) < z1, "Ctrl+- zooms out: {z1} -> {}", zoom(&h));
    assert_eq!(h.state().ui.focused, effectcraft_ui_egui::dock::PanelKind::Composition);
}

/// The bar under the picture has Play; an unknown `ui.playback` action is refused (it played).
#[test]
fn the_viewer_has_a_play_button_and_unknown_playback_actions_are_refused() {
    let mut h = harness();
    let p = rect(&h, "viewer.play").center();
    click(&mut h, p);
    assert!(h.state().playback.playing, "Play starts playback");
    let p = rect(&h, "viewer.play").center();
    click(&mut h, p);
    assert!(!h.state().playback.playing, "and stops it");
    let ctx = h.ctx.clone();
    let (req, _reply) = effectcraft_ui_egui::control::ControlRequest::new("ui.playback", json!({"action": "pause"}));
    let _ = effectcraft_ui_egui::control::handle(h.state_mut(), &ctx, &req, 0.0);
    assert!(!h.state().playback.playing, "an unknown action changes nothing");
}
