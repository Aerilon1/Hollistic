//! The viewer's layer context menu, now in
//! `panels/layer_menu.rs` (no longer part of the layer timeline). Right-clicking a layer in the
//! viewer of a plain composition shows its rows; Transform ▸ Flip Horizontal and Group into One Clip…
//! run from it. In a sequence's Edit view the viewer shows the clip menu instead.

use effectcraft_engine::Session;
use effectcraft_engine::project::{LayerId, LayerSource};
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, PointerButton, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT as _, Queryable as _};
use serde_json::json;

/// A 640×360 plain composition (not a sequence) with two 200×200 solids, "Left" at (160, 180) and
/// "Right" at (480, 180); or the same as a sequence (`sequence`).
fn harness(sequence: bool) -> (Harness<'static, EffectcraftApp>, LayerId, LayerId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Menu", "width": 640, "height": 360, "duration": 4})).unwrap();
    if !sequence {
        s.execute("sequence.convert", json!({"on": false})).unwrap();
    }
    let mut solid = |name: &str, x: f64| {
        let id = s.execute("layer.newSolid", json!({"name": name, "color": "#406080", "width": 200, "height": 200})).unwrap()["layer"].as_u64().unwrap();
        s.execute("prop.set", json!({"layer": id, "path": "transform/position", "value": [x, 180.0]})).unwrap();
        LayerId(id)
    };
    let left = solid("Left", 160.0);
    let right = solid("Right", 480.0);
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1200.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    (h, left, right)
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("missing {id}"));
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn click(h: &mut Harness<'_, EffectcraftApp>, p: Pos2, button: PointerButton) {
    for pressed in [true, false] {
        h.event(Event::PointerMoved(p));
        h.event(Event::PointerButton { pos: p, button, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

/// The screen point of comp point (`x`, `y`) in the viewer.
fn in_viewer(h: &Harness<'_, EffectcraftApp>, x: f32, y: f32) -> Pos2 {
    let comp = rect(h, "viewer.comp");
    let k = comp.width() / 640.0;
    comp.min + vec2(x, y) * k
}

/// A row of the open menu (or a dialog) by its text.
fn row<'a>(h: &'a Harness<'_, EffectcraftApp>, label: &'a str) -> Option<egui_kittest::Node<'a>> {
    h.query_all_by_label(label).rfind(in_popup)
}

fn in_popup(n: &egui_kittest::Node<'_>) -> bool {
    use egui::accesskit::Role;
    let mut up = n.accesskit_node().parent();
    for _ in 0..64 {
        let Some(p) = up else { return false };
        if matches!(p.role(), Role::Menu | Role::MenuListPopup | Role::Dialog) {
            return true;
        }
        up = p.parent();
    }
    false
}

fn pick(h: &mut Harness<'_, EffectcraftApp>, labels: &[&str]) {
    for l in labels {
        row(h, l).unwrap_or_else(|| panic!("no menu row {l}")).click();
        h.run_steps(3);
    }
}

fn layer(h: &Harness<'_, EffectcraftApp>, id: LayerId) -> effectcraft_engine::project::Layer {
    h.state().session.active_comp().unwrap().layer(id).unwrap().clone()
}

/// The rows of the viewer's layer menu (step 10 removed Layer Styles).
const ROWS: [&str; 14] = [
    "New",
    "Clip Settings…",
    "Masks",
    "Transform",
    "Time",
    "Markers",
    "Guide Clip",
    "Blending Mode",
    "Effects",
    "Arrange",
    "Group into One Clip…",
    "Duplicate",
    "Split Clip",
    "Delete",
];

#[test]
fn right_clicking_a_layer_in_the_viewer_shows_the_layer_menu_and_runs_its_rows() {
    let (mut h, left, right) = harness(false);
    let main = h.state().session.active_comp_id().unwrap();
    let at = in_viewer(&h, 480.0, 180.0);
    click(&mut h, at, PointerButton::Secondary);
    assert_eq!(h.state().session.state.selected_layers, vec![right], "the right-click picks the layer under the pointer");
    for r in ROWS {
        assert!(row(&h, r).is_some(), "{r} is in the viewer's layer menu");
    }
    assert!(h.state().auto.find("viewer.layerMenu.switch.guide").is_some(), "its rows keep the viewer's automation ids");
    // Transform ▸ Flip Horizontal: one undo step, on Right only.
    let undo = h.state().session.history.undo.len();
    pick(&mut h, &["Transform", "Flip Horizontal"]);
    let sx = |h: &Harness<'_, EffectcraftApp>, id| layer(h, id).props.prop("transform/scale").unwrap().value.as_vec2()[0];
    assert!(sx(&h, right) < 0.0, "Right is flipped");
    assert!(sx(&h, left) > 0.0, "Left is not");
    assert_eq!(h.state().session.history.undo.len(), undo + 1);
    // Group into One Clip… opens its dialog; OK puts Right into a new composition.
    let at = in_viewer(&h, 480.0, 180.0);
    click(&mut h, at, PointerButton::Secondary);
    pick(&mut h, &["Group into One Clip…"]);
    let ok = rect(&h, "dialog.precompose.ok");
    click(&mut h, ok.center(), PointerButton::Primary);
    let c = h.state().session.project.comp(main).unwrap();
    assert_eq!(c.layers.len(), 2, "still two layers");
    assert!(
        c.layers.iter().any(|l| matches!(l.source, LayerSource::Comp { .. })),
        "one is the new precomp: {:?}",
        c.layers.iter().map(|l| &l.name).collect::<Vec<_>>()
    );
    assert!(c.layer(left).is_some(), "Left stays as it was");
}

/// In a sequence's Edit view the viewer's right-click shows the clip menu (Group into One Clip..., Open
/// in Layer Panel), not the layer menu.
#[test]
fn in_a_sequence_the_viewer_shows_the_clip_menu() {
    let (mut h, _, right) = harness(true);
    assert!(effectcraft_ui_egui::panels::edit_timeline::edit_view(h.state()));
    let at = in_viewer(&h, 480.0, 180.0);
    click(&mut h, at, PointerButton::Secondary);
    assert_eq!(h.state().session.state.selected_layers, vec![right]);
    let has = |h: &Harness<'_, EffectcraftApp>, prefix: &str| h.query_all_by(|n| n.label().is_some_and(|l| l.starts_with(prefix))).any(|n| in_popup(&n));
    assert!(has(&h, "Group into One Clip...") && has(&h, "Open in Clip Viewer"), "the clip menu's rows");
    assert!(!has(&h, "Layer Styles") && !has(&h, "Guide Clip"), "not the layer menu");
}
