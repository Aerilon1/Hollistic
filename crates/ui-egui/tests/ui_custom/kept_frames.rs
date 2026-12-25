//! Drawings only — Layer ▸ Frame Blending ▸ Fill Gaps Between Drawings and Layer ▸ Time ▸
//! New Composition from Kept Frames are in the menu bar and run from it, and the Project panel's
//! right-click on footage offers New Composition from Kept Frames.

use effectcraft_engine::Session;
use effectcraft_engine::color::Label;
use effectcraft_engine::project::{DedupMap, Footage, FootageKind, ItemId, ItemKind, LayerSource, build};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, Pos2, pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

/// A comp holding 1 s of 24 fps footage on twos whose dead frames were removed (a timed map).
fn session() -> (Session, ItemId, ItemId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 64, "height": 36, "frameRate": 24, "duration": 1})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let (lid, item) = s
        .edit("clip", None, |p, _| {
            let f = Footage {
                path: "twos.mov".into(),
                kind: FootageKind::Video,
                width: 64,
                height: 36,
                frame_rate: FrameRate::FPS_24,
                duration: Tick::from_seconds_f64(1.0),
                has_video: true,
                dedup: Some(DedupMap {
                    kept: (0..12).map(|i| i * 2).collect(),
                    total: 24,
                    method: "cadence".into(),
                    sensitivity: 2.0,
                    timed: true,
                    packed_from: None,
                }),
                ..Default::default()
            };
            let item = p.add_item("twos.mov", Label::Aqua, None, ItemKind::Footage(f));
            let comp = p.comp(cid).unwrap().clone();
            let l = build::layer(p, &comp, "twos", LayerSource::Footage { item }, (64, 36), Some(Tick::from_seconds_f64(1.0)));
            let id = l.id;
            p.comp_mut(cid).unwrap().layers.insert(0, l);
            Ok((id, item))
        })
        .unwrap();
    s.execute("layer.select", json!({"layers": [lid.0]})).unwrap();
    (s, cid, item)
}

fn comps(h: &Harness<'_, EffectcraftApp>) -> usize {
    h.state().session.project.comps().count()
}

#[test]
fn fill_gaps_and_kept_frames_comp_run_from_the_menu_bar() {
    let entries = effectcraft_engine::menus::entries();
    let at = |command: &str, mode: Option<&str>| {
        entries.iter().find(|(_, e)| e.command == command && mode.is_none_or(|m| e.params["mode"] == m)).map(|(path, _)| path.join(" > "))
    };
    let mode = "pixelMotion";
    assert_eq!(at("layer.fillGaps", Some(mode)).as_deref(), Some("AI > Smooth Motion"), "{mode}");
    assert_eq!(at("footage.keptFramesComp", None).as_deref(), Some("Clip > Speed"));
    let (s, _, _) = session();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    h.run_steps(2);
    let ctx = h.ctx.clone();
    let n = comps(&h);
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "footage.keptFramesComp", json!({"from": "layer"})).unwrap();
    h.run_steps(2);
    assert_eq!(comps(&h), n + 1, "{}", h.state().ui.status);
    let new = h.state().session.active_comp().unwrap();
    assert_eq!(new.frame_rate, FrameRate::new(12, 1));
}

/// (Review: the copy is of the item right-clicked, also when it is the second of several selected
/// items.)
#[test]
fn project_panel_footage_menu_makes_a_kept_frames_comp() {
    let (mut s, _, item) = session();
    let other = s
        .edit("other", None, |p, _| {
            let Some(ItemKind::Footage(f)) = p.item(item).map(|i| i.kind.clone()) else { panic!("not footage") };
            Ok(p.add_item("other.mov", Label::Aqua, None, ItemKind::Footage(Footage { path: "other.mov".into(), ..f })))
        })
        .unwrap();
    s.state.project_selection = vec![other, item];
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    h.run_steps(2);
    let row = h.state().auto.find(&format!("project.item.{}.name", item.0)).unwrap_or_else(|| panic!("no row")).rect;
    let at = pos2(row[0] + row[2] / 2.0, row[1] + row[3] / 2.0);
    h.input_mut().events.push(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(2);
    assert_eq!(h.state().session.state.project_selection, vec![other, item]);
    let entry = h.query_by_label_contains("New Timeline from Kept Frames").expect("in the footage's menu").rect();
    let n = comps(&h);
    click(&mut h, entry.center());
    assert_eq!(comps(&h), n + 1, "{}", h.state().ui.status);
    let new = h.state().session.active_comp().unwrap();
    assert!(!new.enable_frame_blending && !new.layers[0].switches.audio);
    let copy = new.layers[0].source.item().unwrap();
    let Some(ItemKind::Footage(f)) = h.state().session.project.item(copy).map(|i| &i.kind) else { panic!("not footage") };
    assert_eq!(f.path, "twos.mov");
}

fn click(h: &mut Harness<'_, EffectcraftApp>, p: Pos2) {
    h.input_mut().events.push(Event::PointerMoved(p));
    h.step();
    for pressed in [true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(2);
}
