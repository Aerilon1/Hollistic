//! Hollistic: the clip menu's one-click actions (`commands/clip_actions.rs`): Remove Background,
//! Remove Object and Smooth Motion.

use std::sync::Arc;

use effectcraft_color::BlendMode;
use effectcraft_project::{Footage, FootageKind, FrameBlend, GroupKind, Layer, LayerId, MaskMode};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::{Event, Session};

/// `*.mp4`: 10 s of picture and sound at 30 fps (no pixels: these tests don't render it).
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

fn session() -> Session {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 60})).unwrap();
    s
}

fn id_of(v: &Value) -> LayerId {
    LayerId(v["layer"].as_u64().unwrap())
}

/// A full-frame solid clip of `color` on V1 over [0, 4) s, selected.
fn solid(s: &mut Session, color: &str) -> LayerId {
    let id = id_of(&s.execute("clip.addLayer", json!({"kind": "solid", "color": color, "lane": 0, "time": 0.0, "duration": 4.0})).unwrap());
    s.execute("layer.select", json!({"layers": [id.0]})).unwrap();
    id
}

/// A footage clip on V1 at 0 s (picture and sound), selected.
fn footage(s: &mut Session) -> LayerId {
    let item = s.execute("file.import", json!({"paths": ["/m/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let id = id_of(&s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0.0})).unwrap());
    s.execute("layer.select", json!({"layers": [id.0]})).unwrap();
    id
}

fn layer(s: &Session, id: LayerId) -> Layer {
    s.active_comp().unwrap().layer(id).unwrap().clone()
}

fn effects(s: &Session, id: LayerId) -> Vec<String> {
    layer(s, id).effects().map(|fx| fx.groups().map(|g| g.match_id.clone()).collect()).unwrap_or_default()
}

fn last_label(s: &Session) -> String {
    s.history.undo.last().map(|u| u.0.clone()).unwrap_or_default()
}

/// The centre pixel of the sequence at 1 s (CPU render).
fn centre(s: &Session) -> [f32; 4] {
    let img = s.render(s.active_comp_id().unwrap(), Tick::from_seconds_f64(1.0), effectcraft_render::RenderOpts::default());
    img.get(i64::from(img.width / 2), i64::from(img.height / 2))
}

#[test]
fn green_screen_keys_the_clip_on_the_colour_around_its_edges() {
    let mut s = session();
    let id = solid(&mut s, "#2db84d");
    assert!(centre(&s)[3] > 0.99, "the solid covers the frame");
    let n = s.history.undo.len();
    let r = s.execute("clip.removeBackground", json!({"layers": [id.0], "kind": "green"})).unwrap();
    assert_eq!(s.history.undo.len(), n + 1, "one undo step");
    assert_eq!(last_label(&s), "Remove Background");
    assert_eq!(effects(&s, id), ["ec.keying.keylight"]);
    // The screen colour is the clip's own green, not the stock one.
    let c: Vec<f64> = r["colors"][0].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    assert!(c[1] > c[0] + 0.2 && c[1] > c[2] + 0.2, "{c:?}");
    let stock = effectcraft_engine::commands::clip_actions::GREEN;
    assert!((c[0] - f64::from(stock[0])).abs() > 0.01 || (c[2] - f64::from(stock[2])).abs() > 0.01, "sampled, not the stock green: {c:?}");
    assert!(centre(&s)[3] < 0.05, "keyed away: {:?}", centre(&s));
    s.execute("edit.undo", json!({})).unwrap();
    assert!(effects(&s, id).is_empty());
}

#[test]
fn pick_colour_on_grey_edges_says_so_and_leaves_nothing_behind() {
    let mut s = session();
    let id = solid(&mut s, "#808080");
    let n = s.history.undo.len();
    let e = s.execute("clip.removeBackground", json!({"layers": [id.0], "kind": "pick"})).unwrap_err();
    assert!(e.to_string().contains("no clear screen colour"), "{e}");
    assert_eq!(s.history.undo.len(), n);
    assert!(effects(&s, id).is_empty());
    // Blue screen on a clip whose edges aren't blue keys on the stock blue.
    let r = s.execute("clip.removeBackground", json!({"layers": [id.0], "kind": "blue"})).unwrap();
    let stock = effectcraft_engine::commands::clip_actions::BLUE;
    assert!((r["colors"][0][2].as_f64().unwrap() - f64::from(stock[2])).abs() < 1e-6, "{r}");
    // A colour given is used as it is.
    let r = s.execute("clip.removeBackground", json!({"layers": [id.0], "kind": "color", "color": [1.0, 0.0, 1.0]})).unwrap();
    assert_eq!(r["colors"][0], json!([1.0, 0.0, 1.0, 1.0]));
    assert!(s.execute("clip.removeBackground", json!({"layers": [id.0], "kind": "nope"})).is_err());
}

#[test]
fn black_and_white_backgrounds_blend_and_remove_black_unmults() {
    let mut s = session();
    let id = solid(&mut s, "#ff8000");
    s.execute("clip.removeBackground", json!({"layers": [id.0], "kind": "black"})).unwrap();
    assert_eq!(layer(&s, id).blend_mode, BlendMode::Screen);
    s.execute("clip.removeBackground", json!({"layers": [id.0], "kind": "white"})).unwrap();
    assert_eq!(layer(&s, id).blend_mode, BlendMode::Multiply);
    assert_eq!(last_label(&s), "Remove Background");
    s.execute("clip.removeBackground", json!({"layers": [id.0], "kind": "unmult"})).unwrap();
    assert_eq!(effects(&s, id), ["ec.key.unmult"]);
}

#[test]
fn an_adjustment_clip_has_no_background_or_object_to_remove() {
    let mut s = session();
    let adj = id_of(&s.execute("clip.addAdjustment", json!({"time": 0.0, "duration": 2.0})).unwrap());
    for (cmd, p) in [("clip.removeBackground", json!({"layers": [adj.0], "kind": "green"})), ("clip.removeObject", json!({"layers": [adj.0]}))] {
        let e = s.execute(cmd, p).unwrap_err();
        assert!(e.to_string().contains("adjustment layer"), "{cmd}: {e}");
    }
    assert!(effects(&s, adj).is_empty());
}

#[test]
fn remove_object_needs_a_mask_then_fills_what_it_covers() {
    let mut s = session();
    let id = solid(&mut s, "#3366cc");
    let e = s.execute("clip.removeObject", json!({"layer": id.0})).unwrap_err();
    assert!(e.to_string().contains(effectcraft_engine::commands::clip_actions::NO_MASK), "{e}");
    s.execute("layer.addMask", json!({"layer": id.0})).unwrap();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    s.execute("contentFill.set", json!({"range": "entire"})).unwrap();
    s.drain_events();
    let r = s.execute("clip.removeObject", json!({"layer": id.0})).unwrap();
    assert_eq!((r["masks"].as_u64(), r["converted"].as_u64()), (Some(1), Some(1)));
    let modes: Vec<MaskMode> =
        layer(&s, id).masks().unwrap().groups().filter_map(|g| if let GroupKind::Mask { mode, .. } = g.kind { Some(mode) } else { None }).collect();
    assert_eq!(modes, [MaskMode::Subtract], "the area around the object is what gets filled");
    assert_eq!(s.state.selected_layers, vec![id], "the panel fills the clip");
    assert_eq!(s.state.content_fill.range, "workArea");
    let opened = s
        .drain_events()
        .into_iter()
        .any(|e| matches!(e, Event::Frontend { command, params } if command == "window.panel" && params["panel"] == "contentAwareFill"));
    assert!(opened, "the Content-Aware Fill panel opens");
    // A subtracting mask stays as it is.
    let r = s.execute("clip.removeObject", json!({"layer": id.0})).unwrap();
    assert_eq!(r["converted"], 0);
}

#[test]
fn smooth_motion_is_only_what_was_picked() {
    let mut s = session();
    let id = footage(&mut s);
    let blend = |s: &Session| layer(s, id).switches.frame_blend;
    s.execute("clip.speedDuration", json!({"speed": 200.0})).unwrap();
    assert_eq!(blend(&s), FrameBlend::Off);
    // Below 100 % without a pick: still off (Smooth Motion is never turned on by itself).
    s.execute("clip.speedDuration", json!({"speed": 50.0})).unwrap();
    assert_eq!(blend(&s), FrameBlend::Off);
    s.execute("clip.speedDuration", json!({"speed": 100.0})).unwrap();
    // Picked in the dialog: that one, in the same undo step as the speed.
    let n = s.history.undo.len();
    s.execute("clip.speedDuration", json!({"speed": 50.0, "smooth": "flow"})).unwrap();
    assert_eq!(blend(&s), FrameBlend::PixelMotion);
    assert_eq!(s.history.undo.len(), n + 1);
    s.execute("clip.speedDuration", json!({"speed": 100.0, "smooth": "off"})).unwrap();
    assert_eq!(blend(&s), FrameBlend::Off);
    s.execute("clip.speedDuration", json!({"speed": 40.0, "smooth": "off"})).unwrap();
    assert_eq!(blend(&s), FrameBlend::Off, "turned off on purpose");
    // A clip that has Smooth Motion keeps it when its speed changes without a pick.
    s.execute("clip.speedDuration", json!({"speed": 30.0, "smooth": "ai"})).unwrap();
    s.execute("clip.speedDuration", json!({"speed": 60.0})).unwrap();
    assert_eq!(blend(&s), FrameBlend::Ai);
    assert!(s.execute("clip.speedDuration", json!({"speed": 50.0, "smooth": "fast"})).is_err());
    // The inspector's Speed field (`clip.stretch {speed}`) leaves it off too.
    let mut s = session();
    let id = footage(&mut s);
    s.execute("clip.stretch", json!({"layers": [id.0], "edge": "out", "speed": 50.0})).unwrap();
    assert_eq!(layer(&s, id).switches.frame_blend, FrameBlend::Off);
}
