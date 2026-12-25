//! Remove Background corrections in the UI with a mock model that propagates: an
//! Alt-click on a propagated frame (30) becomes an anchor and changes frames 25-40, not 5; the
//! Layer panel's span bar: dragging its end shrinks the span in one undo step and propagation
//! stops there; a Force Out stroke painted in the Layer panel is an override.

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::effects::autocutout::{self as ac, CutoutData, Mask};
use effectcraft_engine::project::{Footage, FootageKind, ItemId, ItemKind, LayerId, LayerSource, build};
use effectcraft_engine::render::cutout_model::{self, CutoutModel, Decode, Decoded};
use effectcraft_engine::render::cutout_prop::{PassError, PassFrame, PassReq, PassSource};
use effectcraft_engine::render::cutout_store::Embedding;
use effectcraft_engine::render::{FootageSource, Image};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use effectcraft_ui_egui::panels::cutout_tool::{self, Mode, View};
use effectcraft_ui_egui::state::Tool;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

const CW: u32 = 320;
const CH: u32 = 180;

struct Grey;
impl FootageSource for Grey {
    fn frame(&self, _: ItemId, f: &Footage, _: Tick) -> Option<Arc<Image>> {
        let mut img = Image::new(f.width, f.height);
        img.data.iter_mut().for_each(|p| *p = [0.5, 0.5, 0.5, 1.0]);
        Some(Arc::new(img))
    }
}

/// A mock SAM whose mask follows its prompt (the mask prompt thresholded when given, else
/// everything left of the first positive point; minus a 12 px disc around each negative point);
/// propagation copies the seed's decode to every frame.
struct Fix;

fn decode_of((w, h): (u32, u32), d: &Decode) -> Mask {
    let (w, h) = (w as usize, h as usize);
    let x0 = d.points.iter().find(|p| p.positive).map_or(0.0, |p| p.x);
    let matte = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
            let inside = match &d.mask_input {
                Some(m) => m[((y / h as f32 * 256.0) as usize).min(255) * 256 + ((x / w as f32 * 256.0) as usize).min(255)] > 0.0,
                None => x < x0,
            };
            let cut = d.points.iter().any(|p| !p.positive && (x - p.x).hypot(y - p.y) < 12.0);
            if inside && !cut { 255 } else { 0 }
        })
        .collect();
    Mask { w, h, matte, ..Default::default() }
}

impl CutoutModel for Fix {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        Ok(Embedding { top: vec![1.0], ..Default::default() })
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, size: (u32, u32), d: &Decode, _: bool) -> Result<Decoded, String> {
        let mask = decode_of(size, d);
        let logits =
            (0..256 * 256).map(|i| if mask.matte[(i / 256 * mask.h / 256) * mask.w + (i % 256) * mask.w / 256] >= 128 { 10.0 } else { -10.0 }).collect();
        Ok(Decoded { mask, logits, iou: 0.95 })
    }
    fn propagate(&self, pass: &PassReq, src: &PassSource, out: &mut dyn FnMut(PassFrame) -> bool) -> Result<(), PassError> {
        let seed = decode_of(pass.size, &pass.prompt);
        for f in &pass.frames {
            (src.pixels)(*f).ok_or_else(|| PassError::Failed("no pixels".into()))?;
            if !out(PassFrame { index: *f, mask: seed.clone(), iou: 0.9, occluded: false, embedding: None }) {
                return Err(PassError::Cancelled);
            }
        }
        Ok(())
    }
}

struct Model;
impl Drop for Model {
    fn drop(&mut self) {
        cutout_model::set_model(None);
        cutout_tool::set_opts(cutout_tool::Opts::default());
    }
}

/// A 320 × 180 comp at 10 fps with a 5 s clip (file `path`, 50 source frames, selected), picked
/// on frame 10 left of x = 200 and propagated.
fn harness(path: &str) -> (Harness<'static, EffectcraftApp>, LayerId, u64, Model) {
    let mut s = Session { footage: Arc::new(Grey), ..Default::default() };
    s.execute("comp.new", json!({"name": "Cutout", "width": CW, "height": CH, "frameRate": 10, "duration": 5})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let lid = s
        .edit("clip", None, |p, _| {
            let f = Footage {
                path: path.into(),
                kind: FootageKind::Video,
                width: CW,
                height: CH,
                frame_rate: FrameRate::new(10, 1),
                duration: Tick::from_seconds_f64(5.0),
                has_video: true,
                ..Default::default()
            };
            let item = p.add_item("clip", effectcraft_engine::color::Label::Aqua, None, ItemKind::Footage(f));
            let comp = p.comp(cid).unwrap().clone();
            let l = build::layer(p, &comp, "Clip", LayerSource::Footage { item }, (CW, CH), None);
            let id = l.id;
            p.comp_mut(cid).unwrap().layers.insert(0, l);
            Ok(id)
        })
        .unwrap();
    s.execute("layer.select", json!({"layers": [lid.0]})).unwrap();
    cutout_model::set_model(Some(Arc::new(Fix)));
    let r = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 1.0, "point": [200, 90], "wait": true})).unwrap();
    let uid = r["effect"].as_u64().unwrap();
    s.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(move |_| EffectcraftApp::new(s));
    h.run_steps(3);
    (h, lid, uid, Model)
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn screen(h: &Harness<'_, EffectcraftApp>, p: [f32; 2]) -> Pos2 {
    let c = rect(h, "viewer.comp");
    let z = c.width() / CW as f32;
    c.min + vec2(p[0] * z, p[1] * z)
}

fn click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2, modifiers: Modifiers) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::ModifiersChanged(modifiers));
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers });
    h.step();
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(2);
}

fn drag(h: &mut Harness<'_, EffectcraftApp>, a: Pos2, b: Pos2) {
    h.event(Event::PointerMoved(a));
    h.step();
    h.event(Event::PointerButton { pos: a, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    for k in 1..=8 {
        h.event(Event::PointerMoved(a + (b - a) * (k as f32 / 8.0)));
        h.step();
    }
    h.event(Event::PointerButton { pos: b, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.step();
    h.run_steps(2);
}

fn data(h: &Harness<'_, EffectcraftApp>, lid: LayerId) -> CutoutData {
    let l = h.state().session.active_comp().unwrap().layer(lid).unwrap().clone();
    let g = l.effects().and_then(|f| f.groups().find(|g| g.match_id == ac::ID).cloned());
    match g.and_then(|g| g.get(ac::DATA).map(|p| p.value.clone())) {
        Some(effectcraft_engine::keyframe::Value::Str(s)) => CutoutData::from_json(&s),
        _ => CutoutData::default(),
    }
}

fn mask_at(s: &Session, lid: LayerId, uid: u64, f: i64) -> Option<Arc<Mask>> {
    let cid = s.active_comp_id().unwrap();
    let inp = effectcraft_engine::cutout_job::inputs(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, s.time_of(cid), None).unwrap();
    let r = ac::requests(&inp.data, inp.stamp, f, inp.model).into_iter().find(|r| r.object == 1)?;
    effectcraft_engine::render::cutout_store::mask(&r)
}

fn px(m: &Mask, x: usize, y: usize) -> u8 {
    m.matte[y * m.w + x]
}

#[test]
fn an_alt_click_on_frame_30_changes_25_to_40_and_not_5() {
    let _turn = crate::common::turn();
    let (mut h, lid, uid, _m) = harness("cutout-1520-ui-correct.mov");
    let before: Vec<Arc<Mask>> = (0..50).map(|f| mask_at(&h.state().session, lid, uid, f).unwrap()).collect();
    h.state_mut().session.execute_checked("time.set", json!({"time": 3.0})).unwrap();
    h.state_mut().ui.tool = Tool::AutoCutout;
    cutout_tool::set_opts(cutout_tool::Opts { mode: Mode::Click, ..cutout_tool::Opts::default() }); // Hollistic: + Brush is the default
    h.run_steps(2);
    let pt = screen(&h, [60.0, 90.0]);
    click(&mut h, pt, Modifiers::ALT);
    // The decode runs in the background: frame 30 becomes an anchor with a hole at the click.
    let t0 = std::time::Instant::now();
    while !mask_at(&h.state().session, lid, uid, 30).is_some_and(|m| px(&m, 60, 90) == 0 && px(&m, 120, 90) == 255) {
        assert!(t0.elapsed().as_secs() < 20, "the correction never landed: {}", h.state().ui.status);
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(data(&h, lid).anchors.iter().map(|a| a.frame).collect::<Vec<_>>(), [10, 30]);
    h.state_mut().session.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    let s = &h.state().session;
    for f in 25..=40 {
        let m = mask_at(s, lid, uid, f).unwrap();
        assert_ne!(m.matte, before[f as usize].matte, "frame {f} changed");
    }
    assert_eq!(mask_at(s, lid, uid, 5).unwrap().matte, before[5].matte, "frame 5 is untouched");
}

#[test]
fn dragging_the_span_end_shrinks_it_in_one_undo_step_and_propagation_stops_there() {
    let _turn = crate::common::turn();
    let (mut h, lid, uid, _m) = harness("cutout-1520-ui-span.mov");
    h.state_mut().ui.layer_panel = Some(lid.0);
    h.state_mut().show_panel(PanelKind::Layer);
    h.run_steps(4);
    let bar = rect(&h, "cutout.span.bar");
    let end = rect(&h, "cutout.span.end");
    assert!((end.center().x - bar.max.x).abs() < 2.0, "the span is every frame: {end:?} vs {bar:?}");
    assert!(h.state().auto.find("cutout.span.nextProblem").is_some());
    let undo = h.state().session.history.undo.len();
    let to = pos2(bar.min.x + bar.width() * (20.5 / 50.0), bar.center().y);
    drag(&mut h, end.center(), to);
    assert_eq!(data(&h, lid).span, Some([0, 20]));
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    let r = h.state_mut().session.execute_checked("cutout.propagate", json!({"layer": lid.0, "wait": true})).unwrap();
    assert_eq!(r["total"], 21, "{r}");
    let s = &h.state().session;
    assert!(mask_at(s, lid, uid, 20).is_some());
    // Frame 21 is outside the span now: no request at all.
    let cid = s.active_comp_id().unwrap();
    let inp = effectcraft_engine::cutout_job::inputs(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, s.time_of(cid), None).unwrap();
    assert!(ac::requests(&inp.data, inp.stamp, 21, inp.model).is_empty());
}

#[test]
fn a_force_out_stroke_in_the_layer_panel_is_an_override() {
    let _turn = crate::common::turn();
    let (mut h, lid, _uid, _m) = harness("cutout-1520-ui-force.mov");
    h.state_mut().ui.tool = Tool::AutoCutout;
    h.state_mut().ui.layer_panel = Some(lid.0);
    h.state_mut().show_panel(PanelKind::Layer);
    h.run_steps(3);
    // The options bar: Force Out, until the next anchor.
    let pt = rect(&h, "header.cutout.mode.forceOut").center();
    click(&mut h, pt, Modifiers::NONE);
    // The duration is a dropdown.
    let pt = rect(&h, "header.cutout.lasts").center();
    click(&mut h, pt, Modifiers::NONE);
    let pt = rect(&h, "header.cutout.lasts.untilNextAnchor").center();
    click(&mut h, pt, Modifiers::NONE);
    assert_eq!(cutout_tool::opts().mode, Mode::ForceOut);
    let canvas = rect(&h, "layerPanel.canvas");
    let z = canvas.width() / CW as f32;
    let undo = h.state().session.history.undo.len();
    drag(&mut h, canvas.min + vec2(40.0 * z, 90.0 * z), canvas.min + vec2(120.0 * z, 90.0 * z));
    let d = data(&h, lid);
    assert_eq!(d.overrides.len(), 1, "{}", h.state().ui.status);
    let o = &d.overrides[0];
    assert_eq!((o.kind, o.duration), (ac::OverrideKind::Out, effectcraft_engine::track::cutout::overrides::Duration::UntilNextAnchor));
    assert!(o.points.first().is_some_and(|p| (p[0] - 40.0).abs() < 3.0) && o.points.last().is_some_and(|p| (p[0] - 120.0).abs() < 3.0), "{:?}", o.points);
    assert_eq!(h.state().session.history.undo.len(), undo + 1);
    // `]` grows the brush while the tool paints.
    let r0 = cutout_tool::opts().radius;
    h.state_mut().ui.focused = PanelKind::Layer;
    h.event(Event::Key { key: egui::Key::CloseBracket, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
    assert!(cutout_tool::opts().radius > r0);
}

/// At 1600 px (this harness's width) the tool's options bar, in every mode
/// (the longest: a Force or Refine Edge mode with its duration and Follow subject) and the
/// Snapping checkbox after it, ends left of the header's right-side buttons: the Refine Edge mode
/// pushed it under them (a Force mode already did). View, Onion Skin, the duration and Follow
/// subject are now dropdowns.
#[test]
fn the_cutout_options_bar_fits_beside_the_headers_right_side_at_1600_px() {
    let _turn = crate::common::turn();
    let (mut h, _lid, _uid, _m) = harness("cutout-1550-ui-bar.mov");
    h.state_mut().ui.tool = Tool::AutoCutout;
    h.run_steps(3);
    let start = cutout_tool::opts();
    let ctx = h.ctx.clone();
    for (follow, view) in [(false, View::Outline), (true, View::Red)] {
        cutout_tool::set_view(&ctx, view);
        for m in Mode::ALL {
            cutout_tool::set_opts(cutout_tool::Opts { mode: m, follow, lasts: cutout_tool::Lasts::UntilNextAnchor, ..start });
            h.run_steps(2);
            // Hollistic: the options bar ends the left side (no Snapping checkbox after it).
            let end = h.state().auto.query("header.cutout.").iter().map(|e| e.rect[0] + e.rect[2]).fold(0.0f32, f32::max);
            let right = rect(&h, "header.workspaces").min.x;
            assert!(end < right, "{} (follow {follow}): the bar ends at {end}, the right side starts at {right}", m.key());
        }
    }
    // The dropdowns work: Follow subject from the duration menu, Onion Skin from the View menu.
    cutout_tool::set_opts(cutout_tool::Opts { mode: Mode::Refine, follow: false, onion: false, ..start });
    h.run_steps(2);
    for (face, row) in [("header.cutout.lasts", "header.cutout.follow"), ("header.cutout.view", "header.cutout.onion")] {
        let pt = rect(&h, face).center();
        click(&mut h, pt, Modifiers::NONE);
        let pt = rect(&h, row).center();
        click(&mut h, pt, Modifiers::NONE);
    }
    let o = cutout_tool::opts();
    assert!(o.follow && o.onion, "{:?}", (o.follow, o.onion));
    assert!(h.state().auto.find("header.cutout.follow").is_none(), "the menu closed after the pick");
    // Cut Out ▾ shows in the selection modes only (checked to fit above, every mode),
    // lists its choices, and Isolate Each Character without the AI runtime says so.
    assert!(h.state().auto.find("header.cutout.cutOut").is_none(), "no Cut Out ▾ beside Refine Edge's duration");
    cutout_tool::set_opts(cutout_tool::Opts { mode: Mode::Click, ..start });
    h.run_steps(2);
    effectcraft_engine::effects::ai_matte::set_matter(None);
    let pt = rect(&h, "header.cutout.cutOut").center();
    click(&mut h, pt, Modifiers::NONE);
    for r in effectcraft_engine::commands::clip_actions::CUT_OUT.iter().flat_map(|g| g.iter()).filter(|r| r.kind != "hand") {
        assert!(h.state().auto.find(&format!("header.cutout.cutOut.{}", r.kind)).is_some(), "{}", r.kind);
    }
    let pt = rect(&h, "header.cutout.cutOut.characters").center();
    click(&mut h, pt, Modifiers::NONE);
    assert!(h.state().ui.status.contains("AI runtime"), "{}", h.state().ui.status);
    cutout_tool::set_opts(start);
}

/// Wait for the instance's propagation (and the tasks after it) to end.
fn settle(h: &mut Harness<'_, EffectcraftApp>, uid: u64) {
    let t0 = std::time::Instant::now();
    while effectcraft_engine::cutout_job::progress(uid).is_some() || !h.state().session.tasks.is_empty() {
        assert!(t0.elapsed().as_secs() < 30, "the run never ended: {}", h.state().ui.status);
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    h.run_steps(2);
}

/// Hollistic: the clip menu's Cut Out ▸ Real Life: Remove Background ends in the tool
/// (`tool.autoCutout {brush}`) on + Brush with the outline showing; the options bar's Fix Frame
/// turns the frame's Force paint into an anchor and tracks again; Edge ▾ holds Smooth, Feather,
/// Shift, Choke and Refine hair.
#[test]
fn remove_background_lands_in_the_tool_with_fix_frame_and_edge() {
    let _turn = crate::common::turn();
    let (mut h, lid, uid, _m) = harness("hollistic-remove-bg-ui.mov");
    let ctx = h.ctx.clone();
    cutout_tool::set_opts(cutout_tool::Opts { mode: Mode::Click, ..cutout_tool::Opts::default() });
    cutout_tool::set_view(&ctx, View::Off);
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "tool.autoCutout", json!({"brush": true})).unwrap();
    assert_eq!(h.state().ui.tool, Tool::AutoCutout);
    assert_eq!(cutout_tool::opts().mode, Mode::BrushIn);
    assert_eq!(cutout_tool::view(&ctx), View::Outline);
    h.run_steps(3);
    assert!(h.state().auto.find("viewer.cutout.overlay.outline").is_some(), "the result shows");
    assert!(h.state().auto.find("header.cutout.mode.brushIn").is_some());
    // Force Out on frame 30, then Fix Frame (forward): an anchor on 30, the paint gone.
    h.state_mut().session.execute_checked("time.set", json!({"time": 3.0})).unwrap();
    let add = json!({"kind": "out", "radius": 8, "points": [[60, 90], [70, 90]]});
    h.state_mut().session.execute_checked("cutout.override", json!({"layer": lid.0, "add": add})).unwrap();
    h.run_steps(2);
    let pt = rect(&h, "header.cutout.fix").center();
    click(&mut h, pt, Modifiers::NONE);
    let d = data(&h, lid);
    assert!(d.overrides.is_empty(), "{}", h.state().ui.status);
    assert!(d.anchors.iter().any(|a| a.frame == 30 && a.strokes.iter().any(|s| !s.positive)), "{:?}", d.anchors);
    settle(&mut h, uid);
    // The direction menu.
    let pt = rect(&h, "header.cutout.fixDirection").center();
    click(&mut h, pt, Modifiers::NONE);
    let pt = rect(&h, "header.cutout.fixDirection.both").center();
    click(&mut h, pt, Modifiers::NONE);
    assert_eq!(cutout_tool::opts().fix, cutout_tool::Fix::Both);
    // Edge ▾: the four sliders and Refine hair (Edge Mode Soft, one undo step).
    let pt = rect(&h, "header.cutout.edge").center();
    click(&mut h, pt, Modifiers::NONE);
    for id in ["smooth", "feather", "shift", "choke", "hair"] {
        assert!(h.state().auto.find(&format!("header.cutout.edge.{id}")).is_some(), "{id}");
    }
    let undo = h.state().session.history.undo.len();
    let pt = rect(&h, "header.cutout.edge.hair").center();
    click(&mut h, pt, Modifiers::NONE);
    let l = h.state().session.active_comp().unwrap().layer(lid).unwrap().clone();
    let g = l.props.find_group(uid).unwrap();
    assert_eq!(g.get("edgeMode").map(|p| p.value.clone()), Some(effectcraft_engine::keyframe::Value::Enum(2)));
    assert_eq!(h.state().session.history.undo.len(), undo + 1);
    settle(&mut h, uid);
}
