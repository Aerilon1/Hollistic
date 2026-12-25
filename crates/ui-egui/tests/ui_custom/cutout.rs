//! The Remove Background tool's toolbar slot and shortcuts, and the effect header line.
//! The tool in the viewer and the Layer panel with a mock model: a click picks the
//! subject, an Alt-click removes a part, a comp click on a scaled and rotated layer lands on the
//! source pixel a Layer-panel click does, the overlay shows the mask.

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::menus::invoke;
use effectcraft_ui_egui::state::Tool;
use serde_json::json;

fn app() -> EffectcraftApp {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Cutout", "width": 64, "height": 36, "duration": 1})).unwrap();
    EffectcraftApp::new(s)
}

fn slot_of(t: Tool) -> Option<usize> {
    Tool::SLOTS.iter().position(|s| s.contains(&t))
}

/// Each `tool.*` slot shortcut lands in the slot holding the tool its id names (catches a wrong
/// hard-coded slot index after an upstream slot change).
#[test]
fn every_slot_shortcut_names_its_tools() {
    let mut a = app();
    let ctx = egui::Context::default();
    for (id, named) in [
        ("shape", Tool::Rectangle),
        ("pen", Tool::Pen),
        ("type", Tool::Type),
        ("brush", Tool::Brush),
        ("rotoBrush", Tool::AutoCutout), // Hollistic: its slot holds Remove Background only
        ("autoCutout", Tool::AutoCutout),
    ] {
        a.ui.tool = Tool::Selection;
        invoke(&mut a, &ctx, &format!("tool.{id}"), json!({})).unwrap();
        assert_eq!(slot_of(a.ui.tool), slot_of(named), "tool.{id} gave {:?}", a.ui.tool);
    }
    assert_eq!(Tool::from_name("autoCutout"), Some(Tool::AutoCutout));
    assert_eq!(Tool::AutoCutout.label(), "Remove Background Tool");
    assert_eq!(a.ui.slot_tools.len(), Tool::SLOTS.len(), "a remembered tool per slot");
    assert!(Tool::ALL.contains(&Tool::AutoCutout));
}

/// Hollistic: Alt+W picks Remove Background; Roto Brush, Refine Edge and Object Matte are in no
/// toolbar slot (their tools still answer automation by name, for old scripts).
#[test]
fn alt_w_cycles_the_roto_slot_through_auto_cutout() {
    let mut a = app();
    let ctx = egui::Context::default();
    a.ui.tool = Tool::RotoBrush;
    let mut seen = vec![];
    for _ in 0..2 {
        invoke(&mut a, &ctx, "tool.rotoBrush", json!({})).unwrap();
        seen.push(a.ui.tool);
    }
    assert_eq!(seen, [Tool::AutoCutout, Tool::AutoCutout]);
    assert_eq!(Tool::AutoCutout.shortcut(), Some("Alt+W"));
    for hidden in [Tool::RotoBrush, Tool::RefineEdge, Tool::ObjectMatte] {
        assert!(!Tool::SLOTS.iter().any(|s| s.contains(&hidden)), "{hidden:?} is hidden");
        assert!(Tool::ALL.contains(&hidden), "{hidden:?} still loads");
    }
    // A remembered Roto Brush in the slot shows as Remove Background.
    a.ui.slot_tools[Tool::CUTOUT_SLOT] = Tool::RotoBrush;
    a.ui.tool = Tool::Selection;
    invoke(&mut a, &ctx, "tool.rotoBrush", json!({})).unwrap();
    assert_eq!(a.ui.tool, Tool::AutoCutout);
}

#[test]
fn alt_shift_w_selects_auto_cutout_without_a_conflict() {
    let mut a = app();
    let t = a.session.shortcuts();
    assert!(t.all_conflicts().is_empty(), "{:?}", t.all_conflicts());
    assert_eq!(t.shortcut_of("tool.autoCutout", &json!(null)), Some("Alt+Shift+W"));
    let ctx = egui::Context::default();
    invoke(&mut a, &ctx, "tool.autoCutout", json!({})).unwrap();
    assert_eq!(a.ui.tool, Tool::AutoCutout);
}

#[test]
fn the_auto_cutout_header_line() {
    use effectcraft_ui_egui::panels::custom_fx_ui::cutout_line;
    assert_eq!(cutout_line(0x7fff_0001, 0), "Paint over the subject with the Remove Background tool (Alt+W)");
    assert_eq!(cutout_line(0x7fff_0001, 2), "2 objects");
}

use std::sync::{Arc, Mutex};

use effectcraft_engine::commands::cutout::shown_masks;
use effectcraft_engine::effects::autocutout::{self as ac, CutoutData, Mask};
use effectcraft_engine::project::{Footage, FootageKind, ItemId, ItemKind, LayerId, LayerSource, build};
use effectcraft_engine::render::cutout_model::{self, CutoutModel, Decode, Decoded};
use effectcraft_engine::render::cutout_store::Embedding;
use effectcraft_engine::render::{FootageSource, Image};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;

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

/// A mock SAM: everything left of the first positive point, minus a disc of 12 px around each
/// negative one; it records the prompts.
#[derive(Default)]
struct Sam {
    last: Mutex<Option<Decode>>,
}

impl CutoutModel for Sam {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        Ok(Embedding { top: vec![1.0], ..Default::default() })
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, (w, h): (u32, u32), d: &Decode, _: bool) -> Result<Decoded, String> {
        *self.last.lock().unwrap() = Some(d.clone());
        let (w, h) = (w as usize, h as usize);
        let x0 = d.points.iter().find(|p| p.positive).map_or(0.0, |p| p.x);
        let matte = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
                let cut = d.points.iter().any(|p| !p.positive && (x - p.x).hypot(y - p.y) < 12.0);
                if x < x0 && !cut { 255 } else { 0 }
            })
            .collect();
        Ok(Decoded { mask: Mask { w, h, matte, ..Default::default() }, logits: vec![0.0; 256 * 256], iou: 0.9 })
    }
}

/// A 320 × 180 comp with a 320 × 180 clip (file `path`, selected) and the mock model.
fn harness(path: &str) -> (Harness<'static, EffectcraftApp>, LayerId, Arc<Sam>) {
    let mut s = Session { footage: Arc::new(Grey), ..Default::default() };
    s.execute("comp.new", json!({"name": "Cutout", "width": CW, "height": CH, "frameRate": 10, "duration": 2})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let lid = s
        .edit("clip", None, |p, _| {
            let f = Footage {
                path: path.into(),
                kind: FootageKind::Video,
                width: CW,
                height: CH,
                frame_rate: FrameRate::new(10, 1),
                duration: Tick::from_seconds_f64(2.0),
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
    let m = Arc::new(Sam::default());
    cutout_model::set_model(Some(m.clone()));
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(move |_| EffectcraftApp::new(s));
    h.run_steps(3);
    (h, lid, m)
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

/// Comp pixel → screen point in the viewer.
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

fn data(h: &Harness<'_, EffectcraftApp>, lid: LayerId) -> CutoutData {
    let l = h.state().session.active_comp().unwrap().layer(lid).unwrap().clone();
    let g = l.effects().and_then(|f| f.groups().find(|g| g.match_id == ac::ID).cloned());
    match g.and_then(|g| g.get(ac::DATA).map(|p| p.value.clone())) {
        Some(effectcraft_engine::keyframe::Value::Str(s)) => CutoutData::from_json(&s),
        _ => CutoutData::default(),
    }
}

/// A matting model that fails.
struct NoMatting;

impl CutoutModel for NoMatting {
    fn embed(&self, _: &str, _: &Image, _: u64, _: bool) -> Result<Embedding, String> {
        Err("no SAM here".into())
    }
    fn decode(&self, _: &str, _: &Embedding, _: u64, _: (u32, u32), _: &Decode, _: bool) -> Result<Decoded, String> {
        Err("no SAM here".into())
    }
    fn matte_refine(&self, _: &str, _: &Image, _: &[u8]) -> Result<Vec<u8>, String> {
        Err("the matting network crashed".into())
    }
    fn matte_installed(&self, _: &str) -> bool {
        true
    }
}

/// Edge Mode Soft shows "Refining edges…" (with its 250 ms repaints) until
/// the job ends; a job that failed says why instead, for good.
#[test]
fn a_failed_refine_job_replaces_refining_edges_in_the_header() {
    use effectcraft_engine::render::{RenderOpts, Renderer, ai, cutout_store};
    use effectcraft_ui_egui::panels::custom_fx_ui::cutout_line;
    let _turn = crate::common::turn();
    let (mut h, lid, _) = harness("cutout-2952-header.mov");
    cutout_model::set_model(Some(Arc::new(NoMatting)));
    let s = &mut h.state_mut().session;
    let cid = s.active_comp_id().unwrap();
    let uid = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.0, "point": [4, 4]})).unwrap()["effect"].as_u64().unwrap();
    let inp = effectcraft_engine::cutout_job::inputs(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, s.time_of(cid), None).unwrap();
    let (w, h_) = (CW as usize, CH as usize);
    for f in inp.span[0]..=inp.span[1] {
        for r in ac::requests(&inp.data, inp.stamp, f, inp.model) {
            let matte = (0..w * h_).map(|i| if i % w < w / 2 { 255 } else { 0 }).collect();
            cutout_store::put_mask(&r, Mask { w, h: h_, matte, ..Default::default() }).unwrap();
        }
    }
    s.edit("soft", None, |p, _| {
        let g = p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().props.find_group_mut(uid).unwrap();
        g.get_mut("edgeMode").unwrap().value = effectcraft_engine::keyframe::Value::Enum(2);
        Ok(())
    })
    .unwrap();
    effectcraft_engine::cutout_job::forget_refine_failures();
    ai::with_ticket(ai::Ticket::new(ai::RANK_VIEWER), || {
        let comp = s.project.comp(cid).unwrap();
        let r = Renderer::new(&s.project, s.footage.as_ref(), RenderOpts::default());
        effectcraft_engine::effect_frame::effect_frame(&r, &s.project, cid, comp, comp.layer(lid).unwrap(), Tick::from_seconds_f64(0.3), 1, None).unwrap();
    });
    assert_eq!(cutout_line(uid, 1), "Refining edges…");
    let _ = s.execute("cutout.refineEdges", json!({"layer": lid.0, "wait": true}));
    s.wait_jobs();
    let line = cutout_line(uid, 1);
    cutout_model::set_model(None);
    assert!(line.starts_with("Soft edges failed: ") && line.contains("matting network crashed"), "{line}");
}

/// The mock SAM, 150 ms a frame: a propagation of 20 frames outlasts its test.
#[derive(Default)]
struct SlowSam(Sam);

impl CutoutModel for SlowSam {
    fn embed(&self, m: &str, img: &Image, k: u64, f: bool) -> Result<Embedding, String> {
        self.0.embed(m, img, k, f)
    }
    fn decode(&self, m: &str, e: &Embedding, k: u64, size: (u32, u32), d: &Decode, f: bool) -> Result<Decoded, String> {
        std::thread::sleep(std::time::Duration::from_millis(150));
        self.0.decode(m, e, k, size, d, f)
    }
}

/// A propagation a test left running (it ended or failed while its pick still
/// propagated) is stopped when the next test takes the turn: its masks moved the process-wide
/// cutout epoch, which re-keys every app's frames, so the depth tests' "no render loop" windows
/// saw re-renders (integration 41's gate).
#[test]
fn a_propagation_left_running_stops_before_the_next_turn() {
    use effectcraft_engine::cutout_job::progress;
    use effectcraft_engine::render::cutout_store;
    let uid = {
        let _turn = crate::common::turn();
        let (mut h, lid, _) = harness("cutout-3416-left-running.mov");
        cutout_model::set_model(Some(Arc::new(SlowSam::default())));
        let s = &mut h.state_mut().session;
        let uid = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.0, "point": [160, 90], "wait": true})).unwrap()["effect"].as_u64().unwrap();
        s.execute_checked("cutout.propagate", json!({"layer": lid.0})).unwrap();
        let t0 = std::time::Instant::now();
        while progress(uid).is_none_or(|(_, all)| all == 0) {
            assert!(t0.elapsed().as_secs() < 20, "the pick propagates");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        uid
        // The test ends here: its session goes, its propagation runs on.
    };
    let _turn = crate::common::turn();
    assert_eq!(progress(uid), None, "the last test's propagation was stopped before this turn");
    let epoch = cutout_store::epoch();
    std::thread::sleep(std::time::Duration::from_millis(500));
    assert_eq!(cutout_store::epoch(), epoch, "no mask of it lands in this turn");
}

/// The same for a pick's background decode (a test that ends right after its
/// pick, as `vapor_cutout::a_ui_main_subject_pick_…` does once its detector answered): the next
/// turn waits for it, so its mask doesn't move the cutout epoch inside the next test.
#[test]
fn a_pick_decode_left_running_ends_before_the_next_turn() {
    use effectcraft_engine::commands::cutout::decoding;
    use effectcraft_engine::render::cutout_store;
    {
        let _turn = crate::common::turn();
        let (mut h, lid, _) = harness("cutout-3416-left-decoding.mov");
        cutout_model::set_model(Some(Arc::new(SlowSam::default())));
        let r = h.state_mut().session.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.0, "point": [160, 90]})).unwrap();
        assert_eq!(r["mask"]["state"], "queued", "{r}");
        assert!(decoding() > 0, "the decode runs in the background");
        // The test ends here: its session goes, its decode runs on.
    }
    let _turn = crate::common::turn();
    assert_eq!(decoding(), 0, "the last test's decode ended before this turn");
    let epoch = cutout_store::epoch();
    std::thread::sleep(std::time::Duration::from_millis(500));
    assert_eq!(cutout_store::epoch(), epoch, "no mask of it lands in this turn");
}

/// Each app keeps its own Remove Background re-key state (`custom_fx_ui::watch_cutout`;
/// it was process-wide): after a mask lands, one app's re-key doesn't put the other's off (the
/// 250 ms throttle) or take it as done, and an app made afterwards has nothing to re-key.
#[test]
fn each_app_rekeys_for_a_landed_mask_on_its_own() {
    use effectcraft_engine::render::cutout_store;
    use effectcraft_ui_egui::panels::custom_fx_ui::watch_cutout;
    let _turn = crate::common::turn();
    let (mut a, mut b) = (app(), app());
    watch_cutout(&mut a);
    watch_cutout(&mut b);
    let rev = |x: &EffectcraftApp| x.session.revision;
    let (ra, rb) = (rev(&a), rev(&b));
    cutout_store::forget_masks([0x3418_0001]); // moves the epoch, as a mask landing does
    watch_cutout(&mut a);
    watch_cutout(&mut b);
    assert_eq!((rev(&a), rev(&b)), (ra + 1, rb + 1), "both apps re-key at once");
    let mut c = app();
    let rc = rev(&c);
    watch_cutout(&mut c);
    assert_eq!(rev(&c), rc, "a new app has nothing to re-key");
    watch_cutout(&mut a);
    assert_eq!(rev(&a), ra + 1, "nothing new: no re-key");
}

/// Steps until the layer's shown mask satisfies `ok` (the decode runs in the background).
fn wait_mask(h: &mut Harness<'_, EffectcraftApp>, lid: LayerId, ok: impl Fn(&Mask) -> bool) -> Arc<Mask> {
    let t0 = std::time::Instant::now();
    loop {
        let s = &h.state().session;
        let cid = s.active_comp_id().unwrap();
        if let Some((_, m)) = shown_masks(s, cid, lid, s.time()).into_iter().next()
            && ok(&m)
        {
            return m;
        }
        assert!(t0.elapsed().as_secs() < 20, "the mask never landed (status: {})", h.state().ui.status);
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// Hollistic: the click tests use Click mode (+ Brush is the default); back to the default after.
fn click_mode() {
    use effectcraft_ui_egui::panels::cutout_tool::{Mode, Opts, set_opts};
    set_opts(Opts { mode: Mode::Click, ..Opts::default() });
}

fn at(m: &Mask, x: usize, y: usize) -> u8 {
    m.matte[y * m.w + x]
}

#[test]
fn a_viewer_click_picks_the_subject_and_an_alt_click_removes_a_part() {
    let _turn = crate::common::turn();
    let (mut h, lid, _m) = harness("cutout-ui-click.mov");
    h.state_mut().ui.tool = Tool::AutoCutout;
    click_mode(); // Hollistic: + Brush is the tool's default gesture
    // Nothing selected: the hint, and a click says so.
    h.state_mut().session.execute("edit.deselectAll", json!({})).unwrap();
    h.run_steps(2);
    let c = screen(&h, [160.0, 90.0]);
    h.event(Event::PointerMoved(c));
    h.run_steps(2);
    assert!(h.state().auto.find("viewer.cutout.hint").is_some(), "no hint without a selected footage layer");
    click(&mut h, c, Modifiers::NONE);
    assert!(h.state().ui.status.contains("select a clip"), "{}", h.state().ui.status);
    assert!(data(&h, lid).anchors.is_empty());
    // Selected: the outline, then a click picks (one undo step) and the mask lands.
    h.state_mut().session.execute("layer.select", json!({"layers": [lid.0]})).unwrap();
    h.event(Event::PointerMoved(c));
    h.run_steps(2);
    assert_eq!(h.state().auto.find("viewer.cutout.target").map(|e| e.label.clone()).as_deref(), Some("Clip"));
    let undo = h.state().session.history.undo.len();
    click(&mut h, c, Modifiers::NONE);
    assert_eq!(h.state().session.history.undo.len(), undo + 1);
    let m = wait_mask(&mut h, lid, |m| m.matte.contains(&255));
    assert_eq!((at(&m, 80, 90), at(&m, 240, 90)), (255, 0), "the subject is left of the click");
    // The overlay shows it (Outline by default).
    h.run_steps(3);
    assert!(h.state().auto.find("viewer.cutout.overlay.outline").is_some(), "no overlay");
    // Alt-click inside: a negative point removes that part.
    let pt = screen(&h, [60.0, 90.0]);
    click(&mut h, pt, Modifiers::ALT);
    assert_eq!(h.state().session.history.undo.len(), undo + 2);
    let m = wait_mask(&mut h, lid, |m| at(m, 60, 90) == 0);
    assert_eq!(at(&m, 20, 90), 255, "the rest stays");
    let d = data(&h, lid);
    assert_eq!(d.anchors[0].points.iter().map(|p| p.positive).collect::<Vec<_>>(), [true, false]);
    // The options bar switches the overlay (from its View dropdown).
    let pt = rect(&h, "header.cutout.view").center();
    click(&mut h, pt, Modifiers::NONE);
    let pt = rect(&h, "header.cutout.view.alpha").center();
    click(&mut h, pt, Modifiers::NONE);
    h.run_steps(3);
    assert!(h.state().auto.find("viewer.cutout.overlay.alpha").is_some());
    let pt = rect(&h, "header.cutout.view").center();
    click(&mut h, pt, Modifiers::NONE);
    let pt = rect(&h, "header.cutout.view.off").center();
    click(&mut h, pt, Modifiers::NONE);
    h.run_steps(3);
    assert!(h.state().auto.find("viewer.cutout.overlay.alpha").is_none() && h.state().auto.find("viewer.cutout.overlay.outline").is_none());
    let pt = rect(&h, "header.cutout.view").center();
    click(&mut h, pt, Modifiers::NONE);
    let pt = rect(&h, "header.cutout.view.outline").center();
    click(&mut h, pt, Modifiers::NONE);
    cutout_model::set_model(None);
}

#[test]
fn a_comp_click_on_a_turned_layer_lands_on_the_layer_panels_pixel() {
    let _turn = crate::common::turn();
    let (mut h, lid, m) = harness("cutout-ui-turned.mov");
    {
        let s = &mut h.state_mut().session;
        s.execute("prop.set", json!({"layer": lid.0, "path": "transform/scale", "value": [50, 50, 100]})).unwrap();
        s.execute("prop.set", json!({"layer": lid.0, "path": "transform/rotation", "value": 30})).unwrap();
    }
    h.state_mut().ui.tool = Tool::AutoCutout;
    click_mode(); // Hollistic: + Brush is the tool's default gesture
    h.run_steps(2);
    // Layer pixel (200, 60) in the comp: the layer turns and scales about its centre (the
    // anchor), which sits at the comp's centre.
    let (lx, ly) = (200.0f64 - 160.0, 60.0f64 - 90.0);
    let (s, c) = (30f64.to_radians().sin(), 30f64.to_radians().cos());
    let comp = [160.0 + 0.5 * (lx * c - ly * s), 90.0 + 0.5 * (lx * s + ly * c)];
    let pt = screen(&h, [comp[0] as f32, comp[1] as f32]);
    click(&mut h, pt, Modifiers::NONE);
    wait_mask(&mut h, lid, |m| m.matte.contains(&255));
    let viewer_pt = m.last.lock().unwrap().as_ref().map(|d| (d.points[0].x, d.points[0].y)).unwrap();
    assert!((viewer_pt.0 - 200.0).abs() < 2.0 && (viewer_pt.1 - 60.0).abs() < 2.0, "viewer click at {viewer_pt:?}");
    // The same pixel clicked in the Layer panel (Shift: a new object, so it is a fresh pick).
    h.state_mut().ui.layer_panel = Some(lid.0);
    h.state_mut().show_panel(PanelKind::Layer);
    h.run_steps(3);
    let canvas = rect(&h, "layerPanel.canvas");
    let z = canvas.width() / CW as f32;
    click(&mut h, canvas.min + vec2(200.0 * z, 60.0 * z), Modifiers::SHIFT);
    let t0 = std::time::Instant::now();
    while data(&h, lid).objects.len() < 2 {
        assert!(t0.elapsed().as_secs() < 10, "the Layer panel click didn't land: {}", h.state().ui.status);
        h.step();
    }
    let d = data(&h, lid);
    let p = &d.anchors.iter().find(|a| a.object == d.objects[1].id).unwrap().points[0];
    assert!((p.x - viewer_pt.0).abs() < 1.5 && (p.y - viewer_pt.1).abs() < 1.5, "layer panel ({}, {}) vs viewer {viewer_pt:?}", p.x, p.y);
    cutout_model::set_model(None);
}

/// Undoing the pick that started a propagation stops it (the watcher's next tick).
#[test]
fn undoing_a_pick_stops_its_propagation() {
    use effectcraft_engine::cutout_job::progress;
    let _turn = crate::common::turn();
    let (mut h, lid, _) = harness("cutout-2978-undo.mov");
    cutout_model::set_model(Some(Arc::new(SlowSam::default())));
    let s = &mut h.state_mut().session;
    let uid = s.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.0, "point": [160, 90], "wait": true})).unwrap()["effect"].as_u64().unwrap();
    effectcraft_ui_egui::panels::cutout_tool::watch(h.state_mut()); // sees the instance
    h.state_mut().session.execute_checked("cutout.propagate", json!({"layer": lid.0})).unwrap();
    let t0 = std::time::Instant::now();
    while progress(uid).is_none_or(|(_, all)| all == 0) {
        assert!(t0.elapsed().as_secs() < 20, "the pick propagates");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    h.state_mut().session.execute_checked("edit.undo", json!({})).unwrap();
    effectcraft_ui_egui::panels::cutout_tool::watch(h.state_mut());
    let t0 = std::time::Instant::now();
    while progress(uid).is_some() {
        assert!(t0.elapsed().as_millis() < 1000, "the undone pick's propagation is still running");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// While an instance propagates, its header shows the count (even with no object
/// yet) and a Cancel button that ends the job.
#[test]
fn a_running_propagation_shows_its_count_and_cancel() {
    use effectcraft_engine::cutout_job::progress;
    let _turn = crate::common::turn();
    let (mut h, lid, _) = harness("cutout-2978-cancel.mov");
    cutout_model::set_model(Some(Arc::new(SlowSam::default())));
    let uid = h.state_mut().session.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.0, "point": [160, 90], "wait": true})).unwrap()["effect"]
        .as_u64()
        .unwrap();
    h.state_mut().show_panel(PanelKind::EffectControls);
    h.state_mut().session.execute_checked("cutout.propagate", json!({"layer": lid.0})).unwrap();
    let t0 = std::time::Instant::now();
    while progress(uid).is_none_or(|(_, all)| all == 0) {
        assert!(t0.elapsed().as_secs() < 20, "the pick propagates");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    // The line shows the count even for 0 objects (the hint used to hide it).
    assert!(effectcraft_ui_egui::panels::custom_fx_ui::cutout_line(uid, 0).starts_with("Tracking…"));
    h.run_steps(3);
    let id = format!("effectControls.autoCutout.{uid}.cancel");
    let at = rect(&h, &id);
    click(&mut h, at.center(), Modifiers::NONE);
    let t0 = std::time::Instant::now();
    while progress(uid).is_some() {
        assert!(t0.elapsed().as_millis() < 1500, "Cancel ends the job");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// One app's watcher leaves another app's propagation alone: the watcher's
/// seen list is process-wide, and an instance missing from this app's project isn't gone (its
/// stop is the engine's, at the history step that removed it).
#[test]
fn one_apps_watcher_leaves_another_apps_propagation_running() {
    use effectcraft_engine::cutout_job::progress;
    use effectcraft_ui_egui::panels::cutout_tool::watch;
    let _turn = crate::common::turn();
    let (mut h, lid, _) = harness("cutout-2978-other-app.mov");
    cutout_model::set_model(Some(Arc::new(SlowSam::default())));
    let uid = h.state_mut().session.execute_checked("cutout.pick", json!({"layer": lid.0, "time": 0.0, "point": [160, 90], "wait": true})).unwrap()["effect"]
        .as_u64()
        .unwrap();
    watch(h.state_mut()); // sees the instance
    h.state_mut().session.execute_checked("cutout.propagate", json!({"layer": lid.0})).unwrap();
    let t0 = std::time::Instant::now();
    while progress(uid).is_none_or(|(_, all)| all == 0) {
        assert!(t0.elapsed().as_secs() < 20, "the pick propagates");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let mut other = app(); // its own project: no Remove Background
    watch(&mut other);
    let s = &mut h.state_mut().session;
    s.wait_jobs();
    let last = s.job_log.iter().rev().find(|j| j.kind == effectcraft_engine::cutout_job::JOB_KIND).map(|j| j.status.clone());
    assert_eq!(last.as_deref(), Some("done"), "the other app's watcher stopped this app's run");
    cutout_model::set_model(None);
}
