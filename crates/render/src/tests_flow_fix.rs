//! Warp Fix rendered: a Hold fix shows the nearer drawing in the in-between, a
//! project without fixes renders exactly as before, fixes made for another source are ignored,
//! and a fix change moves the frame keys.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use effectcraft_color::Label;
use effectcraft_effects::flow_fix::{self, Behaviour, FIXES, FIXES_KEY, Fix, Fixes, Seed};
use effectcraft_effects::flow_retime;
use effectcraft_keyframe::Value;
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{AlphaMode, BitDepth, Comp, Footage, FootageKind, ItemId, ItemKind, LayerId, LayerSource, Project};
use effectcraft_time::{FrameRate, Tick};

use crate::{FootageSource, Image, LayerCache, RenderOpts, Renderer};

fn x_of(k: i64) -> f64 {
    60.0 + 12.0 * k as f64
}

/// File frame `k`: a blue cel at x 60 + 12 k with a dark outline on a flat background.
struct Cels;

impl FootageSource for Cels {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let k = f.frame_rate.frame_at(t);
        let mut img = Image::filled(f.width, f.height, [0.9, 0.85, 0.6, 1.0]);
        for y in 0..f.height {
            for x in 0..f.width {
                let d = ((x as f64 + 0.5 - x_of(k)) / 30.0).hypot((y as f64 + 0.5 - 60.0) / 24.0);
                if d <= 1.07 {
                    let p = if d > 1.0 { [0.08, 0.08, 0.09] } else { [0.2, 0.35, 0.85] };
                    img.set(x, y, [p[0], p[1], p[2], 1.0]);
                }
            }
        }
        Some(Arc::new(img))
    }
}

/// A 48 fps 240 × 120 comp with a 24 fps clip under Flow Retime ▸ Cel Synth (every frame a drawing,
/// Auto Rigidity off): odd comp frames are in-betweens.
fn setup() -> (Project, ItemId, LayerId) {
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let comp = Comp::new(240, 120, FrameRate::new(48, 1), Tick::from_seconds_f64(1.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let clip = Footage {
        path: "warp-fix-clip.mov".into(),
        kind: FootageKind::Video,
        width: 240,
        height: 120,
        pixel_aspect: 1.0,
        frame_rate: FrameRate::FPS_24,
        duration: Tick::from_seconds_f64(1.0),
        has_video: true,
        alpha: AlphaMode::Ignore,
        loop_count: 1,
        ..Default::default()
    };
    let fid = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(clip));
    let l = build::layer(&mut p, &comp, "clip", LayerSource::Footage { item: fid }, (240, 120), None);
    let id = l.id;
    p.comp_mut(cid).unwrap().layers.push(l);
    let spec = flow_retime::spec().unwrap();
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [240.0, 120.0]);
    p.next_id = next;
    // Segment Anchors off: the test estimators stand in for the plain Good flow.
    // And Tracking Prep None (new instances: Lines, whose flow they don't make).
    let off = [
        ("trackingPrep", Value::Enum(0)),
        ("drawings", Value::Enum(0)),
        ("interp", Value::Enum(flow_retime::CEL_SYNTH)),
        ("autoRigidity", Value::Scalar(0.0)),
        (flow_retime::SEGMENT_ANCHORS, Value::Bool(false)),
    ];
    for (k, v) in off {
        g.get_mut(k).unwrap().value = v;
    }
    p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap().children.insert(0, g.into());
    (p, cid, id)
}

/// Store `fixes` on the layer's Flow Retime with `key` (`None`: the layer's own source).
fn set_fixes(p: &mut Project, cid: ItemId, id: LayerId, fixes: &Fixes, key: Option<String>) {
    let layer = p.comp(cid).unwrap().layer(id).unwrap().clone();
    let key = key.unwrap_or_else(|| flow_fix::key_for(flow_fix::source_identity(p, &layer).unwrap()));
    let g = p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap().children[0].as_group_mut().unwrap();
    g.get_mut(FIXES).unwrap().value = Value::Str(fixes.to_json());
    g.get_mut(FIXES_KEY).unwrap().value = Value::Str(key);
}

fn hold_on(drawing: i64) -> Fixes {
    let seeds = vec![Seed { point: [x_of(drawing) as f32, 60.0], add: true }];
    Fixes {
        list: vec![Fix { id: 1, seed_drawing: drawing, seeds, behaviour: Behaviour::Hold, range: None, pins: vec![], match_overrides: vec![], outline: None }],
        ..Fixes::default()
    }
}

fn frame(p: &Project, cid: ItemId, k: i64) -> Image {
    let cache = LayerCache::default();
    let mut r = Renderer::new(p, &Cels, RenderOpts::default());
    r.cache = Some(&cache);
    r.comp_frame(cid, FrameRate::new(48, 1).tick_of(k))
}

fn turn() -> std::sync::MutexGuard<'static, ()> {
    let t = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    crate::ai::set_interpolator(None);
    flow_retime::classic::clear_cache();
    t
}

/// Comp frame 9 is the in-between of drawings 4 and 5 (w 0.5: the nearer is 5). A Hold fix on the
/// cel shows drawing 5's pixels over both drawings' cel; elsewhere the in-between stays.
#[test]
fn a_hold_fix_shows_the_nearer_drawing() {
    let _t = turn();
    let (mut p, cid, id) = setup();
    let plain = frame(&p, cid, 9);
    set_fixes(&mut p, cid, id, &hold_on(2), None);
    let held = frame(&p, cid, 9);
    let five = frame(&p, cid, 10);
    for x in [x_of(4) as i64 - 20, x_of(5) as i64, x_of(5) as i64 + 20] {
        assert_eq!(held.get(x, 60), five.get(x, 60), "x {x}: drawing 5's pixel");
    }
    assert_ne!(plain.data, held.data, "the fix changed the in-between");
    assert_eq!(held.get(10, 110), plain.get(10, 110), "the background far off stays");
}

/// Fixes made for another source are ignored: the frame is the unfixed one, bit for bit; a project
/// without fixes renders exactly as one whose instance predates the parameters.
#[test]
fn projects_without_fixes_render_as_before() {
    let _t = turn();
    let (mut p, cid, id) = setup();
    let plain = frame(&p, cid, 9);
    set_fixes(&mut p, cid, id, &hold_on(2), Some(flow_fix::key_for(1)));
    assert_eq!(frame(&p, cid, 9).data, plain.data, "another source's fixes are ignored");
    let (mut old, cid, id) = setup();
    let g = old.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap().children[0].as_group_mut().unwrap();
    g.children.retain(|n| !matches!(n.as_prop().map(|pr| pr.match_id.as_str()), Some(FIXES | FIXES_KEY)));
    assert!(g.get(FIXES).is_none());
    assert_eq!(frame(&old, cid, 9).data, plain.data, "an instance from before 1320");
}

/// A fix change moves the layer key and the flow options key; no fixes leaves the flow options
/// key as it was (no fix identity in it).
#[test]
fn a_fix_change_moves_the_frame_keys() {
    let _t = turn();
    let (mut p, cid, id) = setup();
    let keys = |p: &Project| {
        let comp = p.comp(cid).unwrap();
        let ctx = crate::EvalCtx::new(p, cid, comp, Tick(0));
        (crate::ai::flow_opts_key(p, comp, &comp.layers[0]), crate::cache::input_key(&ctx, &comp.layers[0], 1.0, false, false, 1))
    };
    let none = keys(&p);
    set_fixes(&mut p, cid, id, &hold_on(2), None);
    let one = keys(&p);
    set_fixes(&mut p, cid, id, &hold_on(3), None);
    let other = keys(&p);
    assert_ne!(none.0, one.0, "the fix identity joins the flow options key");
    assert_eq!(one.0, other.0, "the fixes themselves are a parameter");
    assert!(none.1 != one.1 && one.1 != other.1, "the layer key moves with every fix change");
    set_fixes(&mut p, cid, id, &Fixes::default(), None);
    let g = p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap().children[0].as_group_mut().unwrap();
    g.get_mut(FIXES).unwrap().value = Value::Str(String::new());
    g.get_mut(FIXES_KEY).unwrap().value = Value::Str(String::new());
    assert_eq!(keys(&p), none, "back to no fixes");
}

// ---------------------------------------------------------------- the Neural feed

/// A GMFSS-like engine (a two-graph model with a flow model): its flow is 0 everywhere; it
/// records the flow key each in-between request carries (`None`: the model's own flow).
struct Gmfss {
    model: &'static str,
    seen: std::sync::Mutex<Vec<Option<u64>>>,
}

impl crate::ai::FrameInterpolator for Gmfss {
    fn fingerprint(&self) -> u64 {
        0x1325
    }
    fn interpolate(&self, _: u64, a: &Image, _: &Image, _: f32) -> Option<Image> {
        Some(a.clone())
    }
    fn interpolate_with(
        &self,
        _: u64,
        _: [u64; 2],
        a: &Image,
        _: &Image,
        _: f32,
        _: Option<&crate::ai::Near<'_>>,
        opts: &crate::ai::InterpOpts,
    ) -> Option<Image> {
        self.seen.lock().unwrap().push(opts.flow.as_ref().map(|f| f.key));
        Some(a.clone())
    }
    fn model(&self) -> Option<String> {
        Some(self.model.into())
    }
    fn flow(&self, _: [u64; 2], a: &Image, _: &Image) -> Option<crate::ai::NeuralFlow> {
        let (w, h) = (a.width as usize, a.height as usize);
        Some(crate::ai::NeuralFlow {
            field: effectcraft_flow::FlowField::zero(w, h),
            metric: [vec![0.0; w * h], vec![0.0; w * h]],
            model: "gmfss-union-flow-fp32".into(),
        })
    }
    fn flow_identity(&self) -> Option<u64> {
        Some(0x1325_0001)
    }
}

fn neural(p: &mut Project, cid: ItemId, id: LayerId) {
    let g = p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap().children[0].as_group_mut().unwrap();
    g.get_mut("interp").unwrap().value = Value::Enum(flow_retime::NEURAL);
}

/// Neural with a two-graph model: a pair a Rigid fix covers (2..6) asks with a `flow_file` (a flow
/// key) and pairs it doesn't cover with none ("Model's own"); a RIFE model is never handed a flow.
#[test]
fn fixes_steer_a_two_graph_model() {
    let _t = turn();
    let (mut p, cid, id) = setup();
    neural(&mut p, cid, id);
    let mut fixes = hold_on(4);
    fixes.list[0].behaviour = Behaviour::Rigid;
    fixes.list[0].range = Some((2, 6));
    set_fixes(&mut p, cid, id, &fixes, None);
    for (model, steered) in [("gmfss-union", true), ("rife4.22", false)] {
        flow_retime::classic::clear_cache();
        let m = Arc::new(Gmfss { model, seen: Default::default() });
        crate::ai::set_interpolator(Some(m.clone() as Arc<dyn crate::ai::FrameInterpolator>));
        frame(&p, cid, 9); // drawings 4 → 5: fixed
        frame(&p, cid, 19); // 9 → 10: not covered
        crate::ai::set_interpolator(None);
        let seen = m.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 2, "{model}: {seen:?}");
        assert_eq!(seen[0].is_some(), steered, "{model}: the fixed pair {seen:?}");
        assert_eq!(seen[1], None, "{model}: an unfixed pair sends no flow under Model's own");
    }
}

/// The cel of [`Cels`] over a still red pole at x 114 (the cel covers it in every drawing) and a
/// still texture.
struct PoleCels;

impl FootageSource for PoleCels {
    fn frame(&self, item: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let cel = Cels.frame(item, f, t)?;
        let k = f.frame_rate.frame_at(t);
        let mut img = (*cel).clone();
        for y in 0..f.height {
            for x in 0..f.width {
                let on_cel = ((x as f64 + 0.5 - x_of(k)) / 30.0).hypot((y as f64 + 0.5 - 60.0) / 24.0) <= 1.07;
                if !on_cel && (x as f64 + 0.5 - 114.0).abs() < 4.0 {
                    img.set(x, y, [0.85, 0.25, 0.2, 1.0]);
                } else if !on_cel {
                    // A still texture: the background's flow is measured as still, not dragged.
                    let (u, v) = (x as f64 + 0.5, y as f64 + 0.5);
                    let g = (0.6 + 0.15 * (u * 0.37 + v * 0.11).sin() + 0.1 * (u * 0.07 - v * 0.29).cos()) as f32;
                    img.set(x, y, [g, g * 0.9, 0.5 * g, 1.0]);
                }
            }
        }
        Some(Arc::new(img))
    }
}

/// In front through the renderer: with In front on the cel the in-between of drawings 4 → 5 (the
/// cel at x 114, over the pole) shows the cel where they overlap; no flow is solved for it.
#[test]
fn in_front_reaches_the_synthesis() {
    let _t = turn();
    let (mut p, cid, id) = setup();
    let render = |p: &Project| {
        let cache = LayerCache::default();
        let mut r = Renderer::new(p, &PoleCels, RenderOpts::default());
        r.cache = Some(&cache);
        r.comp_frame(cid, FrameRate::new(48, 1).tick_of(9))
    };
    let plain = render(&p);
    let mut fixes = hold_on(4);
    fixes.list[0].behaviour = Behaviour::InFront;
    set_fixes(&mut p, cid, id, &fixes, None);
    let before = flow_fix::solved();
    let front = render(&p);
    assert_eq!(flow_fix::solved(), before, "In front solves no flow");
    let q = front.get(114, 60);
    assert!(q[2] > q[0], "the cel over the pole: {q:?} (without the fix {:?})", plain.get(114, 60));
    // Behind on the cel: the still pixels it passes over win where they meet it (the frame moves).
    fixes.list[0].behaviour = Behaviour::Behind;
    set_fixes(&mut p, cid, id, &fixes, None);
    let behind = render(&p);
    let changed: Vec<usize> = (0..behind.data.len()).filter(|i| behind.data[*i] != plain.data[*i]).collect();
    assert!(!changed.is_empty(), "the depth order reaches the synthesis");
    // Cel radius (32 px) + half-motion (6 px) + outline (2.5 px) + fail-safe tile (16 px) and
    // feather (6 px) span up to ~63 px (currently max_dx ≈ 53 px); outside [39..189] stays untouched.
    let max_dx = changed.iter().map(|i| ((i % 240) as f64 - 114.0).abs()).fold(0.0f64, f64::max);
    assert!(max_dx < 75.0, "only around the cel: max dx {max_dx}");
}
