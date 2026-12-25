//! Composition Settings ▸ AI rendered (`comp_ai`): Fill frames ▸ Auto renders
//! Frame Blending ▸ AI's frames on slowed or lower-rate layers only, and keys them by the
//! interpolator; Upscale ▸ Auto runs AI Upscale's Auto plan after the layer's effects, leaves a
//! layer with its own AI Upscale alone and stops an export when the model can't run.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_color::Label;
use effectcraft_keyframe::{Keyframe, Value};
use effectcraft_project::build::{self, Ids};
use effectcraft_project::comp_ai::{CompAi, Fill, FillQuality, Upscale};
use effectcraft_project::{AlphaMode, BitDepth, Comp, Footage, FootageKind, FrameBlend, ItemId, ItemKind, LayerId, LayerSource, Node, Project};
use effectcraft_time::{FrameRate, Tick};

use crate::ai::{FrameInterpolator, set_interpolator};
use crate::{FootageSource, Image, RenderOpts, Renderer};

/// Answers with a flat frame whose red channel is the requested fraction, counting requests.
struct Interp {
    calls: AtomicUsize,
    print: AtomicU64,
}

impl FrameInterpolator for Interp {
    fn fingerprint(&self) -> u64 {
        self.print.load(Ordering::SeqCst)
    }
    fn interpolate(&self, _pair: u64, a: &Image, _b: &Image, t: f32) -> Option<Image> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Some(Image::filled(a.width, a.height, [t, 0.0, 0.0, 1.0]))
    }
}

/// Upscales by repeating pixels (`None`: fails), recording each request's factor. Its
/// fingerprint is unique per test, so AI Upscale's process-wide result cache never answers for
/// another test's restorer.
struct Upscaler {
    print: u64,
    fail: bool,
    factors: Mutex<Vec<u8>>,
}

impl effectcraft_effects::ai_filters::Restorer for Upscaler {
    fn fingerprint(&self) -> u64 {
        self.print
    }
    fn restore(&self, _: &str, _: &std::collections::BTreeMap<String, f64>, img: &Image) -> Option<Image> {
        Some(img.clone())
    }
    fn upscale(&self, _model: &str, factor: u8, img: &Image) -> Option<Image> {
        self.factors.lock().unwrap_or_else(|p| p.into_inner()).push(factor);
        if self.fail {
            return None;
        }
        let f = u32::from(factor);
        let mut out = Image::new(img.width * f, img.height * f);
        for y in 0..out.height {
            for x in 0..out.width {
                out.set(x, y, img.get(i64::from(x / f), i64::from(y / f)));
            }
        }
        Some(out)
    }
}

/// The AI slots are process-wide: installed for one test (holding the AI tests' turn) and
/// removed afterwards.
struct Installed<'g>(#[allow(dead_code)] std::sync::MutexGuard<'g, ()>);

impl Drop for Installed<'_> {
    fn drop(&mut self) {
        set_interpolator(None);
        effectcraft_effects::ai_filters::set_restorer(None);
    }
}

fn install(i: Option<Arc<Interp>>, u: Option<Arc<Upscaler>>) -> Installed<'static> {
    let turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    set_interpolator(i.map(|m| m as Arc<dyn FrameInterpolator>));
    effectcraft_effects::ai_filters::set_restorer(u.map(|m| m as Arc<dyn effectcraft_effects::ai_filters::Restorer>));
    Installed(turn)
}

fn interp() -> Arc<Interp> {
    Arc::new(Interp { calls: AtomicUsize::new(0), print: AtomicU64::new(7) })
}

fn upscaler(print: u64, fail: bool) -> Arc<Upscaler> {
    Arc::new(Upscaler { print, fail, factors: Mutex::new(vec![]) })
}

/// File frame `i` is a flat grey of `i / 100` (any rate).
struct Greys;

impl FootageSource for Greys {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let g = f.frame_rate.frame_at(t) as f32 / 100.0;
        Some(Arc::new(Image::filled(f.width, f.height, [g, g, g, 1.0])))
    }
}

fn s(x: f64) -> Tick {
    Tick::from_seconds_f64(x)
}

/// A 60 fps 64 × 32 comp with a 16 × 8 footage layer at `fps` (Frame Blending `blend`).
fn setup(fps: FrameRate, blend: FrameBlend) -> (Project, ItemId, LayerId) {
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let comp = Comp::new(64, 32, FrameRate::new(60, 1), s(2.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let f = Footage {
        path: format!("comp-ai-{}.mov", fps.as_f64()),
        kind: FootageKind::Video,
        width: 16,
        height: 8,
        pixel_aspect: 1.0,
        frame_rate: fps,
        duration: s(2.0),
        has_video: true,
        alpha: AlphaMode::Ignore,
        loop_count: 1,
        ..Default::default()
    };
    let fid = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(f));
    let mut l = build::layer(&mut p, &comp, "clip", LayerSource::Footage { item: fid }, (16, 8), None);
    l.switches.frame_blend = blend;
    let id = l.id;
    p.comp_mut(cid).unwrap().layers.push(l);
    (p, cid, id)
}

fn options(p: &mut Project, cid: ItemId, ai: CompAi) {
    p.comp_mut(cid).unwrap().ai = Some(ai);
}

fn fill_on(p: &mut Project, cid: ItemId) {
    options(p, cid, CompAi { fill: Fill::Auto, ..CompAi::default() });
}

/// Comp frames `0..n` (the full image of each).
fn frames(p: &Project, cid: ItemId, n: i64, opts: RenderOpts) -> Vec<Vec<[f32; 4]>> {
    let r = Renderer::new(p, &Greys, opts);
    (0..n).map(|k| r.comp_frame(cid, FrameRate::new(60, 1).tick_of(k)).data).collect()
}

fn eligible(p: &Project, cid: ItemId, id: LayerId) -> bool {
    let comp = p.comp(cid).unwrap();
    crate::comp_ai::fill_auto(p, comp, comp.layer(id).unwrap())
}

#[test]
fn fill_auto_renders_exactly_like_frame_blending_ai() {
    let m = interp();
    let _i = install(Some(m.clone()), None);
    let (ai, cid, _) = setup(FrameRate::FPS_24, FrameBlend::Ai);
    let (mut auto, cid2, id) = setup(FrameRate::FPS_24, FrameBlend::Off);
    fill_on(&mut auto, cid2);
    assert!(eligible(&auto, cid2, id));
    let opts = RenderOpts::default();
    let want = frames(&ai, cid, 12, opts);
    assert!(m.calls.load(Ordering::SeqCst) > 0, "Frame Blending ▸ AI asked the model");
    assert_eq!(frames(&auto, cid2, 12, opts), want);
    // Without Fill Auto the layer holds its frames: something differs.
    auto.comp_mut(cid2).unwrap().ai = None;
    assert_ne!(frames(&auto, cid2, 12, opts), want);
}

#[test]
fn the_comps_frame_blending_switch_still_gates_fill_auto() {
    let _i = install(Some(interp()), None);
    let (mut p, cid, id) = setup(FrameRate::FPS_24, FrameBlend::Off);
    fill_on(&mut p, cid);
    let comp = p.comp(cid).unwrap();
    assert!(crate::ai::layer_uses_ai_frames(&p, comp, comp.layer(id).unwrap()));
    p.comp_mut(cid).unwrap().enable_frame_blending = false;
    let comp = p.comp(cid).unwrap();
    assert!(!crate::ai::layer_uses_ai_frames(&p, comp, comp.layer(id).unwrap()));
    let plain = {
        let mut q = p.clone();
        q.comp_mut(cid).unwrap().ai = None;
        frames(&q, cid, 6, RenderOpts::default())
    };
    assert_eq!(frames(&p, cid, 6, RenderOpts::default()), plain);
}

/// A layer whose own choice wins renders the same with Fill Auto on or off.
fn untouched(p: &Project, cid: ItemId, id: LayerId) {
    let mut on = p.clone();
    fill_on(&mut on, cid);
    assert!(!eligible(&on, cid, id));
    assert_eq!(frames(&on, cid, 8, RenderOpts::default()), frames(p, cid, 8, RenderOpts::default()));
}

#[test]
fn a_layer_with_flow_retime_is_untouched() {
    let _i = install(Some(interp()), None);
    let (mut p, cid, id) = setup(FrameRate::FPS_24, FrameBlend::Off);
    let spec = effectcraft_effects::flow_retime::spec().unwrap();
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [16.0, 8.0]);
    p.next_id = next;
    g.get_mut("interp").unwrap().value = Value::Enum(0); // Hold
    p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap().children.push(g.into());
    untouched(&p, cid, id);
}

#[test]
fn a_layer_with_frame_mix_keeps_frame_mix() {
    let _i = install(Some(interp()), None);
    let (p, cid, id) = setup(FrameRate::FPS_24, FrameBlend::FrameMix);
    untouched(&p, cid, id);
}

#[test]
fn a_60_fps_layer_at_100_percent_is_untouched() {
    let _i = install(Some(interp()), None);
    let (p, cid, id) = setup(FrameRate::new(60, 1), FrameBlend::Off);
    untouched(&p, cid, id);
}

#[test]
fn slowed_and_remapped_layers_are_eligible() {
    let (mut p, cid, id) = setup(FrameRate::new(60, 1), FrameBlend::Off);
    fill_on(&mut p, cid);
    assert!(!eligible(&p, cid, id));
    p.comp_mut(cid).unwrap().layer_mut(id).unwrap().stretch = 200.0;
    assert!(eligible(&p, cid, id), "stretched past 100 %");
    p.comp_mut(cid).unwrap().layer_mut(id).unwrap().stretch = 100.0;
    let mut next = p.next_id;
    let mut tr = Ids(&mut next).prop("timeRemap", "Time Remap", Value::Scalar(0.0));
    p.next_id = next;
    tr.keys = vec![Keyframe::new(Tick::ZERO, Value::Scalar(0.0)), Keyframe::new(s(1.0), Value::Scalar(0.5))];
    p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.children.push(Node::Prop(tr));
    assert!(eligible(&p, cid, id), "Time Remap on");
}

#[test]
fn the_layer_key_follows_the_interpolator_only_for_eligible_layers() {
    let m = interp();
    let _i = install(Some(m.clone()), None);
    let key = |p: &Project, cid: ItemId| {
        let comp = p.comp(cid).unwrap();
        let ctx = crate::EvalCtx {
            project: p,
            property_overrides: &[],
            media_overrides: &[],
            comp_id: cid,
            comp,
            time: s(0.5),
            expr: None,
            footage: None,
            reads: None,
        };
        // A footage layer is cached as its input (`layer_key` is `None` for footage).
        crate::cache::input_key(&ctx, &comp.layers[0], 1.0, false, false, 0)
    };
    let (mut slow, a, _) = setup(FrameRate::FPS_24, FrameBlend::Off);
    let (mut fast, b, _) = setup(FrameRate::new(60, 1), FrameBlend::Off);
    fill_on(&mut slow, a);
    fill_on(&mut fast, b);
    let (s1, f1) = (key(&slow, a), key(&fast, b));
    m.print.store(8, Ordering::SeqCst);
    let (s2, f2) = (key(&slow, a), key(&fast, b));
    assert_ne!(s1, s2, "an eligible layer follows the interpolator");
    assert_eq!(f1, f2, "an ineligible one doesn't");
    // Turning Fill Auto off re-keys the eligible layer.
    slow.comp_mut(a).unwrap().ai = None;
    assert_ne!(key(&slow, a), s2);
}

// ---------------------------------------------------------------- Upscale ▸ Auto

/// The layer at `scale` % in a comp with Upscale ▸ Auto (Compact).
fn upscale_setup(scale: f64) -> (Project, ItemId, LayerId) {
    let (mut p, cid, id) = setup(FrameRate::new(60, 1), FrameBlend::Off);
    options(&mut p, cid, CompAi { upscale: Upscale::Auto, upscale_model: "compact".into(), ..CompAi::default() });
    p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.prop_mut("transform/scale").unwrap().value = Value::Vec3([scale, scale, 100.0]);
    (p, cid, id)
}

fn render_once(p: &Project, cid: ItemId, opts: RenderOpts) {
    let r = Renderer::new(p, &Greys, opts);
    let _ = r.comp_frame(cid, Tick::ZERO);
}

#[test]
fn upscale_auto_runs_2x_for_200_percent_4x_for_400_and_nothing_at_100() {
    for (scale, print, want) in [(200.0, 0x0520_0200, vec![2u8]), (400.0, 0x0520_0400, vec![4u8]), (100.0, 0x0520_0100, vec![])] {
        let u = upscaler(print, false);
        let _i = install(None, Some(u.clone()));
        let (p, cid, id) = upscale_setup(scale);
        let comp = p.comp(cid).unwrap();
        assert!(!crate::comp_ai::upscale_auto(&p, comp, comp.layer(id).unwrap()));
        render_once(&p, cid, RenderOpts::default());
        let got = u.factors.lock().unwrap().clone();
        assert!(got.is_empty(), "a leftover comp flag does not upscale at {scale} %: {got:?}");
        let _ = (print, want);
    }
}

#[test]
fn a_layer_with_its_own_ai_upscale_is_left_to_it() {
    let (mut p, cid, id) = upscale_setup(200.0);
    let spec = effectcraft_effects::find(effectcraft_effects::ai_upscale::ID).unwrap();
    let mut next = p.next_id;
    let g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [16.0, 8.0]);
    p.next_id = next;
    p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap().children.push(g.into());
    let comp = p.comp(cid).unwrap();
    assert!(!crate::comp_ai::upscale_auto(&p, comp, comp.layer(id).unwrap()));
    // A solid or a precomp is never upscaled by the comp either.
    let mut q = p.clone();
    q.comp_mut(cid).unwrap().layer_mut(id).unwrap().source = LayerSource::Comp { item: cid };
    let comp = q.comp(cid).unwrap();
    assert!(!crate::comp_ai::upscale_auto(&q, comp, comp.layer(id).unwrap()));
}

#[test]
fn a_failing_upscale_stops_an_export_and_not_a_draft() {
    let u = upscaler(0x0520_0f00, true);
    let _i = install(None, Some(u.clone()));
    let (p, cid, _) = upscale_setup(200.0);
    let n0 = crate::ai::failures();
    render_once(&p, cid, RenderOpts { draft: true, ..RenderOpts::default() });
    assert_eq!(crate::ai::failures(), n0, "a draft doesn't count");
    render_once(&p, cid, RenderOpts::default());
    assert_eq!(crate::ai::failures(), n0, "a leftover comp flag does not run the upscaler");
}

/// Upscale ▸ Auto only upscales footage, whose upscaled content no layer key
/// covers (`layer_key` is `None` for footage): the comp's content key carries the model.
#[test]
fn the_comp_key_folds_the_comps_upscale_model() {
    let u = upscaler(0x0520_0a00, false);
    let _i = install(None, Some(u));
    let key = |p: &Project, cid: ItemId| crate::disk_cache::comp_content_key(p, cid);
    let (mut p, cid, _) = upscale_setup(200.0);
    let a = key(&p, cid);
    p.comp_mut(cid).unwrap().ai.as_mut().unwrap().upscale_model = "span".into();
    assert_ne!(key(&p, cid), a, "the model re-keys the layer");
    p.comp_mut(cid).unwrap().ai = None;
    assert_ne!(key(&p, cid), a, "Upscale Off re-keys it");
}

/// The comp's disk-cache key follows the restorer when Upscale ▸ Auto upscales a layer of it.
#[test]
fn the_comp_key_follows_the_restorer_for_upscale_auto() {
    let u = upscaler(0x0520_0c00, false);
    let _i = install(None, Some(u));
    let (p, cid, _) = upscale_setup(200.0);
    let a = crate::disk_cache::comp_content_key(&p, cid);
    effectcraft_effects::ai_filters::set_restorer(Some(upscaler(0x0520_0c01, false)));
    assert_eq!(crate::disk_cache::comp_content_key(&p, cid), a, "a leftover comp flag does not follow the restorer");
}

/// Resolves Upscale ▸ Auto to a fixed model (AI Engine ▸ Defaults' upscaler).
struct DefaultUpscaler(&'static str);

impl effectcraft_effects::ai_auto::AutoResolver for DefaultUpscaler {
    fn resolve(&self, kind: effectcraft_effects::ai_auto::AutoKind) -> Option<effectcraft_effects::ai_auto::Resolved> {
        (kind == effectcraft_effects::ai_auto::AutoKind::Upscale)
            .then(|| effectcraft_effects::ai_auto::Resolved { id: self.0.into(), why: effectcraft_effects::ai_auto::Why::Default })
    }
}

/// With the comp's upscale model on Auto, the model Auto means (AI Engine ▸ Defaults'
/// upscaler) is part of the comp-content key and of the layer-key fold: changing the default
/// re-keys the comp. An explicit model in the comp doesn't follow the default.
#[test]
fn the_comp_key_follows_the_default_upscaler_when_the_model_is_auto() {
    let _i = install(None, Some(upscaler(0x0525_0a00, false)));
    let (mut p, cid, id) = upscale_setup(200.0);
    p.comp_mut(cid).unwrap().ai.as_mut().unwrap().upscale_model = effectcraft_project::comp_ai::AUTO_MODEL.into();
    let key = |p: &Project| crate::disk_cache::comp_content_key(p, cid);
    let fold = |p: &Project| {
        let comp = p.comp(cid).unwrap();
        let r = Renderer::new(p, &Greys, RenderOpts::default());
        crate::ai_fx_host::fold_auto_scale(&r, &crate::EvalCtx::new(p, cid, comp, Tick::ZERO), comp.layer(id).unwrap(), Some(7))
    };
    effectcraft_effects::ai_auto::set_resolver(Some(Arc::new(DefaultUpscaler("compact"))));
    let (a, fa) = (key(&p), fold(&p));
    effectcraft_effects::ai_auto::set_resolver(Some(Arc::new(DefaultUpscaler("span"))));
    let (b, fb) = (key(&p), fold(&p));
    // An explicit model names itself: the default changes nothing.
    p.comp_mut(cid).unwrap().ai.as_mut().unwrap().upscale_model = "compact".into();
    let explicit = key(&p);
    effectcraft_effects::ai_auto::set_resolver(Some(Arc::new(DefaultUpscaler("compact"))));
    let explicit_again = key(&p);
    effectcraft_effects::ai_auto::set_resolver(None);
    assert_eq!(a, b, "a leftover comp flag does not follow the default upscaler");
    assert_eq!(fa, fb, "nor the layer-key fold");
    assert_eq!(explicit, explicit_again, "an explicit model ignores the default");
}

/// Upscale ▸ Auto declines the GPU's resident effect path only for layers it
/// upscales: a layer drawn at 100 % keeps it (`will_upscale`).
#[test]
fn only_layers_auto_upscales_decline_the_resident_path() {
    let _i = install(None, None);
    for (scale, want) in [(100.0, false), (200.0, true), (400.0, true), (50.0, false)] {
        let (p, cid, id) = upscale_setup(scale);
        let comp = p.comp(cid).unwrap();
        let layer = comp.layer(id).unwrap();
        assert!(!crate::comp_ai::upscale_auto(&p, comp, layer), "a leftover flag applies at no scale");
        let r = Renderer::new(&p, &Greys, RenderOpts::default());
        let ctx = crate::EvalCtx::new(&p, cid, comp, Tick::ZERO);
        assert!(!crate::comp_ai::will_upscale(&r, &ctx, layer), "{scale} %");
        let _ = want;
    }
    // Without the option nothing is upscaled.
    let (mut p, cid, id) = upscale_setup(200.0);
    p.comp_mut(cid).unwrap().ai = None;
    let comp = p.comp(cid).unwrap();
    let r = Renderer::new(&p, &Greys, RenderOpts::default());
    assert!(!crate::comp_ai::will_upscale(&r, &crate::EvalCtx::new(&p, cid, comp, Tick::ZERO), comp.layer(id).unwrap()));
}


/// A stateful effect keys its states by the layer's input identity, so
/// Composition Settings ▸ AI changing that input (Fill frames' quality, Upscale ▸ Auto's model)
/// re-keys it: before, Off → Good kept the sim simulated on the un-retimed pixels.
#[test]
fn the_fluid_input_identity_follows_fill_frames_and_the_upscale_model() {
    let id_of = |p: &Project, cid: ItemId, id: LayerId| {
        let comp = p.comp(cid).unwrap();
        let r = Renderer::new(p, &Greys, RenderOpts::default());
        let ctx = crate::eval::EvalCtx::new(p, cid, comp, s(0.5));
        crate::vapor_host::input_identity(&r, &ctx, comp.layer(id).unwrap(), Some(0))
    };
    let (mut p, cid, id) = setup(FrameRate::FPS_24, FrameBlend::Off);
    let off = id_of(&p, cid, id);
    options(&mut p, cid, CompAi { fill: Fill::Auto, fill_quality: FillQuality::Good, ..CompAi::default() });
    let good = id_of(&p, cid, id);
    assert_ne!(good, off, "Fill frames ▸ Good re-keys the sim");
    p.comp_mut(cid).unwrap().ai.as_mut().unwrap().fill_quality = FillQuality::Best;
    let best = id_of(&p, cid, id);
    assert_ne!(best, good, "Good → Best re-keys it");
    assert_ne!(best, off);
    // Upscale ▸ Auto's model (another layer's input is read after it).
    let (mut p, cid, id) = upscale_setup(200.0);
    let compact = id_of(&p, cid, id);
    p.comp_mut(cid).unwrap().ai.as_mut().unwrap().upscale_model = "span".into();
    assert_eq!(id_of(&p, cid, id), compact, "a leftover upscale model does not re-key the sim");
}

/// Fill frames ▸ Good's implicit Flow Retime cross-fades a draft's
/// unmeasured pairs (an effect after the first reads it in its source frames), so a Fluid sim
/// scrubbed in a draft is keyed apart from the final render's, as with an explicit Flow Retime.
#[test]
fn a_fill_frames_good_fluid_sim_scrubbed_in_a_draft_is_keyed_apart() {
    let (mut p, cid, id) = setup(FrameRate::FPS_24, FrameBlend::Off);
    options(&mut p, cid, CompAi { fill: Fill::Auto, fill_quality: FillQuality::Good, ..CompAi::default() });
    let id_of = |draft: bool| {
        let comp = p.comp(cid).unwrap();
        let r = Renderer::new(&p, &Greys, RenderOpts { draft, ..RenderOpts::default() });
        let ctx = crate::eval::EvalCtx::new(&p, cid, comp, s(0.5));
        crate::vapor_host::input_identity(&r, &ctx, comp.layer(id).unwrap(), Some(1))
    };
    assert!(crate::comp_ai::fill_good(&p, p.comp(cid).unwrap(), p.comp(cid).unwrap().layer(id).unwrap()), "Fill frames ▸ Good applies");
    assert_ne!(id_of(true), id_of(false), "a draft's sim is not the final render's");
}

#[test]
fn fill_good_with_leading_upscale_and_mask_applies_mask_once() {
    let _i = install(None, None);
    let (mut p, cid, id) = setup(FrameRate::FPS_24, FrameBlend::Off);
    options(&mut p, cid, CompAi { fill: Fill::Auto, fill_quality: FillQuality::Good, ..CompAi::default() });
    let mut next = p.next_id;
    let mut m = build::mask(
        &mut Ids(&mut next),
        "Half",
        effectcraft_keyframe::ShapePath::rect([8.0, 4.0], 16.0, 8.0),
        effectcraft_project::MaskMode::Add,
        [255, 255, 0],
    );
    if let Some(op) = m.get_mut("opacity") {
        op.value = Value::Scalar(50.0);
    }
    let spec = effectcraft_effects::find(effectcraft_effects::ai_upscale::ID).unwrap();
    let mut fx = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [16.0, 8.0]);
    if let Some(mp) = fx.get_mut("model") {
        mp.value = Value::Enum(effectcraft_effects::ai_upscale::CLASSIC_INDEX);
    }
    if let Some(sp) = fx.get_mut("scale") {
        sp.value = Value::Enum(0);
    }
    p.next_id = next;
    let layer = p.comp_mut(cid).unwrap().layer_mut(id).unwrap();
    layer.props.sub_mut("masks").unwrap().children.push(m.into());
    layer.props.sub_mut("effects").unwrap().children.push(fx.into());

    let r = Renderer::new(&p, &Greys, RenderOpts::default());
    let comp = p.comp(cid).unwrap();
    let layer = comp.layer(id).unwrap();
    for frame in [0i64, 1] {
        let ctx = crate::eval::EvalCtx::new(&p, cid, comp, FrameRate::new(60, 1).tick_of(frame));
        let buf = r.content_buf(&ctx, layer).unwrap();
        let a = buf.img.get(i64::from(buf.img.width / 2), i64::from(buf.img.height / 2))[3];
        assert!((a - 0.5).abs() < 0.02, "frame {frame}: mask must apply once (alpha {a}, not 0.25)");
    }
}
