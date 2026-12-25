//! Flow Retime's host frame access (`flow_host`):
//! the shared AI in-between, forced source positions and the effect host's methods.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use effectcraft_color::Label;
use effectcraft_effects::flow_retime::{self, InbetweenOpts};
use effectcraft_effects::{Buf, EffectHost};
use effectcraft_keyframe::{Keyframe, Value};
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{
    AlphaMode, BitDepth, Comp, DedupMap, Footage, FootageKind, FrameBlend, GroupKind, ItemId, ItemKind, Layer, LayerId, LayerSource, Node, Project, PropGroup,
    Proxy, Solid,
};
use effectcraft_time::{FrameRate, Tick};

use crate::ai::{FrameInterpolator, InterpOpts, set_interpolator};
use crate::eval::EvalCtx;
use crate::{FloatCurve, FootageSource, FxHost, Image, LayerCache, RenderOpts, Renderer};

/// Answers with a flat frame whose red channel is the requested fraction (or fails), counting
/// requests. `models`: a request's model changes its identity.
struct Mock {
    calls: AtomicUsize,
    print: AtomicU64,
    fail: bool,
    models: bool,
}

impl Mock {
    fn new(fail: bool, models: bool) -> Arc<Mock> {
        Arc::new(Mock { calls: AtomicUsize::new(0), print: AtomicU64::new(5), fail, models })
    }
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl FrameInterpolator for Mock {
    fn fingerprint(&self) -> u64 {
        self.print.load(Ordering::SeqCst)
    }
    fn identity_with(&self, opts: &InterpOpts) -> u64 {
        match (&opts.model, self.models) {
            (Some(m), true) => self.identity() ^ (m.len() as u64).wrapping_mul(0x9e37_79b9),
            _ => self.identity(),
        }
    }
    fn interpolate(&self, _pair: u64, a: &Image, _b: &Image, t: f32) -> Option<Image> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        (!self.fail).then(|| Image::filled(a.width, a.height, [t, 0.0, 0.0, 1.0]))
    }
}

/// The interpolator is process-wide: installed for one test (holding the AI tests' turn) and
/// removed afterwards.
struct Installed<'g>(#[allow(dead_code)] std::sync::MutexGuard<'g, ()>);

impl Drop for Installed<'_> {
    fn drop(&mut self) {
        set_interpolator(None);
    }
}

fn install(m: Option<Arc<Mock>>) -> Installed<'static> {
    let turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    set_interpolator(m.map(|m| m as Arc<dyn FrameInterpolator>));
    Installed(turn)
}

/// File frame `i` is a flat grey of `i / 10` (any rate).
struct Greys;

impl FootageSource for Greys {
    fn frame(&self, _: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let g = f.frame_rate.frame_at(t) as f32 / 10.0;
        Some(Arc::new(Image::filled(f.width, f.height, [g, g, g, 1.0])))
    }
}

fn s(x: f64) -> Tick {
    Tick::from_seconds_f64(x)
}

fn clip(path: &str, rate: FrameRate) -> Footage {
    Footage {
        path: path.into(),
        kind: FootageKind::Video,
        width: 16,
        height: 8,
        pixel_aspect: 1.0,
        frame_rate: rate,
        duration: s(2.0),
        has_video: true,
        alpha: AlphaMode::Ignore,
        loop_count: 1,
        ..Default::default()
    }
}

/// A 30 fps comp with a 24 fps footage layer (`blend` its Frame Blending switch).
fn setup(blend: FrameBlend) -> (Project, ItemId, ItemId, LayerId) {
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let comp = Comp::new(16, 8, FrameRate::FPS_30, s(2.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let fid = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(clip("flow-host-clip.mov", FrameRate::FPS_24)));
    let mut l = build::layer(&mut p, &comp, "clip", LayerSource::Footage { item: fid }, (16, 8), None);
    l.switches.frame_blend = blend;
    let id = l.id;
    p.comp_mut(cid).unwrap().layers.push(l);
    (p, cid, fid, id)
}

fn layer(p: &Project, cid: ItemId, id: LayerId) -> &Layer {
    p.comp(cid).unwrap().layer(id).unwrap()
}

fn host<'r, 'a, 'c>(r: &'r Renderer<'a>, ctx: &'c EvalCtx<'a>, l: &'c Layer) -> FxHost<'r, 'a, 'c> {
    FxHost { r, ctx, layer: l, origin: [0.0; 2], index: Default::default(), stash: Default::default(), original: None }
}

fn red(b: &Buf) -> f32 {
    b.img.get(i64::from(b.img.width / 2), i64::from(b.img.height / 2))[0]
}

fn same(a: &Buf, b: &Buf) -> bool {
    a.img.width == b.img.width && a.img.height == b.img.height && a.img.data == b.img.data && a.offset == b.offset && a.scale == b.scale
}

/// The key `blend_key` gave an AI frame in earlier versions (its formula, written out).
fn pinned_blend_key(item: ItemId, ia: i64, ib: i64, w: f64, f: &Footage, float: FloatCurve, identity: u64) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (0x00f8_a3e5_u64, item, ia, ib, (w as f32).to_bits(), FrameBlend::Ai as u8, f.frame_rate.num, f.frame_rate.den, &f.path, float).hash(&mut h);
    // Upstream #3184 adds the sequence's files (the keys moved with that merge).
    f.sequence.hash(&mut h);
    // upstream's blend key also holds the alpha interpretation (and a Cineon
    // conversion, which this footage doesn't have): the keys moved once with the merge.
    (f.alpha as u8).hash(&mut h);
    if f.alpha == effectcraft_project::AlphaMode::Premultiplied {
        f.premul_color.map(f32::to_bits).hash(&mut h);
    }
    assert!(!f.cineon_applies());
    identity.hash(&mut h);
    0x00a1_3e16_0064_u64.hash(&mut h);
    h.finish()
}

#[test]
fn default_options_keep_todays_keys() {
    let m = Mock::new(false, true);
    let _ai = install(Some(m.clone()));
    let f = clip("keys.mov", FrameRate::FPS_24);
    let (item, float) = (ItemId(7), FloatCurve::Srgb);
    for (ia, ib, w) in [(0, 1, 51.0 / 64.0), (12, 13, 0.5), (3, 7, 1.0 / 64.0)] {
        let today = pinned_blend_key(item, ia, ib, w, &f, float, 5);
        assert_eq!(crate::blend_key(item, ia, ib, w, FrameBlend::Ai, &f, float), today);
        assert_eq!(crate::flow_host::ai_key(item, ia, ib, w, &f, float, &InterpOpts::default()), today, "the AI Engine's options keep the key");
        // A cut guard the mock ignores makes the same pixels: the same key.
        let guard = InterpOpts { cut_guard: Some(false), ..Default::default() };
        assert_eq!(crate::flow_host::ai_key(item, ia, ib, w, &f, float, &guard), today);
        // Another model makes other pixels: another key.
        let model = InterpOpts { model: Some("rife-anime".into()), ..Default::default() };
        assert_ne!(crate::flow_host::ai_key(item, ia, ib, w, &f, float, &model), today);
    }
}

#[test]
fn frame_blend_ai_pixels_are_unchanged() {
    let m = Mock::new(false, false);
    let _ai = install(Some(m.clone()));
    let (mut p, cid, fid, id) = setup(FrameBlend::Ai);
    // A Time Remap curve (as Stretch to Playhead leaves it): source 0 → 1.37 s over 1 s.
    let mut next = p.next_id;
    let mut tr = Ids(&mut next).prop("timeRemap", "Time Remap", Value::Scalar(0.0));
    p.next_id = next;
    tr.keys = vec![Keyframe::new(Tick::ZERO, Value::Scalar(0.0)), Keyframe::new(s(1.0), Value::Scalar(1.37))];
    p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.children.push(Node::Prop(tr));
    let ItemKind::Footage(f) = &p.item(fid).unwrap().kind else { panic!() };
    let cache = LayerCache::default();
    for k in [1, 4, 7, 11, 17] {
        let t = FrameRate::FPS_30.tick_of(k);
        let comp = p.comp(cid).unwrap();
        let st = EvalCtx::new(&p, cid, comp, t).source_time(layer(&p, cid, id));
        let (i, w) = crate::footage_position(f, st);
        let w = crate::ai_weight(w);
        let want = if w <= 0.0 {
            i as f32 / 10.0
        } else if w >= 1.0 {
            (i + 1) as f32 / 10.0
        } else {
            w as f32
        };
        let mut r = Renderer::new(&p, &Greys, RenderOpts::default());
        r.cache = Some(&cache);
        let first = r.comp_frame(cid, t);
        let again = r.comp_frame(cid, t);
        assert!((first.get(8, 4)[0] - want).abs() < 1e-4, "comp frame {k}: {} vs {want}", first.get(8, 4)[0]);
        assert_eq!(first.data, again.data, "comp frame {k}: the cached frame is the frame made");
    }
}

#[test]
fn forced_frame_never_uses_the_plain_key() {
    let _ai = install(None);
    let (p, cid, _, id) = setup(FrameBlend::Off);
    let cache = LayerCache::default();
    let mut r = Renderer::new(&p, &Greys, RenderOpts::default());
    r.cache = Some(&cache);
    let comp = p.comp(cid).unwrap();
    // Comp frame 10 = source frame 8.
    let ctx = EvalCtx::new(&p, cid, comp, FrameRate::FPS_30.tick_of(10));
    let l = layer(&p, cid, id);
    assert!((red(&r.layer_input(&ctx, l, 0).unwrap()) - 0.8).abs() < 1e-5);
    let h = host(&r, &ctx, l);
    assert!((red(&h.self_frame(3, 0).unwrap()) - 0.3).abs() < 1e-5);
    assert!((red(&r.layer_input(&ctx, l, 0).unwrap()) - 0.8).abs() < 1e-5, "the plain key still holds the frame shown");
    assert!((red(&h.self_frame(3, 0).unwrap()) - 0.3).abs() < 1e-5);
    assert!((red(&h.self_frame(5, 0).unwrap()) - 0.5).abs() < 1e-5, "each forced frame has its own key");
}

#[test]
fn pair_equals_frame_blend_ai() {
    let m = Mock::new(false, false);
    let _ai = install(Some(m.clone()));
    let (p, cid, _, id) = setup(FrameBlend::Ai);
    let comp = p.comp(cid).unwrap();
    for scale in [1.0, 0.5] {
        let cache = LayerCache::default();
        let mut r = Renderer::new(&p, &Greys, RenderOpts { scale, ..RenderOpts::default() });
        r.cache = Some(&cache);
        // Comp frame 1 = source frame 0.8 (the in-between at 51/64).
        let ctx = EvalCtx::new(&p, cid, comp, FrameRate::FPS_30.tick_of(1));
        let l = layer(&p, cid, id);
        let calls = m.calls();
        let blended = r.layer_input(&ctx, l, 0).unwrap();
        let pair = host(&r, &ctx, l).ai_inbetween(0, 1, 0.8, &InbetweenOpts::default()).unwrap();
        assert!((red(&blended) - 51.0 / 64.0).abs() < 1e-5, "scale {scale}");
        assert!(same(&blended, &pair), "scale {scale}: Pair{{0, 1, 0.8}} is Frame Blending ▸ AI's frame");
        assert_eq!(m.calls() - calls, 1, "scale {scale}: one in-between, shared through the blend cache");
    }

    // A precomp: a 24 fps nested comp in a 48 fps comp (comp frame 1 = nested frame 0.5).
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let mut inner = Comp::new(16, 8, FrameRate::FPS_24, s(2.0));
    let fid = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(clip("flow-host-nested.mov", FrameRate::FPS_24)));
    let fl = build::layer(&mut p, &inner, "clip", LayerSource::Footage { item: fid }, (16, 8), None);
    inner.layers.push(fl);
    let iid = p.add_item("Inner", Label::Sandstone, None, ItemKind::Comp(inner.into()));
    let outer = Comp::new(16, 8, FrameRate::new(48, 1), s(2.0));
    let mut pl = build::layer(&mut p, &outer, "Inner", LayerSource::Comp { item: iid }, (16, 8), None);
    pl.switches.frame_blend = FrameBlend::Ai;
    let pid = pl.id;
    let mut outer = outer;
    outer.layers.push(pl);
    let oid = p.add_item("Outer", Label::Sandstone, None, ItemKind::Comp(outer.into()));
    let r = Renderer::new(&p, &Greys, RenderOpts::default());
    let ctx = EvalCtx::new(&p, oid, p.comp(oid).unwrap(), FrameRate::new(48, 1).tick_of(1));
    let l = layer(&p, oid, pid);
    let blended = r.layer_input(&ctx, l, 0).unwrap();
    let pair = host(&r, &ctx, l).ai_inbetween(0, 1, 0.5, &InbetweenOpts::default()).unwrap();
    assert!((red(&blended) - 0.5).abs() < 1e-5);
    assert!(same(&blended, &pair), "a precomp's Pair is its Frame Blending ▸ AI frame");
    let sp = host(&r, &ctx, l).source_position(ctx.time.seconds()).unwrap();
    assert!(sp.precomp && (sp.frame - 0.5).abs() < 1e-9 && (sp.rate - 24.0).abs() < 1e-9 && sp.frames == 48, "{sp:?}");
    assert!((red(&host(&r, &ctx, l).self_frame(1, 0).unwrap()) - 0.1).abs() < 1e-5, "nested frame 1 shows file frame 1");
}

/// `source_position(t).frame` is where the layer's timing lands at layer time `t`.
fn positions_follow_the_source_time(p: &Project, cid: ItemId, id: LayerId) {
    let r = Renderer::new(p, &Greys, RenderOpts::default());
    let comp = p.comp(cid).unwrap();
    let l = layer(p, cid, id);
    let LayerSource::Footage { item } = l.source else { panic!() };
    let ItemKind::Footage(f) = &p.item(item).unwrap().kind else { panic!() };
    let ctx = EvalCtx::new(p, cid, comp, Tick::ZERO);
    let h = host(&r, &ctx, l);
    for k in 0..10 {
        let lt = 0.013 + k as f64 * 0.093;
        let st = ctx.at(l.comp_time(s(lt))).source_time(l);
        let (i, w) = crate::footage_position(f, st);
        let sp = h.source_position(lt).unwrap();
        assert!((sp.frame - (i as f64 + w)).abs() < 1e-9, "layer time {lt}: {sp:?} vs {i} + {w}");
        assert!((sp.rate - 24.0).abs() < 1e-9 && sp.frames == 48 && !sp.precomp, "{sp:?}");
    }
}

#[test]
fn positions_follow_stretch_and_time_remap() {
    let _ai = install(None);
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    p.comp_mut(cid).unwrap().layer_mut(id).unwrap().stretch = 50.0;
    positions_follow_the_source_time(&p, cid, id);
    // Retimed through Time Remap keys (what Layer ▸ Time ▸ Stretch to Playhead writes).
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    let mut next = p.next_id;
    let mut tr = Ids(&mut next).prop("timeRemap", "Time Remap", Value::Scalar(0.0));
    p.next_id = next;
    tr.keys = vec![Keyframe::new(Tick::ZERO, Value::Scalar(0.0)), Keyframe::new(s(1.5), Value::Scalar(0.6))];
    p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.children.push(Node::Prop(tr));
    positions_follow_the_source_time(&p, cid, id);
}

#[test]
fn a_proxy_reports_its_own_identity_and_rate() {
    let _ai = install(None);
    let (mut p, cid, fid, id) = setup(FrameBlend::Off);
    let at = |p: &Project| {
        let r = Renderer::new(p, &Greys, RenderOpts::default());
        let ctx = EvalCtx::new(p, cid, p.comp(cid).unwrap(), Tick::ZERO);
        host(&r, &ctx, layer(p, cid, id)).source_position(0.5).unwrap()
    };
    let plain = at(&p);
    p.item_mut(fid).unwrap().proxy = Some(Box::new(Proxy { footage: clip("flow-host-proxy.mov", FrameRate::new(12, 1)), enabled: true }));
    let proxied = at(&p);
    assert_ne!(proxied.id, plain.id, "the proxy is what is decoded");
    assert!((proxied.rate - 12.0).abs() < 1e-9 && (proxied.frame - 6.0).abs() < 1e-9 && proxied.frames == 24, "{proxied:?}");
    p.item_mut(fid).unwrap().proxy.as_mut().unwrap().enabled = false;
    assert_eq!(at(&p), plain, "Use Proxy off: the footage again");
}

#[test]
fn cadence_maps_report_virtual_frames() {
    let _ai = install(None);
    // Kept drawings played back to back: virtual frame k shows file frame kept[k].
    let (mut p, cid, fid, id) = setup(FrameBlend::Off);
    let kept = vec![0, 3, 5, 9];
    let ItemKind::Footage(f) = &mut p.item_mut(fid).unwrap().kind else { panic!() };
    f.dedup = Some(DedupMap { kept: kept.clone(), total: 48, ..Default::default() });
    let r = Renderer::new(&p, &Greys, RenderOpts::default());
    let ctx = EvalCtx::new(&p, cid, p.comp(cid).unwrap(), Tick::ZERO);
    let h = host(&r, &ctx, layer(&p, cid, id));
    let sp = h.source_position(2.0 / 24.0).unwrap();
    assert!((sp.frame - 2.0).abs() < 1e-9 && sp.frames == kept.len() as i64, "{sp:?}");
    for (k, file) in kept.iter().enumerate() {
        let got = red(&h.self_frame(k as i64, 0).unwrap());
        assert!((got - *file as f32 / 10.0).abs() < 1e-5, "virtual frame {k}: {got}");
    }

    // A timed map keeps the file's timing: file frame 5 lies halfway from drawing 2 (file 4) to
    // drawing 3 (file 6).
    let (mut p, cid, fid, id) = setup(FrameBlend::Off);
    let ItemKind::Footage(f) = &mut p.item_mut(fid).unwrap().kind else { panic!() };
    f.dedup = Some(DedupMap { kept: (0..24).map(|k| k * 2).collect(), total: 48, timed: true, ..Default::default() });
    let r = Renderer::new(&p, &Greys, RenderOpts::default());
    let ctx = EvalCtx::new(&p, cid, p.comp(cid).unwrap(), Tick::ZERO);
    let h = host(&r, &ctx, layer(&p, cid, id));
    let sp = h.source_position(5.0 / 24.0).unwrap();
    assert!((sp.frame - 2.5).abs() < 1e-9 && sp.frames == 24, "{sp:?}");
    assert!((red(&h.self_frame(3, 0).unwrap()) - 0.6).abs() < 1e-5);
}

#[test]
fn solids_have_no_source_position() {
    let _ai = install(None);
    let (mut p, cid, _, id) = setup(FrameBlend::Off);
    let comp = p.comp(cid).unwrap().clone();
    let sid = p.add_item("S", Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.0, 0.0], width: 16, height: 8, pixel_aspect: 1.0 }));
    let sl = build::layer(&mut p, &comp, "S", LayerSource::Solid { item: sid }, (16, 8), None);
    let solid = sl.id;
    p.comp_mut(cid).unwrap().layers.push(sl);
    let r = Renderer::new(&p, &Greys, RenderOpts::default());
    let ctx = EvalCtx::new(&p, cid, p.comp(cid).unwrap(), Tick::ZERO);
    let h = host(&r, &ctx, layer(&p, cid, solid));
    assert!(h.source_position(0.5).is_none() && h.self_frame(1, 0).is_none() && h.ai_inbetween(0, 1, 0.5, &InbetweenOpts::default()).is_none());
    assert!(host(&r, &ctx, layer(&p, cid, id)).source_position(0.5).is_some());
}

#[test]
fn holds_make_no_request() {
    let m = Mock::new(false, false);
    let _ai = install(Some(m.clone()));
    let (p, cid, _, id) = setup(FrameBlend::Off);
    let r = Renderer::new(&p, &Greys, RenderOpts::default());
    let ctx = EvalCtx::new(&p, cid, p.comp(cid).unwrap(), Tick::ZERO);
    let h = host(&r, &ctx, layer(&p, cid, id));
    let opts = InbetweenOpts::default();
    assert!((red(&h.ai_inbetween(3, 4, 0.0, &opts).unwrap()) - 0.3).abs() < 1e-5);
    assert!((red(&h.ai_inbetween(3, 4, 1.0, &opts).unwrap()) - 0.4).abs() < 1e-5);
    assert!((red(&h.ai_inbetween(3, 4, 1e-7, &opts).unwrap()) - 0.3).abs() < 1e-5);
    assert_eq!(m.calls(), 0, "a hold is that frame: no request");
    assert!((red(&h.ai_inbetween(3, 4, 0.5, &opts).unwrap()) - 0.5).abs() < 1e-5);
    assert_eq!(m.calls(), 1);
    // A failed in-between holds the nearer frame.
    let failing = Mock::new(true, false);
    set_interpolator(Some(failing.clone()));
    assert!((red(&h.ai_inbetween(3, 4, 0.25, &opts).unwrap()) - 0.3).abs() < 1e-5);
    assert!((red(&h.ai_inbetween(3, 4, 0.75, &opts).unwrap()) - 0.4).abs() < 1e-5);
    assert_eq!(failing.calls(), 2);
}

/// A Flow Retime effect group (no parameters: the keys only look for the id).
fn flow_group(uid: u64) -> PropGroup {
    let mut g = PropGroup::new(uid, flow_retime::ID, "Flow Retime");
    g.kind = GroupKind::Effect { effect: flow_retime::ID.into() };
    g
}

#[test]
fn cache_keys_follow_the_interpolator_for_flow_retime() {
    let m = Mock::new(false, false);
    let _ai = install(Some(m.clone()));
    let mut p = Project::default();
    let inner = Comp::new(16, 8, FrameRate::FPS_24, s(2.0));
    let sid = p.add_item("S", Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.0, 0.0], width: 16, height: 8, pixel_aspect: 1.0 }));
    let mut sl = build::layer(&mut p, &inner, "S", LayerSource::Solid { item: sid }, (16, 8), None);
    sl.props.sub_mut("effects").unwrap().children.push(flow_group(9_460_001).into());
    let sl_id = sl.id;
    let mut inner = inner;
    inner.layers.push(sl);
    let iid = p.add_item("Inner", Label::Sandstone, None, ItemKind::Comp(inner.into()));
    let mut outer = Comp::new(16, 8, FrameRate::FPS_24, s(2.0));
    let pl = build::layer(&mut p, &outer, "Inner", LayerSource::Comp { item: iid }, (16, 8), None);
    outer.layers.push(pl);
    let oid = p.add_item("Outer", Label::Sandstone, None, ItemKind::Comp(outer.into()));
    let keys = |p: &Project| {
        let ctx = EvalCtx::new(p, iid, p.comp(iid).unwrap(), s(0.5));
        let l = p.comp(iid).unwrap().layer(sl_id).unwrap();
        (crate::cache::layer_key(&ctx, l, 1.0, false, false), crate::disk_cache::comp_content_key(p, oid))
    };
    let before = keys(&p);
    assert!(before.0.is_some());
    m.print.store(6, Ordering::SeqCst);
    let after = keys(&p);
    assert_ne!(after.0, before.0, "the layer key follows the interpolator");
    assert_ne!(after.1, before.1, "so does the disk-cache key of a comp nesting it");
    assert!(crate::ai::layer_uses_ai_frames(&p, p.comp(iid).unwrap(), p.comp(iid).unwrap().layer(sl_id).unwrap()));

    // A disabled Flow Retime, or the layer's effects off: no AI frames.
    for off in [true, false] {
        let mut q = p.clone();
        let l = q.comp_mut(iid).unwrap().layer_mut(sl_id).unwrap();
        if off {
            l.switches.effects = false;
        } else if let Some(Node::Group(g)) = l.props.sub_mut("effects").unwrap().children.first_mut() {
            g.enabled = false;
        }
        m.print.store(7, Ordering::SeqCst);
        let a = keys(&q);
        m.print.store(8, Ordering::SeqCst);
        assert_eq!(keys(&q), a, "effects off {off}: the keys don't follow the interpolator");
        assert!(!crate::ai::layer_uses_ai_frames(&q, q.comp(iid).unwrap(), q.comp(iid).unwrap().layer(sl_id).unwrap()));
    }

    // Frame Blending ▸ AI in a comp with frame blending off shows no AI frames either.
    let mut q = p.clone();
    let c = q.comp_mut(iid).unwrap();
    c.enable_frame_blending = false;
    let l = c.layer_mut(sl_id).unwrap();
    l.props.sub_mut("effects").unwrap().children.clear();
    l.switches.frame_blend = FrameBlend::Ai;
    assert!(!crate::ai::layer_uses_ai_frames(&q, q.comp(iid).unwrap(), q.comp(iid).unwrap().layer(sl_id).unwrap()));
    q.comp_mut(iid).unwrap().enable_frame_blending = true;
    assert!(crate::ai::layer_uses_ai_frames(&q, q.comp(iid).unwrap(), q.comp(iid).unwrap().layer(sl_id).unwrap()));
}
