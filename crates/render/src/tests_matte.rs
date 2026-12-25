//! The AI Matte effect in a composite: the matte becomes the layer's alpha (what an
//! RGBA output renders), and the installed matter's fingerprint keys layers that use it.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use effectcraft_color::Label;
use effectcraft_effects::ai_matte::{self, Matte, Matter};
use effectcraft_project::{AlphaMode, BitDepth, Comp, Footage, FootageKind, ItemId, ItemKind, LayerSource, Project, build};
use effectcraft_time::{FrameRate, Tick};

use crate::tests_ai::TURN;
use crate::{FootageSource, Image, RenderOpts, Renderer};

/// Footage whose red channel runs 0 → 1 from left to right.
struct Ramp;

impl FootageSource for Ramp {
    fn frame(&self, _: ItemId, f: &Footage, _: Tick) -> Option<Arc<Image>> {
        let mut img = Image::new(f.width, f.height);
        for (i, p) in img.data.iter_mut().enumerate() {
            let x = (i as u32 % f.width) as f32 / (f.width - 1) as f32;
            *p = [x, 0.5, 0.5, 1.0];
        }
        Some(Arc::new(img))
    }
}

/// The matte: the right half of the frame (red ≥ 0.5).
struct Half(AtomicU64);

impl Matter for Half {
    fn fingerprint(&self) -> u64 {
        self.0.load(Ordering::SeqCst)
    }
    fn identity(&self) -> u64 {
        0xa7
    }
    fn matte(&self, _model: &str, frames: &[&Image]) -> Option<Vec<Matte>> {
        Some(
            frames
                .iter()
                .map(|f| Matte { width: f.width, height: f.height, data: f.data.iter().map(|p| if p[0] >= 0.5 { 1.0 } else { 0.0 }).collect() })
                .collect(),
        )
    }
}

fn setup(with_effect: bool) -> (Project, ItemId) {
    setup_with(with_effect.then_some(ai_matte::MATTE_ID))
}

/// The clip with effect `effect` (none: plain).
fn setup_with(effect: Option<&str>) -> (Project, ItemId) {
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let comp = Comp::new(16, 8, FrameRate::FPS_30, Tick::from_seconds_f64(1.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let f = Footage {
        path: "clip.mov".into(),
        kind: FootageKind::Video,
        width: 16,
        height: 8,
        pixel_aspect: 1.0,
        frame_rate: FrameRate::FPS_30,
        duration: Tick::from_seconds_f64(1.0),
        has_video: true,
        alpha: AlphaMode::Ignore,
        loop_count: 1,
        ..Default::default()
    };
    let fid = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(f));
    let mut l = build::layer(&mut p, &comp, "clip", LayerSource::Footage { item: fid }, (16, 8), None);
    if let Some(effect) = effect {
        let spec = effectcraft_effects::find(effect).unwrap();
        let mut next = p.next_id;
        let g = effectcraft_effects::instantiate(spec, &mut build::Ids(&mut next), spec.name, [16.0, 8.0]);
        p.next_id = next;
        l.props.sub_mut("effects").unwrap().children.push(g.into());
    }
    p.comp_mut(cid).unwrap().layers.push(l);
    (p, cid)
}

/// The comp's alpha along row 4: the left half is cut away, the right half stays opaque.
#[test]
fn ai_matte_cuts_the_layer_out() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    ai_matte::purge();
    ai_matte::set_matter(Some(Arc::new(Half(AtomicU64::new(1)))));
    let (p, cid) = setup(true);
    let r = Renderer::new(&p, &Ramp, RenderOpts::default());
    let img = r.comp_frame(cid, Tick::ZERO);
    let a: Vec<f32> = (0..16).map(|x| img.get(x, 4)[3]).collect();
    assert!(a[..7].iter().all(|v| *v < 1e-6) && a[9..].iter().all(|v| (*v - 1.0).abs() < 1e-6), "{a:?}");
    // Without a matter the layer passes through.
    ai_matte::set_matter(None);
    let r = Renderer::new(&p, &Ramp, RenderOpts::default());
    let img = r.comp_frame(cid, Tick::ZERO);
    assert!((0..16).all(|x| (img.get(x, 4)[3] - 1.0).abs() < 1e-6));
}

/// The matter's fingerprint is part of the layer key and the comp content key with AI Matte,
/// not without it.
#[test]
fn the_matter_fingerprint_keys_layers_that_use_ai_matte() {
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    let m = Arc::new(Half(AtomicU64::new(1)));
    ai_matte::set_matter(Some(m.clone()));
    let key = |p: &Project, cid: ItemId| {
        let comp = p.comp(cid).unwrap();
        let ctx = crate::EvalCtx {
            project: p,
            property_overrides: &[],
            media_overrides: &[],
            comp_id: cid,
            comp,
            time: Tick::ZERO,
            expr: None,
            footage: None,
            reads: None,
        };
        (crate::cache::input_key(&ctx, &comp.layers[0], 1.0, false, false, 1), crate::disk_cache::comp_content_key(p, cid))
    };
    let (plain, pcid) = setup(false);
    let k0 = key(&plain, pcid);
    m.0.store(2, Ordering::SeqCst);
    assert_eq!(key(&plain, pcid), k0, "no AI Matte: the matter doesn't count");
    let (fx, fcid) = setup(true);
    let k1 = key(&fx, fcid);
    m.0.store(3, Ordering::SeqCst);
    let k2 = key(&fx, fcid);
    assert_ne!(k1.0, k2.0);
    assert_ne!(k1.1, k2.1);
    ai_matte::set_matter(None);
}

/// A matter that doesn't run while scrubbing ("AI while scrubbing" off): draft
/// renders pass the layer through, full renders matte it (and the draft frame isn't what a full
/// render then shows: the layer cache keys the two apart).
#[test]
fn ai_matte_passes_through_while_scrubbing_when_the_matter_says_so() {
    struct NoDraft(Half);
    impl Matter for NoDraft {
        fn fingerprint(&self) -> u64 {
            self.0.fingerprint()
        }
        fn matte(&self, model: &str, frames: &[&Image]) -> Option<Vec<Matte>> {
            self.0.matte(model, frames)
        }
        fn on_draft(&self) -> bool {
            false
        }
    }
    let _turn = TURN.lock().unwrap_or_else(|p| p.into_inner());
    ai_matte::purge();
    ai_matte::set_matter(Some(Arc::new(NoDraft(Half(AtomicU64::new(1))))));
    let (p, cid) = setup(true);
    let cache = crate::LayerCache::default();
    let alpha = |draft: bool| {
        let mut r = Renderer::new(&p, &Ramp, RenderOpts { draft, ..RenderOpts::default() });
        r.cache = Some(&cache);
        r.comp_frame(cid, Tick::ZERO).get(2, 4)[3]
    };
    assert!((alpha(true) - 1.0).abs() < 1e-6, "scrubbing: the layer passes through");
    assert!(alpha(false) < 1e-6, "a full render mattes it, even after the draft one");
    assert!((alpha(true) - 1.0).abs() < 1e-6);
    ai_matte::set_matter(None);
}


/// `FxHost::layer_param_at` reads a layer parameter at another comp time
/// (Facet Trace's Stable points: the hold frame's Importance Layer) by its Source companion: a
/// mask whose opacity is keyed 0 → 100 over a second is off now and on at 1 s.
#[test]
fn a_layer_parameter_read_at_another_time_sees_that_times_masks() {
    use effectcraft_effects::{EffectHost, LayerPixels};
    use effectcraft_keyframe::{Keyframe, ShapePath, Value};
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let comp = Comp::new(200, 100, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let solid = |p: &mut Project, color: [f32; 3]| {
        let sid = p.add_item("Solid", Label::Red, None, ItemKind::Solid(effectcraft_project::Solid { color, width: 200, height: 100, pixel_aspect: 1.0 }));
        build::layer(p, &comp, "Solid", LayerSource::Solid { item: sid }, (200, 100), None)
    };
    let owner = solid(&mut p, [1.0, 0.0, 0.0]);
    let mut other = solid(&mut p, [0.0, 1.0, 0.0]);
    let mut next = p.next_id;
    let mut m = build::mask(&mut build::Ids(&mut next), "Left", ShapePath::rect([50.0, 50.0], 80.0, 80.0), effectcraft_project::MaskMode::Add, [255, 255, 0]);
    p.next_id = next;
    m.prop_mut("opacity").unwrap().keys = vec![Keyframe::new(Tick::ZERO, Value::Scalar(0.0)), Keyframe::new(Tick::from_seconds_f64(1.0), Value::Scalar(100.0))];
    other.props.sub_mut("masks").unwrap().children.push(m.into());
    p.comp_mut(cid).unwrap().layers = vec![owner.clone(), other.clone()].into();
    let ctx = crate::EvalCtx::new(&p, cid, p.comp(cid).unwrap(), Tick::ZERO);
    let r = Renderer::new(&p, &crate::NoFootage, RenderOpts::default());
    let host = crate::FxHost { r: &r, ctx: &ctx, layer: &owner, origin: [0.0; 2], index: Default::default(), stash: Default::default(), original: None };
    let alpha = |l: Option<LayerPixels>, x: i64| l.expect("pixels").buf.img.get(x, 50)[3];
    let id = other.id.0;
    assert_eq!(alpha(host.layer_masks(id), 50), 0.0, "the mask is off now");
    assert_eq!(alpha(host.layer_param_at(id, 0.0, 1), 50), 0.0, "Masks now");
    assert_eq!(alpha(host.layer_param_at(id, 1.0, 1), 50), 1.0, "Masks at 1 s");
    assert_eq!(alpha(host.layer_param_at(id, 1.0, 2), 50), 1.0, "Effects & Masks at 1 s");
    assert_eq!(alpha(host.layer_param_at(id, 1.0, 2), 150), 0.0, "outside the mask");
    assert_eq!(alpha(host.layer_param_at(id, 0.0, 0), 150), 1.0, "Source has no masks");
    assert!(host.layer_param_at(id, f64::NAN, 1).is_none());
}
