//! AI Upscale; Scale ▸
//! Auto and the caches.
//!
//! The tests hand their restorer to [`upscale_with`] instead of installing it: the restorer
//! slot is process-wide and AI Restore's tests install theirs at the same time. The cache tests
//! hand in their own tiers (a fresh memory cache, a store under a temp folder): never the user's
//! cache folder.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::*;
use crate::{EffectEnv, EffectHost, LayerPixels};

/// A stand-in upscaler: nearest neighbour `factor ×`, or (`same`) the frame as it is (the
/// processor's answer when every step was skipped).
struct Nearest {
    ident: u64,
    same: bool,
    scrub: bool,
    calls: AtomicUsize,
    /// The factor of the last call.
    last: AtomicUsize,
    /// The disk identity isn't known (a worker that hasn't said hello).
    no_store: bool,
}

impl Nearest {
    fn new(ident: u64) -> Nearest {
        Nearest { ident, same: false, scrub: true, calls: AtomicUsize::new(0), last: AtomicUsize::new(0), no_store: false }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn last(&self) -> usize {
        self.last.load(Ordering::SeqCst)
    }
}

impl Restorer for Nearest {
    fn fingerprint(&self) -> u64 {
        self.ident
    }
    fn restore(&self, _: &str, _: &std::collections::BTreeMap<String, f64>, _: &Image) -> Option<Image> {
        None
    }
    fn on_draft(&self) -> bool {
        self.scrub
    }
    fn upscale(&self, _model: &str, factor: u8, img: &Image) -> Option<Image> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.last.store(usize::from(factor), Ordering::SeqCst);
        Some(if self.same { img.clone() } else { nearest(img, u32::from(factor)) })
    }
    fn store_identity(&self) -> Option<u64> {
        (!self.no_store).then_some(self.ident ^ 0x0410)
    }
}

fn nearest(img: &Image, f: u32) -> Image {
    let mut out = Image::new(img.width * f, img.height * f);
    for y in 0..out.height {
        for x in 0..out.width {
            out.set(x, y, img.get(i64::from(x / f), i64::from(y / f)));
        }
    }
    out
}

/// A host that records the failed AI steps (and answers a fixed output scale).
#[derive(Default)]
struct Host {
    draft: bool,
    failed: Mutex<Vec<String>>,
    out: Option<f64>,
}

impl EffectHost for Host {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn draft(&self) -> bool {
        self.draft
    }
    fn ai_step_failed(&self, why: &str) {
        self.failed.lock().unwrap_or_else(|p| p.into_inner()).push(why.to_string());
    }
    fn output_scale(&self) -> Option<f64> {
        self.out
    }
}

impl Host {
    fn failed(&self) -> Vec<String> {
        self.failed.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
}

/// Effect `id`'s parameters at their defaults for a `size` layer, overridden by `vals`.
fn params(id: &str, vals: &[(&str, Value)], size: [f64; 2]) -> Params {
    let s = crate::find(id).unwrap_or_else(|| panic!("no effect {id}"));
    let mut pr = Params { values: s.params.iter().map(|p| (p.id.to_string(), crate::default_value(p, size))).collect() };
    for (k, v) in vals {
        assert!(pr.values.contains_key(*k), "{id}: unknown param {k}");
        pr.values.insert(k.to_string(), v.clone());
    }
    pr
}

/// AI Upscale with `vals` on `b` through `r`, the host `host`.
fn up(r: Option<&dyn Restorer>, vals: &[(&str, Value)], b: Buf, size: [f64; 2], host: Option<&dyn EffectHost>) -> Buf {
    let pr = params(ID, vals, size);
    let ctx = EffectCtx { params: &pr, time: 0.0, layer_size: size, seed: 1, adjustment: false, env: EffectEnv { host, ..Default::default() } };
    upscale_with(r, &ctx, b)
}

/// Another effect `id` with `vals` on `b` (a `size` layer).
fn fx(id: &str, vals: &[(&str, Value)], b: Buf, size: [f64; 2]) -> Buf {
    let pr = params(id, vals, size);
    let ctx = EffectCtx { params: &pr, time: 0.0, layer_size: size, seed: 1, adjustment: false, env: EffectEnv::default() };
    crate::apply(crate::find(id).unwrap_or_else(|| panic!("no effect {id}")), &ctx, b)
}

/// A smooth opaque test frame.
fn smooth(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = 0.5 + 0.3 * (x as f32 * 0.3).sin() * (y as f32 * 0.25).cos();
            img.set(x, y, [v, 1.0 - v, 0.25 + 0.5 * v, 1.0]);
        }
    }
    img
}

const COMPACT: (&str, Value) = ("model", Value::Enum(1));

fn scale_of(f: u8) -> (&'static str, Value) {
    ("scale", Value::Enum(if f == 4 { 1 } else { 0 }))
}

/// The result is `factor ×` the buffer with scale and offset × factor: every layer point lands on
/// the same comp position (its pixel in the result is `factor ×` its pixel in the input), the
/// layer's corners on the result's corners, and the pixels are the model's.
#[test]
fn upscaled_layer_lands_at_the_same_comp_size() {
    let r = Nearest::new(0x0400_0001);
    let size = [8.0, 6.0];
    for f in [2u8, 4] {
        // Half preview of an 8 × 6 layer: a 4 × 3 buffer (scale 0.5), at its corner.
        let img = smooth(4, 3);
        let b = Buf { img: img.clone(), offset: [0.0, 0.0], scale: 0.5, draw_scale: 1.0 };
        let out = up(Some(&r), &[COMPACT, scale_of(f)], b.clone(), size, None);
        let k = f64::from(f);
        assert_eq!((out.img.width, out.img.height), (4 * u32::from(f), 3 * u32::from(f)));
        assert_eq!(out.scale, 0.5 * k);
        assert_eq!(out.offset, [0.0, 0.0]);
        for p in [[0.0, 0.0], [8.0, 6.0], [3.25, 1.5]] {
            let (bx, by) = b.to_px(p);
            assert_eq!(out.to_px(p), (bx * k, by * k), "{p:?} at {f}×");
        }
        assert_eq!(out.to_px([8.0, 6.0]), (f64::from(out.img.width), f64::from(out.img.height)), "the far corner is the result's");
        assert_eq!(out.img.data, f16(&nearest(&img, u32::from(f))).data, "the model's pixels (as f16)");
        // An offset buffer (effect space, a padded earlier effect) keeps its place too.
        let b = Buf { img: img.clone(), offset: [1.5, -2.0], scale: 0.75, draw_scale: 1.0 };
        let out = up(Some(&r), &[COMPACT, scale_of(f)], b.clone(), size, None);
        assert_eq!(out.offset, [1.5 * k, -2.0 * k]);
        assert_eq!(out.scale, 0.75 * k);
        assert_eq!(out.draw_scale, 1.0, "Keep size leaves placement alone");
        let (bx, by) = b.to_px([2.0, 3.0]);
        assert_eq!(out.to_px([2.0, 3.0]), (bx * k, by * k));
    }
}

/// Expand multiplies `draw_scale` by the applied ratio. Keep size and a pass-through do not.
#[test]
fn expand_multiplies_draw_scale_and_keep_size_does_not() {
    let r = Nearest::new(0x0400_00e1);
    let size = [8.0, 6.0];
    let b = Buf { img: smooth(4, 3), offset: [1.0, 2.0], scale: 0.5, draw_scale: 3.0 };
    let expand = || ("placement", Value::Enum(PLACEMENT_EXPAND));
    let out = up(Some(&r), &[COMPACT, scale_of(2), expand()], b.clone(), size, None);
    assert_eq!(out.draw_scale, 6.0);
    assert_eq!(out.scale, 1.0);
    assert_eq!(out.offset, [2.0, 4.0]);
    let kept = up(Some(&r), &[COMPACT, scale_of(2)], b.clone(), size, None);
    assert_eq!(kept.draw_scale, 3.0);
    let same = Nearest { same: true, ..Nearest::new(0x0400_00e2) };
    let passed = up(Some(&same), &[COMPACT, scale_of(2), expand()], b, size, None);
    assert_eq!(passed.draw_scale, 3.0, "a pass-through does not expand");
    let mut pr = params(ID, &[], size);
    pr.values.remove("placement");
    assert!(!expands(&pr), "a saved effect with no Placement is Keep size");
}

/// An answer of the input's own size means "not upscaled" (every step skipped): the layer
/// passes through as it is and the host hears of it; so does a missing restorer and an answer of
/// another size. A draft render whose model doesn't run while scrubbing passes through quietly.
#[test]
fn same_size_answer_passes_through() {
    let size = [6.0, 4.0];
    let img = smooth(6, 4);
    let b = Buf { img: img.clone(), offset: [2.0, 1.0], scale: 1.0, draw_scale: 1.0 };
    let host = Host::default();
    let same = Nearest { same: true, ..Nearest::new(0x0400_0002) };
    let out = up(Some(&same), &[COMPACT], b.clone(), size, Some(&host));
    assert_eq!(out.img.data, img.data);
    assert_eq!((out.offset, out.scale), (b.offset, b.scale), "not moved");
    assert_eq!(same.calls.load(Ordering::SeqCst), 1);
    let failed = host.failed();
    assert_eq!(failed.len(), 1, "{failed:?}");
    assert!(failed[0].starts_with("AI Upscale: compact"), "{failed:?}");
    // No restorer: the layer as it is, and the host hears why.
    let out = up(None, &[COMPACT], b.clone(), size, Some(&host));
    assert_eq!((out.img.data, out.scale), (img.data.clone(), 1.0));
    assert_eq!(host.failed().len(), 2);
    // A draft with "AI while scrubbing" off: the model doesn't run and nothing failed.
    let draft = Host { draft: true, ..Host::default() };
    let off = Nearest { scrub: false, ..Nearest::new(0x0400_0003) };
    let out = up(Some(&off), &[COMPACT], b.clone(), size, Some(&draft));
    assert_eq!(out.img.data, img.data);
    assert_eq!(off.calls.load(Ordering::SeqCst), 0);
    assert!(draft.failed().is_empty());
    // An empty buffer passes through untouched.
    let out = up(Some(&off), &[COMPACT], Buf { img: Image::new(0, 0), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }, size, Some(&host));
    assert!(out.img.is_empty());
}

/// On an adjustment layer (the comp below, which must keep its size) the effect passes through
/// without running the model or reporting a failure.
#[test]
fn adjustment_layers_pass_through() {
    let r = Nearest::new(0x0400_0008);
    let host = Host::default();
    let img = smooth(6, 4);
    let pr = params(ID, &[COMPACT], [6.0, 4.0]);
    let env = EffectEnv { host: Some(&host), ..Default::default() };
    let ctx = EffectCtx { params: &pr, time: 0.0, layer_size: [6.0, 4.0], seed: 1, adjustment: true, env };
    let out = upscale_with(Some(&r), &ctx, Buf { img: img.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 });
    assert_eq!((out.img.data, out.scale), (img.data, 1.0));
    assert_eq!(r.calls.load(Ordering::SeqCst), 0);
    assert!(host.failed().is_empty());
}

/// A text layer arrives grown to its whole layer rectangle (`Buf::cover`): that
/// rectangle is what gets upscaled, the result is `factor ×` the covered buffer and lands where
/// the layer is (the glyphs keep their place).
#[test]
fn text_layer_upscales_its_covered_rectangle() {
    let r = Nearest::new(0x0400_0004);
    let size = [40.0, 20.0];
    // The glyph box: 5 × 3 pixels at layer point (10, 6).
    let glyph = [0.8, 0.2, 0.1, 1.0];
    let mut b = Buf { img: Image::filled(5, 3, glyph), offset: [-10.0, -6.0], scale: 1.0, draw_scale: 1.0 };
    b.cover(size);
    assert_eq!((b.img.width, b.img.height, b.offset), (40, 20, [0.0, 0.0]), "covered to the layer rectangle");
    let out = up(Some(&r), &[COMPACT, scale_of(2)], b.clone(), size, None);
    assert_eq!((out.img.width, out.img.height), (2 * b.img.width, 2 * b.img.height));
    assert_eq!(out.to_px([0.0, 0.0]), (0.0, 0.0));
    assert_eq!(out.to_px(size), (80.0, 40.0), "the same size in the comp");
    let (gx, gy) = out.to_px([10.5, 6.5]);
    assert_eq!(out.img.get(gx as i64, gy as i64), f16(&Image::filled(1, 1, glyph)).get(0, 0), "the glyphs keep their place");
    assert_eq!(out.img.get(4, 4), [0.0; 4], "the padding stays transparent");
}

/// No parameter scaling: Gaussian Blur 10 after AI Upscale 2× (a buffer at scale 2) equals the
/// model's 2× image blurred with radius 20 at scale 1 — the blur stays 10 pixels in the layer.
#[test]
fn blur_after_upscale_uses_layer_space_radius() {
    let r = Nearest::new(0x0400_0005);
    let size = [12.0, 8.0];
    let img = smooth(12, 8);
    let upscaled = up(Some(&r), &[COMPACT, scale_of(2)], Buf { img: img.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }, size, None);
    assert_eq!(upscaled.scale, 2.0);
    let blurred = fx("ec.blur.gaussian", &[("blurriness", Value::Scalar(10.0))], upscaled, size);
    let reference = fx(
        "ec.blur.gaussian",
        &[("blurriness", Value::Scalar(20.0))],
        Buf { img: nearest(&img, 2), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 },
        [24.0, 16.0],
    );
    assert_eq!((blurred.img.width, blurred.img.height), (reference.img.width, reference.img.height));
    let worst = blurred.img.data.iter().zip(&reference.img.data).flat_map(|(a, b)| (0..4).map(move |i| (a[i] - b[i]).abs())).fold(0.0f32, f32::max);
    assert!(worst <= 1.0 / 255.0, "max error {worst}");
}

/// Half preview (the layer handed in at scale 0.5) gives what Full gives, downsampled: AI Upscale
/// then Gaussian Blur 10, within 2/255 on average.
#[test]
fn half_preview_matches_full() {
    let r = Nearest::new(0x0400_0006);
    let size = [24.0, 16.0];
    let full_in = smooth(24, 16);
    let half_in = box_down(&full_in);
    let stack = |b: Buf| {
        let b = up(Some(&r), &[COMPACT, scale_of(2)], b, size, None);
        fx("ec.blur.gaussian", &[("blurriness", Value::Scalar(10.0))], b, size)
    };
    let full = stack(Buf { img: full_in, offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 });
    let half = stack(Buf { img: half_in, offset: [0.0; 2], scale: 0.5, draw_scale: 1.0 });
    assert_eq!((full.scale, half.scale), (2.0, 1.0));
    // Full pads by 3 σ = 30 pixels at scale 2, half by 15 at scale 1: the same layer region.
    assert_eq!((full.offset[0], half.offset[0]), (2.0 * half.offset[0], half.offset[0]));
    let down = box_down(&full.img);
    assert_eq!((down.width, down.height), (half.img.width, half.img.height));
    let n = (down.data.len() * 4) as f32;
    let mean = down.data.iter().zip(&half.img.data).flat_map(|(a, b)| (0..4).map(move |i| (a[i] - b[i]).abs())).sum::<f32>() / n;
    assert!(mean <= 2.0 / 255.0, "mean error {mean}");
}

/// 2 × 2 box downsample.
fn box_down(img: &Image) -> Image {
    let mut out = Image::new(img.width / 2, img.height / 2);
    for y in 0..out.height {
        for x in 0..out.width {
            let (x2, y2) = (i64::from(x * 2), i64::from(y * 2));
            let q = [img.get(x2, y2), img.get(x2 + 1, y2), img.get(x2, y2 + 1), img.get(x2 + 1, y2 + 1)];
            out.set(x, y, [0, 1, 2, 3].map(|i| q.iter().map(|p| p[i]).sum::<f32>() / 4.0));
        }
    }
    out
}

/// Show ▸ Compare: the left half the input resampled bilinearly, a white line, the right half
/// the model's.
#[test]
fn compare_splits_the_input_and_the_result() {
    let r = Nearest::new(0x0400_0007);
    let img = smooth(6, 4);
    let out = up(
        Some(&r),
        &[COMPACT, scale_of(2), ("show", Value::Enum(1))],
        Buf { img: img.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 },
        [6.0, 4.0],
        None,
    );
    assert_eq!((out.img.width, out.img.height, out.scale), (12, 8, 2.0));
    let model = f16(&nearest(&img, 2));
    for y in 0..8 {
        assert_eq!(out.img.get(6, y), [1.0; 4], "the line");
        for x in 7..12 {
            assert_eq!(out.img.get(x, y), model.get(x, y));
        }
        for x in 0..6 {
            assert_eq!(out.img.get(x, y), img.sample_bilinear_clamped((x as f64 + 0.5) / 2.0, (y as f64 + 0.5) / 2.0));
        }
    }
}

/// The popups: Auto first (the default), the models in [`MODELS`] order, 2× / 4×.
#[test]
fn settings_follow_the_popups() {
    // Scale ▸ Auto is the default of new instances.
    let pr = params(ID, &[], [4.0, 4.0]);
    assert_eq!(settings(&pr), Settings { model: None, factor: None, compare: false });
    let pr = params(ID, &[("model", Value::Enum(5)), ("scale", Value::Enum(1)), ("show", Value::Enum(1))], [4.0, 4.0]);
    assert_eq!(settings(&pr), Settings { model: Some("anisd_realplksr"), factor: Some(4), compare: true });
    let pr = params(ID, &[("scale", Value::Enum(0))], [4.0, 4.0]);
    assert_eq!(settings(&pr).factor, Some(2));
    let pr = params(ID, &[("model", Value::Enum(1))], [4.0, 4.0]);
    assert_eq!(settings(&pr).model_id(), "compact");
    let spec = crate::find(ID).unwrap_or_else(|| panic!("no {ID}"));
    let crate::ParamUi::Popup { options } = &spec.params[0].ui else { panic!("model is a popup") };
    assert_eq!(options.len(), MODELS.len() + 2); // And Classic (no AI)
    assert_eq!(options[0], "Auto");
}

/// `img` as the caches keep it (f16 samples).
fn f16(img: &Image) -> Image {
    Entry::of(img).image().unwrap_or_else(|| panic!("an entry of {}×{}", img.width, img.height))
}

/// AI Upscale with Scale `scale` (an index; Auto = 2) through `r` and the tiers, the host answering
/// output scale `out`.
fn up_in(r: &dyn Restorer, scale: u32, b: Buf, out: Option<f64>, tiers: &Tiers) -> (Buf, Vec<String>) {
    let host = Host { out, ..Host::default() };
    let size = [b.img.width as f64 / b.scale, b.img.height as f64 / b.scale];
    let pr = params(ID, &[COMPACT, ("scale", Value::Enum(scale))], size);
    let ctx = EffectCtx { params: &pr, time: 0.0, layer_size: size, seed: 1, adjustment: false, env: EffectEnv { host: Some(&host), ..Default::default() } };
    let out = upscale_in(Some(r), &ctx, b, tiers);
    (out, host.failed())
}

fn buf(img: Image, scale: f64) -> Buf {
    Buf { img, offset: [0.0; 2], scale, draw_scale: 1.0 }
}

/// A fresh memory tier, no disk.
fn ram_only(c: &RamCache) -> Tiers<'_> {
    Tiers { ram: c, disk: None }
}

/// The Scale popup only ever appends (saved instances store the index): 2×, 4×, Auto; Auto is the
/// default of new instances.
#[test]
fn scale_list_is_append_only() {
    assert_eq!(SCALES, ["2×", "4×", "Auto"]);
    assert_eq!(FACTORS, [2, 4]);
    assert_eq!(SCALE_AUTO, 2);
    let spec = crate::find(ID).unwrap_or_else(|| panic!("no {ID}"));
    let scale = spec.params.iter().find(|p| p.id == "scale").unwrap_or_else(|| panic!("no scale"));
    let crate::ParamUi::Popup { options } = &scale.ui else { panic!("scale is a popup") };
    let options: Vec<&str> = options.iter().map(|o| &**o).collect();
    assert_eq!(options, SCALES);
    assert_eq!(scale.default, Value::Enum(SCALE_AUTO));
}

/// Auto: up to 2 runs the 2× model as it is; more runs 4× and resamples down to the need rounded
/// up to an eighth (the image's size and the buffer's scale follow); nothing to cover passes the
/// layer through without a model call or a failure. The need is relative to the buffer's own
/// scale (a Half preview needs twice what it is drawn at).
#[test]
fn auto_scale_picks_2_or_4() {
    let img = smooth(10, 6);
    let cases: [(f64, f64, usize, (u32, u32), f64); 6] = [
        // (buffer scale, output scale, model factor, result size, result scale)
        (1.0, 2.0, 2, (20, 12), 2.0),
        (1.0, 3.0, 4, (30, 18), 3.0),
        // 2.3 → 2.375 (19 / 8): 23.75 × 14.25 pixels, the last row and column partly covered.
        (1.0, 2.3, 4, (24, 15), 2.375),
        (1.0, 1.05, 2, (12, 7), 1.125),
        (0.5, 1.0, 2, (20, 12), 1.0),
        (1.0, 2.0000001, 2, (20, 12), 2.0),
    ];
    for (i, (bs, out, factor, size, scale)) in cases.into_iter().enumerate() {
        let r = Nearest::new(0x0410_0100 + i as u64);
        let c = RamCache::new(CACHE_BYTES);
        let (got, failed) = up_in(&r, SCALE_AUTO, buf(img.clone(), bs), Some(out), &ram_only(&c));
        assert!(failed.is_empty(), "{failed:?}");
        assert_eq!((r.calls(), r.last()), (1, factor), "output scale {out} at buffer scale {bs}");
        assert_eq!((got.img.width, got.img.height), size, "output scale {out}");
        assert!((got.scale - scale).abs() < 1e-12, "{} for {out}", got.scale);
        // A layer point keeps its place: the far corner lands at the input's corner × ratio.
        let k = scale / bs;
        assert!((got.to_px([10.0 / bs, 6.0 / bs]).0 - 10.0 * k).abs() < 1e-9);
    }
    // 2× needed exactly: the model's pixels, not resampled.
    let r = Nearest::new(0x0410_0110);
    let c = RamCache::new(CACHE_BYTES);
    let (got, _) = up_in(&r, SCALE_AUTO, buf(img.clone(), 1.0), Some(2.0), &ram_only(&c));
    assert_eq!(got.img.data, f16(&nearest(&img, 2)).data);
    // Resampled 4 → 3: a flat frame stays flat inside (bilinear with a box pre-filter).
    let flat = Image::filled(8, 4, [0.25, 0.5, 0.75, 1.0]);
    let (got, _) = up_in(&r, SCALE_AUTO, buf(flat, 1.0), Some(3.0), &ram_only(&c));
    assert_eq!((got.img.width, got.img.height), (24, 12));
    let p = got.img.get(12, 6);
    assert!((p[1] - 0.5).abs() < 1e-3 && (p[3] - 1.0).abs() < 1e-3, "{p:?}");
    // Nothing to cover: the layer as it is, no model call, no failure.
    for out in [0.8, 1.0, 1.0000001] {
        let r = Nearest::new(0x0410_0120);
        let (got, failed) = up_in(&r, SCALE_AUTO, buf(img.clone(), 1.0), Some(out), &ram_only(&c));
        assert_eq!((got.img.data, got.scale, r.calls()), (img.data.clone(), 1.0, 0), "output scale {out}");
        assert!(failed.is_empty());
    }
    // No answer from the host: Auto is 2×.
    let r = Nearest::new(0x0410_0130);
    let (got, _) = up_in(&r, SCALE_AUTO, buf(img.clone(), 1.0), None, &ram_only(&c));
    assert_eq!((got.img.width, got.scale, r.last()), (20, 2.0, 2));
}

/// Auto never asks for a result past [`MAX_SIDE`]: an 8192-wide buffer that needs 3× runs 2×.
/// Explicit factors keep theirs: 4× there fails (the layer passes through).
#[test]
fn auto_scale_is_limited_by_the_largest_side() {
    let img = Image::filled(8192, 2, [0.5, 0.5, 0.5, 1.0]);
    let r = Nearest::new(0x0410_0200);
    let c = RamCache::new(CACHE_BYTES);
    let (got, failed) = up_in(&r, SCALE_AUTO, buf(img.clone(), 1.0), Some(3.0), &ram_only(&c));
    assert!(failed.is_empty(), "{failed:?}");
    assert_eq!((r.last(), got.img.width, got.img.height, got.scale), (2, 16384, 4, 2.0));
    assert_eq!(auto_plan(Some(3.0), 8192, 2), Some(Plan { factor: 2, ratio: 2.0 }));
    assert_eq!(auto_plan(Some(3.0), 4096, 2), Some(Plan { factor: 4, ratio: 3.0 }));
    let (got, failed) = up_in(&r, 1, buf(img, 1.0), Some(3.0), &ram_only(&c));
    assert_eq!((got.img.width, failed.len()), (8192, 1), "{failed:?}");
}

/// Explicit 2× and 4× run their factor whatever the host needs, and never resample.
#[test]
fn explicit_scales_ignore_the_need() {
    let img = smooth(10, 6);
    let c = RamCache::new(CACHE_BYTES);
    for (scale, f) in [(0u32, 2u32), (1, 4)] {
        let r = Nearest::new(0x0410_0300 + u64::from(f));
        let (got, _) = up_in(&r, scale, buf(img.clone(), 1.0), Some(1.0), &ram_only(&c));
        assert_eq!((r.last(), got.img.width, got.scale), (f as usize, 10 * f, f64::from(f)));
        assert_eq!(got.img.data, f16(&nearest(&img, f)).data);
    }
}

/// The need steps: rounded up to eighths, rounding noise doesn't move a step.
#[test]
fn need_steps_are_eighths() {
    assert_eq!(need_step(2.0), 2.0);
    assert_eq!(need_step(2.0 + 1e-9), 2.0);
    assert_eq!(need_step(2.01), 2.125);
    assert_eq!(need_step(2.3), 2.375);
    assert_eq!(need_step(1.51), 1.625);
    assert_eq!(need_step(1.6), 1.625);
    assert_eq!(need_step(f64::NAN), 0.0);
    assert_eq!(auto_plan(None, 4, 4), Some(Plan { factor: 2, ratio: 2.0 }));
    assert_eq!(auto_plan(Some(f64::INFINITY), 4, 4), Some(Plan { factor: 2, ratio: 2.0 }));
    assert_eq!(auto_plan(Some(0.5), 4, 4), None);
}

/// A held drawing (the same pixels again) runs the model once; one changed pixel runs it again.
/// A hit gives exactly what the miss gave.
#[test]
fn held_frames_hit_the_cache() {
    let r = Nearest::new(0x0410_0400);
    let c = RamCache::new(CACHE_BYTES);
    let img = smooth(12, 8);
    let (a, _) = up_in(&r, SCALE_AUTO, buf(img.clone(), 1.0), Some(3.0), &ram_only(&c));
    let (b, _) = up_in(&r, SCALE_AUTO, buf(img.clone(), 1.0), Some(3.0), &ram_only(&c));
    assert_eq!(r.calls(), 1, "the held drawing hit");
    assert_eq!((a.img.data, a.scale), (b.img.data, b.scale));
    let mut changed = img.clone();
    changed.set(3, 3, [0.0, 0.0, 0.0, 1.0]);
    let _ = up_in(&r, SCALE_AUTO, buf(changed, 1.0), Some(3.0), &ram_only(&c));
    assert_eq!(r.calls(), 2, "a changed pixel misses");
    // Another ratio of the same pixels is another result.
    let _ = up_in(&r, SCALE_AUTO, buf(img, 1.0), Some(2.5), &ram_only(&c));
    assert_eq!(r.calls(), 3);
}

/// f16 entries: within 2⁻¹¹ relative on [0, 1] (2⁻²⁴ absolute near 0, f16's subnormal step).
#[test]
fn f16_entries_round_trip() {
    let mut img = Image::new(64, 64);
    for (i, p) in img.data.iter_mut().enumerate() {
        let v = i as f32 / 4095.0;
        *p = [v, 1.0 - v, (v * 7.3).fract(), 1.0];
    }
    let back = f16(&img);
    assert_eq!((back.width, back.height), (64, 64));
    for (a, b) in img.data.iter().zip(&back.data) {
        for c in 0..4 {
            let (a, b) = (f64::from(a[c]), f64::from(b[c]));
            assert!((a - b).abs() <= a.abs() / 2048.0 + 1.0 / 16_777_216.0, "{a} -> {b}");
        }
    }
    let e = Entry::of(&img);
    assert_eq!(e.samples.len(), 64 * 64 * 8, "2 bytes a sample");
    assert_eq!(Entry::from_payload(&e.payload()), Some(e.clone()));
    let p = e.payload();
    assert_eq!(Entry::from_payload(&p[..p.len() - 1]), None, "a short payload");
    let mut other = p.clone();
    other[0] = 9;
    assert_eq!(Entry::from_payload(&other), None, "another layout");
    assert_eq!(Entry { width: 2, height: 2, samples: vec![0; 3] }.image(), None);
}

/// The memory tier: an entry over a quarter of the budget isn't kept; past the budget the least
/// recently used entries go.
#[test]
fn memory_tier_keeps_within_its_budget() {
    let entry = |w: u32| Arc::new(Entry::of(&Image::new(w, 1)));
    // 8 bytes a pixel: a budget of 800 bytes keeps 100 pixels, an entry at most 25.
    let c = RamCache::new(800);
    c.put(Key(1), entry(26));
    assert!(!c.contains(Key(1)), "over a quarter of the budget");
    for k in 2..=5 {
        c.put(Key(k), entry(25));
    }
    assert!((2..=5).all(|k| c.contains(Key(k))));
    // Key 2 used again: key 3 is the oldest now.
    assert!(c.get(Key(2)).is_some());
    c.put(Key(6), entry(25));
    assert!(c.contains(Key(2)) && !c.contains(Key(3)) && c.contains(Key(6)));
    c.clear();
    assert!(!c.contains(Key(2)));
}

/// A folder under the temp dir, removed on drop (never the user's cache folder).
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ec-ai-upscale-{}-{n}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap_or_else(|e| panic!("{e}"));
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn open_store(root: &Path) -> FileStore {
    let s = FileStore::open(root, Kind::Upscale).unwrap_or_else(|e| panic!("{e}"));
    s.wait_indexed();
    s
}

/// The entry files under `dir`.
fn entries(dir: &Path) -> Vec<PathBuf> {
    let mut out = vec![];
    let Ok(rd) = std::fs::read_dir(dir) else { return out };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(entries(&p));
        } else if p.extension().is_some_and(|x| x == "ecs") {
            out.push(p);
        }
    }
    out
}

/// The disk tier: a second session (a fresh memory cache, the same root, a new restorer of the
/// same worker) reads the result without a model call, the same pixels.
#[test]
fn a_second_session_reads_the_disk_entry() {
    let root = TempDir::new("second");
    let img = smooth(12, 8);
    let first = {
        let r = Nearest::new(0x0410_0500);
        let (store, c) = (open_store(root.path()), RamCache::new(CACHE_BYTES));
        let (out, _) = up_in(&r, SCALE_AUTO, buf(img.clone(), 1.0), Some(3.0), &Tiers { ram: &c, disk: Some(&store) });
        assert_eq!(r.calls(), 1);
        assert_eq!(entries(store.dir()).len(), 1, "one entry written");
        out
    };
    let r = Nearest::new(0x0410_0500);
    let (store, c) = (open_store(root.path()), RamCache::new(CACHE_BYTES));
    let (out, failed) = up_in(&r, SCALE_AUTO, buf(img.clone(), 1.0), Some(3.0), &Tiers { ram: &c, disk: Some(&store) });
    assert!(failed.is_empty());
    assert_eq!(r.calls(), 0, "read from disk");
    assert_eq!((out.img.data, out.scale), (first.img.data, first.scale));
    // Now in memory too.
    let _ = up_in(&r, SCALE_AUTO, buf(img, 1.0), Some(3.0), &ram_only(&c));
    assert_eq!(r.calls(), 0);
}

/// Without a disk identity (the worker hasn't said hello) the disk tier is skipped: nothing is
/// written, the memory tier still works. Without a cache root there's no store at all.
#[test]
fn no_identity_or_no_root_writes_nothing() {
    let root = TempDir::new("noident");
    let r = Nearest { no_store: true, ..Nearest::new(0x0410_0600) };
    let (store, c) = (open_store(root.path()), RamCache::new(CACHE_BYTES));
    let img = smooth(6, 4);
    for _ in 0..2 {
        let _ = up_in(&r, SCALE_AUTO, buf(img.clone(), 1.0), Some(2.0), &Tiers { ram: &c, disk: Some(&store) });
    }
    assert_eq!(r.calls(), 1, "the memory tier hit");
    assert!(entries(root.path()).is_empty(), "nothing on disk");
    // The process-wide path: no root (as headless renders and the regression suite's CPU tier
    // run), no store; the effect still runs.
    effectcraft_cachestore::set_root(None);
    assert!(effectcraft_cachestore::store(Kind::Upscale).is_none());
    let r = Nearest::new(0x0410_0601);
    let out = up(Some(&r), &[COMPACT, scale_of(2)], buf(img, 1.0), [6.0, 4.0], None);
    assert_eq!((out.img.width, r.calls()), (12, 1));
    assert!(entries(root.path()).is_empty());
}

/// A damaged entry (a truncated file) reads as a miss: the model runs again and the entry is
/// written anew.
#[test]
fn a_damaged_disk_entry_is_a_miss() {
    let root = TempDir::new("damaged");
    let img = smooth(12, 8);
    let r = Nearest::new(0x0410_0700);
    let store = open_store(root.path());
    let run = |r: &Nearest| {
        let c = RamCache::new(CACHE_BYTES);
        up_in(r, SCALE_AUTO, buf(img.clone(), 1.0), Some(3.0), &Tiers { ram: &c, disk: Some(&store) }).0
    };
    let first = run(&r);
    let files = entries(store.dir());
    assert_eq!(files.len(), 1);
    let bytes = std::fs::read(&files[0]).unwrap_or_else(|e| panic!("{e}"));
    std::fs::write(&files[0], &bytes[..bytes.len() / 2]).unwrap_or_else(|e| panic!("{e}"));
    let again = run(&r);
    assert_eq!(r.calls(), 2, "the damaged entry missed");
    assert_eq!(again.img.data, first.img.data);
    assert_eq!(std::fs::read(&files[0]).map(|b| b.len()).ok(), Some(bytes.len()), "written anew");
    let _ = run(&r);
    assert_eq!(r.calls(), 2, "and read back");
}

#[test]
fn expand_with_scale_auto_warns_and_popup_index_is_case_insensitive() {
    let mut pr = params(ID, &[("scale", Value::Enum(SCALE_AUTO)), ("placement", Value::Enum(PLACEMENT_EXPAND))], [16.0, 16.0]);
    assert!(warning(&pr).is_some(), "Expand + Scale Auto warns");
    pr.values.insert("scale".into(), Value::Enum(0));
    assert!(warning(&pr).is_none(), "Expand + 2× does not warn");
    pr.values.insert("scale".into(), Value::Enum(SCALE_AUTO));
    pr.values.insert("placement".into(), Value::Enum(PLACEMENT_KEEP));
    assert!(warning(&pr).is_none(), "Keep size + Scale Auto does not warn");

    assert_eq!(popup_index_of("auto"), 0);
    assert_eq!(popup_index_of(""), 0);
    assert_eq!(popup_index_of("Classic"), CLASSIC_INDEX);
    assert_eq!(popup_index_of("COMPACT"), 1);
}
