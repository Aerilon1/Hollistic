//! AI Restore and the weight-free restoration filters.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::{EffectEnv, run_fx};

/// White ground with a dark vertical line `width` px wide at column `x0` (premultiplied, opaque).
fn line(w: u32, h: u32, x0: u32, width: u32, dark: f32) -> Image {
    let mut img = Image::filled(w, h, [0.9, 0.9, 0.9, 1.0]);
    for y in 0..h {
        for x in x0..x0 + width {
            img.set(x, y, [dark, dark, dark, 1.0]);
        }
    }
    img
}

/// Total darkness (1 − luma over white) of row `y`.
fn darkness(img: &Image, y: u32) -> f32 {
    (0..img.width).map(|x| 1.0 - luma_on_white(img.data[(y * img.width + x) as usize])).sum()
}

fn at(img: &Image, x: u32, y: u32) -> Px {
    img.data[(y * img.width + x) as usize]
}

#[test]
fn cas_leaves_flat_areas_and_alpha_and_sharpens_edges() {
    let flat = Image::filled(6, 5, [0.3, 0.5, 0.7, 1.0]);
    let out = cas(&flat, 0.8);
    for (a, b) in out.data.iter().zip(&flat.data) {
        for k in 0..4 {
            assert!((a[k] - b[k]).abs() < 1e-6);
        }
    }
    // A soft edge: the dark side gets darker and the bright side brighter.
    let mut edge = Image::new(8, 3);
    for y in 0..3 {
        for x in 0..8 {
            let v = [0.2, 0.2, 0.3, 0.6, 0.7, 0.8, 0.8, 0.8][x as usize];
            edge.set(x, y, [v, v, v, 1.0]);
        }
    }
    let s = cas(&edge, 1.0);
    assert!(at(&s, 2, 1)[0] < 0.3 - 1e-3, "{:?}", at(&s, 2, 1));
    assert!(at(&s, 3, 1)[0] > 0.6 + 1e-3, "{:?}", at(&s, 3, 1));
    // A linear ramp stays (no curvature to sharpen).
    assert!((at(&s, 4, 1)[0] - 0.7).abs() < 1e-5);
    // More sharpness, more change.
    let soft = cas(&edge, 0.0);
    assert!(at(&soft, 3, 1)[0] < at(&s, 3, 1)[0]);
    // Alpha is kept; colour stays premultiplied; transparent stays transparent.
    let mut half = edge.clone();
    for p in half.data.iter_mut() {
        *p = [p[0] * 0.5, p[1] * 0.5, p[2] * 0.5, 0.5];
    }
    half.data[0] = [0.0; 4];
    let h = cas(&half, 1.0);
    assert!(h.data[1..].iter().all(|p| p[3] == 0.5));
    assert_eq!(h.data[0], [0.0; 4]);
    assert!((at(&h, 3, 1)[0] - at(&s, 3, 1)[0] * 0.5).abs() < 1e-5);
    // The weight follows the published formula.
    assert!((cas_peak(0.0) + 0.125).abs() < 1e-7 && (cas_peak(1.0) + 0.2).abs() < 1e-7);
}

#[test]
fn line_darken_darkens_lines_beyond_the_threshold_only() {
    let img = line(16, 4, 7, 2, 0.3);
    let s = LineDarken::default();
    let out = line_darken(&img, &s);
    // The line: ground 0.9 capped at 191/255; diff = 0.3 − 0.749, × 48/128.
    let want = 0.3 + (0.3 - 191.0 / 255.0) * 48.0 / 128.0;
    assert!((at(&out, 7, 1)[0] - want).abs() < 1e-5, "{:?} vs {want}", at(&out, 7, 1));
    // The ground is untouched.
    assert_eq!(at(&out, 2, 1), at(&img, 2, 1));
    // A dip smaller than the threshold is left alone.
    let faint = line(16, 4, 7, 2, 0.9 - 2.0 / 255.0);
    let s_cap = LineDarken { luma_cap: 255.0, ..s };
    assert_eq!(line_darken(&faint, &s_cap).data, faint.data);
    // Lines wider than the 3×3 closing are left alone (the closing doesn't open them).
    let wide = line(20, 4, 8, 4, 0.2);
    assert_eq!(line_darken(&wide, &s).data, wide.data);
    // Thinning works on the line pixels (the blended mask), the ground stays.
    let thick = line_darken(&img, &s);
    let thin = line_darken(&img, &LineDarken { thinning: 128.0, ..s });
    assert!((at(&thin, 7, 1)[0] - at(&thick, 7, 1)[0]).abs() > 1e-3, "{:?} {:?}", at(&thin, 7, 1), at(&thick, 7, 1));
    assert_eq!(at(&thin, 3, 1), at(&img, 3, 1));
    assert!(darkness(&thin, 1) > darkness(&img, 1));
}

#[test]
fn line_thin_narrows_dark_lines_and_keeps_their_core() {
    let img = line(24, 6, 10, 4, 0.1);
    let out = line_thin(&img, 100.0, 2);
    assert!(darkness(&out, 2) < darkness(&img, 2) - 0.2, "{} vs {}", darkness(&out, 2), darkness(&img, 2));
    // The ground far away is untouched and the core stays dark.
    assert_eq!(at(&out, 1, 2), at(&img, 1, 2));
    assert!(at(&out, 11, 2)[0] < 0.3, "{:?}", at(&out, 11, 2));
    // More strength, thinner.
    let half = line_thin(&img, 40.0, 2);
    assert!(darkness(&out, 2) < darkness(&half, 2));
    // Strength 0 or a flat frame: unchanged.
    assert_eq!(line_thin(&img, 0.0, 2).data, img.data);
    let flat = Image::filled(5, 5, [0.4, 0.4, 0.4, 1.0]);
    assert_eq!(line_thin(&flat, 100.0, 2).data, flat.data);
    // Line Width follows the buffer's scale.
    assert_eq!(thin_radius(2.0, 1.0), 2);
    assert_eq!(thin_radius(2.0, 0.5), 1);
    assert_eq!(thin_radius(8.0, 2.0), 16);
}

/// Line Thin thins a line as much at half resolution as at full resolution
/// (the displacement follows the buffer's scale; it used to be twice as strong at half).
#[test]
fn line_thin_is_resolution_independent() {
    let spec = crate::find(LINE_THIN_ID).unwrap();
    let mut params = Params { values: spec.params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect() };
    params.values.insert("strength".into(), num(100.0));
    let kept = |img: Image, scale: f64| {
        let before = darkness(&img, img.height / 2);
        let size = [img.width as f64 / scale, img.height as f64 / scale];
        let ctx = EffectCtx { params: &params, time: 0.0, layer_size: size, seed: 1, adjustment: false, env: EffectEnv::default() };
        let out = crate::apply(spec, &ctx, Buf { img, offset: [0.0; 2], scale, draw_scale: 1.0 });
        darkness(&out.img, out.img.height / 2) / before
    };
    // A 4 px line at full resolution, the same line (2 px) at half.
    let full = kept(line(96, 8, 40, 4, 0.1), 1.0);
    let half = kept(line(48, 4, 20, 2, 0.1), 0.5);
    assert!(full < 0.98, "the line thins: {full}");
    assert!((full - half).abs() < 0.01, "full keeps {full}, half keeps {half}");
}

#[test]
fn filters_run_as_restoration_steps_with_the_effects_defaults() {
    let img = line(16, 4, 7, 2, 0.3);
    let none = BTreeMap::new();
    assert_eq!(run_filter("linedarken", &none, &img).unwrap().data, line_darken(&img, &LineDarken::default()).data);
    let mut p = BTreeMap::new();
    p.insert("sharpness".to_string(), 100.0);
    assert_eq!(run_filter("cas", &p, &img).unwrap().data, cas(&img, 1.0).data);
    assert_eq!(run_filter("linethin", &none, &img).unwrap().data, line_thin(&img, 50.0, 2).data);
    assert!(run_filter("scunet", &none, &img).is_none());
    assert_eq!(FILTERS.iter().map(|f| f.0).collect::<Vec<_>>(), ["cas", "linedarken", "linethin"]);
}

#[test]
fn effects_match_the_filters() {
    let img = line(16, 6, 7, 3, 0.25);
    let env = EffectEnv::default;
    let out = run_fx(SHARPEN_ID, &[("sharpness", num(70.0))], img.clone(), 0.0, env());
    assert_eq!(out.img.data, cas(&img, 0.7).data);
    let out = run_fx(LINE_DARKEN_ID, &[("thinning", num(64.0))], img.clone(), 0.0, env());
    assert_eq!(out.img.data, line_darken(&img, &LineDarken { thinning: 64.0, ..LineDarken::default() }).data);
    let out = run_fx(LINE_THIN_ID, &[("strength", num(80.0)), ("lineWidth", num(3.0))], img.clone(), 0.0, env());
    assert_eq!(out.img.data, line_thin(&img, 80.0, 3).data);
}

/// A restorer that inverts the colour, counting its calls; `fail` makes it fail.
struct Invert {
    calls: AtomicUsize,
    fail: bool,
}

impl Restorer for Invert {
    fn fingerprint(&self) -> u64 {
        if self.fail { 2 } else { 1 }
    }
    fn restore(&self, method: &str, params: &BTreeMap<String, f64>, img: &Image) -> Option<Image> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        assert_eq!(method, "deh264_real"); // DRUNet left the popup
        assert!(params.is_empty());
        if self.fail {
            return None;
        }
        let mut out = img.clone();
        for p in out.data.iter_mut() {
            *p = [p[3] - p[0], p[3] - p[1], p[3] - p[2], p[3]];
        }
        Some(out)
    }
}

/// AI Restore runs the installed restorer once per content (the second render of the same
/// pixels comes from the cache), passes the layer through without one or when it fails (and
/// doesn't cache that).
#[test]
fn ai_restore_runs_the_restorer_once_per_content() {
    let img = line(8, 4, 3, 2, 0.25);
    let vals = [("model", Value::Enum(1)), ("strength", num(20.0))];
    set_restorer(None);
    assert_eq!(run_fx(RESTORE_ID, &vals, img.clone(), 0.0, EffectEnv::default()).img.data, img.data);
    let failing = Arc::new(Invert { calls: AtomicUsize::new(0), fail: true });
    set_restorer(Some(failing.clone()));
    for _ in 0..2 {
        assert_eq!(run_fx(RESTORE_ID, &vals, img.clone(), 0.0, EffectEnv::default()).img.data, img.data);
    }
    assert_eq!(failing.calls.load(Ordering::SeqCst), 2, "failures aren't cached");
    let r = Arc::new(Invert { calls: AtomicUsize::new(0), fail: false });
    set_restorer(Some(r.clone()));
    assert_eq!(restorer_fingerprint(), 1);
    let a = run_fx(RESTORE_ID, &vals, img.clone(), 0.0, EffectEnv::default());
    let b = run_fx(RESTORE_ID, &vals, img.clone(), 0.0, EffectEnv::default());
    assert_eq!(a.img.data, b.img.data);
    assert!((a.img.data[0][0] - 0.1).abs() < 1e-6);
    assert_eq!(r.calls.load(Ordering::SeqCst), 1, "the second render is cached");
    // Other pixels: run again.
    let other = line(8, 4, 4, 2, 0.25);
    run_fx(RESTORE_ID, &vals, other, 0.0, EffectEnv::default());
    assert_eq!(r.calls.load(Ordering::SeqCst), 2);
    set_restorer(None);
    purge();
    assert_eq!(restore_settings(&Params::default()).0, "scunet");
    assert_eq!(MODELS.len(), 6); // 7 retired, Restormer appended; HurrDeblur appended
}

#[test]
fn digests_follow_every_value_and_the_size() {
    let a = line(8, 4, 3, 2, 0.25);
    let mut b = a.clone();
    b.data[31][2] += 1e-6;
    assert_ne!(digest(&a), digest(&b));
    let c = Image { width: 4, height: 8, data: a.data.clone() };
    assert_ne!(digest(&a), digest(&c));
    assert_eq!(digest(&a), digest(&a.clone()));
}

/// Effect ▸ AI and Effects & Presets ▸ AI hold every `ec.ai.*`
/// effect and nothing else, and no `ec.ai.*` effect is left in another category.
#[test]
fn ai_category_holds_exactly_the_ai_effects() {
    assert!(crate::CATEGORIES.contains(&"AI"));
    let r = crate::registry();
    let mut in_ai: Vec<&str> = r.iter().filter(|s| s.category == "AI").map(|s| s.id).collect();
    in_ai.sort_unstable();
    let mut ai_ids: Vec<&str> = r.iter().filter(|s| s.id.starts_with("ec.ai.")).map(|s| s.id).collect();
    ai_ids.sort_unstable();
    assert_eq!(in_ai, ai_ids, "the AI category must list exactly the ec.ai.* effects");
    // And AI Upscale.
    let mut want = vec![crate::ai_detect::DETECT_ID, LINE_DARKEN_ID, LINE_THIN_ID, crate::ai_matte::MATTE_ID, RESTORE_ID, SHARPEN_ID, crate::ai_upscale::ID];
    want.sort_unstable();
    assert_eq!(ai_ids, want, "the ten AI effects");
}
