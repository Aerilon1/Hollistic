//! Classic (no-AI) upscaling (`upscale_classic`) and AI Upscale ▸ Model ▸ Classic
//! (no AI): no ringing on step edges, edges narrower than bilinear's, a flat field stays flat,
//! detail kept on a zone plate, the effect's size math, and saved Model indices keep their entries.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Mutex;

use effectcraft_effects::upscale_classic::{self, Method, Opts};
use effectcraft_effects::{Buf, EffectCtx, EffectEnv, EffectHost, LayerPixels, Params, ai_upscale, apply, catalog, default_value, find, instantiate, migrate};
use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use effectcraft_project::build::Ids;
use effectcraft_raster::Image;

fn gray(w: u32, h: u32, f: impl Fn(u32, u32) -> f32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = f(x, y);
            img.set(x, y, [v, v, v, 1.0]);
        }
    }
    img
}

fn range(img: &Image) -> (f32, f32) {
    img.data.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p[0]).min(p[1]).min(p[2]), hi.max(p[0]).max(p[1]).max(p[2])))
}

fn up(img: &Image, ratio: f64, o: &Opts) -> Image {
    let (w, h) = upscale_classic::size_for(img.width, img.height, ratio);
    upscale_classic::upscale(img, w, h, ratio, o)
}

/// Steps (vertical, diagonal, a thin bright line) upscaled ×2, ×2.5 (an Auto ratio) and ×4 stay
/// inside the input's range: no halo. Lanczos-3 on the same input does overshoot (the measure sees
/// ringing).
#[test]
fn step_edges_never_overshoot() {
    let inputs = [
        gray(24, 16, |x, _| if x < 12 { 0.1 } else { 0.9 }),
        gray(24, 24, |x, y| if x + y < 24 { 0.15 } else { 0.85 }),
        gray(24, 16, |x, _| if x == 11 { 0.95 } else { 0.05 }),
    ];
    for (k, img) in inputs.iter().enumerate() {
        let (lo, hi) = range(img);
        for ratio in [2.0, 2.5, 4.0] {
            let o = Opts { sharpness: 1.0, anti_ring: 1.0 };
            let (a, b) = range(&up(img, ratio, &o));
            assert!(a >= lo - 1e-5 && b <= hi + 1e-5, "input {k} ×{ratio}: {a}..{b} outside {lo}..{hi}");
            // Every candidate with its clamp, sharpened.
            for m in Method::ALL.into_iter().filter(|m| !m.is_baseline()) {
                let (w, h) = upscale_classic::size_for(img.width, img.height, ratio);
                let (a, b) = range(&upscale_classic::sharpen(&upscale_classic::resample(img, m, w, h, ratio, 1.0), 1.0));
                assert!(a >= lo - 1e-5 && b <= hi + 1e-5, "input {k} ×{ratio} {m:?}: {a}..{b} outside {lo}..{hi}");
            }
        }
    }
    let (w, h) = (96, 64);
    let (_, b) = range(&upscale_classic::resample(&inputs[0], Method::Lanczos3, w, h, 4.0, 1.0));
    assert!(b > 0.9 + 0.01, "Lanczos-3 rings: {b}");
}

/// The 10 %–90 % rise of a step ×4 is narrower than bilinear's.
#[test]
fn edges_are_narrower_than_bilinear() {
    let img = gray(16, 4, |x, _| if x < 8 { 0.0 } else { 1.0 });
    let rise = |out: &Image| {
        let row: Vec<f32> = (0..out.width).map(|x| out.get(i64::from(x), 8)[0]).collect();
        let first = row.iter().position(|v| *v > 0.1).unwrap();
        let last = row.iter().position(|v| *v >= 0.9).unwrap();
        last - first
    };
    let classic = up(&img, 4.0, &Opts::default());
    let bilinear = effectcraft_raster::resample(&img, 64, 16);
    assert!(rise(&classic) < rise(&bilinear), "classic {} bilinear {}", rise(&classic), rise(&bilinear));
}

/// A flat field comes back exactly flat from every method, ratio and the sharpening.
#[test]
fn a_flat_field_stays_flat() {
    let img = gray(13, 9, |_, _| 0.42);
    for m in Method::ALL {
        for ratio in [1.5, 2.0, 3.0, 4.0] {
            let (w, h) = upscale_classic::size_for(13, 9, ratio);
            let out = upscale_classic::sharpen(&upscale_classic::resample(&img, m, w, h, ratio, 1.0), 1.0);
            assert_eq!((out.width, out.height), (w, h));
            for p in &out.data {
                assert!((p[0] - 0.42).abs() < 1e-5 && (p[3] - 1.0).abs() < 1e-6, "{m:?} ×{ratio}: {p:?}");
            }
        }
    }
}

/// A zone plate box-downscaled ×2 and brought back: closer to the original than bilinear, and the
/// same bits on a second run.
#[test]
fn a_zone_plate_keeps_more_detail_than_bilinear() {
    let n = 128u32;
    let orig = gray(n, n, |x, y| {
        let (dx, dy) = (x as f32 + 0.5 - 64.0, y as f32 + 0.5 - 64.0);
        0.5 + 0.5 * ((dx * dx + dy * dy) * std::f32::consts::PI / 400.0).cos()
    });
    let low = gray(n / 2, n / 2, |x, y| {
        let s: f32 = [(0, 0), (1, 0), (0, 1), (1, 1)].iter().map(|(i, j)| orig.get(i64::from(2 * x + i), i64::from(2 * y + j))[0]).sum();
        s / 4.0
    });
    let mse = |a: &Image| a.data.iter().zip(&orig.data).map(|(p, q)| f64::from(p[0] - q[0]).powi(2)).sum::<f64>() / f64::from(n * n);
    let classic = up(&low, 2.0, &Opts::default());
    let bilinear = effectcraft_raster::resample(&low, n, n);
    assert!(mse(&classic) < mse(&bilinear), "classic {} bilinear {}", mse(&classic), mse(&bilinear));
    assert_eq!(classic.data, up(&low, 2.0, &Opts::default()).data, "deterministic");
}

#[derive(Default)]
struct Host {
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
    fn ai_step_failed(&self, why: &str) {
        self.failed.lock().unwrap().push(why.to_string());
    }
    fn output_scale(&self) -> Option<f64> {
        self.out
    }
}

fn run(vals: &[(&str, Value)], b: Buf, host: &Host) -> Buf {
    let spec = find(ai_upscale::ID).unwrap();
    let size = [f64::from(b.img.width), f64::from(b.img.height)];
    let mut pr = Params { values: spec.params.iter().map(|p| (p.id.to_string(), default_value(p, size))).collect() };
    for (k, v) in vals {
        assert!(pr.values.contains_key(*k), "unknown param {k}");
        pr.values.insert(k.to_string(), v.clone());
    }
    let ctx = EffectCtx { params: &pr, time: 0.0, layer_size: size, seed: 1, adjustment: false, env: EffectEnv { host: Some(host), ..Default::default() } };
    apply(spec, &ctx, b)
}

/// Classic sizes its result like a model's (`Buf::scale` × ratio, offset × ratio) at 2×, 4× and an
/// Auto ratio, without an AI runtime and without reporting a failure; Compare splits it.
#[test]
fn the_effect_sizes_its_result_like_a_model() {
    let img = gray(40, 30, |x, y| if (x / 5 + y / 5) % 2 == 0 { 0.2 } else { 0.8 });
    let classic = ("model", Value::Enum(ai_upscale::CLASSIC_INDEX));
    for (scale, host_out, ratio) in [(0u32, None, 2.0), (1, None, 4.0), (ai_upscale::SCALE_AUTO, Some(3.0), 3.0)] {
        let host = Host { out: host_out, ..Host::default() };
        let b = Buf { img: img.clone(), offset: [2.0, -3.0], scale: 1.0, draw_scale: 1.0 };
        let out = run(&[classic.clone(), ("scale", Value::Enum(scale))], b, &host);
        let (w, h) = upscale_classic::size_for(40, 30, ratio);
        assert_eq!((out.img.width, out.img.height, out.scale, out.offset), (w, h, ratio, [2.0 * ratio, -3.0 * ratio]), "scale {scale}");
        assert!(host.failed.lock().unwrap().is_empty(), "{:?}", host.failed.lock().unwrap());
    }
    let host = Host::default();
    let b = Buf { img: img.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 };
    let out = run(&[classic.clone(), ("scale", Value::Enum(0)), ("show", Value::Enum(1))], b, &host);
    assert_eq!(out.img.get(40, 10), [1.0; 4], "Compare's middle line");
    // Auto on a layer drawn no larger than its pixels passes through.
    let host = Host { out: Some(1.0), ..Host::default() };
    let out = run(&[classic], Buf { img: img.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }, &host);
    assert_eq!((out.img.width, out.scale), (40, 1.0));
}

/// Classic never fails: a result past `MAX_SIDE` gets the largest ratio that
/// fits (a model reports a failure there); Sharpness is part of the memory cache's key (a change
/// recomputes instead of handing back the other setting's pixels).
#[test]
fn classic_fits_max_side_and_its_controls_key_the_cache() {
    let classic = ("model", Value::Enum(ai_upscale::CLASSIC_INDEX));
    let wide = gray(9000, 2, |x, _| if (x / 3) % 2 == 0 { 0.2 } else { 0.8 });
    let host = Host::default();
    let out = run(&[classic.clone(), ("scale", Value::Enum(0))], Buf { img: wide, offset: [1.0, 0.0], scale: 1.0, draw_scale: 1.0 }, &host);
    let k = f64::from(ai_upscale::MAX_SIDE) / 9000.0;
    assert_eq!((out.img.width, out.img.height, out.scale, out.offset[0]), (ai_upscale::MAX_SIDE, 4, k, k));
    assert!(host.failed.lock().unwrap().is_empty(), "{:?}", host.failed.lock().unwrap());
    let img = gray(40, 30, |x, y| if (x / 5 + y / 5) % 2 == 0 { 0.2 } else { 0.8 });
    let sharp = |v: f64| {
        let b = Buf { img: img.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 };
        run(&[classic.clone(), ("scale", Value::Enum(0)), ("classicSharpness", Value::Scalar(v))], b, &Host::default()).img.data
    };
    let (soft, crisp) = (sharp(0.0), sharp(100.0));
    assert_ne!(soft, crisp, "Sharpness changes the result");
    assert_eq!(sharp(0.0), soft, "and each setting gets its own pixels back");
}

/// The Model popup keeps every saved index on its entry: Auto, the eight models, then Classic at
/// its fixed index; an instance saved on any of them reopens on it, and Classic's controls show
/// only for Classic.
#[test]
fn saved_model_indices_keep_their_entries() {
    let opts = ai_upscale::model_options();
    assert_eq!(opts.len(), ai_upscale::MODELS.len() + 2);
    assert_eq!(opts[0], "Auto");
    assert_eq!(opts[ai_upscale::CLASSIC_INDEX as usize], ai_upscale::CLASSIC.1);
    for (k, m) in ai_upscale::MODELS.iter().take(ai_upscale::MODELS_BEFORE_CLASSIC).enumerate() {
        assert_eq!(opts[k + 1], m.1, "index {} kept", k + 1);
        assert_eq!(ai_upscale::model_at(k as u32 + 1), Some(m.0));
    }
    assert_eq!(ai_upscale::model_at(0), None);
    assert_eq!(ai_upscale::model_at(ai_upscale::CLASSIC_INDEX), Some("classic"));
    assert!(!ai_upscale::MODELS.iter().any(|m| m.0 == ai_upscale::CLASSIC.0), "Classic stays out of the worker's list");
    let ids: Vec<&str> = (1..opts.len() as u32).map(|i| ai_upscale::model_at(i).unwrap()).collect();
    assert_eq!(ids, ai_upscale::POPUP_IDS, "Effect Controls' list is the popup's");
    let spec = find(ai_upscale::ID).unwrap();
    for i in 0..opts.len() as u32 {
        let mut next = 1;
        let mut g = instantiate(spec, &mut Ids(&mut next), spec.name, [16.0, 9.0]);
        g.get_mut("model").unwrap().value = Value::Enum(i);
        migrate::upgrade_instance(spec, &mut g, &mut Ids(&mut next), [16.0, 9.0]);
        let pr = g.get("model").unwrap();
        assert_eq!(pr.value, Value::Enum(i), "{i}");
        let ParamUi::Popup { options } = &pr.ui else { panic!("Model is a popup") };
        assert_eq!(options.iter().map(String::as_str).collect::<Vec<_>>(), opts);
        let shown = |p: &str| catalog::param_shown(ai_upscale::ID, p, &|id| (id == "model").then_some(Value::Enum(i)));
        assert_eq!(shown("classicSharpness"), i == ai_upscale::CLASSIC_INDEX, "{i}");
        assert_eq!(shown("classicAntiRing"), i == ai_upscale::CLASSIC_INDEX, "{i}");
        assert!(shown("scale"));
    }
}

/// Auto's model from the resolver's answer: the upscaler it names while one is installed (the
/// default, else the first installed one), else Classic (no AI): no AI runtime (no answer),
/// nothing installed, or Classic made the default. So Auto never fails for lack of a model.
#[test]
fn auto_means_classic_without_an_installed_upscaler() {
    use effectcraft_effects::ai_auto::{Resolved, Why};
    let r = |id: &str, why: Why| Some(Resolved { id: id.into(), why });
    assert_eq!(ai_upscale::auto_model_of(None), "classic", "no AI runtime");
    assert_eq!(ai_upscale::auto_model_of(r("compact", Why::NothingInstalled)), "classic", "nothing installed");
    assert_eq!(ai_upscale::auto_model_of(r("classic", Why::NothingInstalled)), "classic");
    assert_eq!(ai_upscale::auto_model_of(r("classic", Why::Default)), "classic", "Classic made the default");
    assert_eq!(ai_upscale::auto_model_of(r("compact", Why::Default)), "compact", "an installed default");
    assert_eq!(ai_upscale::auto_model_of(r("liveaction_span", Why::DefaultNotInstalled { default: "vhs2hd".into() })), "liveaction_span");
    assert_eq!(ai_upscale::auto_model_of(r("compact", Why::TooLarge { default: "bhi_realplksr".into() })), "compact");
}

/// `popup_index_of` is `model_at`'s inverse over the whole popup (Classic at its fixed index, the
/// models around it); Auto, an unknown and a retired id are Auto (0).
#[test]
fn popup_index_of_inverts_model_at() {
    let n = ai_upscale::model_options().len() as u32;
    for i in 1..n {
        let id = ai_upscale::model_at(i).unwrap();
        assert_eq!(ai_upscale::popup_index_of(id), i, "{id}");
    }
    assert_eq!(ai_upscale::popup_index_of("classic"), ai_upscale::CLASSIC_INDEX);
    for id in ["auto", "span", "nope", ""] {
        assert_eq!(ai_upscale::popup_index_of(id), 0, "{id}");
    }
}

fn ctx_run(vals: &[(&str, Value)], w: u32, h: u32, adjustment: bool) -> ai_upscale::Classic {
    let spec = find(ai_upscale::ID).unwrap();
    let size = [f64::from(w), f64::from(h)];
    let mut pr = Params { values: spec.params.iter().map(|p| (p.id.to_string(), default_value(p, size))).collect() };
    for (k, v) in vals {
        pr.values.insert(k.to_string(), v.clone());
    }
    let host = Host::default();
    let ctx = EffectCtx { params: &pr, time: 0.0, layer_size: size, seed: 1, adjustment, env: EffectEnv { host: Some(&host), ..Default::default() } };
    ai_upscale::classic_run(&ctx, w, h, 1.0)
}

/// `classic_run` (what the GPU kernels follow) makes the CPU render's decisions: Classic's ratio
/// and size (the `MAX_SIDE` fit included) and its controls; a model is the model path; an
/// adjustment layer and an empty buffer pass through.
#[test]
fn classic_run_shares_the_cpu_decisions() {
    use ai_upscale::{Classic, ClassicRun};
    let classic = ("model", Value::Enum(ai_upscale::CLASSIC_INDEX));
    let run = ctx_run(&[classic.clone(), ("scale", Value::Enum(0)), ("classicSharpness", Value::Scalar(20.0))], 40, 30, false);
    let opts = Opts { sharpness: 0.2, anti_ring: 1.0 };
    assert_eq!(run, Classic::Run(ClassicRun { ratio: 2.0, width: 80, height: 60, opts, compare: false }));
    let Classic::Run(r) = ctx_run(&[classic.clone(), ("scale", Value::Enum(1))], 9000, 10, false) else { panic!("Classic runs") };
    assert_eq!((r.width, r.ratio), (ai_upscale::MAX_SIDE, f64::from(ai_upscale::MAX_SIDE) / 9000.0), "fitted to MAX_SIDE");
    assert_eq!(ctx_run(&[("model", Value::Enum(1))], 40, 30, false), Classic::Model, "Compact");
    assert_eq!(ctx_run(std::slice::from_ref(&classic), 40, 30, true), Classic::PassThrough, "an adjustment layer");
    assert_eq!(ctx_run(&[classic], 0, 30, false), Classic::PassThrough, "an empty buffer");
}

/// `lanczos3_taps` are the CPU resample's own: a hand-made separable pass over them (rows, then
/// columns, edges repeated) is the clamped Lanczos-3 without its clamp; each index's weights sum
/// to 1 and its floor is left of its input point.
#[test]
fn lanczos3_taps_are_the_cpu_resample() {
    let img = gray(13, 9, |x, y| ((x * 7 + y * 3) % 11) as f32 / 10.0);
    for ratio in [2.0, 2.5, 4.0] {
        let (w, h) = upscale_classic::size_for(13, 9, ratio);
        let (tx, ty) = (upscale_classic::lanczos3_taps(w, ratio), upscale_classic::lanczos3_taps(h, ratio));
        assert_eq!((tx.len(), ty.len()), (w as usize, h as usize));
        for (o, t) in tx.iter().enumerate() {
            let s: f32 = t.weights.iter().sum();
            assert!((s - 1.0).abs() < 1e-5, "×{ratio} index {o}: weights sum to {s}");
            let c = (o as f64 + 0.5) / ratio - 0.5;
            assert_eq!(t.floor, c.floor() as i64, "×{ratio} index {o}");
        }
        let mut rows = Image::new(w, img.height);
        for y in 0..img.height {
            for (x, t) in tx.iter().enumerate() {
                let mut a = [0.0f32; 4];
                for (j, wt) in t.weights.iter().enumerate() {
                    let p = img.get_clamped(t.first + j as i64, i64::from(y));
                    for c in 0..4 {
                        a[c] += p[c] * wt;
                    }
                }
                rows.set(x as u32, y, a);
            }
        }
        let want = upscale_classic::resample(&img, Method::Lanczos3Clamped, w, h, ratio, 0.0);
        for (y, t) in ty.iter().enumerate() {
            for x in 0..w {
                let mut a = [0.0f32; 4];
                for (j, wt) in t.weights.iter().enumerate() {
                    let p = rows.get_clamped(i64::from(x), t.first + j as i64);
                    for c in 0..4 {
                        a[c] += p[c] * wt;
                    }
                }
                let got = a.map(|v| v.max(0.0));
                let exp = want.get(i64::from(x), y as i64);
                for c in 0..3 {
                    assert!((got[c] - exp[c]).abs() < 1e-6, "×{ratio} ({x}, {y}) channel {c}: {} vs {}", got[c], exp[c]);
                }
            }
        }
    }
}

/// regression: the sharpening ignores a channel flat to float rounding. An
/// unclamped resample leaves alpha at 1 − 1 ulp at some pixels; that alpha limited the lobe to 0
/// there (its limit was a ratio of two rounding errors), so those pixels weren't sharpened at all
/// and Sharpness drew speckle. Now the noisy alpha sharpens like the exact one.
#[test]
fn sharpening_ignores_float_noise_in_a_flat_channel() {
    let exact = gray(24, 16, |x, y| 0.2 + 0.6 * ((x * 3 + y * 5) % 7) as f32 / 6.0);
    let mut noisy = exact.clone();
    let below_one = 1.0 - f32::EPSILON / 2.0;
    for (i, p) in noisy.data.iter_mut().enumerate() {
        if i % 3 == 0 {
            p[3] = below_one;
        }
    }
    let (a, b) = (upscale_classic::sharpen(&exact, 1.0), upscale_classic::sharpen(&noisy, 1.0));
    assert_ne!(a.data, exact.data, "the pattern sharpens");
    for (i, (p, q)) in a.data.iter().zip(&b.data).enumerate() {
        for c in 0..3 {
            assert!((p[c] - q[c]).abs() < 1e-5, "pixel {i} channel {c}: {} sharpened, {} with alpha 1 − 1 ulp", p[c], q[c]);
        }
    }
}
