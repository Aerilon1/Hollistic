//! Pixel Motion Blur ▸ Method ▸ Vector Smear (`pmb_smear`).

use super::*;
use effectcraft_keyframe::Value;

const W: u32 = 512;
const H: u32 = 256;
/// The moving band's rows.
const BAND: std::ops::Range<u32> = 80..176;

/// Value noise on an 8 px lattice (no repeat a long shift could alias to), 0.2..0.8.
fn tex(x: f64, y: f64) -> f32 {
    let hash = |i: i64, j: i64| -> f64 {
        let mut v = (i.wrapping_mul(73_856_093) ^ j.wrapping_mul(19_349_663)) as u64;
        v ^= v >> 13;
        v = v.wrapping_mul(0x5bd1_e995);
        v ^= v >> 15;
        (v % 1000) as f64 / 1000.0
    };
    let (gx, gy) = (x / 8.0, y / 8.0);
    let (i, j) = (gx.floor() as i64, gy.floor() as i64);
    let (fx, fy) = (gx - gx.floor(), gy - gy.floor());
    let top = hash(i, j) * (1.0 - fx) + hash(i + 1, j) * fx;
    let bottom = hash(i, j + 1) * (1.0 - fx) + hash(i + 1, j + 1) * fx;
    (0.2 + 0.6 * (top * (1.0 - fy) + bottom * fy)) as f32
}

/// How the test layer changes from frame to frame (10 fps).
#[derive(Clone, Copy)]
enum Scene {
    /// The band moves `px` a frame over a still picture.
    Band(f64),
    /// Every frame is another picture (a new shot each frame).
    Cuts,
    /// The band's picture is new every frame (it can't be matched); the rest stands still.
    Flicker,
}

fn picture(scene: Scene, t: f64) -> Image {
    let frame = (t * 10.0).round();
    let mut img = Image::new(W, H);
    for y in 0..H {
        for x in 0..W {
            let (fx, fy) = (f64::from(x), f64::from(y));
            let band = BAND.contains(&y);
            let v = match scene {
                Scene::Band(px) if band => tex(fx - px * frame, fy),
                Scene::Cuts => tex(fx + 5000.0 * frame, fy + 3000.0 * frame),
                Scene::Flicker if band => tex(fx + 7919.0 * frame, fy),
                _ => tex(fx, fy),
            };
            img.data[(y * W + x) as usize] = [v, v, v, 1.0];
        }
    }
    img
}

struct Layer(Scene);
impl crate::EffectHost for Layer {
    fn layer(&self, _: u64, _: bool) -> Option<crate::LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn self_at(&self, t: f64, _: usize) -> Option<Buf> {
        Some(Buf { img: picture(self.0, t), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 })
    }
}

fn run(scene: Scene, method: u32) -> Image {
    let host = Layer(scene);
    let env = crate::EffectEnv { host: Some(&host), frame_rate: 10.0, comp_time: 1.0, ..Default::default() };
    let vals = [("shutterControl", Value::Enum(1)), ("shutterAngle", Value::Scalar(180.0)), (METHOD, Value::Enum(method))];
    crate::run_fx("ec.time.pixelmotionblur", &vals, picture(scene, 1.0), 1.0, env).img
}

/// The band blurred as a 180° shutter shows it: the picture averaged over half a frame's travel.
fn truth(px: f64) -> Image {
    let n = 64;
    let mut acc = Image::new(W, H);
    for k in 0..n {
        let s = (k as f64 / (n - 1) as f64 - 0.5) * 0.5;
        for y in BAND {
            for x in 0..W {
                acc.data[(y * W + x) as usize][0] += tex(f64::from(x) - px * (10.0 + s), f64::from(y)) / n as f32;
            }
        }
    }
    acc
}

/// Mean error of `a` against `b` inside the band, away from the frame's sides.
fn err(a: &Image, b: &Image) -> f32 {
    let (mut e, mut n) = (0.0, 0.0);
    for y in BAND.start + 16..BAND.end - 16 {
        for x in 128..384u32 {
            let i = (y * W + x) as usize;
            e += (a.data[i][0] - b.data[i][0]).abs();
            n += 1.0;
        }
    }
    e / n
}

/// A band moving 96 px a frame over a still picture smears along its motion (close to the
/// shutter's true blur); the sampled frames method ghosts it into see-through copies.
#[test]
fn a_fast_moving_part_smears_along_its_motion() {
    let scene = Scene::Band(96.0);
    let want = truth(96.0);
    let sharp = err(&picture(scene, 1.0), &want);
    let (smear, sampled) = (err(&run(scene, SMEAR), &want), err(&run(scene, 0), &want));
    assert!(smear < sharp * 0.5, "smear {smear} sharp {sharp} sampled {sampled}");
    assert!(smear < sampled * 0.75, "smear {smear} sampled {sampled}");
}

/// The still part of the frame stays sharp.
#[test]
fn the_still_part_stays_sharp() {
    let out = run(Scene::Band(96.0), SMEAR);
    let now = picture(Scene::Band(96.0), 1.0);
    let e: f32 = (8..64u32)
        .flat_map(|y| (128..384u32).map(move |x| (y, x)))
        .map(|(y, x)| (out.data[(y * W + x) as usize][0] - now.data[(y * W + x) as usize][0]).abs())
        .sum::<f32>()
        / (56.0 * 256.0);
    assert!(e < 0.01, "{e}");
}

/// Fail-safe: a frame between two other shots, and a part whose picture can't be matched in its
/// neighbours, stay sharp (no motion) instead of mixing in the other pictures.
#[test]
fn unmatched_pictures_stay_sharp() {
    for scene in [Scene::Cuts, Scene::Flicker] {
        let out = run(scene, SMEAR);
        let now = picture(scene, 1.0);
        let e = err(&out, &now);
        assert!(e < 0.01, "{e}");
    }
}

#[test]
fn a_motion_resamples_with_its_vectors_scaled() {
    let mut m = Motion::zero(4, 2);
    m.v.iter_mut().for_each(|v| *v = [2.0, -1.0]);
    let r = resample(&m, 8, 4);
    assert_eq!((r.w, r.h), (8, 4));
    assert!(r.v.iter().all(|v| (v[0] - 4.0).abs() < 1e-5 && (v[1] + 2.0).abs() < 1e-5), "{:?}", r.v);
}

#[test]
fn smoothing_spreads_a_lone_vector_and_keeps_a_uniform_one() {
    let mut m = Motion::zero(5, 1);
    m.v[2] = [5.0, 0.0];
    m.occ[2] = true;
    let s = smooth(m, 2);
    assert!(s.v.iter().all(|v| v[0] > 0.9 && v[0] < 2.6), "{:?}", s.v);
    assert!(s.occ.iter().all(|o| !o));
    let mut u = Motion::zero(3, 3);
    u.v.iter_mut().for_each(|v| *v = [1.0, 2.0]);
    assert!(smooth(u, 4).v.iter().all(|v| (v[0] - 1.0).abs() < 1e-6 && (v[1] - 2.0).abs() < 1e-6));
}

#[test]
fn blur_aborts_when_cancelled_and_scales_working_grid_on_preview() {
    struct ScaledHost {
        scene: Scene,
        scale: f64,
        cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
        self_calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }
    impl crate::EffectHost for ScaledHost {
        fn layer(&self, _: u64, _: bool) -> Option<crate::LayerPixels> {
            None
        }
        fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
            None
        }
        fn self_at(&self, t: f64, _: usize) -> Option<Buf> {
            self.self_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Some(Buf { img: picture(self.scene, t), offset: [0.0; 2], scale: self.scale, draw_scale: 1.0 })
        }
        fn cancelled(&self) -> bool {
            self.cancelled.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    let cancelled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let self_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let host = ScaledHost { scene: Scene::Band(48.0), scale: 0.25, cancelled: cancelled.clone(), self_calls: self_calls.clone() };
    let env = crate::EffectEnv { host: Some(&host), frame_rate: 10.0, comp_time: 1.0, ..Default::default() };
    let vals = [("shutterControl", Value::Enum(1)), ("shutterAngle", Value::Scalar(180.0)), (METHOD, Value::Enum(SMEAR))];
    let aborted = crate::run_fx("ec.time.pixelmotionblur", &vals, picture(Scene::Band(48.0), 1.0), 0.25, env);
    assert_eq!((aborted.img.width, aborted.img.height), (W, H));
    assert_eq!(self_calls.load(std::sync::atomic::Ordering::SeqCst), 0, "pre-cancelled host aborts before decoding neighbor frames");

    cancelled.store(false, std::sync::atomic::Ordering::SeqCst);
    let res = crate::run_fx("ec.time.pixelmotionblur", &vals, picture(Scene::Band(48.0), 1.0), 0.25, env);
    assert_eq!((res.img.width, res.img.height), (W, H));
    assert_eq!(self_calls.load(std::sync::atomic::Ordering::SeqCst), 3);
    assert_eq!(work_size_for(960, 540, 480), (480, 270));
}
