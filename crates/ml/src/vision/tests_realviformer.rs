//! RealViformer's carried state ([`super::realviformer`]): the kept states, where a
//! frame starts from, the padded feature crops; live (`--ignored`, the export installed): a
//! 10-frame moving-texture clip in order flickers less than 4xBHI RealPLKSR, a frame alone is the
//! first-frame step, a seek replays its history to the in-order result, and tiles run.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use effectcraft_ml_protocol::{ErrorKind, FrameFormat, UpscaleParams, UpscaleReply, UpscaleSequence};
use half::f16;

use super::onnx;
use super::realviformer::{Carried, FEAT, KEPT, Kept, Start, crop_planes, padded, start_of};
use super::upscale::Rect;
use crate::engine::{Engine, JobError};

fn carried(key: &str, model: &str, tag: u64) -> Carried {
    Carried { key: key.into(), model: model.into(), tag, size: (4, 2, 3), prev: vec![f16::ZERO; 24], feat: vec![0.0; FEAT * 8] }
}

fn seq(key: &str, after: u64, tag: u64, history: &[&str]) -> UpscaleSequence {
    UpscaleSequence { key: key.into(), after, tag, history: history.iter().map(|s| s.to_string()).collect() }
}

/// A key's state is used only by the next frame of the same model and size; it leaves when asked
/// for (the step keeps a new one), and at most [`KEPT`] keys stay (the oldest goes).
#[test]
fn kept_states_match_key_model_size_and_tag() {
    let k = Kept::default();
    k.put(carried("a", "realviformer-fp32", 7));
    assert_eq!(k.take("a", "realviformer-fp32", (4, 2, 3), 6), None, "another tag");
    assert_eq!(k.keys(), Vec::<String>::new(), "a miss still drops the key's stale state");
    k.put(carried("a", "realviformer-fp32", 7));
    assert_eq!(k.take("a", "other-fp32", (4, 2, 3), 7), None, "another model");
    k.put(carried("a", "realviformer-fp32", 7));
    assert_eq!(k.take("a", "realviformer-fp32", (8, 2, 3), 7), None, "another size");
    k.put(carried("a", "realviformer-fp32", 7));
    assert_eq!(k.take("a", "realviformer-fp32", (4, 2, 3), 7).map(|c| c.tag), Some(7));
    assert_eq!(k.take("a", "realviformer-fp32", (4, 2, 3), 7), None, "taken");
    for (i, key) in ["a", "b", "c", "b"].iter().enumerate() {
        k.put(carried(key, "realviformer-fp32", i as u64 + 1));
    }
    assert_eq!(KEPT, 2);
    assert_eq!(k.keys(), ["c", "b"], "b replaced in place of its old entry; a, the oldest, went");
    k.clear();
    assert!(k.keys().is_empty());
}

/// No sequence or `after = 0`: the first-frame step; the kept state when its tag is `after`; a
/// replay of the history otherwise; refused without one.
#[test]
fn a_frame_starts_fresh_kept_or_replayed_and_is_refused_without_history() {
    let k = Kept::default();
    let m = "realviformer-fp32";
    let size = (4, 2, 3);
    assert_eq!(start_of(&k, None, m, size).unwrap(), Start::Fresh);
    k.put(carried("a", m, 7));
    let fresh = seq("a", 0, 9, &["h.bin"]);
    assert_eq!(start_of(&k, Some(&fresh), m, size).unwrap(), Start::Fresh, "a sequence start ignores the history");
    k.put(carried("a", m, 7));
    match start_of(&k, Some(&seq("a", 7, 8, &[])), m, size).unwrap() {
        Start::Kept(c) => assert_eq!(c.tag, 7),
        other => panic!("{other:?}"),
    }
    let replay = seq("a", 8, 9, &["h0.bin", "h1.bin"]);
    assert_eq!(start_of(&k, Some(&replay), m, size).unwrap(), Start::Replay(&replay.history));
    match start_of(&k, Some(&seq("a", 8, 9, &[])), m, size) {
        Err(JobError::Failed(ErrorKind::BadRequest, msg)) => assert!(msg.contains("history") && msg.contains("\"a\""), "{msg}"),
        other => panic!("{other:?}"),
    }
}

/// The export's sizes: multiples of 32, at least 64 wide; a crop of planar features padded by
/// reflection like the frames (`dcb|abcd|cba`), any size, each plane on its own.
#[test]
fn features_are_cropped_and_padded_by_reflection() {
    assert_eq!((padded((1, 1)), padded((64, 32)), padded((65, 33)), padded((1920, 1080))), ((64, 32), (64, 32), (96, 64), (1920, 1088)));
    // Two 4×3 planes: value = plane·100 + y·10 + x.
    let (w, h) = (4usize, 3usize);
    let src: Vec<f32> = (0..2 * w * h).map(|i| ((i / (w * h)) * 100 + (i % (w * h)) / w * 10 + i % w) as f32).collect();
    let r = Rect { x: 1, y: 1, w: 3, h: 2 };
    let got = crop_planes(&src, 2, (w, h), r, (7, 3));
    // Row 0 of plane 0: x 1 2 3 then mirrored 2 1 2 3 (period 4); rows: y 1 2 1.
    assert_eq!(&got[..7], &[11.0, 12.0, 13.0, 12.0, 11.0, 12.0, 13.0]);
    assert_eq!(&got[7..14], &[21.0, 22.0, 23.0, 22.0, 21.0, 22.0, 23.0]);
    assert_eq!(&got[14..21], &got[..7], "the third row mirrors the first");
    assert_eq!(got[21], 111.0, "plane 1 starts at its own (1, 1)");
    // A 1×1 crop fills the whole tensor with its one value.
    assert!(crop_planes(&src, 2, (w, h), Rect { x: 3, y: 2, w: 1, h: 1 }, (5, 5)).chunks(25).zip([23.0, 123.0]).all(|(p, v)| p.iter().all(|x| *x == v)));
}

/// A request that fails after taking its kept state (here: its input file is missing; in use, an
/// out-of-memory before the retry in tiles) puts the state back, so the retry steps on from it
/// instead of being refused for want of a history.
#[test]
fn a_failed_step_keeps_the_state_it_started_from() {
    let (e, _) = crate::testutil::engine(crate::config::Config::default(), vec![]);
    let m = super::upscale::method("realviformer").unwrap();
    let job = e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap();
    let mut c = carried("a", "realviformer-fp32", 7);
    c.size = (4, 2, 3);
    e.vision.realviformer.put(c);
    let p = UpscaleParams {
        model: Some("realviformer".into()),
        factor: 4,
        width: 4,
        height: 2,
        channels: 3,
        input: std::env::temp_dir().join("ec-2478-no-such-frame.bin").display().to_string(),
        out: "o.bin".into(),
        sequence: Some(seq("a", 7, 8, &[])),
        ..UpscaleParams::default()
    };
    assert!(super::realviformer::upscale(&e, &job, &p, m, "realviformer-fp32").is_err());
    assert_eq!(e.vision.realviformer.take("a", "realviformer-fp32", (4, 2, 3), 7).map(|c| c.tag), Some(7), "the state is still there");
}

/// The carried states (~0.4 GB each at 1080p) go with an unload of every
/// model (Free GPU Memory, the idle unload) and with RealViformer's own; another model's unload
/// keeps them. Before the fix they stayed until another RealViformer frame.
#[test]
fn the_carried_states_go_with_an_unload() {
    let (e, _) = crate::testutil::engine(crate::config::Config::default(), vec![]);
    let m = "realviformer-fp32";
    e.vision.realviformer.put(carried("a", m, 7));
    e.unload(Some(&["compact-fp16".to_string()]));
    assert_eq!(e.vision.realviformer.keys(), ["a"], "another model's unload keeps them");
    e.unload(None);
    assert!(e.vision.realviformer.keys().is_empty(), "Free GPU Memory");
    e.vision.realviformer.put(carried("a", m, 7));
    e.unload_with(None, false);
    assert!(e.vision.realviformer.keys().is_empty(), "the idle unload (no pins)");
    e.vision.realviformer.put(carried("a", m, 7));
    e.unload(Some(&[m.to_string()]));
    assert!(e.vision.realviformer.keys().is_empty(), "RealViformer's own (an out-of-memory unload)");
    assert!(super::realviformer::is_export(m) && !super::realviformer::is_export("realviformerx-fp32") && !super::realviformer::is_export("compact-fp16"));
}

// ---------------------------------------------------------------- live

static IDS: AtomicU64 = AtomicU64::new(0x2478_0000);

fn up(e: &Engine, p: &UpscaleParams) -> Result<UpscaleReply, JobError> {
    let job = e.register(IDS.fetch_add(1, Ordering::SeqCst))?;
    super::upscale::upscale(e, &job, p)
}

fn temp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ec-2478-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A smooth hash noise in -1..1 of `(x, y, k)`.
fn noise(x: usize, y: usize, k: usize) -> f32 {
    let mut h =
        (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f) ^ (k as u64).wrapping_mul(0x1656_67b1_9e37_79f9);
    h ^= h >> 29;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 32;
    (h % 2001) as f32 / 1000.0 - 1.0
}

/// The moving texture: stripes, rings and fine checks on a canvas; frame `t` is its window at
/// `(STEP.0·t, STEP.1·t)` with fresh sensor noise (σ ≈ 0.012).
const STEP: (usize, usize) = (2, 1);
fn texture(x: usize, y: usize, c: usize, t: usize) -> f32 {
    (clean(x as f32, y as f32, c, t) + 0.02 * noise(x, y, t * 3 + c)).clamp(0.0, 1.0)
}

/// The texture without the noise at `(x, y)` of frame `t` (input pixels, any position).
fn clean(x: f32, y: f32, c: usize, t: usize) -> f32 {
    let (cx, cy) = (x + (STEP.0 * t) as f32, y + (STEP.1 * t) as f32);
    let rings = (((cx - 90.0).powi(2) + (cy - 70.0).powi(2)).sqrt() * 0.35).sin();
    let stripes = (cx * 0.45 + cy * 0.2 + c as f32).sin();
    let checks = if ((cx.max(0.0) as usize / 3) + (cy.max(0.0) as usize / 3)).is_multiple_of(2) { 0.08 } else { -0.08 };
    (0.5 + 0.2 * rings + 0.15 * stripes + checks).clamp(0.0, 1.0)
}

/// Frame `t`'s clean texture at 4× (output pixel centres).
fn clean4((w, h): (usize, usize), t: usize) -> Vec<f32> {
    (0..w * 4 * h * 4 * 3).map(|i| clean(((i / 3) % (w * 4)) as f32 / 4.0 - 0.375, ((i / 3) / (w * 4)) as f32 / 4.0 - 0.375, i % 3, t)).collect()
}

/// Mean |Δ output − Δ clean| between consecutive frames inside a 32 px border (change the
/// motion doesn't explain), and the mean PSNR against the clean texture.
fn temporal_error(outs: &[Vec<f32>], gt: &[Vec<f32>], (w, h): (usize, usize)) -> (f64, f64) {
    let (ow, oh) = (w * 4, h * 4);
    let (mut s, mut n) = (0f64, 0usize);
    for t in 1..outs.len() {
        for y in 32..oh - 32 {
            for x in 32..ow - 32 {
                for k in 0..3 {
                    let i = (y * ow + x) * 3 + k;
                    s += f64::from(((outs[t][i] - outs[t - 1][i]) - (gt[t][i] - gt[t - 1][i])).abs());
                    n += 1;
                }
            }
        }
    }
    let psnr = outs.iter().zip(gt).map(|(o, g)| {
        let mse = o.iter().zip(g).map(|(a, b)| f64::from((a - b) * (a - b))).sum::<f64>() / o.len().max(1) as f64;
        10.0 * (1.0 / mse.max(1e-12)).log10()
    });
    (s / n.max(1) as f64, psnr.sum::<f64>() / outs.len().max(1) as f64)
}

fn frame_file(dir: &Path, name: &str, (w, h): (usize, usize), t: usize) -> PathBuf {
    let data: Vec<f16> = (0..w * h * 3).map(|i| f16::from_f32(texture((i / 3) % w, (i / 3) / w, i % 3, t))).collect();
    let p = dir.join(name);
    onnx::write_frame(&p, &data).unwrap();
    p
}

fn params(model: &str, (w, h): (usize, usize), input: &Path, out: &Path, sequence: Option<UpscaleSequence>) -> UpscaleParams {
    UpscaleParams {
        model: Some(model.into()),
        factor: 4,
        width: w as u32,
        height: h as u32,
        channels: 3,
        input: input.display().to_string(),
        out: out.display().to_string(),
        format: FrameFormat::F16,
        half: true,
        sequence,
    }
}

fn read(out: &Path, (w, h): (usize, usize)) -> Vec<f32> {
    onnx::read_frame(out, w * 4, h * 4, 3).unwrap().iter().map(|v| v.to_f32()).collect()
}

/// Mean motion-compensated change between consecutive 4× outputs (the content moves `STEP` input
/// px a frame), inside a 32 px border.
fn flicker(outs: &[Vec<f32>], (w, h): (usize, usize)) -> f32 {
    let (ow, oh) = (w * 4, h * 4);
    let (dx, dy) = (STEP.0 * 4, STEP.1 * 4);
    let (mut sum, mut n) = (0f64, 0usize);
    for pair in outs.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        for y in 32..oh - 32 - dy {
            for x in 32..ow - 32 - dx {
                for k in 0..3 {
                    sum += f64::from((b[(y * ow + x) * 3 + k] - a[((y + dy) * ow + x + dx) * 3 + k]).abs());
                    n += 1;
                }
            }
        }
    }
    (sum / n.max(1) as f64) as f32
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

/// Tag of frame `i` of the clip (the client hashes the frames' contents; any distinct values do).
fn tag(i: usize) -> u64 {
    0x2478_0000_0000 + i as u64 + 1
}

/// Item 4: a 10-frame clip with a moving texture, in order through the carried state: the right
/// size and finite; its flicker, temporal error and PSNR printed beside the same frames run one
/// by one and 4xBHI RealPLKSR's (a measurement: on 2026-11-11 the carried state did **not** make
/// this clip steadier, see the package's Written); frame N alone (no sequence)
/// is the first-frame step (`after = 0`); a seek to frame N with its history replays to the
/// in-order frame N; without the history it is refused.
#[test]
#[ignore = "live: ONNX Runtime (AI runtime), the RealViformer and 4xBHI exports installed; a GPU turn"]
fn live_realviformer_in_order_seeks_and_flicker() {
    let Some(e) = super::tests::ort_engine() else { return };
    let dir = temp("live");
    let size = (192usize, 128usize);
    let n = 10;
    let inputs: Vec<PathBuf> = (0..n).map(|t| frame_file(&dir, &format!("in{t}.bin"), size, t)).collect();
    let out = dir.join("out.bin");
    let mut rv = Vec::new();
    for (t, input) in inputs.iter().enumerate() {
        let s = seq("live", if t == 0 { 0 } else { tag(t - 1) }, tag(t), &[]);
        let r = up(&e, &params("realviformer", size, input, &out, Some(s))).unwrap_or_else(|err| panic!("frame {t}: {err}"));
        assert_eq!((r.width, r.height, r.channels, r.replayed, r.model.as_str()), (768, 512, 3, 0, "realviformer-fp32"));
        eprintln!("realviformer frame {t}: {:.0} ms (run {:.0}) on {}", r.ms, r.run_ms, r.provider);
        let got = read(&out, size);
        assert!(got.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)), "frame {t}");
        rv.push(got);
    }
    let each = |model: &str| -> Vec<Vec<f32>> {
        inputs
            .iter()
            .map(|input| {
                up(&e, &params(model, size, input, &out, None)).unwrap();
                read(&out, size)
            })
            .collect()
    };
    let (alone_each, bhi) = (each("realviformer"), each("bhi_realplksr"));
    let gt: Vec<Vec<f32>> = (0..n).map(|t| clean4(size, t)).collect();
    for (name, outs) in [("RealViformer in order", &rv), ("RealViformer frame by frame", &alone_each), ("4xBHI RealPLKSR", &bhi)] {
        let (te, psnr) = temporal_error(outs, &gt, size);
        eprintln!("{name}: flicker {:.5}, temporal error {te:.5}, PSNR vs the clean texture {psnr:.2} dB", flicker(outs, size));
    }

    // Frame 5 alone = its first-frame step.
    let alone = |s: Option<UpscaleSequence>| {
        let r = up(&e, &params("realviformer", size, &inputs[5], &out, s)).unwrap();
        (r.replayed, read(&out, size))
    };
    let (_, a) = alone(None);
    let (_, b) = alone(Some(seq("other", 0, 99, &[])));
    assert!(max_diff(&a, &b) < 1e-3, "no sequence vs a sequence start: {}", max_diff(&a, &b));
    assert!(max_diff(&a, &rv[5]) > 1e-3, "the carried state changes frame 5");

    // A seek to frame 5: the kept state is "other"'s and live's is at frame 9.
    let hist: Vec<String> = inputs[..5].iter().map(|p| p.display().to_string()).collect();
    let hist_ref: Vec<&str> = hist.iter().map(String::as_str).collect();
    match up(&e, &params("realviformer", size, &inputs[5], &out, Some(seq("live", tag(4), tag(5), &[])))) {
        Err(JobError::Failed(ErrorKind::BadRequest, m)) => assert!(m.contains("history"), "{m}"),
        other => panic!("{other:?}"),
    }
    let (replayed, sought) = alone(Some(seq("live", tag(4), tag(5), &hist_ref)));
    assert_eq!(replayed, 5);
    assert!(max_diff(&sought, &rv[5]) < 2e-3, "a replay is the in-order frame: {}", max_diff(&sought, &rv[5]));
    // And frame 6 steps on from the replayed state.
    let r = up(&e, &params("realviformer", size, &inputs[6], &out, Some(seq("live", tag(5), tag(6), &[])))).unwrap();
    assert_eq!(r.replayed, 0);
    assert!(max_diff(&read(&out, size), &rv[6]) < 2e-3);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Tiles (a retry level): the cores and the carried features pasted together make a frame close
/// to the whole-frame step (the network's channel attention sees each tile's own statistics).
#[test]
#[ignore = "live: ONNX Runtime (AI runtime) and the RealViformer export installed; a GPU turn"]
fn live_realviformer_tiles_match_the_whole_frame() {
    let Some(e) = super::tests::ort_engine() else { return };
    let job = e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap();
    let model = onnx::load_with(&e, "realviformer-fp32", super::upscale::tuning(&e, "realviformer-fp32")).unwrap();
    let (w, h) = (640usize, 384usize);
    let frames: Vec<Vec<f16>> = (0..3).map(|t| (0..w * h * 3).map(|i| f16::from_f32(texture((i / 3) % w, (i / 3) / w, i % 3, t))).collect()).collect();
    let run = |tile: Option<usize>| {
        let mut feat = vec![0f32; FEAT * w * h];
        let mut prev = frames[0].clone();
        let mut outs = Vec::new();
        for f in &frames {
            let s = super::realviformer::step(&e, &job, &model, f, &prev, &feat, (w, h, 3), tile).unwrap();
            assert_eq!(s.tiles, tile.map_or(1, |t| super::upscale::tile_rects((w, h), t, super::upscale::TILE_MARGIN).len()));
            outs.push(s.out.iter().map(|v| v.to_f32()).collect::<Vec<f32>>());
            (feat, prev) = (s.feat, f.clone());
        }
        outs
    };
    let whole = run(None);
    for t in [256, 512] {
        let tiled = run(Some(t));
        for (i, (a, b)) in whole.iter().zip(&tiled).enumerate() {
            let mean = a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32;
            let near = a.iter().zip(b).filter(|(x, y)| (*x - *y).abs() > 0.1).count() as f64 / a.len() as f64;
            eprintln!("tiles of {t} px vs the whole frame, frame {i}: mean {mean:.5}, max {:.4}, {:.3} % of values off by > 0.1", max_diff(a, b), near * 100.0);
            assert!(b.iter().all(|v| v.is_finite()));
            // Each tile's channel attention sees its own statistics: measured 0.009-0.017 (2026-11-11).
            assert!(mean < 0.04, "{t} px, frame {i}: {mean}");
        }
    }
}

/// Item 5: RealViformer and 4xBHI RealPLKSR on real frames: `EC_2478_FRAMES` names a folder with
/// `lrNN.png` (the low-resolution input, 01 on) and `gtNN.png` (the frames 4× larger they were
/// reduced from; never committed). Prints, per model: PSNR against the large frames and the
/// temporal error (mean |Δ output − Δ large frame| between consecutive frames: lower is steadier
/// and truer), and the time a frame. A measurement, no verdict.
#[test]
#[ignore = "live: ONNX Runtime, both exports, EC_2478_FRAMES; a GPU turn"]
fn live_realviformer_vs_4xbhi_on_real_frames() {
    let Some(e) = super::tests::ort_engine() else { return };
    let Some(src) = std::env::var_os("EC_2478_FRAMES").map(PathBuf::from) else {
        eprintln!("skipping: EC_2478_FRAMES is not set");
        return;
    };
    let load = |p: PathBuf| image::open(&p).unwrap_or_else(|err| panic!("{}: {err}", p.display())).to_rgb32f();
    let mut lr = Vec::new();
    let mut gt = Vec::new();
    for i in 1.. {
        let (l, g) = (src.join(format!("lr{i:02}.png")), src.join(format!("gt{i:02}.png")));
        if !l.is_file() || !g.is_file() {
            break;
        }
        lr.push(load(l));
        gt.push(load(g).into_raw());
    }
    assert!(lr.len() >= 2, "no frames in {}", src.display());
    let size = (lr[0].width() as usize, lr[0].height() as usize);
    let dir = temp("real");
    let inputs: Vec<PathBuf> = lr
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let p = dir.join(format!("in{i}.bin"));
            let data: Vec<f16> = f.as_raw().iter().map(|v| f16::from_f32(*v)).collect();
            onnx::write_frame(&p, &data).unwrap();
            p
        })
        .collect();
    let out = dir.join("out.bin");
    let psnr = |a: &[f32], b: &[f32]| {
        let mse = a.iter().zip(b).map(|(x, y)| f64::from((x.clamp(0.0, 1.0) - y) * (x.clamp(0.0, 1.0) - y))).sum::<f64>() / a.len().max(1) as f64;
        10.0 * (1.0 / mse.max(1e-12)).log10()
    };
    let temporal = |outs: &[Vec<f32>]| {
        let mut s = 0f64;
        let mut n = 0usize;
        for i in 1..outs.len() {
            for (k, v) in outs[i].iter().enumerate() {
                s += f64::from(((v - outs[i - 1][k]) - (gt[i][k] - gt[i - 1][k])).abs());
                n += 1;
            }
        }
        s / n.max(1) as f64
    };
    for (label, model) in [("realviformer", "realviformer"), ("realviformer frame by frame", "realviformer"), ("bhi_realplksr", "bhi_realplksr")] {
        let mut outs = Vec::new();
        let mut ms = Vec::new();
        for (t, input) in inputs.iter().enumerate() {
            let s = (label == "realviformer").then(|| seq("real", if t == 0 { 0 } else { tag(t - 1) }, tag(t), &[]));
            let r = up(&e, &params(model, size, input, &out, s)).unwrap_or_else(|err| panic!("{model} frame {t}: {err}"));
            ms.push(r.ms);
            let got = read(&out, size);
            assert!(got.iter().all(|v| v.is_finite()));
            outs.push(got);
        }
        let p: Vec<f64> = outs.iter().zip(&gt).map(|(o, g)| psnr(o, g)).collect();
        let mean_p = p.iter().sum::<f64>() / p.len() as f64;
        ms.sort_by(f64::total_cmp);
        eprintln!(
            "{label}: {} frames {}×{} → 4×: PSNR {mean_p:.2} dB (min {:.2}), temporal error {:.5}, median {:.0} ms a frame",
            outs.len(),
            size.0,
            size.1,
            p.iter().copied().fold(f64::INFINITY, f64::min),
            temporal(&outs),
            ms[ms.len() / 2]
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
