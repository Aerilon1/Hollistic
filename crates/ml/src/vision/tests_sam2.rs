//! The SAM 2.1 spike's tests: the memory bank's schedule and the token choice
//! (plain unit tests), and the `--ignored` parity and speed measurements on this machine:
//!
//! `cargo test -p effectcraft-ml --profile gate --features cuda --lib vision::sam2 -- --ignored --nocapture --test-threads=1`
//!
//! with the runtime's `cuda\bin` on `PATH`. They read the exports, fixtures and reference masks
//! from `model-export/sam2` (`EFFECTCRAFT_SAM2_DIR`: elsewhere; made by `export_sam2.py` and
//! `reference_sam2.py`, outside git) and skip when those are missing. `EFFECTCRAFT_SAM2_SIZES`
//! (comma-separated, default `tiny,base_plus`) picks the model sizes.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use super::*;
use crate::memory::{self, PeakSampler};
use crate::vision::onnx::Tuning;
use crate::vision::resize::resize_bilinear;
use crate::vision::tests::ort_engine;

fn mem(v: f32) -> Memory {
    Memory::new(&[v; 4], &[v; HIDDEN])
}

/// The schedule of `_prepare_memory_conditioned_features` for a click on frame 0 and forward
/// tracking: the conditioning frame first (t_pos 0), then the previous six frames oldest first
/// (t_pos 1..6), skipping frames not tracked; pointers: the conditioning frame's, then up to 15
/// previous frames, normalised by min(frames, 16) − 1.
#[test]
fn the_memory_bank_follows_sam2s_schedule() {
    let mut b = MemoryBank::new(30);
    b.add_conditioning(0, mem(0.0));
    let i = b.inputs(1);
    assert_eq!(i.tpos, vec![0.0]);
    assert_eq!(i.ptr_tpos, vec![1.0 / 15.0]);
    for f in 1..10 {
        b.add(f, mem(f as f32));
    }
    let i = b.inputs(10);
    // Frames 4..9 back to front: t_pos 1 is frame 4 (six back), t_pos 6 frame 9.
    assert_eq!(i.tpos, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let firsts: Vec<f32> = i.feats.chunks(4).map(|c| c[0]).collect();
    assert_eq!(firsts, vec![0.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    // Pointers: frame 0 (10 back), then frames 9, 8, …, 1 (it stops at frame 0, a conditioning
    // frame, which isn't listed twice).
    let p: Vec<f32> = i.ptr_tpos.iter().map(|t| (t * 15.0).round()).collect();
    assert_eq!(p, vec![10.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    assert_eq!(i.pointers.len(), 10 * HIDDEN);
    assert_eq!(i.pointers[HIDDEN], 9.0);
    // Far along: 15 previous pointers at most, and old frames are dropped from the bank.
    for f in 10..40 {
        b.add(f, mem(f as f32));
    }
    let i = b.inputs(40);
    assert_eq!(i.pointer_count(), 16);
    assert_eq!(i.frames(), 7);
    assert_eq!(b.len(), 1 + 16);
    assert!(!b.is_empty() && MemoryBank::new(1).is_empty());
    // A short clip normalises by its own length; a missing frame is skipped.
    let mut s = MemoryBank::new(5);
    s.add_conditioning(0, mem(0.0));
    s.add(2, mem(2.0));
    let i = s.inputs(3);
    assert_eq!(i.tpos, vec![0.0, 6.0]);
    assert_eq!(i.ptr_tpos, vec![3.0 / 4.0, 1.0 / 4.0]);
}

#[test]
fn memory_features_are_kept_as_bfloat16() {
    let m = Memory::new(&[1.0 + 1.0 / 512.0, 3.0], &[0.5]);
    // bfloat16 has 8 bits of mantissa: 1 + 2⁻⁹ rounds to even, 1.0.
    assert_eq!(m.features.iter().map(|v| v.to_f32()).collect::<Vec<_>>(), vec![1.0, 3.0]);
}

#[test]
fn the_token_choice_follows_the_mask_decoder() {
    let plane = |v: f32| vec![v; LOW * LOW];
    let mut masks = plane(5.0);
    masks.extend(plane(1.0));
    masks.extend(plane(2.0));
    masks.extend(plane(3.0));
    let d = Decoded { masks, iou: [0.9, 0.2, 0.8, 0.5], pointers: vec![0.0; 4 * HIDDEN], object_score: 1.0 };
    assert_eq!(d.pick(true), (2, 2));
    // Token 0 stable: it is used; its pointer is always token 0's in single-mask mode.
    assert_eq!(d.pick(false), (0, 0));
    let mut unstable = plane(0.0);
    unstable[..10].iter_mut().for_each(|v| *v = 1.0);
    let d = Decoded { masks: [unstable, plane(1.0), plane(2.0), plane(3.0)].concat(), ..d };
    assert!(stability(d.mask(0)) < 0.98);
    assert_eq!(d.pick(false), (2, 0));
    assert!(multimask(0) && multimask(1) && !multimask(2));
    assert_eq!(stability(&plane(-1024.0)), 1.0);
}

// ---------------------------------------------------------------- live (--ignored)

fn export_dir() -> PathBuf {
    std::env::var_os("EFFECTCRAFT_SAM2_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../model-export/sam2"))
}

fn sizes() -> Vec<String> {
    std::env::var("EFFECTCRAFT_SAM2_SIZES").unwrap_or_else(|_| "tiny,base_plus".into()).split(',').map(|s| s.trim().to_string()).collect()
}

struct Fixture {
    name: String,
    dir: PathBuf,
    frames: usize,
    width: f32,
    height: f32,
    click: [f32; 2],
}

fn fixtures() -> Vec<Fixture> {
    let mut v = vec![];
    let Ok(rd) = std::fs::read_dir(export_dir().join("fixtures")) else { return v };
    let mut dirs: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    dirs.sort();
    for dir in dirs {
        let Ok(text) = std::fs::read_to_string(dir.join("fixture.json")) else { continue };
        let j: serde_json::Value = serde_json::from_str(&text).unwrap();
        let frames = std::fs::read_dir(dir.join("in1024")).map(|r| r.count()).unwrap_or(0);
        let f = |k: &str| j[k].as_f64().unwrap() as f32;
        v.push(Fixture {
            name: dir.file_name().unwrap().to_string_lossy().into(),
            frames,
            width: f("width"),
            height: f("height"),
            click: [j["click"][0].as_f64().unwrap() as f32, j["click"][1].as_f64().unwrap() as f32],
            dir,
        });
    }
    v
}

/// A PNG as planar RGB in 0..1 and its size.
fn planar(path: &std::path::Path) -> (Vec<f32>, usize, usize) {
    let img = image::open(path).unwrap().to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut v = vec![0f32; 3 * w * h];
    for (i, px) in img.pixels().enumerate() {
        for c in 0..3 {
            v[c * w * h + i] = px[c] as f32 / 255.0;
        }
    }
    (v, w, h)
}

/// A reference mask (255 = inside).
fn reference(path: &std::path::Path) -> Vec<bool> {
    image::open(path).unwrap().to_luma8().pixels().map(|p| p[0] > 127).collect()
}

fn iou(a: &[f32], b: &[bool]) -> f64 {
    let (mut i, mut u) = (0usize, 0usize);
    for (x, y) in a.iter().zip(b) {
        let x = *x > 0.0;
        i += (x && *y) as usize;
        u += (x || *y) as usize;
    }
    if u == 0 { 1.0 } else { i as f64 / u as f64 }
}

/// The click in the 1024² input's pixels (the predictor's `points / [W, H] * 1024`).
fn click_prompt(f: &Fixture) -> Prompt {
    Prompt { points: vec![([f.click[0] / f.width * IMAGE as f32, f.click[1] / f.height * IMAGE as f32], 1.0)], mask: None }
}

/// Parity with SAM 2's PyTorch video predictor on the fixtures: the first-frame click (mask IoU
/// ≥ 0.99) and 29 tracked frames (mean IoU ≥ 0.97, every frame ≥ 0.9), float32 graphs; the
/// float16 encoder is measured alongside (not gated).
#[test]
#[ignore = "needs the SAM 2.1 exports and fixtures (model-export/sam2) and ONNX Runtime"]
fn sam2_matches_the_reference_predictor() {
    let Some(e) = ort_engine() else { return };
    let cuda = e.device.ort.cuda;
    let fx = fixtures();
    if fx.is_empty() {
        eprintln!("skipping: no fixtures in {}", export_dir().display());
        return;
    }
    let mut failures = vec![];
    for size in sizes() {
        for (prec, suffix) in PRECISIONS {
            // The shrinking arena: without it the memory attention's growing shapes
            // fill a 16 GB card over 30 frames when other programs use the GPU too.
            let g = match Graphs::open(&export_dir().join("onnx"), &size, prec, cuda, Tuning { shrink_arena: true, ..Tuning::default() }) {
                Ok(g) => g,
                Err(err) => {
                    eprintln!("skipping {size}{suffix}: {err:?}");
                    continue;
                }
            };
            for f in &fx {
                let refs = f.dir.join(format!("ref_{size}"));
                if !refs.exists() {
                    continue;
                }
                let mut t = Tracker::new(&g, f.frames);
                let mut ious = vec![];
                for k in 0..f.frames {
                    let (img, _, _) = planar(&f.dir.join(format!("in1024/{k:05}.png")));
                    let feats = g.encode(&img).unwrap();
                    let mask = if k == 0 { t.click(0, &feats, &click_prompt(f)).unwrap() } else { t.track(k as i64, &feats).unwrap() };
                    ious.push(iou(&mask, &reference(&refs.join(format!("{k:05}.png")))));
                }
                let first = ious[0];
                let rest = &ious[1..];
                let mean = rest.iter().sum::<f64>() / rest.len().max(1) as f64;
                let min = rest.iter().cloned().fold(1.0, f64::min);
                eprintln!(
                    "PARITY {size}{suffix} {} ({}): click IoU {first:.4}, tracked mean {mean:.4}, min {min:.4} (frame {})",
                    f.name,
                    g.encoder.provider,
                    rest.iter().position(|v| *v == min).map_or(0, |p| p + 1)
                );
                if prec == Precision::Fp32 && (first < 0.99 || mean < 0.97 || min < 0.9) {
                    failures.push(format!("{size} {}: {first:.4} / {mean:.4} / {min:.4}", f.name));
                }
            }
        }
    }
    assert!(failures.is_empty(), "parity below the bar: {failures:?}");
}

/// The precisions measured and their labels.
const PRECISIONS: [(Precision, &str); 3] = [(Precision::Fp32, ""), (Precision::Fp16Encoder, " fp16-encoder"), (Precision::Fp16, " fp16")];

fn median(mut v: Vec<Duration>) -> f64 {
    v.sort();
    v.get(v.len() / 2).map_or(0.0, |d| d.as_secs_f64() * 1e3)
}

fn time<R>(f: impl FnOnce() -> R) -> (R, Duration) {
    let t = Instant::now();
    let r = f();
    (r, t.elapsed())
}

/// Speed and video memory on this machine (CUDA): for each size and encoder precision, the
/// encoder at 1024², the decoder per click, the memory attention + decoder + memory encoder per
/// propagated frame, the first click from a 1080p frame (resize, encoder, decoder, mask up to
/// 1080p), and the video memory each graph's weights take and the pipeline's peak.
#[test]
#[ignore = "needs the SAM 2.1 exports, a CUDA build (--features cuda) and the GPU"]
fn sam2_speed_and_memory() {
    let Some(e) = ort_engine() else { return };
    if !e.device.ort.cuda || e.device.vram().is_none() {
        eprintln!("skipping: no CUDA (build with --features cuda, cuda\\bin on PATH)");
        return;
    }
    let dev = e.device.share();
    let probe: memory::Probe = std::sync::Arc::new(move || dev.vram());
    let free = || probe().map_or(0, |v| v.free);
    let Some(f) = fixtures().into_iter().find(|f| f.width > f.height) else {
        eprintln!("skipping: no landscape fixture");
        return;
    };
    let (src, sw, sh) = planar(&f.dir.join("src/00000.png"));
    let frames: Vec<Vec<f32>> = (0..f.frames).map(|k| planar(&f.dir.join(format!("in1024/{k:05}.png"))).0).collect();
    eprintln!("frames from {} ({sw}x{sh}); timings taken while other programs load the CPU", f.name);
    for size in sizes() {
        for (prec, suffix) in PRECISIONS {
            let before = free();
            let Ok(g) = Graphs::open(&export_dir().join("onnx"), &size, prec, true, Tuning::default()) else { continue };
            let loaded = before.saturating_sub(free());
            // Warm-up: the first run picks the convolution algorithms.
            let feats = g.encode(&frames[0]).unwrap();
            let mut t = Tracker::new(&g, 30);
            t.click(0, &feats, &click_prompt(&f)).unwrap();
            t.track(1, &g.encode(&frames[1]).unwrap()).unwrap();
            let sampler = PeakSampler::start(probe.clone(), Duration::from_millis(2));
            let mut enc = vec![];
            let mut dec = vec![];
            let mut attn = vec![];
            let mut menc = vec![];
            let mut first = vec![];
            for _ in 0..5 {
                // The first click from a 1080p frame, everything included.
                let ((), d) = time(|| {
                    let img: Vec<f32> = (0..3).flat_map(|c| resize_bilinear(&src[c * sw * sh..(c + 1) * sw * sh], (sw, sh), (IMAGE, IMAGE), |v| v)).collect();
                    let feats = g.encode(&img).unwrap();
                    let mut t = Tracker::new(&g, 30);
                    let low = t.click(0, &feats, &click_prompt(&f)).unwrap();
                    let full = resize_bilinear(&low, (LOW, LOW), (sw, sh), |v| v);
                    assert_eq!(full.len(), sw * sh);
                });
                first.push(d);
            }
            let mut t = Tracker::new(&g, 30);
            for (k, img) in frames.iter().take(12).enumerate() {
                let (feats, d) = time(|| g.encode(img).unwrap());
                enc.push(d);
                if k == 0 {
                    let (_, d) = time(|| g.decode(&feats, &feats.top, &click_prompt(&f), true).unwrap());
                    dec.push(d);
                    t.click(0, &feats, &click_prompt(&f)).unwrap();
                    continue;
                }
                let inputs = t.bank.inputs(k as i64);
                let (pix, d) = time(|| g.attend(&feats.top, &inputs).unwrap());
                attn.push(d);
                let (dd, d) = time(|| g.decode(&feats, &pix, &Prompt::default(), false).unwrap());
                dec.push(d);
                let (mt, pt) = dd.pick(true);
                let (m, d) = time(|| g.encode_memory(&feats.top, dd.mask(mt), dd.object_score, false).unwrap());
                menc.push(d);
                t.bank.add(k as i64, Memory::new(&m, dd.pointer(pt)));
            }
            let peak = sampler.map_or(0, |s| s.finish().peak());
            let (e_ms, d_ms, a_ms, m_ms) = (median(enc), median(dec), median(attn), median(menc));
            eprintln!(
                "SPEED {size}{suffix}: encoder {e_ms:.1} ms, decoder {d_ms:.1} ms, memory attention {a_ms:.1} ms, memory encoder {m_ms:.1} ms; \
                 propagated frame {:.1} ms ({:.1} fps); first click from 1080p {:.1} ms; VRAM weights {} MB, peak while running {} MB more",
                e_ms + a_ms + d_ms + m_ms,
                1e3 / (e_ms + a_ms + d_ms + m_ms),
                median(first),
                memory::mb(loaded),
                memory::mb(peak)
            );
            drop(g);
            // Video memory with the arena shrunk after each run: the weights,
            // and the most taken at once over a click and 29 tracked frames (N grows to 7
            // memory frames, M to 16 pointers).
            let before = free();
            let Ok(g) = Graphs::open(&export_dir().join("onnx"), &size, prec, true, Tuning { shrink_arena: true, ..Tuning::default() }) else { continue };
            let weights = before.saturating_sub(free());
            let sampler = PeakSampler::start(probe.clone(), Duration::from_millis(2));
            let mut t = Tracker::new(&g, frames.len());
            let mut tracked = vec![];
            for (k, img) in frames.iter().enumerate() {
                let ((), d) = time(|| {
                    let feats = g.encode(img).unwrap();
                    if k == 0 {
                        t.click(0, &feats, &click_prompt(&f)).unwrap();
                    } else {
                        t.track(k as i64, &feats).unwrap();
                    }
                });
                if k > 0 {
                    tracked.push(d);
                }
            }
            let low = sampler.map_or(memory::Low::new(0), PeakSampler::finish);
            eprintln!(
                "VRAM {size}{suffix} (arena shrunk after each run): weights {} MB, peak {} MB above the weights, total {} MB; tracked frame {:.1} ms (encoder included)",
                memory::mb(weights),
                memory::mb(low.peak()),
                memory::mb(weights + low.peak()),
                median(tracked)
            );
        }
    }
}

/// Regression: `OnnxModel::run_outputs` ignored [`Tuning::shrink_arena`], so a model
/// opened with it kept every byte its runs grew the CUDA arena by (the SAM 2.1 memory attention
/// at 7 memory frames and 16 pointers grows it by gigabytes). After the fix a run gives it back.
/// The GPU is shared with other tests, hence the wide margin.
#[test]
#[ignore = "needs the SAM 2.1 Tiny memory attention export, a CUDA build (--features cuda) and the GPU"]
fn run_outputs_shrinks_the_arena_when_asked() {
    let Some(e) = ort_engine() else { return };
    if !e.device.ort.cuda || e.device.vram().is_none() {
        eprintln!("skipping: no CUDA");
        return;
    }
    let dev = e.device.share();
    let free = move || dev.vram().map_or(0, |v| v.free);
    let file = export_dir().join("onnx/tiny-memory_attention.onnx");
    if !file.exists() {
        eprintln!("skipping: no {}", file.display());
        return;
    }
    let tuning = Tuning { shrink_arena: true, ..Tuning::default() };
    let m = onnx::open_with("sam2-tiny-memory_attention", &file, true, tuning).unwrap();
    let mut bank = MemoryBank::new(30);
    bank.add_conditioning(0, Memory::new(&vec![0.1; MEM_DIM * FEAT * FEAT], &[0.1; HIDDEN]));
    for f in 1..20 {
        bank.add(f, Memory::new(&vec![0.1; MEM_DIM * FEAT * FEAT], &[0.1; HIDDEN]));
    }
    let inputs = bank.inputs(20);
    assert_eq!((inputs.frames(), inputs.pointer_count()), (7, 16));
    let features = vec![0.1f32; HIDDEN * FEAT * FEAT];
    let (n, p) = (inputs.frames(), inputs.pointer_count());
    let run = || {
        m.run_outputs(
            &[
                ("features", &features, vec![1, HIDDEN, FEAT, FEAT]),
                ("mem_feats", &inputs.feats, vec![n, MEM_DIM, FEAT, FEAT]),
                ("mem_tpos", &inputs.tpos, vec![n]),
                ("obj_ptrs", &inputs.pointers, vec![p, HIDDEN]),
                ("ptr_tpos", &inputs.ptr_tpos, vec![p]),
            ],
            &[],
        )
        .unwrap()
    };
    // Warm-up (cuDNN picks its algorithms, the first-run allocations), then the measured run.
    run();
    let before = free();
    let out = run();
    let kept = before.saturating_sub(free());
    assert_eq!(out[0].2.len(), HIDDEN * FEAT * FEAT);
    eprintln!("the arena kept {} MB after a shrinking run", memory::mb(kept));
    assert!(kept < 512 << 20, "the arena kept {} MB after a run with shrink_arena", memory::mb(kept));
}

/// The worker commands' glue (`vision::cutout`: the packed frame stretched to
/// 1024², the prompt scaled from frame pixels, the logits turned into mask bytes) on the first
/// frame of each fixture, with the float16 encoder Remove Background runs: the click mask's IoU with
/// the reference predictor ≥ 0.99 (the bar).
#[test]
#[ignore = "needs the SAM 2.1 exports and fixtures (model-export/sam2) and ONNX Runtime"]
fn the_cutout_commands_glue_matches_the_reference() {
    use effectcraft_ml_protocol::{CutoutDecodeParams, CutoutPoint};
    let Some(e) = ort_engine() else { return };
    let cuda = e.device.ort.cuda;
    let fx = fixtures();
    if fx.is_empty() {
        eprintln!("skipping: no fixtures in {}", export_dir().display());
        return;
    }
    let mut failures = vec![];
    for size in sizes() {
        let o = |file: &str| onnx::open_with(&format!("sam2-{file}"), &export_dir().join("onnx").join(format!("{file}.onnx")), cuda, onnx::FRAME_ARENA);
        let (Ok(enc), Ok(dec)) = (o(&format!("{size}-encoder-fp16")), o(&format!("{size}-decoder"))) else {
            eprintln!("skipping {size}: exports missing");
            continue;
        };
        for f in &fx {
            let refs = f.dir.join(format!("ref_{size}"));
            if !refs.exists() {
                continue;
            }
            let (img, w, h) = planar(&f.dir.join("in1024/00000.png"));
            let packed: Vec<half::f16> = (0..w * h).flat_map(|i| (0..3).map(move |c| (i, c))).map(|(i, c)| half::f16::from_f32(img[c * w * h + i])).collect();
            let feats = encode_with(&enc, &crate::vision::cutout::encoder_input(&packed, (w, h))).unwrap();
            let p = CutoutDecodeParams {
                width: f.width as u32,
                height: f.height as u32,
                points: vec![CutoutPoint { x: f.click[0], y: f.click[1], positive: true }],
                mask: "m".into(),
                logits: "l".into(),
                ..Default::default()
            };
            let d = decode_with(&dec, &feats, &feats.top, &crate::vision::cutout::prompt_of(&p, None), true).unwrap();
            let (token, _) = d.pick(multimask(1));
            // The reference masks are at the decoder's low resolution: the bytes at that size.
            let rpath = refs.join("00000.png");
            let (rw, rh) = image::image_dimensions(&rpath).unwrap();
            let bytes = crate::vision::cutout::mask_bytes(d.mask(token), (rw as usize, rh as usize));
            let mask: Vec<f32> = bytes.iter().map(|b| *b as f32 - 127.5).collect();
            let v = iou(&mask, &reference(&rpath));
            eprintln!("CUTOUT {size} {} ({}): click IoU {v:.4}", f.name, enc.provider);
            if v < 0.99 {
                failures.push(format!("{size} {}: {v:.4}", f.name));
            }
        }
    }
    assert!(failures.is_empty(), "below the bar: {failures:?}");
}

/// The click path's worker side through `vision::cutout`'s glue on a 1080p frame:
/// the first click (packed frame → 1024² input, encoder, decoder, mask bytes at 1024 × 576) and
/// a correction on the kept embedding (prompt with the previous logits, decoder, mask bytes).
/// The bar is the measurement (~360 ms first click, decoder-only clicks in milliseconds); the
/// plan's goal is < 300 ms at 1080p. Prints `LATENCY` rows; asserts nothing but that it runs.
#[test]
#[ignore = "needs the SAM 2.1 exports, ONNX Runtime and (for meaningful numbers) a CUDA build and the GPU"]
fn the_cutout_click_latency() {
    use effectcraft_ml_protocol::{CutoutDecodeParams, CutoutPoint, cutout::mask_size};
    let Some(e) = ort_engine() else { return };
    let cuda = e.device.ort.cuda;
    let (w, h) = (1920usize, 1080usize);
    let frame: Vec<half::f16> = (0..w * h * 3).map(|i| half::f16::from_f32(((i / 3) % w) as f32 / w as f32)).collect();
    let (mw, mh) = mask_size(w as u32, h as u32);
    for size in sizes() {
        let o = |file: &str| onnx::open_with(&format!("sam2-{file}"), &export_dir().join("onnx").join(format!("{file}.onnx")), cuda, onnx::FRAME_ARENA);
        let (Ok(enc), Ok(dec)) = (o(&format!("{size}-encoder-fp16")), o(&format!("{size}-decoder"))) else {
            eprintln!("skipping {size}: exports missing");
            continue;
        };
        let p = CutoutDecodeParams {
            width: w as u32,
            height: h as u32,
            points: vec![CutoutPoint { x: 960.0, y: 540.0, positive: true }],
            mask: "m".into(),
            logits: "l".into(),
            ..Default::default()
        };
        let mut firsts = vec![];
        let mut fixes = vec![];
        for _ in 0..5 {
            let ((feats, low), t) = time(|| {
                let feats = encode_with(&enc, &crate::vision::cutout::encoder_input(&frame, (w, h))).unwrap();
                let d = decode_with(&dec, &feats, &feats.top, &crate::vision::cutout::prompt_of(&p, None), true).unwrap();
                let (token, _) = d.pick(multimask(1));
                let _ = crate::vision::cutout::mask_bytes(d.mask(token), (mw as usize, mh as usize));
                (feats, d.mask(token).to_vec())
            });
            firsts.push(t);
            let ((), t) = time(|| {
                let d = decode_with(&dec, &feats, &feats.top, &crate::vision::cutout::prompt_of(&p, Some(low)), true).unwrap();
                let (token, _) = d.pick(multimask(1));
                let _ = crate::vision::cutout::mask_bytes(d.mask(token), (mw as usize, mh as usize));
            });
            fixes.push(t);
        }
        // The first run of each warms the session (CUDA plans): the medians skip nothing, the
        // middle of five is past it.
        eprintln!("LATENCY {size} ({}): first click {:.1} ms, correction {:.1} ms (median of 5, 1080p)", enc.provider, median(firsts), median(fixes));
    }
}

#[test]
fn a_bank_told_to_look_back_less_reads_only_the_nearest_frames() {
    let mut b = MemoryBank::new(30);
    let m = |v: f32| Memory::new(&[v], &[v]);
    b.add_conditioning(0, m(0.0));
    for f in 1..10 {
        b.add(f, m(f as f32));
    }
    assert_eq!(b.inputs(10).feats, [0.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    b.back = 3;
    let few = b.inputs(10);
    assert_eq!(few.feats, [0.0, 7.0, 8.0, 9.0], "the picked frame and the last three");
    assert_eq!(few.pointers.len(), 10, "every object pointer stays");
}
