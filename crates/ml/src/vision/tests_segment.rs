//! Tests of the matte (`segment`) and detection (`detect`) commands. The model tests
//! (`#[ignore]`) need ONNX Runtime (the AI runtime) and the downloaded exports
//! (`isnet-anime-fp32`, `yolov9-*-fp32`):
//! `cargo test -p effectcraft-ml --lib tests_segment -- --ignored --nocapture`, on the GPU with
//! `CUDA_COMPUTE_CAP=120 … --release --features cuda` and the runtime's `cuda\bin` on `PATH`.
//! The references come from `testdata/make_vision_parity.py` (ONNX Runtime's Python on the CPU).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use effectcraft_ml_protocol::{DETECT_MODELS, DetectParams, Detection, ErrorKind, FrameFormat, SEGMENT_MODELS, SegmentParams};
use half::f16;

use super::detect::{self, decode, iou, nms};
use super::segment::{self, Letterbox};
use crate::config::Config;
use crate::engine::JobError;
use crate::models::Registry;
use crate::testutil::{engine, temp, testdata};

static IDS: AtomicU64 = AtomicU64::new(9000);

/// A fixture PNG as packed float16 RGB (what the app sends) and its size.
fn packed(path: &std::path::Path) -> (Vec<u8>, usize, usize) {
    let img = image::open(path).unwrap().to_rgb32f();
    let (w, h) = (img.width() as usize, img.height() as usize);
    (img.into_raw().iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect(), w, h)
}

fn floats(path: &std::path::Path) -> Vec<f32> {
    std::fs::read(path).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn kind(e: JobError) -> (ErrorKind, String) {
    match e {
        JobError::Failed(k, m) => (k, m),
        JobError::Cancelled => panic!("cancelled"),
    }
}

fn det(class: u16, score: f32, bbox: [f32; 4]) -> Detection {
    Detection { class, score, bbox }
}

// ---------------------------------------------------------------- without models

#[test]
fn letterbox_geometry_and_round_trip() {
    let lb = Letterbox::new((1920, 1080), 640);
    assert_eq!((lb.nw, lb.nh, lb.px, lb.py), (640, 360, 0, 140));
    let lb = Letterbox::new((1080, 1920), 1024);
    assert_eq!((lb.nw, lb.nh, lb.px, lb.py), (576, 1024, 224, 0));
    // A model pixel maps back to the frame.
    let lb = Letterbox::new((480, 320), 640);
    assert_eq!((lb.nw, lb.nh, lb.py), (640, 427, 106));
    let (x, y) = lb.to_frame(320.0, 106.0 + 213.5);
    assert!((x - 240.0).abs() < 1e-3 && (y - 160.0).abs() < 1e-3, "{x} {y}");
    // A flat frame: the frame's part holds its value, the border the fill.
    let f: Vec<u8> = (0..8 * 4).flat_map(|_| [0.25f32, 0.5, 2.0].iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect::<Vec<u8>>()).collect();
    let lb = Letterbox::new((8, 4), 16);
    assert_eq!((lb.nw, lb.nh, lb.px, lb.py), (16, 8, 0, 4));
    let p = lb.planes(&f, 0.7);
    assert_eq!(p.len(), 3 * 16 * 16);
    assert_eq!(p[0], 0.7, "the border");
    assert_eq!(p[5 * 16 + 3], 0.25);
    assert_eq!(p[256 + 5 * 16 + 3], 0.5);
    assert_eq!(p[512 + 5 * 16 + 3], 1.0, "samples are clamped to 0..1");
    // uncrop: the frame's part, back at the frame's size.
    let mut plane = vec![9.0f32; 16 * 16];
    for y in 4..12 {
        for x in 0..16 {
            plane[y * 16 + x] = 0.5;
        }
    }
    let m = lb.uncrop(&plane);
    assert_eq!(m.len(), 8 * 4);
    assert!(m.iter().all(|v| (*v - 0.5).abs() < 1e-6), "{m:?}");
}

#[test]
fn nms_keeps_the_best_of_each_overlapping_group_per_class() {
    assert!((iou(&[0.0, 0.0, 2.0, 2.0], &[1.0, 0.0, 3.0, 2.0]) - 1.0 / 3.0).abs() < 1e-6);
    assert_eq!(iou(&[0.0, 0.0, 1.0, 1.0], &[2.0, 2.0, 3.0, 3.0]), 0.0);
    assert_eq!(iou(&[0.0, 0.0, 0.0, 0.0], &[0.0, 0.0, 0.0, 0.0]), 0.0, "empty boxes");
    let boxes = vec![
        det(0, 0.6, [0.0, 0.0, 10.0, 10.0]),
        det(0, 0.9, [1.0, 1.0, 11.0, 11.0]),
        // Another class at the same place stays.
        det(2, 0.5, [1.0, 1.0, 11.0, 11.0]),
        // Same class, apart: stays.
        det(0, 0.4, [50.0, 50.0, 60.0, 60.0]),
        // Same class, slight overlap (IoU < 0.45): stays.
        det(0, 0.3, [8.0, 8.0, 18.0, 18.0]),
        det(0, f32::NAN, [0.0, 0.0, 1.0, 1.0]),
    ];
    let kept = nms(boxes.clone(), 0.45, 100);
    let s: Vec<f32> = kept.iter().map(|d| d.score).collect();
    assert_eq!(s, [0.9, 0.5, 0.4, 0.3]);
    assert_eq!(nms(boxes.clone(), 0.45, 2).len(), 2, "capped, best first");
    assert_eq!(nms(boxes, 0.0, 100).iter().filter(|d| d.class == 0).count(), 2, "any overlap suppresses at threshold 0");
    assert!(nms(vec![], 0.5, 10).is_empty());
}

/// The model's output (both layouts) becomes boxes in frame pixels: the best allowed class,
/// the confidence threshold, clamping, the letterbox undone.
#[test]
fn decode_maps_anchors_to_frame_boxes() {
    let lb = Letterbox::new((480, 320), 640);
    // 3 classes, 3 anchors, channel-major [1, 7, 3].
    let anchors = [
        // cx, cy, w, h (model pixels), scores
        ([320.0, 320.0, 64.0, 128.0], [0.1, 0.8, 0.3]),
        ([10.0, 110.0, 40.0, 20.0], [0.9, 0.0, 0.0]),
        ([100.0, 300.0, 10.0, 10.0], [0.1, 0.2, 0.1]),
    ];
    let mut cm = [0f32; 7 * 3];
    let mut am = [0f32; 3 * 7];
    for (i, (b, s)) in anchors.iter().enumerate() {
        for (f, v) in b.iter().chain(s.iter()).enumerate() {
            cm[f * 3 + i] = *v;
            am[i * 7 + f] = *v;
        }
    }
    let a = decode(&[1, 7, 3], &|i| cm[i], 3, &lb, 0.25, &[]).unwrap();
    let b = decode(&[1, 3, 7], &|i| am[i], 3, &lb, 0.25, &[]).unwrap();
    assert_eq!(a, b, "the two layouts agree");
    assert_eq!(a.len(), 2, "the third anchor's best score is under the threshold");
    assert_eq!((a[0].class, a[0].score), (1, 0.8));
    // Model (320, 320) is the frame's centre; 64 × 128 model pixels are 48 × 96 frame pixels.
    let bb = a[0].bbox;
    assert!((bb[0] - 216.0).abs() < 0.2 && (bb[2] - 264.0).abs() < 0.2, "{bb:?}");
    assert!((bb[1] - 112.0).abs() < 0.5 && (bb[3] - 208.0).abs() < 0.5, "{bb:?} (the scaled height rounds to 427)");
    // The second box starts left of the frame: clamped at 0.
    assert_eq!(a[1].bbox[0], 0.0);
    // Only class 2 allowed: anchor 0 scores 0.3 for it.
    let c = decode(&[1, 7, 3], &|i| cm[i], 3, &lb, 0.25, &[2]).unwrap();
    assert_eq!(c.iter().map(|d| (d.class, d.score)).collect::<Vec<_>>(), [(2, 0.3)]);
    assert!(decode(&[1, 2, 3, 4], &|_| 0.0, 3, &lb, 0.25, &[]).is_err());
    assert!(decode(&[1, 5, 3], &|_| 0.0, 3, &lb, 0.25, &[]).is_err(), "neither axis holds 4 + 3 fields");
}

#[test]
fn registry_has_the_matte_and_detection_exports() {
    let r = Registry::builtin();
    for (stem, dir) in SEGMENT_MODELS.iter().map(|m| (*m, "segment/")).chain(DETECT_MODELS.iter().map(|m| (*m, "detect/"))) {
        let s = r.get(&format!("{stem}-fp32")).unwrap_or_else(|| panic!("{stem}"));
        assert!(crate::models::invalid(s).is_none(), "{stem}");
        assert!(s.file.starts_with(dir), "{stem}");
        assert!(s.source.as_deref().is_some_and(|u| u.starts_with("https://huggingface.co/")), "{stem}: a full public source");
    }
    assert_eq!(r.get("isnet-anime-fp32").unwrap().licence, "Apache-2.0");
    assert!(DETECT_MODELS.iter().all(|m| r.get(&format!("{m}-fp32")).unwrap().licence == "GPL-3.0"));
}

/// Bad requests are refused before any model loads; a model that isn't there is `missing_model`.
#[test]
fn bad_requests_are_refused_and_missing_models_named() {
    let specs = Registry::builtin().all().iter().filter(|s| s.id.starts_with("isnet") || s.id.starts_with("yolov9")).cloned().collect();
    let (e, _) = engine(Config::default(), specs);
    let dir = temp("seg-bad");
    let f = dir.join("f.bin");
    std::fs::write(&f, vec![0u8; 8 * 4 * 6]).unwrap();
    let ok = SegmentParams { input: f.display().to_string(), width: 8, height: 4, out: dir.join("o.bin").display().to_string(), ..SegmentParams::default() };
    let seg = |p: SegmentParams| kind(segment::segment(&e, &e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap(), &p).unwrap_err());
    for p in [
        SegmentParams { model: Some("nope".into()), ..ok.clone() },
        SegmentParams { width: 0, ..ok.clone() },
        SegmentParams { count: 0, ..ok.clone() },
        SegmentParams { count: 999, ..ok.clone() },
        SegmentParams { out: String::new(), ..ok.clone() },
    ] {
        assert_eq!(seg(p).0, ErrorKind::BadRequest);
    }
    let (k, m) = seg(ok);
    assert_eq!(k, ErrorKind::MissingModel, "{m}");
    let okd = DetectParams { input: f.display().to_string(), width: 8, height: 4, ..DetectParams::default() };
    let dt = |p: DetectParams| kind(detect::detect(&e, &e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap(), &p).unwrap_err());
    for p in [
        DetectParams { model: Some("yolo".into()), ..okd.clone() },
        DetectParams { height: 0, ..okd.clone() },
        DetectParams { confidence: 1.5, ..okd.clone() },
        DetectParams { classes: vec![80], ..okd.clone() },
        DetectParams { input: String::new(), ..okd.clone() },
    ] {
        assert_eq!(dt(p).0, ErrorKind::BadRequest);
    }
    let (k, m) = dt(DetectParams { model: Some("yolov9-s".into()), ..okd.clone() });
    assert_eq!(k, ErrorKind::MissingModel, "{m}");
    assert!(m.contains("yolov9-s"), "{m}");
    // YOLOv9 M and C are gone.
    assert_eq!(dt(DetectParams { model: Some("yolov9-m".into()), ..okd }).0, ErrorKind::BadRequest);
    let _ = std::fs::remove_dir_all(dir);
}

// ---------------------------------------------------------------- with models

fn ort() -> Option<std::sync::Arc<crate::engine::Engine>> {
    super::tests::ort_engine()
}

/// The matte of the animation fixture matches ONNX Runtime's Python run above 45 dB, and its
/// foreground (≥ 0.5) covers the character's known mask with an IoU of at least 0.95.
#[test]
#[ignore = "needs ONNX Runtime (AI runtime) and isnet-anime-fp32"]
fn matte_matches_onnxruntime_python_and_the_known_mask() {
    let Some(e) = ort() else { return };
    if crate::testutil::model_file("isnet-anime-fp32").is_none() {
        return;
    }
    let (frame, w, h) = packed(&testdata("segment").join("animation.png"));
    let dir = temp("seg-parity");
    let (input, out) = (dir.join("f.bin"), dir.join("m.bin"));
    std::fs::write(&input, &frame).unwrap();
    let p = SegmentParams {
        input: input.display().to_string(),
        width: w as u32,
        height: h as u32,
        out: out.display().to_string(),
        format: FrameFormat::F16,
        ..SegmentParams::default()
    };
    let r = segment::segment(&e, &e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap(), &p).unwrap();
    let m: Vec<f32> = std::fs::read(&out).unwrap().as_chunks::<2>().0.iter().map(|b| f16::from_le_bytes(*b).to_f32()).collect();
    assert_eq!(m.len(), w * h);
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(testdata("segment").join("meta.json")).unwrap()).unwrap();
    let step = meta["step"].as_u64().unwrap() as usize;
    let got: Vec<f32> = (0..h).step_by(step).flat_map(|y| (0..w).step_by(step).map(move |x| (y, x))).map(|(y, x)| m[y * w + x]).collect();
    let want = floats(&testdata("segment").join("isnet-anime.f32"));
    assert_eq!(got.len(), want.len());
    let mse = got.iter().zip(&want).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / got.len() as f64;
    let psnr = 10.0 * (1.0 / mse.max(1e-20)).log10();
    let truth = image::open(testdata("segment").join("animation_mask.png")).unwrap().to_luma8();
    let (mut i, mut u) = (0usize, 0usize);
    for (k, v) in m.iter().enumerate() {
        let (a, b) = (*v >= 0.5, truth.as_raw()[k] >= 128);
        i += (a && b) as usize;
        u += (a || b) as usize;
    }
    let iou = i as f64 / u.max(1) as f64;
    eprintln!(
        "matte on {} ({}): PSNR {psnr:.1} dB against ONNX Runtime Python, IoU {iou:.4} (Python's {:.4}), {:.0} ms",
        r.provider, r.model, meta["iou"], r.ms
    );
    assert!(psnr > 45.0, "{psnr}");
    assert!(iou >= 0.95, "{iou}");
    let _ = std::fs::remove_dir_all(dir);
}

/// Every installed detector finds the reference's boxes (ONNX Runtime's Python run, the same
/// suppression): one to one, same class, IoU ≥ 0.99, scores within 0.01; and the street fixture's
/// known objects: people, vehicles and the moped.
#[test]
#[ignore = "needs ONNX Runtime (AI runtime) and the yolov9 exports"]
fn detection_matches_onnxruntime_python_and_finds_the_known_objects() {
    let Some(e) = ort() else { return };
    let (frame, w, h) = packed(&testdata("detect").join("street.png"));
    let dir = temp("det-parity");
    let input = dir.join("f.bin");
    std::fs::write(&input, &frame).unwrap();
    let reference: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(testdata("detect").join("reference.json")).unwrap()).unwrap();
    let mut ran = 0;
    for name in DETECT_MODELS {
        if crate::testutil::model_file(&format!("{name}-fp32")).is_none() {
            continue;
        }
        let p = DetectParams { model: Some((*name).into()), input: input.display().to_string(), width: w as u32, height: h as u32, ..DetectParams::default() };
        let r = detect::detect(&e, &e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap(), &p).unwrap();
        let got = &r.frames[0];
        let want: Vec<Detection> = serde_json::from_value(reference["models"][name]["boxes"].clone()).unwrap();
        let mut worst = 1.0f32;
        for d in &want {
            let m = got
                .iter()
                .filter(|g| g.class == d.class)
                .max_by(|a, b| iou(&a.bbox, &d.bbox).total_cmp(&iou(&b.bbox, &d.bbox)))
                .unwrap_or_else(|| panic!("{name}: no class {} box for {d:?} in {got:?}", d.class));
            let o = iou(&m.bbox, &d.bbox);
            worst = worst.min(o);
            assert!(o >= 0.99, "{name}: {d:?} vs {m:?} IoU {o}");
            assert!((m.score - d.score).abs() < 0.01, "{name}: {d:?} vs {m:?}");
        }
        assert_eq!(got.len(), want.len(), "{name}: {got:?}");
        let count = |classes: &[u16]| got.iter().filter(|d| d.score >= 0.5 && classes.contains(&d.class)).count();
        let (people, vehicles, two_wheels) = (count(&[0]), count(&[2, 5, 7]), count(&[1, 3]));
        eprintln!(
            "{name} on {}: {} boxes, worst IoU {worst:.4}; at 0.5: {people} people, {vehicles} vehicles, {two_wheels} two-wheelers; {:.0} ms",
            r.provider,
            got.len(),
            r.ms
        );
        assert!(people >= 3, "{name}: {people} people");
        assert!(vehicles >= 2, "{name}: {vehicles} vehicles");
        assert!(two_wheels >= 1, "{name}: the moped");
        ran += 1;
    }
    eprintln!("{ran} detectors checked");
    let _ = std::fs::remove_dir_all(dir);
}

/// Timings of a 1080p frame (matte and the default detector), three runs each.
#[test]
#[ignore = "needs ONNX Runtime (AI runtime) and the models; timing"]
fn timing_1080p() {
    let Some(e) = ort() else { return };
    let (w, h) = (1920usize, 1080usize);
    let dir = temp("seg-timing");
    let input = dir.join("f.bin");
    let frame: Vec<u8> =
        (0..w * h).flat_map(|i| [(i % w) as f32 / w as f32, (i / w) as f32 / h as f32, 0.5].map(|v| f16::from_f32(v).to_le_bytes())).flatten().collect();
    std::fs::write(&input, &frame).unwrap();
    if crate::testutil::model_file("isnet-anime-fp32").is_some() {
        let p = SegmentParams {
            input: input.display().to_string(),
            width: w as u32,
            height: h as u32,
            out: dir.join("m.bin").display().to_string(),
            ..SegmentParams::default()
        };
        for k in 0..3 {
            let t0 = Instant::now();
            let r = segment::segment(&e, &e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap(), &p).unwrap();
            eprintln!("1080p matte {k} on {}: {:.1} ms (model + conversions {:.1})", r.provider, t0.elapsed().as_secs_f64() * 1000.0, r.run_ms);
        }
    }
    for name in DETECT_MODELS {
        if crate::testutil::model_file(&format!("{name}-fp32")).is_none() {
            continue;
        }
        let p = DetectParams { model: Some((*name).into()), input: input.display().to_string(), width: w as u32, height: h as u32, ..DetectParams::default() };
        for k in 0..3 {
            let t0 = Instant::now();
            let r = detect::detect(&e, &e.register(IDS.fetch_add(1, Ordering::SeqCst)).unwrap(), &p).unwrap();
            eprintln!("1080p {name} {k} on {}: {:.1} ms (model + decode {:.1})", r.provider, t0.elapsed().as_secs_f64() * 1000.0, r.run_ms);
        }
    }
    let _ = std::fs::remove_dir_all(dir);
}
