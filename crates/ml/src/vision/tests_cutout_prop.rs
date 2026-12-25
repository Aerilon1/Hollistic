//! `cutoutPropagate`'s loop on stand-in graphs (the memory schedule per step, both
//! directions, chunks through the kept bank, `miss`, cancel between frames, a viewer decode nested
//! at a checkpoint), and the `--ignored` live run on the spike's fixtures with the installed
//! exports (CPU EP unless the worker is built with CUDA):
//!
//! `cargo test -p effectcraft-ml --profile gate --lib vision::cutout_prop -- --ignored --nocapture`

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::cell::RefCell;
use std::sync::Arc;
use std::time::{Duration, Instant};

use effectcraft_ml_protocol::{Command, CutoutPoint, Message};

use super::*;
use crate::config::Config;
use crate::sched::Next;
use crate::vision::sam2::{HIDDEN, LOW, TOKENS};

/// Stand-in graphs: the attention returns how many memory frames and pointers it saw, the decoder
/// puts that number in its masks, and every call is recorded.
#[derive(Default)]
struct Fake {
    attended: RefCell<Vec<(usize, usize)>>,
    encoded: RefCell<usize>,
}

impl Sam2 for Fake {
    fn encode(&self, image: &[f32]) -> Result<Features, JobError> {
        *self.encoded.borrow_mut() += 1;
        Ok(Features { top: vec![image.first().copied().unwrap_or(0.0); 4], high_res_0: vec![], high_res_1: vec![] })
    }

    fn decode(&self, _: &Features, pix: &[f32], prompt: &Prompt, first: bool) -> Result<Decoded, JobError> {
        let v = if first { -1.0 } else { pix.first().copied().unwrap_or(0.0) };
        let _ = prompt;
        Ok(Decoded { masks: vec![v; TOKENS * LOW * LOW], iou: [0.5, 0.9, 0.1, 0.2], pointers: vec![v; TOKENS * HIDDEN], object_score: 1.0 })
    }

    fn encode_memory(&self, features: &[f32], _: &[f32], _: f32, _: bool) -> Result<Vec<f32>, JobError> {
        Ok(vec![features.first().copied().unwrap_or(0.0); 4])
    }

    fn attend(&self, _: &[f32], m: &MemoryInputs) -> Result<Vec<f32>, JobError> {
        self.attended.borrow_mut().push((m.frames(), m.pointer_count()));
        Ok(vec![m.frames() as f32 * 100.0 + m.pointer_count() as f32])
    }
}

fn frame(index: i64) -> CutoutFrameIn {
    CutoutFrameIn { index, mask: format!("m{index}"), ..Default::default() }
}

fn params(seed: Option<i64>, frames: &[i64], direction: CutoutDirection) -> CutoutPropagateParams {
    CutoutPropagateParams {
        width: 64,
        height: 32,
        pass: 7,
        direction,
        seed: seed.map(|s| CutoutSeed { frame: frame(s), points: vec![CutoutPoint { x: 4.0, y: 4.0, positive: true }], ..Default::default() }),
        frames: frames.iter().copied().map(frame).collect(),
        ..Default::default()
    }
}

/// Run `p` on `g`; the tracked frames' indices and the value their masks hold.
fn go(g: &Fake, p: &CutoutPropagateParams, banks: &Banks) -> Result<Option<Vec<(i64, f32)>>, JobError> {
    let mut out = vec![];
    let r = run(g, p, "sam2.1-tiny", banks, None, &|| Ok(()), &mut |_| Ok((Arc::new(Features { top: vec![0.0], ..fs() }), false)), &mut |t| {
        out.push((t.frame.index, t.low[0]));
        Ok(())
    })?;
    Ok(r.map(|_| out))
}

fn fs() -> Features {
    Features { top: vec![], high_res_0: vec![], high_res_1: vec![] }
}

/// Forward from frame 10: four masks, in order; the memory grows by one frame and one pointer a
/// step (the anchor plus each tracked frame), as SAM 2's schedule does.
#[test]
fn a_pass_tracks_its_frames_in_order_with_the_memory_schedule() {
    let g = Fake::default();
    let banks = Banks::default();
    let out = go(&g, &params(Some(10), &[11, 12, 13, 14], CutoutDirection::Forward), &banks).unwrap().unwrap();
    assert_eq!(out.iter().map(|o| o.0).collect::<Vec<_>>(), [11, 12, 13, 14]);
    assert_eq!(*g.attended.borrow(), [(1, 1), (2, 2), (3, 3), (4, 4)]);
    assert_eq!(out[3].1, 404.0, "the decoder ran on the attention's output");
    assert!(banks.has(7, "sam2.1-tiny"));
}

/// Backward from frame 10 is the same schedule with the time axis flipped; a frame on the wrong
/// side of the seed is refused.
#[test]
fn a_backward_pass_counts_steps_from_the_seed() {
    let g = Fake::default();
    let banks = Banks::default();
    let out = go(&g, &params(Some(10), &[9, 8, 7], CutoutDirection::Backward), &banks).unwrap().unwrap();
    assert_eq!(out.iter().map(|o| o.0).collect::<Vec<_>>(), [9, 8, 7]);
    assert_eq!(*g.attended.borrow(), [(1, 1), (2, 2), (3, 3)]);
    let e = go(&Fake::default(), &params(Some(10), &[11], CutoutDirection::Backward), &Banks::default()).unwrap_err();
    assert!(matches!(e, JobError::Failed(effectcraft_ml_protocol::ErrorKind::BadRequest, _)), "{e:?}");
}

/// A pass in chunks: the second request continues the kept bank (its memory carries on); a
/// continuation the worker doesn't hold, or in the other direction, is a miss.
#[test]
fn chunks_continue_the_kept_bank_and_an_unknown_pass_is_a_miss() {
    let g = Fake::default();
    let banks = Banks::default();
    go(&g, &params(Some(0), &[1, 2], CutoutDirection::Forward), &banks).unwrap().unwrap();
    let out = go(&g, &params(None, &[3, 4], CutoutDirection::Forward), &banks).unwrap().unwrap();
    assert_eq!(out.iter().map(|o| o.0).collect::<Vec<_>>(), [3, 4]);
    assert_eq!(*g.attended.borrow(), [(1, 1), (2, 2), (3, 3), (4, 4)]);
    assert!(go(&g, &CutoutPropagateParams { pass: 99, ..params(None, &[5], CutoutDirection::Forward) }, &banks).unwrap().is_none());
    assert!(go(&g, &params(None, &[5], CutoutDirection::Backward), &banks).unwrap().is_none());
    assert!(banks.has(7, "sam2.1-tiny"), "a continuation in the other direction keeps the pass");
}

/// A cancel at the checkpoint before a frame stops the pass there (the frames done stay done).
#[test]
fn a_cancel_stops_the_pass_within_one_frame() {
    let g = Fake::default();
    let banks = Banks::default();
    let calls = RefCell::new(0);
    let mut done = vec![];
    let r = run(
        &g,
        &params(Some(0), &[1, 2, 3, 4], CutoutDirection::Forward),
        "sam2.1-tiny",
        &banks,
        None,
        &|| {
            *calls.borrow_mut() += 1;
            if *calls.borrow() > 2 { Err(JobError::Cancelled) } else { Ok(()) }
        },
        &mut |_| Ok((Arc::new(fs()), false)),
        &mut |t| {
            done.push(t.frame.index);
            Ok(())
        },
    );
    assert!(matches!(r, Err(JobError::Cancelled)), "{:?}", r.err());
    assert_eq!(done, [1, 2]);
}

/// A seed without a prompt is refused before anything runs.
#[test]
fn a_seed_needs_a_prompt() {
    let mut p = params(Some(0), &[1], CutoutDirection::Forward);
    if let Some(s) = p.seed.as_mut() {
        s.points.clear();
    }
    let e = go(&Fake::default(), &p, &Banks::default()).unwrap_err();
    assert!(matches!(e, JobError::Failed(effectcraft_ml_protocol::ErrorKind::BadRequest, _)), "{e:?}");
}

fn command(line: &str) -> Command {
    match Message::parse(line) {
        Ok(Message::Request(r)) => r.command,
        other => panic!("{other:?}"),
    }
}

/// A pass takes a checkpoint between frames, so a viewer click's `cutoutDecode` queued
/// meanwhile runs nested inside it (it has a plan) and the pass carries on.
#[test]
fn a_viewer_decode_runs_at_a_checkpoint_mid_pass() {
    let (e, buf) = crate::testutil::engine(Config::default(), vec![]);
    let now = Instant::now();
    let outer = e.register(1).unwrap();
    let prop = command(r#"{"id":1,"cmd":"cutoutPropagate","width":64,"height":32,"pass":7,"frames":[]}"#);
    assert!(e.sched.push(outer.clone(), prop, None, now).is_ok());
    assert!(matches!(e.sched.next(Duration::ZERO), Next::Job(j, _) if j.id == 1));
    let click = command(r#"{"id":2,"cmd":"cutoutDecode","width":64,"height":32,"key":3,"points":[{"x":1,"y":1,"positive":true}],"mask":"m","logits":"l"}"#);
    let viewer = Some(effectcraft_ml_protocol::Sched { class: effectcraft_ml_protocol::Class::Viewer, rank: 0, editor_cap: None });
    assert!(e.sched.push(e.register(2).unwrap(), click, viewer, now).is_ok());
    let g = Fake::default();
    let banks = Banks::default();
    let mut seen = vec![];
    let r = run(
        &g,
        &params(Some(0), &[1, 2, 3], CutoutDirection::Forward),
        "sam2.1-tiny",
        &banks,
        None,
        &|| outer.checkpoint(),
        &mut |_| Ok((Arc::new(fs()), false)),
        &mut |t| {
            seen.push(t.frame.index);
            Ok(())
        },
    );
    assert_eq!(r.unwrap(), Some(3));
    assert_eq!(seen, [1, 2, 3]);
    assert!(e.sched.queued().is_empty(), "the click ran");
    assert_eq!(buf.events().iter().filter(|x| x.id() == Some(2) && x.is_final()).count(), 1);
    assert_eq!(e.sched.running_job().map(|(id, _)| id), Some(1), "the pass runs again");
}

/// Through the engine: a continuation of a pass the worker doesn't hold answers `miss` without
/// loading anything; frames without mask files are refused.
#[test]
fn the_command_answers_miss_for_an_unknown_pass() {
    let (e, _) = crate::testutil::engine(Config::default(), vec![]);
    let job = e.register(5).unwrap();
    let r = propagate(&e, &job, &params(None, &[1], CutoutDirection::Forward)).unwrap();
    assert!(r.miss && r.frames.is_empty());
    let mut p = params(Some(0), &[1], CutoutDirection::Forward);
    p.frames[0].mask.clear();
    assert!(matches!(propagate(&e, &job, &p), Err(JobError::Failed(effectcraft_ml_protocol::ErrorKind::BadRequest, _))));
}

/// A frame sent as its pixels is encoded even when the worker keeps
/// features under its key (the host sends pixels only when it dropped the embedding, e.g. one of
/// a frame read without a failed AI step); without pixels the kept features serve.
#[test]
fn a_sent_frame_is_encoded_over_the_kept_features_of_its_key() {
    let (e, _) = crate::testutil::engine(Config::default(), vec![]);
    e.vision.cutout.put(42, "sam2.1-tiny", Arc::new(Features { top: vec![9.0; 4], ..fs() }));
    let dir = std::env::temp_dir().join(format!("ec-cutout-prop-sent-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("f.bin");
    onnx::write_frame(&file, &vec![half::f16::from_f32(0.5); 64 * 32 * 3]).unwrap();
    let g = Fake::default();
    let f = CutoutFrameIn { key: Some(42), frame: Some(file.display().to_string()), ..frame(1) };
    let (x, embedded) = features(&e, &g, "sam2.1-tiny", &f, (64, 32)).unwrap();
    assert!(embedded && *g.encoded.borrow() == 1, "the sent frame was encoded");
    assert_ne!(x.top, vec![9.0; 4], "not the stale kept features");
    let k = CutoutFrameIn { key: Some(42), ..frame(2) };
    let (y, embedded) = features(&e, &g, "sam2.1-tiny", &k, (64, 32)).unwrap();
    assert!(!embedded && y.top == x.top, "the fresh features are kept under the key");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The memory graphs have registry rows for every model Remove Background runs. and the
/// host's table of their files (`CUTOUT_MEMORY_FILES`, its quick look) names the same ids and files.
#[test]
fn every_cutout_model_has_its_memory_graphs() {
    for m in effectcraft_ml_protocol::CUTOUT_MODELS {
        let (a, b) = memory_ids(m);
        assert!(crate::models::BUILTIN.iter().any(|r| r.id == a) && crate::models::BUILTIN.iter().any(|r| r.id == b), "{m}");
        let (_, files) = effectcraft_ml_protocol::CUTOUT_MEMORY_FILES.iter().find(|(x, _)| x == m).expect("the host's table has the model");
        for ((id, file), want) in files.iter().zip([&a, &b]) {
            assert_eq!(id, want, "{m}");
            let row = crate::models::BUILTIN.iter().find(|r| r.id == *id).unwrap();
            assert_eq!((row.file, row.base), (*file, crate::models::Base::FrameWeights), "{id}");
        }
        // And the encoder / decoder table (`CUTOUT_FILES`, Roto Brush 4.0's look).
        let (_, files) = effectcraft_ml_protocol::CUTOUT_FILES.iter().find(|(x, _)| x == m).expect("the host's table has the model");
        for ((id, file), part) in files.iter().zip(["encoder", "decoder"]) {
            assert_eq!(*id, format!("{m}-{part}"), "{m}");
            let row = crate::models::BUILTIN.iter().find(|r| r.id == *id).expect("a registry row");
            assert_eq!((row.file, row.base), (*file, crate::models::Base::FrameWeights), "{id}");
        }
    }
}

// ---------------------------------------------------------------- live

/// The spike's fixtures (`model-export/sam2/fixtures`, `EFFECTCRAFT_SAM2_DIR`).
fn fixture_dir() -> std::path::PathBuf {
    std::env::var_os("EFFECTCRAFT_SAM2_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../model-export/sam2"))
        .join("fixtures")
}

/// The video parity through the command: on each fixture, the click on frame 0 as the seed and
/// `EFFECTCRAFT_CUTOUT_FRAMES` (default 4) frames tracked through `cutoutPropagate` with the
/// installed exports (frame weights folder `sam2/`), in two chunks (the kept bank), each mask's
/// low-resolution IoU against the reference predictor's ≥ 0.9 and the mean ≥ 0.97 (the bars, which
/// Base+ fp16 holds; Tiny fp16 dips to 0.87 on animation-violet's second frame, as before; default
/// `EFFECTCRAFT_SAM2_SIZES=base_plus`).
#[test]
#[ignore = "needs the SAM 2.1 exports in the frame weights folder, the spike's fixtures and ONNX Runtime"]
fn propagation_matches_the_reference_predictor() {
    let Some(e) = crate::vision::tests::ort_engine() else { return };
    let n: usize = std::env::var("EFFECTCRAFT_CUTOUT_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let sizes = std::env::var("EFFECTCRAFT_SAM2_SIZES").unwrap_or_else(|_| "base_plus".into());
    let Ok(rd) = std::fs::read_dir(fixture_dir()) else {
        eprintln!("skipping: no fixtures in {}", fixture_dir().display());
        return;
    };
    let mut dirs: Vec<_> = rd.filter_map(|d| d.ok().map(|d| d.path())).collect();
    dirs.sort();
    let tmp = crate::testutil::temp("cutout-prop-live");
    std::fs::create_dir_all(&tmp).unwrap();
    let mut failures = vec![];
    let mut next_id = 100;
    for size in sizes.split(',').map(str::trim) {
        let model = if size == "tiny" { "sam2.1-tiny" } else { "sam2.1-base-plus" };
        for dir in &dirs {
            let Ok(text) = std::fs::read_to_string(dir.join("fixture.json")) else { continue };
            let j: serde_json::Value = serde_json::from_str(&text).unwrap();
            let refs = dir.join(format!("ref_{size}"));
            if !refs.exists() {
                continue;
            }
            let (fw, fh) = (j["width"].as_f64().unwrap() as f32, j["height"].as_f64().unwrap() as f32);
            let click = [j["click"][0].as_f64().unwrap() as f32, j["click"][1].as_f64().unwrap() as f32];
            // The 1024² inputs as packed float16 frames (the click scaled to them).
            let pack = |i: usize| -> String {
                let img = image::open(dir.join(format!("in1024/{i:05}.png"))).unwrap().to_rgb8();
                let bytes: Vec<u8> = img.pixels().flat_map(|p| p.0.map(|c| half::f16::from_f32(c as f32 / 255.0))).flat_map(|v| v.to_le_bytes()).collect();
                let path = tmp.join(format!("{size}-{}-{i}.bin", dir.file_name().unwrap().to_string_lossy()));
                std::fs::write(&path, bytes).unwrap();
                path.display().to_string()
            };
            let fin = |i: usize| CutoutFrameIn {
                index: i as i64,
                frame: Some(pack(i)),
                mask: tmp.join(format!("mask-{i}.bin")).display().to_string(),
                ..Default::default()
            };
            let seed = CutoutSeed {
                frame: fin(0),
                points: vec![CutoutPoint { x: click[0] / fw * 1024.0, y: click[1] / fh * 1024.0, positive: true }],
                ..Default::default()
            };
            let half = n.div_ceil(2);
            let base = CutoutPropagateParams { model: Some(model.into()), width: 1024, height: 1024, pass: 42, num_frames: Some(30), ..Default::default() };
            let t0 = Instant::now();
            next_id += 1;
            let job = e.register(next_id).unwrap();
            let a = propagate(&e, &job, &CutoutPropagateParams { seed: Some(seed), frames: (1..=half).map(fin).collect(), ..base.clone() }).unwrap();
            let b = propagate(&e, &job, &CutoutPropagateParams { frames: (half + 1..=n).map(fin).collect(), ..base.clone() }).unwrap();
            assert!(!b.miss, "the second chunk continued the bank");
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
            let all: Vec<_> = a.frames.iter().chain(&b.frames).collect();
            assert_eq!(all.iter().map(|f| f.index).collect::<Vec<_>>(), (1..=n as i64).collect::<Vec<_>>(), "in order");
            let mut ious = vec![];
            for f in all {
                let bytes = std::fs::read(&f.mask).unwrap();
                let rpath = refs.join(format!("{:05}.png", f.index));
                let (rw, rh) = image::image_dimensions(&rpath).unwrap();
                let r: Vec<bool> = image::open(&rpath).unwrap().to_luma8().pixels().map(|p| p[0] > 127).collect();
                // The mask at the reference's size (each low-resolution pixel's centre).
                let (mw, mh) = (f.mask_width as usize, f.mask_height as usize);
                let (mut i, mut u) = (0usize, 0usize);
                for y in 0..rh as usize {
                    for x in 0..rw as usize {
                        let (my, mx) = (((2 * y + 1) * mh / (2 * rh as usize)).min(mh - 1), ((2 * x + 1) * mw / (2 * rw as usize)).min(mw - 1));
                        let m = bytes[my * mw + mx] > 127;
                        let t = r[y * rw as usize + x];
                        i += usize::from(m && t);
                        u += usize::from(m || t);
                    }
                }
                ious.push(if u == 0 { 1.0 } else { i as f64 / u as f64 });
            }
            let mean = ious.iter().sum::<f64>() / ious.len().max(1) as f64;
            let min = ious.iter().copied().fold(1.0, f64::min);
            eprintln!("PROPAGATE {size} {} ({}): mean IoU {mean:.4}, worst {min:.4}, {ms:.0} ms a frame (load included)", dir.display(), a.provider);
            if mean < 0.97 || min < 0.9 {
                failures.push(format!("{size} {}: mean {mean:.4} worst {min:.4}", dir.display()));
            }
        }
    }
    crate::testutil::assert_no_lock_violations(&e);
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(failures.is_empty(), "{failures:?}");
}
