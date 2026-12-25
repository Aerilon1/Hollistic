//! Live video-memory measurements on this machine (`--ignored`). They need a CUDA
//! worker build, the AI runtime and the models (see `../CLAUDE.md` "AI features"):
//!
//! `cargo test --release -p effectcraft-ml --features cuda --lib tests_memory -- --ignored --nocapture --test-threads=1`
//!
//! with the runtime's `cuda\bin` on `PATH`. Run [`measure_residency`] twice: with Hollistic
//! closed (`EFFECTCRAFT_RESIDENCY_LABEL=closed`), then with Hollistic playing a 4K comp
//! (`EFFECTCRAFT_RESIDENCY_LABEL=4k-comp`; the viewer keeps its frames on the GPU). Each run prints
//! a table and writes `target\ml-residency-<label>.json` (`EFFECTCRAFT_RESIDENCY_OUT`: another
//! folder). The ViT-Large depth models are measured as their fused-attention exports: point
//! `EFFECTCRAFT_ML_REGISTRY` at a registry file whose entries for `v2-large` / `v3-large` name
//! the fused files (not registered); their plain-attention graphs are only listed as
//! "not measured above 994 px" (they overflow video memory there).
//!
//! Nothing here touches the user's cost table: the engines keep their table in memory.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use effectcraft_ml_protocol::{DEFAULT_INTERP_MODEL, DETECT_MODELS, Event, INTERP_MODELS, Message, RESTORE_MODELS, SEGMENT_MODELS, UPSCALE_MODELS};
use half::f16;
use serde_json::{Value, json};

use super::onnx::{self, Tuning};
use super::tests::ort_engine;
use crate::config::Config;
use crate::engine::{Engine, Sink};
use crate::memory::{self, Bucket, PeakSampler};
use crate::models::{ModelSpec, Registry};
use crate::testutil::{Buf, temp};

const MB: f64 = 1e6;

/// The frame sizes measured.
const SIZES: [(u32, u32); 4] = [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)];

/// A fresh engine on the shared test device (ONNX Runtime loads once per process) with the
/// built-in registry plus `EFFECTCRAFT_ML_REGISTRY`'s entries, its cost table in memory only.
/// `None` (the test skips) without ONNX Runtime or without CUDA.
fn live_engine() -> Option<(Arc<Engine>, Buf)> {
    live_engine_with(|_| {})
}

/// [`live_engine`] with its registry changed by `edit`.
fn live_engine_with(edit: impl FnOnce(&mut Registry)) -> Option<(Arc<Engine>, Buf)> {
    let shared = ort_engine()?;
    if shared.device.vram().is_none() {
        eprintln!("skipping: no CUDA device (build with --features cuda, cuda\\bin on PATH)");
        return None;
    }
    let extra = std::env::var_os("EFFECTCRAFT_ML_REGISTRY").map(PathBuf::from);
    let registry = match Registry::load(extra.as_deref()) {
        Ok((r, warnings)) => {
            for w in warnings {
                eprintln!("registry: {w}");
            }
            r
        }
        Err(e) => {
            eprintln!("registry: {e}; the built-in one");
            Registry::builtin()
        }
    };
    let mut registry = registry;
    edit(&mut registry);
    let config = Config { registry: extra, ..shared.config.clone() };
    let buf = Buf::default();
    let e = Arc::new(Engine::new(config, shared.device.share(), registry, Sink::new(Box::new(buf.clone()))));
    e.attach();
    Some((e, buf))
}

fn free(e: &Engine) -> u64 {
    e.device.vram().map_or(0, |v| v.free)
}

fn mb(b: u64) -> f64 {
    b as f64 / MB
}

/// A `w × h × c` float16 frame file of deterministic noise.
fn noise_frame(path: &Path, w: u32, h: u32, c: u32, seed: u32) {
    let n = (w as usize) * (h as usize) * (c as usize);
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    let data: Vec<f16> = (0..n)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f16::from_f32((x >> 8) as f32 / 16_777_216.0)
        })
        .collect();
    onnx::write_frame(path, &data).unwrap();
}

/// A mono 16 kHz WAV of `secs` seconds (a chirp: speech models see a signal, not silence).
fn chirp(path: &Path, secs: f32) {
    let rate = 16_000u32;
    let n = (secs * rate as f32) as usize;
    let x: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f32 / rate as f32;
            0.2 * (std::f32::consts::TAU * (200.0 + 300.0 * t) * t).sin()
        })
        .collect();
    crate::audio::write_wav_f32(path, &x, rate).unwrap();
}

/// Run request `line` (a JSON request without `id`) as job `id`: its final event and how long it
/// took, with the lowest free memory while it ran.
fn run(e: &Engine, buf: &Buf, id: u64, mut line: Value) -> (Result<Value, String>, Duration, memory::Low) {
    line["id"] = json!(id);
    let cmd = match Message::parse(&line.to_string()) {
        Ok(Message::Request(r)) => r.command,
        other => return (Err(format!("{other:?}")), Duration::ZERO, memory::Low::new(0)),
    };
    let probe: memory::Probe = {
        let dev = e.device.candle.clone();
        Arc::new(move || crate::device::vram_of(&dev))
    };
    let sampler = PeakSampler::start(probe, Duration::from_millis(5));
    let job = e.register(id).unwrap();
    let t0 = Instant::now();
    e.run(&job, cmd);
    let took = t0.elapsed();
    let low = sampler.map_or(memory::Low::new(0), PeakSampler::finish);
    let end = buf.events().into_iter().rev().find(|x| x.id() == Some(id) && x.is_final());
    let res = match end {
        Some(Event::Done(d)) => Ok(d.result),
        Some(Event::Error(f)) => Err(format!("{} ({})", f.error, f.kind)),
        other => Err(format!("{other:?}")),
    };
    (res, took, low)
}

/// One measured row.
#[derive(Default)]
struct Row {
    what: String,
    size: String,
    free_before: u64,
    weights: u64,
    load_ms: u64,
    low_first: u64,
    first_ms: u64,
    low_fifth: u64,
    fifth_ms: u64,
    free_after: u64,
    peak: u64,
    note: String,
}

impl Row {
    fn json(&self) -> Value {
        json!({
            "what": self.what, "size": self.size, "freeBeforeMb": mb(self.free_before), "weightsMb": mb(self.weights), "loadMs": self.load_ms,
            "lowestFreeFirstRunMb": mb(self.low_first), "firstRunMs": self.first_ms, "lowestFreeFifthRunMb": mb(self.low_fifth),
            "fifthRunMs": self.fifth_ms, "freeAfterMb": mb(self.free_after), "peakMb": mb(self.peak), "note": self.note,
        })
    }

    fn line(&self) -> String {
        format!(
            "{:<34} {:>9} | free {:>7.0} | weights {:>6.0} in {:>5} ms | 1st: low {:>7.0} {:>6} ms | 5th: low {:>7.0} {:>6} ms | after {:>7.0} | peak {:>6.0} {}",
            self.what,
            self.size,
            mb(self.free_before),
            mb(self.weights),
            self.load_ms,
            mb(self.low_first),
            self.first_ms,
            mb(self.low_fifth),
            self.fifth_ms,
            mb(self.free_after),
            mb(self.peak),
            self.note
        )
    }
}

/// Measure request `line` (five runs from a clean worker) as row `what`.
fn measure(e: &Engine, buf: &Buf, next: &mut u64, what: &str, size: &str, bucket: Bucket, line: Value) -> Row {
    e.unload(None);
    std::thread::sleep(Duration::from_millis(200));
    let mut row = Row { what: what.into(), size: size.into(), free_before: free(e), ..Row::default() };
    for i in 0..5 {
        *next += 1;
        let (res, took, low) = run(e, buf, *next, line.clone());
        if let Err(err) = res {
            row.note = format!("failed: {err}");
            return row;
        }
        match i {
            0 => (row.low_first, row.first_ms) = (low.lowest, took.as_millis() as u64),
            4 => (row.low_fifth, row.fifth_ms) = (low.lowest, took.as_millis() as u64),
            _ => {}
        }
    }
    row.free_after = free(e);
    let reply = e.memory();
    let ids = e.loaded();
    for c in reply.costs.iter().filter(|c| ids.contains(&c.id)) {
        row.weights += c.weights;
        row.load_ms += c.load_ms;
    }
    let key = crate::costs::job_key(&ids);
    row.peak = reply.costs.iter().find(|c| c.id == key).and_then(|c| c.peaks.iter().find(|p| p.bucket == bucket.name())).map_or(0, |p| p.bytes);
    row
}

/// What every installed frame model takes at 720p … 4K, and the speech
/// models, on this machine (see the module docs for the two runs and the output).
#[test]
#[ignore = "live: CUDA worker build, AI runtime, models; run with Hollistic closed, then playing a 4K comp"]
fn measure_residency() {
    let Some((e, buf)) = live_engine() else { return };
    let dir = temp("residency");
    let label = std::env::var("EFFECTCRAFT_RESIDENCY_LABEL").unwrap_or_else(|_| "closed".into());
    let total = e.device.vram().map_or(0, |v| v.total);
    println!("GPU {} ({:.0} MB), run \"{label}\"", e.device.label, mb(total));
    let mut rows: Vec<Row> = Vec::new();
    let mut next = 0u64;
    let mut emit = |r: Row| {
        println!("{}", r.line());
        rows.push(r);
    };
    for &(w, h) in &SIZES {
        let size = format!("{w}x{h}");
        let bucket = Bucket::of(w, h);
        let (fa, fb, out) = (dir.join(format!("a-{w}.bin")), dir.join(format!("b-{w}.bin")), dir.join("out.bin"));
        noise_frame(&fa, w, h, 3, 1);
        noise_frame(&fb, w, h, 3, 2);
        let o = out.display().to_string();
        let (a, b) = (fa.display().to_string(), fb.display().to_string());
        for m in INTERP_MODELS {
            let line = json!({"cmd": "interp", "model": m, "width": w, "height": h, "a": a, "b": b, "t": [0.5], "out": [o]});
            emit(measure(&e, &buf, &mut next, &format!("interp {m}"), &size, bucket, line));
        }
        for m in UPSCALE_MODELS {
            let line = json!({"cmd": "upscale", "model": m, "factor": 2, "width": w, "height": h, "input": a, "out": o});
            emit(measure(&e, &buf, &mut next, &format!("upscale {m} 2x"), &size, bucket, line));
        }
        for m in RESTORE_MODELS {
            let line = json!({"cmd": "restore", "model": m, "width": w, "height": h, "input": a, "out": o});
            emit(measure(&e, &buf, &mut next, &format!("restore {m}"), &size, bucket, line));
        }
        for m in SEGMENT_MODELS {
            let line = json!({"cmd": "segment", "model": m, "input": a, "width": w, "height": h, "out": o});
            emit(measure(&e, &buf, &mut next, &format!("segment {m}"), &size, bucket, line));
        }
        for m in DETECT_MODELS {
            let line = json!({"cmd": "detect", "model": m, "input": a, "width": w, "height": h});
            emit(measure(&e, &buf, &mut next, &format!("detect {m}"), &size, bucket, line));
        }
    }
    // Speech: Whisper large-v3-turbo (the default) + the MMS aligner.
    let wav = dir.join("chirp.wav");
    chirp(&wav, 20.0);
    let w = wav.display().to_string();
    emit(measure(&e, &buf, &mut next, "recognise (whisper default)", "20 s", Bucket::One, json!({"cmd": "recognise", "audio": w})));
    let words = json!(["hello", "world", "this", "is", "a", "test"]);
    emit(measure(
        &e,
        &buf,
        &mut next,
        "align (mms)",
        "20 s",
        Bucket::One,
        json!({"cmd": "align", "audio": w, "segments": [{"start": 0.0, "end": 20.0, "words": words}]}),
    ));
    let out_dir = std::env::var_os("EFFECTCRAFT_RESIDENCY_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("target"));
    std::fs::create_dir_all(&out_dir).unwrap();
    let file = out_dir.join(format!("ml-residency-{label}.json"));
    let doc = json!({"gpu": e.device.label, "totalMb": mb(total), "label": label, "rows": rows.iter().map(Row::json).collect::<Vec<_>>()});
    std::fs::write(&file, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    println!("wrote {}", file.display());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The cost-table numbers of the restoration and upscaling picks at 1080p (five
/// runs each from a clean worker: weights, the peak the engine records, the first and fifth run's
/// time, and the retry level a run that ran out of memory finished at), printed one row each.
/// `EFFECTCRAFT_PICKS=a,b` measures only those; `EFFECTCRAFT_LEVEL=n` starts each at retry level
/// `n` (as if the cost table had recorded it).
#[test]
#[ignore = "live: CUDA worker build, AI runtime, the 2420 exports; Hollistic closed"]
fn measure_restore_and_upscale_picks_at_1080p() {
    // `EFFECTCRAFT_TEST_LOG=1`: the worker's log on stderr (loads, retries, first runs).
    if std::env::var_os("EFFECTCRAFT_TEST_LOG").is_some() {
        let _ = crate::logging::install(crate::logging::Logger::stderr(log::LevelFilter::Info));
    }
    let Some((e, buf)) = live_engine() else { return };
    let dir = temp("picks-1080p");
    let (w, h) = (1920u32, 1080u32);
    let fa = dir.join("a.bin");
    noise_frame(&fa, w, h, 3, 1);
    let (a, o) = (fa.display().to_string(), dir.join("out.bin").display().to_string());
    let mut next = 0u64;
    let only = std::env::var("EFFECTCRAFT_PICKS").ok();
    let wanted = |m: &str| only.as_deref().is_none_or(|l| l.split(',').any(|x| x == m));
    let level: Option<u8> = std::env::var("EFFECTCRAFT_LEVEL").ok().and_then(|l| l.parse().ok());
    let start_at = |line: &Value| {
        let Some(level) = level else { return };
        let Ok(Message::Request(r)) = Message::parse(&line.to_string()) else { return };
        if let Some(plan) = crate::plan::plan(&e, &r.command) {
            e.note_level_for_tests(&crate::costs::job_key(&plan.models), plan.bucket, level);
        }
    };
    for m in effectcraft_ml_protocol::OFFERED_RESTORE_MODELS.iter().filter(|m| wanted(m)) {
        let line = json!({"id": 0, "cmd": "restore", "model": m, "width": w, "height": h, "input": a, "out": o});
        start_at(&line);
        let row = measure(&e, &buf, &mut next, &format!("restore {m}"), "1920x1080", Bucket::P1080, line);
        println!("{} | level {}", row.line(), level_at(&e, Bucket::P1080));
    }
    for m in effectcraft_ml_protocol::OFFERED_UPSCALE_MODELS.iter().filter(|m| wanted(m)) {
        let line = json!({"id": 0, "cmd": "upscale", "model": m, "factor": 2, "width": w, "height": h, "input": a, "out": o});
        start_at(&line);
        let row = measure(&e, &buf, &mut next, &format!("upscale {m} 2x"), "1920x1080", Bucket::P1080, line);
        println!("{} | level {}", row.line(), level_at(&e, Bucket::P1080));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// HurrDeblur (the installed 93 KB float16 file) through the worker's `restore` on a
/// textured 256 px frame: the output has the input's size, every value is finite, and it is not
/// equal to the input (the model changed something).
#[test]
#[ignore = "live: CUDA worker build, AI runtime, the HurrDeblur export (hurrdeblur in frame-weights); EffectCraft closed"]
fn hurrdeblur_restores_a_256_px_frame() {
    let Some((e, buf)) = live_engine() else { return };
    if e.registry.get("hurrdeblur-fp16").is_none() || e.require("hurrdeblur-fp16").is_err() {
        eprintln!("skipping: hurrdeblur-fp16 is not installed");
        return;
    }
    let dir = temp("hurrdeblur-256");
    let (input, out) = (dir.join("in.bin"), dir.join("out.bin"));
    textured_frame(&input, 256, 256);
    let line = json!({"cmd": "restore", "model": "hurrdeblur", "width": 256, "height": 256, "input": input.display().to_string(),
        "out": out.display().to_string(), "format": "f16"});
    let (res, took, _) = run(&e, &buf, 1, line);
    let reply = res.unwrap_or_else(|err| panic!("restore hurrdeblur: {err}"));
    println!("hurrdeblur 256x256: {reply} in {} ms", took.as_millis());
    let before = onnx::read_frame(&input, 256, 256, 3).unwrap();
    let after = onnx::read_frame(&out, 256, 256, 3).unwrap();
    assert_eq!(after.len(), before.len(), "the same size out");
    assert!(after.iter().all(|v| v.to_f32().is_finite()), "finite");
    let max = before.iter().zip(&after).map(|(a, b)| (a.to_f32() - b.to_f32()).abs()).fold(0.0f32, f32::max);
    println!("max abs change {max:.5}");
    assert!(max > 0.0, "not equal to the input");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The retry level the engine recorded for the loaded models' job at `bucket`.
fn level_at(e: &Engine, bucket: Bucket) -> u8 {
    let key = crate::costs::job_key(&e.loaded());
    e.memory().costs.iter().find(|c| c.id == key).and_then(|c| c.peaks.iter().find(|p| p.bucket == bucket.name())).map_or(0, |p| p.level)
}

/// [`interp_once`] that reports a failed run instead of panicking (an arena option that doesn't fit
/// is a result, not a test bug).
fn try_interp_once(e: &Engine, buf: &Buf, id: u64, model: &str, (a, b, o): (&str, &str, &str), (w, h): (u32, u32)) -> Result<Duration, String> {
    let line = json!({"cmd": "interp", "model": model, "width": w, "height": h, "a": a, "b": b, "t": [0.5], "out": [o]});
    let (res, took, _) = run(e, buf, id, line);
    res.map(|_| took)
}

fn mean_ms(t: &[Duration]) -> f64 {
    t.iter().map(|d| d.as_secs_f64() * 1000.0).sum::<f64>() / t.len().max(1) as f64
}

/// RIFE 4.25 at 1080p with each arena option (preloaded with that
/// tuning; `interp` then uses the loaded session): what it keeps between runs and its warm frame
/// time. The first option that keeps ≤ 4 GB with frames ≤ 10 % slower than ONNX Runtime's
/// default is the choice; [`onnx::FRAME_ARENA`] must be it. An option whose run fails is printed
/// and skipped.
#[test]
#[ignore = "live: CUDA worker build, AI runtime, the RIFE 4.25 export"]
fn arena_options_for_rife_at_1080p() {
    let Some((e, buf)) = live_engine() else { return };
    let dir = temp("arena");
    let (w, h) = (1920, 1080);
    let (fa, fb, out) = (dir.join("a.bin"), dir.join("b.bin"), dir.join("o.bin"));
    noise_frame(&fa, w, h, 3, 1);
    noise_frame(&fb, w, h, 3, 2);
    let paths = (fa.display().to_string(), fb.display().to_string(), out.display().to_string());
    let files = (paths.0.as_str(), paths.1.as_str(), paths.2.as_str());
    let id = super::interp::choose(&e, DEFAULT_INTERP_MODEL, 1.0, true, false).unwrap().id;
    let plain = Tuning::default();
    let options: [(&str, Tuning); 4] = [
        ("default", plain),
        ("(a) shrink", Tuning { shrink_arena: true, ..plain }),
        ("(b) shrink + small workspace", Tuning { shrink_arena: true, conv_max_workspace: Some(false), ..plain }),
        ("(c) limit 6 GB", Tuning { memory_limit: Some(6_000_000_000), ..plain }),
    ];
    let mut next = 0u64;
    let mut results: Vec<(&str, Tuning, f64, f64)> = Vec::new();
    for (name, tuning) in options {
        e.unload(None);
        std::thread::sleep(Duration::from_millis(300));
        let before = free(&e);
        if let Err(err) = onnx::load_with(&e, &id, tuning) {
            println!("{name}: {err}");
            continue;
        }
        let mut times = Vec::new();
        let mut failed = None;
        for _ in 0..10 {
            next += 1;
            match try_interp_once(&e, &buf, next, DEFAULT_INTERP_MODEL, files, (w, h)) {
                Ok(t) => times.push(t),
                Err(err) => {
                    failed = Some(err);
                    break;
                }
            }
        }
        if let Some(err) = failed {
            // An option that doesn't fit (the 6 GB limit against a 4.5 GB allocation, say) is
            // reported and skipped; the others still decide the choice.
            println!("{name:<30} failed after {} frames, skipped: {err}", times.len());
            continue;
        }
        let kept = mb(before.saturating_sub(free(&e)));
        let warm = mean_ms(&times[2..]);
        println!("{name:<30} keeps {kept:>7.0} MB between runs, {warm:>6.1} ms a frame");
        results.push((name, tuning, kept, warm));
    }
    let choice = arena_choice(&results);
    println!("choice: {:?}", choice.as_ref().map(|c| c.0));
    let _ = std::fs::remove_dir_all(&dir);
    let chosen = choice.map(|c| c.1).unwrap_or_else(|err| panic!("{err}"));
    assert_eq!(chosen, onnx::FRAME_ARENA, "set onnx::FRAME_ARENA to the measured choice and record it in docs/ai-runtime.md");
}

/// The arena test's choice rule over `(name, tuning, kept MB, warm ms)` rows: the first option
/// after `"default"` that keeps <= 4 GB with frames <= 10 % slower than the default. Without a
/// default row (its load or a run failed) there is no speed to compare with: an error, never an
/// option that passes against an infinite baseline.
fn arena_choice<'a>(results: &[(&'a str, Tuning, f64, f64)]) -> Result<(&'a str, Tuning), String> {
    let base = results.iter().find(|r| r.0 == "default").map(|r| r.3).ok_or("the default arena option failed: no speed to compare the others with")?;
    results
        .iter()
        .filter(|r| r.0 != "default")
        .find(|r| r.2 <= 4000.0 && r.3 <= base * 1.10)
        .map(|r| (r.0, r.1))
        .ok_or_else(|| "no arena option keeps RIFE 4.25 at 1080p under 4 GB within 10 % of its speed: the fallback (recreate the session) is needed".into())
}

/// The choice rule needs the default's speed (a failed default used to make
/// every small option pass against an infinite baseline) and skips nothing else.
#[test]
fn arena_choice_needs_the_default_row() {
    let plain = Tuning::default();
    let shrink = Tuning { shrink_arena: true, ..plain };
    let small = Tuning { shrink_arena: true, conv_max_workspace: Some(false), ..plain };
    // The default failed: no choice, whatever the others keep.
    assert!(arena_choice(&[("(a) shrink", shrink, 172.0, 160.0)]).is_err());
    // Too slow against the default: none; within 10 %: the first such option.
    assert!(arena_choice(&[("default", plain, 10_012.0, 88.0), ("(a) shrink", shrink, 172.0, 159.7)]).is_err());
    let rows = [("default", plain, 10_012.0, 88.0), ("(a) shrink", shrink, 5000.0, 89.0), ("(b) shrink + small workspace", small, 172.0, 96.0)];
    assert_eq!(arena_choice(&rows), Ok(("(b) shrink + small workspace", small)));
}

/// Voice Isolation's cost rows (the path: five runs from a clean worker,
/// weights, load time and the activation peak in the engine's cost table): one 7.8 s segment of
/// stereo 44.1 kHz through Fast (`dfn3`), the separation export alone (`htdemucs`, fp32) and Best
/// (both). Each Best job unloads the export after its pass, so its runs include the load.
/// The export's ~6 GB dip is not cuDNN's convolution workspace: loaded with
/// `conv_max_workspace: Some(false)` it dipped the same to the MB (stem 6061 MB, Best 6293 / 6757 MB
/// first / fifth run, three runs each alternating with the default, RTX 5060 Ti, under CPU load) in
/// the same time (`separate_best_tests::live_one_segment_time` warm median 138-139 ms against
/// 138-148), so the export keeps ONNX Runtime's default and `separate_best::FIRST_NEED*` stay.
#[test]
#[ignore = "live: CUDA worker build, AI runtime, the Voice Isolation models"]
fn measure_voice_isolation() {
    let Some((e, buf)) = live_engine() else { return };
    let dir = temp("residency-voice");
    let rate = crate::audio::demucs::SR;
    let n = crate::audio::demucs::SEGMENT;
    let x: Vec<f32> = (0..n * 2)
        .map(|i| {
            let t = (i / 2) as f32 / rate as f32;
            0.2 * (std::f32::consts::TAU * (180.0 + 40.0 * (t * 3.0).sin()) * t).sin() + 0.1 * (std::f32::consts::TAU * 110.0 * t).sin()
        })
        .collect();
    let input = dir.join("seg.wav");
    crate::audio::write_wav_f32_channels(&input, &x, rate, 2).unwrap();
    let (i, o) = (input.display().to_string(), dir.join("voice.wav").display().to_string());
    println!("GPU {} ({:.0} MB)", e.device.label, mb(e.device.vram().map_or(0, |v| v.total)));
    let mut next = 0u64;
    for (what, model, mode) in
        [("separate dfn3 (Fast)", "dfn3", None), ("separate htdemucs (stem)", "htdemucs", None), ("separate htdemucs (Best)", "htdemucs", Some("best"))]
    {
        let mut line = json!({"cmd": "separate", "input": i, "output": o, "model": model});
        if let Some(m) = mode {
            line["mode"] = json!(m);
        }
        println!("{}", measure(&e, &buf, &mut next, what, "7.8 s", Bucket::One, line).line());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Depth Anything 3 Mono Large's one-frame peaks for `depth::LARGE_PEAKS` (the
/// method): a 4K frame at working sizes 504 (its own), 1008 / 1260 / 1512 (the long side; Detail ▸ Max is 3 × 504) and 2016 / 2520 (a script's `size`, for the extrapolation), three runs each from
/// a clean worker; the peak is the free video memory before the model loaded less the lowest free
/// memory while it ran (weights, activations and the arena). Nothing else may use the GPU: pin the
/// RTX 5060 Ti (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=<its index>`) and close EffectCraft.
#[test]
#[ignore = "live: CUDA worker build, AI runtime, Depth Anything 3 Mono Large; an idle GPU"]
fn measure_mono_large_peaks() {
    let Some((e, buf)) = live_engine() else { return };
    let dir = temp("mono-large-peaks");
    let (w, h) = (3840u32, 2160u32);
    let (input, out) = (dir.join("f.bin"), dir.join("out.bin"));
    noise_frame(&input, w, h, 3, 1);
    let total = e.device.vram().map_or(0, |v| v.total);
    println!("GPU {} ({:.2} GiB)", e.device.label, total as f64 / (1u64 << 30) as f64);
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let mut next = 0u64;
    for size in [504u32, 1008, 1260, 1512, 2016, 2520] {
        e.unload(None);
        std::thread::sleep(Duration::from_millis(300));
        let before = free(&e);
        let mut lowest = before;
        let mut runs = Vec::new();
        let mut input_size = String::new();
        for _ in 0..3 {
            next += 1;
            let line = json!({"cmd": "depth", "model": "v3-mono-large", "input": input.display().to_string(), "width": w, "height": h,
                "size": size, "out": out.display().to_string()});
            let (res, took, low) = run(&e, &buf, next, line);
            let reply = res.unwrap_or_else(|err| panic!("v3-mono-large at {size}: {err}"));
            input_size = format!("{}x{}", reply["inputWidth"], reply["inputHeight"]);
            lowest = lowest.min(low.lowest);
            runs.push(format!("{} ms", took.as_millis()));
        }
        println!(
            "v3-mono-large at {size} (input {input_size}): peak {:.2} GiB (free {:.2} GiB before, lowest {:.2} GiB); runs {}",
            gib(before.saturating_sub(lowest)),
            gib(before),
            gib(lowest),
            runs.join(", ")
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Item 1: each restore / upscale pick (`EFFECTCRAFT_PICKS=a,b`, default all
/// offered) opened as its command opens it, run on a noise tile (`EFFECTCRAFT_TILE`, default 512
/// px) and on the 1080p frame's 512 px tile sizes (448×424 inner, 416×392 corner): each size's
/// first run (cuDNN's algorithm search) and the median of five warm runs, for the worker's session
/// options and each lever of [`Tuning`] flipped. `EFFECTCRAFT_PROFILE=1` instead runs the worker's
/// options once under ONNX Runtime's profiler and prints the warm run's five costliest operator
/// types with their provider and every node on the CPU provider (run it with
/// `CUDA_LAUNCH_BLOCKING=1`, so a node's time is its kernel's).
#[test]
#[ignore = "live: CUDA build, AI runtime, the 2420 exports; an idle GPU, EffectCraft closed"]
fn profile_restore_and_upscale_picks_on_a_tile() {
    let Some((e, _buf)) = live_engine() else { return };
    let only = std::env::var("EFFECTCRAFT_PICKS").ok();
    let wanted = |m: &str| only.as_deref().is_none_or(|l| l.split(',').any(|x| x == m));
    let tile: usize = std::env::var("EFFECTCRAFT_TILE").ok().and_then(|t| t.parse().ok()).unwrap_or(512);
    let profile = std::env::var_os("EFFECTCRAFT_PROFILE").is_some();
    let cuda = e.device.ort.cuda;
    println!("GPU {} (CUDA {cuda}); ONNX Runtime {:?}", e.device.label, e.device.ort.version);
    let mut picks: Vec<(&str, String, usize, Tuning)> = vec![];
    for m in effectcraft_ml_protocol::OFFERED_RESTORE_MODELS.iter().filter(|m| wanted(m)) {
        let Some(method) = super::restore::method(m) else { continue };
        match super::restore::choose(&e, method, true) {
            Ok(id) => picks.push(("restore", id.clone(), method.multiple, onnx::with_threads(super::restore::tuning(&e, &id), e.ort_threads()))),
            Err(err) => println!("restore {m}: {err:?}"),
        }
    }
    for m in effectcraft_ml_protocol::OFFERED_UPSCALE_MODELS.iter().filter(|m| wanted(m)) {
        let Some(method) = super::upscale::method(m) else { continue };
        match super::upscale::choose(&e, m, true) {
            Ok(id) => picks.push(("upscale", id.clone(), method.multiple, onnx::with_threads(super::upscale::tuning(&e, &id), e.ort_threads()))),
            Err(err) => println!("upscale {m}: {err:?}"),
        }
    }
    let dir = temp("picks-profile");
    for (cmd, id, multiple, worker) in picks {
        let Ok((_, path)) = e.require(&id) else { continue };
        e.unload(None);
        if profile {
            let prefix = dir.join(&id);
            // As the worker does: a tuned session that fails runs untuned (`upscale::tuned`).
            let mut tuning = worker;
            let mut model = onnx::open_profiled(&id, &path, cuda, tuning, &prefix).unwrap();
            let first = match tile_run(&model, multiple, (tile, tile)) {
                Ok(t) => t,
                Err(err) => {
                    println!("{cmd} {id}: the tuned session failed ({}); untuned", short(&err));
                    tuning = Tuning { prefer_nhwc: false, ..worker };
                    model = onnx::open_profiled(&id, &path, cuda, tuning, &prefix).unwrap();
                    tile_run(&model, multiple, (tile, tile)).unwrap()
                }
            };
            let warm = tile_run(&model, multiple, (tile, tile)).unwrap();
            println!("{cmd} {id} {tile}x{tile} ({tuning:?}): first {first:.0} ms, profiled warm run {warm:.0} ms");
            match model.end_profiling() {
                Some(f) => println!("  {}", last_run_profile(&f)),
                None => println!("  no profile"),
            }
            continue;
        }
        let variants = [
            ("worker", worker),
            ("heuristic search", Tuning { heuristic_search: true, ..worker }),
            ("NHWC flipped", Tuning { prefer_nhwc: !worker.prefer_nhwc, ..worker }),
            ("small workspace", Tuning { conv_max_workspace: Some(false), ..worker }),
            ("arena shrinks", Tuning { shrink_arena: true, ..worker }),
        ];
        for (label, tuning) in variants {
            std::thread::sleep(Duration::from_millis(300));
            let before = free(&e);
            let probe: memory::Probe = {
                let dev = e.device.candle.clone();
                Arc::new(move || crate::device::vram_of(&dev))
            };
            let sampler = PeakSampler::start(probe, Duration::from_millis(5));
            let t0 = Instant::now();
            let model = match onnx::open_with(&id, &path, cuda, tuning) {
                Ok(m) => m,
                Err(err) => {
                    println!("{cmd} {id} {label}: open failed: {err:?}");
                    continue;
                }
            };
            let open_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut cells = vec![];
            for size in [(tile, tile), (448, 424), (416, 392)] {
                let timed = || -> Result<String, String> {
                    let first = tile_run(&model, multiple, size)?;
                    let mut warm = (0..5).map(|_| tile_run(&model, multiple, size)).collect::<Result<Vec<f64>, String>>()?;
                    warm.sort_by(f64::total_cmp);
                    Ok(format!("{}x{}: first {first:.0} ms, warm {:.0} ms", size.0, size.1, warm[2]))
                };
                match timed() {
                    Ok(cell) => cells.push(cell),
                    Err(err) => {
                        cells.push(format!("{}x{}: failed ({})", size.0, size.1, short(&err)));
                        break;
                    }
                }
            }
            let (held, low) = (before.saturating_sub(free(&e)), sampler.map_or(before, |s| s.finish().lowest));
            let mem = format!("peak {:>5.0} MB, held {:>5.0} MB", mb(before.saturating_sub(low)), mb(held));
            println!("{cmd} {id:<26} {label:<17} open {open_ms:>5.0} ms | {mem} | {}", cells.join(" | "));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The start of error `e` (one line).
fn short(e: &str) -> String {
    e.chars().take(110).collect::<String>().replace('\n', " ")
}

/// One run of `model` on a `w × h` noise tile (padded to `multiple`); its time (ms).
fn tile_run(model: &onnx::OnnxModel, multiple: usize, (w, h): (usize, usize)) -> Result<f64, String> {
    let mut x = 7u32;
    let frame: Vec<f16> = (0..w * h * 3)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f16::from_f32((x >> 8) as f32 / 16_777_216.0)
        })
        .collect();
    let (pw, ph) = (onnx::pad_to(w, multiple), onnx::pad_to(h, multiple));
    let input = onnx::to_tensor(&frame, (w, h, 3), &[0, 1, 2], (pw, ph), onnx::Pad::Reflect, model.elem, model.layout);
    let name = model.inputs[0].name.clone();
    let t0 = Instant::now();
    model.run_view(&[(name.as_str(), &input, model.layout.shape(3, pw, ph))], |_, _| ()).map_err(|e| format!("{e:?}"))?;
    Ok(t0.elapsed().as_secs_f64() * 1000.0)
}

/// ONNX Runtime's profile `file`, the last `model_run` only: its kernel time per
/// operator type and provider (the five costliest), and the nodes on the CPU provider.
fn last_run_profile(file: &str) -> String {
    let text = std::fs::read_to_string(file).unwrap_or_default();
    let Ok(Value::Array(events)) = serde_json::from_str::<Value>(&text) else { return format!("profile {file}: unreadable") };
    let start = events.iter().filter(|ev| ev["name"].as_str() == Some("model_run")).filter_map(|ev| ev["ts"].as_f64()).fold(0.0, f64::max);
    let run_ms =
        events.iter().find(|ev| ev["name"].as_str() == Some("model_run") && ev["ts"].as_f64() == Some(start)).and_then(|ev| ev["dur"].as_f64()).unwrap_or(0.0)
            / 1000.0;
    let mut by: std::collections::BTreeMap<(String, String), (f64, usize)> = Default::default();
    let mut total = 0.0;
    let mut cpu = std::collections::BTreeSet::new();
    for ev in &events {
        let name = ev["name"].as_str().unwrap_or("");
        if ev["cat"].as_str() != Some("Node") || !name.ends_with("_kernel_time") || ev["ts"].as_f64().unwrap_or(0.0) < start {
            continue;
        }
        let op = ev["args"]["op_name"].as_str().unwrap_or("?").to_string();
        let provider = ev["args"]["provider"].as_str().unwrap_or("?").replace("ExecutionProvider", "");
        let dur = ev["dur"].as_f64().unwrap_or(0.0) / 1000.0;
        total += dur;
        if provider == "CPU" {
            cpu.insert(op.clone());
        }
        let e = by.entry((op, provider)).or_default();
        e.0 += dur;
        e.1 += 1;
    }
    let mut rows: Vec<_> = by.into_iter().collect();
    rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    let mut s = format!("model_run {run_ms:.0} ms, kernels {total:.0} ms over {} op types:", rows.len());
    for ((op, provider), (ms, n)) in rows.iter().take(5) {
        s.push_str(&format!(" {op} [{provider}] ×{n} {ms:.0} ms ({:.0} %);", 100.0 * ms / total.max(1e-9)));
    }
    s.push_str(&format!(" on the CPU: {cpu:?}"));
    s
}

/// The most 2xPublic RealPLKSR's mixed-precision float16 export may differ from its
/// float32 one (0..1 output, any channel of any pixel).
const PUBLIC_FP16_BAR: f32 = 0.01;

/// A `w × h` RGB float16 frame with gradients, discs, stripes, fine texture and
/// noise (the export check's 256 px fixture recipe with its own random numbers, so not the same
/// pixels: the textured pixels are where the full float16 export moved by up to 0.5).
fn textured_frame(path: &Path, w: usize, h: usize) {
    let mut x = 2476u32;
    let mut rnd = move || {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (x >> 8) as f32 / 16_777_216.0
    };
    let discs: Vec<(f32, f32, f32, [f32; 3])> =
        (0..6).map(|_| (rnd() * w as f32, rnd() * h as f32, 4.0 + rnd() * w.max(h) as f32 / 4.0, [rnd(), rnd(), rnd()])).collect();
    let mut data = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for xx in 0..w {
            let (fx, fy) = (xx as f32, y as f32);
            let mut px = [fx / (w - 1).max(1) as f32, fy / (h - 1).max(1) as f32, 0.5 + 0.5 * (fx * 0.07 + fy * 0.05).sin()];
            if let Some(d) = discs.iter().rev().find(|d| (fx - d.0).powi(2) + (fy - d.1).powi(2) < d.2 * d.2) {
                px = d.3;
            }
            let stripe = if 2 * y > h { 0.08 * (fx * 0.9).sin().signum() } else { 0.0 };
            for v in px {
                data.push(f16::from_f32((v + stripe + (rnd() - 0.5) * 0.1).clamp(0.0, 1.0)));
            }
        }
    }
    onnx::write_frame(path, &data).unwrap();
}

/// `png` as an RGB float16 frame file; its size.
fn png_frame(png: &Path, path: &Path) -> (usize, usize) {
    let img = image::open(png).unwrap_or_else(|e| panic!("{}: {e}", png.display())).to_rgb8();
    let data: Vec<f16> = img.as_raw().iter().map(|&v| f16::from_f32(f32::from(v) / 255.0)).collect();
    onnx::write_frame(path, &data).unwrap();
    (img.width() as usize, img.height() as usize)
}

/// 2xPublic upscaled 2× at precision `half` through the worker's `upscale` (whole
/// frames, asserted): the export it ran and the float16 result.
fn public_upscale(e: &Engine, buf: &Buf, id: u64, input: &Path, (w, h): (usize, usize), half: bool) -> (String, Vec<f16>) {
    let out = input.with_extension(if half { "fp16.out" } else { "fp32.out" });
    let line = json!({"cmd": "upscale", "model": "public_realplksr", "factor": 2, "width": w, "height": h, "input": input.display().to_string(),
        "out": out.display().to_string(), "format": "f16", "half": half});
    let (res, took, _) = run(e, buf, id, line);
    let reply = res.unwrap_or_else(|err| panic!("upscale half={half}: {err}"));
    assert_eq!(reply["tiles"].as_u64(), Some(1), "whole frames: {reply}");
    println!("  half={half}: {} in {} ms", reply["model"], took.as_millis());
    (reply["model"].as_str().unwrap_or_default().to_string(), onnx::read_frame(&out, 2 * w, 2 * h, 3).unwrap())
}

/// A float16 2xPublic export judged against the installed float32 one.
/// 2476 registered none (no float32-island split met [`PUBLIC_FP16_BAR`] on the textured frame), so
/// a candidate is named by `EFFECTCRAFT_ML_REGISTRY` (a `public_realplksr-fp16` entry) and found
/// through `EFFECTCRAFT_FRAME_WEIGHTS_DIR`; without one the test skips. With both installed the
/// worker runs the float16 one (the request's `half`, default on) and the float32 one when asked;
/// their outputs may differ by at most the bar on a textured 256 px frame and, with
/// `EFFECTCRAFT_FRAME=<png>` (a real frame, e.g. 1080p; never committed), on that frame.
/// `EFFECTCRAFT_PAIRS=n`: then `n` alternating float32 / float16 rows at 1080p (peak and fifth-run
/// time as the cost table records them).
#[test]
#[ignore = "live: CUDA worker build, AI runtime, both 2xPublic exports; an idle GPU, EffectCraft closed"]
fn public_realplksr_fp16_matches_fp32() {
    let Some((e, buf)) = live_engine() else { return };
    if e.registry.get("public_realplksr-fp16").is_none() {
        eprintln!("skipping: no public_realplksr-fp16 entry (EFFECTCRAFT_ML_REGISTRY names a candidate)");
        return;
    }
    assert_eq!(super::upscale::choose(&e, "public_realplksr", true).ok().as_deref(), Some("public_realplksr-fp16"), "both installed");
    assert_eq!(super::upscale::choose(&e, "public_realplksr", false).ok().as_deref(), Some("public_realplksr-fp32"));
    let dir = temp("public-fp16");
    let mut frames = vec![("textured 256 px".to_string(), dir.join("fixture.bin"), (256, 256))];
    textured_frame(&frames[0].1, 256, 256);
    if let Some(png) = std::env::var_os("EFFECTCRAFT_FRAME").map(PathBuf::from) {
        let path = dir.join("frame.bin");
        let size = png_frame(&png, &path);
        frames.push((png.display().to_string(), path, size));
    }
    let mut next = 0u64;
    let mut over_bar = vec![];
    for (name, path, size) in &frames {
        e.unload(None);
        next += 2;
        let (id32, a) = public_upscale(&e, &buf, next - 1, path, *size, false);
        let (id16, b) = public_upscale(&e, &buf, next, path, *size, true);
        assert_eq!((id32.as_str(), id16.as_str()), ("public_realplksr-fp32", "public_realplksr-fp16"));
        let d: Vec<f32> = a.iter().zip(&b).map(|(x, y)| (x.to_f32() - y.to_f32()).abs()).collect();
        let max = d.iter().copied().fold(0.0f32, f32::max);
        let over = d.iter().filter(|v| **v > PUBLIC_FP16_BAR).count();
        let mse = d.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / d.len().max(1) as f64;
        println!("{name} {}x{}: max |fp16 - fp32| {max:.5}, {over} values over {PUBLIC_FP16_BAR}, PSNR {:.1} dB", size.0, size.1, -10.0 * mse.log10());
        if max > PUBLIC_FP16_BAR {
            over_bar.push(format!("{name}: max {max} ({over} values)"));
        }
    }
    let pairs: usize = std::env::var("EFFECTCRAFT_PAIRS").ok().and_then(|n| n.parse().ok()).unwrap_or(0);
    if pairs > 0 {
        let (w, h) = (1920u32, 1080u32);
        let fa = dir.join("noise.bin");
        noise_frame(&fa, w, h, 3, 1);
        let (a, o) = (fa.display().to_string(), dir.join("noise.out").display().to_string());
        for _ in 0..pairs {
            for half in [false, true] {
                let line = json!({"cmd": "upscale", "model": "public_realplksr", "factor": 2, "width": w, "height": h, "input": a, "out": o, "half": half});
                let what = format!("upscale public_realplksr {}", if half { "fp16" } else { "fp32" });
                let row = measure(&e, &buf, &mut next, &what, "1920x1080", Bucket::P1080, line);
                println!("{} | level {}", row.line(), level_at(&e, Bucket::P1080));
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(over_bar.is_empty(), "over the {PUBLIC_FP16_BAR} bar: {over_bar:?}");
}

/// The earlier float32 2xPublic file, which the shipped Split / Concat
/// re-export replaces (it stays installed for the builds that pin it).
const PUBLIC_FILE: (&str, u64, &str) =
    ("public_realplksr/public_realplksr-fp32.onnx", 29_855_924, "ead4d332e7e12d53307882077ca475fc2f6f9fde482daf1820067b48dfd34aed");

/// The shipped float32 2xPublic (the Split / Concat re-export the registry
/// names) against the earlier file, both through the worker's `upscale` with the same float16 frame:
/// the textured 256 px frame and `EFFECTCRAFT_FRAME=<png>` (a real frame, e.g. 1080p; never
/// committed) may differ by at most [`PUBLIC_FP16_BAR`]. `EFFECTCRAFT_PAIRS=n`: then `n`
/// alternating earlier / Split-Concat rows at 1080p (peak and fifth-run time). Skips when either
/// file is not installed.
#[test]
#[ignore = "live: CUDA worker build, AI runtime, both float32 2xPublic files; an idle GPU, EffectCraft closed"]
fn public_realplksr_split_concat_matches_the_public_file() {
    let Some((new, new_buf)) = live_engine() else { return };
    let Some(spec) = new.registry.get("public_realplksr-fp32").cloned() else { panic!("no public_realplksr-fp32 row") };
    assert_ne!(spec.file, PUBLIC_FILE.0, "the registry names the re-export");
    let old_spec = ModelSpec { file: PUBLIC_FILE.0.into(), size: PUBLIC_FILE.1, sha256: PUBLIC_FILE.2.into(), ..spec.clone() };
    let Some((old, old_buf)) = live_engine_with(|r| r.add(old_spec.clone()).unwrap()) else { return };
    for (e, s) in [(&new, &spec), (&old, &old_spec)] {
        if e.dirs.locate(s).is_none() {
            eprintln!("skipping: {} is not installed", s.file);
            return;
        }
    }
    let dir = temp("public-fp32sc");
    let mut frames = vec![("textured 256 px".to_string(), dir.join("fixture.bin"), (256, 256))];
    textured_frame(&frames[0].1, 256, 256);
    if let Some(png) = std::env::var_os("EFFECTCRAFT_FRAME").map(PathBuf::from) {
        let path = dir.join("frame.bin");
        let size = png_frame(&png, &path);
        frames.push((png.display().to_string(), path, size));
    }
    let mut next = 0u64;
    let mut over_bar = vec![];
    for (name, path, size) in &frames {
        old.unload(None);
        new.unload(None);
        next += 1;
        let (_, a) = public_upscale(&old, &old_buf, next, path, *size, false);
        old.unload(None);
        let (_, b) = public_upscale(&new, &new_buf, next, path, *size, false);
        new.unload(None);
        let d: Vec<f32> = a.iter().zip(&b).map(|(x, y)| (x.to_f32() - y.to_f32()).abs()).collect();
        let max = d.iter().copied().fold(0.0f32, f32::max);
        let changed = d.iter().filter(|v| **v > 0.0).count();
        println!("{name} {}x{}: max |Split/Concat - 2420| {max:.5}, {changed} of {} values differ", size.0, size.1, d.len());
        if max > PUBLIC_FP16_BAR {
            over_bar.push(format!("{name}: max {max}"));
        }
    }
    let pairs: usize = std::env::var("EFFECTCRAFT_PAIRS").ok().and_then(|n| n.parse().ok()).unwrap_or(0);
    if pairs > 0 {
        let (w, h) = (1920u32, 1080u32);
        let fa = dir.join("noise.bin");
        noise_frame(&fa, w, h, 3, 1);
        let (a, o) = (fa.display().to_string(), dir.join("noise.out").display().to_string());
        let line = json!({"cmd": "upscale", "model": "public_realplksr", "factor": 2, "width": w, "height": h, "input": a, "out": o, "half": false});
        for _ in 0..pairs {
            for (what, e, buf) in [("upscale public_realplksr 2420 fp32", &old, &old_buf), ("upscale public_realplksr fp32sc", &new, &new_buf)] {
                old.unload(None);
                new.unload(None);
                let row = measure(e, buf, &mut next, what, "1920x1080", Bucket::P1080, line.clone());
                println!("{} | level {}", row.line(), level_at(e, Bucket::P1080));
            }
        }
        old.unload(None);
        new.unload(None);
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(over_bar.is_empty(), "over the {PUBLIC_FP16_BAR} bar: {over_bar:?}");
}
