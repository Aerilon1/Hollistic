#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use effectcraft_captions::speech::{MODELS, Recognizer, Request};
use effectcraft_ml_protocol::{CheckParams, CheckReply, Command, Progress};

use super::*;
use crate::runtime::Runtime;
use crate::worker::MlHost;
use crate::worker::tests::{runtime, scratch, worker_exe};

const T: Duration = Duration::from_secs(120);

fn progress(fraction: f64, message: &str) -> Progress {
    Progress { id: 1, fraction, message: message.into(), bytes: None, total: None, queued: None, cutout: None }
}

#[test]
fn stages_map_progress_into_their_share_and_keep_it_during_silence() {
    let seen: Mutex<Vec<(f64, String)>> = Mutex::default();
    let report = |f: f64, m: &str| {
        seen.lock().unwrap().push((f, m.to_string()));
        f < 0.95
    };
    let s = Stage::new(&report, 0.8, 1.0);
    assert!(s.on(None));
    assert!(s.on(Some(&progress(-1.0, "Loading the aligner"))));
    assert!(s.on(Some(&progress(0.5, "Aligning"))));
    assert!(s.on(None));
    assert!(s.on_download(Some(&progress(0.25, "Downloading mms-fa"))));
    assert!(!s.on(Some(&progress(1.0, "Aligning"))), "the caller's cancel comes back");
    let seen = seen.lock().unwrap();
    let f: Vec<f64> = seen.iter().map(|x| (x.0 * 1000.0).round() / 1000.0).collect();
    assert_eq!(f, vec![0.8, 0.8, 0.9, 0.9, 0.9, 1.0]);
    assert_eq!(seen[1].1, "Loading the aligner");
    assert_eq!(seen[4].1, "Downloading mms-fa (25%)");
}

#[test]
fn whisper_ids_and_files_follow_the_registry_layout() {
    assert_eq!(whisper_ids("small"), ["whisper-small".to_string(), "whisper-small-tokenizer".to_string()]);
    assert_eq!(whisper_ids("whisper-tiny"), ["whisper-tiny".to_string(), "whisper-tiny-tokenizer".to_string()]);
    let d = Path::new("m");
    assert_eq!(whisper_files(d, "base"), [d.join("whisper").join("base").join("model.safetensors"), d.join("whisper").join("base").join("tokenizer.json")]);
}

/// The model list Auto Captions offers is the worker's registry: every name has both files at
/// the paths [`whisper_files`] reads, with the size the dialog shows; the aligner is there too.
#[test]
fn captions_models_are_the_worker_registry() {
    let d = scratch("speech-registry");
    let host = Arc::new(MlHost::new(runtime(&d, 0), Ok(worker_exe())));
    let reply: CheckReply = host.call_as(&Command::Check(CheckParams::default()), T).unwrap();
    let find = |id: &str| reply.models.iter().find(|m| m.id == id).unwrap_or_else(|| panic!("{id} is not in the registry"));
    for (name, mb) in MODELS {
        let [model, tok] = whisper_ids(name);
        let (m, t) = (find(&model), find(&tok));
        let [mf, tf] = whisper_files(Path::new(""), name);
        assert_eq!(PathBuf::from(&m.file), mf);
        assert_eq!(PathBuf::from(&t.file), tf);
        assert!(m.downloadable && t.downloadable);
        assert_eq!((m.size as f64 / 1e6).round() as u32, *mb, "{name}");
    }
    assert_eq!(find(ALIGNER_ID).size, 1_262_047_414);
    assert_eq!(MODELS.len(), reply.models.iter().filter(|m| m.id.starts_with("whisper-") && !m.id.ends_with("-tokenizer")).count());
    // Presence is read from disk, without the worker.
    let rec = WorkerRecognizer::with_host(host.clone());
    assert!(rec.models().iter().all(|(_, have, _)| !have));
    for f in whisper_files(&d.join("models"), "base") {
        std::fs::create_dir_all(f.parent().unwrap()).unwrap();
        std::fs::write(&f, b"x").unwrap();
    }
    let models = rec.models();
    assert_eq!(models.iter().filter(|(_, have, _)| *have).map(|(n, ..)| n.as_str()).collect::<Vec<_>>(), vec!["base"]);
    host.stop();
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn check_needs_a_worker_and_a_models_folder() {
    let d = scratch("speech-check");
    let rec = WorkerRecognizer::with_host(Arc::new(MlHost::new(runtime(&d, 0), Ok(worker_exe()))));
    assert_eq!(rec.check(), Ok(()));
    let rt = Runtime { models_dir: None, ..runtime(&d, 0) };
    let rec = WorkerRecognizer::with_host(Arc::new(MlHost::new(rt.clone(), Ok(worker_exe()))));
    assert!(rec.check().unwrap_err().contains("no folder for the AI add-ons"));
    let rec = WorkerRecognizer::with_host(Arc::new(MlHost::new(rt, Err("no ML worker found".into()))));
    assert!(rec.check().unwrap_err().contains("no ML worker"));
    let _ = std::fs::remove_dir_all(&d);
}

/// A 16 kHz mono PCM16 WAV of `x`.
fn wav(x: &[f32]) -> Vec<u8> {
    let n = 2 * x.len() as u32;
    let mut b = Vec::new();
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + n).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&[16, 0, 0, 0, 1, 0, 1, 0, 0x80, 0x3e, 0, 0, 0, 0x7d, 0, 0, 2, 0, 16, 0]);
    b.extend_from_slice(b"data");
    b.extend_from_slice(&n.to_le_bytes());
    for s in x {
        b.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    b
}

/// A model that isn't there and can't be downloaded (a wrong file is in its place, which the
/// worker never replaces): the error names the registry ids, the download page and the folder.
#[test]
fn a_missing_model_names_its_files_and_where_they_go() {
    let d = scratch("speech-missing");
    for f in whisper_files(&d.join("models"), "tiny") {
        std::fs::create_dir_all(f.parent().unwrap()).unwrap();
        std::fs::write(&f, b"not the model").unwrap();
    }
    let clip = d.join("silence.wav");
    std::fs::write(&clip, wav(&vec![0.0; 16_000])).unwrap();
    let host = Arc::new(MlHost::new(runtime(&d, 0), Ok(worker_exe())));
    let rec = WorkerRecognizer::with_host(host.clone());
    let req = Request { wav: clip, model: "tiny".into(), language: Some("en".into()), ..Request::default() };
    let e = rec.recognise(&req, &|_, _| true).unwrap_err();
    assert!(e.contains("whisper-tiny"), "{e}");
    assert!(e.contains("https://huggingface.co/openai/whisper-tiny"), "{e}");
    assert!(e.contains(&d.join("models").join("whisper").join("tiny").display().to_string()), "{e}");
    host.stop();
    let _ = std::fs::remove_dir_all(&d);
}

// -- live --------------------------------------------------------------------------------------

/// The samples of a 16 kHz mono PCM16 fixture of `effectcraft-ml`.
fn fixture(name: &str) -> Vec<f32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("ml").join("testdata").join(name);
    let b = std::fs::read(path).unwrap();
    let at = b.windows(4).position(|w| w == b"data").unwrap() + 8;
    b[at..].as_chunks::<2>().0.iter().map(|c| f32::from(i16::from_le_bytes(*c)) / 32768.0).collect()
}

/// This machine's AI runtime (`%APPDATA%\Hollistic\runtime.json`).
fn live_host() -> Option<Arc<MlHost>> {
    let config = std::env::var_os("APPDATA").map(|a| PathBuf::from(a).join("Hollistic"))?;
    let rt = Runtime::locate(Some(&config));
    rt.models_dir.as_ref()?;
    let host = Arc::new(MlHost::new(rt, Ok(worker_exe())));
    if let Some(p) = host.problem() {
        eprintln!("skipping: {p}");
        return None;
    }
    Some(host)
}

/// Live: about a minute of talk (two readers) recognised and aligned through the worker, as Auto
/// Captions runs it. Run on the GPU with `EFFECTCRAFT_ML_WORKER` = a `cuda` worker build:
/// `cargo test -p effectcraft-aibridge --lib speech -- --ignored --nocapture`.
#[test]
#[ignore = "needs the AI runtime, the Whisper turbo and MMS weights (and a CUDA worker to be quick)"]
fn recognise_and_align_a_minute_live() {
    let Some(host) = live_host() else { return };
    let d = scratch("speech-live");
    let mut x = fixture("speech_a.wav");
    x.extend(vec![0.0; 16_000]);
    x.extend(fixture("speech_b.wav"));
    x.extend(vec![0.0; 8_000]);
    x.extend(fixture("speech_a.wav"));
    let secs = x.len() as f64 / 16_000.0;
    let clip = d.join("minute.wav");
    std::fs::write(&clip, wav(&x)).unwrap();
    let rec = WorkerRecognizer::with_host(host.clone());
    let req = Request { wav: clip.clone(), model: "large-v3-turbo".into(), language: None, align: true, ..Request::default() };
    let last = Mutex::new(0.0f64);
    let progress = |f: f64, _: &str| {
        let mut l = last.lock().unwrap();
        assert!(f + 1e-9 >= *l, "progress went back: {f} after {l}");
        *l = f;
        true
    };
    let t = std::time::Instant::now();
    let cold = rec.recognise(&req, &progress).unwrap_or_else(|e| panic!("{e}"));
    let cold_s = t.elapsed().as_secs_f64();
    *last.lock().unwrap() = 0.0;
    let t = std::time::Instant::now();
    let r = rec.recognise(&req, &progress).unwrap_or_else(|e| panic!("{e}"));
    let warm_s = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let plain = rec.recognise(&Request { align: false, ..req.clone() }, &|_, _| true).unwrap_or_else(|e| panic!("{e}"));
    let plain_s = t.elapsed().as_secs_f64();
    // The language alone (`languageOnly`), much faster than recognising.
    let t = std::time::Instant::now();
    assert_eq!(rec.detect(&req, &|_, _| true).unwrap_or_else(|e| panic!("{e}")), "en");
    eprintln!("language only: {:.2} s", t.elapsed().as_secs_f64());
    let hello = host.hello(T).unwrap();
    eprintln!(
        "{secs:.1} s of talk on {}: recognise + align cold {cold_s:.2} s, warm {warm_s:.2} s ({:.0}x real time); recognise only {plain_s:.2} s; {} words, language {}, engine {}{}",
        hello.device,
        secs / warm_s,
        r.words.len(),
        r.language,
        r.engine,
        hello.vram.map(|v| format!("; VRAM in use {:.2} GB of {:.2} GB", (v.total - v.free) as f64 / 1e9, v.total as f64 / 1e9)).unwrap_or_default()
    );
    assert_eq!(cold.words.len(), r.words.len());
    assert!(r.aligned, "{}", r.note);
    assert!(r.engine.contains("whisper large-v3-turbo") && r.engine.ends_with(ALIGNER_ID), "{}", r.engine);
    assert!(r.words.len() >= 175 && r.words.last().is_some_and(|w| w.end > secs - 5.0), "{}", r.words.len());
    // Punctuation and capitals past the first 30 s window.
    let late: Vec<&str> = r.words.iter().filter(|w| w.start > 32.0).map(|w| w.text.as_str()).collect();
    assert!(late.iter().filter(|w| w.ends_with(['.', ',', '?', '!'])).count() >= 5, "{late:?}");
    assert!(late.iter().filter(|w| w.chars().next().is_some_and(char::is_uppercase)).count() >= 5, "{late:?}");
    // Aligned times stay in order and near the recogniser's (same words, same order).
    assert_eq!(plain.words.len(), r.words.len());
    let mut moved = 0f64;
    for (a, p) in r.words.iter().zip(&plain.words) {
        assert_eq!(a.text, p.text);
        assert!(a.end > a.start && a.start >= 0.0 && a.end <= secs + 0.3, "{a:?}");
        moved = moved.max((a.start - p.start).abs());
    }
    let mean: f64 = r.words.iter().zip(&plain.words).map(|(a, p)| (a.start - p.start).abs()).sum::<f64>() / r.words.len() as f64;
    eprintln!("aligned starts differ from the recogniser's by {mean:.3} s on average, {moved:.3} s at most");
    assert!(mean < 0.5, "{mean}");
    // The first reader's words against torchaudio's alignment of the LibriSpeech transcript
    // (`parity.json`), matched by their letters in order.
    let parity: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../ml/testdata/parity.json")).unwrap()).unwrap();
    let spf = parity["mms"]["secondsPerFrame"].as_f64().unwrap();
    let refs: Vec<(String, f64, f64)> = parity["mms"]["alignment"]["words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| {
            let sp = w["spans"].as_array().unwrap();
            (w["norm"].as_str().unwrap().to_string(), sp[0][0].as_f64().unwrap() * spf, sp[sp.len() - 1][1].as_f64().unwrap() * spf)
        })
        .collect();
    let letters = |t: &str| t.to_lowercase().chars().filter(|c| c.is_ascii_lowercase() || *c == '\'').collect::<String>();
    let off = |words: &[effectcraft_captions::speech::RWord]| -> Vec<f64> {
        let mut k = 0;
        let mut d = Vec::new();
        for w in words.iter().filter(|w| w.end < 33.2) {
            if let Some(j) = refs[k..].iter().take(3).position(|(n, ..)| *n == letters(&w.text)) {
                let (_, s, e) = &refs[k + j];
                d.push((w.start - s).abs().max((w.end - e).abs()));
                k += j + 1;
            }
        }
        d
    };
    let (da, dp) = (off(&r.words), off(&plain.words));
    let within = |d: &[f64], t: f64| d.iter().filter(|x| **x <= t).count();
    eprintln!(
        "vs torchaudio's alignment of the transcript ({} / {} words matched): aligned {} within 40 ms (worst {:.3} s); recogniser alone {} within 40 ms (worst {:.3} s)",
        da.len(),
        refs.len(),
        within(&da, 0.04),
        da.iter().cloned().fold(0.0, f64::max),
        within(&dp, 0.04),
        dp.iter().cloned().fold(0.0, f64::max)
    );
    assert!(da.len() >= 70, "{}", da.len());
    assert!(within(&da, 0.04) as f64 >= 0.9 * da.len() as f64, "{da:?}");
    for w in r.words.windows(2) {
        assert!(w[1].start + 0.05 >= w[0].start, "{:?} before {:?}", w[1], w[0]);
    }
    // Retime's whole-clip alignment of the first reader's words.
    let words: Vec<String> = r.words.iter().take_while(|w| w.end < 33.0).map(|w| w.text.clone()).collect();
    let spans = rec.align(&clip, &words, "en").unwrap();
    assert_eq!(spans.len(), words.len());
    assert!(spans.iter().filter(|s| s.is_some()).count() as f64 >= 0.95 * words.len() as f64);
    host.stop();
    let _ = std::fs::remove_dir_all(&d);
}

/// 20 minutes of talk (the two fixtures alternated with seeded 0.5-3 s silences)
/// through [`WorkerRecognizer::recognise`] with alignment, as Auto Captions runs one piece; prints
/// the total (cold, then warm) and the worker's stages from the replies' `timings`. The engine-level
/// table with the accuracy checks is `recognise_twenty_minutes` in `effectcraft-ml`; this one adds
/// the protocol and the worker process. Run on the GPU with `EFFECTCRAFT_ML_WORKER` = a `cuda`
/// worker build and Hollistic closed:
/// `cargo test -p effectcraft-aibridge --profile gate auto_captions_twenty_minutes -- --ignored --nocapture`.
#[test]
#[ignore = "needs the AI runtime, the Whisper turbo and MMS weights and a CUDA worker; 20 minutes of audio"]
fn auto_captions_twenty_minutes() {
    let Some(host) = live_host() else { return };
    let d = scratch("speech-twenty");
    let (a, b) = (fixture("speech_a.wav"), fixture("speech_b.wav"));
    let mut x: Vec<f32> = Vec::new();
    let mut state = 0x2074_6d69u32;
    let mut copies = 0;
    while x.len() < 20 * 60 * 16_000 {
        for copy in [&a, &b] {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let silence = 8_000 + (state >> 8) as usize % (40_000 + 1);
            x.extend(std::iter::repeat_n(0.0, silence));
            x.extend_from_slice(copy);
            copies += 1;
        }
    }
    let secs = x.len() as f64 / 16_000.0;
    let clip = d.join("twenty.wav");
    std::fs::write(&clip, wav(&x)).unwrap();
    drop(x);
    let sink = Arc::new(Mutex::new(BTreeMap::new()));
    let rec = WorkerRecognizer::with_host(host.clone()).with_timings(sink.clone());
    let req = Request { wav: clip, model: "large-v3-turbo".into(), language: None, align: true, ..Request::default() };
    let mut last = None;
    for run in ["cold (includes loading the models)", "warm"] {
        sink.lock().unwrap().clear();
        let t = std::time::Instant::now();
        let r = rec.recognise(&req, &|_, _| true).unwrap_or_else(|e| panic!("{e}"));
        let total = t.elapsed().as_secs_f64();
        eprintln!(
            "{run}: {total:.2} s for {secs:.0} s of audio ({:.1}x real time); {} words in {copies} copies, aligned {}, {}",
            secs / total,
            r.words.len(),
            r.aligned,
            r.engine
        );
        let stages = sink.lock().unwrap().clone();
        let timed: f64 = stages.values().sum();
        for (stage, s) in &stages {
            eprintln!("    {stage:<20} {s:>8.2} s {:>5.1}%", 100.0 * s / total);
        }
        eprintln!("    {:<20} {:>8.2} s {:>5.1}%  (loading, audio read, protocol, host work)", "other", total - timed, 100.0 * (total - timed) / total);
        last = Some((r, stages));
    }
    let Some((r, stages)) = last else { return };
    assert!(r.aligned, "{}", r.note);
    assert!(r.words.len() >= 80 * copies / 2, "{} words", r.words.len());
    // No `recognise.dtw`: now Auto Captions asks for segment word
    // times when it aligns (`wordTimes: segment`), so Whisper's own timing pass doesn't run.
    assert!(!stages.contains_key("recognise.dtw"), "Whisper timed the words although the aligner does: {stages:?}");
    for stage in ["recognise.vad", "recognise.mel", "recognise.encoder", "recognise.decode", "align.emission", "align.viterbi"] {
        assert!(stages.contains_key(stage), "no `{stage}` timing: {stages:?}");
    }
    host.stop();
    let _ = std::fs::remove_dir_all(&d);
}

/// The GPU turn: Auto Captions over 1 and 20 minutes of talk (the fixtures with
/// seeded silences) on the 5060 Ti alone, on the Auto card alone (the 2080 Ti) and split across
/// both: the median wall time of `EFFECTCRAFT_SPLIT_RUNS` runs after a warm-up, and the split's
/// words against the 2080 Ti's unsplit run (word error rate, word-start deltas; not equality: the
/// shares decode with their own batches). Both GPUs idle, Hollistic closed:
/// `cargo test -p effectcraft-aibridge --profile gate --lib split_captions_live -- --ignored --nocapture`.
#[test]
#[ignore = "needs the AI runtime, Whisper turbo and MMS, both cards and a CUDA worker"]
fn split_captions_live() {
    use crate::route::Mode;
    use crate::split::tests::{SPLITS, live_runs, live_set, live_shares, live_two_cards, median, wer};
    let Some((host, router)) = live_two_cards() else { return };
    let d = scratch("split-captions");
    let (a, b) = (fixture("speech_a.wav"), fixture("speech_b.wav"));
    // `EFFECTCRAFT_SPLIT_MINUTES` (`1,20` by default): the clip lengths.
    let lengths: Vec<usize> =
        std::env::var("EFFECTCRAFT_SPLIT_MINUTES").ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_else(|| vec![1, 20]);
    for minutes in lengths {
        let mut x: Vec<f32> = Vec::new();
        let mut state = 0x3454_0000u32 + minutes as u32;
        while x.len() < minutes * 60 * 16_000 {
            for copy in [&a, &b] {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                x.extend(std::iter::repeat_n(0.0, 8_000 + (state >> 8) as usize % 40_001));
                x.extend_from_slice(copy);
            }
        }
        let secs = x.len() as f64 / 16_000.0;
        let clip = d.join(format!("talk-{minutes}.wav"));
        std::fs::write(&clip, wav(&x)).unwrap();
        let sink = Arc::new(Mutex::new(BTreeMap::new()));
        let rec = WorkerRecognizer::with_host(host.clone()).with_timings(sink.clone());
        let req = Request { wav: clip, model: "large-v3-turbo".into(), language: None, align: true, ..Request::default() };
        let mut words = BTreeMap::new();
        for (name, mode, split) in [("5060 Ti alone", Some(Mode::Primary), false), ("2080 Ti alone", None, false), ("split", None, true)] {
            live_set(&router, mode, split);
            let before = SPLITS.load(std::sync::atomic::Ordering::SeqCst);
            let mut times = vec![];
            let mut last = None;
            for run in 0..=live_runs() {
                live_shares();
                sink.lock().unwrap().clear();
                let t = std::time::Instant::now();
                let r = rec.recognise(&req, &|_, _| true).unwrap_or_else(|e| panic!("{name}: {e}"));
                if run > 0 {
                    times.push(t.elapsed().as_secs_f64());
                }
                last = Some(r);
            }
            let r = last.unwrap();
            let splits = SPLITS.load(std::sync::atomic::Ordering::SeqCst) - before;
            let m = median(times);
            let second = router.second.running_pid().is_some();
            eprintln!(
                "{minutes} min, {name}: {m:.2} s ({:.1}x real time), {} words, split {splits} times, second worker up {second}, {}",
                secs / m,
                r.words.len(),
                r.engine
            );
            let stages: Vec<String> = sink.lock().unwrap().iter().map(|(k, v)| format!("{k} {v:.2}")).collect();
            eprintln!("    stages (last run, summed over shares): {}; shares: {}", stages.join(", "), live_shares());
            // The planner may keep a short job on one card (its cold start): only no-split runs are checked.
            assert!(split || splits == 0, "{name}: split {splits} times");
            words.insert(name, r.words);
        }
        let (one, two) = (&words["2080 Ti alone"], &words["split"]);
        let text = |w: &[effectcraft_captions::speech::RWord]| w.iter().map(|w| w.text.clone()).collect::<Vec<_>>();
        let e = wer(&text(one), &text(two));
        let same: Vec<f64> = one.iter().zip(two.iter()).filter(|(p, q)| p.text == q.text).map(|(p, q)| (p.start - q.start).abs()).collect();
        let mean = same.iter().sum::<f64>() / same.len().max(1) as f64;
        let worst = same.iter().cloned().fold(0.0, f64::max);
        eprintln!(
            "{minutes} min: the split vs the 2080 Ti alone: WER {:.2} %, word starts differ by {mean:.3} s on average, {worst:.3} s at most (over {} words in step); vs the 5060 Ti: WER {:.2} %",
            100.0 * e,
            same.len(),
            100.0 * wer(&text(&words["5060 Ti alone"]), &text(two))
        );
        assert!(e < 0.05, "WER {e}");
    }
    live_set(&router, None, false);
    host.stop();
    router.second.stop();
    let _ = std::fs::remove_dir_all(&d);
}

/// A word the aligner left alone keeps the transcriber's time, clamped between its
/// aligned neighbours (which keep theirs); with no room between them it stays as it was.
#[test]
fn unaligned_words_stay_between_their_aligned_neighbours() {
    // "the" aligned, "1900s." not (its transcriber time overlaps both neighbours), "He" aligned.
    let mut t = vec![(6.5, 6.9), (6.8, 7.9), (7.75, 7.9), (9.0, 9.5)];
    keep_between_aligned(&mut t, &[true, false, true, false]);
    assert_eq!(t[0], (6.5, 6.9));
    assert_eq!(t[1], (6.9, 7.75));
    assert_eq!(t[2], (7.75, 7.9));
    assert_eq!(t[3], (9.0, 9.5), "after the last aligned word: as it was");
    let mut t = vec![(1.0, 2.0), (1.5, 1.6), (1.8, 2.5)];
    keep_between_aligned(&mut t, &[true, false, true]);
    assert_eq!(t[1], (1.5, 1.6), "no room between the neighbours");
}

/// A skipped word between aligned neighbours that touch gets no length at the
/// boundary instead of its own out-of-order time; between neighbours that overlap, its start stays
/// between theirs.
#[test]
fn a_skipped_word_between_touching_neighbours_stays_in_order() {
    let mut t = vec![(1.0, 2.0), (2.3, 2.4), (2.0, 2.5)];
    keep_between_aligned(&mut t, &[true, false, true]);
    assert_eq!(t[1], (2.0, 2.0));
    let mut t = vec![(1.0, 2.0), (0.4, 0.5), (2.0, 2.5)];
    keep_between_aligned(&mut t, &[true, false, true]);
    assert_eq!(t[1], (2.0, 2.0), "before its neighbour: moved to the boundary too");
    let mut t = vec![(1.0, 2.0), (2.3, 2.4), (1.8, 2.5)];
    keep_between_aligned(&mut t, &[true, false, true]);
    assert_eq!(t[1], (1.8, 2.4), "overlapping neighbours: its start no later than the next one's");
    let starts: Vec<f64> = t.iter().map(|x| x.0).collect();
    assert!(starts.windows(2).all(|p| p[0] <= p[1]), "{starts:?}");
    // Through the gap-sharing pass too (a run at a segment's edge falls back to it).
    let mut t = vec![(1.0, 2.0), (2.6, 2.7), (2.0, 2.5)];
    interpolate_unaligned(&mut t, &[true, false, true], &[3, 3, 3], &[0, 1, 1]);
    assert_eq!(t[1], (2.0, 2.0));
}

/// Recognition runs in the worker's `user` class.
#[test]
fn recognition_is_user_work() {
    let name = "speech-sched";
    let d = scratch(name);
    let (host, rec) = crate::worker::tests::recording_host(name, &d, 0);
    let r = WorkerRecognizer::with_host(Arc::new(host));
    // The fake worker doesn't know `recognise`: only what was sent matters.
    assert!(r.recognise(&Request { wav: d.join("a.wav"), model: "tiny".into(), ..Request::default() }, &|_, _| true).is_err());
    let lines = crate::worker::tests::recorded(&rec, "recognise");
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert_eq!(lines[0]["sched"], serde_json::json!({"class": "user", "rank": 0}));
    let _ = std::fs::remove_dir_all(d);
}

/// Auto Captions pins Whisper and the aligner from the first request to the end
/// of alignment: one `pin` before `recognise`, one `unpin` after `align`; a recognition without
/// alignment pins nothing.
#[test]
fn captions_pin_their_models_around_recognise_and_align() {
    let name = "speech-pins";
    let d = scratch(name);
    let rec = d.join("lines.jsonl");
    let env = vec![("EC_PROC_FAKE_RECORD", rec.display().to_string()), ("EC_PROC_FAKE_SPEECH", "1".to_string())];
    let host = Arc::new(crate::worker::tests::fake_host_env("mlframes", name, &d, env));
    let r = WorkerRecognizer::with_host(host.clone());
    let req = Request { wav: d.join("a.wav"), model: "large-v3-turbo".into(), align: true, ..Request::default() };
    let out = r.recognise(&req, &|_, _| true).unwrap();
    assert!(out.aligned, "{out:?}");
    let recorded = |cmd: &str| crate::worker::tests::recorded(&rec, cmd);
    let deadline = std::time::Instant::now() + T;
    while recorded("unpin").is_empty() {
        assert!(std::time::Instant::now() < deadline, "no unpin");
        std::thread::sleep(Duration::from_millis(20));
    }
    let pins = recorded("pin");
    assert_eq!(pins.len(), 1, "{pins:?}");
    // (In any order: a worker started for the request gets the live pins sorted, `sync_pins`.)
    let sorted = |v: &serde_json::Value| {
        let mut ids: Vec<String> = v.as_array().into_iter().flatten().filter_map(|m| m.as_str().map(str::to_string)).collect();
        ids.sort();
        ids
    };
    assert_eq!(sorted(&pins[0]["models"]), [ALIGNER_ID, "whisper-large-v3-turbo"]);
    assert_eq!(pins[0]["reason"], "Auto Captions");
    assert_eq!(sorted(&recorded("unpin")[0]["models"]), sorted(&pins[0]["models"]));
    let lines = std::fs::read_to_string(&rec).unwrap_or_default();
    let cmds: Vec<String> =
        lines.lines().filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok()).map(|v| v["cmd"].as_str().unwrap_or("").to_string()).collect();
    let at = |cmd: &str| cmds.iter().position(|c| c == cmd).unwrap_or(usize::MAX);
    assert!(at("pin") < at("recognise") && at("recognise") < at("align") && at("align") < at("unpin"), "{cmds:?}");
    // Without alignment: nothing pinned.
    r.recognise(&Request { align: false, ..req }, &|_, _| true).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(recorded("pin").len(), 1);
    assert!(host.pins().is_empty());
    host.stop();
    let _ = std::fs::remove_dir_all(d);
}

/// A worker that keeps one model loaded (a 6 GB card) — Whisper is not held through the
/// alignment (it stayed beside the aligner: 5.5 GB of 6): unpinned before `align`, and once the
/// worker's profile is known, not pinned at all.
#[test]
fn captions_let_whisper_go_for_the_aligner_on_a_one_model_card() {
    let name = "speech-pins-small";
    let d = scratch(name);
    let rec = d.join("lines.jsonl");
    let env =
        vec![("EC_PROC_FAKE_RECORD", rec.display().to_string()), ("EC_PROC_FAKE_SPEECH", "1".to_string()), ("EC_PROC_FAKE_MAX_RESIDENT", "1".to_string())];
    let host = Arc::new(crate::worker::tests::fake_host_env("mlframes", name, &d, env));
    let r = WorkerRecognizer::with_host(host.clone());
    let req = Request { wav: d.join("a.wav"), model: "large-v3-turbo".into(), align: true, ..Request::default() };
    let out = r.recognise(&req, &|_, _| true).unwrap();
    assert!(out.aligned, "{out:?}");
    assert_eq!(host.keeps_several_models(), Some(false));
    let cmds = || -> Vec<String> {
        let lines = std::fs::read_to_string(&rec).unwrap_or_default();
        lines.lines().filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok()).map(|v| v["cmd"].as_str().unwrap_or("").to_string()).collect()
    };
    let c = cmds();
    let at = |cmd: &str| c.iter().position(|x| x == cmd).unwrap_or(usize::MAX);
    // Unknown before the first request: pinned, then let go before the alignment.
    assert!(at("unpin") < at("align"), "{c:?}");
    assert!(host.pins().is_empty());
    // Known now: the next run pins nothing.
    let pins = c.iter().filter(|x| *x == "pin").count();
    r.recognise(&req, &|_, _| true).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(cmds().iter().filter(|x| *x == "pin").count(), pins, "{:?}", cmds());
    host.stop();
    let _ = std::fs::remove_dir_all(d);
}

/// `prewarm` sends one `preload` of the Whisper weights and the aligner at the
/// prefetch class (the popover's pre-warm); once it has finished another may go.
#[test]
fn prewarm_sends_preload() {
    let name = "speech-prewarm";
    let d = scratch(name);
    let rec = d.join("lines.jsonl");
    let env = vec![("EC_PROC_FAKE_RECORD", rec.display().to_string()), ("EC_PROC_FAKE_SPEECH", "1".to_string())];
    let host = Arc::new(crate::worker::tests::fake_host_env("mlframes", name, &d, env));
    let r = WorkerRecognizer::with_host(host.clone());
    let preloads = || crate::worker::tests::recorded(&rec, "preload");
    let wait = |what: &str, done: &dyn Fn() -> bool| {
        let deadline = std::time::Instant::now() + T;
        while !done() {
            assert!(std::time::Instant::now() < deadline, "{what}");
            std::thread::sleep(Duration::from_millis(20));
        }
    };
    r.prewarm("whisper-large-v3-turbo");
    wait("no preload", &|| !preloads().is_empty());
    let first = &preloads()[0];
    assert_eq!(first["models"], serde_json::json!(["whisper-large-v3-turbo", ALIGNER_ID]));
    assert_eq!(first["sched"]["class"], "prefetch");
    wait("the pre-warm never ended", &|| !r.prewarming.load(Ordering::SeqCst));
    r.prewarm("");
    wait("no second preload", &|| preloads().len() == 2);
    assert_eq!(preloads()[1]["models"], serde_json::json!([format!("whisper-{}", effectcraft_captions::speech::DEFAULT_MODEL), ALIGNER_ID]));
    host.stop();
    let _ = std::fs::remove_dir_all(d);
}

/// Words the aligner left out between two aligned words of their segment share
/// the gap by their length; at a segment's edge they are only kept between their neighbours.
#[test]
fn unaligned_words_are_interpolated() {
    // "a" aligned 1.0-1.2, "bb" and "cccc" not (provisional times anywhere), "d" aligned 1.8-2.0.
    let mut t = vec![(1.0, 1.2), (0.0, 0.1), (5.0, 6.0), (1.8, 2.0)];
    interpolate_unaligned(&mut t, &[true, false, false, true], &[1, 2, 4, 1], &[0, 0, 0, 0]);
    let r = |x: f64| (x * 1e9).round() / 1e9;
    assert_eq!(t.iter().map(|(a, b)| (r(*a), r(*b))).collect::<Vec<_>>(), vec![(1.0, 1.2), (1.2, 1.4), (1.4, 1.8), (1.8, 2.0)]);
    // The next aligned word is in another segment: clamped between the neighbours only.
    let mut t = vec![(1.0, 1.2), (1.1, 1.5), (3.0, 3.5)];
    interpolate_unaligned(&mut t, &[true, false, true], &[1, 1, 1], &[0, 0, 1]);
    assert_eq!(t[1], (1.2, 1.5));
    // After the last aligned word: as it was.
    let mut t = vec![(1.0, 1.2), (1.3, 1.5)];
    interpolate_unaligned(&mut t, &[true, false], &[1, 1], &[0, 0]);
    assert_eq!(t[1], (1.3, 1.5));
}

/// A recognition that will be aligned asks the worker for segment word times
/// (Whisper's own timing pass is skipped); one that won't, asks for nothing new.
#[test]
fn align_requests_segment_word_times() {
    let name = "speech-word-times";
    let d = scratch(name);
    let rec = d.join("lines.jsonl");
    let env = vec![("EC_PROC_FAKE_RECORD", rec.display().to_string()), ("EC_PROC_FAKE_SPEECH", "1".to_string())];
    let host = Arc::new(crate::worker::tests::fake_host_env("mlframes", name, &d, env));
    let r = WorkerRecognizer::with_host(host.clone());
    let req = Request { wav: d.join("a.wav"), model: "large-v3-turbo".into(), align: true, ..Request::default() };
    let out = r.recognise(&req, &|_, _| true).unwrap();
    assert!(out.aligned, "{out:?}");
    assert_eq!((out.words[0].start, out.words[0].end), (0.12, 0.48), "the aligner's times");
    r.recognise(&Request { align: false, ..req }, &|_, _| true).unwrap();
    let lines = crate::worker::tests::recorded(&rec, "recognise");
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert_eq!(lines[0]["wordTimes"], "segment");
    assert!(lines[1].get("wordTimes").is_none(), "{:?}", lines[1]);
    host.stop();
    let _ = std::fs::remove_dir_all(d);
}

/// The quality a request names reaches the worker's `recognise` line (the
/// DTW rerun after a failed alignment keeps it); none named sends none (the worker's default).
#[test]
fn the_quality_reaches_the_worker() {
    let name = "speech-quality";
    let d = scratch(name);
    let rec = d.join("lines.jsonl");
    let env = vec![("EC_PROC_FAKE_RECORD", rec.display().to_string()), ("EC_PROC_FAKE_SPEECH", "align-fails".to_string())];
    let host = Arc::new(crate::worker::tests::fake_host_env("mlframes", name, &d, env));
    let r = WorkerRecognizer::with_host(host.clone());
    let req = Request { wav: d.join("a.wav"), model: "large-v3-turbo".into(), align: true, quality: "accurate".into(), ..Request::default() };
    r.recognise(&req, &|_, _| true).unwrap();
    r.recognise(&Request { align: false, quality: String::new(), ..req.clone() }, &|_, _| true).unwrap();
    r.recognise(&Request { align: false, quality: "fast".into(), ..req }, &|_, _| true).unwrap();
    let lines = crate::worker::tests::recorded(&rec, "recognise");
    let q: Vec<Option<serde_json::Value>> = lines.iter().map(|l| l.get("quality").cloned()).collect();
    assert_eq!(q, [Some(serde_json::json!("accurate")), Some(serde_json::json!("accurate")), None, Some(serde_json::json!("fast"))], "{lines:?}");
    host.stop();
    let _ = std::fs::remove_dir_all(d);
}

/// When the whole alignment fails, the words are recognised again with Whisper's
/// own timing, and the result says alignment was skipped, as before.
#[test]
fn a_failed_align_reruns_with_dtw() {
    let name = "speech-align-fails";
    let d = scratch(name);
    let rec = d.join("lines.jsonl");
    let env = vec![("EC_PROC_FAKE_RECORD", rec.display().to_string()), ("EC_PROC_FAKE_SPEECH", "align-fails".to_string())];
    let host = Arc::new(crate::worker::tests::fake_host_env("mlframes", name, &d, env));
    let r = WorkerRecognizer::with_host(host.clone());
    let req = Request { wav: d.join("a.wav"), model: "large-v3-turbo".into(), align: true, ..Request::default() };
    let out = r.recognise(&req, &|_, _| true).unwrap();
    assert!(!out.aligned);
    assert!(out.note.starts_with("alignment skipped"), "{}", out.note);
    assert_eq!((out.words[0].start, out.words[0].end), (0.1, 0.5), "the recogniser's own times");
    let lines = crate::worker::tests::recorded(&rec, "recognise");
    assert_eq!(lines.iter().map(|l| l["wordTimes"].clone()).collect::<Vec<_>>(), vec![serde_json::json!("segment"), serde_json::json!("dtw")]);
    assert_eq!(crate::worker::tests::recorded(&rec, "align").len(), 1);
    host.stop();
    let _ = std::fs::remove_dir_all(d);
}

/// A translation asks the worker for the translate task with Whisper's own (DTW)
/// word times, and nothing aligns it or pins the aligner, even when the request says `align`.
#[test]
fn a_translation_asks_for_the_task_and_is_never_aligned() {
    let name = "speech-translate";
    let d = scratch(name);
    let rec = d.join("lines.jsonl");
    let env = vec![("EC_PROC_FAKE_RECORD", rec.display().to_string()), ("EC_PROC_FAKE_SPEECH", "1".to_string())];
    let host = Arc::new(crate::worker::tests::fake_host_env("mlframes", name, &d, env));
    let r = WorkerRecognizer::with_host(host.clone());
    let req = Request { wav: d.join("a.wav"), model: "large-v3".into(), align: true, translate: true, ..Request::default() };
    let out = r.recognise(&req, &|_, _| true).unwrap();
    assert!(!out.aligned && out.note.is_empty(), "{out:?}");
    let recorded = |cmd: &str| crate::worker::tests::recorded(&rec, cmd);
    let asked = recorded("recognise");
    assert_eq!(asked.len(), 1, "{asked:?}");
    assert_eq!(asked[0]["task"], "translate");
    assert!(asked[0].get("wordTimes").is_none(), "{:?}", asked[0]);
    assert!(recorded("align").is_empty() && recorded("pin").is_empty());
    host.stop();
    let _ = std::fs::remove_dir_all(d);
}

/// The Auto Captions popover asks whether the aligner is on disk: in the models
/// folder or PyTorch's hub cache, where the worker finds it too, at its full size.
#[test]
fn aligner_presence_is_read_where_the_worker_looks() {
    let d = scratch("speech-aligner");
    let (models, hub) = (d.join("models"), d.join("hub"));
    assert!(!aligner_on_disk(Some(&models), Some(&hub), 3));
    let f = models.join("mms").join("model.pt");
    std::fs::create_dir_all(f.parent().unwrap()).unwrap();
    std::fs::write(&f, b"ab").unwrap();
    assert!(!aligner_on_disk(Some(&models), Some(&hub), 3), "a partial download doesn't count");
    std::fs::write(&f, b"abc").unwrap();
    assert!(aligner_on_disk(Some(&models), None, 3));
    std::fs::remove_file(&f).unwrap();
    std::fs::create_dir_all(&hub).unwrap();
    std::fs::write(hub.join("model.pt"), b"abc").unwrap();
    assert!(aligner_on_disk(None, Some(&hub), 3), "the hub cache's copy counts");
    assert!(aligner_on_disk(Some(&models), Some(&hub), 3));
    // The host's answer uses the same check.
    let rec = WorkerRecognizer::with_host(Arc::new(MlHost::new(runtime(&d, 0), Ok(worker_exe()))));
    assert!(rec.aligner_downloaded().is_some());
    let _ = std::fs::remove_dir_all(&d);
}

/// The GPU turn's outputs of one worker build on one card, for
/// `effectcraft-ml`'s `score_parity_dirs`: `hello.json`; Whisper on `speech_a.wav` with the
/// reference's settings (`recognise-reference.json`), the defaults at Accurate
/// (`recognise-accurate.json`) and as Auto Captions runs it, aligned (`captions.json`). Into `EFFECTCRAFT_PARITY_OUT`. Run with
/// `EFFECTCRAFT_ML_WORKER` = the build and `CUDA_VISIBLE_DEVICES` = the card.
#[test]
#[ignore = "needs the AI runtime, Whisper, MMS and a CUDA worker"]
fn precision_parity_outputs() {
    use effectcraft_ml_protocol::{AudioRef, Quality, RecogniseParams, RecogniseReply};
    let Some(out) = std::env::var_os("EFFECTCRAFT_PARITY_OUT").map(PathBuf::from) else { return };
    let Some(host) = live_host() else { return };
    std::fs::create_dir_all(&out).unwrap();
    let hello = host.hello(T).unwrap();
    std::fs::write(out.join("hello.json"), serde_json::to_string_pretty(&hello).unwrap()).unwrap();
    eprintln!("{} ({:?}, bf16 {:?})", hello.device, hello.kernels.kernel_arch, hello.kernels.bf16);
    let long = Duration::from_secs(1800);
    let call = |c: &Command| host.call(c, &mut |_| true, long);
    let a = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("ml").join("testdata").join("speech_a.wav");
    let p = |quality, reference: bool| RecogniseParams {
        audio: AudioRef::Path(a.display().to_string()),
        model: None,
        language: None,
        hotwords: vec![],
        verbatim: false,
        hint: reference.then(String::new),
        vad: reference.then_some(false),
        fallback: reference.then_some(false),
        language_only: false,
        timings: false,
        word_times: None,
        quality: Some(quality),
        vad_model: None,
        task: None,
        split: None,
    };
    for (name, params) in [("reference", p(Quality::Fast, true)), ("accurate", p(Quality::Accurate, false))] {
        let r: RecogniseReply = call(&Command::Recognise(params)).unwrap_or_else(|e| panic!("{name}: {e}")).decode().unwrap();
        eprintln!("{name}: {} ({})", r.segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" "), r.engine);
        std::fs::write(out.join(format!("recognise-{name}.json")), serde_json::to_string_pretty(&r).unwrap()).unwrap();
    }
    let rec = WorkerRecognizer::with_host(host.clone());
    let req = Request { wav: a.clone(), model: "large-v3-turbo".into(), language: None, align: true, ..Request::default() };
    let captions = rec.recognise(&req, &|_, _| true).unwrap_or_else(|e| panic!("captions: {e}"));
    std::fs::write(out.join("captions.json"), serde_json::to_string_pretty(&captions).unwrap()).unwrap();
    host.stop();
}

/// A captions split that fails (here the plan request runs out of memory on
/// the 2080 Ti) runs the recognition as one request, as an earlier version ran it (the job doesn't fail where an
/// unsplit run would have finished), like Sidon's split fallback.
#[test]
fn a_failed_captions_split_runs_as_one_request() {
    use crate::cards::Card;
    use crate::route::{Mode, Router};
    let name = "speech-split-fallback";
    let d = scratch(name);
    let (rec_p, rec_s) = (d.join("primary.jsonl"), d.join("second.jsonl"));
    let env = |rec: &Path, speech: &str| vec![("EC_PROC_FAKE_RECORD", rec.display().to_string()), ("EC_PROC_FAKE_SPEECH", speech.to_string())];
    let primary = MlHost::shared(crate::worker::tests::fake_host_env("mlframes", name, &d, env(&rec_p, "1")));
    let second = MlHost::shared(crate::worker::tests::fake_host_env("mlframes", name, &d, env(&rec_s, "oom")));
    let main = d.join(crate::worker::exe_file_name());
    std::fs::write(&main, b"x").unwrap();
    std::fs::write(d.join(crate::worker_pick::sm75_file_name()), b"x").unwrap();
    let card = |index: u32, name: &str, bus: &str, gb: u64, cc: (u32, u32)| Card {
        index,
        uuid: format!("GPU-{index:08x}-3454-0000-0000-00000000r3v1"),
        name: name.into(),
        bus: bus.into(),
        vram_total: gb << 30,
        compute_cap: Some(cc),
    };
    let r = Router::new(&primary, second, Some(main));
    r.set_cards(vec![
        card(0, "NVIDIA GeForce RTX 5060 Ti", "00000000:01:00.0", 16, (12, 0)),
        card(1, "NVIDIA GeForce RTX 2080 Ti", "00000000:05:00.0", 22, (7, 5)),
    ]);
    *r.mode.lock().unwrap() = Some(Mode::Auto);
    primary.attach_router(&r);
    // 20 minutes of silence at 16 kHz: long enough for the planner to split it.
    let clip = d.join("talk.wav");
    std::fs::write(&clip, wav(&vec![0.0; 20 * 60 * 16_000])).unwrap();
    let rec = WorkerRecognizer::with_host(primary.clone());
    let req = Request { wav: clip, model: "large-v3-turbo".into(), align: false, ..Request::default() };
    let deadline = std::time::Instant::now() + T;
    while crate::worker::frames_in_flight() > 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    let out = rec.recognise(&req, &|_, _| true);
    let plans: Vec<_> =
        crate::worker::tests::recorded(&rec_s, "recognise").into_iter().filter(|l| l.pointer("/split/plan") == Some(&serde_json::json!(true))).collect();
    assert_eq!(plans.len(), 1, "the split's plan went to the second card");
    let out = out.unwrap_or_else(|e| panic!("the job failed: {e}"));
    assert_eq!(out.words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), ["hello"], "one request on the primary");
    let one = crate::worker::tests::recorded(&rec_p, "recognise");
    assert!(one.iter().any(|l| l.get("split").is_none()), "the one request is 3452's: {one:?}");
    assert!(r.state.lock().unwrap().lease.is_none(), "the lease is gone");
    r.second.stop();
    primary.stop();
    let _ = std::fs::remove_dir_all(&d);
}

// -- a known script over a music bed ---------------------------------------------

/// `speech_a`'s four LibriSpeech utterances (the transcript in `parity.json`), in lines of at most
/// eight words: what a pasted script holds.
const SCRIPT_A: [&str; 4] = [
    "MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES AND WE ARE GLAD TO WELCOME HIS GOSPEL",
    "NOR IS MISTER QUILTER'S MANNER LESS INTERESTING THAN HIS MATTER",
    "HE TELLS US THAT AT THIS FESTIVE SEASON OF THE YEAR WITH CHRISTMAS AND ROAST BEEF LOOMING BEFORE US SIMILES DRAWN FROM EATING AND ITS RESULTS OCCUR MOST READILY TO THE MIND",
    "HE HAS GRAVE DOUBTS WHETHER SIR FREDERICK LEIGHTON'S WORK IS REALLY GREEK AFTER ALL AND CAN DISCOVER IN IT BUT LITTLE OF ROCKY ITHACA",
];

/// A drum bed under `n` samples at 16 kHz: a kick (a falling 110 → 50 Hz thump) on every beat at
/// 120 BPM, a seeded noise hat between them and a held bass note, at about the speech's level.
fn beat_bed(n: usize) -> Vec<f32> {
    let mut seed = 0x2242u32;
    let mut noise = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as f32 / u32::MAX as f32 * 2.0 - 1.0
    };
    (0..n)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            let k = t % 0.5;
            let kick = (-k * 18.0).exp() * (std::f32::consts::TAU * (50.0 + 60.0 * (-k * 30.0).exp()) * k).sin();
            let h = (t + 0.25) % 0.5;
            let hat = (-h * 60.0).exp() * noise() * 0.5;
            let bass = 0.25 * (std::f32::consts::TAU * 55.0 * t).sin();
            0.35 * (kick + hat + bass)
        })
        .collect()
}

/// Live: `speech_a`'s utterances one second apart over a drum bed, aligned as `captions.script`
/// aligns a pasted script (every word in one request over the whole span, then
/// `effectcraft_captions::script::place`): each line starts within 150 ms of where the aligner puts
/// it in that utterance alone, without the music; again with the voice isolated first (Voice
/// Isolation Best's separation) when its model is installed. Run on the 5060 Ti with
/// `EFFECTCRAFT_ML_WORKER` = a `cuda` worker build:
/// `cargo test -p effectcraft-aibridge --profile gate --lib script_over_a_music_bed -- --ignored --nocapture`.
/// (A lib test: it uses the worker test helpers.)
#[test]
#[ignore = "needs the AI runtime, the MMS aligner weights (and a CUDA worker to be quick)"]
fn script_over_a_music_bed_lands_within_150_ms_live() {
    use effectcraft_captions::script::{lines, place, words};
    use effectcraft_effects::audio_rack::cached::{SeparateReq, Separator};
    let Some(host) = live_host() else { return };
    let d = scratch("script-live");
    let a = fixture("speech_a.wav");
    let lengths = [93_680usize, 77_040, 199_760, 158_400];
    assert_eq!(lengths.iter().sum::<usize>(), a.len());
    let rec = WorkerRecognizer::with_host(host.clone());
    // The lines (eight words at most) and where each starts alone, without the music.
    let gap = 16_000usize;
    let mut vocal: Vec<f32> = vec![0.0; gap];
    let mut script: Vec<String> = vec![];
    let mut truth: Vec<f64> = vec![];
    let mut from = 0usize;
    for (k, (len, text)) in lengths.iter().zip(SCRIPT_A).enumerate() {
        let utt = &a[from..from + len];
        from += len;
        let offset = vocal.len() as f64 / 16_000.0;
        let toks: Vec<String> = text.split_whitespace().map(str::to_string).collect();
        let alone = d.join(format!("utt{k}.wav"));
        std::fs::write(&alone, wav(utt)).unwrap();
        let got = rec.align(&alone, &toks, "en").unwrap_or_else(|e| panic!("{e}"));
        for (c, chunk) in toks.chunks(8).enumerate() {
            let first = got[c * 8].unwrap_or_else(|| panic!("utterance {k}: the aligner missed {:?} alone", chunk[0]));
            truth.push(offset + first.0);
            script.push(chunk.join(" "));
        }
        vocal.extend_from_slice(utt);
        vocal.extend(vec![0.0; gap]);
    }
    let script = lines(&script.join("\n"));
    assert_eq!(script.len(), truth.len());
    let bed = beat_bed(vocal.len());
    let mix: Vec<f32> = vocal.iter().zip(&bed).map(|(v, b)| v + b).collect();
    let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
    eprintln!("speech RMS {:.3}, bed RMS {:.3}, {:.1} s, {} lines", rms(&vocal), rms(&bed), mix.len() as f64 / 16_000.0, script.len());
    let run = |name: &str, x: &[f32]| {
        let path = d.join(format!("{name}.wav"));
        std::fs::write(&path, wav(x)).unwrap();
        let t = std::time::Instant::now();
        let got = rec.align(&path, &words(&script), "en").unwrap_or_else(|e| panic!("{name}: {e}"));
        let placed = place(&script, &got, x.len() as f64 / 16_000.0).unwrap_or_else(|| panic!("{name}: nothing placed"));
        let errs: Vec<f64> = placed.iter().zip(&truth).map(|(l, t)| (l.words[0].0 - t).abs()).collect();
        let worst = errs.iter().copied().fold(0.0, f64::max);
        eprintln!(
            "{name}: {:.2} s, {} of {} lines placed, line starts off by {:.0} ms at most ({:?} ms)",
            t.elapsed().as_secs_f64(),
            placed.iter().filter(|l| l.placed).count(),
            placed.len(),
            worst * 1000.0,
            errs.iter().map(|e| (e * 1000.0).round()).collect::<Vec<_>>()
        );
        worst
    };
    let plain = run("bed", &mix);
    // Isolate the voice first: the worker's separation, as `captions.script {isolate}` asks for it.
    let stereo: Vec<f32> = mix.iter().flat_map(|v| [*v, *v]).collect();
    let sep = crate::separate::WorkerSeparator::with_host(host.clone());
    let isolated = match sep.separate(&SeparateReq { audio: &stereo, rate: 16_000, model: "htdemucs", mode: "best" }, &|| false) {
        Ok(voice) => Some(run("isolated", &effectcraft_captions::clean::downmix(&voice))),
        Err(e) => {
            eprintln!("isolation skipped: {e}");
            None
        }
    };
    host.stop();
    let _ = std::fs::remove_dir_all(&d);
    assert!(plain <= 0.150, "over the drum bed a line started {:.0} ms off", plain * 1000.0);
    if let Some(w) = isolated {
        assert!(w <= 0.150, "isolated, a line started {:.0} ms off", w * 1000.0);
    }
}
