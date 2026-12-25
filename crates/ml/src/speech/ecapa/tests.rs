//! Parity with speechbrain (`testdata/parity.json`, `make_parity.py`) and the `similarity`
//! command. The front-end tests always run; the network tests need the checkpoint
//! (`EFFECTCRAFT_MODELS_DIR` or the machine's `runtime.json`) and skip without it.

use std::sync::OnceLock;

use candle_core::Device;
use effectcraft_ml_protocol::{AudioRef, Command, ErrorKind, Event, SimilarityParams, SimilarityReply};
use serde_json::Value;

use super::*;
use crate::config::Config;
use crate::models::Registry;
use crate::testutil::{floats, model_file, parity, temp, testdata};

fn clip(name: &str) -> Vec<f32> {
    audio::load(&testdata(name), None, None).unwrap()
}

/// speech_a's halves as in the parity file.
fn halves() -> (Vec<f32>, Vec<f32>) {
    let a = clip("speech_a.wav");
    let spans = &parity()["ecapa"]["config"]["spans"];
    let cut = spans["a_first"][1].as_u64().unwrap() as usize;
    assert_eq!(spans["a_second"][0].as_u64().unwrap() as usize, cut);
    (a[..cut].to_vec(), a[cut..].to_vec())
}

/// Largest absolute difference between the parity's subsampled rows and ours.
fn max_row_error(want: &Value, got: &[Vec<f32>]) -> f32 {
    let index = want["index"].as_array().unwrap();
    let rows = want["rows"].as_array().unwrap();
    let mut worst = 0f32;
    for (i, row) in index.iter().zip(rows) {
        let ours = &got[i.as_u64().unwrap() as usize];
        for (a, b) in floats(row).iter().zip(ours) {
            worst = worst.max((a - b).abs());
        }
    }
    worst
}

fn mean_std(rows: &[Vec<f32>]) -> (f64, f64) {
    let all: Vec<f64> = rows.iter().flatten().map(|v| f64::from(*v)).collect();
    let mean = all.iter().sum::<f64>() / all.len() as f64;
    let var = all.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / all.len() as f64;
    (mean, var.sqrt())
}

#[test]
fn the_filterbank_matches_speechbrain() {
    let fb = fbank::Fbank::new(&Device::Cpu).unwrap();
    for (file, key) in [("speech_a.wav", "a"), ("speech_b.wav", "b")] {
        let x = clip(file);
        let want = &parity()["ecapa"]["clips"][key];
        let feats = fb.features(&x).unwrap().to_vec2::<f32>().unwrap();
        assert_eq!(feats.len() as u64, want["frames"].as_u64().unwrap(), "{file}");
        assert_eq!(feats[0].len(), 80);
        // Log-mel in dB (range about -50 … +30 here): f32 rounding of the DFT only.
        let err = max_row_error(&want["fbank"], &feats);
        eprintln!("{file}: fbank max error {err} dB");
        assert!(err < 2e-3, "{file}: fbank max error {err} dB");
        let (mean, std) = mean_std(&feats);
        let s = &want["fbank"]["stats"];
        assert!((mean - s["mean"].as_f64().unwrap()).abs() < 1e-4, "{file}: mean {mean} vs {}", s["mean"]);
        assert!((std - s["std"].as_f64().unwrap()).abs() < 1e-4, "{file}: std {std}");
        for (b, m) in floats(&want["fbank"]["binMean"]).iter().enumerate() {
            let ours = feats.iter().map(|r| f64::from(r[b])).sum::<f64>() / feats.len() as f64;
            // (speechbrain's per-bin means were summed in float32.)
            assert!((ours - f64::from(*m)).abs() < 5e-4, "{file}: bin {b} mean {ours} vs {m}");
        }
        // After the sentence mean: channels first, every bin centred.
        let normed = fb.normalised(&x).unwrap().t().unwrap().to_vec2::<f32>().unwrap();
        let err = max_row_error(&want["normed"], &normed);
        assert!(err < 2e-3, "{file}: normalised max error {err}");
    }
}

/// The checkpoint, loaded once on the CPU (`None`: not on this machine).
fn model() -> Option<&'static Ecapa> {
    static M: OnceLock<Option<Ecapa>> = OnceLock::new();
    M.get_or_init(|| model_file(MODEL_ID).map(|p| Ecapa::load(&p, &Device::Cpu).unwrap())).as_ref()
}

#[test]
fn embeddings_match_speechbrain() {
    let Some(m) = model() else { return };
    let (first, second) = halves();
    let clips = [("a", clip("speech_a.wav")), ("a_first", first), ("a_second", second), ("b", clip("speech_b.wav"))];
    let mut ours = std::collections::HashMap::new();
    for (key, x) in &clips {
        let t = std::time::Instant::now();
        let e = m.embed(x).unwrap();
        let want = floats(&parity()["ecapa"]["clips"][*key]["embedding"]);
        assert_eq!(e.len(), 192);
        let c = cosine(&e, &want);
        let norm = e.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
        let want_norm = parity()["ecapa"]["clips"][*key]["norm"].as_f64().unwrap();
        eprintln!("{key}: cosine to speechbrain {c:.6}, norm {norm:.3} vs {want_norm:.3}, {:.2} s of audio in {:?}", x.len() as f64 / 16_000.0, t.elapsed());
        assert!(c >= 0.999, "{key}: cosine {c}");
        assert!((norm / want_norm - 1.0).abs() < 1e-3, "{key}: norm {norm} vs {want_norm}");
        ours.insert(*key, e);
    }
    // Pairwise similarities as speechbrain's, and the voices told apart.
    for (pair, want) in parity()["ecapa"]["cosine"].as_object().unwrap() {
        let (x, y) = pair.split_once('|').unwrap();
        let got = cosine(&ours[x], &ours[y]);
        assert!((f64::from(got) - want.as_f64().unwrap()).abs() < 2e-3, "{pair}: {got} vs {want}");
    }
    let same = cosine(&ours["a_first"], &ours["a_second"]);
    let other = cosine(&ours["a_first"], &ours["b"]).max(cosine(&ours["a_second"], &ours["b"]));
    assert!(same > 0.8 && other < 0.3 && same - other > 0.5, "same speaker {same}, different {other}");
}

#[test]
fn layer_outputs_match_speechbrain() {
    let Some(m) = model() else { return };
    let x = clip("speech_b.wav");
    let feats = m.fbank().normalised(&x).unwrap();
    let layers = &parity()["ecapa"]["clips"]["b"]["layers"];
    for (name, t) in m.net().taps(&feats).unwrap() {
        let want = &layers[name.as_str()];
        let v: Vec<f64> = t.flatten_all().unwrap().to_vec1::<f32>().unwrap().into_iter().map(f64::from).collect();
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let std = (v.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        let (wm, ws) = (want["mean"].as_f64().unwrap(), want["std"].as_f64().unwrap());
        assert_eq!(v.len() as u64, want["count"].as_u64().unwrap(), "{name}");
        assert!((mean - wm).abs() < 1e-3 * ws.max(1e-3) + 1e-5 && (std / ws - 1.0).abs() < 1e-3, "{name}: mean {mean} vs {wm}, std {std} vs {ws}");
        // The first 8 channels at frame 0.
        let frames = t.dim(1).unwrap();
        for (c, w) in floats(&want["head"]).iter().enumerate() {
            let got = v[c * frames] as f32;
            assert!((got - w).abs() < 1e-3 * (1.0 + w.abs()), "{name}[{c}, 0]: {got} vs {w}");
        }
    }
}

fn last(buf: &crate::testutil::Buf) -> Event {
    buf.events().pop().unwrap()
}

/// An engine whose models folder holds the checkpoint (or `None`).
fn engine_with_model() -> Option<(std::sync::Arc<Engine>, crate::testutil::Buf)> {
    let file = model_file(MODEL_ID)?;
    // <models>/quality_gate/ecapa/embedding_model.ckpt
    let dir = file.ancestors().nth(3)?.to_path_buf();
    let config = Config { models_dir: Some(dir), ..Config::default() };
    Some(crate::testutil::engine(config, Registry::builtin().all().to_vec()))
}

fn run(e: &Engine, buf: &crate::testutil::Buf, id: u64, p: SimilarityParams) -> Event {
    let j = e.register(id).unwrap();
    e.run(&j, Command::Similarity(p));
    last(buf)
}

#[test]
fn similarity_scores_takes_against_a_cached_reference() {
    let Some((e, buf)) = engine_with_model() else { return };
    let a = testdata("speech_a.wav").display().to_string();
    let b = testdata("speech_b.wav").display().to_string();
    let reference = AudioRef::Span { path: a.clone(), start: None, end: Some(16.0) };
    let p = SimilarityParams {
        reference: reference.clone(),
        inputs: vec![AudioRef::Span { path: a.clone(), start: Some(16.0), end: None }, AudioRef::Path(b.clone())],
    };
    let Event::Done(d) = run(&e, &buf, 1, p.clone()) else { panic!("{:?}", buf.events()) };
    let r: SimilarityReply = d.decode().unwrap();
    assert_eq!(r.model, MODEL_ID);
    assert!(!r.cached);
    let want = &parity()["ecapa"]["cosine"];
    assert!((f64::from(r.scores[0]) - want["a_first|a_second"].as_f64().unwrap()).abs() < 2e-3, "{:?}", r.scores);
    assert!((f64::from(r.scores[1]) - want["a_first|b"].as_f64().unwrap()).abs() < 2e-3, "{:?}", r.scores);
    assert!(buf.events().iter().any(|ev| matches!(ev, Event::Progress(p) if p.id == 1)));
    assert_eq!(e.loaded(), vec![MODEL_ID.to_string()]);
    // The reference again: from the cache, same scores.
    let Event::Done(d) = run(&e, &buf, 2, p) else { panic!() };
    let again: SimilarityReply = d.decode().unwrap();
    assert!(again.cached);
    assert_eq!(again.scores, r.scores);
    // A missing input or one too short to hold a voice is the caller's mistake.
    let missing = SimilarityParams { reference: reference.clone(), inputs: vec![AudioRef::Path(format!("{a}.missing"))] };
    let Event::Error(f) = run(&e, &buf, 3, missing) else { panic!() };
    assert_eq!(f.kind, ErrorKind::BadRequest, "{}", f.error);
    let short = SimilarityParams { reference, inputs: vec![AudioRef::Span { path: b.clone(), start: Some(1.0), end: Some(1.05) }] };
    let Event::Error(f) = run(&e, &buf, 4, short) else { panic!() };
    assert!(f.kind == ErrorKind::BadRequest && f.error.contains("too short"), "{}", f.error);
    // A reference too short names its file too.
    let short_ref = SimilarityParams { reference: AudioRef::Span { path: b.clone(), start: Some(2.0), end: Some(2.05) }, inputs: vec![AudioRef::Path(a)] };
    let Event::Error(f) = run(&e, &buf, 5, short_ref) else { panic!() };
    assert!(f.kind == ErrorKind::BadRequest && f.error.contains("too short") && f.error.contains(&b), "{}", f.error);
}

#[test]
fn similarity_without_the_weights_asks_for_them() {
    let dir = temp("ecapa-missing");
    let (e, buf) = crate::testutil::engine(Config { models_dir: Some(dir.clone()), ..Config::default() }, Registry::builtin().all().to_vec());
    let a = testdata("speech_a.wav").display().to_string();
    let Event::Error(f) = run(&e, &buf, 1, SimilarityParams { reference: AudioRef::Path(a.clone()), inputs: vec![AudioRef::Path(a.clone())] }) else {
        panic!()
    };
    assert_eq!(f.kind, ErrorKind::MissingModel, "{}", f.error);
    assert!(f.error.contains(MODEL_ID));
    let Event::Error(f) = run(&e, &buf, 2, SimilarityParams { reference: AudioRef::Path(a), inputs: vec![] }) else { panic!() };
    assert_eq!(f.kind, ErrorKind::BadRequest);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cosine_handles_zero_vectors() {
    assert_eq!(cosine(&[0.0, 0.0], &[1.0, 2.0]), 0.0);
    assert!((cosine(&[1.0, 2.0], &[2.0, 4.0]) - 1.0).abs() < 1e-6);
    assert!((cosine(&[1.0, 0.0], &[-1.0, 0.0]) + 1.0).abs() < 1e-6);
}

/// Live, on the GPU (`cargo test -p effectcraft-ml --features cuda --lib cuda -- --ignored
/// --nocapture` with the runtime's CUDA `bin` on `PATH`): the same parity bar, with timings.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs the GPU and the ECAPA checkpoint"]
fn embeddings_on_cuda() {
    let Some(file) = model_file(MODEL_ID) else { return };
    let dev = Device::new_cuda(0).unwrap();
    let t = std::time::Instant::now();
    let m = Ecapa::load(&file, &dev).unwrap();
    eprintln!("load on CUDA: {:?}", t.elapsed());
    let (first, second) = halves();
    for (key, x) in [("a", clip("speech_a.wav")), ("a_first", first), ("a_second", second), ("b", clip("speech_b.wav"))] {
        let mut times = vec![];
        let mut e = vec![];
        for _ in 0..3 {
            let t = std::time::Instant::now();
            e = m.embed(&x).unwrap();
            times.push(t.elapsed());
        }
        let c = cosine(&e, &floats(&parity()["ecapa"]["clips"][key]["embedding"]));
        eprintln!("{key}: {:.2} s of audio, cosine to speechbrain {c:.6}, runs {times:?}", x.len() as f64 / 16_000.0);
        assert!(c >= 0.999, "{key}: {c}");
    }
}

// ---- `speakerEmbed`

fn embed_spans(e: &Engine, buf: &crate::testutil::Buf, id: u64, audio: AudioRef, spans: Vec<[f64; 2]>) -> Event {
    let j = e.register(id).unwrap();
    e.run(&j, Command::SpeakerEmbed(SpeakerEmbedParams { audio, spans }));
    last(buf)
}

#[test]
fn a_span_is_cut_on_the_16_khz_grid_and_widened_when_short() {
    let x: Vec<f32> = (0..32_000).map(|i| i as f32).collect();
    // As a `similarity` span: round(t · 16000).
    let s = speaker_span(&x, [0.5, 1.5]).unwrap().unwrap();
    assert_eq!((s.len(), s[0] as usize), (16_000, 8_000));
    // A 20 ms span is widened to 0.1 s around its middle, inside the file.
    let s = speaker_span(&x, [1.0, 1.02]).unwrap().unwrap();
    assert_eq!(s.len(), 1_600);
    assert!(s[0] <= 16_000.0 && s[s.len() - 1] >= 16_000.0);
    let s = speaker_span(&x, [1.999, 2.0]).unwrap().unwrap();
    assert_eq!((s.len(), s[s.len() - 1] as usize), (1_600, 31_999), "the end of the file");
    let s = speaker_span(&x, [-3.0, 0.0]).unwrap().unwrap();
    assert_eq!((s.len(), s[0] as usize), (1_600, 0), "the start of the file");
    // Past the end: the last 0.1 s; a file under 0.1 s holds no span; backwards or NaN is refused.
    assert_eq!(speaker_span(&x, [5.0, 6.0]).unwrap().unwrap().len(), 1_600);
    assert!(speaker_span(&x[..1_000], [0.0, 0.05]).unwrap().is_none());
    assert!(speaker_span(&x, [2.0, 1.0]).is_err() && speaker_span(&x, [f64::NAN, 1.0]).is_err());
}

#[test]
fn unit_vectors_have_length_one_and_zero_stays_zero() {
    let u = unit(&[3.0, 4.0]);
    assert!((u[0] - 0.6).abs() < 1e-6 && (u[1] - 0.8).abs() < 1e-6);
    assert_eq!(unit(&[0.0, 0.0]), vec![0.0, 0.0]);
}

/// A span's embedding is the `similarity` path's embedding of the same audio (cosine ≥ 0.999),
/// normalised; a short span is widened; the errors name the file.
#[test]
fn speaker_embed_matches_the_similarity_path() {
    let Some((e, buf)) = engine_with_model() else { return };
    let a = testdata("speech_a.wav").display().to_string();
    let spans = vec![[0.0, 8.0], [8.0, 16.0], [20.0, 20.05], [3.0, 12.5]];
    let Event::Done(d) = embed_spans(&e, &buf, 1, AudioRef::Path(a.clone()), spans.clone()) else { panic!("{:?}", buf.events()) };
    let r: SpeakerEmbedReply = d.decode().unwrap();
    assert_eq!(r.embeddings.len(), spans.len());
    let m = model().unwrap();
    for (span, got) in spans.iter().zip(&r.embeddings) {
        assert_eq!(got.len(), 192);
        let norm = got.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "{span:?}: norm {norm}");
        // The same audio through `Ecapa::embed(read(span))`, as `similarity` does.
        let [s, z] = *span;
        let (s, z) = if z - s < MIN_SECONDS { ((s + z) / 2.0 - 0.05, (s + z) / 2.0 + 0.05) } else { (s, z) };
        let want = m.embed(&read(&AudioRef::Span { path: a.clone(), start: Some(s), end: Some(z) }).unwrap()).unwrap();
        let c = cosine(got, &want);
        assert!(c >= 0.999, "{span:?}: cosine {c}");
    }
    assert!(buf.events().iter().any(|ev| matches!(ev, Event::Progress(p) if p.id == 1 && p.message == "Telling voices apart")));
    // The same call again gives the same numbers (deterministic).
    let Event::Done(d) = embed_spans(&e, &buf, 2, AudioRef::Path(a.clone()), spans.clone()) else { panic!() };
    assert_eq!(d.decode::<SpeakerEmbedReply>().unwrap(), r);
    // A span of an audio reference is counted from the reference's start.
    let from_8 = AudioRef::Span { path: a.clone(), start: Some(8.0), end: None };
    let Event::Done(d) = embed_spans(&e, &buf, 3, from_8, vec![[0.0, 8.0]]) else { panic!() };
    let shifted: SpeakerEmbedReply = d.decode().unwrap();
    assert!(cosine(&shifted.embeddings[0], &r.embeddings[1]) >= 0.999);
    // The caller's mistakes.
    for (id, audio, spans, what) in [
        (4, AudioRef::Path(a.clone()), vec![], "no spans"),
        (5, AudioRef::Path(format!("{a}.missing")), vec![[0.0, 1.0]], "missing"),
        (6, AudioRef::Path(a.clone()), vec![[2.0, 1.0]], "backwards"),
    ] {
        let Event::Error(f) = embed_spans(&e, &buf, id, audio, spans) else { panic!("{what}") };
        assert_eq!(f.kind, ErrorKind::BadRequest, "{what}: {}", f.error);
    }
    crate::testutil::assert_no_lock_violations(&e);
}

#[test]
fn speaker_embed_without_the_weights_asks_for_them() {
    let dir = temp("ecapa-speaker-missing");
    let (e, buf) = crate::testutil::engine(Config { models_dir: Some(dir.clone()), ..Config::default() }, Registry::builtin().all().to_vec());
    let a = testdata("speech_a.wav").display().to_string();
    let Event::Error(f) = embed_spans(&e, &buf, 1, AudioRef::Path(a), vec![[0.0, 2.0]]) else { panic!() };
    assert_eq!(f.kind, ErrorKind::MissingModel, "{}", f.error);
    assert!(f.error.contains(MODEL_ID));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Live (`--ignored`): two readers (`speech_a`, `speech_b`) told apart through the command, and
/// one reader's two halves recognised as one.
#[test]
#[ignore = "needs the ECAPA checkpoint"]
fn live_speaker_embed_tells_two_readers_apart() {
    let Some((e, buf)) = engine_with_model() else { return };
    let a = testdata("speech_a.wav").display().to_string();
    let b = testdata("speech_b.wav").display().to_string();
    let get = |id: u64, path: &str, spans: Vec<[f64; 2]>| {
        let Event::Done(d) = embed_spans(&e, &buf, id, AudioRef::Path(path.to_string()), spans) else { panic!("{:?}", buf.events()) };
        d.decode::<SpeakerEmbedReply>().unwrap().embeddings
    };
    let ea = get(1, &a, vec![[0.0, 8.0], [16.0, 24.0]]);
    let eb = get(2, &b, vec![[0.0, 8.0], [8.0, 16.0]]);
    let same = cosine(&ea[0], &ea[1]);
    let other = ea.iter().flat_map(|x| eb.iter().map(|y| cosine(x, y))).fold(f32::MIN, f32::max);
    eprintln!("same reader {same:.3}, across readers (highest) {other:.3}");
    assert!(other < 0.4, "across readers {other}");
    assert!(same > 0.6, "one reader {same}");
    crate::testutil::assert_no_lock_violations(&e);
}
