//! Parity with torchaudio's `MMS_FA` (`testdata/parity.json` `mms`), the CTC aligner on
//! constructed inputs, romanisation and the `align` command. The network tests need
//! `model.pt` (the models folder's `mms/model.pt`, else PyTorch's hub cache) and are
//! `#[ignore]`d (24 large transformer layers): run them on the GPU with
//! `CUDA_COMPUTE_CAP=120 cargo test -p effectcraft-ml --features cuda --lib align -- --ignored
//! --nocapture` and the runtime's CUDA `bin` on `PATH` (without `cuda` they run on the CPU).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use candle_core::Device;
use effectcraft_ml_protocol::{AlignParams, AlignReply, AlignSegment, AudioRef, Command, ErrorKind, Event};
use serde_json::Value;

use super::*;
use crate::config::Config;
use crate::engine::{Engine, Sink};
use crate::models::Registry;
use crate::testutil::{Buf, model_file, models_dir, parity, temp, testdata};

fn mms() -> &'static Value {
    &parity()["mms"]
}

fn clip(name: &str) -> Vec<f32> {
    crate::audio::load(&testdata(name), None, None).unwrap()
}

// -- constants -------------------------------------------------------------------------------

#[test]
fn labels_and_layout_match_the_bundle() {
    let labels: Vec<char> = mms()["labels"].as_array().unwrap().iter().map(|l| l.as_str().unwrap().chars().next().unwrap()).collect();
    assert_eq!(labels, LABELS.to_vec());
    let remove: Vec<usize> = mms()["removeAuxAxis"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    assert_eq!(remove, REMOVE_AUX.to_vec());
    assert_eq!(mms()["normalizeWaveform"], Value::Bool(true));
    let convs: Vec<(usize, usize)> = mms()["params"]["extractor_conv_layer_config"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c[1].as_u64().unwrap() as usize, c[2].as_u64().unwrap() as usize))
        .collect();
    assert_eq!(convs, model::CONVS.to_vec());
    assert_eq!(mms()["params"]["encoder_num_heads"].as_u64(), Some(16));
    assert_eq!(mms()["params"]["encoder_pos_conv_kernel"].as_u64(), Some(128));
    let samples = parity()["fixtures"]["speech_a.wav"]["samples"].as_u64().unwrap() as usize;
    let frames = model::frames(samples);
    assert_eq!(frames as u64, mms()["frames"].as_u64().unwrap());
    let spf = samples as f64 / frames as f64 / 16_000.0;
    assert!((spf - mms()["secondsPerFrame"].as_f64().unwrap()).abs() < 1e-9);
    // Window arithmetic: HOP·(n − 1) + FIELD samples make exactly n frames.
    for n in [1, 2, 7, 1652] {
        assert_eq!(model::frames(model::HOP * (n - 1) + model::FIELD), n);
        assert_eq!(model::frames(model::HOP * (n - 1) + model::FIELD - 1), n - 1);
    }
    assert_eq!(model::frames(0), 0);
    assert_eq!(label('-'), None);
    assert_eq!(label('a'), Some(1));
    assert_eq!(label('x'), Some(27));
    assert_eq!(label('A'), None);
}

#[test]
fn waveform_normalisation_is_a_layer_norm() {
    let x: Vec<f32> = (0..1000).map(|i| 0.3 + (i as f32 * 0.1).sin()).collect();
    let y = normalise_waveform(&x);
    let mean = y.iter().map(|&v| f64::from(v)).sum::<f64>() / y.len() as f64;
    let var = y.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / y.len() as f64;
    assert!(mean.abs() < 1e-6 && (var - 1.0).abs() < 1e-3, "{mean} {var}");
    assert!(normalise_waveform(&[]).is_empty());
    assert!(normalise_waveform(&[0.0; 10]).iter().all(|v| *v == 0.0));
}

// -- romanisation ----------------------------------------------------------------------------

#[test]
fn latin_words_normalise_as_the_reference() {
    for w in mms()["alignment"]["words"].as_array().unwrap() {
        assert_eq!(roman::normalise(w["word"].as_str().unwrap()), w["norm"].as_str().unwrap());
    }
    assert_eq!(roman::normalise("Quilter’s,"), "quilter's");
    assert_eq!(roman::normalise("Café!"), "cafe");
    assert_eq!(roman::normalise("naïve"), "naive");
    assert_eq!(roman::normalise("1990"), "");
    assert_eq!(roman::normalise("—"), "");
    assert_eq!(roman::normalise("Straße"), "strasse");
    assert_eq!(roman::normalise("Øresund"), "oresund");
    assert_eq!(roman::normalise("Łódź"), "lodz");
}

#[test]
fn other_scripts_are_romanised() {
    for (word, want) in [("Москва", "moskva"), ("Ελλάδα", "ellada"), ("こんにちは", "konnichiha"), ("東京", "dongjing"), ("हिन्दी", "hindi"), ("مرحبا", "mrhb")]
    {
        let got = roman::normalise(word);
        assert_eq!(got, want, "{word}");
        assert!(got.chars().all(|c| label(c).is_some()));
    }
}

// -- CTC -------------------------------------------------------------------------------------

/// `frames × labels` log-probabilities, `p` for the given label per frame and the rest spread.
fn peaked(per_frame: &[usize], labels: usize, p: f32) -> Vec<f32> {
    let rest = ((1.0 - p) / (labels - 1) as f32).ln();
    let mut e = vec![rest; per_frame.len() * labels];
    for (t, &l) in per_frame.iter().enumerate() {
        e[t * labels + l] = p.ln();
    }
    e
}

#[test]
fn viterbi_follows_the_emission_and_merges_tokens() {
    // Blank, a a, blank, b, blank blank, a, blank.
    let frames = [0, 1, 1, 0, 2, 0, 0, 1, 0];
    let e = peaked(&frames, 3, 0.9);
    let (path, scores) = ctc::forced_align(&e, 3, &[1, 2, 1], 0).unwrap();
    assert_eq!(path, frames.to_vec());
    assert!(scores.iter().all(|s| (s - 0.9f32.ln()).abs() < 1e-6));
    let probs: Vec<f32> = scores.iter().map(|s| s.exp()).collect();
    let spans = ctc::merge_tokens(&path, &probs, 0);
    assert_eq!(spans.iter().map(|s| (s.token, s.start, s.end)).collect::<Vec<_>>(), vec![(1, 1, 3), (2, 4, 5), (1, 7, 8)]);
    assert!((spans[0].score - 0.9).abs() < 1e-6);
}

#[test]
fn viterbi_forces_the_transcript_against_the_emission() {
    // The emission says "a" throughout but the transcript is "b": b takes at least one frame.
    let e = peaked(&[1, 1, 1, 1], 3, 0.9);
    let (path, _) = ctc::forced_align(&e, 3, &[2], 0).unwrap();
    assert!(path.contains(&2) && path.iter().all(|&l| l == 0 || l == 2), "{path:?}");
    assert_eq!(ctc::merge_tokens(&path, &[1.0; 4], 0).len(), 1);
    // Repeated letters need a blank between them.
    let e = peaked(&[1, 1, 1], 3, 0.9);
    let (path, _) = ctc::forced_align(&e, 3, &[1, 1], 0).unwrap();
    assert_eq!(path, vec![1, 0, 1]);
    let spans = ctc::merge_tokens(&path, &[1.0; 3], 0);
    assert_eq!(spans.len(), 2);
}

#[test]
fn viterbi_refuses_what_cannot_fit() {
    let e = peaked(&[1, 1], 3, 0.9);
    assert!(ctc::forced_align(&e, 3, &[1, 1], 0).is_none(), "a repeat needs 3 frames");
    assert!(ctc::forced_align(&e, 3, &[1, 2, 1], 0).is_none());
    assert!(ctc::forced_align(&e, 3, &[], 0).is_none());
    assert!(ctc::forced_align(&e, 3, &[3], 0).is_none(), "label out of range");
    assert!(ctc::forced_align(&e, 3, &[0], 0).is_none(), "the blank is not a target");
    assert!(ctc::forced_align(&[], 3, &[1], 0).is_none());
    // A frame where the transcript's letter is impossible.
    let mut e = peaked(&[1], 3, 0.9);
    e[1] = f32::NEG_INFINITY;
    assert!(ctc::forced_align(&e, 3, &[1], 0).is_none());
    assert_eq!(align_words(&peaked(&[1, 1], 3, 0.9), 3, &[vec![1, 2, 1]]), vec![None]);
}

#[test]
fn words_take_their_letters_spans() {
    // "ab", (a word with no letters), "a".
    let frames = [0, 1, 0, 2, 2, 0, 0, 1, 1, 0];
    let e = peaked(&frames, 3, 0.8);
    let got = align_words(&e, 3, &[vec![1, 2], vec![], vec![1]]);
    assert_eq!(got[0].map(|w| (w.start, w.end)), Some((1, 5)));
    assert_eq!(got[1], None);
    assert_eq!(got[2].map(|w| (w.start, w.end)), Some((7, 9)));
    assert!((got[2].unwrap().conf - 0.8).abs() < 1e-5);
}

// -- numbers for the aligner ---------------------------------------------------

#[test]
fn numbers_are_spelled_as_spoken() {
    for (token, want) in [
        ("5", "five"),
        ("20", "twenty"),
        ("42", "forty two"),
        ("100", "one hundred"),
        ("125", "one hundred twenty five"),
        ("1,200", "one thousand two hundred"),
        ("1000000", "one million"),
        ("3rd", "third"),
        ("1st,", "first"),
        ("22nd", "twenty second"),
        ("12th", "twelfth"),
        ("40th", "fortieth"),
        ("101st", "one hundred first"),
        ("1999", "nineteen ninety nine"),
        ("1901", "nineteen oh one"),
        ("In 1901", "nineteen oh one"),
        ("1900", "nineteen hundred"),
        ("2005", "two thousand five"),
        ("2024.", "twenty twenty four"),
        ("1900s.", "nineteen hundreds"),
        ("1990s", "nineteen nineties"),
        ("'80s", "eighties"),
        // An apostrophe before the "s" ("1990's" was read as unknown).
        ("1990's", "nineteen nineties"),
        ("80’s", "eighties"),
        ("3.5", "three point five"),
        ("3.14", "three point one four"),
        ("$5", "five dollars"),
        ("$1", "one dollar"),
        ("$5.50", "five dollars fifty"),
        ("£20", "twenty pounds"),
        ("20%", "twenty percent"),
        ("2.5%", "two point five percent"),
        ("7:30", "seven thirty"),
        ("7:05", "seven oh five"),
        ("7:00", "seven o'clock"),
        ("7:30pm", "seven thirty p m"),
        ("-5", "minus five"),
        ("COVID-19", "covid nineteen"),
        ("24/7", "twenty four seven"),
        ("R&D", "r and d"),
    ] {
        let token = token.rsplit(' ').next().unwrap();
        assert_eq!(numbers::verbalise(token).as_deref(), Some(want), "{token}");
    }
    for unknown in ["x86", "A4", "5½", "#7", "12:75", "1.2.3", "$5m", "hello"] {
        assert_eq!(numbers::verbalise(unknown), None, "{unknown}");
    }
    // The aligner's text: spelled out (English), never the leftover letters.
    assert_eq!(roman::aligner_text("1900s.", Some("en")), "nineteenhundreds");
    assert_eq!(roman::aligner_text("$5", None), "fivedollars");
    assert_eq!(roman::aligner_text("1900s.", Some("de")), "", "other languages: not aligned by \"s\"");
    assert_eq!(roman::aligner_text("x86", Some("en")), "");
    assert_eq!(roman::aligner_text("Hello,", Some("en")), "hello");
}

/// Scripted emissions: each spoken word's letters (2 frames, then a blank), `pause` blank frames
/// before the word; the frames each displayed token was spoken in.
fn spoken(words: &[(&str, usize)]) -> (Vec<f32>, Vec<(usize, usize)>) {
    let mut frames = vec![BLANK; 2];
    let mut spans = vec![];
    for (w, pause) in words {
        frames.extend(std::iter::repeat_n(BLANK, *pause));
        let start = frames.len();
        for c in w.chars().filter_map(label) {
            frames.extend([c, c, BLANK]);
        }
        spans.push((start, frames.len() - 1));
    }
    frames.extend([BLANK; 3]);
    (peaked(&frames, LABELS.len(), 0.9), spans)
}

fn tokens(t: &[&str]) -> Vec<String> {
    t.iter().map(|s| s.to_string()).collect()
}

#[test]
fn numbers_are_aligned_inside_their_spoken_span() {
    let (e, spans) = spoken(&[("i", 0), ("paid", 2), ("fivedollars", 2), ("for", 2), ("twentypercent", 2)]);
    let got = align_tokens(&e, LABELS.len(), &tokens(&["I", "paid", "$5", "for", "20%"]), Some("en"), 0.02);
    for (i, (g, s)) in got.iter().zip(&spans).enumerate() {
        let g = g.unwrap_or_else(|| panic!("token {i} aligned"));
        assert!(g.start >= s.0 && g.end <= s.1 + 1 && g.end > g.start, "token {i}: {g:?} vs spoken {s:?}");
    }
    // "the 1900s. He was a", a 0.66 s pause before the number: it covers its spoken span and the
    // words after it keep theirs.
    let (e, spans) = spoken(&[("the", 0), ("nineteenhundreds", 33), ("he", 2), ("was", 2), ("a", 2)]);
    let got = align_tokens(&e, LABELS.len(), &tokens(&["the", "1900s.", "He", "was", "a"]), Some("en"), 0.02);
    for (i, (g, s)) in got.iter().zip(&spans).enumerate() {
        let g = g.unwrap_or_else(|| panic!("token {i} aligned"));
        assert_eq!((g.start, g.end), (s.0, s.1), "token {i}");
    }
}

#[test]
fn unknown_and_squeezed_tokens_keep_the_transcriber_time() {
    // A token the table doesn't know: not aligned; its neighbours are (the one before may reach
    // into its sounds: the transcriber's time of the token is clamped after it by the caller).
    let (e, spans) = spoken(&[("see", 0), ("exeightysix", 2), ("now", 2)]);
    let got = align_tokens(&e, LABELS.len(), &tokens(&["see", "x86", "now"]), Some("en"), 0.02);
    assert_eq!(got[1], None);
    assert!(got[0].is_some_and(|g| g.start == spans[0].0 && g.end <= spans[1].1), "{:?}", got[0]);
    assert_eq!(got[2].map(|g| (g.start, g.end)), Some(spans[2]));
    // A word squeezed under 60 ms next to a long pause (the aligner had too few letters for it).
    let mut frames = vec![BLANK; 2];
    for c in "the".chars().filter_map(label) {
        frames.extend([c, c, BLANK]);
    }
    let the_end = frames.len() - 1;
    frames.extend(std::iter::repeat_n(BLANK, 33));
    let s_at = frames.len();
    frames.extend([label('s').unwrap(), BLANK]);
    for c in "he".chars().filter_map(label) {
        frames.extend([c, c, BLANK]);
    }
    frames.extend([BLANK; 3]);
    let e = peaked(&frames, LABELS.len(), 0.9);
    let got = align_tokens(&e, LABELS.len(), &tokens(&["the", "s", "he"]), Some("en"), 0.02);
    assert_eq!(align_words(&e, LABELS.len(), &[vec![label('s').unwrap()]]).len(), 1);
    assert_eq!(got[1], None, "1 frame after a 0.66 s pause");
    assert_eq!(got[0].map(|g| g.end), Some(the_end));
    assert!(got[2].is_some_and(|g| g.start > s_at));
    // A short word between close neighbours stays aligned.
    let (e, _) = spoken(&[("go", 0), ("a", 1), ("way", 1)]);
    assert!(align_tokens(&e, LABELS.len(), &tokens(&["go", "a", "way"]), Some("en"), 0.02).iter().all(Option::is_some));
}

/// A short first (or last) word of a stretch is not "squeezed" by the
/// stretch's padding (Auto Captions pads every segment by 0.25 s, the squeeze pause).
#[test]
fn a_short_word_next_to_the_stretch_padding_stays_aligned() {
    let a = label('a').unwrap();
    let mut frames = vec![BLANK; 15];
    frames.push(a);
    for c in "man".chars().filter_map(label) {
        frames.extend([c, c, BLANK]);
    }
    frames.extend([BLANK; 2]);
    frames.push(label('i').unwrap());
    frames.extend([BLANK; 15]);
    let e = peaked(&frames, LABELS.len(), 0.9);
    let got = align_tokens(&e, LABELS.len(), &tokens(&["a", "man", "i"]), Some("en"), 0.02);
    assert_eq!(got[0].map(|g| (g.start, g.end)), Some((15, 16)), "{got:?}");
    assert!(got[2].is_some(), "{got:?}");
}

// -- the command without the network ---------------------------------------------------------

fn last(buf: &Buf) -> Event {
    buf.events().into_iter().rev().find(|e| matches!(e, Event::Done(_) | Event::Error(_) | Event::Cancelled(_))).unwrap()
}

fn seg(start: Option<f64>, end: Option<f64>, words: &[&str]) -> AlignSegment {
    AlignSegment { start, end, words: words.iter().map(|w| w.to_string()).collect() }
}

fn params(path: &str, segments: Vec<AlignSegment>) -> AlignParams {
    AlignParams { audio: AudioRef::Path(path.into()), language: Some("en".into()), segments, timings: false }
}

fn run(e: &Engine, buf: &Buf, id: u64, p: AlignParams) -> Result<AlignReply, effectcraft_ml_protocol::Failed> {
    let j = e.register(id).unwrap();
    e.run(&j, Command::Align(p));
    match last(buf) {
        Event::Done(d) => Ok(d.decode().unwrap()),
        Event::Error(f) => Err(f),
        other => panic!("{other:?}"),
    }
}

#[test]
fn align_without_the_weights_asks_for_them() {
    let dir = temp("align-missing");
    let config = Config { models_dir: Some(dir.clone()), ..Config::default() };
    let buf = Buf::default();
    let mut e = Engine::new(config, crate::device::Device::cpu(), Registry::builtin(), Sink::new(Box::new(buf.clone())));
    // Not the copy in this machine's PyTorch hub cache.
    e.dirs.torch_hub = Some(dir.join("hub"));
    let path = testdata("speech_a.wav").display().to_string();
    // Nothing to place: no model needed.
    let r = run(&e, &buf, 1, params(&path, vec![seg(None, None, &[])])).unwrap();
    assert!(r.words.is_empty());
    assert_eq!(r.model, MODEL_ID);
    let f = run(&e, &buf, 2, params(&path, vec![seg(None, None, &["mister", "quilter"])])).unwrap_err();
    assert_eq!(f.kind, ErrorKind::MissingModel, "{}", f.error);
    assert!(f.error.contains(MODEL_ID), "{}", f.error);
    let f = run(&e, &buf, 3, params(&format!("{path}.missing"), vec![seg(None, None, &["a"])])).unwrap_err();
    assert_eq!(f.kind, ErrorKind::BadRequest, "{}", f.error);
    let _ = std::fs::remove_dir_all(&dir);
}

// -- the network -----------------------------------------------------------------------------

fn device() -> Device {
    #[cfg(feature = "cuda")]
    if let Ok(d) = Device::new_cuda(0) {
        return d;
    }
    Device::Cpu
}

fn aligner() -> Option<&'static (Aligner, f64)> {
    static A: std::sync::OnceLock<Option<(Aligner, f64)>> = std::sync::OnceLock::new();
    A.get_or_init(|| {
        let path = model_file(MODEL_ID)?;
        let t = std::time::Instant::now();
        let a = Aligner::load(&path, &device()).unwrap();
        Some((a, t.elapsed().as_secs_f64()))
    })
    .as_ref()
}

fn argmax_string(e: &[f32]) -> String {
    e.chunks(LABELS.len())
        .map(|r| {
            let (i, _) = r.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
            LABELS[i]
        })
        .collect()
}

#[test]
#[ignore = "needs model.pt; slow on the CPU (run with --features cuda)"]
fn emission_matches_torchaudio() {
    let Some((a, load)) = aligner() else { return };
    let x = clip("speech_a.wav");
    let t = std::time::Instant::now();
    let (e, frames) = a.emission(&x, None).unwrap();
    let secs = t.elapsed().as_secs_f64();
    assert_eq!(frames as u64, mms()["frames"].as_u64().unwrap());
    let want = mms()["emission"]["argmax"].as_str().unwrap();
    let got = argmax_string(&e);
    let same = want.chars().zip(got.chars()).filter(|(a, b)| a == b).count();
    let mut worst = 0f32;
    let idx = mms()["emission"]["index"].as_array().unwrap();
    for (i, row) in idx.iter().zip(mms()["emission"]["rows"].as_array().unwrap()) {
        let i = i.as_u64().unwrap() as usize;
        for (j, v) in row.as_array().unwrap().iter().enumerate() {
            worst = worst.max((e[i * LABELS.len() + j] - v.as_f64().unwrap() as f32).abs());
        }
    }
    let n = e.len() as f64;
    let mean = e.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    eprintln!(
        "MMS on {:?}: load {load:.2} s, emission of 33 s in {secs:.3} s; argmax {same}/{frames} frames equal; sampled rows max |Δ| {worst:.4}; mean {mean:.4} (torchaudio {})",
        a.net.device(),
        mms()["emission"]["stats"]["mean"]
    );
    assert!(same as f64 >= 0.99 * frames as f64, "{same}/{frames}\n{want}\n{got}");
    assert!(worst < 0.05, "{worst}");
}

#[test]
#[ignore = "needs model.pt; slow on the CPU (run with --features cuda)"]
fn windowed_emission_agrees_with_one_pass() {
    let Some((a, _)) = aligner() else { return };
    let x = clip("speech_a.wav");
    let (whole, frames) = a.emission(&x, None).unwrap();
    // 10 s windows with 4 s of context.
    let (win, f2) = a.emission_with(&x, None, (100, 500, 200)).unwrap();
    assert_eq!(frames, f2);
    let (sa, sb) = (argmax_string(&whole), argmax_string(&win));
    let same = sa.chars().zip(sb.chars()).filter(|(a, b)| a == b).count();
    eprintln!("windowed argmax {same}/{frames} frames equal to one pass");
    assert!(same as f64 >= 0.98 * frames as f64, "{same}/{frames}");
}

/// The torchaudio words (`parity.json` `mms.alignment.words`).
fn reference_words() -> Vec<(String, usize, usize, f64)> {
    mms()["alignment"]["words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| {
            let sp = w["spans"].as_array().unwrap();
            let s = sp[0][0].as_u64().unwrap() as usize;
            let e = sp[sp.len() - 1][1].as_u64().unwrap() as usize;
            (w["word"].as_str().unwrap().to_string(), s, e, w["conf"].as_f64().unwrap())
        })
        .collect()
}

#[test]
#[ignore = "needs model.pt; slow on the CPU (run with --features cuda)"]
fn forced_alignment_matches_torchaudio() {
    let Some((a, _)) = aligner() else { return };
    let x = clip("speech_a.wav");
    let (e, _) = a.emission(&x, None).unwrap();
    let refs = reference_words();
    let words: Vec<Vec<usize>> = refs.iter().map(|(w, ..)| roman::normalise(w).chars().filter_map(label).collect()).collect();
    let flat: Vec<usize> = words.iter().flatten().copied().collect();
    let (path, _) = ctc::forced_align(&e, LABELS.len(), &flat, BLANK).unwrap();
    let want_path = mms()["alignment"]["path"].as_str().unwrap();
    let got_path: String = path.iter().map(|&l| LABELS[l]).collect();
    let same = want_path.chars().zip(got_path.chars()).filter(|(a, b)| a == b).count();
    let got = align_words(&e, LABELS.len(), &words);
    let spf = mms()["secondsPerFrame"].as_f64().unwrap();
    let (mut worst, mut worst_conf, mut exact) = (0usize, 0f64, 0usize);
    for ((w, s, en, conf), g) in refs.iter().zip(&got) {
        let g = g.unwrap_or_else(|| panic!("{w} unplaced"));
        let d = g.start.abs_diff(*s).max(g.end.abs_diff(*en));
        worst = worst.max(d);
        exact += usize::from(d == 0);
        worst_conf = worst_conf.max((f64::from(g.conf) - conf).abs());
    }
    eprintln!(
        "alignment: path {same}/{} frames equal; {exact}/{} words exact, worst word bound {worst} frame(s) = {:.0} ms; worst conf |Δ| {worst_conf:.4}",
        path.len(),
        refs.len(),
        worst as f64 * spf * 1000.0
    );
    assert!(worst as f64 * spf <= 0.020 + 1e-9, "worst {worst} frames");
    assert!(worst_conf < 0.05, "{worst_conf}");
}

fn engine() -> Option<(Arc<Engine>, Buf)> {
    model_file(MODEL_ID)?;
    let mut d = crate::device::Device::cpu();
    d.candle = device();
    let buf = Buf::default();
    let config = Config { models_dir: models_dir(), ..Config::default() };
    Some((Arc::new(Engine::new(config, d, Registry::builtin(), Sink::new(Box::new(buf.clone())))), buf))
}

/// The command over two segments cut around the reference words (±0.25 s, as Auto Captions
/// sends them) and a span: times within 40 ms of torchaudio's whole-clip alignment.
#[test]
#[ignore = "needs model.pt; slow on the CPU (run with --features cuda)"]
fn align_command_places_segments() {
    let Some((e, buf)) = engine() else { return };
    let refs = reference_words();
    let spf = mms()["secondsPerFrame"].as_f64().unwrap();
    let path = testdata("speech_a.wav").display().to_string();
    let (first, second) = refs.split_at(40);
    let bounds = |ws: &[(String, usize, usize, f64)]| (ws[0].1 as f64 * spf - 0.25, ws[ws.len() - 1].2 as f64 * spf + 0.25);
    let (a0, a1) = bounds(first);
    let (b0, b1) = bounds(second);
    let names = |ws: &[(String, usize, usize, f64)]| ws.iter().map(|w| w.0.clone()).collect::<Vec<_>>();
    let mut p = params(
        &path,
        vec![AlignSegment { start: Some(a0), end: Some(a1), words: names(first) }, AlignSegment { start: Some(b0), end: Some(b1), words: names(second) }],
    );
    // A token with no letters even spelled out: now numbers are
    // spelled out for the aligner, so "1990" (the old token here) is placed now.
    p.segments[1].words.insert(3, "—".into());
    let before = e.device.vram();
    let t = std::time::Instant::now();
    let r = run(&e, &buf, 1, p.clone()).unwrap();
    let cold = t.elapsed().as_secs_f64();
    if let (Some(b), Some(v)) = (before, e.device.vram()) {
        eprintln!(
            "VRAM: {:.2} GB more than before loading the aligner ({:.2} GB in use of {:.2} GB)",
            (b.free as f64 - v.free as f64) / 1e9,
            (v.total - v.free) as f64 / 1e9,
            v.total as f64 / 1e9
        );
    }
    let t = std::time::Instant::now();
    let r2 = run(&e, &buf, 2, p).unwrap();
    let warm = t.elapsed().as_secs_f64();
    assert_eq!(r, r2);
    assert_eq!(r.words.len(), refs.len() + 1);
    assert_eq!(r.words[40 + 3], None, "no letters");
    let mut placed = r.words.clone();
    placed.remove(43);
    let mut worst = 0f64;
    for ((w, s, en, _), g) in refs.iter().zip(&placed) {
        let g = g.unwrap_or_else(|| panic!("{w} unplaced"));
        worst = worst.max((g.start - *s as f64 * spf).abs()).max((g.end - *en as f64 * spf).abs());
    }
    eprintln!(
        "align command: cold {cold:.2} s (incl. loading), warm {warm:.3} s; worst word bound {:.0} ms off torchaudio's whole-clip alignment",
        worst * 1000.0
    );
    assert!(worst <= 0.040, "{worst}");
    // A span of the file: times stay in file seconds.
    let span = AlignParams {
        audio: AudioRef::Span { path: path.clone(), start: Some(a0), end: Some(a1) },
        language: None,
        timings: false,
        segments: vec![AlignSegment { start: None, end: None, words: names(first) }],
    };
    let r3 = run(&e, &buf, 3, span).unwrap();
    let w0 = r3.words[0].unwrap();
    assert!((w0.start - first[0].1 as f64 * spf).abs() <= 0.040, "{w0:?}");
    // Too short, and more letters than frames: unplaced, not an error.
    let short = params(&path, vec![seg(Some(1.0), Some(1.05), &["mister"]), seg(Some(1.0), Some(1.2), &["supercalifragilisticexpialidocious"])]);
    let r4 = run(&e, &buf, 4, short).unwrap();
    assert_eq!(r4.words, vec![None, None]);
}

// -- regions, batched windows, checkpoints, half precision ---------------------

#[test]
fn regions_merge_close_segments() {
    let s = 16_000;
    let segs = [Some((0, s)), Some((s + s / 2, 2 * s)), None, Some((4 * s, 5 * s)), Some((5 * s - 100, 6 * s)), Some((9 * s, 9 * s + 10))];
    let r = regions(&segs, s);
    assert_eq!(
        r,
        vec![
            Region { start: 0, end: 2 * s, segments: vec![0, 1] },
            Region { start: 4 * s, end: 6 * s, segments: vec![3, 4] },
            Region { start: 9 * s, end: 9 * s + 10, segments: vec![5] },
        ]
    );
    // Overlapping (padded) segments join; nothing to align: no region.
    assert_eq!(regions(&[Some((0, 100)), Some((50, 80))], 0), vec![Region { start: 0, end: 100, segments: vec![0, 1] }]);
    assert!(regions(&[None, None], s).is_empty());
}

#[test]
fn windows_cover_the_frames_and_batch_by_length() {
    // 150 frames in windows of 30 with 10 either side: 40, 50, 50, 50, 40 frames.
    let samples = model::HOP * 149 + model::FIELD;
    let w = windows_of(0, samples, (40, 30, 10));
    assert_eq!(w.iter().map(|w| (w.a, w.b)).collect::<Vec<_>>(), vec![(0, 30), (30, 60), (60, 90), (90, 120), (120, 150)]);
    assert_eq!(w.iter().map(|w| model::frames(w.s1 - w.s0)).collect::<Vec<_>>(), vec![40, 50, 50, 50, 40]);
    assert!(w.iter().all(|w| w.skip + (w.b - w.a) <= model::frames(w.s1 - w.s0)));
    assert_eq!(batches(&w, 8), vec![0..5]);
    assert_eq!(batches(&w, 2), vec![0..2, 2..4, 4..5]);
    // A short region doesn't share a pass with long windows.
    let mut v = w.clone();
    v.extend(windows_of(1, model::HOP * 9 + model::FIELD, (40, 30, 10)));
    assert_eq!(batches(&v, 8), vec![0..5, 5..6]);
    // Full windows: at most four by the attention budget.
    let full = model::HOP * (WINDOW_CORE * 10 - 1) + model::FIELD;
    let w = windows_of(0, full, (MAX_PASS_FRAMES, WINDOW_CORE, WINDOW_CONTEXT));
    assert!(batches(&w, MAX_BATCH).iter().all(|r| r.len() <= 4), "{:?}", batches(&w, MAX_BATCH));
}

/// A deterministic stand-in for random numbers.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// A tiny MMS-shaped network with seeded weights (8 channels, width 32, two layers): the real
/// layout and code, small enough for the CPU.
fn tiny_aligner() -> Aligner {
    use std::collections::HashMap;
    let mut rng = Lcg(0x0770);
    let mut map: HashMap<String, candle_core::Tensor> = HashMap::new();
    let mut put = |name: String, shape: &[usize], centre: f32, scale: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| centre + scale * rng.next()).collect();
        map.insert(name, candle_core::Tensor::from_vec(v, shape, &Device::Cpu).unwrap());
    };
    let (c, dim, ff, k, per_group) = (8, 32, 16, 8, 2);
    let mut inp = 1;
    for (i, (kernel, _)) in model::CONVS.iter().enumerate() {
        let p = format!("feature_extractor.conv_layers.{i}");
        put(format!("{p}.conv.weight"), &[c, inp, *kernel], 0.0, 1.0 / ((inp * kernel) as f32).sqrt());
        put(format!("{p}.conv.bias"), &[c], 0.0, 0.1);
        put(format!("{p}.layer_norm.weight"), &[c], 1.0, 0.1);
        put(format!("{p}.layer_norm.bias"), &[c], 0.0, 0.1);
        inp = c;
    }
    put("encoder.feature_projection.layer_norm.weight".into(), &[c], 1.0, 0.1);
    put("encoder.feature_projection.layer_norm.bias".into(), &[c], 0.0, 0.1);
    put("encoder.feature_projection.projection.weight".into(), &[dim, c], 0.0, 0.3);
    put("encoder.feature_projection.projection.bias".into(), &[dim], 0.0, 0.1);
    put("encoder.transformer.pos_conv_embed.conv.weight_v".into(), &[dim, per_group, k], 0.0, 0.3);
    put("encoder.transformer.pos_conv_embed.conv.weight_g".into(), &[1, 1, k], 1.0, 0.2);
    put("encoder.transformer.pos_conv_embed.conv.bias".into(), &[dim], 0.0, 0.1);
    for l in 0..2 {
        let p = format!("encoder.transformer.layers.{l}");
        put(format!("{p}.layer_norm.weight"), &[dim], 1.0, 0.1);
        put(format!("{p}.layer_norm.bias"), &[dim], 0.0, 0.1);
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            put(format!("{p}.attention.{proj}.weight"), &[dim, dim], 0.0, 0.3);
            put(format!("{p}.attention.{proj}.bias"), &[dim], 0.0, 0.1);
        }
        put(format!("{p}.final_layer_norm.weight"), &[dim], 1.0, 0.1);
        put(format!("{p}.final_layer_norm.bias"), &[dim], 0.0, 0.1);
        put(format!("{p}.feed_forward.intermediate_dense.weight"), &[ff, dim], 0.0, 0.3);
        put(format!("{p}.feed_forward.intermediate_dense.bias"), &[ff], 0.0, 0.1);
        put(format!("{p}.feed_forward.output_dense.weight"), &[dim, ff], 0.0, 0.3);
        put(format!("{p}.feed_forward.output_dense.bias"), &[dim], 0.0, 0.1);
    }
    put("encoder.transformer.layer_norm.weight".into(), &[dim], 1.0, 0.1);
    put("encoder.transformer.layer_norm.bias".into(), &[dim], 0.0, 0.1);
    put("aux.weight".into(), &[LABELS.len() + REMOVE_AUX.len(), dim], 0.0, 0.5);
    put("aux.bias".into(), &[LABELS.len() + REMOVE_AUX.len()], 0.0, 0.1);
    Aligner::from_weights(&model::Weights::from_map(map, &Device::Cpu)).unwrap()
}

fn speechlike(n: usize) -> Vec<f32> {
    (0..n).map(|i| 0.3 * (i as f32 * 0.021).sin() * (1.0 + (i as f32 * 0.0007).sin()) + 0.05 * (i as f32 * 0.9).sin()).collect()
}

/// Windows run several at a time (different lengths: padded and masked) give the
/// frames of one window at a time, over two regions.
#[test]
fn batched_emission_equals_single() {
    let a = tiny_aligner();
    let x = speechlike(16_000 * 6);
    let regions = [(1_000, 1_000 + model::HOP * 149 + model::FIELD), (70_000, 70_000 + model::HOP * 59 + model::FIELD)];
    let windows = (40, 30, 10);
    let mut passes = Vec::new();
    let single = a.emissions(&x, &regions, None, windows, 1, &mut |f| passes.push(f)).unwrap();
    assert_eq!(passes.len(), 7, "one pass per window");
    let mut passes = Vec::new();
    let batched = a.emissions(&x, &regions, None, windows, 8, &mut |f| passes.push(f)).unwrap();
    assert_eq!(passes, vec![1.0], "every window in one pass");
    assert_eq!(single.iter().map(|e| e.1).collect::<Vec<_>>(), vec![150, 60]);
    for ((s, fs), (b, fb)) in single.iter().zip(&batched) {
        assert_eq!(fs, fb);
        let diff = s.iter().zip(b).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
        assert!(diff <= 1e-5, "{diff}");
    }
    // And a region's one-window-at-a-time emission is `emission_with`'s.
    let (one, frames) = a.emission_with(x.get(regions[0].0..regions[0].1).unwrap(), None, windows).unwrap();
    assert_eq!(frames, 150);
    let diff = one.iter().zip(&single[0].0).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
    assert!(diff <= 1e-6, "{diff}");
}

fn long_job(e: &Engine) -> Arc<crate::engine::Job> {
    let cmd = match effectcraft_ml_protocol::Message::parse(r#"{"id":1,"cmd":"recognise","audio":"a.wav"}"#) {
        Ok(effectcraft_ml_protocol::Message::Request(r)) => r.command,
        other => panic!("{other:?}"),
    };
    let job = e.register(1).unwrap();
    assert!(e.sched.push(job.clone(), cmd, None, std::time::Instant::now()).is_ok());
    assert!(matches!(e.sched.next(std::time::Duration::ZERO), crate::sched::Next::Job(j, _) if j.id == 1));
    job
}

/// A viewer frame queued while the aligner runs is served at the checkpoint before
/// the next pass (between regions), and no model lock is held there.
#[test]
fn align_yields_between_regions() {
    use effectcraft_ml_protocol::{Class, Message, Sched};
    let a = tiny_aligner();
    let (e, buf) = crate::testutil::engine(Config::default(), vec![]);
    let outer = long_job(&e);
    let viewer = Some(Sched { class: Class::Viewer, rank: 0, editor_cap: None });
    let frame = match Message::parse(r#"{"id":2,"cmd":"upscale","input":"f.bin","width":4,"height":4,"out":"o.bin"}"#) {
        Ok(Message::Request(r)) => r.command,
        other => panic!("{other:?}"),
    };
    let finals = |buf: &Buf| buf.events().iter().filter(|x| x.id() == Some(2) && x.is_final()).count();
    let x = speechlike(16_000 * 5);
    // Four regions of one pass each.
    let regions = [(0, 16_000), (20_000, 36_000), (40_000, 56_000), (60_000, 76_000)];
    let (mut passes, mut frame_done_at) = (0, None);
    let mut frame = Some(frame);
    let mut done = |_: f64| {
        passes += 1;
        if let Some(cmd) = frame.take() {
            assert!(e.sched.push(e.register(2).unwrap(), cmd, viewer, std::time::Instant::now()).is_ok());
            assert_eq!(finals(&buf), 0);
        } else if frame_done_at.is_none() && finals(&buf) == 1 {
            frame_done_at = Some(passes);
        }
    };
    a.emissions(&x, &regions, Some(outer.as_ref()), (MAX_PASS_FRAMES, WINDOW_CORE, WINDOW_CONTEXT), 1, &mut done).unwrap();
    assert_eq!(passes, 4);
    assert_eq!(frame_done_at, Some(2), "the frame ran before the second pass");
    assert_eq!(e.lock_violations(), 0);
    assert_eq!(e.sched.running_job().map(|(id, _)| id), Some(1), "the aligner runs again");
}

/// The command's regions place every word within 20 ms of aligning each segment on
/// its own (one emission per segment, as in earlier versions).
#[test]
#[ignore = "needs model.pt; slow on the CPU (run with --features cuda)"]
fn regions_give_the_same_words_as_segments() {
    let Some((e, buf)) = engine() else { return };
    let Some((a, _)) = aligner() else { return };
    let refs = reference_words();
    let spf = mms()["secondsPerFrame"].as_f64().unwrap();
    let path = testdata("speech_a.wav").display().to_string();
    let names = |ws: &[(String, usize, usize, f64)]| ws.iter().map(|w| w.0.clone()).collect::<Vec<_>>();
    let bounds = |ws: &[(String, usize, usize, f64)]| (ws[0].1 as f64 * spf - 0.25, ws[ws.len() - 1].2 as f64 * spf + 0.25);
    let (first, second) = refs.split_at(40);
    let ((a0, a1), (b0, b1)) = (bounds(first), bounds(second));
    let p = params(
        &path,
        vec![AlignSegment { start: Some(a0), end: Some(a1), words: names(first) }, AlignSegment { start: Some(b0), end: Some(b1), words: names(second) }],
    );
    let r = run(&e, &buf, 1, p.clone()).unwrap();
    let x = clip("speech_a.wav");
    let mut want = Vec::new();
    for s in &p.segments {
        let (i0, i1) = ((s.start.unwrap() * 16_000.0).round() as usize, ((s.end.unwrap() * 16_000.0).round() as usize).min(x.len()));
        let piece = &x[i0..i1];
        let (em, frames) = a.emission(piece, None).unwrap();
        let ratio = piece.len() as f64 / frames as f64 / 16_000.0;
        let t0 = i0 as f64 / 16_000.0;
        want.extend(
            align_tokens(&em, LABELS.len(), &s.words, Some("en"), ratio)
                .into_iter()
                .map(|w| w.map(|w| (t0 + w.start as f64 * ratio, t0 + w.end as f64 * ratio))),
        );
    }
    assert_eq!(r.words.len(), want.len());
    let mut worst = 0f64;
    for (got, want) in r.words.iter().zip(&want) {
        if let (Some(g), Some((ws, we))) = (got, want) {
            worst = worst.max((g.start - ws).abs()).max((g.end - we).abs());
        }
    }
    let placed = (r.words.iter().filter(|w| w.is_some()).count(), want.iter().filter(|w| w.is_some()).count());
    eprintln!("regions vs segments: worst word bound {:.0} ms; placed {} vs {}", worst * 1000.0, placed.0, placed.1);
    // One frame: a region is normalised as a whole, which can move a bound
    // by one frame, and a frame of a region is a little over 20 ms (`per` / 16 kHz; 20.09 ms here).
    assert!(worst <= spf * 1.05, "{worst}");
    assert!(placed.0 + 1 >= placed.1, "{placed:?}");
}

/// The aligner at f16 and bf16 on CUDA against f32 on the fixture: word bounds within
/// 20 ms. The first that passes may become [`CUDA_DTYPE`]; the adopted one must pass.
#[test]
#[ignore = "needs model.pt and CUDA (--features cuda)"]
fn half_precision_matches_f32() {
    let Some(path) = model_file(MODEL_ID) else { return };
    let dev = device();
    if !dev.is_cuda() {
        eprintln!("half precision is tried on CUDA only");
        return;
    }
    let x = clip("speech_a.wav");
    let words: Vec<String> = reference_words().into_iter().map(|w| w.0).collect();
    let times = |dtype: DType| {
        let a = Aligner::load_as(&path, &dev, dtype).unwrap();
        let t = std::time::Instant::now();
        let (em, frames) = a.emission(&x, None).unwrap();
        let secs = t.elapsed().as_secs_f64();
        let ratio = x.len() as f64 / frames as f64 / 16_000.0;
        let w: Vec<Option<(f64, f64)>> =
            align_tokens(&em, LABELS.len(), &words, Some("en"), ratio).into_iter().map(|w| w.map(|w| (w.start as f64 * ratio, w.end as f64 * ratio))).collect();
        (w, secs)
    };
    let (reference, f32_secs) = times(DType::F32);
    for dtype in [DType::F16, DType::BF16] {
        let (got, secs) = times(dtype);
        let mut worst = 0f64;
        let mut lost = 0;
        for (g, r) in got.iter().zip(&reference) {
            match (g, r) {
                (Some(g), Some(r)) => worst = worst.max((g.0 - r.0).abs()).max((g.1 - r.1).abs()),
                (None, Some(_)) => lost += 1,
                _ => {}
            }
        }
        let pass = worst <= 0.020 && lost == 0;
        eprintln!(
            "{dtype:?}: worst word bound {:.0} ms off f32, {lost} words lost; emission {secs:.3} s vs f32 {f32_secs:.3} s; {}",
            worst * 1000.0,
            if pass { "passes" } else { "fails" }
        );
        if dtype == CUDA_DTYPE {
            assert!(pass, "the adopted {dtype:?} must stay within 20 ms of f32");
        }
    }
}
