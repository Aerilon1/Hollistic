//! Parity with faster-whisper (`testdata/parity.json`, `make_parity.py`) and the `recognise` /
//! `transcribe` commands. The front-end and algorithm tests always run; the tokenizer tests need
//! `whisper/large-v3-turbo/tokenizer.json` and the network tests the weights (found through
//! `EFFECTCRAFT_MODELS_DIR` or the machine's `runtime.json`; they skip without). The network
//! tests are `#[ignore]`d (turbo on the CPU takes minutes): run them on the GPU with
//! `CUDA_COMPUTE_CAP=120 cargo test -p effectcraft-ml --features cuda --lib whisper -- --ignored
//! --nocapture` and the runtime's CUDA `bin` on `PATH` (without `cuda` they run on the CPU).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::{Arc, OnceLock};

use candle_core::Device;
use effectcraft_ml_protocol::{AudioRef, Command, ErrorKind, Event, RecogniseParams, RecogniseReply, TranscribeReply};
use serde_json::Value;

use super::align::Word;
use super::align::{SubSegment, WordTiming, add_word_timestamps, dtw, median_filter, merge_punctuations};
use super::transcribe::{Settings, doubtful, is_segment_anomaly, prompt_text, skipped_speech, split_by_timestamps};
use super::vad::{ChunkMap, VadOptions, speech_regions};
use super::*;
use crate::config::Config;
use crate::engine::{Engine, Sink};
use crate::models::Registry;
use crate::testutil::{Buf, floats, model_file, models_dir, parity, temp, testdata};

const TURBO: &str = "whisper-large-v3-turbo";

fn clip(name: &str) -> Vec<f32> {
    crate::audio::load(&testdata(name), None, None).unwrap()
}

fn whisper() -> &'static Value {
    &parity()["whisper"]
}

/// Largest absolute difference between the parity's subsampled frames (`rows[k]` = frame
/// `index[k]`, `n_mels` values) and ours (`n_mels × frames`).
fn max_frame_error(want: &Value, got: &[Vec<f32>]) -> f32 {
    let mut worst = 0f32;
    for (i, row) in want["index"].as_array().unwrap().iter().zip(want["rows"].as_array().unwrap()) {
        let f = i.as_u64().unwrap() as usize;
        for (m, v) in floats(row).iter().enumerate() {
            worst = worst.max((v - got[m][f]).abs());
        }
    }
    worst
}

fn stats(got: &[Vec<f32>]) -> (f64, f64, f32, f32) {
    let all: Vec<f32> = got.iter().flatten().copied().collect();
    let mean = all.iter().map(|v| f64::from(*v)).sum::<f64>() / all.len() as f64;
    let var = all.iter().map(|v| (f64::from(*v) - mean).powi(2)).sum::<f64>() / all.len() as f64;
    (mean, var.sqrt(), all.iter().copied().fold(f32::INFINITY, f32::min), all.iter().copied().fold(f32::NEG_INFINITY, f32::max))
}

#[test]
fn the_log_mel_matches_faster_whisper() {
    let mel = mel::Mel::new(128, &Device::Cpu).unwrap();
    let a = clip("speech_a.wav");
    // The first 30 s window on its own.
    let w0 = mel.log_mel(&a[..mel::WINDOW_SAMPLES]).unwrap().to_vec2::<f32>().unwrap();
    assert_eq!((w0.len(), w0[0].len()), (128, 3000));
    let want = &whisper()["mel"]["window0"];
    let err = max_frame_error(want, &w0);
    let (mean, std, min, max) = stats(&w0);
    eprintln!("window0: max error {err}, mean {mean} std {std} min {min} max {max}");
    assert!(err < 1e-4, "window0 max error {err}");
    let s = &want["stats"];
    assert!((mean - s["mean"].as_f64().unwrap()).abs() < 1e-4 && (std - s["std"].as_f64().unwrap()).abs() < 1e-4);
    assert!((f64::from(max) - s["max"].as_f64().unwrap()).abs() < 1e-4 && (f64::from(min) - s["min"].as_f64().unwrap()).abs() < 1e-4);
    // The whole clip + 160 zero samples, as faster-whisper's transcribe computes it.
    let mut padded = a.clone();
    padded.extend(std::iter::repeat_n(0.0, 160));
    let full = mel.log_mel(&padded).unwrap().to_vec2::<f32>().unwrap();
    let want = &whisper()["mel"]["fullClip"];
    assert_eq!(full[0].len() as u64, want["frames"].as_u64().unwrap());
    let err = max_frame_error(want, &full);
    eprintln!("full clip: max error {err}");
    assert!(err < 1e-4, "full clip max error {err}");
    // 80 bins for the older models; an empty input has no frames.
    let m80 = mel::Mel::new(80, &Device::Cpu).unwrap();
    assert_eq!(m80.log_mel(&a[..16_000]).unwrap().dims(), &[80, 100]);
    assert_eq!(m80.log_mel(&[]).unwrap().dims(), &[80, 0]);
}

#[test]
fn slaney_filters_have_unit_area_shape() {
    let f = mel::filters(128);
    assert_eq!(f.len(), 128 * 201);
    // Every filter is non-negative and non-empty; low filters are narrow and tall.
    for m in 0..128 {
        let row = &f[m * 201..(m + 1) * 201];
        assert!(row.iter().all(|v| *v >= 0.0) && row.iter().any(|v| *v > 0.0), "filter {m}");
    }
}

fn tokenizer() -> Option<&'static tokenizer::Tokenizer> {
    static T: OnceLock<Option<tokenizer::Tokenizer>> = OnceLock::new();
    T.get_or_init(|| model_file(&format!("{TURBO}-tokenizer")).map(|p| tokenizer::Tokenizer::load(&p).unwrap())).as_ref()
}

#[test]
fn the_tokenizer_matches_the_reference() {
    let Some(tok) = tokenizer() else { return };
    let t = &whisper()["tokens"];
    let id = |k: &str| t[k].as_u64().unwrap() as u32;
    assert_eq!(tok.sot, id("sot"));
    assert_eq!(tok.eot, id("eot"));
    assert_eq!(tok.transcribe, id("transcribe"));
    assert_eq!(tok.no_timestamps, id("noTimestamps"));
    assert_eq!(tok.timestamp_begin, id("timestampBegin"));
    assert_eq!(tok.sot_prev, id("sotPrev"));
    assert_eq!(tok.language("en"), Some(id("en")));
    assert_eq!(tok.languages.len(), 100, "large-v3 vocabularies have yue");
    let seq: Vec<u32> = t["sotSequence"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    assert_eq!(tok.sot_sequence(id("en")), seq);
    // The final text encoded with a leading space.
    let text = whisper()["text"].as_str().unwrap();
    let ids: Vec<u32> = t["textIds"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    assert_eq!(tok.encode(&format!(" {text}")), ids);
    assert_eq!(tok.decode(&ids).trim(), text);
    // The suppress list is the model's `suppress_tokens` (the non-speech tokens and the six
    // special tokens).
    let want: Vec<u32> = whisper()["suppressTokens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    assert_eq!(tok.suppressed(false), want);
    assert_eq!(tok.non_speech_tokens().len(), want.len() - 6);
    assert_eq!(tok.suppressed(true), vec![tok.sot, tok.translate, tok.transcribe, tok.sot_lm, tok.sot_prev, tok.no_speech]);
    // Words: spaces start words, punctuation stands alone, the end of text is its own entry.
    let ids = tok.encode(" Mr. Quilter's manner, sir.");
    let mut with_eot = ids.clone();
    with_eot.push(tok.eot);
    let words: Vec<String> = tok.split_to_word_tokens(&with_eot, "en").into_iter().map(|(w, _)| w).collect();
    assert_eq!(words, vec![" Mr", ".", " Quilter's", " manner", ",", " sir", ".", ""]);
    // No spaces in Japanese: one entry per whole character.
    let ja = tok.encode("こんにちは");
    let parts = tok.split_to_word_tokens(&ja, "ja");
    assert_eq!(parts.iter().map(|(w, _)| w.as_str()).collect::<String>(), "こんにちは");
    assert!(parts.iter().all(|(w, _)| !w.contains('\u{fffd}')));
}

#[test]
fn prompts_carry_hotwords_and_the_style_hint_every_window() {
    let s = Settings { hotwords: vec!["Quilter".into(), " ".into(), "Ithaca".into()], ..Settings::default() };
    assert_eq!(prompt_text(&s, "en"), format!("Quilter Ithaca {}", transcribe::HINT_EN));
    assert_eq!(prompt_text(&s, "de"), "Quilter Ithaca");
    let v = Settings { verbatim: true, ..Settings::default() };
    assert_eq!(prompt_text(&v, "fr"), transcribe::HINT_VERBATIM);
    let none = Settings { hint: Some(String::new()), ..Settings::default() };
    assert_eq!(prompt_text(&none, "en"), "");
    let Some(tok) = tokenizer() else { return };
    let en = tok.language("en").unwrap();
    let (p, sot) = decode::prompt(tok, en, "Quilter", false, 448);
    assert_eq!(p[0], tok.sot_prev);
    assert_eq!(&p[sot..], &tok.sot_sequence(en)[..]);
    assert_eq!(tok.decode(&p[1..sot]), " Quilter");
    let (p, sot) = decode::prompt(tok, en, "", true, 448);
    assert_eq!((sot, p.len()), (0, 4));
}

/// A long vocabulary drops its earliest terms, never the style hint at the
/// end of the prompt.
#[test]
fn a_long_vocabulary_keeps_the_style_hint() {
    let mut ids: Vec<u32> = (0..300).collect();
    decode::keep_tail(&mut ids, 223);
    assert_eq!(ids.len(), 223);
    assert_eq!((ids[0], ids[222]), (77, 299));
    let mut short = vec![1, 2, 3];
    decode::keep_tail(&mut short, 223);
    assert_eq!(short, vec![1, 2, 3]);
    let Some(tok) = tokenizer() else { return };
    // 300 hotwords (well over the 223 tokens the prompt may hold), then the English hint.
    let s = Settings { hotwords: (0..300).map(|i| format!("Term{i}")).collect(), ..Settings::default() };
    let text = prompt_text(&s, "en");
    let en = tok.language("en").unwrap();
    let (p, sot) = decode::prompt(tok, en, &text, false, 448);
    assert_eq!(sot, 448 / 2);
    let hint = tok.encode(&format!(" {}", transcribe::HINT_EN));
    assert!(p[..sot].ends_with(&hint), "{}", tok.decode(&p[1..sot]));
    assert!(!tok.decode(&p[1..sot]).contains("Term0 "), "the earliest terms go");
}

#[test]
fn model_names_resolve() {
    assert_eq!(variant(None).unwrap().name, DEFAULT);
    assert_eq!(variant(Some("")).unwrap().name, DEFAULT);
    assert_eq!(variant(Some("whisper-small")).unwrap().model_id, "whisper-small");
    assert_eq!(variant(Some("tiny")).unwrap().tokenizer_id, "whisper-tiny-tokenizer");
    let Err(JobError::Failed(k, m)) = variant(Some("huge")) else { panic!() };
    assert!(k == ErrorKind::BadRequest && m.contains("large-v3-turbo"), "{m}");
    // Every variant has both registry entries; the turbo heads are parity.json's.
    let r = Registry::builtin();
    for v in VARIANTS {
        assert!(r.get(v.model_id).is_some() && r.get(v.tokenizer_id).is_some(), "{}", v.name);
    }
    let heads: Vec<(usize, usize)> =
        whisper()["alignmentHeads"].as_array().unwrap().iter().map(|h| (h[0].as_u64().unwrap() as usize, h[1].as_u64().unwrap() as usize)).collect();
    assert_eq!(VARIANTS[0].alignment_heads, &heads[..]);
}

#[test]
fn compression_flags_repetition_loops() {
    let normal = "Mr. Quilter is the apostle of the middle classes, and we are glad to welcome his gospel.";
    assert!(decode::compression_ratio(normal) < 2.0);
    let looped = "I'm sorry. ".repeat(30);
    assert!(decode::compression_ratio(&looped) > decode::COMPRESSION_THRESHOLD);
    assert_eq!(decode::compression_ratio(""), 0.0);
}

#[test]
fn segments_split_at_timestamp_pairs() {
    let tb = 100;
    // <0.00> a b <1.00><1.00> c <2.00> (single timestamp ending): two segments, seek past the window.
    let t = [tb, 1, 2, tb + 50, tb + 50, 3, tb + 100];
    let (subs, seek, single) = split_by_timestamps(tb, &t, 10.0, 3000, 30.0, 1000);
    assert!(single);
    assert_eq!(subs.len(), 2);
    assert_eq!((subs[0].start, subs[0].end), (10.0, 11.0));
    assert_eq!((subs[1].start, subs[1].end), (11.0, 12.0));
    assert_eq!(seek, 4000);
    // An unfinished last segment is dropped; the next window starts at the last pair.
    let t = [tb, 1, tb + 50, tb + 50, 3];
    let (subs, seek, single) = split_by_timestamps(tb, &t, 0.0, 3000, 30.0, 0);
    assert!(!single);
    assert_eq!(subs.len(), 1);
    assert_eq!(seek, 100);
    // No pair: one segment to the last timestamp.
    let t = [tb, 1, 2, tb + 40];
    let (subs, seek, _) = split_by_timestamps(tb, &t, 5.0, 2000, 20.0, 500);
    assert_eq!((subs.len(), subs[0].start, subs[0].end, seek), (1, 5.0, 5.8, 2500));
}

#[test]
fn dtw_and_the_median_filter_follow_the_reference() {
    // A diagonal of low cost is followed exactly.
    let n = 4;
    let m = 6;
    let mut cost = vec![1.0f32; n * m];
    for (i, j) in [(0, 0), (1, 1), (1, 2), (2, 3), (3, 4), (3, 5)] {
        cost[i * m + j] = -1.0;
    }
    let path = dtw(&cost, n, m);
    assert_eq!(path.first(), Some(&(0, 0)));
    assert_eq!(path.last(), Some(&(3, 5)));
    assert_eq!(path, vec![(0, 0), (1, 1), (1, 2), (2, 3), (3, 4), (3, 5)]);
    // Median of 3 over the reflected signal [9, 1, 9, 2, 3, 2] (torch reflect padding).
    assert_eq!(median_filter(&[1.0, 9.0, 2.0, 3.0], 3), vec![9.0, 2.0, 3.0, 2.0]);
    assert_eq!(median_filter(&[5.0, 1.0], 7), vec![5.0, 1.0]);
}

fn wt(word: &str, start: f64, end: f64) -> WordTiming {
    WordTiming { word: word.into(), tokens: vec![1], start, end, probability: 0.9 }
}

#[test]
fn punctuation_joins_its_neighbours() {
    let mut a = vec![wt(" \"", 0.0, 0.1), wt(" Hello", 0.1, 0.5), wt(",", 0.5, 0.6), wt(" world", 0.6, 1.0), wt(".", 1.0, 1.1)];
    merge_punctuations(&mut a);
    let words: Vec<&str> = a.iter().map(|w| w.word.as_str()).collect();
    assert_eq!(words, vec!["", " \" Hello,", "", " world.", ""]);
    assert_eq!(a[1].tokens.len(), 3);
}

/// The words as `split_to_word_tokens` gives them (punctuation starts a word) come out
/// of the clean-ups whole, so captions joined with spaces read "note-passing", not "note -passing".
#[test]
fn unspaced_word_pieces_join_their_word() {
    let table: &[(&[&str], &str)] = &[
        (&[" a", " note", "-passing", " system"], "a note-passing system"),
        (&[" inter", "-office", " mail"], "inter-office mail"),
        (&[" the", " H", "-2000"], "the H-2000"),
        (&[" Shangri", "-La", " Dialogue"], "Shangri-La Dialogue"),
        (&[" at", " 10", ".38", "."], "at 10.38."),
        (&[" 2", ".59", " p", ".m", "."], "2.59 p.m."),
        (&[" at", " 10", ":30", " sharp"], "at 10:30 sharp"),
        (&[" costs", " $", "5", ".99", "!"], "costs $5.99!"),
        (&[" don", "'t", " stop", ","], "don't stop,"),
        (&[" the", " team", "'s", " goal"], "the team's goal"),
        (&[" \"Hello", ",", " world", ".\""], "\"Hello, world.\""),
        (&["Start", " here"], "Start here"),
    ];
    for (pieces, want) in table {
        let mut a: Vec<WordTiming> = pieces.iter().enumerate().map(|(i, p)| wt(p, i as f64 * 0.2, i as f64 * 0.2 + 0.2)).collect();
        merge_punctuations(&mut a);
        let words: Vec<Word> =
            a.into_iter().filter(|w| !w.word.is_empty()).map(|w| Word { word: w.word, start: w.start, end: w.end, probability: w.probability }).collect();
        let mut subs = vec![SubSegment { start: 0.0, end: 9.0, tokens: vec![], words }];
        super::align::join_unspaced_words(&mut subs, "en");
        let shown: Vec<&str> = subs[0].words.iter().map(|w| w.word.trim()).collect();
        assert_eq!(shown.join(" "), *want, "{pieces:?}");
        assert_eq!(subs[0].words.first().map(|w| w.start), Some(0.0));
        assert!(subs[0].words.windows(2).all(|p| p[0].end <= p[1].start + 1e-9));
    }
    // Languages without spaces keep one entry per piece.
    let mut subs = vec![SubSegment {
        start: 0.0,
        end: 1.0,
        tokens: vec![],
        words: vec![Word { word: "總".into(), start: 0.0, end: 0.2, probability: 0.9 }, Word { word: "統".into(), start: 0.2, end: 0.4, probability: 0.9 }],
    }];
    super::align::join_unspaced_words(&mut subs, "zh");
    assert_eq!(subs[0].words.len(), 2);
}

#[test]
fn word_times_take_segment_bounds_and_offsets() {
    // Two sub-segments with 2 + 1 text tokens; times relative to a window at 30 s.
    let eot = 1000;
    let mut subs = vec![
        SubSegment { start: 30.0, end: 31.0, tokens: vec![1001, 5, 6, 1050], words: vec![] },
        SubSegment { start: 31.0, end: 32.0, tokens: vec![1050, 7, 1100], words: vec![] },
    ];
    let alignment = vec![wt(" a", 0.0, 0.4), wt(" b", 0.4, 0.9), wt(" c", 1.0, 1.6)];
    let last = add_word_timestamps(&mut subs, alignment, eot, 30.0, 29.8);
    assert_eq!(subs[0].words.len(), 2);
    assert_eq!(subs[1].words.len(), 1);
    assert_eq!((subs[0].words[0].start, subs[0].words[1].end), (30.0, 30.9));
    assert_eq!(subs[1].words[0].word, " c");
    assert!((last - subs[1].end).abs() < 1e-9);
}

fn sub(words: &[(f64, f64)]) -> SubSegment {
    SubSegment {
        start: words.first().map_or(0.0, |w| w.0),
        end: words.last().map_or(0.0, |w| w.1),
        tokens: vec![1],
        words: words.iter().map(|&(start, end)| Word { word: " w".into(), start, end, probability: 0.9 }).collect(),
    }
}

#[test]
fn skipped_speech_is_decoded_on_its_own() {
    let skip = |resume: f64, until: Option<f64>| Some(transcribe::Skip { resume, until });
    // Words up to 33.9 s, then nothing until 44 s: the model wrote later speech over the gap.
    let mut subs = vec![sub(&[(30.0, 31.0), (31.2, 33.9)]), sub(&[(44.0, 45.0)]), sub(&[(45.5, 46.0)])];
    assert_eq!(skipped_speech(&mut subs, 30.0, 60.0, false, &[]), skip(33.9, Some(44.0)));
    assert_eq!(subs.len(), 1);
    // The same at the window's start: everything goes, the stretch is decoded alone.
    let mut subs = vec![sub(&[(39.4, 40.0)]), sub(&[(40.5, 41.0)])];
    assert_eq!(skipped_speech(&mut subs, 30.0, 60.0, false, &[]), skip(30.0, Some(39.4)));
    assert!(subs.is_empty());
    // Ordinary pauses keep everything; a window that ends early restarts after its last word.
    let mut subs = vec![sub(&[(30.0, 31.0)]), sub(&[(31.8, 33.0)])];
    assert_eq!(skipped_speech(&mut subs, 30.0, 60.0, false, &[]), None);
    assert_eq!(skipped_speech(&mut subs, 30.0, 60.0, true, &[]), skip(33.0, None));
    assert_eq!(skipped_speech(&mut subs, 30.0, 33.5, true, &[]), None);
    assert_eq!(subs.len(), 2);
}

/// The shapes the 20-minute file's skips had under Accurate (round-one pieces,
/// stream seconds): the first word of the next voice misplaced by the alignment no longer hides
/// the second reader's last words, and the skipped stretch ends at the voice detector's cut.
#[test]
fn a_misplaced_first_word_still_shows_the_skip() {
    let skip = |resume: f64, until: f64| Some(transcribe::Skip { resume, until: Some(until) });
    // "Mr." a second into the piece, alone, then "Quilter": 0.8 s and 1.7 s gaps (Silero's piece).
    let mut subs = vec![sub(&[(80.00, 80.62), (82.28, 82.56), (82.56, 82.76)])];
    assert_eq!(skipped_speech(&mut subs, 79.16, 103.82, true, &[81.6, 90.0]), skip(79.16, 81.6));
    assert!(subs.is_empty());
    // A gap inside a segment, after the misplaced word.
    let mut subs = vec![sub(&[(244.00, 244.60), (247.28, 247.56), (247.56, 247.78)])];
    assert_eq!(skipped_speech(&mut subs, 242.06, 267.99, true, &[244.19, 246.74]), skip(242.06, 246.74));
    assert!(subs.is_empty());
    // A first word stretched over the stretch (4.8 s), right after the last word before it.
    let first = sub(&[(280.62, 281.40), (281.48, 282.30), (282.54, 282.74), (282.74, 283.36), (283.36, 284.06)]);
    let mut subs = vec![first, sub(&[(284.10, 288.90), (289.00, 289.30)])];
    assert_eq!(skipped_speech(&mut subs, 280.0, 300.0, true, &[288.5]), skip(284.06, 288.5));
    assert_eq!(subs.len(), 1);
    // The stretch ends at the last cut before the word after the next voice's first: the
    // misplaced word's own start (80.25) left "to tatters" (to 81.95) at the next piece's head.
    let words = [(80.25, 80.85), (82.53, 82.77)];
    assert_eq!(skipped_speech(&mut vec![sub(&words)], 77.27, 103.2, true, &[79.39, 81.95]), skip(77.27, 81.95));
    assert_eq!(skipped_speech(&mut vec![sub(&words)], 77.27, 103.2, true, &[]), skip(77.27, 80.25));
    // Ordinary speech: a lone word between two pauses, and lone words in a row, are no skip.
    let mut subs = vec![sub(&[(30.0, 31.0), (31.6, 32.0), (32.6, 33.0), (33.6, 34.0), (34.6, 35.0), (35.6, 36.0)])];
    assert_eq!(skipped_speech(&mut subs, 30.0, 36.2, true, &[31.3, 32.3]), None);
    assert_eq!(subs.len(), 1);
}

/// Inside a segment only the word after a lone word shows a skip (the shape):
/// a filler, a laugh or a music bed between two ordinary words of a segment is no skip, nor is a
/// word the alignment stretched over one (on talk with fillers both re-decoded whole segments
/// for nothing, +11 % warm time; neither ever hid the second reader of the 20-minute file).
#[test]
fn a_filler_inside_a_segment_is_no_skip() {
    // "so … (2.6 s of "uhh … um") … the point": a plain gap inside the segment.
    let mut subs = vec![sub(&[(30.0, 30.4), (30.5, 30.9), (33.5, 33.8), (33.9, 34.3)])];
    assert_eq!(skipped_speech(&mut subs, 30.0, 34.5, true, &[]), None);
    assert_eq!(subs.len(), 1);
    // The word after the filler stretched back over it (3.5 s, the live run's shape).
    let mut subs = vec![sub(&[(120.0, 120.6), (120.7, 122.68), (122.68, 126.22), (126.3, 126.7)])];
    assert_eq!(skipped_speech(&mut subs, 120.0, 127.0, true, &[]), None);
    assert_eq!(subs.len(), 1);
    // The same gap before a segment's first word, or after a lone word, still is one.
    let skip = |resume: f64, until: f64| Some(transcribe::Skip { resume, until: Some(until) });
    let mut subs = vec![sub(&[(30.0, 30.4), (30.5, 30.9)]), sub(&[(33.5, 33.8), (33.9, 34.3)])];
    assert_eq!(skipped_speech(&mut subs, 30.0, 34.5, true, &[]), skip(30.9, 33.5));
    let mut subs = vec![sub(&[(30.0, 30.4), (31.0, 31.3), (34.0, 34.3), (34.4, 34.8)])];
    assert_eq!(skipped_speech(&mut subs, 30.0, 35.0, true, &[]), skip(30.0, 34.0));
}

/// A cut right after the word before a skipped stretch is that word's own
/// pause (the detector pads speech by 0.2 s), not where the stretch ends: ending the stretch there
/// decoded nothing of it, and in the window loop a cut in the frame of `resume` dropped the
/// stretch's limit, so the window restarted unlimited (or moved on a whole window, losing words).
#[test]
fn a_cut_at_the_pause_before_a_skip_does_not_end_it() {
    let skip = |resume: f64, until: f64| Some(transcribe::Skip { resume, until: Some(until) });
    // Words to 33.9 s, the detector's cut 0.2 s later, 3 s of speech without words, then 37.0 s.
    let words = || vec![sub(&[(30.0, 31.0), (31.2, 33.9)]), sub(&[(37.0, 37.5), (37.6, 38.0)])];
    assert_eq!(skipped_speech(&mut words(), 30.0, 60.0, true, &[34.1]), skip(33.9, 37.0));
    assert_eq!(skipped_speech(&mut words(), 30.0, 60.0, true, &[33.903]), skip(33.9, 37.0));
    // A cut later in the stretch still ends it there.
    assert_eq!(skipped_speech(&mut words(), 30.0, 60.0, true, &[34.1, 36.8]), skip(33.9, 36.8));
    // The stretch always ends more than a pause after it resumes: the loop's limit holds.
    for c in [33.95, 34.2, 34.39, 34.41, 35.0, 37.0, 37.6] {
        let k = skipped_speech(&mut words(), 30.0, 60.0, true, &[c]).and_then(|k| k.until.map(|u| u - k.resume));
        assert!(k.is_some_and(|d| d > 0.5), "cut {c}: {k:?}");
    }
}

/// The recovery's windows drop what faster-whisper's hallucination check
/// flags: Whisper's "Thank you." over noise (an unlikely, instant first word, a long last one).
#[test]
fn hallucinated_segments_are_anomalies() {
    let w = |word: &str, start: f64, end: f64, probability: f64| Word { word: word.into(), start, end, probability };
    assert!(is_segment_anomaly(&[w(" Thank", 13.01, 13.03, 0.009), w(" you.", 13.03, 16.21, 0.99)]));
    assert!(is_segment_anomaly(&[w(" Thank", 13.15, 13.15, 0.013), w(" you.", 13.15, 15.13, 0.995)]));
    // Not every one is an anomaly by the reference's measure, but the model doubts it.
    let thanks = [w(" Thank", 12.11, 12.89, 0.013), w(" you.", 12.89, 13.15, 0.995)];
    assert!(!is_segment_anomaly(&thanks) && doubtful(&thanks));
    assert!(is_segment_anomaly(&[w(".", 1.0, 1.2, 0.9)]), "only punctuation");
    // Ordinary speech, even with one doubtful word, is kept.
    let speech =
        [w(" Oh,", 19.87, 20.1, 0.4), w(" wind,", 20.2, 20.6, 0.9), w(" rend", 20.8, 21.1, 0.95), w(" open", 21.1, 21.4, 0.97), w(" the", 21.4, 21.5, 0.99)];
    assert!(!is_segment_anomaly(&speech) && !doubtful(&speech));
    assert!(!doubtful(&[w(" Thank", 1.0, 1.3, 0.9), w(" you.", 1.3, 1.6, 0.95)]), "said for real");
    assert!(!is_segment_anomaly(&[]));
}

fn tone(secs: f64, amp: f32) -> Vec<f32> {
    (0..(secs * 16_000.0) as usize).map(|i| amp * (i as f32 * 0.07).sin() * (1.0 + 0.3 * (i as f32 * 0.003).sin())).collect()
}

#[test]
fn the_vad_keeps_speech_and_maps_times_back() {
    // 1 s quiet, 2 s "speech", 2 s quiet, 1 s speech, 0.2 s quiet (a pause), 1 s speech.
    let mut x = vec![0.0005f32; 16_000];
    x.extend(tone(2.0, 0.3));
    x.extend(vec![0.0005; 32_000]);
    x.extend(tone(1.0, 0.3));
    x.extend(vec![0.0005; 3_200]);
    x.extend(tone(1.0, 0.3));
    let o = VadOptions::default();
    let r = speech_regions(&x, &o);
    assert_eq!(r.len(), 2, "{r:?}");
    let secs = |s: usize| s as f64 / 16_000.0;
    assert!((secs(r[0].0) - 0.8).abs() < 0.03 && (secs(r[0].1) - 3.2).abs() < 0.03, "{r:?}");
    assert!((secs(r[1].0) - 4.8).abs() < 0.03 && (secs(r[1].1) - 7.2).abs() < 0.03, "{r:?}");
    let (stream, map) = vad::collect(&x, Some(&o));
    assert_eq!(stream.len(), r.iter().map(|(a, b)| b - a).sum::<usize>());
    // 0.5 s into the stream is 0.5 s after the first region's start.
    assert!((map.original(0.5, None, false) - (secs(r[0].0) + 0.5)).abs() < 0.006);
    let second_start = secs(r[0].1 - r[0].0);
    assert!((map.original(second_start + 0.5, None, false) - (secs(r[1].0) + 0.5)).abs() < 0.02);
    // A time exactly at the first region's end stays in it when it is an end.
    assert_eq!(map.chunk_index(second_start, true), 0);
    assert_eq!(map.chunk_index(second_start, false), 1);
    // Silence only: nothing to recognise; no VAD: the identity.
    assert!(speech_regions(&vec![0.0; 32_000], &o).is_empty());
    let (s, m) = vad::collect(&x, None);
    assert_eq!(s.len(), x.len());
    assert_eq!(m, ChunkMap::identity(x.len()));
    assert_eq!(m.original(2.345, None, false), 2.35);
}

// -- the network -----------------------------------------------------------------------------

/// The device the network tests use: CUDA in a `cuda` build, else the CPU.
fn device() -> Device {
    #[cfg(feature = "cuda")]
    if let Ok(d) = Device::new_cuda(0) {
        return d;
    }
    Device::Cpu
}

fn engine() -> Option<(Arc<Engine>, Buf)> {
    engine_at(None)
}

/// [`engine`] on a device whose kernels say `bf16` (`Some(false)`: a card without
/// bf16, so Whisper loads in f16).
fn engine_at(bf16: Option<bool>) -> Option<(Arc<Engine>, Buf)> {
    model_file(TURBO)?;
    model_file(&format!("{TURBO}-tokenizer"))?;
    let mut d = crate::device::Device::cpu();
    d.candle = device();
    if d.candle.is_cuda() {
        d.label = "cuda".into();
    }
    d.kernels.bf16 = bf16;
    let buf = Buf::default();
    let config = Config { models_dir: models_dir(), ..Config::default() };
    Some((Arc::new(Engine::new(config, d, Registry::builtin(), Sink::new(Box::new(buf.clone())))), buf))
}

/// An engine set up as the worker sets up its own (`device::init`: CUDA in a
/// `cuda` build, ONNX Runtime from `EFFECTCRAFT_ORT_DIR` or the machine's `runtime.json`), so
/// `recognise` takes the app's default path: the neural voice detector when it is installed.
/// [`engine`] has no ONNX Runtime, so its `recognise` always falls back to the energy detector.
/// Also which detector a default `recognise` runs on it, and why.
fn app_engine() -> Option<(Arc<Engine>, Buf, String)> {
    model_file(TURBO)?;
    model_file(&format!("{TURBO}-tokenizer"))?;
    let runtime = || -> Option<std::path::PathBuf> {
        let base = std::env::var_os("APPDATA")?;
        let v: Value = serde_json::from_str(&std::fs::read_to_string(std::path::Path::new(&base).join("Hollistic").join("runtime.json")).ok()?).ok()?;
        let p = std::path::PathBuf::from(v.get("ortDir")?.as_str()?);
        Some(if p.is_absolute() { p } else { std::path::PathBuf::from(v.get("root")?.as_str()?).join(p) })
    };
    let ort_dir = std::env::var_os("EFFECTCRAFT_ORT_DIR").map(std::path::PathBuf::from).or_else(runtime);
    let config = Config { ort_dir, models_dir: models_dir(), ..Config::default() };
    let device = crate::device::init(&config);
    let buf = Buf::default();
    let e = Arc::new(Engine::new(config, device, Registry::builtin(), Sink::new(Box::new(buf.clone()))));
    let vad = match silero::load(&e) {
        Ok(_) => format!("neural ({})", silero::MODEL_ID),
        Err(why) => format!("energy (the neural detector can't run: {why})"),
    };
    Some((e, buf, vad))
}

fn last(buf: &Buf) -> Event {
    buf.events().into_iter().rev().find(|e| matches!(e, Event::Done(_) | Event::Error(_) | Event::Cancelled(_))).unwrap()
}

fn params(path: &str) -> RecogniseParams {
    RecogniseParams {
        audio: AudioRef::Path(path.into()),
        model: None,
        language: None,
        hotwords: vec![],
        verbatim: false,
        hint: None,
        vad: None,
        fallback: None,
        language_only: false,
        timings: false,
        word_times: None,
        quality: None,
        vad_model: None,
        task: None,
        split: None,
    }
}

fn recognise_cmd(e: &Engine, buf: &Buf, id: u64, p: RecogniseParams) -> (RecogniseReply, f64) {
    let j = e.register(id).unwrap();
    let t = std::time::Instant::now();
    e.run(&j, Command::Recognise(p));
    let secs = t.elapsed().as_secs_f64();
    match last(buf) {
        Event::Done(d) => (d.decode().unwrap(), secs),
        other => panic!("{other:?}"),
    }
}

/// Character edit distance / reference length.
fn cer(reference: &str, hyp: &str) -> f64 {
    let a: Vec<char> = reference.chars().collect();
    let b: Vec<char> = hyp.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(ca != cb)).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()] as f64 / a.len().max(1) as f64
}

fn normalise(s: &str) -> String {
    s.to_lowercase().chars().filter(|c| c.is_alphanumeric() || *c == ' ' || *c == '\'').collect::<String>().split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Start/end errors (seconds) of our words against parity's, matched in order by their text.
fn word_errors(ours: &[effectcraft_ml_protocol::RWord]) -> (Vec<f64>, usize, usize) {
    let want: Vec<(String, f64, f64)> = whisper()["segments"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|s| s["words"].as_array().unwrap().iter())
        .map(|w| (normalise(w["word"].as_str().unwrap()), w["start"].as_f64().unwrap(), w["end"].as_f64().unwrap()))
        .collect();
    let mut errs = Vec::new();
    let mut j = 0;
    for w in ours {
        let t = normalise(&w.text);
        if let Some(k) = want[j.min(want.len())..].iter().take(4).position(|x| x.0 == t) {
            let x = &want[j + k];
            errs.push((w.start - x.1).abs());
            errs.push((w.end - x.2).abs());
            j += k + 1;
        }
    }
    (errs, ours.len(), want.len())
}

fn describe(errs: &[f64]) -> (f64, f64, f64, f64) {
    let mut s = errs.to_vec();
    s.sort_by(f64::total_cmp);
    let mean = s.iter().sum::<f64>() / s.len().max(1) as f64;
    let at = |p: f64| s.get(((s.len().saturating_sub(1)) as f64 * p).round() as usize).copied().unwrap_or(0.0);
    (mean, at(0.5), at(0.9), at(1.0))
}

/// Text, language and word times on the 33 s fixture, against faster-whisper turbo greedy (no
/// VAD, no fallback: the reference's settings), then with the defaults (VAD, fallback, hint).
#[test]
#[ignore = "needs the turbo weights; slow on the CPU (run with --features cuda)"]
fn recognise_matches_faster_whisper_on_the_fixture() {
    let Some((e, buf)) = engine() else { return };
    let path = testdata("speech_a.wav").display().to_string();
    let want = whisper()["text"].as_str().unwrap();
    // The reference decodes greedily (Fast; Accurate is the default on CUDA).
    let reference = RecogniseParams {
        vad: Some(false),
        fallback: Some(false),
        hint: Some(String::new()),
        quality: Some(effectcraft_ml_protocol::Quality::Fast),
        ..params(&path)
    };
    let (r, first) = recognise_cmd(&e, &buf, 1, reference.clone());
    let (r, secs) = if e.device.is_cuda() {
        // Warm: the first run includes loading and CUDA kernel set-up.
        let (r2, s) = recognise_cmd(&e, &buf, 2, reference);
        assert_eq!(r2, r);
        (r2, s)
    } else {
        (r, first)
    };
    let text: String = r.segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" ");
    let (raw, norm) = (cer(want, &text), cer(&normalise(want), &normalise(&text)));
    let (errs, n_ours, n_want) = word_errors(&r.words);
    let (mean, med, p90, max) = describe(&errs);
    eprintln!("reference settings: {secs:.2} s (first run {first:.2} s) on {}", e.device.label);
    eprintln!("text: {text}");
    eprintln!("CER raw {raw:.4}, normalised {norm:.4}; words {n_ours} vs {n_want}, {} matched", errs.len() / 2);
    eprintln!("word time error (s): mean {mean:.3}, median {med:.3}, p90 {p90:.3}, max {max:.3}");
    assert_eq!(r.language, "en");
    assert!(r.language_probability > 0.9);
    assert_eq!(r.model, TURBO);
    assert!(norm <= 0.05, "CER {norm}");
    assert!(errs.len() / 2 >= n_want * 9 / 10, "matched {} of {n_want}", errs.len() / 2);
    assert!(mean <= 0.1 && p90 <= 0.25, "word times: mean {mean}, p90 {p90}");
    for (i, w) in r.words.iter().enumerate() {
        assert!(w.start <= w.end && (0.0..=1.0).contains(&w.conf), "{w:?}");
        assert!((w.seg as usize) < r.segments.len());
        if i > 0 {
            assert!(w.start + 1e-6 >= r.words[i - 1].start, "{:?} before {:?}", w, r.words[i - 1]);
        }
    }
    // Defaults: VAD, fallback, the English hint on every window. Punctuation and capitals go on
    // past the 30 s boundary.
    let (d, secs) = recognise_cmd(&e, &buf, 3, params(&path));
    let text: String = d.segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" ");
    let norm = cer(&normalise(want), &normalise(&text));
    let (errs, _, _) = word_errors(&d.words);
    let (mean, _, p90, _) = describe(&errs);
    eprintln!("defaults: {secs:.2} s, speech {:.2} of {:.2} s, CER {norm:.4}, word error mean {mean:.3} p90 {p90:.3}", d.speech, d.duration);
    eprintln!("text: {text}");
    assert!(norm <= 0.05, "CER {norm}");
    assert!(mean <= 0.15, "word times: mean {mean}");
    let late: Vec<&str> = d.words.iter().filter(|w| w.start >= 29.0).map(|w| w.text.as_str()).collect();
    assert!(late.iter().any(|w| w.ends_with('.') || w.ends_with(',')), "no punctuation after 29 s: {late:?}");
    assert!(d.words.last().is_some_and(|w| w.end > 31.0 && w.end <= d.duration + 0.05));
    // A span: times are relative to the file, the language given.
    let span =
        RecogniseParams { audio: AudioRef::Span { path: path.clone(), start: Some(10.0), end: Some(18.0) }, language: Some("en".into()), ..params(&path) };
    let (s, _) = recognise_cmd(&e, &buf, 4, span);
    assert_eq!(s.language_probability, 1.0);
    assert!(s.words.first().is_some_and(|w| w.start >= 10.0 && w.start < 11.5), "{:?}", s.words.first());
    assert!(s.words.last().is_some_and(|w| w.end <= 18.05));
    // `languageOnly`: the language and its probability, no words.
    let (l, _) = recognise_cmd(&e, &buf, 40, RecogniseParams { language_only: true, ..params(&path) });
    assert_eq!(l.language, "en");
    assert!(l.language_probability > 0.9 && l.words.is_empty() && l.segments.is_empty(), "{l:?}");
    // `transcribe`: the text only.
    let j = e.register(5).unwrap();
    e.run(&j, Command::Transcribe(params(&path)));
    let Event::Done(t) = last(&buf) else { panic!("{:?}", last(&buf)) };
    let t: TranscribeReply = t.decode().unwrap();
    eprintln!("transcribe: {}", t.text);
    assert!(cer(&normalise(want), &normalise(&t.text)) <= 0.05);
    assert_eq!(t.language, "en");
    if e.device.is_cuda()
        && let Some(v) = e.device.vram()
    {
        eprintln!("VRAM in use after the runs: {:.2} GB of {:.2} GB", (v.total - v.free) as f64 / 1e9, v.total as f64 / 1e9);
    }
}

/// Whisper in f16 (a card without bf16) against bf16 on the fixture, both
/// qualities, the reference's settings and the defaults. Pass (the Design's thresholds): CER
/// against faster-whisper at most 0.05, word error against bf16 at most 0.02, matched word bounds
/// within 20 ms of bf16's on average, the reply's engine naming f16.
#[test]
#[ignore = "needs the turbo weights and CUDA (--features cuda)"]
fn half_precision_matches_bf16_on_the_fixture() {
    let Some((b, bbuf)) = engine_at(None) else { return };
    if !b.device.is_cuda() {
        eprintln!("half precision is tried on CUDA only");
        return;
    }
    let path = testdata("speech_a.wav").display().to_string();
    let want = whisper()["text"].as_str().unwrap();
    let reference = RecogniseParams {
        vad: Some(false),
        fallback: Some(false),
        hint: Some(String::new()),
        quality: Some(effectcraft_ml_protocol::Quality::Fast),
        ..params(&path)
    };
    let accurate = RecogniseParams { quality: Some(effectcraft_ml_protocol::Quality::Accurate), ..params(&path) };
    let runs = [("reference", reference), ("accurate", accurate)];
    let bf: Vec<RecogniseReply> = runs.iter().enumerate().map(|(i, (_, p))| recognise_cmd(&b, &bbuf, 10 + i as u64, p.clone()).0).collect();
    drop(b);
    let (h, hbuf) = engine_at(Some(false)).unwrap();
    for (i, (name, p)) in runs.iter().enumerate() {
        let (r, secs) = recognise_cmd(&h, &hbuf, 20 + i as u64, p.clone());
        let text: String = r.segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" ");
        let norm = cer(&normalise(want), &normalise(&text));
        let w = wer(&words_of(&bf[i]), &words_of(&r));
        let mut drift = vec![];
        for (x, y) in r.words.iter().zip(&bf[i].words).filter(|(x, y)| normalise(&x.text) == normalise(&y.text)) {
            drift.push((x.start - y.start).abs());
            drift.push((x.end - y.end).abs());
        }
        let mean = drift.iter().sum::<f64>() / drift.len().max(1) as f64;
        eprintln!(
            "{name}: f16 {secs:.2} s, CER {norm:.4}, word error vs bf16 {w:.4}, word bounds {mean:.3} s off bf16 on average ({} words), engine {:?}",
            drift.len() / 2,
            r.engine
        );
        assert!(r.engine.ends_with(" f16"), "{}", r.engine);
        assert!(norm <= 0.05 && w <= 0.02 && mean <= 0.020, "{name}: CER {norm}, WER {w}, drift {mean}");
    }
}

/// A cancel during recognition stops it at the next token.
#[test]
#[ignore = "needs the turbo weights; slow on the CPU (run with --features cuda)"]
fn recognise_can_be_cancelled() {
    let Some((e, buf)) = engine() else { return };
    let path = testdata("speech_a.wav").display().to_string();
    let watcher = {
        let (e, buf) = (e.clone(), buf.clone());
        std::thread::spawn(move || {
            for _ in 0..6000 {
                if buf.events().iter().any(|ev| matches!(ev, Event::Progress(p) if p.id == 7 && p.message == "Recognising")) {
                    e.cancel(7);
                    return true;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            false
        })
    };
    let j = e.register(7).unwrap();
    let t = std::time::Instant::now();
    e.run(&j, Command::Recognise(params(&path)));
    assert!(watcher.join().unwrap());
    assert!(matches!(last(&buf), Event::Cancelled(c) if c.id == 7), "{:?}", last(&buf));
    eprintln!("cancelled after {:?}", t.elapsed());
}

/// Live: about a minute of talk (the fixtures back to back), with timings.
#[test]
#[ignore = "needs the turbo weights and preferably the GPU"]
fn recognise_a_minute_of_talk() {
    let Some((e, buf)) = engine() else { return };
    let dir = temp("whisper-minute");
    let mut x = clip("speech_a.wav");
    x.extend(vec![0.0; 16_000]);
    x.extend(clip("speech_b.wav"));
    x.extend(vec![0.0; 8_000]);
    x.extend(clip("speech_a.wav"));
    let wav = dir.join("minute.wav");
    let n = 2 * x.len() as u32;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + n).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    // PCM, mono, 16 kHz, 32 000 bytes/s, 2-byte frames, 16 bits.
    bytes.extend_from_slice(&[16, 0, 0, 0, 1, 0, 1, 0, 0x80, 0x3e, 0, 0, 0, 0x7d, 0, 0, 2, 0, 16, 0]);
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&n.to_le_bytes());
    for s in &x {
        bytes.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    std::fs::write(&wav, bytes).unwrap();
    let p = params(&wav.display().to_string());
    let before = e.device.vram();
    let (_, cold) = recognise_cmd(&e, &buf, 1, p.clone());
    let (r, warm) = recognise_cmd(&e, &buf, 2, p);
    let secs = x.len() as f64 / 16_000.0;
    eprintln!(
        "{secs:.1} s of talk on {}: cold {cold:.2} s (incl. loading), warm {warm:.2} s ({:.0}x real time); {} words, {} segments, language {}",
        e.device.label,
        secs / warm,
        r.words.len(),
        r.segments.len(),
        r.language
    );
    if let (Some(b), Some(v)) = (before, e.device.vram()) {
        eprintln!(
            "VRAM: {:.2} GB more than before loading the model ({:.2} GB in use of {:.2} GB)",
            (b.free as f64 - v.free as f64) / 1e9,
            (v.total - v.free) as f64 / 1e9,
            v.total as f64 / 1e9
        );
    }
    let text: String = r.segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" ");
    eprintln!("{text}");
    assert!(r.words.len() >= 175 && r.words.last().is_some_and(|w| w.end > secs - 5.0));
    // The second reader between the two copies (the model skipped her before the skipped-speech
    // check existed).
    assert!(text.contains("tatters"), "{text}");
    let poem: Vec<_> = r.words.iter().filter(|w| w.text.to_lowercase().contains("tatters")).collect();
    assert!(poem.first().is_some_and(|w| w.start > 40.0 && w.end < 46.0), "{poem:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn recognise_without_the_weights_asks_for_them() {
    let dir = temp("whisper-missing");
    let (e, buf) = crate::testutil::engine(Config { models_dir: Some(dir.clone()), ..Config::default() }, Registry::builtin().all().to_vec());
    let path = testdata("speech_a.wav").display().to_string();
    let j = e.register(1).unwrap();
    e.run(&j, Command::Recognise(params(&path)));
    let Event::Error(f) = last(&buf) else { panic!() };
    assert_eq!(f.kind, ErrorKind::MissingModel, "{}", f.error);
    assert!(f.error.contains(TURBO));
    // Both files are named, so one download offer covers the pair.
    assert!(f.error.contains(&format!("{TURBO}-tokenizer")), "{}", f.error);
    let j = e.register(2).unwrap();
    e.run(&j, Command::Transcribe(RecogniseParams { model: Some("huge".into()), ..params(&path) }));
    let Event::Error(f) = last(&buf) else { panic!() };
    assert_eq!(f.kind, ErrorKind::BadRequest, "{}", f.error);
    let j = e.register(3).unwrap();
    e.run(&j, Command::Recognise(params(&format!("{path}.missing"))));
    let Event::Error(f) = last(&buf) else { panic!() };
    assert_eq!(f.kind, ErrorKind::BadRequest, "{}", f.error);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A 16-bit PCM WAV of interleaved `x`.
fn pcm16_wav(x: &[f32], rate: u32, channels: u16) -> Vec<u8> {
    let n = 2 * x.len() as u32;
    let mut b = Vec::new();
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + n).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&channels.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 2 * u32::from(channels)).to_le_bytes());
    b.extend_from_slice(&(2 * channels).to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&n.to_le_bytes());
    for s in x {
        b.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    b
}

/// Inputs at the edges finish (no panic, no endless window loop): an empty
/// file, 30 ms, silence (with and without the VAD), noise without the VAD, a span past the end,
/// and the fixture at 48 kHz stereo (resampled) with a span.
#[test]
#[ignore = "needs the turbo weights; slow on the CPU (run with --features cuda)"]
fn recognise_handles_edge_inputs() {
    let Some((e, buf)) = engine() else { return };
    let dir = temp("whisper-edges");
    let write = |name: &str, x: &[f32], rate: u32, channels: u16| {
        let p = dir.join(name);
        std::fs::write(&p, pcm16_wav(x, rate, channels)).unwrap();
        p.display().to_string()
    };
    let mut noise_state = 12345u32;
    let noise: Vec<f32> = (0..16_000 * 8)
        .map(|_| {
            noise_state = noise_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (noise_state >> 8) as f32 / (1u32 << 24) as f32 * 0.2 - 0.1
        })
        .collect();
    let a = clip("speech_a.wav");
    // 48 kHz stereo: each 16 kHz sample tripled (a crude upsample; the content stays speech).
    let stereo: Vec<f32> = a.iter().take(16_000 * 8).flat_map(|s| [*s, *s, *s, *s, *s, *s]).collect();
    let cases: Vec<(&str, RecogniseParams)> = vec![
        ("empty", params(&write("empty.wav", &[], 16_000, 1))),
        ("30 ms", params(&write("short.wav", &vec![0.1; 480], 16_000, 1))),
        ("silence", params(&write("silence.wav", &vec![0.0; 16_000 * 5], 16_000, 1))),
        ("silence, no vad", RecogniseParams { vad: Some(false), ..params(&write("silence2.wav", &vec![0.0; 16_000 * 5], 16_000, 1)) }),
        ("noise, no vad", RecogniseParams { vad: Some(false), language: Some("en".into()), ..params(&write("noise.wav", &noise, 16_000, 1)) }),
        (
            "span past the end",
            RecogniseParams { audio: AudioRef::Span { path: write("past.wav", &a[..16_000], 16_000, 1), start: Some(5.0), end: Some(9.0) }, ..params("") },
        ),
        (
            "48 kHz stereo span",
            RecogniseParams { audio: AudioRef::Span { path: write("stereo.wav", &stereo, 48_000, 2), start: Some(1.0), end: Some(7.0) }, ..params("") },
        ),
    ];
    for (id, (name, p)) in cases.into_iter().enumerate() {
        let (r, secs) = recognise_cmd(&e, &buf, 100 + id as u64, p);
        eprintln!(
            "{name}: {secs:.2} s, {} words, {} segments, language {:?}: {:?}",
            r.words.len(),
            r.segments.len(),
            r.language,
            r.segments.iter().map(|s| (s.text.as_str(), s.no_speech, s.avg_logprob)).collect::<Vec<_>>()
        );
        for w in &r.words {
            assert!(w.start <= w.end && (w.seg as usize) < r.segments.len(), "{name}: {w:?}");
        }
        assert!(r.words.windows(2).all(|p| p[0].start <= p[1].start), "{name}: words out of order");
        match name {
            "empty" | "30 ms" | "silence" | "span past the end" => assert!(r.words.is_empty(), "{name}: {:?}", r.words),
            "48 kHz stereo span" => {
                assert!(r.words.len() >= 8, "{name}: {:?}", r.words);
                assert!(r.words.iter().all(|w| w.start >= 1.0 && w.end <= 7.05), "{name}: {:?}", r.words);
            }
            _ => {}
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A stretch the VAD keeps but that holds no words (steady noise between two
/// readers, or after the last one): the skipped-speech recovery decodes it on its own, where
/// Whisper writes "Thank you." over it; those segments are dropped, the readers' words stay.
#[test]
#[ignore = "needs the turbo weights; slow on the CPU (run with --features cuda)"]
fn recognise_noise_the_vad_keeps() {
    let Some((e, buf)) = engine() else { return };
    let dir = temp("whisper-noise-gap");
    let (a, b) = (clip("speech_a.wav"), clip("speech_b.wav"));
    for (id, (amp, tail)) in [(0.1f32, false), (0.1, true), (0.03, false), (0.03, true)].into_iter().enumerate() {
        let mut state = 777u32;
        let mut x: Vec<f32> = a[..16_000 * 12].to_vec();
        x.extend((0..16_000 * 6).map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * amp
        }));
        if !tail {
            x.extend_from_slice(&b);
        }
        let path = dir.join(format!("gap-{id}.wav"));
        std::fs::write(&path, pcm16_wav(&x, 16_000, 1)).unwrap();
        let (r, secs) = recognise_cmd(&e, &buf, 1 + id as u64, params(&path.display().to_string()));
        let text: Vec<String> = r.segments.iter().map(|s| format!("[{:.2}-{:.2}] {}", s.start, s.end, s.text)).collect();
        eprintln!(
            "noise {amp}, tail {tail}: {secs:.2} s, speech {:.1} of {:.1} s
{}",
            r.speech,
            r.duration,
            text.join(
                "
"
            )
        );
        assert!(r.words.windows(2).all(|p| p[0].start <= p[1].start), "words out of order");
        let in_gap: Vec<_> = r.words.iter().filter(|w| w.start > 12.3 && w.end < 17.7).collect();
        assert!(in_gap.is_empty(), "words inside the noise: {in_gap:?}");
        let all: String = r.words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
        assert!(all.contains("Quilter's manner"), "{all}");
        assert!(tail || all.contains("tatters"), "{all}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// -- the 20-minute benchmark ------------------------------------------------------
//
// `recognise_twenty_minutes` recognises and aligns 20 minutes of talk and prints the time of every
// worker stage; the speed packages after it compare against its table. Run it on the
// GPU with Hollistic closed and the runtime's `cuda\bin` on `PATH`:
// `cargo test -p effectcraft-ml --profile gate --features cuda --lib recognise_twenty_minutes -- --ignored --nocapture`.

use std::collections::BTreeMap;

use effectcraft_ml_protocol::{AlignParams, AlignReply, AlignSegment};

/// The benchmark file runs at least this long (seconds).
const BENCH_SECONDS: f64 = 1200.0;
/// Level of the noise stretches (RMS, about -40 dBFS).
const BENCH_NOISE_RMS: f32 = 0.01;
/// How far outside a copy its words may start or end and still count as its words (seconds).
const COPY_SLACK: f64 = 0.4;

/// Where one copy of a fixture sits in the benchmark file (seconds).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Placed {
    /// The second reader (`speech_b.wav`); else the first (`speech_a.wav`, which `parity.json` has).
    reader_b: bool,
    start: f64,
    end: f64,
}

/// A seeded xorshift64*: the benchmark file is the same on every run.
struct Seeded(u64);

impl Seeded {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `n` samples of pink noise at [`BENCH_NOISE_RMS`] (Voss-McCartney: octave rows of white noise).
fn pink_noise(rng: &mut Seeded, n: usize) -> Vec<f32> {
    let mut rows = [0f64; 8];
    for r in &mut rows {
        *r = rng.unit() - 0.5;
    }
    let mut x: Vec<f64> = (1..=n)
        .map(|i| {
            let row = (i.trailing_zeros() as usize).min(rows.len() - 1);
            if let Some(r) = rows.get_mut(row) {
                *r = rng.unit() - 0.5;
            }
            rows.iter().sum::<f64>() + rng.unit() - 0.5
        })
        .collect();
    let rms = (x.iter().map(|v| v * v).sum::<f64>() / n.max(1) as f64).sqrt().max(1e-9);
    x.iter_mut().for_each(|v| *v *= f64::from(BENCH_NOISE_RMS) / rms);
    x.into_iter().map(|v| v as f32).collect()
}

/// 20 minutes: the two fixtures alternated, each after 0.5-3 s of silence (every third gap holds a
/// pink-noise stretch of 1-4 s instead), and where each copy sits.
fn twenty_minutes() -> (Vec<f32>, Vec<Placed>) {
    let (a, b) = (clip("speech_a.wav"), clip("speech_b.wav"));
    let rate = mel::RATE as f64;
    let mut rng = Seeded(0x2074_6d69_6e75_7465);
    let (mut x, mut placed) = (Vec::new(), Vec::new());
    let mut gaps = 0usize;
    while (x.len() as f64) < BENCH_SECONDS * rate {
        for (reader_b, copy) in [(false, &a), (true, &b)] {
            if gaps % 3 == 2 {
                let n = ((1.0 + 3.0 * rng.unit()) * rate) as usize;
                x.extend(pink_noise(&mut rng, n));
            } else {
                let n = ((0.5 + 2.5 * rng.unit()) * rate) as usize;
                x.extend(std::iter::repeat_n(0.0, n));
            }
            gaps += 1;
            let start = x.len() as f64 / rate;
            x.extend_from_slice(copy);
            placed.push(Placed { reader_b, start, end: x.len() as f64 / rate });
        }
    }
    (x, placed)
}

/// Word edit distance / reference length.
fn wer(reference: &[String], hyp: &[String]) -> f64 {
    let mut prev: Vec<usize> = (0..=hyp.len()).collect();
    for (i, r) in reference.iter().enumerate() {
        let mut cur = vec![i + 1; hyp.len() + 1];
        for (j, h) in hyp.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(r != h)).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[hyp.len()] as f64 / reference.len().max(1) as f64
}

/// The words of `reply` that sit in `copy`, normalised.
fn copy_words(reply: &RecogniseReply, copy: &Placed) -> Vec<String> {
    let text: Vec<&str> =
        reply.words.iter().filter(|w| w.start >= copy.start - COPY_SLACK && w.end <= copy.end + COPY_SLACK).map(|w| w.text.as_str()).collect();
    normalise(&text.join(" ")).split_whitespace().map(str::to_string).collect()
}

fn align_cmd(e: &Engine, buf: &Buf, id: u64, p: AlignParams) -> (AlignReply, f64) {
    let j = e.register(id).unwrap();
    let t = std::time::Instant::now();
    e.run(&j, Command::Align(p));
    let secs = t.elapsed().as_secs_f64();
    match last(buf) {
        Event::Done(d) => (d.decode().unwrap(), secs),
        other => panic!("{other:?}"),
    }
}

/// One table: a command's total and the share of each stage the worker timed.
fn print_stages(title: &str, audio: f64, total: f64, stages: &BTreeMap<String, f64>) {
    eprintln!("{title}: {total:.2} s for {audio:.0} s of audio ({:.1}x real time)", audio / total.max(1e-9));
    let mut timed = 0.0;
    for (name, s) in stages {
        timed += s;
        eprintln!("    {name:<9} {s:>8.2} s {:>5.1}%", 100.0 * s / total.max(1e-9));
    }
    eprintln!("    {:<9} {:>8.2} s {:>5.1}%", "other", total - timed, 100.0 * (total - timed) / total.max(1e-9));
}

fn vram_line(label: &str, v: Option<effectcraft_ml_protocol::Vram>) -> String {
    v.map(|v| format!("{label} {:.2} GB in use of {:.2} GB", (v.total - v.free) as f64 / 1e9, v.total as f64 / 1e9)).unwrap_or_default()
}

/// The file is the same every run, 20 minutes long, with every copy inside it and apart from the
/// next.
#[test]
fn the_twenty_minute_file_is_seeded_and_complete() {
    let (x, placed) = twenty_minutes();
    let (again, placed_again) = twenty_minutes();
    assert_eq!(x.len(), again.len());
    assert_eq!(placed, placed_again);
    let rate = mel::RATE as f64;
    let secs = x.len() as f64 / rate;
    assert!((BENCH_SECONDS..BENCH_SECONDS + 60.0).contains(&secs), "{secs}");
    assert!(placed.iter().filter(|c| !c.reader_b).count() >= 20 && placed.iter().filter(|c| c.reader_b).count() >= 20);
    for w in placed.windows(2) {
        assert!(w[0].end + 0.4 < w[1].start, "{w:?}: copies need a gap");
        assert_ne!(w[0].reader_b, w[1].reader_b, "the readers alternate");
    }
    assert!(placed.last().is_some_and(|c| c.end <= secs + 1e-6));
    // The third gap holds pink noise at about -40 dBFS.
    let (from, to) = (placed[1].end, placed[2].start);
    let n = ((to - from) * rate) as usize;
    let at = (from * rate) as usize;
    let rms = (x[at..at + n].iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt();
    assert!((rms - BENCH_NOISE_RMS).abs() < 0.002, "gap rms {rms}");
}

/// Live: 20 minutes of talk recognised (cold, then warm) and aligned through the engine, as Auto
/// Captions runs them on one piece; prints the seconds per stage, the real-time factor and the
/// video memory, and checks the words: the first reader's copies against `parity.json` (word error
/// rate at most 0.05) and the second reader's words in every copy (the skip recovery).
/// — on the app's default path ([`app_engine`]: Accurate on CUDA, the neural voice detector when
/// it is installed; the detector that ran is printed): Accurate lost "to tatters" in 7 copies.
#[test]
#[ignore = "needs the turbo and MMS weights, Hollistic closed, and a CUDA build (--features cuda) to be quick"]
fn recognise_twenty_minutes() {
    let Some((e, buf, vad)) = app_engine() else { return };
    if model_file("mms-fa").is_none() {
        return;
    }
    let (x, placed) = twenty_minutes();
    let audio = x.len() as f64 / mel::RATE as f64;
    let dir = temp("whisper-twenty");
    let wav = dir.join("twenty.wav");
    std::fs::write(&wav, pcm16_wav(&x, 16_000, 1)).unwrap();
    drop(x);
    let path = wav.display().to_string();
    let p = RecogniseParams { timings: true, ..params(&path) };
    let vram_before = e.device.vram();
    let (cold, cold_s) = recognise_cmd(&e, &buf, 1, p.clone());
    let vram_loaded = e.device.vram();
    let (warm, warm_s) = recognise_cmd(&e, &buf, 2, p);
    eprintln!(
        "{path} on {} ({}, voice detector {vad}): {} copies of the fixtures, {} words, language {}",
        e.device.label,
        warm.engine,
        placed.len(),
        warm.words.len(),
        warm.language
    );
    print_stages("recognise, cold (includes loading the model)", audio, cold_s, &cold.timings.clone().unwrap_or_default());
    print_stages("recognise, warm", audio, warm_s, &warm.timings.clone().unwrap_or_default());
    // Align the warm result's segments the way Auto Captions does (each +-0.25 s).
    let segments: Vec<AlignSegment> = (0..warm.segments.len())
        .filter_map(|k| {
            let words: Vec<String> = warm.words.iter().filter(|w| w.seg as usize == k).map(|w| w.text.clone()).collect();
            let s = warm.segments.get(k)?;
            (!words.is_empty()).then(|| AlignSegment { start: Some((s.start - 0.25).max(0.0)), end: Some(s.end + 0.25), words })
        })
        .collect();
    let (n_words, n_segments) = (segments.iter().map(|s| s.words.len()).sum::<usize>(), segments.len());
    let align = AlignParams { audio: AudioRef::Path(path.clone()), language: Some(warm.language.clone()), segments, timings: true };
    let (first, align_cold_s) = align_cmd(&e, &buf, 3, align.clone());
    let vram_aligned = e.device.vram();
    let (aligned, align_s) = align_cmd(&e, &buf, 4, align);
    print_stages("align, cold (includes loading the aligner)", audio, align_cold_s, &first.timings.clone().unwrap_or_default());
    print_stages("align, warm", audio, align_s, &aligned.timings.clone().unwrap_or_default());
    eprintln!("align: {n_words} words in {n_segments} segments, {} placed", aligned.words.iter().flatten().count());
    eprintln!("recognise + align warm: {:.2} s ({:.1}x real time)", warm_s + align_s, audio / (warm_s + align_s));
    eprintln!("VRAM: {}; {}; {}", vram_line("before", vram_before), vram_line("after recognising", vram_loaded), vram_line("after aligning", vram_aligned));
    // Same words twice (the decode is deterministic), and the aligner placed what it was given.
    assert_eq!(cold.words.len(), warm.words.len());
    assert_eq!(aligned.words.len(), n_words);
    assert!(aligned.words.iter().flatten().count() * 10 >= n_words * 9, "the aligner placed under 90% of the words");
    for stage in ["vad", "mel", "encoder", "decode", "dtw"] {
        assert!(warm.timings.as_ref().is_some_and(|t| t.contains_key(stage)), "no `{stage}` timing");
    }
    for stage in ["emission", "viterbi"] {
        assert!(aligned.timings.as_ref().is_some_and(|t| t.contains_key(stage)), "no `{stage}` timing");
    }
    // The first reader against the joined `parity.json` words, copy by copy.
    let reference: Vec<String> = normalise(whisper()["text"].as_str().unwrap()).split_whitespace().map(str::to_string).collect();
    let mut worst = 0.0f64;
    let mut missing_b = Vec::new();
    for (i, copy) in placed.iter().enumerate() {
        let words = copy_words(&warm, copy);
        if copy.reader_b {
            // The second reader is the one the model used to skip.
            if !words.iter().any(|w| w == "tatters") {
                missing_b.push((i, copy.start));
            }
        } else {
            let err = wer(&reference, &words);
            worst = worst.max(err);
            if err > 0.05 {
                eprintln!("copy {i} at {:.0} s: word error rate {err:.3}", copy.start);
            }
        }
    }
    eprintln!(
        "first reader: worst word error rate {worst:.3} over {} copies; second reader missing in {} copies",
        placed.iter().filter(|c| !c.reader_b).count(),
        missing_b.len()
    );
    assert!(missing_b.is_empty(), "the second reader is missing from copies {missing_b:?}");
    assert!(worst <= 0.05, "worst word error rate {worst:.3}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The fixture's LibriSpeech words, normalised the way Whisper writes them
/// ("MISTER" → "mr").
fn librispeech_words() -> Vec<String> {
    let text = parity()["fixtures"]["speech_a.wav"]["text"].as_str().unwrap().to_string();
    normalise(&text).split_whitespace().map(|w| if w == "mister" { "mr".to_string() } else { w.to_string() }).collect()
}

fn words_of(reply: &RecogniseReply) -> Vec<String> {
    let text: Vec<&str> = reply.words.iter().map(|w| w.text.as_str()).collect();
    normalise(&text.join(" ")).split_whitespace().map(str::to_string).collect()
}

/// live: Fast (greedy) against Accurate (beam 5) with large-v3-turbo: the word
/// error against the LibriSpeech transcript on `speech_a`, and on the 20-minute file (the first
/// reader's copies), with the warm time of each. One fixture
/// is 83 words, so the check is loose: Accurate is at most 3 points worse (a broken search is
/// far worse than that). On [`engine`] (the energy voice detector), as an earlier version measured it.
#[test]
#[ignore = "needs the turbo weights, Hollistic closed, and a CUDA build (--features cuda)"]
fn accurate_against_fast_word_error() {
    let Some((e, buf)) = engine() else { return };
    let path = testdata("speech_a.wav").display().to_string();
    let reference = librispeech_words();
    let mut id = 1;
    let mut run = |p: RecogniseParams| {
        id += 1;
        recognise_cmd(&e, &buf, id, p)
    };
    let fast = RecogniseParams { quality: Some(effectcraft_ml_protocol::Quality::Fast), ..params(&path) };
    let accurate = RecogniseParams { quality: Some(effectcraft_ml_protocol::Quality::Accurate), ..params(&path) };
    let _ = run(fast.clone()); // loading
    let (f, fs) = run(fast);
    let (a, as_) = run(accurate);
    let (wf, wa) = (wer(&reference, &words_of(&f)), wer(&reference, &words_of(&a)));
    eprintln!("speech_a ({} words) on {}: Fast WER {wf:.4} in {fs:.2} s, Accurate WER {wa:.4} in {as_:.2} s", reference.len(), e.device.label);
    eprintln!("fast:     {}", words_of(&f).join(" "));
    eprintln!("accurate: {}", words_of(&a).join(" "));
    assert!(wa <= wf + 0.03, "Accurate {wa} against Fast {wf}");
    // The 20-minute file: the first reader's copies.
    let (x, placed) = twenty_minutes();
    let audio = x.len() as f64 / mel::RATE as f64;
    let dir = temp("whisper-accurate");
    let wav = dir.join("twenty.wav");
    std::fs::write(&wav, pcm16_wav(&x, 16_000, 1)).unwrap();
    drop(x);
    let long = wav.display().to_string();
    let mut table = Vec::new();
    for q in [effectcraft_ml_protocol::Quality::Fast, effectcraft_ml_protocol::Quality::Accurate] {
        let (r, secs) = run(RecogniseParams { quality: Some(q), ..params(&long) });
        let (mut errs, mut words) = (0.0, 0usize);
        for copy in placed.iter().filter(|c| !c.reader_b) {
            let w = copy_words(&r, copy);
            errs += wer(&reference, &w) * reference.len() as f64;
            words += reference.len();
        }
        let rate = errs / words.max(1) as f64;
        eprintln!("20 minutes, {}: WER {rate:.4} (first reader), {secs:.2} s ({:.1}x real time)", q.name(), audio / secs.max(1e-9));
        table.push(rate);
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(table[1] <= table[0] + 0.03, "Accurate {} vs Fast {} on the 20-minute file", table[1], table[0]);
}

// -- how often the skipped-speech test decodes ordinary talk again -----------
//
// `skipped_speech_cost_on_ordinary_talk` recognises three long files with the app's default
// (Accurate on CUDA, the neural voice detector) under the current rule and under the rule from
// earlier versions, alternately in one process, and prints the warm time and the leftovers of every
// round of each run.

use std::cell::{Cell, RefCell};

use super::transcribe::RoundCount;

thread_local! {
    /// `skipped_speech` runs [`old_skipped_speech`] on this thread.
    pub(super) static OLD_RULE: Cell<bool> = const { Cell::new(false) };
    /// The round counts of the last recognition on this thread.
    pub(super) static LAST_ROUNDS: RefCell<Vec<RoundCount>> = const { RefCell::new(Vec::new()) };
    /// `skipped_speech` runs the rule (no in-segment word stretched over a cut).
    pub(super) static FIRST_RULE: Cell<bool> = const { Cell::new(false) };
    /// Every gap over `SKIP_GAP` `skipped_speech` met on this thread (fired or not).
    static GAPS: RefCell<Vec<Gap>> = const { RefCell::new(Vec::new()) };
}

/// One gap over `SKIP_GAP` before a word (stream seconds): the end of the words
/// before it, the word, where it is (`first` of a segment, after a `lone` word, `in-segment`), and
/// the voice detector's cuts between `prev` and the word's end.
#[derive(Clone, Debug)]
struct Gap {
    prev: f64,
    start: f64,
    end: f64,
    kind: &'static str,
    cuts: Vec<f64>,
}

/// `skipped_speech`'s hook: records a gap (see [`Gap`]).
pub(super) fn note_gap(prev: f64, start: f64, end: f64, kind: &'static str, cuts: &[f64]) {
    let cuts = cuts.iter().copied().filter(|c| *c > prev && *c < end).collect();
    GAPS.with(|g| g.borrow_mut().push(Gap { prev, start, end, kind, cuts }));
}

/// `skipped_speech` as it was in earlier versions (`31796452^`): only the gap before a
/// segment's first word counts, and the skipped stretch ends where that word starts.
pub(super) fn old_skipped_speech(subs: &mut Vec<SubSegment>, time_offset: f64, window_end: f64, single_ending: bool) -> Option<transcribe::Skip> {
    let mut prev = time_offset;
    let mut any = false;
    for k in 0..subs.len() {
        let first = subs.get(k).and_then(|s| s.words.first()).map(|w| w.start);
        if let Some(f) = first
            && f - prev > transcribe::SKIP_GAP
        {
            subs.truncate(k);
            return Some(transcribe::Skip { resume: prev, until: Some(f) });
        }
        if let Some(e) = subs.get(k).and_then(|s| s.words.last()).map(|w| w.end) {
            prev = e;
            any = true;
        }
    }
    (any && single_ending && prev > time_offset && window_end - prev > transcribe::EARLY_STOP).then_some(transcribe::Skip { resume: prev, until: None })
}

/// The measurement's switch reaches `skipped_speech`, on this thread only: the
/// misplaced "Mr." is a skip under the current rule and only an early stop under the old one.
#[test]
fn the_old_rule_can_be_measured_against() {
    let words = || vec![sub(&[(80.00, 80.62), (82.28, 82.56), (82.56, 82.76)])];
    let now = skipped_speech(&mut words(), 79.16, 103.82, true, &[81.6]);
    OLD_RULE.with(|r| r.set(true));
    let before = skipped_speech(&mut words(), 79.16, 103.82, true, &[81.6]);
    let elsewhere = std::thread::spawn(move || skipped_speech(&mut words(), 79.16, 103.82, true, &[81.6])).join().unwrap();
    OLD_RULE.with(|r| r.set(false));
    assert_eq!(now, Some(transcribe::Skip { resume: 79.16, until: Some(81.6) }));
    assert_eq!(before, Some(transcribe::Skip { resume: 82.76, until: None }));
    assert_eq!(elsewhere, now);
}

/// A two-pole resonator at `f` Hz with bandwidth `bw` Hz, run over `x` (16 kHz).
fn resonate(x: &[f64], f: f64, bw: f64) -> Vec<f64> {
    let rate = mel::RATE as f64;
    let r = (-std::f64::consts::PI * bw / rate).exp();
    let (a1, a2) = (2.0 * r * (std::f64::consts::TAU * f / rate).cos(), -r * r);
    let (mut y1, mut y2) = (0.0, 0.0);
    x.iter()
        .map(|v| {
            let y = v + a1 * y1 + a2 * y2;
            (y2, y1) = (y1, y);
            y
        })
        .collect()
}

/// A voiced sound `seconds` long: glottal pulses from `f0` (falling 10 %) through
/// `formants` (Hz, bandwidth) with a little breath, faded in and out, at `rms`.
fn voiced(rng: &mut Seeded, seconds: f64, f0: f64, formants: &[(f64, f64)], rms: f64) -> Vec<f64> {
    let rate = mel::RATE as f64;
    let n = ((seconds * rate) as usize).max(2);
    let mut phase = 0.0;
    let src: Vec<f64> = (0..n)
        .map(|i| {
            phase += f0 * (1.0 - 0.1 * i as f64 / n as f64) / rate;
            let pulse = if phase >= 1.0 {
                phase -= 1.0;
                1.0
            } else {
                0.0
            };
            pulse + 0.05 * (rng.unit() - 0.5)
        })
        .collect();
    let mut y = vec![0.0; n];
    for &(f, bw) in formants {
        y.iter_mut().zip(resonate(&src, f, bw)).for_each(|(o, v)| *o += v);
    }
    let mean = y.iter().sum::<f64>() / n as f64;
    let fade = 0.04 * rate;
    for (i, v) in y.iter_mut().enumerate() {
        let g = (i.min(n - 1 - i) as f64 / fade).min(1.0);
        *v = (*v - mean) * (0.5 - 0.5 * (std::f64::consts::PI * g).cos());
    }
    let r = (y.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt().max(1e-12);
    y.iter_mut().for_each(|v| *v *= rms / r);
    y
}

/// The kinds of wordless sound put between words.
#[derive(Clone, Copy, Debug)]
enum Filler {
    /// A short "uh" (0.3-0.8 s).
    Short,
    /// A drawn-out "uhh … um" (1.6-2.8 s): long enough to look like skipped speech.
    Long,
    /// A laugh (1-2.5 s of "ha" bursts).
    Laugh,
}

/// One filler of `kind` at about `rms`.
fn filler(rng: &mut Seeded, kind: Filler, rms: f64) -> Vec<f32> {
    let uh = [(640.0, 80.0), (1190.0, 90.0), (2390.0, 120.0)];
    let m = [(280.0, 60.0), (1000.0, 200.0), (2200.0, 250.0)];
    let f0 = 100.0 + 30.0 * rng.unit();
    let mut x = Vec::new();
    match kind {
        Filler::Short => {
            let seconds = 0.3 + 0.5 * rng.unit();
            x.extend(voiced(rng, seconds, f0, &uh, rms));
        }
        Filler::Long => {
            let total = 1.6 + 1.2 * rng.unit();
            x.extend(voiced(rng, 0.55 * total, f0, &uh, rms));
            x.extend(std::iter::repeat_n(0.0, (0.15 * mel::RATE as f64) as usize));
            x.extend(voiced(rng, 0.2 * total, f0 * 0.95, &uh, rms));
            x.extend(voiced(rng, 0.25 * total - 0.15, f0 * 0.9, &m, rms * 0.7));
        }
        Filler::Laugh => {
            let bursts = 4 + (rng.unit() * 6.0) as usize;
            for _ in 0..bursts {
                x.extend(voiced(rng, 0.12, f0 * 1.7, &[(800.0, 100.0), (1300.0, 120.0), (2600.0, 160.0)], rms));
                x.extend((0..(0.1 * mel::RATE as f64) as usize).map(|_| 0.3 * rms * (rng.unit() - 0.5) * 3.4));
            }
        }
    }
    x.into_iter().map(|v| v as f32).collect()
}

/// The middle of every pause of at least 80 ms in `x` (sample index): 10 ms frames
/// under a tenth of the loudest frame's RMS, more than 0.5 s from either end. And the RMS of the
/// frames above that (the voice's level).
fn pauses(x: &[f32]) -> (Vec<usize>, f64) {
    let frame = mel::RATE / 100;
    let rms: Vec<f64> = x.chunks(frame).map(|c| (c.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / c.len() as f64).sqrt()).collect();
    let loud = rms.iter().copied().fold(0.0, f64::max);
    let quiet = |r: f64| r < 0.1 * loud;
    let voiced: Vec<f64> = rms.iter().copied().filter(|r| !quiet(*r)).collect();
    let level = (voiced.iter().map(|r| r * r).sum::<f64>() / voiced.len().max(1) as f64).sqrt();
    let mut out = Vec::new();
    let mut run = None;
    for (i, r) in rms.iter().enumerate() {
        match (quiet(*r), run) {
            (true, None) => run = Some(i),
            (false, Some(s)) => {
                if i - s >= 8 && s >= 50 && i + 50 <= rms.len() {
                    out.push((s + i) / 2 * frame);
                }
                run = None;
            }
            _ => {}
        }
    }
    (out, level)
}

/// About five minutes of talk with fillers: the two fixtures alternated after
/// 0.5-2 s of silence, with a filler in about half of each copy's pauses (a short "uh" half the
/// time, else a long "uhh … um" or a laugh). The audio, the copies and the fillers placed.
fn filler_talk() -> (Vec<f32>, Vec<Placed>, usize) {
    let rate = mel::RATE as f64;
    let mut rng = Seeded(0x2220_f111_e125);
    let fixtures = [clip("speech_a.wav"), clip("speech_b.wav")];
    let cut: Vec<(Vec<usize>, f64)> = fixtures.iter().map(|f| pauses(f)).collect();
    let (mut x, mut placed, mut fillers) = (Vec::new(), Vec::new(), 0usize);
    while (x.len() as f64) < 300.0 * rate {
        for (k, (copy, (at, level))) in fixtures.iter().zip(&cut).enumerate() {
            x.extend(std::iter::repeat_n(0.0, ((0.5 + 1.5 * rng.unit()) * rate) as usize));
            let start = x.len() as f64 / rate;
            let mut from = 0usize;
            for &a in at {
                if rng.unit() < 0.5 {
                    continue;
                }
                x.extend_from_slice(copy.get(from..a).unwrap_or(&[]));
                let u = rng.unit();
                let kind = if u < 0.5 {
                    Filler::Short
                } else if u < 0.75 {
                    Filler::Long
                } else {
                    Filler::Laugh
                };
                x.extend(filler(&mut rng, kind, 0.8 * level));
                fillers += 1;
                from = a;
            }
            x.extend_from_slice(copy.get(from..).unwrap_or(&[]));
            placed.push(Placed { reader_b: k == 1, start, end: x.len() as f64 / rate });
        }
    }
    (x, placed, fillers)
}

/// About five minutes of talk over a music bed: the two fixtures alternated after
/// 1-4 s of the bed alone, and under everything a chord every 2 s (a triad of three harmonics,
/// peaking at -20 dBFS, decaying) over quiet pink noise.
fn music_bed_talk() -> (Vec<f32>, Vec<Placed>) {
    let rate = mel::RATE as f64;
    let mut rng = Seeded(0x2220_bed0_7a1c);
    let (a, b) = (clip("speech_a.wav"), clip("speech_b.wav"));
    let (mut x, mut placed) = (Vec::new(), Vec::new());
    while (x.len() as f64) < 300.0 * rate {
        for (reader_b, copy) in [(false, &a), (true, &b)] {
            x.extend(std::iter::repeat_n(0.0, ((1.0 + 3.0 * rng.unit()) * rate) as usize));
            let start = x.len() as f64 / rate;
            x.extend_from_slice(copy);
            placed.push(Placed { reader_b, start, end: x.len() as f64 / rate });
        }
    }
    let roots = [196.0, 220.0, 246.94, 261.63, 293.66, 329.63];
    let chord = (2.0 * rate) as usize;
    let noise = pink_noise(&mut rng, x.len());
    for (c, part) in x.chunks_mut(chord).enumerate() {
        let root = roots.get((rng.unit() * roots.len() as f64) as usize).copied().unwrap_or(220.0);
        let bed: Vec<f64> = (0..part.len())
            .map(|i| {
                let t = i as f64 / rate;
                let env = (t / 0.02).min(1.0) * (-t / 1.5).exp();
                let tone: f64 = [1.0, 1.26, 1.498]
                    .iter()
                    .flat_map(|n| (1..=3).map(move |h| (std::f64::consts::TAU * root * n * f64::from(h) * t).sin() / f64::from(h)))
                    .sum();
                env * tone
            })
            .collect();
        let peak = bed.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-9);
        for (i, (v, s)) in part.iter_mut().zip(bed).enumerate() {
            *v += (0.1 * s / peak) as f32 + 0.3 * noise.get(c * chord + i).copied().unwrap_or(0.0);
        }
    }
    (x, placed)
}

/// One line per round: pieces, skips, early stops, recoveries that kept no words.
fn rounds_line(counts: &[RoundCount]) -> String {
    counts.iter().enumerate().map(|(k, c)| format!("r{} {}p {}s {}e {}x", k + 1, c.pieces, c.skips, c.early, c.empty_recoveries)).collect::<Vec<_>>().join(", ")
}

/// The rule the live A/B measures against the current one.
#[derive(Clone, Copy, PartialEq)]
enum Alt {
    /// The rule from earlier versions.
    Before3394,
    /// The current rule without an in-segment word stretched over a cut.
    Rule2220,
}

impl Alt {
    fn set(self, on: bool) {
        match self {
            Alt::Before3394 => OLD_RULE.with(|r| r.set(on)),
            Alt::Rule2220 => FIRST_RULE.with(|r| r.set(on)),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Alt::Before3394 => "before 3394",
            Alt::Rule2220 => "2220 rule  ",
        }
    }
}

/// The gaps over `SKIP_GAP` of one run, one line each (the cuts inside them).
fn gaps_lines(gaps: &[Gap]) -> String {
    gaps.iter()
        .map(|g| {
            let cuts: Vec<String> = g.cuts.iter().map(|c| format!("{c:.2}")).collect();
            format!("    {:10} prev {:8.2}, word {:8.2}-{:8.2} ({:.2} s), cuts [{}]", g.kind, g.prev, g.start, g.end, g.end - g.start, cuts.join(", "))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The words of `a` missing from `b` and of `b` missing from `a` (a multiset diff
/// of the normalised words), for a clip without a reference.
fn word_diff(a: &RecogniseReply, b: &RecogniseReply) -> (Vec<String>, Vec<String>) {
    let (wa, wb) = (words_of(a), words_of(b));
    let minus = |x: &[String], y: &[String]| {
        let mut y = y.to_vec();
        x.iter()
            .filter(|w| match y.iter().position(|v| v == *w) {
                Some(k) => {
                    y.swap_remove(k);
                    false
                }
                None => true,
            })
            .cloned()
            .collect::<Vec<_>>()
    };
    (minus(&wa, &wb), minus(&wb, &wa))
}

/// `x` recognised warm under the current rule and the one in earlier versions, three runs
/// each (in the order new, old, old, new, new, old); prints every run and the medians.
fn measure_rules(e: &Engine, buf: &Buf, name: &str, x: &[f32], placed: &[Placed], id: &mut u64) {
    measure_against(e, buf, name, x, placed, id, Alt::Before3394);
}

/// [`measure_rules`] against `alt`; for [`Alt::Rule2220`] also the gaps over
/// `SKIP_GAP` of the first run under each rule (with the cuts inside them) and the words in which
/// the two rules' transcripts differ.
fn measure_against(e: &Engine, buf: &Buf, name: &str, x: &[f32], placed: &[Placed], id: &mut u64, alt: Alt) {
    let dir = temp(&format!("whisper-2220-{}", name.replace(' ', "-")));
    let wav = dir.join("talk.wav");
    std::fs::write(&wav, pcm16_wav(x, 16_000, 1)).unwrap();
    let audio = x.len() as f64 / mel::RATE as f64;
    let p = params(&wav.display().to_string());
    let mut run = |before: bool| {
        *id += 1;
        alt.set(before);
        GAPS.with(|g| g.borrow_mut().clear());
        let (r, secs) = recognise_cmd(e, buf, *id, p.clone());
        alt.set(false);
        (r, secs, LAST_ROUNDS.with(|c| c.take()), GAPS.with(|g| g.take()))
    };
    let (warm, _, _, _) = run(false);
    eprintln!("{name}: {audio:.0} s, {:.0} s of it speech, {} copies, {}", warm.speech, placed.len(), warm.engine);
    let reference: Vec<String> = normalise(whisper()["text"].as_str().unwrap()).split_whitespace().map(str::to_string).collect();
    let mut table: [Vec<(f64, u32)>; 2] = [Vec::new(), Vec::new()];
    let mut firsts: [Option<RecogniseReply>; 2] = [None, None];
    for before in [false, true, true, false, false, true] {
        let (r, secs, counts, gaps) = run(before);
        let missing_b = placed.iter().filter(|c| c.reader_b && !copy_words(&r, c).iter().any(|w| w == "tatters")).count();
        let a: Vec<&Placed> = placed.iter().filter(|c| !c.reader_b).collect();
        let wer_a = a.iter().map(|c| wer(&reference, &copy_words(&r, c))).sum::<f64>() / a.len().max(1) as f64;
        let leftovers: u32 = counts.iter().map(|c| c.skips + c.early).sum();
        let label = if before { alt.label() } else { "current    " };
        eprintln!(
            "  {label}: {secs:6.2} s, {} words, second reader missing in {missing_b}, first reader WER {wer_a:.4}; {}",
            r.words.len(),
            rounds_line(&counts)
        );
        if let Some(t) = table.get_mut(usize::from(before)) {
            t.push((secs, leftovers));
        }
        if alt == Alt::Rule2220
            && let Some(f @ None) = firsts.get_mut(usize::from(before))
        {
            eprintln!("  gaps over {} s ({label}):\n{}", transcribe::SKIP_GAP, gaps_lines(&gaps));
            *f = Some(r);
        }
    }
    if let [Some(now), Some(other)] = &firsts {
        let (only_now, only_other) = word_diff(now, other);
        eprintln!("  words only under the current rule: {only_now:?}\n  words only under 2220's rule: {only_other:?}");
    }
    let median = |v: &[(f64, u32)]| {
        let mut s: Vec<f64> = v.iter().map(|t| t.0).collect();
        s.sort_by(f64::total_cmp);
        s.get(s.len() / 2).copied().unwrap_or(0.0)
    };
    let (now, old) = (median(&table[0]), median(&table[1]));
    let per_minute = |v: &[(f64, u32)]| v.iter().map(|t| f64::from(t.1)).sum::<f64>() / v.len().max(1) as f64 * 60.0 / warm.speech.max(1e-9);
    eprintln!(
        "{name}: median warm {now:.2} s current vs {old:.2} s {} ({:+.1} %); leftovers (skips + early stops) per minute of speech {:.2} vs {:.2}",
        alt.label().trim(),
        100.0 * (now - old) / old.max(1e-9),
        per_minute(&table[0]),
        per_minute(&table[1])
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// live: how much the wider skipped-speech test costs on ordinary talk (the
/// 20-minute file, talk over a music bed, talk with fillers and laughs), against the rule from
/// earlier versions. Prints the numbers for the package's Written section; checks nothing but the run.
#[test]
#[ignore = "needs the turbo weights, the neural voice detector, Hollistic closed and a CUDA build (--features cuda)"]
fn skipped_speech_cost_on_ordinary_talk() {
    let Some((e, buf, vad)) = app_engine() else { return };
    eprintln!("voice detector {vad}; device {}", e.device.label);
    let mut id = 2220;
    let (x, placed) = twenty_minutes();
    measure_rules(&e, &buf, "20 minutes", &x, &placed, &mut id);
    let (x, placed) = music_bed_talk();
    measure_rules(&e, &buf, "music bed", &x, &placed, &mut id);
    let (x, placed, fillers) = filler_talk();
    eprintln!("filler talk: {fillers} fillers");
    measure_rules(&e, &buf, "fillers", &x, &placed, &mut id);
}

/// The review's synthetic skip: the next voice's head misplaced as two words,
/// the second stretched over the left-out stretch, with a cut inside it.
fn stretched_head() -> Vec<SubSegment> {
    vec![sub(&[(80.0, 80.3), (80.35, 84.0), (84.1, 84.5), (84.6, 85.0)])]
}

/// [`stretched_head`] (the review's synthetic case): the cut inside the
/// stretch shows the skip, and the stretch is decoded on its own. Without a cut there (a filler in running speech: the
/// three live shapes had none), or with the only cut in the pause after the word before it or past
/// the stretch, it stays an early stop.
#[test]
fn an_in_segment_word_stretched_over_a_cut_shows_the_skip() {
    let early = Some(transcribe::Skip { resume: 85.0, until: None });
    let mut subs = stretched_head();
    assert_eq!(skipped_speech(&mut subs, 79.16, 103.82, true, &[81.6]), Some(transcribe::Skip { resume: 79.16, until: Some(81.6) }));
    assert!(subs.is_empty());
    for cuts in [&[][..], &[80.5], &[83.5], &[90.0]] {
        let mut subs = stretched_head();
        assert_eq!(skipped_speech(&mut subs, 79.16, 103.82, true, cuts), early, "cuts {cuts:?}");
        assert_eq!(subs.len(), 1);
    }
    // A plain gap with a cut (the word after it not stretched) stays an
    // early stop, as before.
    let mut subs = vec![sub(&[(80.0, 80.3), (80.35, 80.6), (83.0, 84.0), (84.1, 84.5), (84.6, 85.0)])];
    assert_eq!(skipped_speech(&mut subs, 79.16, 103.82, true, &[81.6]), early);
    assert_eq!(subs.len(), 1);
    // In a later segment: the segments from the stretched word's on are dropped, and the stretch
    // starts after the words before it.
    let mut subs = vec![sub(&[(70.0, 70.4), (70.5, 71.0)]), sub(&[(71.2, 71.5), (71.55, 75.2), (75.3, 75.7)])];
    assert_eq!(skipped_speech(&mut subs, 69.0, 99.0, true, &[73.0]), Some(transcribe::Skip { resume: 71.0, until: Some(73.0) }));
    assert_eq!(subs.len(), 1);
}

/// The measurement's switch reaches `skipped_speech`, on this thread only: the
/// synthetic stretched head is decoded on its own under the current rule and only an early stop
/// under the earlier one.
#[test]
fn the_first_rule_can_be_measured_against() {
    let now = skipped_speech(&mut stretched_head(), 79.16, 103.82, true, &[81.6]);
    FIRST_RULE.with(|r| r.set(true));
    let before = skipped_speech(&mut stretched_head(), 79.16, 103.82, true, &[81.6]);
    let elsewhere = std::thread::spawn(|| skipped_speech(&mut stretched_head(), 79.16, 103.82, true, &[81.6])).join().unwrap();
    FIRST_RULE.with(|r| r.set(false));
    assert_eq!(now, Some(transcribe::Skip { resume: 79.16, until: Some(81.6) }));
    assert_eq!(before, Some(transcribe::Skip { resume: 85.0, until: None }));
    assert_eq!(elsewhere, now);
}

/// live: the current rule against the one without an in-segment word stretched over
/// a voice detector cut, on talk with fillers (with every gap over `SKIP_GAP` and its cuts),
/// the 20-minute file, the music bed, and the 16 kHz WAV clips of natural speech named in
/// `EFFECTCRAFT_NATURAL_SPEECH` (`;`-separated; none: skipped). Prints the numbers for the
/// package's Written section; checks nothing but the run.
#[test]
#[ignore = "needs the turbo weights, the neural voice detector, Hollistic closed and a CUDA build (--features cuda)"]
fn skipped_speech_cut_rule_on_ordinary_talk() {
    let Some((e, buf, vad)) = app_engine() else { return };
    eprintln!("voice detector {vad}; device {}", e.device.label);
    let mut id = 2236;
    let (x, placed, fillers) = filler_talk();
    eprintln!("filler talk: {fillers} fillers");
    measure_against(&e, &buf, "fillers", &x, &placed, &mut id, Alt::Rule2220);
    for path in std::env::var("EFFECTCRAFT_NATURAL_SPEECH").unwrap_or_default().split(';').filter(|p| !p.trim().is_empty()) {
        let x = crate::audio::load(std::path::Path::new(path.trim()), None, None).unwrap();
        let name = std::path::Path::new(path.trim()).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        measure_against(&e, &buf, &name, &x, &[], &mut id, Alt::Rule2220);
    }
    let (x, placed) = twenty_minutes();
    measure_against(&e, &buf, "20 minutes", &x, &placed, &mut id, Alt::Rule2220);
    let (x, placed) = music_bed_talk();
    measure_against(&e, &buf, "music bed", &x, &placed, &mut id, Alt::Rule2220);
}

// -- the decoder's rules, greedy pick and cache on the device -------------------

use candle_core::Tensor;

use super::rules::{RuleTokens, Rules};

/// Synthetic token ids shaped like Whisper's (text, end of text, specials, then 1501
/// timestamps), so the rule tests run without the tokenizer file.
fn synthetic_tokens() -> RuleTokens {
    RuleTokens { eot: 400, no_timestamps: 403, timestamp_begin: 404, blank: vec![220] }
}

const SYNTHETIC_VOCAB: usize = 404 + 1501;

fn synthetic_suppress() -> Vec<u32> {
    vec![1, 5, 77, 300, 401, 402]
}

/// Uniform in `[0, n)`.
fn below(rng: &mut decode::Rng, n: usize) -> usize {
    ((rng.next_f64() * n as f64) as usize).min(n.saturating_sub(1))
}

/// A standard normal sample (Box-Muller).
fn normal(rng: &mut decode::Rng) -> f32 {
    let u = rng.next_f64().max(1e-12);
    let v = rng.next_f64();
    ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
}

/// A random logit row: text tokens shifted by a random bias (so the timestamp-mass rule fires on
/// some rows and not on others), every fourth row on a bf16-like 1/8 grid (ties), every tenth
/// with a few positions already `−∞`.
fn random_row(rng: &mut decode::Rng, vocab: usize, tb: usize, i: usize) -> Vec<f32> {
    let bias = -4.0 + 14.0 * rng.next_f64() as f32;
    let mut row: Vec<f32> = (0..vocab).map(|j| 2.0 * normal(rng) + if j < tb { bias } else { 0.0 }).collect();
    if i.is_multiple_of(4) {
        for v in &mut row {
            *v = (*v * 8.0).round() / 8.0;
        }
    }
    if i.is_multiple_of(10) {
        for _ in 0..20 {
            let j = below(rng, vocab);
            row[j] = f32::NEG_INFINITY;
        }
    }
    row
}

/// The tokens sampled so far: empty (the first step) on every fourth row, else up to five text
/// tokens and timestamps (pairs and lone timestamps included).
fn random_history(rng: &mut decode::Rng, t: &RuleTokens, vocab: usize, i: usize) -> Vec<u32> {
    if i.is_multiple_of(4) {
        return Vec::new();
    }
    let tb = t.timestamp_begin as usize;
    let len = 1 + below(rng, 5);
    (0..len).map(|_| if rng.next_f64() < 0.5 { (tb + below(rng, vocab - tb)) as u32 } else { below(rng, t.eot as usize) as u32 }).collect()
}

#[test]
fn device_rules_match_host_rules() {
    let dev = Device::Cpu;
    let mut sets = vec![(synthetic_tokens(), SYNTHETIC_VOCAB, synthetic_suppress(), 2000usize)];
    if let Some(tok) = tokenizer() {
        sets.push((RuleTokens::of(tok), tok.timestamp_begin as usize + 1501, tok.suppressed(false), 200));
    }
    let mut rng = decode::Rng::new(0x0750);
    let (mut fired, mut held) = (0usize, 0usize);
    for (tokens, vocab, suppress, rows) in sets {
        let tb = tokens.timestamp_begin as usize;
        for without_timestamps in [false, true] {
            let opts = decode::Options { suppress: suppress.clone(), without_timestamps, fallback: true };
            let rules = Rules::new(tokens.clone(), &opts, vocab, &dev).unwrap();
            for i in 0..rows {
                let row = random_row(&mut rng, vocab, tb, i);
                let sampled = random_history(&mut rng, &tokens, vocab, i);
                if !without_timestamps {
                    let mut indexed = row.clone();
                    decode::apply_index_rules(&mut indexed, &sampled, &tokens, &opts);
                    if decode::timestamp_mass_wins(&indexed, tb) {
                        fired += 1;
                    } else {
                        held += 1;
                    }
                }
                let mut want = row.clone();
                decode::apply_rules(&mut want, &sampled, &tokens, &opts);
                let got = rules.mask(&Tensor::from_vec(row, vocab, &dev).unwrap(), &sampled).unwrap().to_vec1::<f32>().unwrap();
                assert_eq!(got.len(), want.len());
                for (j, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(g.to_bits(), w.to_bits(), "row {i}, token {j} after {sampled:?} (without timestamps: {without_timestamps}): {g} vs {w}");
                }
            }
        }
    }
    eprintln!("timestamp-mass rule fired on {fired} rows, held on {held}");
    assert!(fired >= 100 && held >= 100, "the timestamp-mass rule fired {fired} times and held {held} times");
}

#[test]
fn device_greedy_matches_host() {
    let dev = Device::Cpu;
    let tokens = synthetic_tokens();
    let tb = tokens.timestamp_begin as usize;
    let opts = decode::Options { suppress: synthetic_suppress(), without_timestamps: false, fallback: true };
    let rules = Rules::new(tokens, &opts, SYNTHETIC_VOCAB, &dev).unwrap();
    let mut rng = decode::Rng::new(0x9eed);
    let mut unused = decode::Rng::new(1);
    let no_speech = 402u32;
    // The host works in f64 throughout; the device takes `x − max` in f32 as the host does and
    // the rest in f64, so this is far looser than needed.
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-6 * b.abs().max(1e-6);
    for i in 0..2000 {
        let mut row = random_row(&mut rng, SYNTHETIC_VOCAB, tb, i);
        if i.is_multiple_of(97) {
            // Nothing left, or a single token left.
            row.iter_mut().for_each(|v| *v = f32::NEG_INFINITY);
            if i.is_multiple_of(2) {
                row[below(&mut rng, SYNTHETIC_VOCAB)] = 3.0;
            }
        }
        let sot = random_row(&mut rng, SYNTHETIC_VOCAB, tb, i + 1);
        let want = decode::pick(&row, 0.0, &mut unused);
        let want_lp = model::log_softmax(&row)[want as usize];
        let want_ns = model::softmax(&sot)[no_speech as usize];
        let t = |r: &[f32]| Tensor::from_vec(r.to_vec(), r.len(), &dev).unwrap();
        let sot_t = t(&sot);
        let g = rules.greedy(&t(&row), Some((&sot_t, no_speech))).unwrap();
        assert_eq!(g.token, want, "row {i}");
        if want_lp.is_finite() {
            assert!(close(g.logprob, want_lp), "row {i}: log-probability {} vs {want_lp}", g.logprob);
        } else {
            assert_eq!(g.logprob, want_lp, "row {i}");
        }
        let ns = g.no_speech_prob.unwrap();
        assert!(close(ns, want_ns), "row {i}: no-speech probability {ns} vs {want_ns}");
        // Without a no-speech row, nothing; with a token outside the row, zero (as the host).
        assert_eq!(rules.greedy(&t(&row), None).unwrap().no_speech_prob, None);
        if i == 0 {
            assert_eq!(rules.greedy(&t(&row), Some((&sot_t, SYNTHETIC_VOCAB as u32))).unwrap().no_speech_prob, Some(0.0));
        }
    }
}

/// A two-layer, one-head decoder with random weights over `vocab` tokens and `text_ctx`
/// positions, and the cross-attention of a random 12-frame "window".
fn tiny_network(vocab: usize, text_ctx: usize) -> (model::Whisper, model::CrossKv) {
    let d = model::HEAD_DIM;
    let dims = model::Dims { n_mels: 8, d_model: d, n_heads: 1, encoder_layers: 1, decoder_layers: 2, vocab, audio_ctx: 12, text_ctx };
    let m = model::Whisper::random(dims, 0x0750, &Device::Cpu).unwrap();
    let mut rng = decode::Rng::new(12);
    let audio: Vec<f32> = (0..12 * d).map(|_| normal(&mut rng)).collect();
    let cross = m.decoder.cross_kv(&Tensor::from_vec(audio, (12, d), &Device::Cpu).unwrap()).unwrap();
    (m, cross)
}

/// Hidden states of `tokens` fed in pieces of `sizes` (the rest one at a time) through one cache.
fn hidden_in_pieces(m: &model::Whisper, cross: &model::CrossKv, tokens: &[u32], sizes: &[usize]) -> Vec<Vec<f32>> {
    let mut cache = model::Cache::default();
    let mut rows = Vec::new();
    let mut at = 0;
    let mut sizes = sizes.iter().copied();
    while at < tokens.len() {
        let n = sizes.next().unwrap_or(1).min(tokens.len() - at);
        let out = m.decoder.forward(&tokens[at..at + n], cross, &mut cache, &[]).unwrap();
        rows.extend(out.hidden.to_vec2::<f32>().unwrap());
        at += n;
        assert_eq!(cache.len, at);
    }
    rows
}

#[test]
fn prealloc_cache_matches_one_shot() {
    let (m, cross) = tiny_network(600, 64);
    let mut rng = decode::Rng::new(40);
    let tokens: Vec<u32> = (0..44).map(|_| below(&mut rng, 600) as u32).collect();
    // The whole sequence at once (the causal mask, nothing cached before) is the reference.
    let reference = hidden_in_pieces(&m, &cross, &tokens, &[tokens.len()]);
    for sizes in [&[4][..], &[4, 3, 3, 5], &[1]] {
        let got = hidden_in_pieces(&m, &cross, &tokens, sizes);
        assert_eq!(got.len(), reference.len());
        let worst = got.iter().flatten().zip(reference.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst <= 1e-5, "pieces {sizes:?}: hidden states differ by {worst}");
    }
}

#[test]
fn the_decoder_context_still_overflows() {
    let (m, cross) = tiny_network(600, 16);
    let mut cache = model::Cache::default();
    m.decoder.forward(&[1; 10], &cross, &mut cache, &[]).unwrap();
    for _ in 0..6 {
        m.decoder.forward(&[2], &cross, &mut cache, &[]).unwrap();
    }
    assert_eq!(cache.len, 16);
    let e = m.decoder.forward(&[3], &cross, &mut cache, &[]).err().expect("a token past the context");
    assert!(e.to_string().contains("exceed the context"), "{e}");
    assert_eq!(cache.len, 16);
    let e = m.decoder.forward(&[1; 17], &cross, &mut model::Cache::default(), &[]).err().expect("a prompt past the context");
    assert!(e.to_string().contains("exceed the context"), "{e}");
}

/// What the decode tests over the tiny network share.
struct TinyDecode {
    m: model::Whisper,
    cross: model::CrossKv,
    prompt: Vec<u32>,
    sot_index: usize,
    opts: decode::Options,
    rules: Rules,
    _engine: Arc<Engine>,
    job: Arc<crate::engine::Job>,
}

/// The tiny network over the real tokenizer's vocabulary, its prompt and a job.
fn tiny_decode(tok: &tokenizer::Tokenizer) -> TinyDecode {
    let vocab = tok.timestamp_begin as usize + 1501;
    let (m, cross) = tiny_network(vocab, 448);
    let (prompt, sot_index) = decode::prompt(tok, tok.language("en").unwrap(), "", false, 448);
    let opts = decode::Options { suppress: tok.suppressed(false), without_timestamps: false, fallback: true };
    let rules = Rules::new(RuleTokens::of(tok), &opts, vocab, &Device::Cpu).unwrap();
    let (engine, _buf) = crate::testutil::engine(Config::default(), vec![]);
    let job = engine.register(1).unwrap();
    TinyDecode { m, cross, prompt, sot_index, opts, rules, _engine: engine, job }
}

#[test]
fn greedy_decode_matches_the_host_loop() {
    let Some(tok) = tokenizer() else { return };
    let s = tiny_decode(tok);
    let mut rng = decode::Rng::new(3);
    let d = decode::decode_once(&s.m, &s.cross, tok, &s.prompt, s.sot_index, &s.opts, &s.rules, 0.0, &mut rng, &s.job).unwrap();
    // The decode as it ran in earlier versions: every row copied down, the rules and the pick on the host.
    let text_ctx = s.m.dims.text_ctx;
    let sample_len = (text_ctx / 2).min(text_ctx - s.prompt.len());
    let mut cache = model::Cache::default();
    let (mut sampled, mut sum, mut no_speech) = (Vec::new(), 0f64, 0f64);
    let mut input = s.prompt.clone();
    loop {
        let out = s.m.decoder.forward(&input, &s.cross, &mut cache, &[]).unwrap();
        if sampled.is_empty() {
            let at_sot = s.m.decoder.logits(&out.hidden.narrow(0, s.sot_index, 1).unwrap()).unwrap();
            no_speech = model::softmax(&model::row(&at_sot, 0).unwrap())[tok.no_speech as usize];
        }
        let logits = s.m.decoder.logits(&out.hidden.narrow(0, input.len() - 1, 1).unwrap()).unwrap();
        let mut row = model::row(&logits, 0).unwrap();
        decode::apply_rules(&mut row, &sampled, &s.rules.tokens, &s.opts);
        let next = decode::pick(&row, 0.0, &mut rng);
        sum += model::log_softmax(&row)[next as usize];
        if next == tok.eot {
            break;
        }
        sampled.push(next);
        if sampled.len() >= sample_len || cache.len >= text_ctx {
            break;
        }
        input = vec![next];
    }
    assert_eq!(d.tokens, sampled);
    let avg = sum / (sampled.len() + 1) as f64;
    assert!((d.avg_logprob - avg).abs() <= 1e-6 * avg.abs().max(1e-6), "average log-probability {} vs {avg}", d.avg_logprob);
    assert!((d.no_speech_prob - no_speech).abs() <= 1e-6 * no_speech.max(1e-6), "no-speech probability {} vs {no_speech}", d.no_speech_prob);
}

#[test]
fn fallback_sampling_is_deterministic() {
    let Some(tok) = tokenizer() else { return };
    let s = tiny_decode(tok);
    let run =
        |seed: u64| decode::decode_once(&s.m, &s.cross, tok, &s.prompt, s.sot_index, &s.opts, &s.rules, 0.4, &mut decode::Rng::new(seed), &s.job).unwrap();
    let (a, b) = (run(7), run(7));
    assert!(!a.tokens.is_empty());
    assert_eq!(a.tokens, b.tokens);
    assert_eq!(a.avg_logprob.to_bits(), b.avg_logprob.to_bits());
    assert_eq!(a.no_speech_prob.to_bits(), b.no_speech_prob.to_bits());
}

// -- batched decoding in rounds --------------------------------------------------

/// A tokenizer over the synthetic ids (text `w0` … `w394`, the specials around
/// [`synthetic_tokens`]' end of text, no timestamp names), so the decode tests run without the
/// tokenizer file.
fn synthetic_tokenizer() -> tokenizer::Tokenizer {
    let mut vocab = serde_json::Map::new();
    for i in 0..395u32 {
        vocab.insert(format!("w{i}"), serde_json::json!(i));
    }
    for (name, id) in [
        ("<unk>", 395),
        ("<|startofprev|>", 396),
        ("<|startoflm|>", 397),
        ("<|transcribe|>", 398),
        ("<|translate|>", 399),
        ("<|endoftext|>", 400),
        ("<|startoftranscript|>", 401),
        ("<|nospeech|>", 402),
        ("<|notimestamps|>", 403),
    ] {
        vocab.insert(name.into(), serde_json::json!(id));
    }
    let spec = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null,
        "pre_tokenizer": null, "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}
    });
    let inner: tokenizers::Tokenizer = spec.to_string().parse().unwrap();
    let tok = tokenizer::Tokenizer::new(inner).unwrap();
    assert_eq!((tok.eot, tok.no_timestamps, tok.timestamp_begin), (400, 403, 404));
    tok
}

/// `rows` random 12-frame "windows" of the tiny network, batched and one by one.
fn tiny_windows(m: &model::Whisper, rows: usize, seed: u64) -> (model::CrossKvBatch, Vec<model::CrossKv>) {
    let d = model::HEAD_DIM;
    let mut rng = decode::Rng::new(seed);
    let audio: Vec<f32> = (0..rows * 12 * d).map(|_| normal(&mut rng)).collect();
    let t = Tensor::from_vec(audio, (rows, 12, d), &Device::Cpu).unwrap();
    let batch = m.decoder.cross_kv_batch(&t).unwrap();
    let singles = (0..rows).map(|i| m.decoder.cross_kv(&t.get(i).unwrap()).unwrap()).collect();
    (batch, singles)
}

/// What the batched decode tests share: the tiny network over the synthetic vocabulary, three
/// windows, the rules and a job.
struct TinyBatch {
    tok: tokenizer::Tokenizer,
    m: model::Whisper,
    batch: model::CrossKvBatch,
    singles: Vec<model::CrossKv>,
    prompt: Vec<u32>,
    opts: decode::Options,
    rules: Rules,
    engine: Arc<Engine>,
    job: Arc<crate::engine::Job>,
}

fn tiny_batch() -> TinyBatch {
    let tok = synthetic_tokenizer();
    let (m, _) = tiny_network(SYNTHETIC_VOCAB, 64);
    let (batch, singles) = tiny_windows(&m, 3, 0x0760);
    let opts = decode::Options { suppress: synthetic_suppress(), without_timestamps: false, fallback: true };
    let rules = Rules::new(RuleTokens::of(&tok), &opts, SYNTHETIC_VOCAB, &Device::Cpu).unwrap();
    let (engine, _) = crate::testutil::engine(Config::default(), vec![]);
    let job = engine.register(1).unwrap();
    let prompt = vec![tok.sot, tok.transcribe];
    TinyBatch { tok, m, batch, singles, prompt, opts, rules, engine, job }
}

fn close(a: f64, b: f64) -> bool {
    a == b || (a - b).abs() <= 1e-5 * b.abs().max(1.0)
}

/// Three windows decoded side by side give each window's own greedy decode: the same tokens,
/// and the same log-probabilities and no-speech probability within 1e-5.
#[test]
fn batched_rows_equal_single_decodes() {
    let s = tiny_batch();
    // Windows of seed 1, not `tiny_batch`'s: the random tiny network decodes
    // nearly every window to the same tokens, and seed 0x0760's three windows all gave
    // `413, 180, 180, …`, so the last check (that the rows differ, else equal rows prove little)
    // failed. Seed 1's second window decodes `448, 290, …`.
    let (batch, singles) = tiny_windows(&s.m, 3, 1);
    let rows = decode::greedy_batch(&s.m, &batch, &s.prompt, 0, &s.rules, s.tok.no_speech, &s.job).unwrap();
    assert_eq!(rows.len(), 3);
    for (i, (row, cross)) in rows.iter().zip(&singles).enumerate() {
        let d = decode::decode_once(&s.m, cross, &s.tok, &s.prompt, 0, &s.opts, &s.rules, 0.0, &mut decode::Rng::new(1), &s.job).unwrap();
        assert!(!d.tokens.is_empty(), "row {i}: nothing decoded");
        assert_eq!(row.tokens, d.tokens, "row {i}");
        assert_eq!(row.token_logprobs.len(), d.token_logprobs.len());
        for (a, b) in row.token_logprobs.iter().zip(&d.token_logprobs) {
            assert!(close(*a, *b), "row {i}: token log-probability {a} vs {b}");
        }
        let decoded = row.clone().decoded(&s.tok);
        assert!(close(decoded.avg_logprob, d.avg_logprob), "row {i}: average {} vs {}", decoded.avg_logprob, d.avg_logprob);
        assert!(close(decoded.no_speech_prob, d.no_speech_prob), "row {i}: no-speech {} vs {}", decoded.no_speech_prob, d.no_speech_prob);
        assert_eq!(decoded.compression.to_bits(), d.compression.to_bits());
        eprintln!("row {i}: {} tokens, average log-probability {:.3}", d.tokens.len(), d.avg_logprob);
    }
    assert!(rows[0].tokens != rows[1].tokens || rows[1].tokens != rows[2].tokens, "the windows decode differently");
}

/// A row that fails the checks is decoded again alone, warmer, exactly as the window loop's
/// fallback does from its own temperature-0 decode; a row that passes is kept as it is (a
/// cancelled job proves nothing was decoded again).
#[test]
fn a_failing_row_falls_back_alone() {
    let s = tiny_batch();
    let rows = decode::greedy_batch(&s.m, &s.batch, &s.prompt, 0, &s.rules, s.tok.no_speech, &s.job).unwrap();
    for (i, row) in rows.into_iter().enumerate() {
        let cross = &s.singles[i];
        let first = row.decoded(&s.tok);
        let got = decode::fallback_after(Some(first), &s.m, cross, &s.tok, &s.prompt, 0, &s.opts, &s.rules, &mut decode::Rng::new(0x5eed), &s.job).unwrap();
        let want = decode::decode_with_fallback(&s.m, cross, &s.tok, &s.prompt, 0, &s.opts, &s.rules, &mut decode::Rng::new(0x5eed), &s.job).unwrap();
        assert_eq!(got.tokens, want.tokens, "row {i}");
        assert_eq!(got.temperature, want.temperature, "row {i}");
        eprintln!("row {i}: temperature {}", got.temperature);
    }
    let good =
        decode::Decoded { tokens: vec![5, 6], avg_logprob: -0.1, no_speech_prob: 0.0, temperature: 0.0, compression: 1.0, token_logprobs: vec![-0.1, -0.1] };
    s.engine.cancel(1);
    let kept =
        decode::fallback_after(Some(good.clone()), &s.m, &s.singles[0], &s.tok, &s.prompt, 0, &s.opts, &s.rules, &mut decode::Rng::new(1), &s.job).unwrap();
    assert_eq!((kept.tokens, kept.temperature), (good.tokens.clone(), 0.0));
    let bad = decode::Decoded { avg_logprob: -3.0, ..good };
    let again = decode::fallback_after(Some(bad), &s.m, &s.singles[0], &s.tok, &s.prompt, 0, &s.opts, &s.rules, &mut decode::Rng::new(1), &s.job);
    assert_eq!(again.err(), Some(crate::engine::JobError::Cancelled), "a failing row is decoded again");
}

/// The batched encoder gives each window what the one-window encoder gives it.
#[test]
fn the_batched_encoder_matches_one_window_at_a_time() {
    let d = model::HEAD_DIM;
    let dims = model::Dims { n_mels: 8, d_model: d, n_heads: 1, encoder_layers: 2, decoder_layers: 1, vocab: 50, audio_ctx: 30, text_ctx: 16 };
    let m = model::Whisper::random(dims, 0x0761, &Device::Cpu).unwrap();
    let mut rng = decode::Rng::new(5);
    let mels: Vec<f32> = (0..3 * 8 * 60).map(|_| normal(&mut rng)).collect();
    let mels = Tensor::from_vec(mels, (3, 8, 60), &Device::Cpu).unwrap();
    let batched = m.encoder.forward_batch(&mels).unwrap();
    assert_eq!(batched.dims(), &[3, 30, d]);
    for i in 0..3 {
        let one = m.encoder.forward(&mels.get(i).unwrap()).unwrap().to_vec2::<f32>().unwrap();
        let got = batched.get(i).unwrap().to_vec2::<f32>().unwrap();
        let worst = got.iter().flatten().zip(one.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst <= 1e-5, "window {i}: differs by {worst}");
    }
}

/// Segment word times: each segment's words share its span by their length, and their
/// confidence is their tokens' mean probability from the decode.
#[test]
fn provisional_words_share_their_segment() {
    let tok = synthetic_tokenizer();
    let (tb, eot) = (tok.timestamp_begin, tok.eot);
    // Two text tokens in 30.0 – 31.0 s and one in 31.0 – 32.0 s of a window at 30 s.
    let d = decode::Decoded {
        tokens: vec![tb, 1, 22, tb + 50, tb + 50, 333, tb + 100],
        avg_logprob: -0.2,
        no_speech_prob: 0.0,
        temperature: 0.0,
        compression: 1.0,
        token_logprobs: vec![0.0, (0.5f64).ln(), (0.9f64).ln(), 0.0, 0.0, (0.8f64).ln(), 0.0],
    };
    let subs = vec![
        SubSegment { start: 30.0, end: 31.0, tokens: d.tokens[..4].to_vec(), words: vec![] },
        SubSegment { start: 31.0, end: 32.0, tokens: d.tokens[4..].to_vec(), words: vec![] },
    ];
    let w = rounds::provisional(&subs, &d, &tok, "en", 30.0);
    assert!(!w.is_empty() && w.iter().all(|x| x.tokens.iter().all(|t| *t < eot)), "{w:?}");
    let first: Vec<&WordTiming> = w.iter().filter(|x| x.end <= 1.0 + 1e-9).collect();
    assert!(first.first().unwrap().start.abs() < 1e-9);
    assert!((first.last().unwrap().end - 1.0).abs() < 1e-9, "{w:?}");
    let last = w.last().unwrap();
    assert!((last.start - 1.0).abs() < 1e-9 && (last.end - 2.0).abs() < 1e-9, "{w:?}");
    assert!((last.probability - 0.8).abs() < 1e-9);
    let tokens: Vec<u32> = w.iter().flat_map(|x| x.tokens.clone()).collect();
    assert_eq!(tokens, vec![1, 22, 333]);
}

/// The CPU decodes window by window: its batch is 1, so long speech isn't cut into pieces.
#[test]
fn the_cpu_takes_the_window_loop() {
    let (e, _) = crate::testutil::engine(Config::default(), vec![]);
    let batch = rounds::batch_at(e.speech_batch(TURBO, Device::Cpu.is_cuda()), 0);
    assert_eq!(batch, 1);
    let content = 7000;
    let stream = vec![0.1f32; content * mel::HOP];
    let map = ChunkMap::new(&[(0, content * mel::HOP)]);
    let s = Settings { batch: usize::from(batch), word_timestamps: true, vad: Some(VadOptions::default()), ..Settings::default() };
    assert_eq!(rounds::pieces_for(&s, &stream, &map, content), None);
    assert!(rounds::pieces_for(&Settings { batch: 8, ..s }, &stream, &map, content).is_some());
}

/// Live: the minute of talk decoded in batched rounds against the window loop (retry level 3):
/// the same words (word error rate at most 0.05) with the second reader kept, and after the
/// aligner (when its weights are there) word starts within 20 ms of each other, also when the
/// rounds give the words provisional segment times (what Auto Captions asks for).
#[test]
#[ignore = "needs the turbo weights (and MMS for the alignment part), Hollistic closed, and a CUDA build"]
fn batched_rounds_match_the_window_loop() {
    let Some((e, buf)) = engine() else { return };
    if !e.device.candle.is_cuda() {
        eprintln!("skipping: the CPU decodes window by window");
        return;
    }
    let dir = temp("whisper-rounds");
    let mut x = clip("speech_a.wav");
    x.extend(vec![0.0; 16_000]);
    x.extend(clip("speech_b.wav"));
    x.extend(vec![0.0; 8_000]);
    x.extend(clip("speech_a.wav"));
    let wav = dir.join("minute.wav");
    std::fs::write(&wav, pcm16_wav(&x, 16_000, 1)).unwrap();
    let path = wav.display().to_string();
    let audio = x.len() as f64 / 16_000.0;
    let p = RecogniseParams { timings: true, ..params(&path) };
    let (batched, b_s) = recognise_cmd(&e, &buf, 1, p.clone());
    let (segment, _) = recognise_cmd(&e, &buf, 2, RecogniseParams { word_times: Some(effectcraft_ml_protocol::WordTimes::Segment), ..p.clone() });
    e.note_level_for_tests(TURBO, crate::memory::Bucket::One, rounds::LEVELS);
    let (looped, l_s) = recognise_cmd(&e, &buf, 3, p);
    eprintln!("batched {b_s:.2} s, window loop {l_s:.2} s ({:.1}x)", l_s / b_s.max(1e-9));
    print_stages("batched", audio, b_s, &batched.timings.clone().unwrap_or_default());
    print_stages("window loop", audio, l_s, &looped.timings.clone().unwrap_or_default());
    let words = |r: &RecogniseReply| r.words.iter().map(|w| normalise(&w.text)).filter(|w| !w.is_empty()).collect::<Vec<_>>();
    let reference = words(&looped);
    for (name, r) in [("batched", &batched), ("segment times", &segment)] {
        let err = wer(&reference, &words(r));
        eprintln!("{name}: {} words, word error rate {err:.3} against the window loop", r.words.len());
        assert!(err <= 0.05, "{name}: word error rate {err:.3}");
        let tatters: Vec<_> = r.words.iter().filter(|w| w.text.to_lowercase().contains("tatters")).collect();
        assert!(tatters.first().is_some_and(|w| w.start > 40.0 && w.end < 46.0), "{name}: {tatters:?}");
    }
    if model_file("mms-fa").is_some() {
        let align = |id: u64, r: &RecogniseReply| -> Vec<(String, f64)> {
            let segments: Vec<AlignSegment> = (0..r.segments.len())
                .filter_map(|k| {
                    let ws: Vec<String> = r.words.iter().filter(|w| w.seg as usize == k).map(|w| w.text.clone()).collect();
                    let s = r.segments.get(k)?;
                    (!ws.is_empty()).then(|| AlignSegment { start: Some((s.start - 0.25).max(0.0)), end: Some(s.end + 0.25), words: ws })
                })
                .collect();
            let texts: Vec<String> = segments.iter().flat_map(|s| s.words.iter().map(|w| normalise(w))).collect();
            let a = AlignParams { audio: AudioRef::Path(path.clone()), language: Some(r.language.clone()), segments, timings: false };
            let (reply, _) = align_cmd(&e, &buf, id, a);
            texts.into_iter().zip(reply.words).filter_map(|(t, w)| w.map(|w| (t, w.start))).collect()
        };
        let want = align(4, &looped);
        for (name, id, r) in [("batched", 5, &batched), ("segment times", 6, &segment)] {
            let got = align(id, r);
            // Matched in order by their text, as `word_errors` does.
            let (mut j, mut diffs) = (0usize, Vec::new());
            for (t, start) in &got {
                if let Some(k) = want.get(j..).unwrap_or(&[]).iter().take(4).position(|w| &w.0 == t) {
                    diffs.push((start - want[j + k].1).abs());
                    j += k + 1;
                }
            }
            let within = diffs.iter().filter(|d| **d <= 0.02).count();
            let (mean, median, p90, max) = describe(&diffs);
            eprintln!("{name}: {within} of {} aligned starts within 20 ms (mean {mean:.4}, median {median:.4}, p90 {p90:.4}, max {max:.3})", diffs.len());
            assert!(diffs.len() * 10 >= want.len() * 9, "{name}: matched {} of {}", diffs.len(), want.len());
            assert!(within * 50 >= diffs.len() * 49, "{name}: only {within} of {} starts within 20 ms", diffs.len());
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A beam of one is the batched greedy decode: the same tokens and
/// log-probabilities (the beam's rows go through the cache reorder and the shared windows).
#[test]
fn a_beam_of_one_is_greedy() {
    let s = tiny_batch();
    let (batch, _) = tiny_windows(&s.m, 3, 1);
    let greedy = decode::greedy_batch(&s.m, &batch, &s.prompt, 0, &s.rules, s.tok.no_speech, &s.job).unwrap();
    let one = beam::BeamOptions { beam: 1, patience: 1.0 };
    let rows = beam::search_batch(&s.m, &batch, &s.prompt, 0, &s.rules, s.tok.no_speech, one, &s.job).unwrap();
    assert_eq!(rows.len(), 3);
    for (i, (b, g)) in rows.iter().zip(&greedy).enumerate() {
        assert_eq!(b.tokens, g.tokens, "row {i}");
        assert!(close(b.sum_logprob, g.sum_logprob), "row {i}: {} vs {}", b.sum_logprob, g.sum_logprob);
        assert!(close(b.no_speech_prob, g.no_speech_prob), "row {i}");
        for (x, y) in b.token_logprobs.iter().zip(&g.token_logprobs) {
            assert!(close(*x, *y), "row {i}: {x} vs {y}");
        }
    }
}

/// The reference of the model scorer: every row decoded from scratch over its
/// own window (no cache, no batch), so the cache reorder and the shared windows are checked.
struct FromScratch<'a> {
    s: &'a TinyBatch,
    singles: &'a [model::CrossKv],
    beam: usize,
}

impl beam::Scorer for FromScratch<'_> {
    fn step(&mut self, from: Option<&[usize]>, _tokens: &[u32], histories: &[&[u32]], k: usize) -> Result<beam::Step, crate::engine::JobError> {
        let mut cands = Vec::new();
        let mut no_speech = Vec::new();
        for (r, h) in histories.iter().enumerate() {
            let w = if from.is_none() { r } else { r / self.beam };
            let input: Vec<u32> = self.s.prompt.iter().chain(h.iter()).copied().collect();
            let out = self.s.m.decoder.forward(&input, &self.singles[w], &mut model::Cache::default(), &[])?;
            let logits = self.s.m.decoder.logits(&out.hidden.narrow(0, input.len() - 1, 1)?)?;
            let ruled = self.s.rules.mask(&logits, h)?.unsqueeze(0)?;
            let sot = self.s.m.decoder.logits(&out.hidden.narrow(0, 0, 1)?)?;
            let (c, ns) = self.s.rules.top_rows(&ruled, k, from.is_none().then_some((&sot, self.s.tok.no_speech)))?;
            cands.extend(c);
            no_speech.extend(ns.unwrap_or_default());
        }
        Ok(beam::Step { candidates: cands, no_speech: from.is_none().then_some(no_speech) })
    }
}

/// Accurate's beams (rows of the batched decoder over shared windows, the cache
/// reordered every step) find what a from-scratch search of each window finds.
#[test]
fn batched_beams_equal_a_search_from_scratch() {
    let s = tiny_batch();
    let (batch, singles) = tiny_windows(&s.m, 3, 1);
    let o = beam::BeamOptions::default();
    let rows = beam::search_batch(&s.m, &batch, &s.prompt, 0, &s.rules, s.tok.no_speech, o, &s.job).unwrap();
    let text_ctx = s.m.dims.text_ctx;
    let sample_len = (text_ctx / 2).min(text_ctx - s.prompt.len());
    let mut reference = FromScratch { s: &s, singles: &singles, beam: o.beam };
    let want = beam::search(&mut reference, 3, &s.prompt, s.tok.eot, sample_len, o).unwrap();
    for (i, (a, b)) in rows.iter().zip(&want).enumerate() {
        assert!(!a.tokens.is_empty(), "row {i}: nothing decoded");
        assert_eq!(a.tokens, b.tokens, "row {i}");
        assert!(close(a.sum_logprob, b.sum_logprob), "row {i}: {} vs {}", a.sum_logprob, b.sum_logprob);
        assert!(close(a.no_speech_prob, b.no_speech_prob), "row {i}");
    }
    // And the beam scores at least as well per token as greedy on every window.
    let greedy = decode::greedy_batch(&s.m, &batch, &s.prompt, 0, &s.rules, s.tok.no_speech, &s.job).unwrap();
    for (b, g) in rows.iter().zip(&greedy) {
        let per = |r: &decode::Row| r.sum_logprob / r.tokens.len().max(1) as f64;
        assert!(per(b) >= per(g) - 1e-9, "{} vs greedy {}", per(b), per(g));
    }
}

/// An absent quality is Accurate (the beam) on a CUDA worker and Fast (greedy) on
/// the CPU; one asked for is kept on either. The neural detector is the default.
#[test]
fn the_quality_resolves_by_device() {
    use effectcraft_ml_protocol::Quality;
    let p = params("clip.wav");
    assert_eq!(settings(&p, true, true).beam, Some(beam::BeamOptions { beam: 5, patience: 1.0 }));
    assert_eq!(settings(&p, true, false).beam, None);
    let fast = RecogniseParams { quality: Some(Quality::Fast), ..p.clone() };
    assert_eq!(settings(&fast, true, true).beam, None);
    let accurate = RecogniseParams { quality: Some(Quality::Accurate), ..p.clone() };
    assert!(settings(&accurate, true, false).beam.is_some());
    assert_eq!((quality(&p, true), quality(&p, false)), (Quality::Accurate, Quality::Fast));
    assert_eq!(p.vad_model.unwrap_or_default(), effectcraft_ml_protocol::VadModel::Neural);
    assert_eq!(settings(&p, true, true).regions, None, "regions are found per run, not set up front");
}

/// The reply's engine names the quality, so a transcript's recipe tells Fast and
/// Accurate apart (and still names the model as a word).
#[test]
fn the_engine_names_model_and_quality() {
    use effectcraft_ml_protocol::Quality;
    let v = variant(None).unwrap();
    assert_eq!(engine_name(v, Quality::Accurate, None), "whisper large-v3-turbo accurate");
    assert_eq!(engine_name(v, Quality::Fast, None), "whisper large-v3-turbo fast");
    // f16 is named (a word the recipe parser skips); bf16 and the CPU aren't.
    let f16 = engine_name(v, Quality::Accurate, Precision::F16.tag(true));
    assert_eq!(f16, "whisper large-v3-turbo accurate f16");
    assert_eq!(engine_name(v, Quality::Accurate, Precision::Bf16.tag(true)), "whisper large-v3-turbo accurate");
    assert_eq!(engine_name(v, Quality::Fast, Precision::F32.tag(false)), "whisper large-v3-turbo fast");
    assert_eq!(effectcraft_ml_protocol::precision::engine_tag(&f16), "f16");
}

/// The translate task: the prompt's SOT sequence ends with `<|translate|>`, the
/// suppress list is the transcription's, the words are always timed by DTW and the style hint is
/// the English one.
#[test]
fn the_translate_task_ends_the_sot_sequence_with_translate() {
    use effectcraft_ml_protocol::{Task, WordTimes};
    let p = RecogniseParams { task: Some(Task::Translate), word_times: Some(WordTimes::Segment), model: Some("large-v3".into()), ..params("clip.wav") };
    let s = settings(&p, true, true);
    assert!(s.translate && !s.segment_word_times, "a translation is timed by DTW");
    assert_eq!(prompt_text(&s, "de"), transcribe::HINT_EN);
    let plain = settings(&RecogniseParams { word_times: Some(WordTimes::Segment), ..params("clip.wav") }, true, true);
    assert!(!plain.translate && plain.segment_word_times);
    assert_eq!(prompt_text(&plain, "de"), "");
    let Some(tok) = tokenizer() else { return };
    let de = tok.language("de").unwrap();
    assert_eq!(tok.sot_sequence_for(de, true), vec![tok.sot, de, tok.translate]);
    assert_eq!(tok.sot_sequence_for(de, false), tok.sot_sequence(de));
    let (p, sot) = decode::prompt_for(tok, de, true, "Quilter", false, 448);
    assert_eq!(&p[sot..], &[tok.sot, de, tok.translate]);
    assert_eq!(decode::prompt_for(tok, de, false, "Quilter", false, 448), decode::prompt(tok, de, "Quilter", false, 448));
    // Both task tokens stay suppressed as generated tokens.
    assert!(tok.suppressed(false).contains(&tok.translate) && tok.suppressed(false).contains(&tok.transcribe));
}

/// A translation of Japanese (or Chinese, Thai …) speech is English: its
/// words are split at spaces, not per token as the spoken language's would be ("Hel" "lo").
#[test]
fn a_translations_words_are_split_as_english() {
    use effectcraft_ml_protocol::Task;
    let tr = settings(&RecogniseParams { task: Some(Task::Translate), model: Some("large-v3".into()), ..params("clip.wav") }, true, true);
    let plain = settings(&params("clip.wav"), true, true);
    assert_eq!(transcribe::word_language(&tr, "ja"), "en");
    assert_eq!(transcribe::word_language(&plain, "ja"), "ja");
    assert_eq!(transcribe::word_language(&plain, "de"), "de");
    let Some(tok) = tokenizer() else { return };
    let mut ids = tok.encode(" Welcome to Kyoto, everyone.");
    ids.push(tok.eot);
    let words: Vec<String> = tok.split_to_word_tokens(&ids, transcribe::word_language(&tr, "ja")).into_iter().map(|(w, _)| w).collect();
    assert_eq!(words, vec![" Welcome", " to", " Kyoto", ",", " everyone", ".", ""]);
}

/// A translation on a model not trained for it (the default turbo, small …) is a
/// bad request before anything loads; large-v3 and medium may translate.
#[test]
fn translation_needs_large_v3_or_medium() {
    use effectcraft_ml_protocol::Task;
    let tr = |model: Option<&str>| RecogniseParams { task: Some(Task::Translate), model: model.map(String::from), ..params("clip.wav") };
    for m in [None, Some("large-v3-turbo"), Some("small"), Some("tiny")] {
        let Err(JobError::Failed(kind, msg)) = check_task(&tr(m)) else { panic!("{m:?} may not translate") };
        assert_eq!(kind, ErrorKind::BadRequest);
        assert!(msg.contains("translation needs Whisper large-v3"), "{msg}");
    }
    assert!(check_task(&tr(Some("large-v3"))).is_ok() && check_task(&tr(Some("whisper-medium"))).is_ok());
    assert!(check_task(&params("clip.wav")).is_ok(), "transcription runs on any model");
    // Through the worker: the bad request comes before the missing weights.
    let dir = temp("whisper-translate-missing");
    let (e, buf) = crate::testutil::engine(Config { models_dir: Some(dir.clone()), ..Config::default() }, Registry::builtin().all().to_vec());
    let path = testdata("speech_a.wav").display().to_string();
    let j = e.register(1).unwrap();
    e.run(&j, Command::Recognise(RecogniseParams { audio: AudioRef::Path(path.clone()), ..tr(None) }));
    let Event::Error(f) = last(&buf) else { panic!() };
    assert_eq!(f.kind, ErrorKind::BadRequest, "{}", f.error);
    let j = e.register(2).unwrap();
    e.run(&j, Command::Recognise(RecogniseParams { audio: AudioRef::Path(path), ..tr(Some("large-v3")) }));
    let Event::Error(f) = last(&buf) else { panic!() };
    assert_eq!(f.kind, ErrorKind::MissingModel, "{}", f.error);
    let _ = std::fs::remove_dir_all(&dir);
}

/// live: English speech "translated" to English stays (nearly) the same words;
/// `EFFECTCRAFT_TRANSLATE_FIXTURE` (a WAV of foreign speech) is translated too and its English
/// printed (recorded, not asserted).
#[test]
#[ignore = "needs the large-v3 weights, Hollistic closed, and a CUDA build (--features cuda)"]
fn translating_english_keeps_the_words() {
    use effectcraft_ml_protocol::Task;
    let Some((e, buf)) = engine() else { return };
    let path = testdata("speech_b.wav").display().to_string();
    let p = RecogniseParams { model: Some("large-v3".into()), language: Some("en".into()), ..params(&path) };
    let (said, _) = recognise_cmd(&e, &buf, 1, p.clone());
    let (tr, secs) = recognise_cmd(&e, &buf, 2, RecogniseParams { task: Some(Task::Translate), ..p });
    let text = |r: &RecogniseReply| normalise(&r.segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" "));
    let (a, b) = (text(&said), text(&tr));
    let err = cer(&a, &b);
    eprintln!(
        "transcribed: {a}\ntranslated ({secs:.1} s): {b}\nCER {err:.3}; {} words, last ends {:.2} s",
        tr.words.len(),
        tr.words.last().map_or(0.0, |w| w.end)
    );
    assert!(err < 0.1, "CER {err}");
    assert!(tr.words.windows(2).all(|w| w[0].start <= w[1].start) && tr.words.iter().all(|w| w.end >= w.start), "DTW times in order");
    if let Some(f) = std::env::var_os("EFFECTCRAFT_TRANSLATE_FIXTURE") {
        let p = RecogniseParams { model: Some("large-v3".into()), task: Some(Task::Translate), ..params(&f.to_string_lossy()) };
        let (r, secs) = recognise_cmd(&e, &buf, 3, p);
        eprintln!("fixture ({}, {secs:.1} s): {}", r.language, r.segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" "));
    }
}

/// A split's Whisper keeps the card's own copy and its cost entry under the plain id
/// (the 2080 Ti's f16 is its own); another precision has an id of its own.
#[test]
fn a_split_precision_has_its_own_resident_id() {
    use crate::speech::precision::Precision;
    assert_eq!(resident_id("whisper-large-v3-turbo", None, Precision::Bf16), "whisper-large-v3-turbo");
    assert_eq!(resident_id("whisper-large-v3-turbo", Some(Precision::Bf16), Precision::Bf16), "whisper-large-v3-turbo");
    assert_eq!(resident_id("whisper-large-v3-turbo", Some(Precision::F16), Precision::F16), "whisper-large-v3-turbo", "the 2080 Ti");
    assert_eq!(resident_id("whisper-large-v3-turbo", Some(Precision::F16), Precision::Bf16), "whisper-large-v3-turbo@f16", "the 5060 Ti in a split");
    let p = |prec: Option<&str>| RecogniseParams {
        split: prec.map(|x| effectcraft_ml_protocol::RecogniseSplit { precision: Some(x.into()), ..Default::default() }),
        ..params("a.wav")
    };
    assert_eq!(asked_precision(&p(None)).unwrap(), None);
    assert_eq!(asked_precision(&p(Some("f16"))).unwrap(), Some(Precision::F16));
    assert!(asked_precision(&p(Some("int4"))).is_err());
}
