//! Find highlights: the scorer ranks the strong stretch first, on sentence boundaries.

use effectcraft_captions::highlights::{HWord, Opts, find, find_exhaustive};

/// A dull sentence (slow, plain words) and a strong one (fast, numbers and names, louder).
const DULL: &str = "and so we went over there and it was fine i guess.";
const STRONG: &str = "In 1969 Neil Armstrong walked on the Moon while 400000 engineers in Houston held their breath.";

/// (text, start, end, level) of `sentences`, one after another from `t`; each word `word` s long
/// with `gap` s between words and 0.6 s between sentences.
fn talk(out: &mut Vec<(String, f64, f64, f32)>, t: &mut f64, sentence: &str, n: usize, word: f64, gap: f64, level: f32) {
    for _ in 0..n {
        for w in sentence.split_whitespace() {
            out.push((w.to_string(), *t, *t + word, level));
            *t += word + gap;
        }
        *t += 0.6;
    }
}

/// Three minutes: 80 s of dull talk, ~27 s of strong talk, then dull talk again. The strong
/// stretch's seconds.
fn transcript() -> (Vec<(String, f64, f64, f32)>, (f64, f64)) {
    let mut v = vec![];
    let mut t = 0.0;
    talk(&mut v, &mut t, DULL, 10, 0.4, 0.35, -24.0);
    let a = v.len();
    talk(&mut v, &mut t, STRONG, 4, 0.28, 0.06, -16.0);
    let b = v.len() - 1;
    talk(&mut v, &mut t, DULL, 10, 0.4, 0.35, -24.0);
    let strong = (v[a].1, v[b].2);
    (v, strong)
}

fn hwords(v: &[(String, f64, f64, f32)]) -> Vec<HWord<'_>> {
    v.iter().map(|(text, start, end, level)| HWord { text, start: *start, end: *end, speaker: Some(0), level: Some(*level) }).collect()
}

#[test]
fn a_transcript_with_one_strong_stretch_ranks_it_first() {
    let (v, strong) = transcript();
    let words = hwords(&v);
    let h = find(&words, &Opts { min: 15.0, max: 60.0, count: 3 });
    assert!(!h.is_empty());
    let top = &h[0];
    assert!(top.start >= strong.0 - 1e-9 && top.end <= strong.1 + 1e-9, "the top one lies in the strong stretch: {top:?} vs {strong:?}");
    assert!(top.end - top.start >= 0.8 * (strong.1 - strong.0), "and holds most of it: {top:?} vs {strong:?}");
    // Ranked best first, none overlapping, each 15-60 s.
    for p in h.windows(2) {
        assert!(p[0].score >= p[1].score);
    }
    for (i, x) in h.iter().enumerate() {
        assert!((15.0..=60.0).contains(&(x.end - x.start)), "{x:?}");
        for y in h.iter().skip(i + 1) {
            assert!(x.end <= y.start || x.start >= y.end, "{x:?} overlaps {y:?}");
        }
    }
}

#[test]
fn highlights_start_and_end_on_sentence_boundaries() {
    let (v, _) = transcript();
    let words = hwords(&v);
    for h in find(&words, &Opts { min: 15.0, max: 60.0, count: 5 }) {
        assert_eq!((words[h.first].start, words[h.last].end), (h.start, h.end));
        assert!(h.first == 0 || words[h.first - 1].text.ends_with('.'), "starts after a sentence end: {h:?}");
        assert!(words[h.last].text.ends_with('.'), "ends a sentence: {h:?}");
    }
}

#[test]
fn a_pause_or_a_new_speaker_ends_a_sentence_too() {
    // No punctuation at all: 30 words, a 3 s pause after the 15th; ~10 s either side.
    let v: Vec<(String, f64, f64, f32)> = (0..30)
        .map(|i| {
            let t = i as f64 * 0.7 + if i >= 15 { 3.0 } else { 0.0 };
            (format!("word{i}"), t, t + 0.5, -20.0)
        })
        .collect();
    let words = hwords(&v);
    let h = find(&words, &Opts { min: 8.0, max: 60.0, count: 5 });
    assert!(h.iter().all(|h| h.first == 0 || h.first == 15), "{h:?}");
    assert!(h.iter().all(|h| h.last == 14 || h.last == 29), "{h:?}");
    // The same words, the second half another speaker, without the pause.
    let v: Vec<(String, f64, f64, f32)> = (0..30).map(|i| (format!("word{i}"), i as f64 * 0.7, i as f64 * 0.7 + 0.5, -20.0)).collect();
    let mut words = hwords(&v);
    for w in words.iter_mut().skip(15) {
        w.speaker = Some(1);
    }
    let h = find(&words, &Opts { min: 8.0, max: 60.0, count: 5 });
    assert!(!h.is_empty() && h.iter().all(|h| (h.first == 0 && h.last == 14) || (h.first == 15 && h.last == 29) || (h.first == 0 && h.last == 29)), "{h:?}");
}

#[test]
fn too_short_a_transcript_or_bad_options_find_nothing() {
    let v = vec![("Hi.".to_string(), 0.0, 0.5, -20.0), ("Bye.".to_string(), 1.0, 1.4, -20.0)];
    let words = hwords(&v);
    assert!(find(&words, &Opts::default()).is_empty());
    assert!(find(&[], &Opts::default()).is_empty());
    assert!(find(&words, &Opts { min: f64::NAN, max: 60.0, count: 3 }).is_empty());
    assert!(find(&words, &Opts { min: 0.0, max: f64::INFINITY, count: 3 }).is_empty());
    assert!(find(&words, &Opts { min: 0.5, max: 5.0, count: 0 }).is_empty());
}

#[test]
fn a_three_hour_transcript_is_searched_to_its_end() {
    // 3 h of one-second sentences (one word each, quiet and sparse), a loud dense stretch of 30 s at 2:30:00.
    let strong_at = 9000.0;
    let v: Vec<(String, f64, f64, f32)> = (0..10_800)
        .map(|i| {
            let t = i as f64;
            if (strong_at..strong_at + 30.0).contains(&t) { (format!("{}.", 1969 + i), t, t + 0.95, -10.0) } else { ("ok.".to_string(), t, t + 0.3, -30.0) }
        })
        .collect();
    let words = hwords(&v);
    let h = find(&words, &Opts { min: 15.0, max: 60.0, count: 3 });
    assert!(!h.is_empty());
    assert!(h[0].start >= strong_at - 1e-9 && h[0].end <= strong_at + 30.0 + 1e-9, "the strong stretch at 2:30:00 ranks first: {:?}", h[0]);
}

/// The bounded search finds exactly what ranking every candidate finds (the earlier
/// code's ranking, before its cap), on short transcripts of short sentences, mixed speakers and
/// levels (the best 6 runs per start sentence missed on almost all of them).
#[test]
fn the_bounded_search_finds_what_ranking_every_candidate_finds() {
    const VOCAB: &[&str] =
        &["and", "so", "the", "river", "Houston", "1969", "really", "we", "went", "there", "Armstrong", "400000", "fine", "\"never\"", "it", "was"];
    for s0 in 0..12u64 {
        // A small fixed generator (the same transcripts every run).
        let mut seed = s0;
        let mut next = move |n: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % n
        };
        let mut v: Vec<(String, f64, f64, f32)> = vec![];
        let mut speakers: Vec<u32> = vec![];
        let (mut t, mut who) = (0.0, 0u32);
        while t < 400.0 {
            let len = 1 + next(6) as usize;
            if next(6) == 0 {
                who = 1 - who;
            }
            let level = -30.0 + next(18) as f32;
            for i in 0..len {
                let w = VOCAB[next(VOCAB.len() as u64) as usize];
                let text = if i + 1 == len && next(5) != 0 { format!("{w}.") } else { w.to_string() };
                let d = 0.15 + next(50) as f64 / 100.0;
                v.push((text, t, t + d, level));
                speakers.push(who);
                t += d + next(20) as f64 / 100.0;
            }
            t += if next(12) == 0 { 2.5 } else { 0.3 };
        }
        let mut words = hwords(&v);
        for (w, s) in words.iter_mut().zip(&speakers) {
            w.speaker = Some(*s);
        }
        for o in [Opts { min: 15.0, max: 60.0, count: 8 }, Opts { min: 5.0, max: 40.0, count: 20 }] {
            let want = find_exhaustive(&words, &o);
            assert!(want.len() >= 3, "seed {s0} {o:?}: {}", want.len());
            assert_eq!(find(&words, &o), want, "seed {s0} {o:?}");
        }
    }
}
