//! A known script as captions: its lines, the even spread and the aligner's placing.

use effectcraft_captions::script::{GUESSED, Line, align_windowed, cells, letters, lines, place, spread, words};
use effectcraft_time::Tick;

/// A pasted script as people paste it: a byte-order mark, Windows line ends, blank lines, extra
/// spaces and a separator line.
const FIXTURE: &str = "\u{feff}Welcome back to the show\r\n\r\n  today   we talk  about   bread\r\n---\r\n...\r\nSee you next week!\r\n";

#[test]
fn a_script_is_one_caption_per_line_with_words() {
    assert_eq!(lines(FIXTURE), ["Welcome back to the show", "today we talk about bread", "See you next week!"]);
    assert_eq!(words(&lines(FIXTURE)).len(), 14);
    assert!(lines("\n \n---\n").is_empty());
}

#[test]
fn an_untimed_script_spreads_over_the_span_by_its_characters() {
    let l = vec!["aaaa".to_string(), "bbbbbbbbbbbb".to_string()];
    let s = |x: f64| Tick::from_seconds_f64(x);
    let cues = spread(&l, s(2.0), s(10.0));
    assert_eq!(cues.len(), 2);
    assert_eq!((cues[0].start, cues[0].end, cues[1].start, cues[1].end), (s(2.0), s(4.0), s(4.0), s(10.0)));
    assert_eq!(cues[1].text, "bbbbbbbbbbbb");
    // A span too short for the lines gets a second each.
    let cues = spread(&l, s(0.0), s(0.0));
    assert!(cues[1].end >= s(2.0) - Tick(1), "{:?}", cues[1].end);
}

#[test]
fn aligned_lines_take_the_aligners_times_and_a_missed_line_stays_in_order_marked() {
    let l = vec!["one two".to_string(), "lost words".to_string(), "three four".to_string()];
    let got = [Some((1.0, 1.4, 0.9)), Some((1.5, 2.0, 0.8)), None, None, Some((5.0, 5.5, 0.9)), None];
    let placed = place(&l, &got, 8.0).unwrap();
    assert_eq!(placed[0], Line { words: vec![(1.0, 1.4, 0.9), (1.5, 2.0, 0.8)], placed: true });
    // The missed line shares 2.0-5.0 between its neighbours, confidence 0.
    assert!(!placed[1].placed);
    assert_eq!(placed[1].words, vec![(2.0, 3.5, 0.0), (3.5, 5.0, 0.0)]);
    // A word left out of a placed line runs to the end of the audio, guessed.
    assert!(placed[2].placed);
    assert_eq!(placed[2].words, vec![(5.0, 5.5, 0.9), (5.5, 8.0, GUESSED)]);
}

#[test]
fn an_answer_that_doesnt_fit_or_places_nothing_is_refused() {
    let l = vec!["one two".to_string()];
    assert!(place(&l, &[Some((0.0, 1.0, 1.0))], 4.0).is_none(), "one answer for two words");
    assert!(place(&l, &[None, None], 4.0).is_none(), "nothing placed");
    assert!(place(&l, &[Some((f64::NAN, 1.0, 1.0)), None], 4.0).is_none(), "NaN is not a time");
    // Times only go forward and stay inside the audio.
    let p = place(&l, &[Some((3.0, 9.0, 1.0)), Some((1.0, 2.0, 1.0))], 4.0).unwrap();
    assert_eq!(p[0].words, vec![(3.0, 4.0, 1.0), (3.0, 3.0, 1.0)]);
}

/// An hour and a half of speech with its whole script (far past one
/// aligner pass) is aligned in windows that each fit the aligner, and every word lands where it
/// was spoken. The fake aligner answers like the real one: nothing when the trellis is too big,
/// the truth for words spoken inside its window, and words spoken past its end squeezed into it.
#[test]
fn a_long_script_is_aligned_in_windows_that_each_fit_the_aligner() {
    const CAP: f64 = 4e8; // the worker's `MAX_CELLS`
    let mut text = String::new();
    let mut truth: Vec<(f64, f64)> = vec![];
    let mut t = 3.0;
    for k in 0..1500 {
        let line: Vec<String> = (0..6).map(|i| format!("word{}x{}", k, i)).collect();
        text.push_str(&line.join(" "));
        text.push('\n');
        for _ in 0..6 {
            truth.push((t, t + 0.4));
            t += 0.5;
        }
        t += if k % 50 == 49 { 20.0 } else { 0.6 }; // now and then a long pause
    }
    let secs = t + 5.0;
    let l = lines(&text);
    let all = words(&l);
    let total: usize = l.iter().map(|x| letters(x)).sum();
    assert!(secs * 50.0 * (2.0 * total as f64 + 1.0) > CAP, "one pass would be past the cap");
    assert!(cells(secs, total) > CAP);
    let mut calls = 0;
    let got = align_windowed(&l, secs, &mut |from, to, ws| {
        calls += 1;
        let n: usize = ws.iter().map(|w| letters(w)).sum();
        assert!((to - from) * 50.0 * (2.0 * n as f64 + 1.0) <= CAP, "window {from}-{to} with {n} letters is past the cap");
        assert!(from >= 0.0 && to <= secs && to > from, "{from}-{to}");
        let k0 = all.iter().position(|w| *w == ws[0]).unwrap();
        let mut squeezed = 0.0;
        Ok(ws
            .iter()
            .enumerate()
            .map(|(i, _)| {
                let (a, b) = truth[k0 + i];
                if b <= to && a >= from {
                    Some((a - from, b - from, 0.9))
                } else {
                    squeezed += 0.02;
                    Some(((to - from - 0.5 + squeezed).max(0.0), (to - from - 0.49 + squeezed).min(to - from), 0.2))
                }
            })
            .collect())
    })
    .unwrap();
    assert!(calls > 5, "{calls} requests");
    assert_eq!(got.len(), truth.len());
    for (k, (g, (a, b))) in got.iter().zip(&truth).enumerate() {
        let (x, y, _) = g.unwrap_or_else(|| panic!("word {k} not placed"));
        assert!((x - a).abs() < 0.01 && (y - b).abs() < 0.01, "word {k} ({}) at {x}-{y}, spoken {a}-{b}", all[k]);
    }
    let placed = place(&l, &got, secs).unwrap();
    assert!(placed.iter().all(|p| p.placed));
}

/// A short script stays one request over the whole audio, and a window the
/// aligner can't place moves on by the script's share instead of stopping.
#[test]
fn a_short_script_is_one_request_and_a_lost_window_moves_on() {
    let l = lines("one two\nthree four");
    let mut asked = vec![];
    let got = align_windowed(&l, 8.0, &mut |from, to, ws| {
        asked.push((from, to, ws.len()));
        Ok(vec![Some((1.0, 1.2, 0.9)); ws.len()])
    })
    .unwrap();
    assert_eq!(asked, [(0.0, 8.0, 4)]);
    assert_eq!(got.len(), 4);
    // Lines past one window, the first of which the aligner places nothing of.
    let text: String = (0..400).map(|k| format!("line{k} has some words\n")).collect();
    let l = lines(&text);
    let mut calls = 0;
    let got = align_windowed(&l, 3000.0, &mut |_, _, ws| {
        calls += 1;
        Ok(if calls == 1 { vec![None; ws.len()] } else { vec![Some((0.5, 0.6, 0.9)); ws.len()] })
    })
    .unwrap();
    assert!(calls > 2, "{calls}");
    assert_eq!(got.len(), words(&l).len());
    assert!(got.iter().any(Option::is_some) && got[0].is_none());
    // An answer that doesn't fit the words is an error.
    let e = align_windowed(&l, 3000.0, &mut |_, _, _| Ok(vec![None])).unwrap_err();
    assert!(e.contains("answered"), "{e}");
}
