use super::*;

const QUIET: f32 = -70.0;
const VOICE: f32 = -15.0;

/// An envelope of `secs` seconds at `QUIET` with speech (`VOICE`) in `spans` (seconds).
fn env(secs: f64, spans: &[(f64, f64)]) -> Envelope {
    let mut db = vec![QUIET; (secs / HOP).round() as usize];
    for &(a, b) in spans {
        for i in Envelope::index(a)..Envelope::index(b) {
            if let Some(v) = db.get_mut(i) {
                *v = VOICE;
            }
        }
    }
    Envelope { db, zcr: vec![] }
}

/// The defaults without the lag (the snapping alone).
fn o() -> SnapOpts {
    SnapOpts { lag: 0.0, ..SnapOpts::default() }
}

fn w(text: &str, s: f64, e: f64) -> Word {
    Word::new(text, Tick::from_seconds_f64(s), Tick::from_seconds_f64(e))
}

fn times(words: &[Word]) -> Vec<(f64, f64)> {
    words.iter().map(|w| ((w.start.seconds() * 1000.0).round() / 1000.0, (w.end.seconds() * 1000.0).round() / 1000.0)).collect()
}

fn ordered(words: &[Word]) {
    let min = Tick::from_seconds_f64(MIN_WORD) - Tick(2);
    for x in words {
        assert!(x.end - x.start >= min, "{:?}", times(words));
    }
    for p in words.windows(2) {
        assert!(p[0].end <= p[1].start, "{:?}", times(words));
    }
}

/// A word that starts in the pause before it (Whisper's boundary sat where the earlier speech
/// stopped) starts where the speech comes back; never earlier.
#[test]
fn a_start_in_a_pause_moves_to_the_onset() {
    // Speech 1.0-2.0, pause, speech 2.6-3.4.
    let e = env(6.0, &[(1.0, 2.0), (2.6, 3.4)]);
    let mut words = vec![w("Hello", 1.0, 2.02), w("there", 2.02, 3.4)];
    snap_words(&mut words, &e, &o());
    assert_eq!(times(&words), vec![(1.0, 2.0), (2.6, 3.4)]);
    ordered(&words);
}

/// The onset is past the word (it can't be this word's) or further than `later`: kept.
#[test]
fn an_onset_outside_the_window_is_ignored() {
    let e = env(6.0, &[(1.0, 1.5), (3.5, 4.0)]);
    // "word" lies wholly in the pause (the next sound is someone else's): its start stays.
    let mut words = vec![w("word", 2.0, 2.5)];
    snap_words(&mut words, &e, &o());
    assert_eq!(times(&words), vec![(2.0, 2.5)]);
    // A long word whose speech comes back 1.2 s in: beyond `later` (0.8 s).
    let mut words = vec![w("long", 2.3, 4.0)];
    snap_words(&mut words, &e, &o());
    assert_eq!(times(&words)[0].0, 2.3);
}

/// Music or noise under the voice: the level doesn't tell speech from the rest, nothing moves.
#[test]
fn a_music_bed_leaves_the_times_alone() {
    let mut e = env(6.0, &[(1.0, 2.0), (2.6, 3.4)]);
    for v in &mut e.db {
        *v = if *v == QUIET { -21.0 } else { -14.0 };
    }
    let mut words = vec![w("Hello", 1.0, 2.02), w("there", 2.02, 3.4)];
    let before = times(&words);
    // With the defaults: not even the lag.
    assert_eq!(snap_words(&mut words, &e, &SnapOpts::default()), 0);
    assert_eq!(times(&words), before);
    // Not analysed (NaN), or silent audio: the same.
    for e in [Envelope { db: vec![f32::NAN; 600], zcr: vec![] }, env(6.0, &[])] {
        let mut words = vec![w("Hello", 1.0, 2.02), w("there", 2.02, 3.4)];
        assert_eq!(snap_words(&mut words, &e, &SnapOpts::default()), 0);
        assert_eq!(times(&words), before);
    }
}

/// A start a little after its onset (a pause right before it) moves back to the onset, never
/// before the earlier word's end.
#[test]
fn a_late_start_moves_back_to_its_onset() {
    let e = env(6.0, &[(1.0, 1.8), (2.5, 3.4)]);
    let mut words = vec![w("one", 1.0, 1.8), w("two", 2.58, 3.4)];
    snap_words(&mut words, &e, &o());
    assert_eq!(times(&words)[1].0, 2.5);
    // Further back than `earlier` (0.12 s): kept.
    let mut words = vec![w("one", 1.0, 1.8), w("two", 2.7, 3.4)];
    snap_words(&mut words, &e, &o());
    assert_eq!(times(&words)[1].0, 2.7);
    // The earlier word ends after the onset: the start doesn't go before it.
    let mut words = vec![w("one", 1.0, 2.55), w("two", 2.58, 3.4)];
    snap_words(&mut words, &e, &o());
    assert!(words[1].start >= words[0].end, "{:?}", times(&words));
    ordered(&words);
}

/// The earlier word's last sound runs a little past the boundary, then a pause: the next word
/// still starts at its own onset, and the earlier word ends where its sound stops.
#[test]
fn a_tail_of_the_earlier_word_is_not_this_words_start() {
    let e = env(6.0, &[(1.0, 2.05), (2.5, 3.4)]);
    let mut words = vec![w("one", 1.0, 2.0), w("two", 2.0, 3.4)];
    snap_words(&mut words, &e, &o());
    assert_eq!(times(&words), vec![(1.0, 2.05), (2.5, 3.4)]);
}

/// A caption's last word hanging into the pause ends where the speech stops; one cut while the
/// sound goes on ends where it stops, never past the next word's start.
#[test]
fn last_word_ends_follow_the_speech() {
    let e = env(8.0, &[(1.0, 2.0), (3.0, 3.5), (3.6, 4.2)]);
    let mut words = vec![w("hanging", 1.0, 2.6), w("cut", 3.0, 3.3), w("next", 3.6, 4.2)];
    snap_words(&mut words, &e, &o());
    assert_eq!(times(&words), vec![(1.0, 2.0), (3.0, 3.5), (3.6, 4.2)]);
    // Sound running on into the next word: the end stays at the next start.
    let e = env(8.0, &[(1.0, 3.0)]);
    let mut words = vec![w("a", 1.0, 1.9), w("b", 2.0, 3.0)];
    snap_words(&mut words, &e, &o());
    assert_eq!(times(&words)[0].1, 1.9);
    ordered(&words);
}

/// Continuous speech (no pauses): nothing to snap to, Whisper's interior times stay as they are.
#[test]
fn continuous_speech_keeps_interior_times() {
    let e = env(6.0, &[(1.0, 4.0)]);
    let mut words = vec![w("a", 1.0, 1.4), w("b", 1.4, 2.1), w("c", 2.1, 2.9), w("d", 2.9, 4.0)];
    let before = times(&words);
    snap_words(&mut words, &e, &o());
    assert_eq!(times(&words), before);
}

/// Regression for the bias: Whisper's DTW gives contiguous words whose boundary sits where the
/// earlier word's sound stops, so every word after a pause started in the pause (measured: caption
/// starts 0.15-0.17 s early in the median). After snapping, starts after pauses are at the
/// onsets and every word stays ordered, apart and at least `MIN_WORD` long.
#[test]
fn dtw_boundaries_in_pauses_no_longer_start_early() {
    // Ten phrases: speech 0.9 s, pauses of 0.2-0.65 s between them.
    let mut spans = vec![];
    let mut t = 0.5;
    for k in 0..10 {
        spans.push((t, t + 0.9));
        t += 0.9 + 0.2 + 0.05 * k as f64;
    }
    let e = env(t + 2.0, &spans);
    // Two words per phrase, DTW style: each word ends where the next starts, the boundary at the
    // end of the earlier speech (+ 20 ms).
    let mut words = vec![];
    for (k, &(a, b)) in spans.iter().enumerate() {
        let s = if k == 0 { a - 0.1 } else { spans[k - 1].1 + 0.02 };
        let mid = (a + b) / 2.0;
        words.push(w("x", s, mid));
        let next = if k + 1 < spans.len() { b + 0.02 } else { b };
        words.push(w("y", mid, next));
    }
    let early: Vec<f64> = spans.iter().zip(words.iter().step_by(2)).map(|(sp, w)| w.start.seconds() - sp.0).collect();
    assert!(early.iter().all(|d| *d < -0.05), "the case: starts in the pauses {early:?}");
    // With the defaults (the lag too), as Auto Captions runs it.
    snap_words(&mut words, &e, &SnapOpts::default());
    for (sp, w) in spans.iter().zip(words.iter().step_by(2)) {
        assert!((w.start.seconds() - sp.0).abs() < 0.011, "{:?} vs {sp:?}", times(&words));
    }
    // Each phrase's last word ends where its speech stops (it hung 20 ms into the pause).
    for (sp, w) in spans.iter().zip(words.iter().skip(1).step_by(2)) {
        assert!((w.end.seconds() - sp.1).abs() < 0.011, "{:?} vs {sp:?}", times(&words));
    }
    ordered(&words);
}

/// The lag: inside continuous speech every time moves 40 ms later, in order.
#[test]
fn the_lag_moves_continuous_speech_later() {
    // Speech with 30 ms dips between syllables every 200 ms (no pause long enough to snap to).
    let mut e = env(6.0, &[(0.5, 4.5)]);
    for k in 0..20 {
        for i in 60 + 20 * k..63 + 20 * k {
            e.db[i] = -40.0;
        }
    }
    let mut words = vec![w("a", 1.0, 1.4), w("b", 1.4, 2.1), w("c", 2.1, 2.9), w("d", 2.9, 4.0)];
    snap_words(&mut words, &e, &SnapOpts::default());
    assert_eq!(times(&words), vec![(1.04, 1.44), (1.44, 2.14), (2.14, 2.94), (2.94, 4.04)]);
    // A first word 40 ms past its onset (silence before) goes back to the onset.
    let e = env(6.0, &[(1.0, 4.5)]);
    let mut words = vec![w("a", 1.0, 1.4), w("b", 1.4, 2.1)];
    snap_words(&mut words, &e, &SnapOpts::default());
    assert_eq!(times(&words), vec![(1.0, 1.44), (1.44, 2.14)]);
}

/// Words squeezed together stay ordered, apart and long enough whatever the envelope says.
#[test]
fn words_stay_ordered_on_a_busy_envelope() {
    // Speech flickering every 30-70 ms.
    let spans: Vec<(f64, f64)> = (0..80).map(|k| (0.5 + k as f64 * 0.07, 0.5 + k as f64 * 0.07 + 0.03 + 0.01 * (k % 3) as f64)).collect();
    let e = env(8.0, &spans);
    let mut words: Vec<Word> = (0..40).map(|k| w("w", 0.45 + k as f64 * 0.13, 0.45 + k as f64 * 0.13 + 0.12)).collect();
    snap_words(&mut words, &e, &o());
    ordered(&words);
}
