//! Detect Beats: the tempo, beats and downbeats
//! of a synthetic beat bed (the regress `beat_bed` recipe: a kick on every beat, a snare on 2 and
//! 4, hats on the eighths, a chord per bar) against its own truth. The regress tool's own
//! `beat_bed` is checked through `audio.detectBeats` in its `beat-markers` workflow.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::TAU;

use effectcraft_effects::audio_feat::{FeatCache, FeatKey, Layout, RATE};
use effectcraft_effects::beat_grid::{self, Grid, Opts};

/// One frame at 30 fps: how close a beat must be.
const FRAME: f64 = 1.0 / 30.0;

/// A beat bed with beats at `beats` (4/4 from the first; the last entry only ends the last bar),
/// stereo interleaved at [`RATE`], half a second of silence after.
fn bed_at(beats: &[f64]) -> Vec<f32> {
    let rate = f64::from(RATE);
    let end = beats.last().copied().unwrap_or(0.0);
    let n = ((end + 0.5) * rate) as usize;
    let mut m = vec![0.0f64; n];
    let mut seed = 0x2350u64;
    let mut noise = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0
    };
    const CHORDS: [[f64; 3]; 4] = [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [261.63, 329.63, 392.0], [196.0, 246.94, 293.66]];
    let fade = 0.03 * rate;
    let beat = |k: usize| beats.get(k).copied().unwrap_or(end);
    for bar in 0..(beats.len() - 1).div_ceil(4) {
        let (a, b) = ((beat(bar * 4) * rate) as usize, ((beat(bar * 4 + 4) * rate) as usize).min(n));
        for i in a..b {
            let t = i as f64 / rate;
            let env = ((i - a) as f64 / fade).min(1.0) * ((b - i) as f64 / fade).min(1.0);
            let tone: f64 = CHORDS[bar % 4].iter().map(|f| (1..=3).map(|h| (TAU * f * f64::from(h) * t).sin() / f64::from(h)).sum::<f64>()).sum();
            m[i] += env * 0.1 * tone / 5.5;
        }
    }
    let mut hit = |at: f64, len: f64, shape: &mut dyn FnMut(f64) -> f64| {
        let s = (at * rate).round() as usize;
        for j in 0..(len * rate) as usize {
            if let Some(v) = m.get_mut(s + j) {
                *v += shape(j as f64 / rate);
            }
        }
    };
    for k in 0..beats.len() - 1 {
        hit(beat(k), 0.25, &mut |t| 0.5 * (TAU * (50.0 * t + 3.0 * (1.0 - (-t / 0.03).exp()))).sin() * (-t / 0.08).exp());
        if k % 2 == 1 {
            hit(beat(k), 0.2, &mut |t| (0.18 * noise() + 0.1 * (TAU * 200.0 * t).sin()) * (-t / 0.06).exp());
        }
        for at in [beat(k), (beat(k) + beat(k + 1)) / 2.0] {
            let mut prev = 0.0;
            hit(at, 0.04, &mut |t| {
                let x = noise();
                let hp = x - prev;
                prev = x;
                0.06 * hp * (-t / 0.012).exp()
            });
        }
    }
    m.iter().flat_map(|v| [*v as f32, *v as f32]).collect()
}

/// `bars` bars at `bpm` from `lead` s: the beat times (with the end) and the audio.
fn bed(bpm: f64, bars: usize, lead: f64) -> (Vec<f32>, Vec<f64>) {
    let beats: Vec<f64> = (0..=bars * 4).map(|k| lead + k as f64 * 60.0 / bpm).collect();
    (bed_at(&beats), beats[..bars * 4].to_vec())
}

/// The grid of interleaved stereo `samples` (a cache of its own, so tests share nothing).
fn grid_of(samples: &[f32], o: &Opts) -> Option<Grid> {
    let cache = FeatCache::new(64 << 20);
    let key = FeatKey { file: 2350, track: 0, layout: Layout::default() };
    let fetch = |first: i64, frames: usize| {
        let a = (first.max(0) as usize * 2).min(samples.len());
        Some(samples[a..(a + frames * 2).min(samples.len())].to_vec())
    };
    let secs = samples.len() as f64 / 2.0 / f64::from(RATE);
    let env = beat_grid::envelope(&cache, &key, [0.0, secs], &fetch, &|_| true)?;
    beat_grid::detect(&env, o)
}

/// Every truth beat has exactly one detected beat within a frame and none is left over: the
/// worst distance (s).
fn check_beats(what: &str, g: &Grid, truth: &[f64]) -> f64 {
    let mut worst: f64 = 0.0;
    for t in truth {
        let e = g.beats.iter().map(|b| (b - t).abs()).fold(f64::INFINITY, f64::min);
        worst = worst.max(e);
    }
    assert!(worst < FRAME, "{what}: a beat {:.1} ms from the truth", worst * 1000.0);
    assert_eq!(g.beats.len(), truth.len(), "{what}: {} beats for {}", g.beats.len(), truth.len());
    worst
}

/// The share of the truth's downbeats (every 4th beat from the first) the grid calls downbeats.
fn downbeats_right(g: &Grid, truth: &[f64]) -> f64 {
    let downs: Vec<f64> = g.beats.iter().enumerate().filter(|(i, _)| g.is_downbeat(*i)).map(|(_, t)| *t).collect();
    let want: Vec<f64> = truth.iter().step_by(4).copied().collect();
    let right = want.iter().filter(|t| downs.iter().any(|d| (d - *t).abs() < FRAME)).count();
    right as f64 / want.len().max(1) as f64
}

/// Bpm within 0.5 %, every beat within a frame at 30 fps, ≥ 90 % of the downbeats,
/// from 72 to 174 bpm (a half / double tempo would fail the bpm).
#[test]
fn tempo_beats_and_downbeats_of_beat_beds() {
    for bpm in [72.0, 90.0, 100.0, 120.0, 128.0, 140.0, 174.0] {
        let (s, truth) = bed(bpm, 16, 0.0);
        let g = grid_of(&s, &Opts::default()).unwrap_or_else(|| panic!("{bpm} bpm: no grid"));
        let err = (g.bpm - bpm).abs() / bpm;
        let worst = check_beats(&format!("{bpm} bpm"), &g, &truth);
        let down = downbeats_right(&g, &truth);
        eprintln!("{bpm} bpm: {:.3} ({:.4} %), steady {}, worst beat {:.1} ms, downbeats {:.0} %", g.bpm, err * 100.0, g.steady, worst * 1000.0, down * 100.0);
        assert!(err < 0.005, "{bpm} bpm: detected {}", g.bpm);
        assert!(g.steady, "{bpm} bpm: a click-steady bed is steady");
        assert!(down >= 0.9, "{bpm} bpm: {:.0} % of the downbeats", down * 100.0);
    }
}

/// Silence before the music: no beats are made up in it, and the bar count starts at the music.
#[test]
fn silence_before_the_music_holds_no_beats() {
    let (s, truth) = bed(120.0, 8, 1.3);
    let g = grid_of(&s, &Opts::default()).unwrap();
    check_beats("1.3 s lead", &g, &truth);
    assert!(downbeats_right(&g, &truth) >= 0.9);
    assert_eq!(g.bar_beat(0), (1, 1), "the first beat is bar 1's downbeat");
}

/// A tempo that drifts (100 → 124 bpm) is not steady: the beats follow the onsets instead of a
/// line, still within a frame.
#[test]
fn a_drifting_tempo_follows_the_onsets() {
    let mut beats = vec![0.0];
    for k in 0..64 {
        let bpm = 100.0 + 24.0 * f64::from(k) / 63.0;
        beats.push(beats[k as usize] + 60.0 / bpm);
    }
    let s = bed_at(&beats);
    let g = grid_of(&s, &Opts::default()).unwrap();
    assert!(!g.steady, "a drifting tempo isn't a straight line");
    check_beats("drift", &g, &beats[..64]);
    assert!((100.0..124.0).contains(&g.bpm), "the median tempo: {}", g.bpm);
}

/// Silence, a too-short sound and an unavailable source give no grid (no panic, nothing made up).
#[test]
fn no_grid_without_a_beat() {
    assert!(grid_of(&vec![0.0; 48_000 * 10 * 2], &Opts::default()).is_none(), "silence");
    let (s, _) = bed(120.0, 1, 0.0);
    assert!(grid_of(&s[..48_000 * 2], &Opts::default()).is_none(), "one second");
    let cache = FeatCache::new(1 << 20);
    let key = FeatKey { file: 2351, track: 0, layout: Layout::default() };
    assert!(beat_grid::envelope(&cache, &key, [0.0, 5.0], &|_, _| None, &|_| true).is_none(), "a failed fetch");
    let (s, _) = bed(120.0, 4, 0.0);
    let fetch = |first: i64, frames: usize| {
        let a = (first.max(0) as usize * 2).min(s.len());
        Some(s[a..(a + frames * 2).min(s.len())].to_vec())
    };
    assert!(beat_grid::envelope(&cache, &key, [0.0, 8.0], &fetch, &|_| false).is_none(), "cancelled");
}

/// `minBpm` / `maxBpm` pick the octave: a 128 bpm bed read between 40 and 80 bpm is 64 bpm.
#[test]
fn the_range_picks_the_octave() {
    let (s, truth) = bed(128.0, 16, 0.0);
    let g = grid_of(&s, &Opts { min_bpm: 40.0, max_bpm: 80.0, ..Opts::default() }).unwrap();
    assert!((g.bpm - 64.0).abs() < 0.32, "{}", g.bpm);
    assert_eq!(g.beats.len(), truth.len() / 2);
    // Every other beat, on the beats.
    assert!(g.beats.iter().all(|b| truth.iter().any(|t| (b - t).abs() < FRAME)));
}

/// A four-minute song played by hand (each beat up to ±6 ms off a steady 128 bpm)
/// is still a steady tempo: the line numbers its beats gap by gap, so a median gap a little off
/// the true period doesn't add up over hundreds of beats into a skipped or doubled beat number.
#[test]
fn a_long_hand_played_song_is_steady() {
    let bpm = 128.0;
    let jitter = |k: usize| ((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f64 / (1u64 << 24) as f64 * 0.012 - 0.006;
    let beats: Vec<f64> = (0..=128 * 4).map(|k| 0.2 + k as f64 * 60.0 / bpm + if k == 0 || k == 512 { 0.0 } else { jitter(k) }).collect();
    let s = bed_at(&beats);
    let g = grid_of(&s, &Opts::default()).unwrap();
    eprintln!("long: {:.4} bpm, steady {}, {} beats", g.bpm, g.steady, g.beats.len());
    assert!(g.steady, "a steady tempo played by hand is steady");
    assert!((g.bpm - bpm).abs() / bpm < 0.001, "{}", g.bpm);
    check_beats("long", &g, &beats[..512]);
}
