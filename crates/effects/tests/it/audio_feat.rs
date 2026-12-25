//! The audio feature cache (`effectcraft_effects::audio_feat`): analysis, source-time chunks and keys, lookups that
//! interpolate, deterministic smoothing, and its cost (an ignored bench).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::TAU;
use std::sync::atomic::{AtomicUsize, Ordering};

use effectcraft_effects::audio_feat::{CHUNK_HOPS, FeatCache, FeatKey, Feature, Layout, RATE, Smooth};

const SR: f64 = RATE as f64;

fn key(file: u128) -> FeatKey {
    FeatKey { file, track: 0, layout: Layout::default() }
}

/// A fetch of the mono signal `sig(sample)` (both channels).
fn fetch_of(sig: impl Fn(i64) -> f32) -> impl Fn(i64, usize) -> Option<Vec<f32>> {
    move |first, frames| Some((first..first + frames as i64).flat_map(|n| [sig(n), sig(n)]).collect())
}

fn sine(hz: f64, amp: f64) -> impl Fn(i64) -> f32 {
    move |n| (amp * (TAU * hz * n as f64 / SR).sin()) as f32
}

#[test]
fn audio_feat_a_tone_peaks_in_its_band() {
    let l = Layout::default();
    let edges = l.edges();
    for hz in [100.0, 440.0, 1000.0, 5000.0] {
        let c = FeatCache::new(64 << 20);
        let f = c.at(&key(1), 1.0, &fetch_of(sine(hz, 0.5))).unwrap();
        let top = (0..f.bands.len()).max_by(|a, b| f.bands[*a].total_cmp(&f.bands[*b])).unwrap();
        assert!(edges[top] <= hz && hz < edges[top + 1], "{hz} Hz peaks in band {top} ({:.1}-{:.1} Hz)", edges[top], edges[top + 1]);
        // −6 dB sine: 0.9 on the −60…0 dB scale, less where its lobe straddles two bands.
        assert!(f.bands[top] > 0.75 && f.bands[top] < 0.95, "{hz} Hz: {}", f.bands[top]);
    }
}

#[test]
fn audio_feat_a_sine_burst_reads_its_rms_and_peak() {
    let amp = 0.8;
    let burst = move |n: i64| if (48_000..96_000).contains(&n) { sine(1000.0, amp)(n) } else { 0.0 };
    let c = FeatCache::new(64 << 20);
    let fetch = fetch_of(burst);
    let before = c.at(&key(2), 0.5, &fetch).unwrap();
    let during = c.at(&key(2), 1.5, &fetch).unwrap();
    let after = c.at(&key(2), 2.5, &fetch).unwrap();
    assert!(before.rms < 1e-6 && after.rms < 1e-6, "{} {}", before.rms, after.rms);
    assert!((during.rms as f64 - 0.707 * amp).abs() < 0.01 * amp, "rms {}", during.rms);
    assert!((during.peak as f64 - amp).abs() < 0.01, "peak {}", during.peak);
}

#[test]
fn audio_feat_an_impulse_train_gives_an_onset_per_impulse() {
    // Short clicks every 0.5 s from 0.25 s, over a quiet noise-free floor.
    let clicks: Vec<i64> = (0..8).map(|i| 12_000 + i * 24_000).collect();
    let cl = clicks.clone();
    let sig = move |n: i64| if cl.iter().any(|&c| (c..c + 16).contains(&n)) { 0.9 } else { 0.0 };
    let c = FeatCache::new(64 << 20);
    let k = key(3);
    let fetch = fetch_of(sig);
    let hop = i64::from(k.layout.hop);
    for &click in &clicks {
        let kc = click / hop;
        // The strongest onset within ±0.2 s of the click sits within one hop of it.
        let around: Vec<(i64, f32)> = (kc - 18..=kc + 18).map(|h| (h, c.hop(&k, h, &fetch).unwrap().onset)).collect();
        let (best, v) = around.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        assert!((best - kc).abs() <= 1, "click at hop {kc}: onset peak at hop {best}");
        assert!(v > 0.5, "click at hop {kc}: onset {v}");
        // Between clicks the onset is quiet.
        let mid = c.hop(&k, kc + 23, &fetch).unwrap().onset;
        assert!(mid < 0.05, "between clicks: {mid}");
    }
}

#[test]
fn audio_feat_one_key_is_one_analysis_whoever_asks() {
    let c = FeatCache::new(64 << 20);
    let calls = AtomicUsize::new(0);
    let sig = sine(220.0, 0.3);
    let counted = |first: i64, frames: usize| {
        calls.fetch_add(1, Ordering::SeqCst);
        fetch_of(&sig)(first, frames)
    };
    // Two layers of one file at different comp positions read the same source time: one chunk.
    let a = c.at(&key(4), 3.0, &counted).unwrap();
    let b = c.at(&key(4), 3.0, &fetch_of(&sig)).unwrap();
    assert_eq!(a, b);
    assert_eq!(c.analyses(), 1);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    // A different audio track or file stamp is a new key.
    let other_track = FeatKey { track: 1, ..key(4) };
    c.at(&other_track, 3.0, &fetch_of(&sig)).unwrap();
    c.at(&key(5), 3.0, &fetch_of(&sig)).unwrap();
    assert_eq!(c.analyses(), 3);
}

#[test]
fn audio_feat_a_failed_fetch_is_not_cached() {
    let c = FeatCache::new(64 << 20);
    assert!(c.at(&key(6), 1.0, &|_, _| None).is_none());
    assert!(c.at(&key(6), 1.0, &fetch_of(sine(300.0, 0.5))).is_some(), "the next good fetch analyses");
    assert_eq!(c.analyses(), 2);
}

#[test]
fn audio_feat_the_lru_stays_under_its_bound() {
    let cap = 400_000;
    let c = FeatCache::new(cap);
    let fetch = fetch_of(|_| 0.0);
    let chunk_s = CHUNK_HOPS as f64 * Layout::default().hop_s();
    for i in 0..6 {
        c.at(&key(7), (i as f64 + 0.5) * chunk_s, &fetch).unwrap();
        assert!(c.bytes() <= cap, "chunk {i}: {} bytes", c.bytes());
    }
    assert_eq!(c.analyses(), 6);
    // The oldest chunk was dropped: asking again analyses it again.
    c.at(&key(7), 0.5 * chunk_s, &fetch).unwrap();
    assert_eq!(c.analyses(), 7);
}

#[test]
fn audio_feat_lookups_interpolate_between_hops() {
    // A tone whose level rises slowly: the rms changes from hop to hop.
    let sig = |n: i64| (n as f64 / (4.0 * SR)).min(1.0) as f32 * sine(1000.0, 1.0)(n);
    let c = FeatCache::new(64 << 20);
    let k = key(8);
    let l = k.layout;
    let fetch = fetch_of(sig);
    for h in [100i64, 1023, 1024, 2000] {
        let on = c.at(&k, l.hop_time(h), &fetch).unwrap();
        assert_eq!(on, c.hop(&k, h, &fetch).unwrap(), "a lookup on hop {h} is that hop");
        let next = c.hop(&k, h + 1, &fetch).unwrap();
        let quarter = c.at(&k, l.hop_time(h) + l.hop_s() / 4.0, &fetch).unwrap();
        let want = on.rms + (next.rms - on.rms) * 0.25;
        assert!((quarter.rms - want).abs() < 1e-6, "hop {h}: {} vs {want}", quarter.rms);
        assert_ne!(quarter.rms, on.rms, "no step at the hop");
    }
    // Densely sampled, every step is a sixteenth of the change between its two hops.
    let h0 = (1.0 / l.hop_s()) as i64;
    let max_hop = (h0..h0 + 30).map(|h| (c.hop(&k, h + 1, &fetch).unwrap().rms - c.hop(&k, h, &fetch).unwrap().rms).abs()).fold(0.0f32, f32::max);
    let start = l.hop_time(h0);
    let step = l.hop_s() / 16.0;
    let mut prev = c.at(&k, start, &fetch).unwrap().rms;
    for i in 1..400 {
        let v = c.at(&k, start + i as f64 * step, &fetch).unwrap().rms;
        assert!((v - prev).abs() <= max_hop / 16.0 + 1e-6, "step {i}: {prev} → {v} (hop change ≤ {max_hop})");
        prev = v;
    }
}

#[test]
fn audio_feat_band_averages_a_hz_range() {
    let c = FeatCache::new(64 << 20);
    let k = key(9);
    let fetch = fetch_of(sine(100.0, 0.5));
    let f = c.at(&k, 1.0, &fetch).unwrap();
    let edges = k.layout.edges();
    let i = (0..edges.len() - 1).find(|i| edges[*i] <= 100.0 && 100.0 < edges[i + 1]).unwrap();
    let exact = c.band(&k, 1.0, [edges[i] as f32, edges[i + 1] as f32], &fetch).unwrap();
    assert!((exact - f.bands[i]).abs() < 1e-4, "{exact} vs {}", f.bands[i]);
    // Half of band i and all of band i + 1: weights 1/3, 2/3.
    let mid = (edges[i] * edges[i + 1]).sqrt() as f32;
    let two = c.band(&k, 1.0, [mid, edges[i + 2] as f32], &fetch).unwrap();
    let want = f.bands[i] / 3.0 + f.bands[i + 1] * 2.0 / 3.0;
    assert!((two - want).abs() < 1e-3, "{two} vs {want}");
    assert!(c.band(&k, 1.0, [20_000.0, 22_000.0], &fetch).is_none(), "no band there");
}

/// A deterministic shuffle (xorshift).
fn shuffled(n: usize) -> Vec<usize> {
    let mut v: Vec<usize> = (0..n).collect();
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    for i in (1..n).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v.swap(i, (s % (i as u64 + 1)) as usize);
    }
    v
}

#[test]
fn audio_feat_smoothed_values_do_not_depend_on_render_order() {
    // Beats of a 150 Hz tone, 0.25 s on / 0.25 s off.
    let sig = |n: i64| if (n / 12_000) % 2 == 0 { sine(150.0, 0.7)(n) } else { 0.0 };
    let sm = Smooth { attack: 0.01, release: 0.15, window: None };
    let k = key(10);
    let fetch = fetch_of(sig);
    let times: Vec<f64> = (0..300).map(|f| f as f64 / 30.0).collect();
    let in_order: Vec<f32> = {
        let c = FeatCache::new(64 << 20);
        times.iter().map(|t| c.smoothed(&k, *t, Feature::Rms, sm, &fetch).unwrap()).collect()
    };
    let c = FeatCache::new(64 << 20);
    let mut random = vec![0.0f32; times.len()];
    for i in shuffled(times.len()) {
        random[i] = c.smoothed(&k, times[i], Feature::Rms, sm, &fetch).unwrap();
    }
    assert_eq!(in_order, random);
    let bands = Feature::Bands { lo_hz: 100.0, hi_hz: 200.0 };
    for i in shuffled(times.len()).into_iter().take(40) {
        let fresh = FeatCache::new(64 << 20).smoothed(&k, times[i], bands, sm, &fetch).unwrap();
        assert_eq!(c.smoothed(&k, times[i], bands, sm, &fetch).unwrap(), fresh, "frame {i}");
    }
}

#[test]
fn audio_feat_a_level_step_rises_with_the_attack_time() {
    let step_at = 512 * 94; // a hop boundary
    let sig = move |n: i64| if n >= step_at { sine(1000.0, 1.0)(n) } else { 0.0 };
    let attack = 0.1;
    let sm = Smooth { attack, release: 0.3, window: None };
    let c = FeatCache::new(64 << 20);
    let k = key(11);
    let fetch = fetch_of(sig);
    let full = c.at(&k, 3.0, &fetch).unwrap().rms;
    let t0 = step_at as f64 / SR;
    let hop = k.layout.hop_s();
    let at = |t: f64| c.smoothed(&k, t, Feature::Rms, sm, &fetch).unwrap() / full;
    assert!(at(t0 + attack - hop) <= 0.632, "{}", at(t0 + attack - hop));
    assert!(at(t0 + attack + hop) >= 0.632, "{}", at(t0 + attack + hop));
    assert!(at(t0 + 1.5) > 0.99, "settles: {}", at(t0 + 1.5));
}

#[test]
#[ignore = "bench: cargo test -p effectcraft-effects --profile gate --test it audio_feat_ten_minutes -- --ignored --nocapture"]
fn audio_feat_ten_minutes() {
    // 10 minutes of a tone with clicks: every chunk analysed on this thread.
    let sig = |n: i64| sine(440.0, 0.3)(n) + if n % 24_000 < 16 { 0.6 } else { 0.0 };
    let fetch = fetch_of(sig);
    let c = FeatCache::new(256 << 20);
    let k = key(12);
    let chunk_s = CHUNK_HOPS as f64 * k.layout.hop_s();
    let chunks = (600.0 / chunk_s).ceil() as usize;
    // The fetch itself (synthesising the samples) isn't the analysis: time it apart.
    let t = std::time::Instant::now();
    for i in 0..chunks {
        let s0 = (i as f64 * chunk_s * SR) as i64;
        std::hint::black_box(fetch(s0, (chunk_s * SR) as usize + 50_000));
    }
    let synth = t.elapsed();
    let t = std::time::Instant::now();
    for i in 0..chunks {
        c.at(&k, (i as f64 + 0.5) * chunk_s, &fetch).unwrap();
    }
    let total = t.elapsed();
    let n = 200_000;
    let t = std::time::Instant::now();
    for i in 0..n {
        std::hint::black_box(c.at(&k, 1.0 + (i % 5000) as f64 * 0.01, &fetch));
    }
    let per = t.elapsed() / n;
    println!("audio_feat_ten_minutes: {chunks} chunks in {total:?} (of which ~{synth:?} synthesising samples); lookup {per:?}");
    assert!(total.saturating_sub(synth).as_secs_f64() <= 1.5, "analysis {:?}", total.saturating_sub(synth));
}

// ---------------------------------------------------------------- onsets

/// A kick drum `t` seconds after its hit: a decaying 50 Hz body with a falling pitch (silent
/// outside 0..0.3 s).
fn kick(t: f64) -> f32 {
    if !(0.0..0.3).contains(&t) {
        return 0.0;
    }
    (0.9 * (-t / 0.08).exp() * (TAU * (50.0 * t + 2.4 * (1.0 - (-t / 0.02).exp()))).sin()) as f32
}

/// Kicks at 120 BPM from 0.48 s.
fn beats(n: i64) -> f32 {
    let t = n as f64 / SR;
    let k = ((t - 0.48) / 0.5).floor();
    if k < 0.0 { 0.0 } else { kick(t - 0.48 - k * 0.5) }
}

#[test]
fn audio_feat_onsets_find_one_per_beat() {
    let c = FeatCache::new(64 << 20);
    let k = key(20);
    let fetch = fetch_of(beats);
    let found = c.onsets(&k, [0.0, 8.0], 0.35, 0.08, &fetch).unwrap();
    let want: Vec<f64> = (0..16).map(|i| 0.48 + 0.5 * i as f64).collect();
    assert_eq!(found.len(), want.len(), "{found:?}");
    for (o, w) in found.iter().zip(&want) {
        assert!((o.time - w).abs() <= 2.0 * k.layout.hop_s(), "onset at {} for the kick at {w}", o.time);
        assert!(o.strength > 0.35 && o.strength <= 1.0);
        assert_eq!(o.time, k.layout.hop_time(o.index));
    }
}

#[test]
fn audio_feat_an_onset_keeps_its_index_whatever_the_search_window() {
    let c = FeatCache::new(64 << 20);
    let k = key(21);
    let fetch = fetch_of(beats);
    let all = c.onsets(&k, [0.0, 8.0], 0.35, 0.08, &fetch).unwrap();
    for start in [4.0, 4.2, 6.97] {
        let late = c.onsets(&k, [start, 8.0], 0.35, 0.08, &fetch).unwrap();
        let tail: Vec<_> = all.iter().filter(|o| o.time >= start).copied().collect();
        assert_eq!(late, tail, "searched from {start}");
    }
    // A fresh cache (another chunk order) finds the same.
    let fresh = FeatCache::new(64 << 20).onsets(&k, [5.0, 6.0], 0.35, 0.08, &fetch).unwrap();
    assert_eq!(fresh, all.iter().filter(|o| (5.0..=6.0).contains(&o.time)).copied().collect::<Vec<_>>());
}

#[test]
fn audio_feat_a_steady_quiet_tone_has_no_onsets() {
    let c = FeatCache::new(64 << 20);
    let found = c.onsets(&key(22), [1.0, 5.0], 0.35, 0.08, &fetch_of(sine(330.0, 0.05))).unwrap();
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn audio_feat_the_gap_keeps_the_strongest_of_close_onsets() {
    // A weak click 40 ms before a strong one: only the strong one is kept with an 80 ms gap.
    let sig = |n: i64| match n {
        48_000..48_016 => 0.2,
        49_920..49_936 => 0.9,
        _ => 0.0,
    };
    let c = FeatCache::new(64 << 20);
    let k = key(23);
    let fetch = fetch_of(sig);
    let near = c.onsets(&k, [0.5, 1.5], 0.0, 0.08, &fetch).unwrap();
    let strong: Vec<_> = near.iter().filter(|o| o.strength > 0.35).collect();
    assert_eq!(strong.len(), 1, "{near:?}");
    assert!((strong[0].time - 49_920.0 / SR).abs() < 2.0 * k.layout.hop_s(), "{near:?}");
    let both = c.onsets(&k, [0.5, 1.5], 0.0, 0.0, &fetch).unwrap();
    assert!(both.len() > near.len(), "no gap keeps both: {both:?}");
}

#[test]
fn audio_feat_smoothed_from_starts_the_follower_from_silence_where_the_sound_is_heard() {
    // A bound inside the window: the level at the bound is 0 and attacks from it.
    let c = FeatCache::new(64 << 20);
    let k = key(0x3374);
    let fetch = fetch_of(sine(1000.0, 0.8));
    let sm = Smooth { attack: 0.02, release: 0.1, window: None };
    let steady = c.smoothed(&k, 3.0, Feature::Rms, sm, &fetch).unwrap();
    assert!(steady > 0.5);
    let from = |t: f64, bound: f64| c.smoothed_from(&k, t, bound, Feature::Rms, sm, &fetch).unwrap();
    // A bound before the window changes nothing, bit for bit.
    assert_eq!(from(3.0, 0.5), steady);
    assert_eq!(from(3.0, f64::NEG_INFINITY), steady);
    assert_eq!(from(3.0, f64::NAN), steady);
    // At the bound: silence. Then the attack: 5 ms in is a fraction of the level, 0.3 s in is it.
    assert_eq!(from(3.0, 3.0), 0.0);
    let (a, b, d) = (from(3.005, 3.0), from(3.05, 3.0), from(3.3, 3.0));
    assert!(a > 0.0 && a < 0.35 * steady, "5 ms after: {a} of {steady}");
    assert!(a < b && b < d && d > 0.95 * steady, "{a} {b} {d}");
    // Before the bound nothing is heard.
    assert_eq!(from(2.99, 3.0), 0.0);
}

#[test]
fn audio_feat_smoothed_from_equals_a_fresh_start_where_the_sound_begins() {
    // The tone begins at 3 s; following it from 3 s is the follower over a signal that was
    // silent before (the first heard hop is reached from `from`, not a whole hop earlier).
    let c = FeatCache::new(64 << 20);
    let k = key(0x3375);
    let begins = move |n: i64| if n >= 144_000 { sine(1000.0, 0.8)(n) } else { 0.0 };
    let tone = fetch_of(sine(1000.0, 0.8));
    let fresh = fetch_of(begins);
    let sm = Smooth { attack: 0.02, release: 0.1, window: None };
    // The bounded follower starts at 3.000 s exactly, the fresh one a half hop earlier (a hop's
    // value stands for the hop before its centre): close, and closer as the attack settles.
    for (t, tol) in [(3.02, 0.2), (3.1, 0.1), (3.25, 0.1)] {
        let bounded = c.smoothed_from(&k, t, 3.0, Feature::Rms, sm, &tone).unwrap();
        let start = FeatCache::new(64 << 20).smoothed(&key(0x3376), t, Feature::Rms, sm, &fresh).unwrap();
        assert!((bounded - start).abs() < tol * start.max(0.05), "t {t}: bounded {bounded} vs fresh {start}");
    }
}

#[test]
fn audio_feat_smoothed_back_is_the_forward_follower_of_the_mirrored_sound() {
    // A reversed layer's follower runs down the source: over a signal it is the
    // forward follower over the signal mirrored about source M (hop k ↔ hop 2M / hop − 1 − k),
    // with or without a bound (the in point's source time, mirrored too).
    let hop = i64::from(Layout::default().hop);
    let m = 400 * hop; // samples
    let ms = m as f64 / SR;
    let burst =
        move |n: i64| if (60_000..110_000).contains(&n) { (0.8 * (TAU * 700.0 * n as f64 / SR).sin() * (1.0 + (n % 977) as f64 / 977.0)) as f32 } else { 0.0 };
    let mirrored = move |n: i64| burst(2 * m - 1 - n);
    let (c, cm) = (FeatCache::new(64 << 20), FeatCache::new(64 << 20));
    let (fetch, fetch_m) = (fetch_of(burst), fetch_of(mirrored));
    let sm = Smooth { attack: 0.01, release: 0.15, window: None };
    for t in [1.0, 1.26, 1.5, 2.3, 2.31234, 2.4, 2.9] {
        for from in [f64::INFINITY, t, t + 0.004, t + 0.3, 2.35] {
            let back = c.smoothed_back(&key(0x3384), t, from, Feature::Rms, sm, &fetch).unwrap();
            let fwd = cm.smoothed_from(&key(0x3385), 2.0 * ms - t, 2.0 * ms - from, Feature::Rms, sm, &fetch_m).unwrap();
            assert!((back - fwd).abs() < 1e-4, "t {t} from {from}: back {back} vs mirrored {fwd}");
        }
    }
    // Before the in point's source time (a later comp time, unheard yet) nothing; at it silence.
    assert_eq!(c.smoothed_back(&key(0x3384), 2.0, 2.0, Feature::Rms, sm, &fetch).unwrap(), 0.0);
    assert!(c.smoothed_back(&key(0x3384), 1.5, f64::INFINITY, Feature::Rms, sm, &fetch).unwrap() > 0.3);
}
