//! The audio device path: the ring under the feed, the smoothed clock, the first
//! sound and the feeder's queue.

use std::time::Duration;

use super::*;
use crate::playback_stats::av_offset_ms;

const RATE: u32 = 48_000;
const PERIOD: usize = 480;

/// A point in a simulated run: `s` seconds after a base instant (1 s from now, so it lies after
/// the audio epoch whatever ran first).
fn at(base: web_time::Instant, s: f64) -> web_time::Instant {
    base + Duration::from_secs_f64(s.max(0.0))
}

fn base() -> web_time::Instant {
    let _ = epoch();
    web_time::Instant::now() + Duration::from_secs(1)
}

#[test]
fn an_empty_feed_gives_silence_and_counts_one_underrun_after_the_sound_started() {
    let feed = AudioFeed::default();
    let mut out = vec![1.0f32; PERIOD * 2];
    feed.pull(&mut out);
    assert!(out.iter().all(|s| *s == 0.0), "silence");
    assert_eq!(feed.underruns(), 0, "before the first sound");
    feed.push(&vec![0.25; PERIOD * 2]);
    feed.pull(&mut out);
    assert!(out.iter().all(|s| *s == 0.25));
    out.fill(1.0);
    feed.pull(&mut out);
    assert!(out.iter().all(|s| *s == 0.0), "silence when the ring runs dry");
    assert_eq!(feed.underruns(), 1);
    assert_eq!(feed.consumed(), PERIOD as u64);
}

#[test]
fn a_preview_feed_starts_with_a_whole_period() {
    let feed = AudioFeed::for_rate(RATE);
    feed.start_whole(true);
    let mut out = vec![0.0f32; PERIOD * 2];
    feed.push(&vec![0.5; FIRST_BLOCK * 2]);
    feed.pull(&mut out);
    assert_eq!(feed.consumed(), 0, "256 frames don't start a 480-frame period");
    assert_eq!(feed.underruns(), 0);
    assert_eq!(feed.queued_frames(), FIRST_BLOCK, "kept for the first period");
    feed.push(&vec![0.5; 2 * FIRST_BLOCK * 2]);
    feed.pull(&mut out);
    assert_eq!(feed.consumed(), PERIOD as u64, "a whole period of sound");
    assert!(out.iter().all(|s| *s == 0.5));
    // Once started, a short queue plays what it has (and counts the underrun).
    feed.pull(&mut out);
    assert_eq!(feed.consumed(), (3 * FIRST_BLOCK) as u64);
    assert_eq!(feed.underruns(), 1);

    // A span shorter than a period plays when it is finished.
    let short = AudioFeed::for_rate(RATE);
    short.start_whole(true);
    short.push(&[0.5; 200]);
    short.pull(&mut out);
    assert_eq!(short.consumed(), 0);
    short.finished.store(true, Ordering::Relaxed);
    short.pull(&mut out);
    assert_eq!(short.consumed(), 100);
}

#[test]
fn the_feeder_ramps_its_blocks_up_to_1024() {
    assert_eq!(FIRST_BLOCK, 256);
    assert_eq!(next_block(FIRST_BLOCK), 512);
    assert_eq!(next_block(512), BLOCK);
    assert_eq!(next_block(BLOCK), BLOCK);
}

#[test]
fn a_feed_holds_twice_the_longest_queue() {
    for rate in [44_100, 48_000, 96_000, 192_000] {
        let f = AudioFeed::for_rate(rate);
        assert!(f.queue.capacity() >= 2 * (2 * grown_target(rate) + BLOCK), "{rate}");
    }
    assert_eq!(grown_target(48_000), 48_000);
    assert!(grown_target(48_000) > queue_target(48_000));
}

/// The clock moves between pulls, stays within the pull's real audio, waits for the first sound
/// and never goes back when the device's latency estimate drops.
#[test]
fn the_smoothed_clock_interpolates_within_a_period_and_never_goes_back() {
    let b = base();
    let feed = AudioFeed::with_capacity(1 << 16);
    let clock = SmoothClock::default();
    let p = PERIOD as f64 / f64::from(RATE);
    let mut out = vec![0.0f32; PERIOD * 2];
    // Nothing pulled yet, or only silence: the clock waits.
    assert_eq!(clock.heard(&feed, at(b, 0.0), RATE, 960), 0);
    feed.pull_at(&mut out, at(b, 0.0));
    assert_eq!(clock.heard(&feed, at(b, 0.005), RATE, 960), 0);
    assert_eq!(clock.target(&feed, at(b, 0.005), RATE, 960, 1.0 / 60.0), 0, "no lead before the sound flows");
    // Three periods of sound pulled on time.
    for k in 1..=3 {
        feed.push(&vec![0.1; PERIOD * 2]);
        feed.pull_at(&mut out, at(b, k as f64 * p));
    }
    // After pull 3 (at 30 ms): consumed 1440, latency 960 → 480 heard, + the time since.
    let h = |s: f64| clock.heard(&feed, at(b, s), RATE, 960);
    assert_eq!(h(3.0 * p), 480);
    assert_eq!(h(3.0 * p + 0.005), 480 + 240);
    assert_eq!(h(3.0 * p + 0.009), 480 + 432);
    assert_eq!(h(3.0 * p + 0.030), 480 + 480, "a late pull: held at one period ahead");
    // The latency estimate drops by 2 ms: no step back.
    assert_eq!(clock.heard(&feed, at(b, 3.0 * p + 0.030), RATE, 860), 480 + 480 + 100);
    assert_eq!(clock.heard(&feed, at(b, 3.0 * p + 0.030), RATE, 1060), 480 + 480 + 100, "a rise doesn't take it back");
    // The lead: 1/60 s ahead while the sound flows.
    let t = clock.target(&feed, at(b, 3.0 * p + 0.030), RATE, 860, 1.0 / 60.0);
    assert_eq!(t, 1060 + lead_at(1060), "ramping in over the first half second");
}

/// An underrun: the clock doesn't run ahead of the sound (no lead while it is short) and neither
/// the clock nor the target goes back; both move on when the sound does.
#[test]
fn the_smoothed_clock_holds_through_an_underrun() {
    let b = base();
    let feed = AudioFeed::with_capacity(1 << 16);
    let clock = SmoothClock::default();
    let mut out = vec![0.0f32; PERIOD * 2];
    for k in 0..3 {
        feed.push(&vec![0.1; PERIOD * 2]);
        feed.pull_at(&mut out, at(b, k as f64 * 0.010));
    }
    let lead = 1.0 / 60.0;
    assert_eq!(clock.heard(&feed, at(b, 0.025), RATE, 960), 720);
    assert_eq!(clock.target(&feed, at(b, 0.025), RATE, 960, lead), 720 + lead_at(720));
    // The pull at 30 ms gets 100 frames.
    feed.push(&vec![0.1; 200]);
    feed.pull_at(&mut out, at(b, 0.030));
    assert_eq!(clock.heard(&feed, at(b, 0.039), RATE, 960), 720, "held, not back to 680");
    assert_eq!(clock.target(&feed, at(b, 0.039), RATE, 960, lead), 720 + lead_at(720), "held: no lead while short");
    // The sound flows again.
    feed.push(&vec![0.1; PERIOD * 2]);
    feed.pull_at(&mut out, at(b, 0.040));
    assert_eq!(clock.heard(&feed, at(b, 0.045), RATE, 960), 2020 + 240 - 960);
    assert_eq!(clock.target(&feed, at(b, 0.045), RATE, 960, lead), 1300 + lead_at(1300));
}

/// A device that pulls a lot at once (the UI tests pull by hand) doesn't make the clock run
/// through it at the device rate: at most the time between its last two pulls.
#[test]
fn a_big_pull_doesnt_run_the_clock_ahead() {
    let b = base();
    let feed = AudioFeed::with_capacity(1 << 16);
    let clock = SmoothClock::default();
    let mut out = vec![0.0f32; 24_000 * 2];
    feed.push(&vec![0.1; 48_000 * 2]);
    feed.pull_at(&mut out, at(b, 0.0));
    feed.pull_at(&mut out, at(b, 0.002));
    assert_eq!(clock.heard(&feed, at(b, 0.5), RATE, 0), 48_000 + 192, "twice the 2 ms since the pull before");
}

/// The simulated playback of [`cadence`]: what it showed and how far from the sound.
struct Run {
    /// The frame on screen at each vsync.
    shown: Vec<i64>,
    /// |A/V offset| at each vsync (ms), against the sound heard then.
    offsets: Vec<f64>,
}

/// A 24 fps comp on a 60 Hz display, the device pulling 480-frame periods at 48 kHz with ±1.5 ms
/// of callback jitter (its sound plays evenly: the device reports the latency that matches, as
/// WASAPI's position clock does). Each UI step starts 1 ms after a vsync and its picture is shown
/// at the next one. `smoothed`: this package's clock aimed at the next vsync; else the clock as it
/// was (the frames handed over minus the latency, read at the step).
fn cadence(smoothed: bool, seconds: f64) -> Run {
    let b = base();
    let fps = FrameRate::new(24, 1);
    let span = PlaySpan { start: 0, wa: 0, wb: i64::from(RATE) * 600, looping: false };
    let feed = AudioFeed::with_capacity(1 << 16);
    let clock = SmoothClock::default();
    let p = PERIOD as f64 / f64::from(RATE);
    let vsync = 1.0 / 60.0;
    // The first sample is heard 10 ms after the first pull.
    let delay = 0.010;
    // Deterministic jitter in [-1.5, 1.5] ms.
    let jitter = |k: u64| ((k.wrapping_mul(2_654_435_761) % 3001) as f64 - 1500.0) * 1e-6;
    let heard_true = |t: f64| ((t - delay) * f64::from(RATE)).floor() as i64;
    let mut out = vec![0.0f32; PERIOD * 2];
    let mut latency = 0u64;
    let (mut k, mut j) = (0u64, 1u64);
    let mut picked: Vec<(f64, i64)> = vec![];
    let phase = 0.005;
    while (j as f64) * vsync < seconds {
        let pull_at = k as f64 * p + jitter(k).max(-p / 2.0) + 0.001_6;
        let step_at = j as f64 * vsync + phase + 0.001;
        if pull_at <= step_at {
            feed.push(&vec![0.1; PERIOD * 2]);
            feed.pull_at(&mut out, at(b, pull_at));
            // The device's latency: what was handed over minus what is heard at its callback.
            latency = (feed.consumed() as i64 - heard_true(pull_at)).max(0) as u64;
            k += 1;
        } else {
            let s = if smoothed {
                clock_sample(&span, clock.target(&feed, at(b, step_at), RATE, latency, vsync), 0)
            } else {
                clock_sample(&span, feed.consumed(), latency)
            };
            picked.push((j as f64 * vsync + phase + vsync, frame_of_sample(s, RATE, fps)));
            j += 1;
        }
    }
    // The sound has started by 0.1 s and the lead has grown in by 0.6 s; look from 0.75 s on.
    let picked: Vec<(f64, i64)> = picked.into_iter().filter(|(t, _)| *t > 0.75).collect();
    let offsets = picked.iter().map(|(t, f)| av_offset_ms(*f, heard_true(*t), RATE, fps).abs()).collect();
    Run { shown: picked.into_iter().map(|(_, f)| f).collect(), offsets }
}

/// How many vsyncs each frame stayed on screen (the first and last runs left out: cut).
fn holds(shown: &[i64]) -> Vec<usize> {
    let mut runs = vec![];
    let mut n = 0usize;
    for (i, f) in shown.iter().enumerate() {
        n += 1;
        if shown.get(i + 1) != Some(f) {
            runs.push(n);
            n = 0;
        }
    }
    runs.get(1..runs.len().saturating_sub(1)).map(<[usize]>::to_vec).unwrap_or_default()
}

/// The smoothed clock on a fake 60 Hz vsync: the picture is within one display interval of the
/// sound (p99), and a 24 fps comp shows the even 3:2 cadence (each frame 3 then 2 vsyncs, no
/// other holds). The old stepped clock, read the same way, doesn't.
#[test]
fn the_smoothed_clock_gives_an_even_cadence_and_follows_the_sound() {
    let new = cadence(true, 12.0);
    let p99 = quantile(&new.offsets, 0.99);
    assert!(p99 < 1000.0 / 60.0, "p99 A/V offset {p99:.1} ms");
    let h = holds(&new.shown);
    assert!(h.len() > 200, "{} frames", h.len());
    assert!(h.iter().all(|n| *n == 2 || *n == 3), "holds of 2 or 3 vsyncs only: {h:?}");
    assert!(h.windows(2).all(|w| w[0] != w[1]), "3:2 alternating: {h:?}");
    let steps: Vec<i64> = new.shown.windows(2).map(|w| w[1] - w[0]).collect();
    assert!(steps.iter().all(|d| *d == 0 || *d == 1), "no frame skipped or repeated backwards");

    let old = cadence(false, 12.0);
    let old_p99 = quantile(&old.offsets, 0.99);
    let old_h = holds(&old.shown);
    let irregular = old_h.windows(2).filter(|w| w[0] == w[1] || !(2..=3).contains(&w[0])).count();
    eprintln!("A/V p99: smoothed {p99:.2} ms, stepped {old_p99:.2} ms; stepped clock's irregular holds: {irregular} of {}", old_h.len());
    assert!(old_p99 > p99, "the old clock was further from the sound: {old_p99:.1} against {p99:.1} ms");
    assert!(irregular > 0, "the old clock's cadence was uneven (the test tells them apart)");
}

/// The value at quantile `q` of `v` (nearest rank).
fn quantile(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let i = ((q * s.len() as f64).ceil() as usize).saturating_sub(1).min(s.len().saturating_sub(1));
    s.get(i).copied().unwrap_or(f64::NAN)
}

/// The wrap's block is mixed early once the queue holds 250 ms and the wrap is within the queue.
#[test]
fn the_wrap_block_is_mixed_early_with_a_quarter_second_queued() {
    let span = PlaySpan { start: 0, wa: 0, wb: 96_000, looping: true };
    let target = queue_target(RATE);
    assert!(!wrap_due(&span, 0, target, target, RATE, false), "the wrap is beyond the queue");
    assert!(wrap_due(&span, 96_000 - 20_000, 12_000, target, RATE, false));
    assert!(!wrap_due(&span, 96_000 - 20_000, 11_999, target, RATE, false), "the queue first");
    assert!(!wrap_due(&span, 96_000 - 20_000, 12_000, target, RATE, true), "mixed already");
    assert!(!wrap_due(&PlaySpan { looping: false, ..span }, 96_000 - 20_000, 12_000, target, RATE, false));
}

/// The early wrap block is the same sound as the one mixed at the wrap, and the cursor moves on
/// from it the same way.
#[test]
fn an_early_wrap_block_plays_the_same_samples() {
    let (src, cid) = super::tests::sine_comp();
    let span = PlaySpan { start: 40_000, wa: 0, wb: 48_000, looping: true };
    let chunks = AudioChunks::default();
    let plain = AudioFeed::with_capacity(1 << 18);
    let early = AudioFeed::with_capacity(1 << 18);
    let (mut c1, mut c2) = (span.start, span.start);
    // Mixed before the first block; 8 blocks to the wrap, then 12 after it.
    let (block, taps) = render_block(&src, cid, &early, span.wa, BLOCK, RATE, RATE, &chunks);
    let mut wrap = Some(Mixed { at: span.wa, n: BLOCK, block, taps });
    for k in 0..20 {
        c1 = feed_block_sized(&src, cid, &plain, &span, c1, RATE, RATE, &chunks, BLOCK, &mut None, None);
        c2 = feed_block_sized(&src, cid, &early, &span, c2, RATE, RATE, &chunks, BLOCK, &mut wrap, None);
        assert_eq!(c1, c2);
        assert_eq!(wrap.is_some(), k < 8, "kept until the wrap, used there (block {k})");
    }
    assert_eq!(plain.mix_stats().1, early.mix_stats().1, "the wrap's block wasn't mixed twice");
    let take = |f: &AudioFeed| {
        let mut out = vec![0.0f32; f.queued_frames() * 2];
        f.pull(&mut out);
        out
    };
    let (a, b) = (take(&plain), take(&early));
    assert_eq!(a.len(), b.len());
    assert!(a == b, "the same samples");
}

/// The display lead (1/60 s) at `heard` device frames into the sound.
fn lead_at(heard: u64) -> u64 {
    ((1.0 / 60.0) * f64::from(RATE) * (heard as f64 / (f64::from(RATE) * LEAD_RAMP_SECONDS)).min(1.0)) as u64
}

/// The lead grows in over the first half second of sound, then is the whole display interval.
#[test]
fn the_lead_grows_in_after_the_first_sound() {
    let b = base();
    let feed = AudioFeed::with_capacity(1 << 16);
    let clock = SmoothClock::default();
    let mut out = vec![0.0f32; PERIOD * 2];
    let mut prev = 0;
    for k in 0..100 {
        feed.push(&vec![0.1; PERIOD * 2]);
        feed.pull_at(&mut out, at(b, k as f64 * 0.010));
        let now = at(b, k as f64 * 0.010 + 0.005);
        let h = clock.heard(&feed, now, RATE, 960);
        let t = clock.target(&feed, now, RATE, 960, 1.0 / 60.0);
        assert!(t >= prev, "never back");
        assert!(t - h <= 800, "never more than the lead ahead");
        if h >= 24_000 {
            assert_eq!(t - h, 800, "the whole lead after half a second of sound");
        }
        prev = t;
    }
}

/// A device whose first callback asks for more than the feeder ever queues
/// (its target, half a second) still starts: the whole-period wait used to hold out for a period
/// that never came, so the preview stayed silent until Stop (the feeder waits for the queue to
/// drain, the device for it to fill).
#[test]
fn a_first_period_longer_than_the_queue_target_still_starts() {
    for rate in [44_100, 48_000, 96_000, 192_000] {
        let feed = AudioFeed::for_rate(rate);
        feed.start_whole(true);
        // What the feeder holds at its target: it stops mixing there.
        feed.push(&vec![0.5; queue_target(rate) * 2]);
        let mut out = vec![0.0f32; rate as usize * 2];
        feed.pull(&mut out);
        assert_eq!(feed.consumed(), queue_target(rate) as u64, "{rate} Hz: a 1 s first period plays what is queued");
        assert_eq!(feed.underruns(), 0, "{rate} Hz: the first pull isn't an underrun");
    }
}
