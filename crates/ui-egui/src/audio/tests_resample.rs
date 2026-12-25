//! The preview's resampling at a Preview Sample Rate other than the device's:
//! continuous across the feeder's blocks (no jump at a join), band-limited, exact block lengths.

use super::block_resample::BlockResampler;
use super::*;

/// The amplitude (dB) of the sine at `hz` in `x`, through a Hann window (its side lobes would
/// hide a spur 43 Hz from a tone).
fn tone_db(x: &[f32], hz: f64, rate: u32) -> f64 {
    let w = std::f64::consts::TAU * hz / f64::from(rate);
    let (mut re, mut im, n) = (0.0f64, 0.0f64, x.len().max(1) as f64);
    for (i, v) in x.iter().enumerate() {
        let h = 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n).cos();
        re += h * f64::from(*v) * (w * i as f64).cos();
        im -= h * f64::from(*v) * (w * i as f64).sin();
    }
    let amp = 2.0 * (re * re + im * im).sqrt() / (0.5 * n);
    20.0 * amp.max(1e-12).log10()
}

/// The left channel of interleaved stereo.
fn left(x: &[f32]) -> Vec<f32> {
    x.iter().step_by(2).copied().collect()
}

/// A 997 Hz tone mixed at 48 kHz for a 44.1 kHz device, fed through the preview's 1024-frame
/// blocks: every block is 1024 frames, and the sound is the tone itself (the ideal 44.1 kHz
/// samples within −60 dB), with no spur at the block rate (≈ 43 Hz) around it. Before, each
/// block restarted from its first whole mix sample: the read position jumped at every join.
#[test]
fn a_tone_mixed_at_48_khz_plays_clean_through_1024_frame_blocks_at_44_1_khz() {
    let (src, cid) = super::tests::sine_comp();
    let (rate, mix) = (44_100u32, 48_000u32);
    let feed = AudioFeed::with_capacity(1 << 20);
    let span = PlaySpan { start: 0, wa: 0, wb: 2 * rate as i64, looping: false };
    let chunks = AudioChunks::default();
    let mut cursor = span.start;
    while cursor < span.wb {
        let before = feed.queued_frames();
        let next = feed_block_sized(&src, cid, &feed, &span, cursor, rate, mix, &chunks, BLOCK, &mut None, None);
        assert_eq!(feed.queued_frames() - before, (next - cursor) as usize, "a block of exactly its frames at {cursor}");
        assert_eq!(next - cursor, BLOCK.min((span.wb - cursor) as usize) as i64);
        cursor = next;
    }
    let mut out = vec![0.0f32; feed.queued_frames() * 2];
    feed.pull(&mut out);
    let l = left(&out);
    // `Sine`'s left channel: 0.1 · sin(2π · 997 · t).
    let ideal: Vec<f32> = (0..l.len()).map(|j| 0.1 * (std::f64::consts::TAU * 997.0 * j as f64 / f64::from(rate)).sin() as f32).collect();
    // From 0.1 s on (the layer's first samples have nothing before them).
    let from = rate as usize / 10;
    let err = l.iter().zip(&ideal).skip(from).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(err < 0.1 * 10f32.powf(-60.0 / 20.0), "the tone itself, within −60 dB: max error {err:e}");
    let body = l.get(from..).unwrap_or_default();
    let block_rate = f64::from(rate) / BLOCK as f64;
    let main = tone_db(body, 997.0, rate);
    for k in 1..=3 {
        for hz in [997.0 - k as f64 * block_rate, 997.0 + k as f64 * block_rate] {
            let spur = tone_db(body, hz, rate) - main;
            assert!(spur < -70.0, "no spur at {hz:.1} Hz (block rate × {k}): {spur:.1} dB");
        }
    }
}

/// A tone above the device's band (23 kHz, mixed at 48 kHz, played at 44.1 kHz) is filtered out,
/// not folded back to 21.1 kHz (the old linear interpolation had no low-pass).
#[test]
fn a_tone_above_the_device_band_is_removed_not_folded() {
    let (rate, mix) = (44_100u32, 48_000u32);
    let tone = |k: i64, m: usize| -> Vec<f32> {
        (0..m as i64).flat_map(|i| [0.5 * (std::f64::consts::TAU * 23_000.0 * (k + i) as f64 / f64::from(mix)).sin() as f32; 2]).collect()
    };
    let mut s = BlockResampler::default();
    let mut out = Vec::new();
    let mut at = 0i64;
    while at < rate as i64 {
        out.extend(s.block(mix, rate, at, BLOCK, tone));
        at += BLOCK as i64;
    }
    let l = left(&out);
    let body = l.get(rate as usize / 10..).unwrap_or_default();
    let folded = tone_db(body, f64::from(rate) - 23_000.0, rate) - 20.0 * 0.5f64.log10();
    assert!(folded < -60.0, "the 21.1 kHz fold image is {folded:.1} dB");
}

/// Blocks that don't follow the last one (a seek, a loop's wrap, a block mixed early) restart the
/// stream on the shared grid: the samples are bit-identical to one continuous stream, so a
/// restart is never heard. Each block also has exactly the frames asked for.
#[test]
fn a_restarted_stream_gives_the_same_samples_as_a_continuous_one() {
    for (mix, rate) in [(48_000u32, 44_100u32), (44_100, 48_000), (96_000, 44_100), (32_000, 48_000)] {
        let tone = |k: i64, m: usize| -> Vec<f32> {
            (0..m as i64)
                .flat_map(|i| {
                    let t = (k + i) as f64 / f64::from(mix);
                    [0.3 * (std::f64::consts::TAU * 1_234.5 * t).sin() as f32, 0.2 * (std::f64::consts::TAU * 6_000.0 * t).cos() as f32]
                })
                .collect()
        };
        let sizes = [256usize, 512, 1024, 1024, 777, 1024, 1];
        let mut cont = BlockResampler::default();
        let mut at = 5_000i64;
        for n in sizes.iter().cycle().take(30) {
            let a = cont.block(mix, rate, at, *n, tone);
            assert_eq!(a.len(), n * 2, "{mix} → {rate}: {n} frames");
            let b = BlockResampler::default().block(mix, rate, at, *n, tone);
            assert_eq!(a, b, "{mix} → {rate}: a block at {at} from a fresh stream");
            at += *n as i64;
        }
    }
}
