//! Preserve Pitch: WSOLA on an absolute grid. A child of `audio.rs` (it uses its private mix
//! types), kept in its own file so upstream's changes there merge cleanly.
//!
//! A layer with `audio/preservePitch` on and a constant stretch (Time Stretch, the Edit view's
//! speed) is rebuilt from 20 ms frames of the source played at its own rate, Hann-windowed and
//! overlapped every 10 ms on the **absolute comp-sample grid**: frame `m` covers comp samples
//! `[m·H, m·H + N)` and reads the source from its nominal position (the source position of its
//! centre, minus half a frame) shifted by up to ±8 ms, choosing the shift whose start best matches
//! the previous frame's natural continuation (cross-correlation, every 4th lag, then the 7 lags
//! around the best). The chain of choices restarts at a sync frame every 100 ms (shift 0), and a
//! block computes it from the last sync frame at or before its first frame, so any split into
//! blocks gives the same samples.

use effectcraft_project::Layer;
use effectcraft_time::Tick;

use super::MixEnv;
use super::resample::source_pos;

/// Frames between sync frames (100 ms at the 10 ms hop).
const SYNC: i64 = 10;

/// (frame length N, hop H, search reach T) in samples at `rate`: 20 ms, 10 ms, 8 ms.
fn shape(rate: u32) -> (i64, i64, i64) {
    let r = i64::from(rate.max(1));
    let hop = ((r + 50) / 100).max(2);
    (2 * hop, hop, ((r * 8 + 500) / 1000).max(1))
}

/// How far a block of comp samples `[a, b)` reads: from the source position
/// of comp sample `a − before` to that of `b + after`, `pad` source samples more each side (the
/// processed-audio cache's Source mode builds these chunks too).
pub(super) fn reach(rate: u32) -> (i64, i64, i64) {
    let (n, hop, t) = shape(rate);
    ((SYNC + 2) * hop + n, n + hop, n + t + hop + 4)
}

/// The most source samples one block may read (a stretch to 1 % reads 100× its length; past this
/// the layer stays silent rather than reading minutes of source).
const MAX_READ: i64 = 1 << 24;

impl MixEnv<'_> {
    /// Comp samples `i0 + a .. i0 + b` of layer `l` (a constant stretch at `speed` source samples
    /// per comp sample, `speed > 0`) at the source's pitch, written to `out` (interleaved, indexed
    /// from `i0`). See the module docs.
    pub(super) fn layer_wsola(&self, l: &Layer, i0: i64, a: usize, b: usize, out: &mut [f32]) {
        let rate = self.rate;
        let (n, hop, reach) = shape(rate);
        let (i_a, i_b) = (i0 + a as i64, i0 + b as i64);
        if i_a >= i_b {
            return;
        }
        // The frames that overlap the block, and the sync frame their chain starts from.
        let first = (i_a - n).div_euclid(hop) + 1;
        let last = (i_b - 1).div_euclid(hop);
        let sync = first.div_euclid(SYNC) * SYNC;
        let nominal = |m: i64| {
            let (j, f) = source_pos(l, m * hop + n / 2, rate, Tick::ZERO);
            j + i64::from(f >= 0.5) - n / 2
        };
        let lo = nominal(sync) - reach - 4;
        let hi = nominal(last) + n + reach + hop + 4;
        let len = hi - lo;
        if len <= 0 || len > MAX_READ {
            return;
        }
        let Some(src) = self.source_span(l, lo, len as usize) else { return };
        let mono: Vec<f32> = src.as_chunks::<2>().0.iter().map(|f| 0.5 * (f[0] + f[1])).collect();
        let at = |q: i64| usize::try_from(q - lo).ok();
        let window: Vec<f32> = (0..n).map(|k| (0.5 - 0.5 * (std::f64::consts::TAU * k as f64 / n as f64).cos()) as f32).collect();
        // The correlation of the candidate start `q` with the natural continuation starting at `nat`
        // over the overlap (one hop).
        let corr = |q: i64, nat: i64| -> f32 {
            let (Some(x), Some(y)) = (at(q), at(nat)) else { return f32::NEG_INFINITY };
            let (Some(x), Some(y)) = (mono.get(x..x + hop as usize), mono.get(y..y + hop as usize)) else { return f32::NEG_INFINITY };
            x.iter().zip(y).map(|(p, q)| p * q).sum()
        };
        let mut prev: Option<i64> = None;
        for m in sync..=last {
            let p = nominal(m);
            let q = match prev {
                Some(pq) if m.rem_euclid(SYNC) != 0 => {
                    let nat = pq + hop;
                    let mut best = (f32::NEG_INFINITY, 0i64);
                    for d in (-reach..=reach).step_by(4) {
                        let c = corr(p + d, nat);
                        if c > best.0 {
                            best = (c, d);
                        }
                    }
                    let centre = best.1;
                    for d in (centre - 3).max(-reach)..=(centre + 3).min(reach) {
                        let c = corr(p + d, nat);
                        if c > best.0 {
                            best = (c, d);
                        }
                    }
                    p + best.1
                }
                _ => p,
            };
            prev = Some(q);
            if m < first {
                continue;
            }
            let start = m * hop;
            for i in start.max(i_a)..(start + n).min(i_b) {
                let k = (i - start) as usize;
                let (Some(s), Some(w)) = (at(q + k as i64).and_then(|x| src.get(x * 2..x * 2 + 2)), window.get(k)) else { continue };
                if let Some(o) = out.get_mut((i - i0) as usize * 2..(i - i0) as usize * 2 + 2) {
                    o[0] += w * s[0];
                    o[1] += w * s[1];
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "tests_audio_wsola.rs"]
mod tests;
