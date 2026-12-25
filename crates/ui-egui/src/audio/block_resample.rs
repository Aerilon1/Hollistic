//! The preview's mix-rate → device-rate resampling, continuous across the
//! feeder's blocks.
//!
//! Upstream resampled each device block alone, linearly, from the mix sample at or before the
//! block's start: the fractional start was dropped, so the read position jumped up to one mix
//! sample at every block join (a buzz at the block rate, ≈ 43 Hz with 1024-frame blocks) and
//! nothing low-passed the signal. [`BlockResampler`] keeps an `effectcraft_resample` stream
//! (Kaiser-windowed sinc) between blocks: device sample `c` sits at mix position `c · mix / rate`
//! exactly. A block that doesn't continue the last one (a seek, a loop's wrap, a block mixed
//! early, a rate change) starts a new stream a little before it, on a grid shared by every
//! stream, so the samples are those of one continuous stream wherever it starts.

use effectcraft_engine::time::Tick;
use effectcraft_resample::{Resampler, ratio, reach};

/// Above this many output phases (an unusual rate pair) a restart isn't put on the shared grid
/// (its pre-roll would be up to this many device samples): the restarted stream may then sit
/// up to one mix sample off the old one, at that restart only.
const MAX_ALIGN: u64 = 4096;

/// Interleaved stereo at the mix rate → the device rate, continuous across blocks.
#[derive(Default)]
pub struct BlockResampler {
    /// The rates (`mix` Hz → `rate` Hz) of the running stream; `None` before the first block.
    rates: Option<(u32, u32)>,
    /// Device sample `c` sits at mix position `c · down / up`.
    up: u64,
    down: u64,
    left: Option<Resampler>,
    right: Option<Resampler>,
    /// The device sample of `ready`'s first frame (the next one to hand out).
    ready_at: i64,
    /// Resampled frames not handed out yet (interleaved).
    ready: Vec<f32>,
    /// The next mix sample to render.
    next_in: i64,
}

/// The device sample at comp time `t` (rounded: `t` is usually `sample_time(c, rate)`, floored).
pub fn device_sample(t: Tick, rate: u32) -> i64 {
    let rate = i64::from(rate.max(1));
    (t + Tick::from_units(1, 2 * rate)).to_units_floor(rate)
}

/// The comp time of mix sample `k` at `mix` Hz.
pub fn mix_time(k: i64, mix: u32) -> Tick {
    Tick::from_units(k, i64::from(mix.max(1)))
}

impl BlockResampler {
    /// `n` stereo frames at `rate` Hz from device sample `at` on, made from `render(k, m)`: `m`
    /// interleaved stereo frames at `mix` Hz from mix sample `k` on (a short result counts as
    /// silence).
    pub fn block(&mut self, mix: u32, rate: u32, at: i64, n: usize, mut render: impl FnMut(i64, usize) -> Vec<f32>) -> Vec<f32> {
        if self.rates != Some((mix, rate)) || at != self.ready_at || self.left.is_none() {
            self.restart(mix, rate, at);
        }
        let skip = (at - self.ready_at).max(0) as usize;
        let need = skip + n;
        let reach = reach(mix, rate) as u64;
        // Each round renders enough for every frame still needed; a few rounds at most.
        for _ in 0..64 {
            let have = self.ready.len() / 2;
            if have >= need {
                break;
            }
            let (Some(l), Some(r)) = (self.left.as_mut(), self.right.as_mut()) else { break };
            let more = ((need - have) as u64 * self.down).div_ceil(self.up.max(1)) + reach + 2;
            let m = more.min(1 << 22) as usize;
            let mut input = render(self.next_in, m);
            input.resize(m * 2, 0.0);
            let (li, ri): (Vec<f32>, Vec<f32>) = input.as_chunks::<2>().0.iter().map(|[a, b]| (*a, *b)).unzip();
            let (lo, ro) = (l.push(&li), r.push(&ri));
            self.ready.extend(lo.iter().zip(&ro).flat_map(|(a, b)| [*a, *b]));
            self.next_in += m as i64;
        }
        let mut out: Vec<f32> = self.ready.drain(..(need * 2).min(self.ready.len())).skip(skip * 2).collect();
        out.resize(n * 2, 0.0);
        self.ready_at = at + n as i64;
        out
    }

    /// A new stream for a block starting at device sample `at`: from a grid point at least the
    /// filter's reach before it, so its first frames see real input on both sides.
    fn restart(&mut self, mix: u32, rate: u32, at: i64) {
        let (up, down) = ratio(mix, rate);
        let pre = (reach(mix, rate) as u64 * up).div_ceil(down.max(1)) as i64 + 1;
        let (from, k) = if up <= MAX_ALIGN {
            let up = up as i64;
            let from = (at - pre).div_euclid(up) * up;
            (from, from / up * down as i64)
        } else {
            let from = at - pre;
            (from, ((i128::from(from) * i128::from(down)).div_euclid(i128::from(up))) as i64)
        };
        *self = BlockResampler {
            rates: Some((mix, rate)),
            up,
            down,
            left: Some(Resampler::new(mix, rate)),
            right: Some(Resampler::new(mix, rate)),
            ready_at: from,
            ready: Vec::new(),
            next_in: k,
        };
    }
}
