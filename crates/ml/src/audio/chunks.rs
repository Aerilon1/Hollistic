//! Segments and weighted overlap-add:
//! a network trained on segments of a fixed length runs over a longer input one segment at a time.
//!
//! - **The grid** ([`Grid`]): segments of `len` samples start every `stride = ⌊(1 − overlap) · len⌋`
//!   samples from the input's first sample (0, stride, 2·stride, … while the start is inside the
//!   input), so the same input samples always give the same segments.
//! - **Padding**: a segment that runs past the input's end is filled by reflection about the last
//!   sample ([`mirror`], repeated for an input shorter than the overrun), never by silence; the
//!   padding's output is thrown away.
//! - **Weights** ([`weights`]): the separation model's triangular transition, `1, 2, … len/2` up
//!   and `len − len/2 … 1` down, divided by its maximum. Each segment's output is added with its
//!   weights and the sum divided by the sum of the weights at that sample ([`OverlapAdd`]), so an
//!   identity network gives the input back exactly, fades included.
//!
//! Channels travel together (a stereo network sees both): the input is planar, one `Vec` per
//! channel, all the same length.

use crate::engine::JobError;

/// Where the segments start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    /// Samples per segment.
    pub len: usize,
    /// Samples between two segment starts.
    pub stride: usize,
}

impl Grid {
    /// Segments of `len` samples overlapping by `overlap` (0 … < 1) of their length.
    pub fn new(len: usize, overlap: f64) -> Grid {
        let len = len.max(1);
        let keep = if overlap.is_finite() { (1.0 - overlap).clamp(0.0, 1.0) } else { 1.0 };
        let stride = ((keep * len as f64) as usize).clamp(1, len);
        Grid { len, stride }
    }

    /// The starts of the segments covering `input` samples (none for an empty input).
    pub fn offsets(&self, input: usize) -> Vec<usize> {
        (0..input).step_by(self.stride.max(1)).collect()
    }
}

/// The transition weights of a `len`-sample segment (see the module docs).
pub fn weights(len: usize) -> Vec<f32> {
    let half = len / 2;
    let up = (1..=half).map(|i| i as f64);
    let down = (1..=len - half).rev().map(|i| i as f64);
    let w: Vec<f64> = up.chain(down).collect();
    let max = w.iter().copied().fold(0.0, f64::max).max(1.0);
    w.into_iter().map(|v| (v / max) as f32).collect()
}

/// The sample of an `n`-sample input that index `i` reads, reflected about the first and last
/// samples (`… 2 1 0 1 2 … n−2 n−1 n−2 …`), any distance out. `n == 1` reads sample 0.
pub fn mirror(i: i64, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = 2 * (n as i64 - 1);
    let k = i.rem_euclid(period);
    let k = if k >= n as i64 { period - k } else { k };
    usize::try_from(k).unwrap_or(0)
}

/// `len` samples of `x` from `offset`, reflected past the end ([`mirror`]); an empty `x` gives
/// silence.
pub fn cut(x: &[f32], offset: usize, len: usize) -> Vec<f32> {
    if x.is_empty() {
        return vec![0.0; len];
    }
    let end = offset.saturating_add(len).min(x.len());
    let mut out: Vec<f32> = x.get(offset.min(end)..end).unwrap_or_default().to_vec();
    let n = x.len();
    while out.len() < len {
        let i = (offset + out.len()) as i64;
        out.push(x.get(mirror(i, n)).copied().unwrap_or(0.0));
    }
    out
}

/// The weighted sum of segment outputs over an input of `len` samples.
#[derive(Clone, Debug)]
pub struct OverlapAdd {
    out: Vec<f64>,
    sum: Vec<f64>,
}

impl OverlapAdd {
    pub fn new(len: usize) -> OverlapAdd {
        OverlapAdd { out: vec![0.0; len], sum: vec![0.0; len] }
    }

    /// Add segment output `y` starting at `offset` with weights `w` (the part past the input's
    /// end is dropped).
    pub fn add(&mut self, offset: usize, y: &[f32], w: &[f32]) {
        let (Some(out), Some(sum)) = (self.out.get_mut(offset..), self.sum.get_mut(offset..)) else { return };
        for ((o, s), (v, w)) in out.iter_mut().zip(sum.iter_mut()).zip(y.iter().zip(w)) {
            *o += f64::from(*v) * f64::from(*w);
            *s += f64::from(*w);
        }
    }

    /// The sum divided by the weights at each sample (0 where no segment reached).
    pub fn finish(self) -> Vec<f32> {
        self.out.into_iter().zip(self.sum).map(|(o, s)| if s > 0.0 { (o / s) as f32 } else { 0.0 }).collect()
    }
}

/// Run `net` over planar `channels` (all the same length) segment by segment on `grid` and
/// overlap-add what it returns (as many channels as it likes, each at least a segment long).
/// `progress(done, total)` after every segment; its error (a cancel) stops the run there.
pub fn run(
    channels: &[Vec<f32>],
    grid: Grid,
    net: &mut dyn FnMut(&[Vec<f32>]) -> Result<Vec<Vec<f32>>, JobError>,
    progress: &mut dyn FnMut(usize, usize) -> Result<(), JobError>,
) -> Result<Vec<Vec<f32>>, JobError> {
    let n = channels.iter().map(Vec::len).max().unwrap_or(0);
    let offsets = grid.offsets(n);
    let w = weights(grid.len);
    let mut sums: Vec<OverlapAdd> = Vec::new();
    for (i, &offset) in offsets.iter().enumerate() {
        let seg: Vec<Vec<f32>> = channels.iter().map(|x| cut(x, offset, grid.len)).collect();
        let y = net(&seg)?;
        if let Some(short) = y.iter().find(|c| c.len() < grid.len.min(n - offset)) {
            return Err(JobError::internal(format!("the network returned {} samples for a {}-sample segment", short.len(), grid.len)));
        }
        if sums.is_empty() {
            sums = (0..y.len()).map(|_| OverlapAdd::new(n)).collect();
        } else if sums.len() != y.len() {
            return Err(JobError::internal(format!("the network returned {} channels, then {}", sums.len(), y.len())));
        }
        for (s, c) in sums.iter_mut().zip(&y) {
            s.add(offset, c, &w);
        }
        progress(i + 1, offsets.len())?;
    }
    Ok(sums.into_iter().map(OverlapAdd::finish).collect())
}

#[cfg(test)]
#[path = "chunks_tests.rs"]
mod tests;
