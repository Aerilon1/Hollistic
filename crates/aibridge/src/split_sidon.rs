//! Voice Isolation's Restore (Sidon) across both cards ([`crate::split`]).
//!
//! Sidon runs a long voice in chunks; each chunk's encoding depends on that chunk alone and its
//! decoder takes the previous chunk's last frame, so a share that starts at chunk `k` encodes chunk
//! `k − 1` for that frame and the joined shares are the whole run bit for bit on one card
//! (`ml::audio::sidon::enhance_part`). Both shares run on the unsplit run's grid ([`SPLIT_CHUNK`],
//! Sidon's 96 s level 0): a chunk's encoding depends on the whole chunk, so another grid gives
//! another restoration (GPU turn: the 48 s grid was 4-13 dB from the unsplit run, the two cards
//! alone 104-106 dB apart). A share that runs out of memory fails the split, and the restorer
//! runs the job as before. Short voices, one card and no lease: the request of before.

use std::path::Path;
use std::sync::Arc;

use effectcraft_ml_protocol::EnhanceParams;

use crate::enhance::LABEL;
use crate::sched::Sched;
use crate::split::{Share, SplitKind, plan, prior, run_shares};
use crate::worker::MlHost;

/// The chunk of a split Sidon run (samples at 16 kHz): Sidon's level-0 chunk (`ml`'s
/// `sidon::CHUNK`), the one an unsplit run on the card (the 2080 Ti, 22 GB) uses.
pub const SPLIT_CHUNK: u32 = 16_000 * 96;
/// A tail shorter than this rides with the chunk before it (Sidon's `MIN_TAIL`).
const MIN_TAIL: usize = 16_000;

/// The chunks of a `samples`-long input at `rate` on a `chunk` grid, as Sidon's `chunks_of` cuts
/// its 16 kHz copy (from the length that copy has, within a sample: the last share runs to the
/// end, so only a cut in the middle depends on it).
pub fn chunk_lengths(samples: usize, rate: u32, chunk: usize) -> Vec<usize> {
    if rate == 0 || chunk == 0 {
        return vec![];
    }
    let n16 = (samples as u128 * 16_000 / u128::from(rate)) as usize;
    let step = chunk.max(MIN_TAIL);
    let mut starts: Vec<usize> = (0..n16).step_by(step).collect();
    if starts.len() > 1 && starts.last().is_some_and(|s| n16 - s < MIN_TAIL) {
        starts.pop();
    }
    starts.iter().enumerate().map(|(i, s)| starts.get(i + 1).copied().unwrap_or(n16) - s).collect()
}

/// Restore `mono` (at `rate`, written to `input`) split across both cards when that wins: the
/// 48 kHz result, or `None` to run it as before (no router, no lease, too short, the plan keeps it
/// on one card). `dir` / `n` name the part files; `cancelled` stops both shares.
pub fn restore(
    host: &Arc<MlHost>,
    mono: &[f32],
    rate: u32,
    input: &Path,
    dir: &Path,
    n: u64,
    cancelled: &dyn Fn() -> bool,
) -> Option<Result<Vec<f32>, String>> {
    let router = host.router()?;
    let lengths = chunk_lengths(mono.len(), rate, SPLIT_CHUNK as usize);
    if lengths.len() < 2 {
        return None;
    }
    let lease = router.split(SplitKind::Sidon, LABEL)?;
    let weights: Vec<f64> = lengths.iter().map(|l| *l as f64).collect();
    let cuts: Vec<usize> = (1..lengths.len()).collect();
    let (p, s) = lease.lanes(prior(SplitKind::Sidon).load);
    let shares: Vec<Share> = plan(&weights, &cuts, p, s, lease.single);
    if shares.len() < 2 {
        return None;
    }
    let count = lengths.len();
    let work = |_: crate::route::Target, range: std::ops::Range<usize>, progress: &dyn Fn(f64) -> bool| -> Result<(Vec<f32>, Option<u64>), String> {
        let out = dir.join(format!("restored-{n}-{}.wav", range.start));
        let to = if range.end >= count { u32::MAX } else { u32::try_from(range.end).unwrap_or(u32::MAX) };
        let p = EnhanceParams {
            input: input.display().to_string(),
            output: out.display().to_string(),
            engine: Some("sidon".into()),
            denoise: None,
            restore: None,
            chunks: Some([u32::try_from(range.start).unwrap_or(u32::MAX), to]),
            chunk: Some(SPLIT_CHUNK),
        };
        let r = host.enhance(&p, &Sched::user(LABEL), &mut |pr| progress(pr.map_or(0.0, |x| x.fraction.max(0.0))));
        let read = r.and_then(|reply| crate::separate::read_wav(&out).map(|(_, _, y)| (y, reply.n_out)));
        let _ = std::fs::remove_file(&out);
        read
    };
    let parts = match run_shares(&lease, &weights, &shares, &|_| !cancelled(), &work) {
        Ok(p) => p,
        Err(e) => return Some(Err(e)),
    };
    let n_out = parts.iter().find_map(|(_, n)| *n);
    let mut y: Vec<f32> = parts.into_iter().flat_map(|(s, _)| s).collect();
    match n_out.and_then(|n| usize::try_from(n).ok()) {
        Some(n) => y.resize(n, 0.0),
        None => return Some(Err("the ML worker didn't say the restored length".into())),
    }
    Some(Ok(y))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The grid as Sidon cuts it: whole chunks, a short tail with the chunk before it.
    #[test]
    fn the_host_counts_sidons_chunks() {
        // GPU-turn fix: the unsplit run's grid, not the 48 s one.
        assert_eq!(SPLIT_CHUNK, 16_000 * 96);
        assert_eq!(chunk_lengths(48_000 * 100, 48_000, SPLIT_CHUNK as usize), vec![16_000 * 96, 16_000 * 4]);
        let c = 16_000 * 48;
        assert_eq!(chunk_lengths(48_000 * 30, 48_000, c), vec![16_000 * 30], "one chunk: no split");
        assert_eq!(chunk_lengths(48_000 * 100, 48_000, c), vec![c, c, 16_000 * 4]);
        assert_eq!(chunk_lengths(44_100 * 96, 44_100, c), vec![c, c]);
        assert_eq!(chunk_lengths(16_000 * 96 + 8_000, 16_000, c), vec![c, c + 8_000], "a half-second tail rides along");
        assert!(chunk_lengths(10, 0, c).is_empty());
    }
}
