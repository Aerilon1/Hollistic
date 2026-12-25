//! Hollistic (warp reuse): keep a Warp Stabilizer analysis when the clip's range changes.
//!
//! An analysis is per frame in layer time ([`WarpAnalysis::start`] + k × `frame_duration`): frame
//! k holds the motion from frame k − 1 to frame k (frame 0's is the identity) and the long feature
//! tracks are frame-indexed. When a trim, a transition's handles, a slip or a roll changes which
//! frames a clip shows, the frames both ranges share keep their motion; only the frames outside the
//! old range are tracked, each new stretch with one old frame beside it for the motion across the
//! seam ([`Reuse::prefix`], [`Reuse::suffix`]). [`Reuse::splice`] puts the parts together. The
//! stabilization step (smoothing, framing) always runs again over the whole result: it is the
//! cheap global pass.
//!
//! Feature tracks are cut at the seams (a track crossing one is two tracks), which only Subspace
//! Warp reads.

use std::ops::Range;

use super::{ANALYSIS_VERSION, FrameMotion, WarpAnalysis};
use crate::camtrack::Track2D;

/// Shortest feature track an analysis keeps (as [`super::Analyzer::finish`]).
const MIN_TRACK: usize = 6;

/// How a new range of `len` frames reuses an earlier analysis (the *seed*): new frame `i` is seed
/// frame `i + offset`; new frames `from..to` are in the seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reuse {
    pub offset: i64,
    pub from: usize,
    pub to: usize,
    pub len: usize,
}

impl Reuse {
    /// How `seed` covers `len` frames starting at layer time `start`, `frame_duration` apart, of a
    /// layer `size` pixels analysed with `detailed`. `None` when it can't be reused: another
    /// version, size, frame rate or Detailed Analysis, frames between the seed's (a sub-frame
    /// slip), or no frame in common.
    pub fn plan(seed: &WarpAnalysis, start: f64, frame_duration: f64, len: usize, size: [f64; 2], detailed: bool) -> Option<Reuse> {
        let fd = frame_duration;
        let n = seed.frames.len();
        if seed.version != ANALYSIS_VERSION || seed.detailed != detailed || n == 0 || len == 0 {
            return None;
        }
        if !(fd.is_finite() && fd > 0.0 && start.is_finite() && seed.start.is_finite()) {
            return None;
        }
        if (seed.frame_duration - fd).abs() > 1e-6 * fd || (seed.size[0] - size[0]).abs() > 0.5 || (seed.size[1] - size[1]).abs() > 0.5 {
            return None;
        }
        let k = (start - seed.start) / fd;
        let offset = k.round();
        // (on the seed's frame grid: a sub-frame slip shows other pictures)
        if (k - offset).abs() > 1e-3 || offset.abs() > 1e12 {
            return None;
        }
        let offset = offset as i64;
        let (n, len_i) = (i64::try_from(n).ok()?, i64::try_from(len).ok()?);
        let from = (-offset).max(0);
        let to = n.checked_sub(offset)?.min(len_i);
        if from >= to {
            return None;
        }
        Some(Reuse { offset, from: usize::try_from(from).ok()?, to: usize::try_from(to).ok()?, len })
    }

    /// New frames analysed before the reused ones, with the first reused one (the motion into it):
    /// `None` when the range starts inside the seed.
    pub fn prefix(&self) -> Option<Range<usize>> {
        (self.from > 0).then(|| 0..self.from + 1)
    }

    /// New frames analysed after the reused ones, with the last reused one before them (their
    /// first motion): `None` when the range ends inside the seed.
    pub fn suffix(&self) -> Option<Range<usize>> {
        (self.to < self.len).then(|| self.to - 1..self.len)
    }

    /// Frames the seed gives.
    pub fn kept(&self) -> usize {
        self.to - self.from
    }

    /// Frames it doesn't (they are analysed).
    pub fn fresh(&self) -> usize {
        self.len - self.kept()
    }

    /// Frames to fetch and track: the fresh ones and one old frame per seam.
    pub fn work(&self) -> usize {
        self.prefix().map_or(0, |r| r.len()) + self.suffix().map_or(0, |r| r.len())
    }

    /// The analysis of the new range: the seed's frames where it has them, `prefix` / `suffix`
    /// (analyses of [`Reuse::prefix`] / [`Reuse::suffix`], from their own frame 0) elsewhere.
    /// `None` when a part is missing or has the wrong length.
    pub fn splice(
        &self,
        seed: &WarpAnalysis,
        start: f64,
        frame_duration: f64,
        prefix: Option<&WarpAnalysis>,
        suffix: Option<&WarpAnalysis>,
    ) -> Option<WarpAnalysis> {
        let pre = match self.prefix() {
            Some(r) => Some(prefix.filter(|p| p.frames.len() == r.len())?),
            None => None,
        };
        let suf = match self.suffix() {
            Some(r) => Some(suffix.filter(|p| p.frames.len() == r.len())?),
            None => None,
        };
        let seed_at = |i: usize| -> Option<&FrameMotion> {
            let j = i64::try_from(i).ok()?.checked_add(self.offset)?;
            seed.frames.get(usize::try_from(j).ok()?)
        };
        let mut frames = Vec::with_capacity(self.len);
        for i in 0..self.len {
            let m = if i <= self.from && self.from > 0 {
                pre?.frames.get(i)?
            } else if i < self.to {
                seed_at(i)?
            } else {
                suf?.frames.get(i - (self.to - 1))?
            };
            frames.push(m.clone());
        }
        // Frame 0 has no frame before it in the clip: its motion is the identity, as analysed.
        if self.from == 0
            && let Some(f) = frames.first_mut()
        {
            *f = FrameMotion::default();
        }
        // Tracks: the seed's within the kept frames, then the new stretches' (shifted to the
        // range's frame numbers), each at least `MIN_TRACK` frames.
        let mut tracks = vec![];
        let lo = self.from as i64 + self.offset;
        let hi = self.to as i64 + self.offset;
        for t in &seed.tracks {
            let (s, e) = (t.start as i64, t.end() as i64);
            let (a, b) = (s.max(lo), e.min(hi));
            if b - a < MIN_TRACK as i64 {
                continue;
            }
            let pts = t.pts.get(usize::try_from(a - s).ok()?..usize::try_from(b - s).ok()?)?.to_vec();
            tracks.push(Track2D { id: 0, start: u32::try_from(a - self.offset).ok()?, pts });
        }
        let shifted = |part: Option<&WarpAnalysis>, by: usize, tracks: &mut Vec<Track2D>| -> Option<()> {
            for t in part.map(|p| p.tracks.as_slice()).unwrap_or_default() {
                if t.pts.len() >= MIN_TRACK {
                    tracks.push(Track2D { id: 0, start: t.start.checked_add(u32::try_from(by).ok()?)?, pts: t.pts.clone() });
                }
            }
            Some(())
        };
        shifted(pre, 0, &mut tracks)?;
        shifted(suf, self.to - 1, &mut tracks)?;
        for (i, t) in tracks.iter_mut().enumerate() {
            t.id = u32::try_from(i).unwrap_or(u32::MAX);
        }
        Some(WarpAnalysis { version: ANALYSIS_VERSION, start, frame_duration, size: seed.size, detailed: seed.detailed, frames, tracks })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn motion(k: usize) -> FrameMotion {
        FrameMotion { t: [k as f64, -(k as f64)], inliers: k as u32, ..Default::default() }
    }

    /// A seed of `n` frames from layer time `start` at 25 fps, frame k's motion naming k.
    fn seed(start: f64, n: usize) -> WarpAnalysis {
        let frames = (0..n).map(|k| if k == 0 { FrameMotion::default() } else { motion(k) }).collect();
        let tracks = vec![Track2D { id: 0, start: 2, pts: (0..10).map(|i| [i as f32, 0.0]).collect() }];
        WarpAnalysis { version: ANALYSIS_VERSION, start, frame_duration: 0.04, size: [64.0, 36.0], detailed: false, frames, tracks }
    }

    fn part(n: usize, base: usize) -> WarpAnalysis {
        let frames = (0..n).map(|k| if k == 0 { FrameMotion::default() } else { motion(1000 + base + k) }).collect();
        let tracks = vec![Track2D { id: 0, start: 0, pts: vec![[1.0, 1.0]; n] }];
        WarpAnalysis { version: ANALYSIS_VERSION, frame_duration: 0.04, size: [64.0, 36.0], frames, tracks, ..Default::default() }
    }

    #[test]
    fn a_shorter_range_needs_no_tracking() {
        let s = seed(1.0, 20);
        let r = Reuse::plan(&s, 1.2, 0.04, 10, [64.0, 36.0], false).unwrap();
        assert_eq!((r.offset, r.from, r.to, r.work(), r.fresh()), (5, 0, 10, 0, 0));
        let a = r.splice(&s, 1.2, 0.04, None, None).unwrap();
        assert_eq!(a.frames.len(), 10);
        assert_eq!(a.frames[0], FrameMotion::default(), "the first frame has no motion into it");
        assert_eq!(a.frames[1], motion(6));
        assert_eq!(a.frames[9], motion(14));
        // The track (seed frames 2..12) is cut to the kept frames 5..12: 7 frames from frame 0.
        assert_eq!((a.tracks.len(), a.tracks[0].start, a.tracks[0].pts.len()), (1, 0, 7));
        assert_eq!(a.tracks[0].pts[0], [3.0, 0.0]);
    }

    #[test]
    fn a_longer_range_tracks_only_the_new_frames() {
        let s = seed(1.0, 20);
        // Two frames earlier and three later.
        let r = Reuse::plan(&s, 0.92, 0.04, 25, [64.0, 36.0], false).unwrap();
        assert_eq!((r.offset, r.from, r.to), (-2, 2, 22));
        assert_eq!((r.prefix(), r.suffix(), r.fresh(), r.work()), (Some(0..3), Some(21..25), 5, 7));
        let (pre, suf) = (part(3, 0), part(4, 100));
        let a = r.splice(&s, 0.92, 0.04, Some(&pre), Some(&suf)).unwrap();
        assert_eq!(a.frames.len(), 25);
        assert_eq!(a.frames[0], FrameMotion::default());
        assert_eq!(a.frames[1], motion(1001));
        assert_eq!(a.frames[2], motion(1002), "the motion into the old first frame is the new one");
        for i in 3..22 {
            assert_eq!(a.frames[i], motion(i - 2), "frame {i} is the old analysis");
        }
        assert_eq!(a.frames[22], motion(1101));
        assert_eq!(a.frames[24], motion(1103));
        assert!(a.tracks.iter().any(|t| t.start == 4 && t.pts.len() == 10), "the old track, renumbered");
        assert_eq!(a.tracks.iter().map(|t| t.id).collect::<Vec<_>>(), (0..a.tracks.len() as u32).collect::<Vec<_>>());
        // A missing or wrong-sized part refuses.
        assert!(r.splice(&s, 0.92, 0.04, Some(&pre), None).is_none());
        assert!(r.splice(&s, 0.92, 0.04, Some(&part(2, 0)), Some(&suf)).is_none());
    }

    #[test]
    fn other_frames_are_not_reused() {
        let s = seed(1.0, 20);
        assert!(Reuse::plan(&s, 1.02, 0.04, 10, [64.0, 36.0], false).is_none(), "half a frame off the grid");
        assert!(Reuse::plan(&s, 1.2, 0.04, 10, [64.0, 36.0], true).is_none(), "Detailed Analysis");
        assert!(Reuse::plan(&s, 1.2, 0.02, 10, [64.0, 36.0], false).is_none(), "another rate");
        assert!(Reuse::plan(&s, 1.2, 0.04, 10, [128.0, 36.0], false).is_none(), "another size");
        assert!(Reuse::plan(&s, 2.0, 0.04, 10, [64.0, 36.0], false).is_none(), "no frame in common");
        assert!(Reuse::plan(&s, 0.0, 0.04, 25, [64.0, 36.0], false).is_none(), "ends before the seed");
        assert!(Reuse::plan(&s, f64::NAN, 0.04, 10, [64.0, 36.0], false).is_none());
        assert!(Reuse::plan(&s, 1e300, 0.04, 10, [64.0, 36.0], false).is_none());
        assert!(Reuse::plan(&WarpAnalysis { version: 1, ..s.clone() }, 1.2, 0.04, 10, [64.0, 36.0], false).is_none());
    }
}
