//! Blur Faces — the analysis behind `layer.autoFaceBlur` (the engine's
//! `cmd/faceblur.rs` keeps the specs, parameters, the background job and the `Session` code).
//!
//! A layer's frames are sampled [`Settings::rate`] times a second over its In − [`HANDLE`] …
//! Out + [`HANDLE`] (small trims stay covered), each shrunk to at most [`Settings::max_side`]
//! pixels on its long side (cheap on low-end PCs; BlazeFace looks at 128 px squares anyway), the
//! faces found by the face model and the shot cuts measured; `effectcraft_track::faceblur` links
//! the faces into tracks. Times are layer time, so trims, moves and splits keep the tracks; speed
//! changes are folded in through the layer's comp-to-layer time mapping, as Auto Reframe does.

use std::sync::Arc;

use effectcraft_project::{Comp, Layer};
use effectcraft_raster::cuts::{self as rcuts, CutOpts};
use effectcraft_segment::face::FaceModel;
use effectcraft_time::Tick;
use effectcraft_track::faceblur::{FaceTracks, Options, Sample, pad_face};
use effectcraft_track::reframe::Det;

pub use crate::reframe::{Cancelled, FrameGetter};

/// Analysed beyond In and Out (seconds).
pub const HANDLE: f64 = 1.0;
/// Default samples a second.
pub const RATE: f64 = 10.0;
/// Default longest side (pixels) the faces are looked for at.
pub const MAX_SIDE: u32 = 640;
/// At most this many samples (a long clip is sampled more sparsely).
pub const MAX_SAMPLES: usize = 30_000;
/// Every this many samples (half a second at the default rate) the faces are searched for
/// at every scale; the samples between search quickly around the faces found.
pub const FULL_EVERY: usize = 5;

/// How a clip is analysed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Samples a second (1–30).
    pub rate: f64,
    /// Longest side of an analysed frame (160–1920 px).
    pub max_side: u32,
    pub tracks: Options,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings { rate: RATE, max_side: MAX_SIDE, tracks: Options::default() }
    }
}

impl Settings {
    /// `self` within its ranges.
    pub fn clamped(mut self) -> Settings {
        self.rate = if self.rate.is_finite() { self.rate.clamp(1.0, 30.0) } else { RATE };
        self.max_side = self.max_side.clamp(160, 1920);
        self
    }
}

/// Comp times to analyse: about `rate` a second (whole comp frames) over In − handle … Out +
/// handle, inside the comp, at most [`MAX_SAMPLES`].
pub fn times(comp: &Comp, l: &Layer, rate: f64) -> Vec<Tick> {
    let fd = comp.frame_duration();
    if fd <= Tick::ZERO {
        return vec![];
    }
    let fps = comp.frame_rate.as_f64().max(1.0);
    let rate = if rate.is_finite() { rate.clamp(1.0, 30.0) } else { RATE };
    let h = Tick::from_seconds_f64(HANDLE);
    let lo = comp.frame_rate.snap_nearest((l.in_point - h).max(Tick::ZERO));
    let hi = (l.out_point + h).min(comp.duration);
    let span = (hi - lo).seconds().max(0.0);
    let mut frames = (fps / rate).round().max(1.0);
    while span * fps / frames > MAX_SAMPLES as f64 {
        frames *= 2.0;
    }
    let step = Tick(fd.0.saturating_mul(frames as i64));
    let mut v = vec![];
    let mut t = lo;
    while t < hi && v.len() < MAX_SAMPLES {
        v.push(t);
        t += step;
    }
    v
}

/// The size an analysed frame of `w` × `h` is shrunk to: at most `max_side` on its long side.
pub fn analysis_size(w: u32, h: u32, max_side: u32) -> (u32, u32) {
    let long = w.max(h).max(1);
    if long <= max_side {
        return (w.max(1), h.max(1));
    }
    let k = f64::from(max_side) / f64::from(long);
    (((f64::from(w) * k).round() as u32).max(1), ((f64::from(h) * k).round() as u32).max(1))
}

/// Analyse `layer`'s frames `times` (comp time) through `get`: the faces of each, in layer time and
/// as fractions of the layer's `size`, linked into tracks. `progress(done, total)` returns false
/// to cancel.
pub fn analyse(
    get: FrameGetter<'_>,
    layer: &Layer,
    size: [f64; 2],
    times: &[Tick],
    face: Arc<dyn FaceModel>,
    s: &Settings,
    progress: &dyn Fn(u64, u64) -> bool,
) -> Result<FaceTracks, Cancelled> {
    use rayon::prelude::*;
    let s = s.clamped();
    struct One {
        /// The faces as found (analysis pixels), for the quick searches around them.
        px: Vec<[f32; 4]>,
        faces: Vec<Det>,
        sig: rcuts::Signature,
    }
    // A sample searched with `near` boxes takes the quick search (the frame and its
    // squares, and around those faces); without, the full one at every scale.
    let run = |t: Tick, near: Option<&[[f32; 4]]>| -> Option<One> {
        let (img, off) = get(t)?;
        let (w, h) = analysis_size(img.width, img.height, s.max_side);
        let small = if (w, h) == (img.width, img.height) { (*img).clone() } else { effectcraft_raster::resample(&img, w, h) };
        let k = f64::from(img.width.max(1)) / f64::from(w);
        let rgb = effectcraft_track::roto::rgb_of(&small);
        let found = match near {
            None => face.detect_all(&rgb, w as usize, h as usize),
            Some(n) => face.detect_near(&rgb, w as usize, h as usize, n),
        }
        .unwrap_or_default();
        let px: Vec<[f32; 4]> = found.iter().map(|(b, _)| *b).filter(|b| b.iter().all(|v| v.is_finite())).collect();
        let faces = found
            .into_iter()
            .map(|(b, sc)| {
                let nx = |x: f32| ((off[0] + f64::from(x) * k) / size[0].max(1.0)) as f32;
                let ny = |y: f32| ((off[1] + f64::from(y) * k) / size[1].max(1.0)) as f32;
                Det { b: pad_face([nx(b[0]), ny(b[1]), nx(b[2]), ny(b[3])]), s: sc }
            })
            .filter(|d| d.s.is_finite() && d.b.iter().all(|v| v.is_finite()))
            .collect();
        Some(One { px, faces, sig: rcuts::signature(&small) })
    };
    let n = times.len();
    let mut ones: Vec<Option<One>> = (0..n).map(|_| None).collect();
    let mut done = 0usize;
    // Every [`FULL_EVERY`]th sample is searched at every scale (a full search costs ten
    // quick ones); the samples between search the frame and around the faces those found.
    let full: Vec<usize> = (0..n).step_by(FULL_EVERY).collect();
    let quick: Vec<usize> = (0..n).filter(|i| i % FULL_EVERY != 0).collect();
    for chunk in full.chunks(8) {
        let batch: Vec<(usize, Option<One>)> = chunk.par_iter().map(|i| (*i, times.get(*i).and_then(|t| run(*t, None)))).collect();
        for (i, o) in batch {
            if let Some(slot) = ones.get_mut(i) {
                *slot = o;
            }
        }
        done += chunk.len();
        if !progress(done as u64, n as u64) {
            return Err(Cancelled);
        }
    }
    for chunk in quick.chunks(8) {
        let batch: Vec<(usize, Option<One>)> = chunk
            .par_iter()
            .map(|i| {
                let before = i - i % FULL_EVERY;
                let near: Vec<[f32; 4]> =
                    [before, before + FULL_EVERY].iter().filter_map(|j| ones.get(*j)?.as_ref()).flat_map(|o| o.px.iter().copied()).collect();
                (*i, times.get(*i).and_then(|t| run(*t, Some(&near))))
            })
            .collect();
        for (i, o) in batch {
            if let Some(slot) = ones.get_mut(i) {
                *slot = o;
            }
        }
        done += chunk.len();
        if !progress(done as u64, n as u64) {
            return Err(Cancelled);
        }
    }
    let mut samples = vec![];
    let mut sigs = vec![];
    for (t, o) in times.iter().zip(ones) {
        let Some(o) = o else { continue };
        samples.push(Sample { t: layer.layer_time(*t).seconds(), faces: o.faces });
        sigs.push(o.sig);
    }
    let mut scores = vec![0.0f32];
    for w in sigs.windows(2) {
        scores.push(rcuts::dissimilarity(&w[0], &w[1]));
    }
    let cuts: Vec<f64> = rcuts::detect(&scores, &CutOpts::default()).into_iter().filter_map(|i| samples.get(i).map(|f| f.t)).collect();
    let mut ft = FaceTracks::build(&samples, &cuts, &s.tracks);
    ft.w = size[0].round().max(0.0) as u32;
    ft.h = size[1].round().max(0.0) as u32;
    ft.model = true;
    Ok(ft)
}

/// The background job's name (`faceblur.info` finds a layer's own job by it).
pub fn job_label(l: &Layer) -> String {
    format!("Blur Faces: {}", l.name)
}

/// Why `layer.autoFaceBlur` leaves a layer alone, or `None` when it blurs its faces.
pub fn skip_reason(l: &Layer) -> Option<&'static str> {
    if !l.has_video() || l.source.item().is_none() || l.switches.adjustment || l.caption.is_some() {
        Some("not a video clip, picture or precomp")
    } else if l.stretch < 0.0 {
        Some("it plays in reverse (Time-Reverse it back first)")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analysis_frames_fit_the_long_side() {
        assert_eq!(analysis_size(1920, 1080, 640), (640, 360));
        assert_eq!(analysis_size(1080, 1920, 640), (360, 640));
        assert_eq!(analysis_size(320, 180, 640), (320, 180));
        assert_eq!(analysis_size(0, 0, 640), (1, 1));
        assert_eq!(analysis_size(100_000, 1, 640), (640, 1));
        let s = Settings { rate: f64::NAN, max_side: 5, ..Settings::default() }.clamped();
        assert_eq!((s.rate, s.max_side), (RATE, 160));
    }
}
