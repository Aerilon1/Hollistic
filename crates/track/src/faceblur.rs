//! Blur Faces — the face tracks the Face Blur effect (`effectcraft_effects::faceblur`)
//! draws. `effectcraft_cuts::faceblur` samples a clip and finds the faces on each sample; this
//! module links them into tracks, smooths them and stores them; the effect reads them back for
//! any frame by interpolation, so playback and export never run a detector.
//!
//! - Faces on consecutive samples are linked by box overlap, else by centre distance.
//! - A face the detector loses keeps its last box for [`Options::hold`] seconds (a head turning
//!   away); when it comes back within that time, the boxes in between are interpolated.
//! - A face is covered [`Options::lead`] seconds before it is first seen and half a sample after
//!   it was last seen, never across a shot cut.
//! - Centres are averaged over a few samples (no jitter); sizes take the largest of the
//!   neighbourhood, and every box still covers the face it was found on: smoothing never uncovers
//!   a face (privacy first: when unsure, blur).
//!
//! Times are layer time in seconds; boxes are `[x0, y0, x1, y1]` fractions of the layer's size.

use serde::{Deserialize, Serialize};

use crate::reframe::Det;

/// Format version of [`FaceTracks`].
pub const VERSION: u32 = 1;
/// At most this many tracks are kept (a crowd beyond it is cut, a hostile file too). was
/// 512, and counted single weak sightings that are dropped anyway: on a long crowded clip no new
/// face was tracked after the first few minutes.
pub const MAX_TRACKS: usize = 4096;
/// At most this many keys over all tracks.
pub const MAX_KEYS: usize = 400_000;
/// Stored text longer than this is not read.
const MAX_JSON: usize = 64 << 20;
/// Boxes outside this range (fractions of the layer) are not faces.
const COORD_RANGE: (f32, f32) = (-2.0, 3.0);

/// How detections become tracks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// Seconds a lost face keeps its box.
    pub hold: f64,
    /// Seconds a face is covered before it is first seen.
    pub lead: f64,
    /// Samples on each side the centres are averaged over.
    pub smooth: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options { hold: 1.2, lead: 0.2, smooth: 2 }
    }
}

/// The faces found on one analysed frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sample {
    /// Layer time (seconds).
    pub t: f64,
    pub faces: Vec<Det>,
}

/// A face's box at one time. Stored as `[t, x0, y0, x1, y1, held]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "KeyRepr", into = "KeyRepr")]
pub struct Key {
    pub t: f64,
    pub b: [f32; 4],
    /// Not seen at this time: a held or interpolated box.
    pub held: bool,
}

type KeyRepr = (f64, f32, f32, f32, f32, u8);

fn round4(v: f64) -> f64 {
    (v * 1e4).round() / 1e4
}

impl From<KeyRepr> for Key {
    fn from(r: KeyRepr) -> Key {
        Key { t: r.0, b: [r.1, r.2, r.3, r.4], held: r.5 != 0 }
    }
}

impl From<Key> for KeyRepr {
    fn from(k: Key) -> KeyRepr {
        let f = |v: f32| round4(f64::from(v)) as f32;
        (round4(k.t), f(k.b[0]), f(k.b[1]), f(k.b[2]), f(k.b[3]), u8::from(k.held))
    }
}

/// One face through the clip: keys sorted by time, one per sample it spans.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Track {
    /// 1-based, in order of first appearance.
    pub id: u32,
    pub keys: Vec<Key>,
}

/// A face region at one time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Region {
    pub id: u32,
    pub b: [f32; 4],
}

/// What a track list shows about one face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceInfo {
    pub id: u32,
    /// First and last key times (layer seconds).
    pub from: f64,
    pub to: f64,
    /// Samples it was seen on (not held).
    pub seen: usize,
}

/// Every face of a clip, as the Face Blur effect stores it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FaceTracks {
    #[serde(default)]
    pub v: u32,
    /// The layer's size (pixels) when analysed.
    pub w: u32,
    pub h: u32,
    /// Seconds between samples.
    pub step: f64,
    /// The analysed layer times, first and last sample.
    pub range: [f64; 2],
    /// Shot cuts (layer seconds): no track crosses one.
    #[serde(default)]
    pub cuts: Vec<f64>,
    /// Whether a face model looked at the frames.
    #[serde(default)]
    pub model: bool,
    pub tracks: Vec<Track>,
}

/// A detector box (brow to chin, cheek to cheek) grown to the whole head: up by
/// [`PAD_UP`] of its height (forehead and hair), down by [`PAD_DOWN`] (the chin a turn shows),
/// and out by [`PAD_SIDE`] of its width on each side (ears, a profile's nose).
pub fn pad_face(b: [f32; 4]) -> [f32; 4] {
    let (w, h) = ((b[2] - b[0]).max(0.0), (b[3] - b[1]).max(0.0));
    [b[0] - w * PAD_SIDE, b[1] - h * PAD_UP, b[2] + w * PAD_SIDE, b[3] + h * PAD_DOWN]
}

/// How much [`pad_face`] grows a box.
pub const PAD_UP: f32 = 0.35;
pub const PAD_DOWN: f32 = 0.12;
pub const PAD_SIDE: f32 = 0.15;
/// A face seen on one sample only is kept when it scored at least this (a single weak
/// sighting is more often a patch of wall than a face; a real one is seen again).
pub const CONFIRM_SCORE: f32 = 0.8;
/// A face first seen this soon after its shot starts is covered from the shot's
/// start, and one last seen this soon before a cut up to the cut (seconds): a face is never
/// sharp for a moment at a cut and blurred just after.
pub const SHOT_EDGE: f64 = 2.0;

fn finite_box(b: &[f32; 4]) -> bool {
    let (lo, hi) = COORD_RANGE;
    b.iter().all(|v| v.is_finite() && *v >= lo && *v <= hi) && b[2] - b[0] > 1e-4 && b[3] - b[1] > 1e-4
}

fn centre(b: &[f32; 4]) -> [f32; 2] {
    [(b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5]
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// How well detection `b` continues a face last seen at `a`: higher is better, `None` for not
/// the same face. Overlap first; a fast move with no overlap still links when the centre moved
/// less than the face's size and the size did not change much.
fn affinity(a: &[f32; 4], b: &[f32; 4]) -> Option<f32> {
    let i = iou(a, b);
    if i > 0.1 {
        return Some(1.0 + i);
    }
    let (ca, cb) = (centre(a), centre(b));
    let size = (a[2] - a[0]).max(a[3] - a[1]).max(b[2] - b[0]).max(b[3] - b[1]).max(1e-6);
    let d = ((ca[0] - cb[0]).powi(2) + (ca[1] - cb[1]).powi(2)).sqrt() / size;
    let area = |x: &[f32; 4]| ((x[2] - x[0]) * (x[3] - x[1])).max(1e-9);
    let ratio = area(a) / area(b);
    (d < 1.0 && (0.25..=4.0).contains(&ratio)).then_some(1.0 - d)
}

fn lerp_box(a: &[f32; 4], b: &[f32; 4], f: f32) -> [f32; 4] {
    [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f, a[3] + (b[3] - a[3]) * f]
}

/// A track being built.
struct Live {
    id: u32,
    keys: Vec<Key>,
    /// The last key that was seen (index into `keys`).
    seen: usize,
    /// Samples it was seen on and its best score.
    sightings: usize,
    best: f32,
}

impl Live {
    /// Kept when it ends: seen twice, or once with a strong score.
    fn confirmed(&self) -> bool {
        self.sightings >= 2 || self.best >= CONFIRM_SCORE
    }

    fn seen_key(&self) -> Option<Key> {
        self.keys.get(self.seen).copied()
    }

    /// Seen again at `t`: the held keys since the last sighting move onto the straight line
    /// between the two boxes.
    fn see(&mut self, t: f64, b: [f32; 4]) {
        if let Some(last) = self.seen_key() {
            let span = t - last.t;
            for k in self.keys.iter_mut().skip(self.seen + 1) {
                let f = if span > 0.0 { ((k.t - last.t) / span).clamp(0.0, 1.0) as f32 } else { 0.0 };
                k.b = lerp_box(&last.b, &b, f);
            }
        }
        self.keys.push(Key { t, b, held: false });
        self.seen = self.keys.len() - 1;
    }
}

/// Median of the positive steps between sample times; 0.1 s when there are none.
fn median_step(samples: &[Sample]) -> f64 {
    let mut d: Vec<f64> = samples.windows(2).map(|w| w[1].t - w[0].t).filter(|v| v.is_finite() && *v > 1e-6).collect();
    d.sort_by(f64::total_cmp);
    d.get(d.len() / 2).copied().unwrap_or(0.1).clamp(1e-3, 10.0)
}

/// Smooth one track's boxes: centres averaged over `r` keys on each side, half-sizes the largest
/// over the same keys, and each box grown to still cover its own unsmoothed box.
fn smooth(keys: &mut [Key], r: usize) {
    if r == 0 || keys.len() < 2 {
        return;
    }
    let raw: Vec<[f32; 4]> = keys.iter().map(|k| k.b).collect();
    let n = raw.len();
    for (i, k) in keys.iter_mut().enumerate() {
        let (lo, hi) = (i.saturating_sub(r), (i + r).min(n - 1));
        let win = &raw[lo..=hi];
        let m = win.len() as f32;
        let cx = win.iter().map(|b| (b[0] + b[2]) * 0.5).sum::<f32>() / m;
        let cy = win.iter().map(|b| (b[1] + b[3]) * 0.5).sum::<f32>() / m;
        let mut hw = win.iter().map(|b| (b[2] - b[0]) * 0.5).fold(0.0f32, f32::max);
        let mut hh = win.iter().map(|b| (b[3] - b[1]) * 0.5).fold(0.0f32, f32::max);
        let own = raw[i];
        hw = hw.max((cx - own[0]).abs()).max((own[2] - cx).abs());
        hh = hh.max((cy - own[1]).abs()).max((own[3] - cy).abs());
        k.b = [cx - hw, cy - hh, cx + hw, cy + hh];
    }
}

impl FaceTracks {
    /// Link the faces of `samples` (sorted by time) into tracks, breaking them at `cuts`.
    pub fn build(samples: &[Sample], cuts: &[f64], o: &Options) -> FaceTracks {
        let step = median_step(samples);
        let hold = if o.hold.is_finite() { o.hold.clamp(0.0, 10.0) } else { 0.0 };
        let lead = if o.lead.is_finite() { o.lead.clamp(0.0, 2.0) } else { 0.0 };
        let mut cuts: Vec<f64> = cuts.iter().copied().filter(|c| c.is_finite()).collect();
        cuts.sort_by(f64::total_cmp);
        let samples: Vec<&Sample> = samples.iter().filter(|s| s.t.is_finite()).collect();
        let range = match (samples.first(), samples.last()) {
            (Some(a), Some(b)) => [a.t, b.t],
            _ => [0.0, 0.0],
        };
        let mut live: Vec<Live> = vec![];
        let mut done: Vec<Live> = vec![];
        let mut next_id = 1u32;
        let mut prev_t = f64::NEG_INFINITY;
        let mut shot_start = f64::NEG_INFINITY;
        for s in samples {
            let t = s.t;
            if t <= prev_t {
                continue;
            }
            if let Some(c) = cuts.iter().rev().find(|c| **c > prev_t && **c <= t).copied() {
                // A face still there (or held) when the shot ends stays covered up to the cut.
                for mut l in live.drain(..) {
                    let end = c - 1e-3;
                    if let (Some(seen), Some(k)) = (l.seen_key(), l.keys.last().copied())
                        && end > k.t
                        && end - seen.t <= hold.max(SHOT_EDGE) + step
                    {
                        l.keys.push(Key { t: end, b: seen.b, held: true });
                    }
                    if l.confirmed() {
                        done.push(l);
                    }
                }
                shot_start = c;
            }
            prev_t = t;
            let dets: Vec<([f32; 4], f32)> = s.faces.iter().filter(|d| d.s.is_finite() && finite_box(&d.b)).map(|d| (d.b, d.s)).collect();
            let mut pairs: Vec<(f32, usize, usize)> = vec![];
            for (j, l) in live.iter().enumerate() {
                let Some(last) = l.seen_key() else { continue };
                for (k, (b, _)) in dets.iter().enumerate() {
                    if let Some(a) = affinity(&last.b, b) {
                        pairs.push((a, j, k));
                    }
                }
            }
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
            let (mut used_l, mut used_d) = (vec![false; live.len()], vec![false; dets.len()]);
            for (_, j, k) in pairs {
                if used_l.get(j).copied().unwrap_or(true) || used_d.get(k).copied().unwrap_or(true) {
                    continue;
                }
                let (Some(l), Some((b, sc))) = (live.get_mut(j), dets.get(k)) else { continue };
                l.see(t, *b);
                l.sightings += 1;
                l.best = l.best.max(*sc);
                used_l[j] = true;
                used_d[k] = true;
            }
            // Lost faces hold their box, then end.
            let mut keep = vec![];
            for (j, mut l) in live.drain(..).enumerate() {
                if used_l.get(j).copied().unwrap_or(false) {
                    keep.push(l);
                    continue;
                }
                match l.seen_key() {
                    Some(last) if t - last.t <= hold + 1e-9 => {
                        l.keys.push(Key { t, b: last.b, held: true });
                        keep.push(l);
                    }
                    // An ended track that is no face isn't kept (nor counted).
                    _ if l.confirmed() => done.push(l),
                    _ => {}
                }
            }
            live = keep;
            // New faces, covered a little before they were first seen.
            for (k, (b, sc)) in dets.iter().enumerate() {
                if used_d.get(k).copied().unwrap_or(true) || live.len() + done.len() >= MAX_TRACKS {
                    continue;
                }
                let mut keys = vec![];
                let lt = if shot_start.is_finite() && t - shot_start <= SHOT_EDGE { shot_start } else { (t - lead).max(shot_start).max(range[0] - lead) };
                if lt < t - 1e-9 {
                    keys.push(Key { t: lt, b: *b, held: true });
                }
                keys.push(Key { t, b: *b, held: false });
                let seen = keys.len() - 1;
                live.push(Live { id: next_id, keys, seen, sightings: 1, best: *sc });
                next_id = next_id.saturating_add(1);
            }
        }
        done.append(&mut live);
        let mut tracks: Vec<Track> = done
            .into_iter()
            // A face seen once, weakly, is dropped (a real face is seen again).
            .filter(Live::confirmed)
            .map(|mut l| {
                smooth(&mut l.keys, o.smooth.min(30));
                Track { id: l.id, keys: l.keys }
            })
            .collect();
        tracks.sort_by_key(|t| t.id);
        let mut out = FaceTracks { v: VERSION, w: 0, h: 0, step, range, cuts, model: true, tracks };
        out.sanitize();
        out
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// Read stored tracks; hostile or broken values are dropped ([`Self::sanitize`]).
    pub fn from_json(s: &str) -> Option<FaceTracks> {
        if s.len() > MAX_JSON {
            return None;
        }
        let mut t: FaceTracks = serde_json::from_str(s).ok()?;
        t.sanitize();
        Some(t)
    }

    /// Make stored tracks safe to read: a sane step and range, sorted cuts, at most
    /// [`MAX_TRACKS`] tracks and [`MAX_KEYS`] keys, keys with finite times and boxes, sorted.
    pub fn sanitize(&mut self) {
        if !(self.step.is_finite() && self.step > 0.0) {
            self.step = 0.1;
        }
        self.step = self.step.clamp(1e-3, 10.0);
        if !self.range.iter().all(|v| v.is_finite()) || self.range[1] < self.range[0] {
            self.range = [0.0, 0.0];
        }
        self.cuts.retain(|c| c.is_finite());
        self.cuts.truncate(100_000);
        self.cuts.sort_by(f64::total_cmp);
        self.tracks.truncate(MAX_TRACKS);
        let mut budget = MAX_KEYS;
        for t in &mut self.tracks {
            t.keys.retain(|k| k.t.is_finite() && finite_box(&k.b));
            t.keys.sort_by(|a, b| a.t.total_cmp(&b.t));
            t.keys.dedup_by(|a, b| (a.t - b.t).abs() < 1e-9);
            t.keys.truncate(budget);
            budget -= t.keys.len();
        }
        self.tracks.retain(|t| !t.keys.is_empty());
    }

    /// The first cut at or before `t` (−∞ when none) and the first cut after `t` (+∞).
    fn shot_of(&self, t: f64) -> (f64, f64) {
        let i = self.cuts.partition_point(|c| *c <= t);
        let lo = i.checked_sub(1).and_then(|i| self.cuts.get(i)).copied().unwrap_or(f64::NEG_INFINITY);
        (lo, self.cuts.get(i).copied().unwrap_or(f64::INFINITY))
    }

    /// Every face region at layer time `t`, interpolated between the keys.
    pub fn at(&self, t: f64) -> Vec<Region> {
        let mut out = vec![];
        if !t.is_finite() {
            return out;
        }
        let ext = self.step * 0.5;
        for tr in &self.tracks {
            let (Some(first), Some(last)) = (tr.keys.first(), tr.keys.last()) else { continue };
            // Half a sample beyond the ends, but never into another shot. a cut is
            // known to the sample (it lies in the sample before the shot's first one), so a track
            // starting at its shot's start also covers that sample, and one lasting to the cut
            // covers up to it: both shots' faces are blurred where the cut may be.
            let shot_lo = self.shot_of(first.t).0;
            let lo = if (first.t - shot_lo).abs() < 1e-6 { shot_lo - self.step } else { (first.t - ext).max(shot_lo) };
            let hi_cut = self.shot_of(last.t).1;
            let hi = if hi_cut - last.t <= 2e-3 { hi_cut } else { last.t + ext };
            if t < lo || t > hi || t >= hi_cut {
                continue;
            }
            let i = tr.keys.partition_point(|k| k.t <= t);
            let b = match (i.checked_sub(1).and_then(|j| tr.keys.get(j)), tr.keys.get(i)) {
                (Some(a), Some(b)) if b.t > a.t => lerp_box(&a.b, &b.b, ((t - a.t) / (b.t - a.t)).clamp(0.0, 1.0) as f32),
                (Some(a), _) => a.b,
                (None, Some(b)) => b.b,
                (None, None) => continue,
            };
            out.push(Region { id: tr.id, b });
        }
        out
    }

    /// One row per face, for the Effect Controls list.
    pub fn faces(&self) -> Vec<FaceInfo> {
        self.tracks
            .iter()
            .filter_map(|t| {
                let (a, b) = (t.keys.first()?, t.keys.last()?);
                Some(FaceInfo { id: t.id, from: a.t, to: b.t, seen: t.keys.iter().filter(|k| !k.held).count() })
            })
            .collect()
    }
}

/// The face ids switched off in a Face Blur instance (`"3,5"`), at most [`MAX_TRACKS`].
pub fn parse_off(s: &str) -> Vec<u32> {
    let mut v: Vec<u32> = s.split(',').filter_map(|x| x.trim().parse().ok()).take(MAX_TRACKS).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// [`parse_off`]'s text for `ids`.
pub fn format_off(ids: &[u32]) -> String {
    let mut v = ids.to_vec();
    v.sort_unstable();
    v.dedup();
    v.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(cx: f32, cy: f32, s: f32) -> Det {
        Det { b: [cx - s, cy - s, cx + s, cy + s], s: 0.9 }
    }

    /// 10 samples a second from 0 to `n` / 10 s, faces from `f(t)`.
    fn samples(n: usize, f: impl Fn(f64) -> Vec<Det>) -> Vec<Sample> {
        (0..n).map(|i| i as f64 / 10.0).map(|t| Sample { t, faces: f(t) }).collect()
    }

    fn covers(r: &[f32; 4], b: &[f32; 4]) -> bool {
        r[0] <= b[0] + 1e-5 && r[1] <= b[1] + 1e-5 && r[2] >= b[2] - 1e-5 && r[3] >= b[3] - 1e-5
    }

    #[test]
    fn a_still_face_is_one_track_covered_between_samples() {
        let s = samples(30, |_| vec![det(0.5, 0.4, 0.1)]);
        let ft = FaceTracks::build(&s, &[], &Options::default());
        assert_eq!(ft.tracks.len(), 1);
        assert!((ft.step - 0.1).abs() < 1e-9);
        for t in [0.0, 0.05, 1.234, 2.9, 2.94] {
            let r = ft.at(t);
            assert_eq!(r.len(), 1, "t {t}");
            assert!(covers(&r[0].b, &det(0.5, 0.4, 0.1).b), "{:?}", r[0].b);
        }
        // Well past the last sample: gone.
        assert!(ft.at(3.5).is_empty());
    }

    #[test]
    fn a_short_dropout_is_held_and_interpolated() {
        // The face moves right and is lost for 0.3 s in the middle (a head turning away).
        let s = samples(40, |t| if (1.0..1.35).contains(&t) { vec![] } else { vec![det(0.2 + t as f32 * 0.1, 0.5, 0.08)] });
        let ft = FaceTracks::build(&s, &[], &Options { smooth: 0, ..Options::default() });
        assert_eq!(ft.tracks.len(), 1, "{:?}", ft.faces());
        let r = ft.at(1.2);
        assert_eq!(r.len(), 1);
        // Interpolated between the sightings at 0.9 and 1.4, not stuck at 0.9.
        let cx = (r[0].b[0] + r[0].b[2]) * 0.5;
        assert!((cx - (0.2 + 0.12)).abs() < 0.01, "{cx}");
        assert!(ft.tracks[0].keys.iter().any(|k| k.held));
    }

    #[test]
    fn a_long_dropout_ends_the_track_after_the_hold() {
        let s = samples(50, |t| if (1.0..3.0).contains(&t) { vec![] } else { vec![det(0.5, 0.5, 0.1)] });
        let o = Options { hold: 0.5, ..Options::default() };
        let ft = FaceTracks::build(&s, &[], &o);
        assert_eq!(ft.tracks.len(), 2, "{:?}", ft.faces());
        // Still covered during the hold, then not.
        assert_eq!(ft.at(1.3).len(), 1);
        assert!(ft.at(2.0).is_empty());
        // Covered a little before it is seen again (lead).
        assert_eq!(ft.at(2.85).len(), 1);
    }

    #[test]
    fn two_faces_keep_their_ids() {
        let s = samples(30, |t| {
            let d = t as f32 * 0.05;
            vec![det(0.2 + d, 0.5, 0.06), det(0.8 - d, 0.5, 0.06)]
        });
        let ft = FaceTracks::build(&s, &[], &Options::default());
        assert_eq!(ft.tracks.len(), 2);
        let at = |t: f64, id: u32| ft.at(t).into_iter().find(|r| r.id == id).map(|r| (r.b[0] + r.b[2]) * 0.5);
        // Face 1 starts on the left and keeps moving right.
        assert!(at(0.0, 1).unwrap() < 0.3 && at(2.5, 1).unwrap() > 0.3);
        assert!(at(0.0, 2).unwrap() > 0.7 && at(2.5, 2).unwrap() < 0.7);
    }

    #[test]
    fn faces_enter_and_leave() {
        let s = samples(40, |t| if (1.0..2.5).contains(&t) { vec![det(0.5, 0.5, 0.1)] } else { vec![] });
        let ft = FaceTracks::build(&s, &[], &Options { hold: 0.3, lead: 0.2, smooth: 2 });
        assert_eq!(ft.tracks.len(), 1);
        assert!(ft.at(0.5).is_empty());
        // Lead: covered from 0.8 s; hold: until 2.7 s (+ half a sample).
        assert_eq!(ft.at(0.81).len(), 1);
        assert_eq!(ft.at(2.7).len(), 1);
        assert!(ft.at(3.2).is_empty());
    }

    #[test]
    fn smoothing_steadies_jitter_and_never_uncovers() {
        // A still face whose detections jitter by ±0.02.
        let s = samples(60, |t| {
            let j = if (t * 10.0).round() as i64 % 2 == 0 { 0.02 } else { -0.02 };
            vec![det(0.5 + j, 0.5 - j, 0.1)]
        });
        let raw = FaceTracks::build(&s, &[], &Options { smooth: 0, ..Options::default() });
        let sm = FaceTracks::build(&s, &[], &Options::default());
        let spread = |ft: &FaceTracks| {
            let c: Vec<f32> = ft.tracks[0].keys.iter().filter(|k| !k.held).map(|k| (k.b[0] + k.b[2]) * 0.5).collect();
            c.iter().fold(f32::MIN, |a, b| a.max(*b)) - c.iter().fold(f32::MAX, |a, b| a.min(*b))
        };
        assert!(spread(&sm) < spread(&raw) * 0.5, "{} vs {}", spread(&sm), spread(&raw));
        for (k, r) in sm.tracks[0].keys.iter().zip(&raw.tracks[0].keys) {
            assert!(covers(&k.b, &r.b), "{:?} doesn't cover {:?}", k.b, r.b);
        }
    }

    #[test]
    fn tracks_break_at_cuts_and_dont_spill_into_the_next_shot() {
        // A face on the left, then after a cut at 2.0 s one on the right.
        let s = samples(40, |t| if t < 2.0 { vec![det(0.3, 0.5, 0.1)] } else { vec![det(0.35, 0.5, 0.1)] });
        let ft = FaceTracks::build(&s, &[2.0], &Options::default());
        assert_eq!(ft.tracks.len(), 2, "a cut ends the track even when the boxes overlap");
        let r = ft.at(1.85);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].id, 1);
        // The cut lies somewhere after the 1.9 s sample: both shots' faces there.
        assert_eq!(ft.at(1.95).len(), 2);
        let r = ft.at(2.0);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].id, 2, "the first track stops at the cut");
        // The second face's lead stops at the cut too.
        assert!(ft.tracks[1].keys[0].t >= 2.0);
    }

    #[test]
    fn json_round_trips_and_hostile_values_are_dropped() {
        let s = samples(20, |_| vec![det(0.5, 0.4, 0.1)]);
        let mut ft = FaceTracks::build(&s, &[1.0], &Options::default());
        ft.w = 1920;
        ft.h = 1080;
        let j = ft.to_json();
        let back = FaceTracks::from_json(&j).unwrap();
        assert_eq!(back.tracks.len(), ft.tracks.len());
        assert_eq!(back.at(0.5).len(), 1);
        let hostile = r#"{"w":1,"h":1,"step":-5,"range":[1e308,-1],"cuts":[3,1],"tracks":[
            {"id":1,"keys":[[2,0.5,0.5,0.4,0.6,0],[1,0.1,0.1,0.2,0.2,0],[1e300,0,0,1e30,1,0],[0.5,0.1,0.1,0.2,0.2,7]]},
            {"id":2,"keys":[]}]}"#;
        let h = FaceTracks::from_json(hostile).unwrap();
        assert_eq!(h.step, 0.1);
        assert_eq!(h.cuts, vec![1.0, 3.0]);
        assert_eq!(h.tracks.len(), 1);
        assert_eq!(h.tracks[0].keys.len(), 2, "inverted and absurd boxes are dropped");
        assert!(h.tracks[0].keys[0].t < h.tracks[0].keys[1].t);
        assert!(FaceTracks::from_json("not json").is_none());
        assert!(FaceTracks::from_json("").is_none());
        // No sample, NaN times and boxes: no panic, nothing found.
        let ft = FaceTracks::build(&[], &[], &Options::default());
        assert!(ft.tracks.is_empty() && ft.at(0.0).is_empty() && ft.at(f64::NAN).is_empty());
        let nan = vec![Sample { t: f64::NAN, faces: vec![det(0.5, 0.5, 0.1)] }, Sample { t: 0.1, faces: vec![Det { b: [f32::NAN; 4], s: 0.9 }] }];
        assert!(FaceTracks::build(&nan, &[f64::NAN], &Options { hold: f64::NAN, lead: f64::INFINITY, smooth: usize::MAX }).tracks.is_empty());
    }

    #[test]
    fn off_lists_parse_leniently() {
        assert_eq!(parse_off("3, 1,x,,3"), vec![1, 3]);
        assert_eq!(format_off(&[5, 2, 2]), "2,5");
        assert!(parse_off("").is_empty());
    }

    /// A face the detector finds only on the full searches (every half second) and loses for
    /// up to a second (a turn, a hand in front) stays one track, covered all the way through.
    #[test]
    fn a_face_found_now_and_then_stays_covered_in_between() {
        let s = samples(40, |t| {
            let k = (t * 10.0).round() as i64;
            // Every fifth sample, and nothing from 1.0 s to 2.0 s.
            if k % 5 == 0 && !(11..20).contains(&k) { vec![det(0.3, 0.4, 0.05)] } else { vec![] }
        });
        let ft = FaceTracks::build(&s, &[], &Options::default());
        assert_eq!(ft.tracks.len(), 1, "{:?}", ft.tracks.iter().map(|t| t.keys.len()).collect::<Vec<_>>());
        for k in 0..=35 {
            let t = k as f64 / 10.0;
            assert_eq!(ft.at(t).len(), 1, "uncovered at {t}");
        }
    }

    /// regression: a face was sharp for a moment after each cut (the track started
    /// at the first sample it was found on) and the last shot's face for a moment before it. A
    /// cut between the samples at 1.9 s and 2.0 s; shot A's face last seen at 1.5 s, shot B's
    /// first found at 2.3 s: every frame from 1.5 s to 2.3 s has the face of its shot blurred,
    /// and both where the cut may be.
    #[test]
    fn faces_are_blurred_up_to_and_from_each_cut() {
        let s = samples(40, |t| {
            if t <= 1.5 + 1e-9 {
                vec![det(0.2, 0.5, 0.05)]
            } else if t >= 2.3 - 1e-9 {
                vec![det(0.8, 0.5, 0.05)]
            } else {
                vec![]
            }
        });
        let ft = FaceTracks::build(&s, &[2.0], &Options::default());
        let has = |t: f64, x: f32| ft.at(t).iter().any(|r| r.b[0] < x && r.b[2] > x);
        for t in [1.5, 1.7, 1.89, 1.95, 1.99] {
            assert!(has(t, 0.2), "shot A's face at {t}");
        }
        for t in [1.91, 1.95, 2.0, 2.05, 2.1, 2.2, 2.3] {
            assert!(has(t, 0.8), "shot B's face at {t}");
        }
        assert!(!has(2.05, 0.2), "shot A's face is not carried past the cut's sample");
        // A face first found long after its shot started still begins a little before it.
        assert!(!has(0.0, 0.8));
    }

    /// regression: single weak sightings counted toward the track limit, so on a long
    /// crowded clip (YuNet finds every small face) the limit was reached minutes before the end
    /// and no face after it was blurred. A face at the end of such a clip is tracked.
    #[test]
    fn many_passing_sightings_dont_stop_later_faces_being_tracked() {
        let n = 3000;
        let s = samples(n, |t| {
            let i = (t * 10.0).round() as usize;
            if i + 20 >= n {
                return vec![det(0.5, 0.5, 0.05)];
            }
            // Three weak one-off sightings a sample, each somewhere else.
            (0..3)
                .map(|k| Det {
                    b: {
                        let x = ((i * 7 + k * 31) % 97) as f32 / 100.0;
                        let y = ((i * 13 + k * 17) % 89) as f32 / 100.0;
                        [x, y, x + 0.004, y + 0.004]
                    },
                    s: 0.6,
                })
                .collect()
        });
        let ft = FaceTracks::build(&s, &[], &Options::default());
        let end = (n - 5) as f64 / 10.0;
        assert_eq!(ft.at(end).len(), 1, "the face at the end is blurred ({} tracks)", ft.tracks.len());
        assert!(ft.tracks.len() <= MAX_TRACKS);
    }

    /// The box covers the head, not just the detector's brow-to-chin box, and a single weak
    /// sighting (a patch of wall) is not a face while a single strong one is.
    #[test]
    fn faces_are_padded_and_single_weak_sightings_dropped() {
        let b = pad_face([0.4, 0.4, 0.5, 0.5]);
        assert!((b[1] - (0.4 - 0.1 * PAD_UP)).abs() < 1e-6 && (b[3] - (0.5 + 0.1 * PAD_DOWN)).abs() < 1e-6);
        assert!((b[0] - (0.4 - 0.1 * PAD_SIDE)).abs() < 1e-6 && (b[2] - (0.5 + 0.1 * PAD_SIDE)).abs() < 1e-6);
        let weak = |t: f64| if (t - 1.0).abs() < 1e-9 { vec![Det { b: [0.1, 0.1, 0.15, 0.15], s: 0.72 }] } else { vec![] };
        assert!(FaceTracks::build(&samples(30, weak), &[], &Options::default()).tracks.is_empty());
        let strong = |t: f64| if (t - 1.0).abs() < 1e-9 { vec![Det { b: [0.1, 0.1, 0.15, 0.15], s: 0.93 }] } else { vec![] };
        assert_eq!(FaceTracks::build(&samples(30, strong), &[], &Options::default()).tracks.len(), 1);
    }
}
