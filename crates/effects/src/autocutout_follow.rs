//! Remove Background's **Follow subject**: an override with `follow` is carried from the frame it was
//! painted on to each frame it covers by Roto Brush's block flow
//! (`raster::flow::block_flow(…, 8, 4)`, the motion Roto Brush and Object Matte carry their mattes
//! with), never by SAM (it has no flow).
//!
//! The flow is taken pairwise between neighbouring source frames at the source size divided by a
//! whole number (long side ≤ [`FOLLOW_SIDE`]) and the stroke's points ride it frame by frame
//! (`track::cutout::overrides::follow_points`). The pairs are kept in RAM by the two frames'
//! identities (the depth library's `SourceFrame::frame`: a movie's (source, index), a precomp's
//! content digest) and the divisor. A pair is kept only when the frames were read with
//! every AI step under them (`roto::keeps_segmentations`); otherwise it is used once and dropped.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};

use effectcraft_raster::Image;
use effectcraft_raster::flow::{Flow, block_flow};
use effectcraft_track::cutout::overrides::follow_points;

use crate::EffectHost;
use crate::autocutout::Override;
use crate::source_frame::SourceFrame;

/// The flow's working long side (at most).
pub const FOLLOW_SIDE: u32 = 512;
/// The farthest an override is carried (frames); beyond it the shape holds where it got to.
pub const FOLLOW_REACH: i64 = 600;
/// Flow pairs kept in RAM.
const PAIRS_KEPT: usize = 4096;

/// The divisor of a `size` source for the flow (long side ≤ [`FOLLOW_SIDE`]).
pub fn divisor(size: (u32, u32)) -> u32 {
    size.0.max(size.1).div_ceil(FOLLOW_SIDE).max(1)
}

/// `img` reduced by `div` (box filter).
pub fn reduced(img: &Image, div: u32) -> Image {
    if div <= 1 {
        return img.clone();
    }
    let (w, h) = ((img.width / div).max(1), (img.height / div).max(1));
    let mut out = Image::new(w, h);
    let d = div as usize;
    let n = (d * d) as f32;
    for y in 0..h as usize {
        for x in 0..w as usize {
            let mut s = [0.0f32; 4];
            for dy in 0..d {
                for dx in 0..d {
                    let p = img.data.get((y * d + dy) * img.width as usize + x * d + dx).copied().unwrap_or([0.0; 4]);
                    for c in 0..4 {
                        s[c] += p[c];
                    }
                }
            }
            if let Some(o) = out.data.get_mut(y * w as usize + x) {
                *o = s.map(|v| v / n);
            }
        }
    }
    out
}

type PairKey = (u64, u64, u32);

static PAIRS: Mutex<VecDeque<(PairKey, Arc<Flow>)>> = Mutex::new(VecDeque::new());

fn kept(key: PairKey) -> Option<Arc<Flow>> {
    PAIRS.lock().unwrap_or_else(PoisonError::into_inner).iter().find(|(k, _)| *k == key).map(|(_, f)| f.clone())
}

fn keep(key: PairKey, f: Arc<Flow>) {
    let mut p = PAIRS.lock().unwrap_or_else(PoisonError::into_inner);
    if p.iter().any(|(k, _)| *k == key) {
        return;
    }
    p.push_back((key, f));
    while p.len() > PAIRS_KEPT {
        p.pop_front();
    }
}

/// Whether the pair of the frames whose identities are `a` and `b` is kept at `div` (tests).
pub fn is_kept(a: u64, b: u64, div: u32) -> bool {
    kept((a, b, div)).is_some()
}

/// Drop every kept pair (Edit ▸ Purge; tests).
pub fn purge() {
    PAIRS.lock().unwrap_or_else(PoisonError::into_inner).clear();
}

/// The flow from source frame `a` to `b` at `1 / div` (kept, else read and computed).
fn pair(host: &dyn EffectHost, a: i64, b: i64, div: u32) -> Option<Arc<Flow>> {
    let (fa, fb) = (host.source_frame_at(a)?, host.source_frame_at(b)?);
    let key = (fa.frame, fb.frame, div);
    if let Some(f) = kept(key) {
        return Some(f);
    }
    let (ia, ib) = (host.source_pixels(a)?, host.source_pixels(b)?);
    let f = Arc::new(block_flow(&reduced(&ia, div), &reduced(&ib, div), 8, 4));
    if crate::roto::keeps_segmentations() {
        keep(key, f.clone());
    }
    Some(f)
}

/// Override `o`'s stroke on source frame `sf` (source pixels): its own points on its frame or
/// without `follow`, else carried there by the flow (a frame that can't be read stops it where it
/// got to).
pub fn carried(host: &dyn EffectHost, sf: &SourceFrame, o: &Override) -> Vec<[f32; 2]> {
    if !o.follow || sf.index == o.frame {
        return o.points.clone();
    }
    let div = divisor(sf.size);
    let step = if sf.index > o.frame { 1 } else { -1 };
    let end = o.frame + step * sf.index.abs_diff(o.frame).min(FOLLOW_REACH as u64) as i64;
    let mut flows = vec![];
    let mut f = o.frame;
    while f != end {
        match pair(host, f, f + step, div) {
            Some(p) => flows.push(p),
            None => break,
        }
        f += step;
    }
    let refs: Vec<&Flow> = flows.iter().map(Arc::as_ref).collect();
    follow_points(&o.points, &refs, div as f32)
}
