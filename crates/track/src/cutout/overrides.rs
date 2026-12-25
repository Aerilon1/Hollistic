//! Remove Background's paint overrides:
//! **Force In / Force Out** pieces painted on an object, applied in the effect *after* the model
//! (and after the include / exclude masks), so the model can never undo them. Precedence:
//! model < masks < overrides, the most recent override (the later one in
//! [`super::CutoutData::overrides`]) winning where two overlap.
//!
//! An override covers its own frame, `n` frames from it, or every frame until the object's next
//! anchor ([`Duration`]). Its shape is a stroke (source pixels, a polyline swept by a disc) drawn
//! with a soft edge at the layer's resolution when the effect renders (cheap, not cached). With
//! `follow` the shape is carried to each covered frame by the block flow Roto Brush carries its
//! mattes with ([`follow_points`]; the effect reads the frames and caches the flows).

use effectcraft_raster::flow::Flow;
use serde::{Deserialize, Serialize};

/// What an override forces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum OverrideKind {
    /// Force In: always part of the object.
    #[default]
    In,
    /// Force Out: never part of the object.
    Out,
    /// Refine Edge: soft matting applies here (even with Edge Mode Hard; in Soft
    /// it widens the band). It changes no coverage itself.
    Refine,
}

/// How long an override lasts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Duration {
    /// Its own frame only.
    #[default]
    Frame,
    /// `n` frames from its own (its frame included).
    Frames(u32),
    /// From its frame up to (not including) the object's next anchor (open after the last one).
    UntilNextAnchor,
}

/// A painted correction of one object's mask.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Override {
    /// Unique in the instance ([`super::CutoutData::next_override_id`]).
    pub id: u32,
    pub object: u32,
    pub kind: OverrideKind,
    /// The source frame it was painted on.
    pub frame: i64,
    pub duration: Duration,
    /// Carry the shape with the picture's motion to the frames it covers.
    pub follow: bool,
    /// The brush radius (source pixels).
    pub radius: f32,
    /// The stroke (source pixels).
    pub points: Vec<[f32; 2]>,
}

impl Override {
    /// The last source frame it covers (`None`: open), `next_anchor` being the object's first
    /// anchor frame after the override's.
    pub fn last_frame(&self, next_anchor: Option<i64>) -> Option<i64> {
        match self.duration {
            Duration::Frame => Some(self.frame),
            Duration::Frames(n) => Some(self.frame.saturating_add(i64::from(n.max(1)) - 1)),
            Duration::UntilNextAnchor => next_anchor.map(|a| a.saturating_sub(1).max(self.frame)),
        }
    }

    /// Whether it covers source frame `frame` (see [`Override::last_frame`]).
    pub fn covers(&self, next_anchor: Option<i64>, frame: i64) -> bool {
        frame >= self.frame && self.last_frame(next_anchor).is_none_or(|l| frame <= l)
    }

    /// Whether it paints anything.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty() || !(self.radius.is_finite() && self.radius > 0.0)
    }
}

/// The soft edge of a rasterised override (grid pixels, the ramp's width).
pub const SOFT_EDGE: f32 = 1.5;

/// The coverage (0-1) of the stroke `points` with `radius` (both in source pixels) on a `w × h`
/// grid of `scale` grid pixels per source pixel, the edge ramped over [`SOFT_EDGE`] grid pixels.
pub fn coverage(points: &[[f32; 2]], radius: f32, w: usize, h: usize, scale: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; w.saturating_mul(h)];
    if points.is_empty() || w == 0 || h == 0 || !(radius.is_finite() && radius > 0.0 && scale.is_finite() && scale > 0.0) {
        return out;
    }
    let r = radius * scale;
    let reach = r + SOFT_EDGE;
    let pts: Vec<[f32; 2]> = points.iter().map(|p| [p[0] * scale, p[1] * scale]).filter(|p| p[0].is_finite() && p[1].is_finite()).collect();
    let segs: Vec<([f32; 2], [f32; 2])> = if pts.len() == 1 { vec![(pts[0], pts[0])] } else { pts.windows(2).map(|s| (s[0], s[1])).collect() };
    for (a, b) in segs {
        let (x0, x1) = (a[0].min(b[0]) - reach, a[0].max(b[0]) + reach);
        let (y0, y1) = (a[1].min(b[1]) - reach, a[1].max(b[1]) + reach);
        let (xa, xb) = ((x0.floor().max(0.0)) as usize, (x1.ceil().max(0.0) as usize).min(w));
        let (ya, yb) = ((y0.floor().max(0.0)) as usize, (y1.ceil().max(0.0) as usize).min(h));
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len2 = dx * dx + dy * dy;
        for y in ya..yb {
            for x in xa..xb {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let t = if len2 > 0.0 { (((px - a[0]) * dx + (py - a[1]) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
                let d = (px - a[0] - t * dx).hypot(py - a[1] - t * dy);
                let c = ((r + SOFT_EDGE / 2.0 - d) / SOFT_EDGE).clamp(0.0, 1.0);
                if let Some(o) = out.get_mut(y * w + x)
                    && c > *o
                {
                    *o = c;
                }
            }
        }
    }
    out
}

/// The distance from `(x, y)` to the polyline `points` (one point: to it; none: infinite).
pub fn distance(points: &[[f32; 2]], x: f32, y: f32) -> f32 {
    let seg = |a: [f32; 2], b: [f32; 2]| {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len2 = dx * dx + dy * dy;
        let t = if len2 > 0.0 { (((x - a[0]) * dx + (y - a[1]) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
        (x - a[0] - t * dx).hypot(y - a[1] - t * dy)
    };
    match points {
        [] => f32::INFINITY,
        [p] => seg(*p, *p),
        _ => points.windows(2).map(|w| seg(w[0], w[1])).fold(f32::INFINITY, f32::min),
    }
}

/// One alpha value through an override of `kind` covering it by `c` (0-1).
pub fn force(alpha: f32, kind: OverrideKind, c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    match kind {
        OverrideKind::In => alpha + (1.0 - alpha) * c,
        OverrideKind::Out => alpha * (1.0 - c),
        OverrideKind::Refine => alpha, // An area, not a force
    }
}

/// The precedence: the model's alpha, then the include / exclude masks, then each
/// override in order (the most recent last, so it wins where they overlap).
pub fn resolve(model: f32, masks: &[(OverrideKind, f32)], overrides: &[(OverrideKind, f32)]) -> f32 {
    masks.iter().chain(overrides).fold(model, |a, (k, c)| force(a, *k, *c))
}

/// Apply `cov` (a [`coverage`] plane of the same size) to `alpha` as an override of `kind`.
pub fn apply(alpha: &mut [f32], cov: &[f32], kind: OverrideKind) {
    for (a, c) in alpha.iter_mut().zip(cov) {
        if *c > 0.0 {
            *a = force(*a, kind, *c);
        }
    }
}

/// The stroke `points` (source pixels) carried through `flows` in order: each a block flow from
/// one frame to the next at `1 / div` of the source size (a point moves by the flow at its
/// position, scaled back up). Follow subject: Roto Brush's motion, never the model's.
pub fn follow_points(points: &[[f32; 2]], flows: &[&Flow], div: f32) -> Vec<[f32; 2]> {
    let div = if div.is_finite() && div > 0.0 { div } else { 1.0 };
    points
        .iter()
        .map(|p| {
            let mut q = *p;
            for f in flows {
                let v = f.at(f64::from(q[0] / div), f64::from(q[1] / div));
                if v[0].is_finite() && v[1].is_finite() {
                    q = [q[0] + v[0] * div, q[1] + v[1] * div];
                }
            }
            q
        })
        .collect()
}
