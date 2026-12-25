//! Facet Trace's **Stable points** (decision SE3: off by default). With Hold N > 1
//! every frame renders from its own source, but its points are the hold frame's, carried forward
//! frame by frame with the block-matching flow (`effectcraft_raster::flow::block_flow`) between
//! consecutive ¼-resolution source frames, so the mesh follows the motion instead of boiling at
//! each new hold. Still stateless: frame t recomputes from its hold frame (the steps already
//! carried are cached per (hold frame, step), so frames in order reuse the previous step).
//! Points on the frame's border stay where they are (the mesh keeps covering the frame).

use std::collections::VecDeque;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Mutex;

use effectcraft_raster::Image;
use effectcraft_raster::flow::block_flow;

use super::plan::{self, Luma, PlanParams};
use super::{Geom, Settings};
use crate::EffectCtx;

/// Block matching on the ¼-resolution frames: tiles of this many plan cells.
const BLOCK: u32 = 8;
/// Its search radius at the coarsest level (plan cells).
const RADIUS: i32 = 4;
/// Carried steps kept.
const CACHE_STEPS: usize = 32;

#[cfg(test)]
thread_local! {
    /// Block flows [`advect`] ran on this thread (tests).
    static FLOWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Block flows [`advect`] ran on this thread so far (tests).
#[cfg(test)]
pub fn flows() -> usize {
    FLOWS.with(std::cell::Cell::get)
}

/// A luma as a grey picture (the flow's input).
pub fn picture(l: &Luma) -> Image {
    Image {
        width: l.w,
        height: l.h,
        data: l
            .data
            .iter()
            .map(|c| {
                let v = f32::from(c[3]) / 255.0;
                [v, v, v, 1.0]
            })
            .collect(),
    }
}

/// Whether a point lies on the frame's border (those stay put).
fn on_border(p: [f64; 2], bw: u32, bh: u32) -> bool {
    p[0] <= 0.0 || p[1] <= 0.0 || p[0] >= f64::from(bw) || p[1] >= f64::from(bh)
}

/// `points` carried by the flow from `a` to `b` (two lumas of one `bw × bh` buffer): inner
/// points move by the flow at their position and stay inside the frame, border points stay.
pub fn advect(points: &[[f64; 2]], a: &Luma, b: &Luma, bw: u32, bh: u32) -> Vec<[f64; 2]> {
    if a.w != b.w || a.h != b.h || a.g != b.g || a.data.is_empty() {
        return points.to_vec();
    }
    #[cfg(test)]
    FLOWS.with(|n| n.set(n.get() + 1));
    let flow = block_flow(&picture(a), &picture(b), BLOCK, RADIUS);
    let g = f64::from(a.g.max(1));
    let (hi_x, hi_y) = (f64::from(bw.max(2) - 1), f64::from(bh.max(2) - 1));
    points
        .iter()
        .map(|&p| {
            if on_border(p, bw, bh) {
                return p;
            }
            let v = flow.at(p[0] / g, p[1] / g);
            [(p[0] + f64::from(v[0]) * g).clamp(1.0, hi_x), (p[1] + f64::from(v[1]) * g).clamp(1.0, hi_y)]
        })
        .collect()
}

/// Rounded to the integer pixels the plan takes.
pub fn rounded(points: &[[f64; 2]]) -> Vec<[i32; 2]> {
    points.iter().map(|p| [p[0].round() as i32, p[1].round() as i32]).collect()
}

/// The key of a hold frame's points: its luma, the buffer and the plan parameters.
fn hold_key(l: &Luma, g: &Geom, pp: &PlanParams) -> u64 {
    let mut s = DefaultHasher::new();
    (l.w, l.h, l.g, g.w, g.h, pp.style, pp.seed).hash(&mut s);
    l.data.hash(&mut s);
    for v in [pp.detail, pp.edge_focus, pp.jitter_px, pp.evolution, pp.hold_t, pp.layer_area] {
        v.to_bits().hash(&mut s);
    }
    if let Some(m) = &pp.matte {
        m.iter().map(|v| v.to_bits()).collect::<Vec<_>>().hash(&mut s);
    }
    s.finish()
}

/// The plan parameters of the hold frame of `pp` (luma `l0`): the effect's
/// parameters at the hold time (the host's `params_at`; this frame's without one) and the
/// Importance Layer's matte at the hold frame's comp time.
fn hold_params(ctx: &EffectCtx, g: &Geom, l0: &Luma, pp: &PlanParams) -> PlanParams {
    let host = ctx.env.host;
    let owned = host.and_then(|h| h.params_at(pp.hold_t));
    let at = EffectCtx {
        params: owned.as_ref().unwrap_or(ctx.params),
        time: pp.hold_t,
        layer_size: ctx.layer_size,
        seed: ctx.seed,
        adjustment: ctx.adjustment,
        env: ctx.env,
    };
    let mut hp = Settings::of(&at, g.w, g.h, g.scale).plan;
    hp.hold_t = pp.hold_t;
    let comp_time = host.and_then(|h| h.comp_time_of(pp.hold_t)).unwrap_or(ctx.env.comp_time - ctx.time + pp.hold_t);
    hp.matte = super::matte_at(&at, g, l0, comp_time);
    hp
}

/// A carried step: (hold key, step) → (points, that frame's luma, the spacing).
type Step = (u64, u32, Vec<[f64; 2]>, Luma, f64);

#[cfg(not(test))]
static STEPS: Mutex<VecDeque<Step>> = Mutex::new(VecDeque::new());

#[cfg(test)]
thread_local! {
    /// Each test thread carries its own steps: the tests counting flows shared one
    /// cache with the parallel tests (the same hold key found, or evicted, by another thread).
    static STEPS: Mutex<VecDeque<Step>> = const { Mutex::new(VecDeque::new()) };
}

/// `f` on the carried steps ([`STEPS`]); `None` when the lock is poisoned.
fn with_steps<R>(f: impl FnOnce(&mut VecDeque<Step>) -> R) -> Option<R> {
    #[cfg(not(test))]
    return STEPS.lock().ok().map(|mut c| f(&mut c));
    #[cfg(test)]
    return STEPS.with(|s| s.lock().ok().map(|mut c| f(&mut c)));
}

/// The points of frame `ctx.time` (buffer geometry `g`, plan cells of `l.g` pixels) carried from
/// its hold frame, with the spacing; `None` when Stable points don't apply (off, Hold 1, the hold
/// frame itself, or no host frames at this geometry).
pub fn points_at(ctx: &EffectCtx, s: &Settings, g: &Geom, gsz: u32, pp: &PlanParams) -> Option<(Vec<[i32; 2]>, f64)> {
    if !s.stable || s.hold <= 1 || pp.style == super::STYLE_CONTOURS {
        return None;
    }
    let fps = ctx.fps();
    let steps = ((ctx.time - pp.hold_t) * fps).round();
    if !steps.is_finite() || steps < 1.0 || fps <= 0.0 {
        return None;
    }
    let steps = (steps as u32).min(s.hold - 1);
    let host = ctx.env.host?;
    let luma_at = |k: u32| -> Option<Luma> {
        let b = host.self_at(pp.hold_t + f64::from(k) / fps, usize::MAX)?;
        (Geom::of(&b) == *g).then(|| plan::luma_of(&b.img, gsz))
    };
    let l0 = luma_at(0)?;
    // The hold frame's points come from its own settings and Importance matte
    // (and are keyed by them), not this frame's: else they re-seed every frame and no carried
    // step is ever found again.
    let pp = &hold_params(ctx, g, &l0, pp);
    // And the layer's input at every time: an edit past the hold frame
    // (its own luma unchanged) found the steps the old frames carried.
    let key = {
        let mut s = DefaultHasher::new();
        (hold_key(&l0, g, pp), host.input_identity(None)).hash(&mut s);
        s.finish()
    };
    let cached = |k: u32| -> Option<(Vec<[f64; 2]>, Luma, f64)> {
        with_steps(|c| c.iter().find(|e| e.0 == key && e.1 == k).map(|e| (e.2.clone(), e.3.clone(), e.4))).flatten()
    };
    // The latest step already carried (step 0: the hold frame's own points).
    let (mut k, (mut pts, mut la, spacing)) = match (1..=steps).rev().find_map(|k| cached(k).map(|c| (k, c))) {
        Some(hit) => hit,
        None => {
            let (p, sp) = plan::points_of(&l0, g.w, g.h, pp);
            (0, (p.iter().map(|q| [f64::from(q[0]), f64::from(q[1])]).collect(), l0, sp))
        }
    };
    while k < steps {
        let lb = luma_at(k + 1)?;
        pts = advect(&pts, &la, &lb, g.w, g.h);
        la = lb;
        k += 1;
        with_steps(|c| {
            c.push_front((key, k, pts.clone(), la.clone(), spacing));
            c.truncate(CACHE_STEPS);
        });
    }
    Some((rounded(&pts), spacing))
}

#[cfg(test)]
#[path = "stable_tests.rs"]
mod tests;
