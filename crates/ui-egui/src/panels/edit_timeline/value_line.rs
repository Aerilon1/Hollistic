//! Hollistic: the value line of a keyframe-lane row. Each animated property's row in the Edit
//! timeline's keyframe lane draws a thin line that shows how its value rises and falls between
//! the keyframes (a symbolic view, as a strip in an effect's keyframe editor shows it): it follows
//! the real interpolation (linear, eased, held, overshooting) because it is sampled from the
//! keyframes themselves (`effectcraft_keyframe::evaluate`; expressions are not run).
//!
//! - **Normalised per property**: the lowest key value sits near the row's bottom and the highest
//!   near its top, with a margin so an Overshoot past them still shows (the row clips the rest).
//! - **Several dimensions** (Position, Scale, a colour): one faint line per dimension that changes,
//!   coloured x / red, y / green, z / blue, w / alpha yellow, on one shared scale, so a dimension
//!   that barely moves draws nearly flat. Dimensions that never change are left out.
//! - Values that don't interpolate (text, checkboxes, menus), shapes and gradients draw no line.
//!
//! **Cost.** The samples are cached per row ([`Samples`] in egui's temp data) and computed again
//! only when the keys, the clip's timing or the zoom change: scrolling and redraws reuse them and
//! only map the visible ones to the screen. A segment gets one sample per 3 points of its width
//! (at most [`SEG_MAX`]), a row at most [`ROW_MAX`] in all; a held segment needs two.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use effectcraft_engine::keyframe::{Interp, Keyframe, Value as KV, evaluate};
use effectcraft_engine::project::{Layer, Property};

use super::*;

/// The most samples one segment between two keys gets, and one row in all.
const SEG_MAX: usize = 256;
const ROW_MAX: usize = 4000;
/// The most dimensions drawn (a colour's four channels).
const MAX_DIMS: usize = 4;
/// Points of the row kept free above and below the line (an overshoot draws into them).
const PAD_FRAC: f32 = 0.15;

/// A row's samples: comp times (seconds, ascending) and per sample the value of each drawn
/// dimension, normalised to 0..1 over the key values (an overshoot leaves that range).
#[derive(Clone, Debug, Default)]
pub(super) struct Samples {
    /// What they were computed from ([`signature`]).
    sig: u64,
    /// The drawn dimensions (indices into the value's components).
    pub dims: Vec<usize>,
    pub times: Vec<f64>,
    /// `times.len() × dims.len()` values, sample by sample.
    pub vals: Vec<f32>,
}

/// A hash of what the samples depend on: the keys (times, values, interpolation, eases,
/// muting), the clip's timing, the property's spatial flag and the zoom.
fn signature(l: &Layer, prop: &Property, pps: f64) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (l.start_time.0, l.effective_stretch().to_bits(), prop.spatial, pps.to_bits(), prop.keys.len()).hash(&mut h);
    for k in &prop.keys {
        (k.time.0, k.in_interp, k.out_interp, k.auto_bezier, k.muted).hash(&mut h);
        for c in k.value.components() {
            c.to_bits().hash(&mut h);
        }
        for e in k.in_ease.iter().chain(&k.out_ease) {
            (e.speed.to_bits(), e.influence.to_bits()).hash(&mut h);
        }
        for c in k.spatial_in.iter().chain(&k.spatial_out) {
            c.to_bits().hash(&mut h);
        }
    }
    h.finish()
}

/// Samples the property's keyframed value over its keys at `pps` pixels per second (see the
/// module doc). Empty (no dims) when there is nothing to draw.
pub(super) fn sample(l: &Layer, prop: &Property, pps: f64) -> Samples {
    let sig = signature(l, prop, pps);
    let empty = Samples { sig, ..Samples::default() };
    // Muted keys don't drive the value: draw what plays.
    let keys: Vec<Keyframe> = prop.keys.iter().filter(|k| !k.muted).cloned().collect();
    let (Some(first), Some(_)) = (keys.first(), keys.get(1)) else { return empty };
    if !first.value.interpolates() || !matches!(first.value, KV::Scalar(_) | KV::Vec2(_) | KV::Vec3(_) | KV::Color(_)) {
        return empty;
    }
    let n = first.value.components().len();
    // The dimensions that change, and the range of the key values over them.
    let mut lo = vec![f64::INFINITY; n];
    let mut hi = vec![f64::NEG_INFINITY; n];
    for k in &keys {
        for (d, c) in k.value.components().into_iter().enumerate().take(n) {
            if c.is_finite() {
                lo[d] = lo[d].min(c);
                hi[d] = hi[d].max(c);
            }
        }
    }
    let dims: Vec<usize> = (0..n).filter(|d| hi[*d] - lo[*d] > 1e-9 * (1.0 + hi[*d].abs().max(lo[*d].abs()))).take(MAX_DIMS).collect();
    if dims.is_empty() {
        return empty;
    }
    let (min, max) = dims.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), d| (a.min(lo[*d]), b.max(hi[*d])));
    let span = max - min;
    if !(span.is_finite() && span > 0.0) {
        return empty;
    }
    let pps = if pps.is_finite() && pps > 0.0 { pps } else { 1.0 };
    let segs = keys.len() - 1;
    let per_seg_cap = (ROW_MAX / segs.max(1)).clamp(2, SEG_MAX);
    let mut pts: Vec<(f64, Vec<f32>)> = Vec::with_capacity(segs.saturating_mul(8).min(ROW_MAX + 2 * segs));
    let norm = |v: &KV| -> Vec<f32> {
        let c = v.components();
        dims.iter().map(|d| ((c.get(*d).copied().unwrap_or(min) - min) / span) as f32).collect()
    };
    for w in keys.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        let (ca, cb) = (l.comp_time(a.time).seconds(), l.comp_time(b.time).seconds());
        if a.out_interp == Interp::Hold {
            // A held segment: flat, then a step at the next key.
            pts.push((ca, norm(&a.value)));
            pts.push((cb, norm(&a.value)));
            continue;
        }
        let px = ((cb - ca).abs() * pps) as f32;
        let steps = ((px / 3.0).ceil() as usize).clamp(1, per_seg_cap);
        for j in 0..=steps {
            let f = j as f64 / steps as f64;
            let lt = effectcraft_engine::time::Tick(a.time.0 + ((b.time.0 - a.time.0) as f64 * f).round() as i64);
            let Some(v) = evaluate(&keys, lt, prop.spatial) else { continue };
            pts.push((l.comp_time(lt).seconds(), norm(&v)));
        }
    }
    // The last key's own value (a held segment ends on the value before it).
    if let Some(k) = keys.last() {
        pts.push((l.comp_time(k.time).seconds(), norm(&k.value)));
    }
    // A reversed clip runs its keys backwards in comp time (the sort is stable, so a step keeps
    // its order).
    pts.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out = Samples { sig, dims, times: Vec::with_capacity(pts.len()), vals: Vec::with_capacity(pts.len() * n) };
    for (t, v) in pts {
        if t.is_finite() && v.iter().all(|x| x.is_finite()) {
            out.times.push(t);
            out.vals.extend(v);
        }
    }
    out
}

/// The row's cached samples, computed again when what they depend on changed.
fn cached(ctx: &egui::Context, l: &Layer, prop: &Property, pps: f64) -> Arc<Samples> {
    let id = egui::Id::unique(("edit-keys-value-line", l.id.0, prop.uid));
    let sig = signature(l, prop, pps);
    if let Some(s) = ctx.data(|d| d.get_temp::<Arc<Samples>>(id)).filter(|s| s.sig == sig) {
        return s;
    }
    let s = Arc::new(sample(l, prop, pps));
    ctx.data_mut(|d| d.insert_temp(id, s.clone()));
    s
}

/// The colour of dimension `d` of a line of `n` dimensions (one: the accent).
fn dim_color(t: &Tokens, n: usize, d: usize) -> Color32 {
    if n <= 1 {
        return t.hot_text.gamma_multiply(0.85);
    }
    let c = crate::panels::graph::DIM_COLORS.get(d).copied().unwrap_or(t.text_dim);
    c.gamma_multiply(0.6)
}

/// Draws `prop`'s value line in `row` (lanes only: `p` is clipped to them). The clip's span
/// before its first key and after its last draws flat, as the value holds there.
pub(super) fn paint(ctx: &egui::Context, p: &egui::Painter, t: &Tokens, tm: &TMap, l: &Layer, prop: &Property, row: Rect) {
    let s = cached(ctx, l, prop, tm.pps);
    let nd = s.dims.len();
    let (Some(&t_first), Some(&t_last)) = (s.times.first(), s.times.last()) else { return };
    if nd == 0 {
        return;
    }
    let clip = p.clip_rect().intersect(row);
    if !clip.is_positive() {
        return;
    }
    let p = p.with_clip_rect(clip);
    // The visible slice (a sample beyond each edge, so the line reaches them).
    let (v0, v1) = (tm.t(clip.min.x), tm.t(clip.max.x));
    let i0 = s.times.partition_point(|x| *x < v0).saturating_sub(1);
    let i1 = (s.times.partition_point(|x| *x <= v1) + 1).min(s.times.len());
    let pad = row.height() * PAD_FRAC;
    let (y0, h) = (row.max.y - pad, (row.height() - 2.0 * pad).max(1.0));
    let y = |v: f32| y0 - v * h;
    let (in_x, out_x) = (tm.x(l.in_point.seconds()), tm.x(l.out_point.seconds()));
    for (di, _) in s.dims.iter().enumerate() {
        let val = |i: usize| s.vals.get(i * nd + di).copied().unwrap_or(0.0);
        let mut line: Vec<Pos2> = Vec::with_capacity(i1.saturating_sub(i0) + 2);
        // Flat from the clip's start to the first key.
        if i0 == 0 && in_x < tm.x(t_first) {
            line.push(pos2(in_x.max(clip.min.x - 1.0), y(val(0))));
        }
        line.extend((i0..i1).map(|i| pos2(tm.x(s.times[i]), y(val(i)))));
        if i1 == s.times.len() && out_x > tm.x(t_last) {
            line.push(pos2(out_x.min(clip.max.x + 1.0), y(val(s.times.len() - 1))));
        }
        if line.len() >= 2 {
            p.add(egui::Shape::line(line, Stroke::new(if nd == 1 { 1.25 } else { 1.0 }, dim_color(t, nd, di))));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_engine::Session;

    fn clip_with(path: &str, keys: &[(f64, serde_json::Value)]) -> (Layer, u64) {
        let mut s = Session::default();
        s.execute("project.setup", json!({"name": "V", "width": 320, "height": 180, "frameRate": 30, "duration": 8, "kind": "sequence"})).unwrap();
        let a = s.execute("clip.addLayer", json!({"kind": "solid", "color": "#ff0000", "lane": 0, "time": 1.0, "duration": 6.0})).unwrap()["layer"]
            .as_u64()
            .unwrap();
        for (t, v) in keys {
            s.execute("prop.addKey", json!({"layer": a, "path": path, "time": t, "value": v})).unwrap();
        }
        let l = s.active_comp().unwrap().layer(LayerId(a)).unwrap().clone();
        let uid = l.props.prop(path).unwrap().uid;
        (l, uid)
    }

    fn at(s: &Samples, t: f64, d: usize) -> f32 {
        let i = s.times.partition_point(|x| *x < t - 1e-6);
        s.vals[i * s.dims.len() + d]
    }

    /// Opacity 0 → 100 → 50: the samples run over the keys in comp time (the clip starts at 1 s),
    /// normalised to the key range, and pass through each key's value.
    #[test]
    fn a_scalar_is_normalised_to_its_key_range() {
        let (l, uid) = clip_with("transform/opacity", &[(0.0, json!(0)), (1.0, json!(100)), (2.0, json!(50))]);
        let s = sample(&l, l.props.find(uid).unwrap(), 100.0);
        assert_eq!(s.dims, vec![0]);
        assert!((s.times[0] - 1.0).abs() < 1e-9 && (s.times.last().unwrap() - 3.0).abs() < 1e-9, "{:?}", (s.times.first(), s.times.last()));
        assert_eq!(at(&s, 1.0, 0), 0.0);
        assert!((at(&s, 2.0, 0) - 1.0).abs() < 1e-6);
        assert!((at(&s, 3.0, 0) - 0.5).abs() < 1e-6);
        assert!(s.times.windows(2).all(|w| w[0] <= w[1]));
        // About one sample per 3 points.
        assert!((60..=80).contains(&s.times.len()), "{}", s.times.len());
    }

    /// A held segment is a step; an eased one starts slower than a straight line.
    #[test]
    fn the_line_follows_holds_and_eases() {
        let (mut l, uid) = clip_with("transform/opacity", &[(0.0, json!(0)), (1.0, json!(100)), (2.0, json!(0))]);
        {
            let k = &mut l.props.find_mut(uid).unwrap().keys;
            k[0] = k[0].clone().eased();
            k[1].out_interp = Interp::Hold;
        }
        let s = sample(&l, l.props.find(uid).unwrap(), 100.0);
        assert!(at(&s, 1.25, 0) < 0.2, "eased start: {}", at(&s, 1.25, 0));
        // Held at 100 until the last key, then 0.
        assert!((at(&s, 2.99, 0) - 1.0).abs() < 1e-6);
        assert_eq!(*s.vals.last().unwrap(), 0.0);
    }

    /// Position: one line per changing dimension on a shared scale; a still dimension is left
    /// out; a still property draws nothing; and the samples are capped.
    #[test]
    fn several_dimensions_share_one_scale_and_still_ones_are_left_out() {
        let (l, uid) = clip_with("transform/position", &[(0.0, json!([0, 50])), (2.0, json!([200, 50]))]);
        let s = sample(&l, l.props.find(uid).unwrap(), 100.0);
        assert_eq!(s.dims, vec![0], "y never changes");
        let (l, uid) = clip_with("transform/scale", &[(0.0, json!([0, 50])), (2.0, json!([200, 100]))]);
        let s = sample(&l, l.props.find(uid).unwrap(), 100.0);
        assert_eq!(s.dims, vec![0, 1]);
        assert!((at(&s, 1.0, 1) - 0.25).abs() < 1e-6, "y 50 on the shared 0..200 scale");
        let (l, uid) = clip_with("transform/opacity", &[(0.0, json!(40)), (2.0, json!(40))]);
        assert!(sample(&l, l.props.find(uid).unwrap(), 100.0).dims.is_empty());
        let (l, uid) = clip_with("transform/opacity", &[(0.0, json!(0)), (5.0, json!(100))]);
        assert!(sample(&l, l.props.find(uid).unwrap(), 1e9).times.len() <= SEG_MAX + 2, "a segment's samples and the last key");
    }

    /// The signature changes with the keys and the zoom, not otherwise (what the cache keys on).
    #[test]
    fn the_cache_signature_follows_keys_and_zoom() {
        let (mut l, uid) = clip_with("transform/opacity", &[(0.0, json!(0)), (1.0, json!(100))]);
        let a = signature(&l, l.props.find(uid).unwrap(), 100.0);
        assert_eq!(a, signature(&l, l.props.find(uid).unwrap(), 100.0));
        assert_ne!(a, signature(&l, l.props.find(uid).unwrap(), 150.0));
        l.props.find_mut(uid).unwrap().keys[1].value = KV::Scalar(90.0);
        assert_ne!(a, signature(&l, l.props.find(uid).unwrap(), 100.0));
    }
}
