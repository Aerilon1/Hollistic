//! Audio that doesn't depend on how the mix is split into blocks, for layers that
//! don't play at their own speed (stretched, or reversed by a negative stretch), and the de-click
//! ramps at a sequence clip's hard edges. A child of `audio.rs` (it uses its private
//! mix types), kept in its own file so upstream's changes there merge cleanly.
//!
//! Preview mixes 1024-sample device blocks and export one block per batch: upstream took a
//! stretched layer's source position once per block and stepped from there, so the two differed
//!. Here every output sample's source position comes from its own comp sample
//! index, exactly, and the ramps from the absolute sample index too.

use effectcraft_project::audio_tracks::layer_track;
use effectcraft_project::edit_sequence::{Fade, partner};
use effectcraft_project::{Comp, Expression, ItemKind, Keyframe, Layer, LayerSource, Property, Value};
use effectcraft_time::{TICKS_PER_SECOND, Tick};

use super::{AudioSources, EXPR_LEVEL_STEP, LEVEL_STEP, MixEnv, audio_effect_groups, levels, mix_into, sample_tick, units_ceil};
use effectcraft_effects::audio_fx;

/// The source sample position of comp sample `s` of layer `l` at `rate`: the whole source sample
/// (the one `FootageSource::audio` starts from at that time) and the fraction past it. `back`
/// moves the comp time back first (see [`MixEnv::layer_resampled`]).
pub(super) fn source_pos(l: &Layer, s: i64, rate: u32, back: Tick) -> (i64, f32) {
    let (j, f) = sample_pos(l.layer_time(Tick(sample_tick(s, rate).0.saturating_sub(back.0))), rate);
    (j, f as f32)
}

/// Source time `t` as a sample position at `rate`: the whole sample (the one
/// `FootageSource::audio` starts from at that time) and the fraction past it.
fn sample_pos(t: Tick, rate: u32) -> (i64, f64) {
    let n = i128::from(t.0) * i128::from(rate);
    let d = i128::from(TICKS_PER_SECOND);
    (n.div_euclid(d) as i64, n.rem_euclid(d) as f64 / d as f64)
}

/// Time Remap is evaluated on the absolute comp-sample grid of animated Audio
/// Levels (every [`LEVEL_STEP`] samples, [`EXPR_LEVEL_STEP`] with an expression) and the source
/// position runs linearly between grid points.
fn remap_step(p: &Property) -> i64 {
    if p.has_expression() { EXPR_LEVEL_STEP } else { LEVEL_STEP }
}

/// A remap segment that advances less than this many source samples per output sample holds (a
/// freeze frame) or runs backwards: silent.
const HOLD_SPEED: f64 = 1.0 / 8.0;

/// One that advances more than this jumps (a Hold key, a step in the curve): silent too, so a jump
/// doesn't read minutes of source in a few samples. (Time Stretch allows down to 1 %, 100×; a
/// remap this fast is a step.)
const JUMP_SPEED: f64 = 128.0;

/// Length of a de-click ramp at `rate`: 5 ms (240 samples at 48 kHz).
fn declick_len(rate: u32) -> i64 {
    ((i64::from(rate) * 5 + 500) / 1000).max(1)
}

impl MixEnv<'_> {
    /// `n` samples of `l`'s own audio from source sample `j0` (`None`: the layer has nothing to
    /// hear). The same fetch as upstream's in `layer_raw`, from a sample index, read in pieces of
    /// at most [`super::MAX_READ`] frames.
    pub(super) fn source_span(&self, l: &Layer, j0: i64, n: usize) -> Option<Vec<f32>> {
        if n <= super::MAX_READ {
            return self.source_span_chunk(l, j0, n);
        }
        let mut out = Vec::with_capacity(n.saturating_mul(2));
        let mut done = 0usize;
        while done < n {
            let m = (n - done).min(super::MAX_READ);
            let chunk = self.source_span_chunk(l, j0.saturating_add(done as i64), m)?;
            out.extend_from_slice(&chunk);
            done += m;
        }
        Some(out)
    }

    fn source_span_chunk(&self, l: &Layer, j0: i64, n: usize) -> Option<Vec<f32>> {
        let t = sample_tick(j0, self.rate);
        match &l.source {
            LayerSource::Footage { item } => match self.project.item(*item).map(|i| &i.kind) {
                Some(ItemKind::Footage(f)) if f.has_audio => {
                    Some(self.footage.audio_track(*item, f, layer_track(l), t, n, self.rate).unwrap_or_else(|| vec![0.0; n * 2]))
                }
                _ => None,
            },
            LayerSource::Comp { item } => {
                if self.project.comp_contains(*item, self.comp_id) {
                    return None;
                }
                let mut sub = vec![0.0f32; n * 2];
                mix_into(
                    &AudioSources { project: self.project, footage: self.footage, expr: self.expr, rate: self.rate },
                    *item,
                    t,
                    &mut sub,
                    1.0,
                    1.0,
                    self.depth + 1,
                );
                Some(sub)
            }
            _ => None,
        }
    }

    /// Comp samples `i0 + a .. i0 + b` of a layer that doesn't play at its own speed, written to
    /// `out` (interleaved, indexed from `i0`). Each sample blends the two source samples around
    /// its own source position (upstream's linear blend), so a reversed layer plays
    /// backwards and any split into blocks gives the same samples.
    ///
    /// A reversed layer's picture shows at each comp frame the source frame *starting* at its
    /// layer time (Time-Reverse sets the start so the in point shows the last frame), so its sound
    /// is read one comp frame earlier: the clip's whole source span plays backwards, ending at
    /// source time 0 on its out point, in step with the picture.
    pub(super) fn layer_resampled(&self, l: &Layer, i0: i64, a: usize, b: usize, out: &mut [f32]) {
        if a >= b {
            return;
        }
        let back = if l.stretch < 0.0 { self.comp.frame_rate.frame_duration() } else { Tick::ZERO };
        let aspeed = (100.0 / l.effective_stretch()).abs();
        let piece = (((super::MAX_READ - 4) as f64 / aspeed.max(1.0)) as usize).clamp(1, b - a);
        let mut p0 = a;
        while p0 < b {
            let p1 = p0.saturating_add(piece).min(b);
            let pos: Vec<(i64, f32)> = (p0..p1).map(|k| source_pos(l, i0 + k as i64, self.rate, back)).collect();
            let (Some(lo), Some(hi)) = (pos.iter().map(|p| p.0).min(), pos.iter().map(|p| p.0).max()) else { return };
            // Every position's right neighbour too.
            let Ok(n) = usize::try_from(hi - lo + 2) else { return };
            let Some(buf) = self.source_span(l, lo, n) else { return };
            for (k, (j, f)) in (p0..p1).zip(pos) {
                let x = usize::try_from(j - lo).unwrap_or(0) * 2;
                let Some(p) = buf.get(x..x + 2) else { continue };
                let q = buf.get(x + 2..x + 4).unwrap_or(p);
                if let Some(o) = out.get_mut(k * 2..k * 2 + 2) {
                    o[0] = p[0] + (q[0] - p[0]) * f;
                    o[1] = p[1] + (q[1] - p[1]) * f;
                }
            }
            p0 = p1;
        }
    }

    /// Comp samples `i0 + a .. i0 + b` of a layer with Time Remap
    /// `p`, written to `out` like [`Self::layer_resampled`]: each sample is read at the source time
    /// the remap curve gives it (interpolated between grid points, see [`remap_step`]) with the same
    /// blend, so the sound speeds up, slows down and pauses with the picture. Grid segments that hold
    /// or run backwards are silent; for a sequence clip the sound ramps in and out over
    /// [`declick_len`] at their edges (a hard edge elsewhere, like a layer's in and out points).
    /// Only the curve is read: the Lip Flap drive picks frames, not sound.
    pub(super) fn layer_remapped(&self, l: &Layer, p: &Property, i0: i64, a: usize, b: usize, out: &mut [f32]) {
        let rate = self.rate;
        let step = remap_step(p);
        let r = if l.clip.is_some() { declick_len(rate) } else { 0 };
        let (i_a, i_b) = (i0 + a as i64, i0 + b as i64);
        // The grid over the block and the ramp's reach around it, inside the layer.
        let (w_a, w_b) = ((i_a - r).max(units_ceil(l.in_point, rate)).min(i_a), (i_b + r).min(units_ceil(l.out_point, rate)).max(i_b));
        let k0 = w_a.div_euclid(step);
        let grid: Vec<Option<(i64, f64)>> = (k0..=(w_b - 1).div_euclid(step) + 1)
            .map(|k| {
                let v = self.ctx(sample_tick(k * step, rate)).value(l, p).as_f64();
                v.is_finite().then(|| sample_pos(Tick::from_seconds_f64(v), rate))
            })
            .collect();
        // Each segment's start position and advance per output sample; `None`: silent.
        let seg: Vec<Option<(i64, f64, f64)>> = grid
            .windows(2)
            .map(|w| {
                let ((j0, f0), (j1, f1)) = (w[0]?, w[1]?);
                let v = (j1.saturating_sub(j0) as f64 + (f1 - f0)) / step as f64;
                (HOLD_SPEED..=JUMP_SPEED).contains(&v).then_some((j0, f0, v))
            })
            .collect();
        let pos = |s: i64| -> Option<(i64, f32)> {
            let k = s.div_euclid(step);
            let (j0, f0, v) = seg.get(usize::try_from(k - k0).ok()?).copied().flatten()?;
            let x = f0 + v * (s - k * step) as f64;
            let w = x.floor();
            Some((j0 + w as i64, (x - w) as f32))
        };
        // Distance (samples, at most r + 1) from each sample of the window to the nearest silent one.
        let silent: Vec<bool> = (w_a..w_b).map(|s| pos(s).is_none()).collect();
        let mut near = vec![r + 1; silent.len()];
        for order in [false, true] {
            let mut d = r + 1;
            for i in 0..silent.len() {
                let i = if order { silent.len() - 1 - i } else { i };
                d = if silent[i] { 0 } else { (d + 1).min(r + 1) };
                near[i] = near[i].min(d);
            }
        }
        let span = (r + 1) as f32;
        // Runs of sounding samples, each read from one span of the source.
        let mut s = i_a;
        while s < i_b {
            if pos(s).is_none() {
                s += 1;
                continue;
            }
            let run: Vec<(i64, (i64, f32))> = (s..i_b).map_while(|t| pos(t).map(|q| (t, q))).collect();
            s += run.len() as i64;
            let (Some(lo), Some(hi)) = (run.iter().map(|q| q.1.0).min(), run.iter().map(|q| q.1.0).max()) else { continue };
            let Ok(n) = usize::try_from(hi - lo + 2) else { continue };
            let Some(buf) = self.source_span(l, lo, n) else { return };
            for (t, (j, f)) in run {
                let x = usize::try_from(j - lo).unwrap_or(0) * 2;
                let Some(p) = buf.get(x..x + 2) else { continue };
                let q = buf.get(x + 2..x + 4).unwrap_or(p);
                let g = near.get(usize::try_from(t - w_a).unwrap_or(0)).map_or(1.0, |&d| if d > r { 1.0 } else { d as f32 / span });
                let k = usize::try_from(t - i0).unwrap_or(usize::MAX);
                if let Some(o) = out.get_mut(k.saturating_mul(2)..k.saturating_mul(2).saturating_add(2)) {
                    o[0] = (p[0] + (q[0] - p[0]) * f) * g;
                    o[1] = (p[1] + (q[1] - p[1]) * f) * g;
                }
            }
        }
    }

    /// a sequence clip's sound fades in and out over [`declick_len`] at an edge that
    /// has no fade, no transition and no seamless continuation (a hard cut), so the cut doesn't
    /// click. `buf` holds the layer's comp samples from `i_a`. The gain depends only on the
    /// absolute sample index, so it's the same in any blocks. Layer-view layers (no clip) are
    /// left as they are.
    pub(super) fn declick(&self, l: &Layer, i_a: i64, buf: &mut [f32]) {
        if l.clip.is_none() {
            return;
        }
        let r = declick_len(self.rate);
        let (in_i, out_i) = (units_ceil(l.in_point, self.rate), units_ceil(l.out_point, self.rate));
        let i_b = i_a + (buf.len() / 2) as i64;
        let (near_in, near_out) = (i_a < in_i + r, i_b > out_i - r);
        if !near_in && !near_out {
            return;
        }
        let Some(idx) = self.comp.layers.iter().position(|x| x.id == l.id) else { return };
        let (soft_in, soft_out) = soft_edges(self.comp, idx, |a, b| seamless(a, b) && self.same_gain_at_seam(a, b));
        // Only a real cut is ramped; where the clip starts or ends with its
        // source, and no other sound abuts it, the sound starts or stops as the file does.
        let (whole_in, whole_out) = self.uncut_edges(l);
        let (ramp_in, ramp_out) = (near_in && !soft_in && !whole_in, near_out && !soft_out && !whole_out);
        if !ramp_in && !ramp_out {
            return;
        }
        let span = (r + 1) as f32;
        for (k, f) in buf.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let s = i_a + k as i64;
            let mut g = 1.0f32;
            if ramp_in {
                g = g.min((s - in_i + 1) as f32 / span);
            }
            if ramp_out {
                g = g.min((out_i - s) as f32 / span);
            }
            if g < 1.0 {
                let g = g.max(0.0);
                f[0] *= g;
                f[1] *= g;
            }
        }
    }

    /// Whether clip `l`'s in and out edges are *not* cuts, so they need no
    /// de-click ramp: the in point is at or before its source's start (nothing of the source is
    /// trimmed off there) or the out point at or after its end, and no other sound ends or starts
    /// on that sample. What the code can't tell reliably stays a cut (the old ramp): a reversed or
    /// remapped clip, a looped file, a sound an effect makes (no file or nested comp), and the out
    /// edge of a clip with audio effects (an echo or reverb tail is still sounding there).
    fn uncut_edges(&self, l: &Layer) -> (bool, bool) {
        let rate = self.rate;
        let source_len = match &l.source {
            LayerSource::Footage { item } => match self.project.item(*item).map(|i| &i.kind) {
                Some(ItemKind::Footage(f)) if f.has_audio && f.loop_count <= 1 => Some(f.duration),
                _ => None,
            },
            LayerSource::Comp { item } => self.project.comp(*item).map(|c| c.duration),
            _ => None,
        };
        let fx = audio_effect_groups(l).map(|(id, _)| id).collect::<Vec<_>>();
        let Some(len) = source_len
            .filter(|_| l.stretch > 0.0 && l.stretch.is_finite() && l.props.get("timeRemap").is_none() && !fx.iter().any(|id| audio_fx::reverses(id)))
        else {
            return (false, false);
        };
        let (in_i, out_i) = (units_ceil(l.in_point, rate), units_ceil(l.out_point, rate));
        // Within a sample of the source's ends.
        let sample = Tick(TICKS_PER_SECOND / i64::from(rate.max(1)));
        let starts = l.layer_time(sample_tick(in_i, rate)).0 < sample.0;
        let ends = fx.is_empty() && l.layer_time(sample_tick(out_i, rate)).0.saturating_add(sample.0) > len.0;
        // Another sound ending where this one starts (or starting where it ends) is a cut.
        let abuts = |edge: i64, other_end: fn(&Layer) -> Tick| {
            self.comp.layers.iter().any(|o| o.id != l.id && super::audible(self.project, o) && units_ceil(other_end(o), rate) == edge)
        };
        (starts && !abuts(in_i, |o| o.out_point), ends && !abuts(out_i, |o| o.in_point))
    }

    /// Whether `a`'s last sample and `b`'s first are mixed at the same Audio Levels (within 1 %):
    /// a fade on either side of a split (baked into the levels), or one half turned down, makes
    /// the seam a cut.
    fn same_gain_at_seam(&self, a: &Layer, b: &Layer) -> bool {
        let r = self.rate;
        let ga = levels(self, a, sample_tick(units_ceil(a.out_point, r) - 1, r), true);
        let gb = levels(self, b, sample_tick(units_ceil(b.in_point, r), r), true);
        let near = |x: f32, y: f32| (x - y).abs() <= 0.01 * x.abs().max(y.abs());
        near(ga.0, gb.0) && near(ga.1, gb.1)
    }
}

/// Whether clip `i`'s in and out edges already change its sound smoothly (a fade, a transition, as
/// `edit_sequence::ramps` bakes them into Audio Levels) or continue it without a seam, so they get
/// no de-click ramp. `joins(a, b)`: `b` continues `a`'s sound without a seam.
fn soft_edges(comp: &Comp, i: usize, joins: impl Fn(&Layer, &Layer) -> bool) -> (bool, bool) {
    let Some(l) = comp.layers.get(i) else { return (true, true) };
    let Some(c) = &l.clip else { return (true, true) };
    let faded = |f: Option<Fade>| f.is_some_and(|f| f.audio && f.len > Tick::ZERO);
    // A transition on the in edge replaces its fade in; only its audio side ramps the sound.
    let trans = c.transition_in.is_some() && (partner(comp, i, false).is_some() || partner(comp, i, true).is_some());
    let soft_in = if trans { partner(comp, i, true).is_some() } else { faded(c.fade_in) };
    // A later clip's transition over this clip's tail replaces its fade out.
    let covers = |audio: bool| {
        comp.layers.iter().enumerate().any(|(j, b)| {
            j != i
                && b.clip.as_ref().is_some_and(|c| c.transition_in.is_some())
                && l.in_point < b.in_point
                && b.in_point < l.out_point
                && l.out_point <= b.out_point
                && partner(comp, j, audio) == Some(i)
        })
    };
    let soft_out = if covers(false) || covers(true) { covers(true) } else { faded(c.fade_out) };
    (soft_in || comp.layers.iter().any(|p| joins(p, l)), soft_out || comp.layers.iter().any(|n| joins(l, n)))
}

/// `b` continues `a`'s sound without a seam: it starts where `a` ends on the same audio track and
/// plays the same source with the same timing (the two halves of a split clip), through the same
/// audio effects (none reversing a half), and both are heard or both soloed out.
/// [`MixEnv::same_gain_at_seam`] checks their levels.
fn seamless(a: &Layer, b: &Layer) -> bool {
    let lane = |l: &Layer| l.clip.as_ref().and_then(|c| c.audio);
    fn fx(l: &Layer) -> Vec<&str> {
        audio_effect_groups(l).map(|(id, _)| id).collect()
    }
    a.id != b.id
        && a.out_point == b.in_point
        && lane(a).is_some()
        && lane(a) == lane(b)
        && a.switches.audio
        && b.switches.audio
        && a.source == b.source
        && a.stretch == b.stretch
        && a.start_time == b.start_time
        && layer_track(a) == layer_track(b)
        && a.switches.solo == b.switches.solo
        && fx(a) == fx(b)
        && !fx(a).iter().any(|id| audio_fx::reverses(id))
        && remap_curve(a) == remap_curve(b)
}

/// A layer's Time Remap curve (its timing now), compared by value: the
/// halves of a split share it, a half frozen or retimed on its own doesn't continue the other's
/// sound.
fn remap_curve(l: &Layer) -> Option<(&Value, &[Keyframe], &Option<Expression>)> {
    l.props.get("timeRemap").map(|p| (&p.value, p.keys.as_slice(), &p.expr))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use effectcraft_project::edit_sequence::{ClipMeta, FadeCurve, Transition};
    use effectcraft_project::{Footage, FootageKind, ItemId, Node, Project, build};
    use effectcraft_time::{FrameRate, Tick};

    use super::super::mix_comp;
    use super::*;

    /// The declick ramp at a clip's edge (which a joining neighbour turns off,
    /// `soft_edges`, so trimming or moving that neighbour changes it) is shorter than one frame at any frame rate up to 120 fps and any rate the mixer runs at, so
    /// the span rule (an audio visualiser's own span, widened by one frame) already covers it.
    #[test]
    fn the_declick_fade_is_shorter_than_a_frame() {
        for rate in [22_050u32, 44_100, 48_000, 96_000, 192_000] {
            let frame_at_120 = i64::from(rate) / 120;
            assert!(declick_len(rate) < frame_at_120, "{rate} Hz: {} samples", declick_len(rate));
        }
    }
    use crate::{FootageSource, Image};

    const RATE: u32 = 48_000;

    /// Audio whose sample `j` (at any rate) is `f(j / rate)`, the same left and right.
    struct Wave(fn(f64) -> f64);
    impl FootageSource for Wave {
        fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
            None
        }
        fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
            let j0 = start.to_units_floor(i64::from(rate));
            Some(
                (0..frames)
                    .flat_map(|k| {
                        let v = (self.0)((j0 + k as i64) as f64 / f64::from(rate)) as f32;
                        [v, v]
                    })
                    .collect(),
            )
        }
    }

    fn tone440(t: f64) -> f64 {
        0.5 * (std::f64::consts::TAU * 440.0 * t).sin()
    }
    fn tone1k(t: f64) -> f64 {
        0.5 * (std::f64::consts::TAU * 1000.0 * t).sin()
    }
    /// Rising from 200 Hz at 0 s to 1 kHz at 1 s.
    fn chirp(t: f64) -> f64 {
        0.5 * (std::f64::consts::TAU * (200.0 * t + 400.0 * t * t)).sin()
    }

    fn secs(s: f64) -> Tick {
        Tick::from_seconds_f64(s)
    }

    /// A project with one 20 s audio footage item and a comp of `layers`, each built from
    /// (stretch %, start time, in, out, clip meta) in seconds.
    fn project(layers: &[(f64, f64, f64, f64, Option<ClipMeta>)]) -> (Project, ItemId) {
        let mut p = Project::default();
        let f = Footage {
            path: "x.wav".into(),
            kind: FootageKind::Audio,
            frame_rate: FrameRate::new(25, 1),
            duration: secs(20.0),
            has_audio: true,
            ..Default::default()
        };
        let fid = p.add_item("x.wav", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(f));
        let mut comp = Comp::new(64, 64, FrameRate::new(25, 1), secs(4.0));
        for (stretch, start, i, o, clip) in layers {
            let mut l = build::layer(&mut p, &comp, "a", LayerSource::Footage { item: fid }, (0, 0), None);
            l.stretch = *stretch;
            l.start_time = secs(*start);
            l.in_point = secs(*i);
            l.out_point = secs(*o);
            l.clip = clip.clone();
            comp.layers.push(l);
        }
        let cid = p.add_item("C", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.into()));
        (p, cid)
    }

    fn clip() -> Option<ClipMeta> {
        Some(ClipMeta { audio: Some(0), ..Default::default() })
    }

    /// `n` samples of the mix from sample `from`, in one block.
    fn whole(p: &Project, src: &dyn FootageSource, cid: ItemId, from: i64, n: usize) -> Vec<f32> {
        mix_comp(p, src, None, cid, sample_tick(from, RATE), n, RATE)
    }

    /// The same span mixed in blocks of `sizes` (cycled).
    fn blocks(p: &Project, src: &dyn FootageSource, cid: ItemId, from: i64, n: usize, sizes: &[usize]) -> Vec<f32> {
        let mut out = Vec::with_capacity(n * 2);
        for size in sizes.iter().cycle() {
            let at = out.len() / 2;
            if at >= n {
                break;
            }
            out.extend(mix_comp(p, src, None, cid, sample_tick(from + at as i64, RATE), (*size).min(n - at), RATE));
        }
        out
    }

    fn same_bits(a: &[f32], b: &[f32]) -> Option<usize> {
        if a.len() != b.len() {
            return Some(a.len().min(b.len()) / 2);
        }
        a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits()).map(|k| k / 2)
    }

    fn left(m: &[f32]) -> Vec<f32> {
        m.as_chunks::<2>().0.iter().map(|f| f[0]).collect()
    }

    /// Item 1 (S-25): a 50 % and a 150 % stretched layer mixed as one block equal the same span
    /// mixed in 1024-sample device blocks starting at an odd sample, and in odd-sized blocks, bit
    /// for bit.
    #[test]
    fn stretched_layers_are_the_same_in_any_blocks() {
        let (p, cid) = project(&[(50.0, 0.0123, 0.0, 4.0, None), (150.0, -0.217, 0.0, 4.0, None)]);
        let n = RATE as usize;
        let one = whole(&p, &Wave(tone440), cid, 317, n);
        assert!(one.iter().any(|v| v.abs() > 0.5), "both layers sound");
        for sizes in [&[1024usize][..], &[1920, 37, 1024, 5000, 1, 333]] {
            let many = blocks(&p, &Wave(tone440), cid, 317, n, sizes);
            assert_eq!(same_bits(&one, &many), None, "{sizes:?}: blocks change the mix");
        }
    }

    /// Power of `x` (Hann windowed) at DFT bin `k`.
    fn bin_power(x: &[f64], k: usize) -> f64 {
        let n = x.len() as f64;
        let w = std::f64::consts::TAU * k as f64 / n;
        let (mut re, mut im) = (0.0, 0.0);
        for (i, v) in x.iter().enumerate() {
            let h = 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n).cos();
            re += v * h * (w * i as f64).cos();
            im -= v * h * (w * i as f64).sin();
        }
        re * re + im * im
    }

    /// The strongest tone below 20 kHz other than bin `main` (± 3 bins), in dB below it.
    fn spur_db(x: &[f64], main: usize) -> f64 {
        let p0 = bin_power(x, main);
        let worst = (1..x.len() * 20_000 / RATE as usize).filter(|k| k.abs_diff(main) > 3).map(|k| bin_power(x, k)).fold(0.0, f64::max);
        10.0 * (p0 / worst.max(1e-300)).log10()
    }

    /// Item 2: a 1 kHz sine at 50 % mixed in an export's video-frame blocks (29.97 fps: 1601 and
    /// 1602 samples) from an odd sample sounds at 500 Hz, with spurious tones far below upstream's
    /// block-relative blend, which drops half a source sample at every block that starts on an
    /// odd sample (and has no right neighbour for a block's last sample). (The linear blend's own
    /// image, about 59 dB down at 23.5 kHz, is the same in both and above the band judged.)
    #[test]
    fn a_half_speed_tone_has_no_block_join_spurs() {
        let (p, cid) = project(&[(200.0, 0.0, 0.0, 4.0, None)]);
        // 9600 samples: 500 Hz falls exactly on bin 100.
        let (from, n, main) = (317i64, 9600usize, 100usize);
        let sizes = [1601usize, 1602];
        let ours: Vec<f64> = left(&blocks(&p, &Wave(tone1k), cid, from, n, &sizes)).into_iter().map(f64::from).collect();
        // Upstream (63e5068f), from each block's own start.
        let mut theirs = Vec::with_capacity(n);
        let mut at = 0usize;
        for size in sizes.iter().cycle() {
            if at >= n {
                break;
            }
            let m = (*size).min(n - at);
            let i0 = from + at as i64;
            let lt = sample_tick(i0, RATE).0 / 2;
            let base = (i128::from(lt) * i128::from(RATE)).div_euclid(i128::from(TICKS_PER_SECOND)) as i64;
            let src_n = (m as f64 * 0.5).ceil() as usize;
            let s = |j: usize| tone1k((base + j as i64) as f64 / f64::from(RATE)) as f32;
            for i in 0..m {
                let x = i as f64 * 0.5;
                let j = (x as usize).min(src_n - 1);
                let k = if j + 1 >= src_n { j } else { j + 1 };
                theirs.push(f64::from(s(j) + (s(k) - s(j)) * (x - j as f64) as f32));
            }
            at += m;
        }
        let (ours_db, theirs_db) = (spur_db(&ours, main), spur_db(&theirs, main));
        assert!(bin_power(&ours, main) > 1000.0 * bin_power(&ours, 2 * main), "the tone is at 500 Hz");
        assert!(ours_db > 80.0, "spurious tones only {ours_db:.1} dB down");
        assert!(ours_db > theirs_db + 40.0, "{ours_db:.1} dB down vs upstream's {theirs_db:.1} dB");
    }

    /// The largest sample-to-sample step of the left channel in `[i0, i1)`.
    fn max_step(m: &[f32], i0: usize, i1: usize) -> f32 {
        left(m)[i0..i1].windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max)
    }

    /// Clip A [0, 0.5 s) ends at a zero crossing; clip B [0.5, 1 s) starts at the tone's peak.
    fn cut(meta_a: Option<ClipMeta>, meta_b: Option<ClipMeta>) -> (Project, ItemId) {
        let b_start = 0.3 - 0.25 / 440.0;
        project(&[(100.0, 0.0, 0.0, 0.5, meta_a), (100.0, b_start, 0.5, 1.0, meta_b)])
    }

    /// The hard cut between two loud sequence clips has no step above the
    /// tone's own largest step (plus the ramp's slope); the same Layer-view layers jump by the
    /// tone's peak; the ramps are the same in any blocks.
    #[test]
    fn a_hard_cut_between_clips_is_ramped_in_any_blocks() {
        let c = RATE as usize / 2;
        let own = (0.5 * std::f64::consts::TAU * 440.0 / f64::from(RATE)) as f32;
        let ramp = 0.5 / declick_len(RATE) as f32;
        let (p, cid) = cut(None, None);
        let raw = whole(&p, &Wave(tone440), cid, 0, RATE as usize);
        assert!(max_step(&raw, c - 500, c + 500) > 0.45, "Layer-view layers keep their hard cut");
        let (p, cid) = cut(clip(), clip());
        let m = whole(&p, &Wave(tone440), cid, 0, RATE as usize);
        let step = max_step(&m, c - 500, c + 500);
        assert!(step <= own + ramp + 1e-4, "step {step} at the cut (tone {own}, ramp {ramp})");
        assert!(left(&m)[c].abs() < 0.01 && left(&raw)[c].abs() > 0.49 && left(&m)[c + 240] == left(&raw)[c + 240], "B ramps up over 5 ms");
        // The tone away from the cut is untouched.
        assert_eq!(same_bits(&m[(c - 1000) * 2..(c - 300) * 2], &raw[(c - 1000) * 2..(c - 300) * 2]), None);
        let many = blocks(&p, &Wave(tone440), cid, 0, RATE as usize, &[1024, 37, 1, 241]);
        assert_eq!(same_bits(&m, &many), None, "the ramps depend on the blocks");
    }

    /// Item 3: an edge with a fade (or a transition) gets no extra ramp; a split clip's seamless
    /// halves don't dip at the split.
    #[test]
    fn faded_transitioned_and_split_edges_get_no_ramp() {
        let fade = Fade { len: secs(0.1), curve: FadeCurve::Linear, video: true, audio: true };
        let (p, cid) = cut(clip(), Some(ClipMeta { audio: Some(0), fade_in: Some(fade), ..Default::default() }));
        let m = left(&whole(&p, &Wave(tone440), cid, 0, RATE as usize));
        let c = RATE as usize / 2;
        assert!((m[c] - 0.5).abs() < 1e-3, "a faded in edge starts at once (its fade is Audio Levels keys): {}", m[c]);
        assert!(m[c - 1].abs() < 1e-3 && m[c - 100].abs() < 0.5 * 101.0 / 241.0, "A's hard out edge still ramps");

        // A transition: B's in edge and A's tail (under it) are soft, B's out edge and A's in edge hard.
        let (p, cid) = project(&[
            (100.0, 0.0, 0.0, 0.6, clip()),
            (100.0, 0.0, 0.5, 1.0, Some(ClipMeta { audio: Some(0), transition_in: Some(Transition::default()), ..Default::default() })),
        ]);
        let comp = p.comp(cid).map(|c| c.layers.clone()).unwrap_or_default();
        let mut c = Comp::new(64, 64, FrameRate::new(25, 1), secs(4.0));
        c.layers = comp;
        assert_eq!((soft_edges(&c, 0, seamless), soft_edges(&c, 1, seamless)), ((false, true), (true, false)));

        // A split: no dip where the halves meet; the outer out edge (a cut) still ramps, the outer
        // in edge (the file's own start) doesn't.
        let (p, cid) = project(&[(100.0, 0.0, 0.0, 0.5, clip()), (100.0, 0.0, 0.5, 1.0, clip())]);
        let m = left(&whole(&p, &Wave(tone440), cid, 0, RATE as usize));
        let want = |j: usize| tone440(j as f64 / f64::from(RATE)) as f32;
        let c = RATE as usize / 2;
        assert!((c - 300..c + 300).all(|j| (m[j] - want(j)).abs() < 1e-6), "the split dips");
        assert!((m[1] - want(1)).abs() < 1e-6 && m[RATE as usize - 1].abs() < 1e-3, "only the cut outer edge ramps");
    }

    fn cos440(t: f64) -> f64 {
        0.5 * (std::f64::consts::TAU * 440.0 * t).cos()
    }

    /// A clip's sound is de-clicked only at a real cut. Where the clip starts or
    /// ends with its file (and no other sound abuts it there) it starts and stops as the file
    /// does; a trimmed edge, or one another clip ends or starts on, still ramps over 5 ms.
    #[test]
    fn only_real_cuts_are_de_clicked() {
        let r = RATE as usize;
        let (c, half) = (r / 2, declick_len(RATE) as usize / 2);
        let want = |s: f64| cos440(s) as f32;
        // At the file's start: sample 0 is the file's first, at full level. Trimmed by 0.2 s: ramped.
        let (p, cid) = project(&[(100.0, 0.0, 0.0, 0.5, clip())]);
        let m = left(&whole(&p, &Wave(cos440), cid, 0, r));
        assert!((m[0] - want(0.0)).abs() < 1e-6 && (m[half] - want(half as f64 / f64::from(RATE))).abs() < 1e-6, "the file's own start is ramped: {}", m[0]);
        let (p, cid) = project(&[(100.0, -0.2, 0.0, 0.5, clip())]);
        let m = left(&whole(&p, &Wave(cos440), cid, 0, r));
        assert!(m[0].abs() < 0.5 / 240.0 + 1e-4 && m[half].abs() < 0.3, "a trimmed in point isn't ramped: {} {}", m[0], m[half]);
        // At the file's end (20 s, the clip's out point at 0.5 s): its last sample at full level.
        // Trimmed (out before the end): ramped.
        let (p, cid) = project(&[(100.0, -19.5, 0.0, 0.5, clip())]);
        let m = left(&whole(&p, &Wave(cos440), cid, 0, r));
        assert!((m[c - 1] - want(20.0 - 1.0 / f64::from(RATE))).abs() < 1e-6, "the file's own end is ramped: {}", m[c - 1]);
        let (p, cid) = project(&[(100.0, -19.0, 0.0, 0.5, clip())]);
        let m = left(&whole(&p, &Wave(cos440), cid, 0, r));
        assert!(m[c - 1].abs() < 0.5 / 240.0 + 1e-4, "a trimmed out point isn't ramped: {}", m[c - 1]);
        // Two whole files back to back on one track: B starts with its file, but A's sound stops
        // on that sample, so both edges are a cut and ramp.
        let (p, cid) = project(&[(100.0, -19.5, 0.0, 0.5, clip()), (100.0, 0.5, 0.5, 1.0, clip())]);
        let m = left(&whole(&p, &Wave(cos440), cid, 0, r));
        assert!(m[c - 1].abs() < 0.5 / 240.0 + 1e-4 && m[c].abs() < 0.5 / 240.0 + 1e-4, "abutting clips aren't ramped: {} {}", m[c - 1], m[c]);
        // The same without a clip next to it: B's in edge stays as the file starts.
        let (p, cid) = project(&[(100.0, 0.5, 0.5, 1.0, clip())]);
        let m = left(&whole(&p, &Wave(cos440), cid, 0, r));
        assert!((m[c] - want(0.0)).abs() < 1e-6, "{}", m[c]);
        // Which edges ramp doesn't depend on the blocks.
        let (p, cid) = project(&[(100.0, -19.5, 0.0, 0.5, clip()), (100.0, 0.5, 0.5, 1.0, clip()), (100.0, -0.2, 1.0, 1.5, clip())]);
        assert_eq!(same_bits(&whole(&p, &Wave(cos440), cid, 0, r * 2), &blocks(&p, &Wave(cos440), cid, 0, r * 2, &[1024, 37, 1, 241])), None);
    }

    /// Instantaneous pitch of the left channel over `[i0, i1)`, by zero crossings (Hz).
    fn pitch(m: &[f32], i0: usize, i1: usize) -> f64 {
        let l = left(m);
        let n = l[i0..i1].windows(2).filter(|w| (w[0] < 0.0) != (w[1] < 0.0)).count();
        n as f64 / 2.0 / ((i1 - i0) as f64 / f64::from(RATE))
    }

    /// Item 4 (D8b): a reversed clip of a rising chirp plays it falling, sample for sample the
    /// source mirrored; at 50 % it falls at half the pitch; both are the same in any blocks.
    #[test]
    fn reversed_layers_play_backwards_in_any_blocks() {
        let r = RATE as usize;
        // −100 % over [0, 1 s), started as Time-Reverse does (the in point shows the frame at
        // 1 s − one comp frame, 0.04 s): the sound at comp time t is source time 1 − t.
        let (p, cid) = project(&[(-100.0, 0.96, 0.0, 1.0, clip())]);
        let m = whole(&p, &Wave(chirp), cid, 0, r);
        let (early, late) = (pitch(&m, 0, r / 10), pitch(&m, r * 9 / 10, r));
        assert!(early > 900.0 && late < 300.0, "falls from {early:.0} Hz to {late:.0} Hz");
        let l = left(&m);
        let want = |j: usize| chirp((r - j) as f64 / f64::from(RATE)) as f32;
        assert!((1000..r - 1000).all(|j| (l[j] - want(j)).abs() < 1e-6), "not the source mirrored");
        assert_eq!(same_bits(&m, &blocks(&p, &Wave(chirp), cid, 0, r, &[1024, 37, 1, 5000])), None);

        // −200 %: over 2 s (start 2 s − one comp frame), source time (2 − t) / 2, from 1 s back
        // to 0 at half speed.
        let (p, cid) = project(&[(-200.0, 1.96, 0.0, 2.0, clip())]);
        let m = whole(&p, &Wave(chirp), cid, 0, 2 * r);
        let (early, late) = (pitch(&m, 0, r / 10), pitch(&m, 2 * r - r / 10, 2 * r));
        assert!((420.0..520.0).contains(&early) && (90.0..150.0).contains(&late), "falls from {early:.0} Hz to {late:.0} Hz at half speed");
        let l = left(&m);
        let want = |j: usize| chirp((2.0 - j as f64 / f64::from(RATE)) / 2.0) as f32;
        assert!((1000..2 * r - 1000).all(|j| (l[j] - want(j)).abs() < 2e-3), "not the source mirrored at half speed");
        assert_eq!(same_bits(&whole(&p, &Wave(chirp), cid, 317, 2 * r - 317), &blocks(&p, &Wave(chirp), cid, 317, 2 * r - 317, &[1024])), None);
    }

    /// Review of item 3: the halves of a split don't continue each other's sound when one of
    /// them changes its gain at the seam (a fade on either side, a lower level, one half soloed),
    /// so the hard edge at the seam is ramped like any cut.
    #[test]
    fn a_split_whose_halves_differ_at_the_seam_is_ramped() {
        // The seam on the tone's peak.
        let seam = 0.5 + 0.25 / 440.0;
        let own = (0.5 * std::f64::consts::TAU * 440.0 / f64::from(RATE)) as f32;
        let ramp = 0.5 / declick_len(RATE) as f32;
        let c = (seam * f64::from(RATE)).ceil() as usize;
        let cases: [(&str, fn(&mut Layer, &mut Layer)); 4] = [
            ("B fades in", |_, b| {
                b.clip.as_mut().into_iter().for_each(|c| c.fade_in = Some(Fade { len: secs(0.1), curve: FadeCurve::Linear, video: false, audio: true }))
            }),
            ("A fades out", |a, _| {
                a.clip.as_mut().into_iter().for_each(|c| c.fade_out = Some(Fade { len: secs(0.1), curve: FadeCurve::Linear, video: false, audio: true }))
            }),
            ("B is silent", |_, b| {
                if let Some(p) = b.props.sub_mut("audio").and_then(|g| g.get_mut("levels")) {
                    p.value = effectcraft_project::Value::Vec2([-100.0, -100.0]);
                }
            }),
            ("A is soloed", |a, _| a.switches.solo = true),
        ];
        for (why, change) in cases {
            let (mut p, cid) = project(&[(100.0, 0.0, 0.0, seam, clip()), (100.0, 0.0, seam, 1.0, clip())]);
            if let Some(ItemKind::Comp(comp)) = p.item_mut(cid).map(|i| &mut i.kind) {
                let comp = Arc::make_mut(comp);
                // `Layers` has no `split_at_mut`: the two layers out and back.
                let (mut a, mut b) = (comp.layers[0].clone(), comp.layers[1].clone());
                change(&mut a, &mut b);
                (comp.layers[0], comp.layers[1]) = (a, b);
                effectcraft_project::edit_sequence::bake_comp(comp);
            }
            let m = whole(&p, &Wave(tone440), cid, 0, RATE as usize);
            let step = max_step(&m, c - 500, c + 500);
            assert!(step <= own + ramp + 1e-4, "{why}: step {step} at the seam (tone {own}, ramp {ramp})");
        }
    }

    /// Gives layer `i` of comp `cid` a Time Remap with `keys` (layer time s, source
    /// time s, hold key).
    fn remap(p: &mut Project, cid: ItemId, i: usize, keys: &[(f64, f64, bool)]) {
        let mut next = p.next_id;
        let mut tr = build::Ids(&mut next).prop("timeRemap", "Time Remap", Value::Scalar(0.0));
        p.next_id = next;
        tr.keys = keys
            .iter()
            .map(|&(t, v, hold)| {
                let k = Keyframe::new(secs(t), Value::Scalar(v));
                if hold { k.hold() } else { k }
            })
            .collect();
        if let Some(ItemKind::Comp(comp)) = p.item_mut(cid).map(|i| &mut i.kind)
            && let Some(l) = Arc::make_mut(comp).layers.get_mut(i)
        {
            l.props.children.push(Node::Prop(tr));
        }
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    /// A remap from 0 to 2 s over 4 s of comp time sounds like the same layer at a
    /// 200 % stretch (half speed), bit for bit: both go through one blend, and the positions can
    /// differ only by the remap value's rounding to a tick (2e-7 of a sample at 48 kHz).
    #[test]
    fn a_linear_remap_plays_like_the_same_stretch() {
        let n = 4 * RATE as usize;
        let (mut p, cid) = project(&[(100.0, 0.0, 0.0, 4.0, None)]);
        remap(&mut p, cid, 0, &[(0.0, 0.0, false), (4.0, 2.0, false)]);
        let remapped = whole(&p, &Wave(tone440), cid, 0, n);
        let (p, cid) = project(&[(200.0, 0.0, 0.0, 4.0, None)]);
        let stretched = whole(&p, &Wave(tone440), cid, 0, n);
        assert!(stretched.iter().any(|v| v.abs() > 0.49), "the stretched layer sounds");
        let d = max_diff(&remapped, &stretched);
        assert_eq!(same_bits(&remapped, &stretched), None, "the remap differs from the stretch (by up to {d})");
    }

    /// A remap that eases, holds, runs backwards and forwards again is the same in
    /// one block as in 1024-sample device blocks from an odd sample and in odd blocks, bit for bit
    /// (the clip's ramps included).
    #[test]
    fn remapped_audio_is_the_same_in_any_blocks() {
        let (mut p, cid) = project(&[(100.0, 0.0, 0.0, 3.5, clip())]);
        remap(&mut p, cid, 0, &[(0.0, 0.0, false), (1.0, 0.5, false), (1.5, 0.5, false), (2.0, 0.2, false), (3.0, 1.5, false)]);
        if let Some(ItemKind::Comp(comp)) = p.item_mut(cid).map(|i| &mut i.kind)
            && let Some(tr) = Arc::make_mut(comp).layers.get_mut(0).and_then(|l| l.props.get_mut("timeRemap"))
        {
            tr.keys.iter_mut().for_each(|k| *k = k.clone().eased());
        }
        let n = 3 * RATE as usize + 12_345;
        let one = whole(&p, &Wave(chirp), cid, 317, n);
        assert!(one.iter().any(|v| v.abs() > 0.4), "the clip sounds");
        for sizes in [&[1024usize][..], &[1601, 1602], &[1920, 37, 1024, 5000, 1, 333]] {
            assert_eq!(same_bits(&one, &blocks(&p, &Wave(chirp), cid, 317, n, sizes)), None, "{sizes:?}: blocks change the mix");
        }
    }

    /// A held remap is silent over the hold and plays the source before and after it,
    /// with a hard edge on a Layer-view layer and the 5 ms ramp on a sequence clip.
    #[test]
    fn a_remap_hold_is_silent() {
        let r = RATE as usize;
        let keys = [(0.0, 0.0, false), (1.0, 1.0, false), (2.0, 1.0, false), (3.0, 2.0, false)];
        let want = |j: usize| tone440(j as f64 / f64::from(RATE)) as f32;
        let own = (0.5 * std::f64::consts::TAU * 440.0 / f64::from(RATE)) as f32;
        let ramp = 0.5 / declick_len(RATE) as f32;
        for meta in [None, clip()] {
            let ramped = meta.is_some();
            let (mut p, cid) = project(&[(100.0, 0.0, 0.0, 3.0, meta)]);
            remap(&mut p, cid, 0, &keys);
            let both = whole(&p, &Wave(tone440), cid, 0, 3 * r);
            let m = left(&both);
            assert!(m[r..2 * r].iter().all(|v| *v == 0.0), "ramped {ramped}: sound in the hold");
            assert!((1000..r - 1000).all(|j| (m[j] - want(j)).abs() < 1e-6), "ramped {ramped}: not the source before the hold");
            assert!((2 * r + 1000..3 * r - 1000).all(|j| (m[j] - want(j - r)).abs() < 1e-6), "ramped {ramped}: not the source after the hold");
            // The tone peaks near 1 s, so a hard edge there steps by about its amplitude.
            let step = max_step(&both, r - 500, r + 500).max(max_step(&both, 2 * r - 500, 2 * r + 500));
            if ramped {
                assert!(step <= own + ramp + 1e-4, "step {step} at the hold");
                assert!(m[r - 1].abs() < 0.5 / 241.0 + 1e-4 && m[2 * r].abs() < 0.5 / 241.0 + 1e-4, "the clip ramps at the hold");
            } else {
                assert!((m[r - 1] - want(r - 1)).abs() < 1e-6 && (m[2 * r] - want(r)).abs() < 1e-6, "a Layer-view layer keeps hard edges");
            }
        }
    }

    /// A remap that runs backwards is silent; one that jumps (a Hold key) is silent
    /// only across the jump.
    #[test]
    fn a_reversed_or_jumping_remap_is_silent() {
        let r = RATE as usize;
        let (mut p, cid) = project(&[(100.0, 0.0, 0.0, 2.0, None)]);
        remap(&mut p, cid, 0, &[(0.0, 2.0, false), (2.0, 0.0, false)]);
        assert!(whole(&p, &Wave(tone440), cid, 0, 2 * r).iter().all(|v| *v == 0.0), "a reversed remap sounds");
        // Plays 0 to 1 s, then jumps to 10 s and plays on.
        let (mut p, cid) = project(&[(100.0, 0.0, 0.0, 2.0, None)]);
        remap(&mut p, cid, 0, &[(0.0, 0.0, false), (1.0, 1.0, true), (1.0 + 1.0 / f64::from(RATE), 10.0, false), (2.0, 11.0, false)]);
        let m = left(&whole(&p, &Wave(tone440), cid, 0, 2 * r));
        let want = |t: f64| tone440(t) as f32;
        assert!(m[r..r + 64].iter().all(|v| *v == 0.0), "no silence across the jump");
        assert!((1000..r).all(|j| (m[j] - want(j as f64 / f64::from(RATE))).abs() < 1e-6), "before the jump");
        // After it the source runs from 10 s (at 1 s + 1 sample) to 11 s (at 2 s), read between
        // samples (the linear blend's error on a 440 Hz tone is about 2e-4).
        let t1 = 1.0 + 1.0 / f64::from(RATE);
        let after = |j: usize| want(10.0 + (j as f64 / f64::from(RATE) - t1) / (2.0 - t1));
        assert!((r + 64..2 * r - 1000).all(|j| (m[j] - after(j)).abs() < 1e-3), "after the jump");
    }

    /// A layer without Time Remap reads its sound as before: at 100 % the source as
    /// it is, stretched through the per-sample positions, bit for bit.
    #[test]
    fn a_layer_without_remap_is_unchanged() {
        let r = RATE as usize;
        let (p, cid) = project(&[(100.0, 0.0, 0.0, 1.0, None)]);
        let m = left(&whole(&p, &Wave(tone440), cid, 0, r));
        assert!((0..r).all(|j| m[j].to_bits() == (tone440(j as f64 / f64::from(RATE)) as f32).to_bits()));
        let (p, cid) = project(&[(150.0, 0.0123, 0.0, 1.0, None)]);
        let m = left(&whole(&p, &Wave(tone440), cid, 0, r));
        let Some(l) = p.comp(cid).and_then(|c| c.layers.first().cloned()) else { panic!("no layer") };
        let tone = |j: i64| tone440(j as f64 / f64::from(RATE)) as f32;
        for (s, v) in m.iter().enumerate() {
            let (j, f) = source_pos(&l, s as i64, RATE, Tick::ZERO);
            let want = tone(j) + (tone(j + 1) - tone(j)) * f;
            assert_eq!(v.to_bits(), want.to_bits(), "sample {s}");
        }
    }

    /// A remapped precomp mixes its nested comp at the remapped source times: like the
    /// same precomp at 200 %, and silent over a hold.
    #[test]
    fn a_remapped_precomp_follows_the_remap() {
        let r = RATE as usize;
        let precomp = |stretch: f64, keys: &[(f64, f64, bool)]| {
            let (mut p, inner) = project(&[(100.0, 0.0, 0.0, 4.0, None)]);
            let mut outer = Comp::new(64, 64, FrameRate::new(25, 1), secs(4.0));
            let mut l = build::layer(&mut p, &outer, "pre", LayerSource::Comp { item: inner }, (64, 64), None);
            l.stretch = stretch;
            l.out_point = secs(4.0);
            outer.layers.push(l);
            let oid = p.add_item("Outer", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(outer.into()));
            if !keys.is_empty() {
                remap(&mut p, oid, 0, keys);
            }
            (p, oid)
        };
        let (p, oid) = precomp(100.0, &[(0.0, 0.0, false), (4.0, 2.0, false)]);
        let remapped = whole(&p, &Wave(tone440), oid, 0, 4 * r);
        let (p, oid) = precomp(200.0, &[]);
        let stretched = whole(&p, &Wave(tone440), oid, 0, 4 * r);
        assert!(stretched.iter().any(|v| v.abs() > 0.49), "the precomp sounds");
        let d = max_diff(&remapped, &stretched);
        assert_eq!(same_bits(&remapped, &stretched), None, "the remapped precomp differs from the stretch (by up to {d})");
        let (p, oid) = precomp(100.0, &[(0.0, 0.0, false), (1.0, 1.0, false), (2.0, 1.0, false), (3.0, 2.0, false)]);
        let m = whole(&p, &Wave(tone440), oid, 0, 3 * r);
        assert!(m[2 * r..4 * r].iter().all(|v| *v == 0.0) && m[2 * r - 200..2 * r].iter().any(|v| v.abs() > 0.1), "the precomp holds silent");
    }

    /// a split clip's half frozen (or retimed) on its own through Time Remap
    /// doesn't continue the other half's sound, so the seam is ramped like any cut; halves that
    /// share their remap still play through the seam without a dip.
    #[test]
    fn a_split_with_one_half_remapped_is_ramped_at_the_seam() {
        // The seam on the tone's peak.
        let seam = 0.5 + 0.25 / 440.0;
        let own = (0.5 * std::f64::consts::TAU * 440.0 / f64::from(RATE)) as f32;
        let ramp = 0.5 / declick_len(RATE) as f32;
        let c = (seam * f64::from(RATE)).ceil() as usize;
        let cases: [(&str, usize, &[(f64, f64, bool)]); 3] = [
            ("B frozen on its first frame", 1, &[(seam, seam, false), (1.0, seam, false)]),
            ("A frozen", 0, &[(0.0, 0.0, false), (seam, 0.0, false)]),
            ("B at half speed from a later frame", 1, &[(seam, 0.2, false), (1.0, 0.2 + (1.0 - seam) / 2.0, false)]),
        ];
        for (why, half, keys) in cases {
            let (mut p, cid) = project(&[(100.0, 0.0, 0.0, seam, clip()), (100.0, 0.0, seam, 1.0, clip())]);
            remap(&mut p, cid, half, keys);
            let m = whole(&p, &Wave(tone440), cid, 0, RATE as usize);
            let step = max_step(&m, c - 500, c + 500);
            assert!(step <= own + ramp + 1e-4, "{why}: step {step} at the seam (tone {own}, ramp {ramp})");
        }
        // Both halves with the same remap (a remapped clip split): no dip.
        let (mut p, cid) = project(&[(100.0, 0.0, 0.0, seam, clip()), (100.0, 0.0, seam, 1.0, clip())]);
        let keys = [(0.0, 0.0, false), (1.0, 1.0, false)];
        remap(&mut p, cid, 0, &keys);
        remap(&mut p, cid, 1, &keys);
        let m = left(&whole(&p, &Wave(tone440), cid, 0, RATE as usize));
        let want = |j: usize| tone440(j as f64 / f64::from(RATE)) as f32;
        assert!((c - 300..c + 300).all(|j| (m[j] - want(j)).abs() < 1e-6), "the remapped split dips");
    }
}
