//! The effect host's side of the audio feature cache
//! Which file, track and time mapping a layer's sound
//! has ([`effectcraft_effects::EffectHost::audio_source`]).

use effectcraft_effects::audio_feat::{self, AudioSource, RemapGrid};
use effectcraft_project::{GroupKind, ItemKind, Layer, LayerId, LayerSource, Property};
use effectcraft_time::Tick;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use crate::disk_cache::Hash128;
use crate::eval::EvalCtx;

/// Layer `id`'s [`AudioSource`]: footage layers with sound only (precomps, sequence clips and
/// buses: `None`). The key is the file's path, size and modification time (edited files get a
/// new one); the mapping is the layer's start and stretch, as `Layer::layer_time` reads them.
/// public: Effect Controls asks it for Jolt's "needs a footage layer with sound".
/// And what the mixer plays: a reversed layer one comp frame early
/// (`audio_resample::layer_resampled`), a layer with Time Remap along the remap curve
/// ([`remap_grid`]).
pub fn audio_source(ctx: &EvalCtx, id: u64) -> Option<AudioSource> {
    let t = ctx.time.seconds();
    audio_source_over(ctx, id, [t, t])
}

/// [`audio_source`] for a caller that will read comp times `span`: the grid of an
/// expression Time Remap is built only over that (and [`EXPR_LOOK_BACK_S`] before it, for
/// `AudioSource::heard_from`), in one-second chunks at the 10 ms step that are remembered for the
/// live project revision ([`remap_grid`]); a keyframed remap's grid covers the whole layer.
pub fn audio_source_over(ctx: &EvalCtx, id: u64, span: [f64; 2]) -> Option<AudioSource> {
    let layer = ctx.layer(LayerId(id))?;
    let LayerSource::Footage { item } = &layer.source else { return None };
    let ItemKind::Footage(f) = &ctx.project.item(*item)?.kind else { return None };
    if !f.has_audio || f.path.is_empty() || !layer.stretch.is_finite() || layer.stretch == 0.0 {
        return None;
    }
    // Backwards plays the span mirrored: the remap is read over the mirrored span,
    // and the far end of it (where a heard run begins) for `heard_from`.
    let mirror = plays_backwards(layer).then(|| mirror_sum(layer));
    let remap_span = match mirror {
        Some(m) => [m - span[0].max(span[1]), m - span[0].min(span[1])],
        None => span,
    };
    let remap = layer.props.get("timeRemap").and_then(|p| remap_grid(ctx, layer, p, remap_span, mirror.is_some()));
    let reversed = layer.stretch < 0.0 && remap.is_none();
    Some(AudioSource {
        key_file: file_key(&f.path),
        track: effectcraft_project::audio_tracks::layer_track(layer),
        to_source: (layer.start_time.seconds(), 100.0 / layer.stretch),
        plays: [layer.in_point.seconds(), layer.out_point.seconds()],
        back: if reversed { ctx.comp.frame_rate.frame_duration().seconds() } else { 0.0 },
        remap,
        mirror,
    })
}

/// Does layer `layer`'s enabled audio chain hold Backwards (`audio_fx::reverses`)?
/// The mixer's test (`audio.rs` `audio_effect_groups`, `rack_host::plays_backwards`), repeated here
/// so the upstream-side mixer files stay as they are.
fn plays_backwards(layer: &Layer) -> bool {
    layer.switches.effects
        && layer.effects().is_some_and(|fx| {
            fx.groups().filter(|g| g.enabled).any(|g| matches!(&g.kind, GroupKind::Effect { effect } if effectcraft_effects::audio_fx::reverses(effect)))
        })
}

/// [`AudioSource::mirror`] of `layer`: `layer_raw` hears comp sample `k` as sample
/// `in + out − 1 − k` (in and out rounded up to whole samples), here at [`audio_feat::RATE`].
fn mirror_sum(layer: &Layer) -> f64 {
    let r = i64::from(audio_feat::RATE);
    let ceil = |t: Tick| Tick(t.0.saturating_neg()).to_units_floor(r).saturating_neg();
    ceil(layer.in_point).saturating_add(ceil(layer.out_point)).saturating_sub(1) as f64 / r as f64
}

/// The points the mixer plays Time Remap `p` of `layer` through
/// (`audio_resample::layer_remapped` reads it every 64 samples): the property's value (a source
/// time) at [`REMAP_STEP_S`] steps over the layer's in..out, at most [`REMAP_POINTS`] of them
/// (an expression: [`REMAP_EXPR_POINTS`], it runs a script per point), so a layer longer than
/// about 5 min (an expression: 2.5 s) sees a segment's edge up to a step late. `None`: no usable
/// span. an expression's grid is no longer 256 points over the whole layer (a step
/// of 0.7 s on a 3 min layer, rebuilt on every call) but [`expr_grid`]'s chunks. a keyframed remap's grid depends only on the property and the
/// layer's timing, so it is built once per state ([`GRIDS`]) instead of on every call (each
/// Jolt / Pin Field frame, each React to read, each Effect Controls check).
/// `mirrored`: heard Backwards ([`AudioSource::mirror`]; `span` is then the
/// mirrored one), so an expression's grid looks on from the span, not back ([`expr_grid_ahead`]).
fn remap_grid(ctx: &EvalCtx, layer: &Layer, p: &Property, span: [f64; 2], mirrored: bool) -> Option<Arc<RemapGrid>> {
    let (a, b) = (layer.in_point.seconds(), layer.out_point.seconds());
    if !(a.is_finite() && b.is_finite() && b > a) {
        return None;
    }
    if p.has_expression() {
        return expr_grid(ctx, layer, p, [a, b], span, mirrored).map(Arc::new);
    }
    let Some(key) = grid_key(layer, p) else { return build_grid(ctx, layer, p, [a, b], REMAP_POINTS).map(Arc::new) };
    if let Some(g) = GRIDS.lock().ok().and_then(|m| m.iter().find(|(k, _)| *k == key).map(|(_, g)| g.clone())) {
        return Some(g);
    }
    let g = Arc::new(build_grid(ctx, layer, p, [a, b], REMAP_POINTS)?);
    if let Ok(mut m) = GRIDS.lock() {
        if m.len() >= GRID_MEMO {
            m.pop_front();
        }
        m.push_back((key, g.clone()));
    }
    Some(g)
}

/// The keyframed remap grids built lately, by [`grid_key`].
static GRIDS: Mutex<VecDeque<(u128, Arc<RemapGrid>)>> = Mutex::new(VecDeque::new());
const GRID_MEMO: usize = 16;

/// What a keyframed remap's grid depends on: the property (keys, value) and
/// the layer's start, stretch, in and out (`EvalCtx::value` reads keys at the layer time).
fn grid_key(layer: &Layer, p: &Property) -> Option<u128> {
    let mut h = Hash128::default();
    h.write(b"ec.audio_feat.remap_grid.1");
    h.write(&serde_json::to_vec(p).ok()?);
    for v in [layer.start_time.0, layer.in_point.0, layer.out_point.0] {
        h.write_u64(v as u64);
    }
    h.write_u64(layer.stretch.to_bits());
    Some(h.finish())
}

/// The grid of [`remap_grid`] over comp times `span`, at most `cap` steps.
fn build_grid(ctx: &EvalCtx, layer: &Layer, p: &Property, [a, b]: [f64; 2], cap: usize) -> Option<RemapGrid> {
    let n = (((b - a) / REMAP_STEP_S).ceil() as usize).clamp(1, cap);
    let pts = (0..=n)
        .map(|k| {
            let c = a + (b - a) * k as f64 / n as f64;
            (c, ctx.at(Tick::from_seconds_f64(c)).value(layer, p).as_f64())
        })
        .collect();
    RemapGrid::new(pts)
}

/// The grid of an expression Time Remap over comp times `span` (clamped to the
/// layer's `[a, b]`): the property's value at the [`REMAP_STEP_S`] steps, plus `a` and `b`
/// themselves, computed in whole-second chunks ([`expr_chunk`]) from [`EXPR_LOOK_BACK_S`] before
/// `span` to its end, at most [`EXPR_MAX_CHUNKS`] of them. Each chunk is remembered for the live
/// project's revision, so reading the same span again (every Jolt / Pin Field frame, every React
/// to read, every Effect Controls check) evaluates the expression not at all. Outside the chunks
/// the grid is silent (`AudioSource::plays_at`). further back, a second at a
/// time, while the run of sound under the span's start reaches the grid's start (a slow run: up
/// to `HEARD_LOOK_BACK_S / REMAP_HOLD_SPEED` = 16 comp s).
/// `mirrored` (Backwards): [`expr_grid_ahead`].
fn expr_grid(ctx: &EvalCtx, layer: &Layer, p: &Property, [a, b]: [f64; 2], span: [f64; 2], mirrored: bool) -> Option<RemapGrid> {
    let (s0, s1) = (span[0].min(span[1]), span[0].max(span[1]));
    // A span that isn't one reads around the context's time: `None` here
    // made the caller treat the layer as not remapped at all (wrong source times, not silence).
    let t = ctx.time.seconds();
    let (s0, s1) = if s0.is_finite() && s1.is_finite() { (s0, s1) } else { (t, t) };
    if !(s0.is_finite() && s1.is_finite()) {
        return None;
    }
    let (s0, s1) = (s0.clamp(a, b), s1.clamp(a, b));
    if mirrored {
        return expr_grid_ahead(ctx, layer, p, [a, b], [s0, s1]);
    }
    // A span longer than the cap loses its start, not its end: the end is
    // where the frame is (Pin Field's newest row, Jolt's current hits), the start only history.
    let last = s1.floor() as i64;
    let first = ((s0 - EXPR_LOOK_BACK_S).max(a).floor() as i64).max(last - (EXPR_MAX_CHUNKS - 1));
    // How far back a slow run may have begun: the followers' look-back of source
    // at the slowest speed that sounds (16 comp s), within the layer and the chunk cap.
    let earliest = ((s0 - audio_feat::HEARD_LOOK_BACK_S / audio_feat::REMAP_HOLD_SPEED).max(a).floor() as i64).max(last - (EXPR_MAX_CHUNKS - 1)).min(first);
    let volatile = reads_outside(p);
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for i in first..=last {
        // Neighbouring chunks share their boundary point.
        merge(&mut pts, &expr_chunk(ctx, layer, p, [a, b], i, volatile));
    }
    let mut first = first;
    loop {
        let open_start = pts.first().is_some_and(|q| q.0 > a + 1e-9);
        let g = RemapGrid::windowed(pts, open_start)?;
        // The run under the span's start reaches the grid's start within the
        // followers' look-back (a run slower than 1:1): one more second back, until the run's
        // start is in the grid. Only then: a run at 1:1 or faster is seen within the 2 s above.
        if first <= earliest || !g.run_reaches_open_start(s0, audio_feat::HEARD_LOOK_BACK_S) {
            return Some(g);
        }
        first -= 1;
        let mut ahead: Vec<(f64, f64)> = Vec::new();
        merge(&mut ahead, &expr_chunk(ctx, layer, p, [a, b], first, volatile));
        merge(&mut ahead, &g.into_points());
        pts = ahead;
    }
}

/// [`expr_grid`] of a layer heard Backwards, over the (mirrored, clamped)
/// span `[s0, s1]`. Mirrored, the frame is at the span's *start* and a run is heard from its
/// *end*, so everything runs the other way: from `s0`'s second to [`EXPR_LOOK_BACK_S`] past `s1`,
/// at most [`EXPR_MAX_CHUNKS`] from `s0` on (a long span loses its end), then a second at a time
/// further on while the run of sound under `s1` reaches the grid's end within the followers' look
/// (`AudioSource::heard_from` reads where it ends): up to `HEARD_LOOK_BACK_S / REMAP_HOLD_SPEED`
/// = 16 comp s past `s1`.
fn expr_grid_ahead(ctx: &EvalCtx, layer: &Layer, p: &Property, [a, b]: [f64; 2], [s0, s1]: [f64; 2]) -> Option<RemapGrid> {
    let first = s0.floor() as i64;
    let cap = first.saturating_add(EXPR_MAX_CHUNKS - 1);
    let mut last = ((s1 + EXPR_LOOK_BACK_S).min(b).floor() as i64).min(cap);
    let latest = ((s1 + audio_feat::HEARD_LOOK_BACK_S / audio_feat::REMAP_HOLD_SPEED).min(b).floor() as i64).min(cap).max(last);
    let volatile = reads_outside(p);
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for i in first..=last {
        merge(&mut pts, &expr_chunk(ctx, layer, p, [a, b], i, volatile));
    }
    loop {
        let open_start = pts.first().is_some_and(|q| q.0 > a + 1e-9);
        let open_end = pts.last().is_some_and(|q| q.0 < b - 1e-9);
        let g = RemapGrid::windowed(pts, open_start)?;
        if last >= latest || !open_end || !g.run_reaches_end(s1, audio_feat::HEARD_LOOK_BACK_S) {
            return Some(g);
        }
        last += 1;
        pts = g.into_points();
        merge(&mut pts, &expr_chunk(ctx, layer, p, [a, b], last, volatile));
    }
}

/// `q`'s points after `pts`' last one (neighbouring chunks share their boundary).
fn merge(pts: &mut Vec<(f64, f64)>, q: &[(f64, f64)]) {
    for q in q {
        if pts.last().is_none_or(|l| q.0 > l.0) {
            pts.push(*q);
        }
    }
}

/// May expression remap `p` read something outside the project (`react()`,
/// which without footage reads only what a render has analysed)? A cheap, conservative text
/// check: such chunks are trusted for `key_memo::MAX_AGE` only, like the file-backed slots; a
/// pure expression's stay for the revision. a data file is no such read:
/// `footage(…).sourceData` / `dataValue` read the item's text, which the project holds
/// (`Footage::data`), and a reload of the edited file is a new revision (`footage_reload`), so
/// aging those chunks only rebuilt them every 2 s (an export's Pin Field: ~60 chunks each time).
fn reads_outside(p: &Property) -> bool {
    p.expr.as_ref().is_some_and(|e| e.text.contains("react("))
}

/// Second `i` of [`expr_grid`]: the points of the grid in `[i, i + 1]` (the layer's
/// `a` and `b` among them, the multiples of [`REMAP_STEP_S`] strictly between them), remembered by
/// `key_memo::remap_chunk` for the live revision (for [`MAX_AGE`] only when
/// `volatile`: [`reads_outside`]).
///
/// [`MAX_AGE`]: crate::key_memo::MAX_AGE
fn expr_chunk(ctx: &EvalCtx, layer: &Layer, p: &Property, [a, b]: [f64; 2], i: i64, volatile: bool) -> Arc<[(f64, f64)]> {
    let env = u8::from(ctx.expr.is_some()) | (u8::from(ctx.footage.is_some()) << 1);
    crate::key_memo::remap_chunk(ctx.project, (ctx.comp_id, layer.id, env, i), volatile, || {
        let per_second = (1.0 / REMAP_STEP_S).round() as i64;
        let (lo, hi) = (i as f64, (i + 1) as f64);
        let mut times: Vec<f64> = Vec::with_capacity(per_second as usize + 3);
        if (lo..=hi).contains(&a) {
            times.push(a);
        }
        times.extend((0..=per_second).map(|k| (i * per_second + k) as f64 * REMAP_STEP_S).filter(|t| *t > a + 1e-9 && *t < b - 1e-9));
        if (lo..=hi).contains(&b) {
            times.push(b);
        }
        times.sort_by(f64::total_cmp);
        times.into_iter().map(|t| (t, ctx.at(Tick::from_seconds_f64(t)).value(layer, p).as_f64())).collect()
    })
}

/// [`remap_grid`]'s step (s) and the most points a keyframed remap's grid takes.
const REMAP_STEP_S: f64 = 0.01;
const REMAP_POINTS: usize = 1 << 15; // 4096 was a 146 ms step on a 10 min layer
/// An expression remap's grid reaches this far (comp s) before the span asked for,
/// so `AudioSource::heard_from` sees where the run of sound under the span began (the follower
/// looks back at most 2 s of source).
const EXPR_LOOK_BACK_S: f64 = 2.0;
/// Most chunks (seconds) one call builds: a longer span is cut from its start
/// (it was its end, which silenced the frame's own time).
const EXPR_MAX_CHUNKS: i64 = 64;

/// The source samples of footage layer `layer` for the audio feature cache
/// (`fetch(first, frames)` at [`audio_feat::RATE`], in source time) through `ctx.footage`. Without
/// footage (panel contexts) it answers `None`: lookups then read only chunks a render already
/// analysed, and decode nothing.
pub fn fetch<'a>(ctx: &EvalCtx<'a>, layer: &'a Layer) -> impl Fn(i64, usize) -> Option<Vec<f32>> + 'a {
    let footage = ctx.footage;
    let item = match &layer.source {
        LayerSource::Footage { item } => Some(*item),
        _ => None,
    };
    let f = item.and_then(|i| match &ctx.project.item(i)?.kind {
        ItemKind::Footage(f) => Some(f),
        _ => None,
    });
    let track = effectcraft_project::audio_tracks::layer_track(layer);
    move |first, frames| {
        let (src, item, f) = (footage?, item?, f?);
        // The middle of the first sample, so the source's floor lands on it.
        let t = Tick::from_seconds_f64((first as f64 + 0.5) / f64::from(audio_feat::RATE));
        src.audio_track(item, f, track, t, frames, audio_feat::RATE)
    }
}

/// The audio feature cache's identity of the file at `path` (`disk_cache`'s file stamp, copied).
/// public: Detect Beats (`audio.detectBeats`) keys its analysis the same way.
pub fn file_key(path: &str) -> u128 {
    let mut h = Hash128::default();
    h.write(b"ec.audio_feat.file");
    h.write(path.as_bytes());
    if let Ok(md) = std::fs::metadata(path) {
        h.write_u64(md.len());
        if let Ok(t) = md.modified()
            && let Ok(d) = t.duration_since(std::time::UNIX_EPOCH)
        {
            h.write_u64(d.as_nanos() as u64);
        }
    }
    h.finish()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use std::sync::Arc;

    use effectcraft_effects::EffectHost;
    use effectcraft_effects::audio_feat::{self, FeatCache, Layout};
    use effectcraft_project::build;
    use effectcraft_project::{Comp, Footage, FootageKind, ItemId, Project, Solid};
    use effectcraft_time::{FrameRate, Tick};

    use super::*;
    use crate::{FootageSource, FxHost, Image, RenderOpts, Renderer};

    /// Source sample `n` (at any rate) is `n / rate` seconds as a ramp, so a read shows where it began.
    struct Ramp;
    impl FootageSource for Ramp {
        fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
            None
        }
        fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
            let first = start.to_units_floor(i64::from(rate));
            Some((0..frames as i64).flat_map(|i| [(first + i) as f32, 0.0]).collect())
        }
    }

    fn footage(path: &str) -> Footage {
        Footage {
            path: path.into(),
            kind: FootageKind::Audio,
            frame_rate: FrameRate::new(25, 1),
            duration: Tick::from_seconds_f64(60.0),
            has_audio: true,
            loop_count: 1,
            pixel_aspect: 1.0,
            ..Default::default()
        }
    }

    /// A comp with an audio footage layer (start, stretch), a precomp layer and a solid.
    fn project(path: &str, start: f64, stretch: f64) -> (Project, ItemId, [u64; 3]) {
        let mut p = Project::default();
        let comp = Comp::new(64, 64, FrameRate::new(25, 1), Tick::from_seconds_f64(60.0));
        let fid = p.add_item("a", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(footage(path)));
        let mut a = build::layer(&mut p, &comp, "a", LayerSource::Footage { item: fid }, (64, 64), None);
        a.start_time = Tick::from_seconds_f64(start);
        a.stretch = stretch;
        let inner = p.add_item(
            "inner",
            effectcraft_color::Label::Red,
            None,
            ItemKind::Comp(Comp::new(64, 64, FrameRate::new(25, 1), Tick::from_seconds_f64(5.0)).into()),
        );
        let pre = build::layer(&mut p, &comp, "pre", LayerSource::Comp { item: inner }, (64, 64), None);
        let sid = p.add_item("S", effectcraft_color::Label::Red, None, ItemKind::Solid(Solid { color: [0.0; 3], width: 64, height: 64, pixel_aspect: 1.0 }));
        let s = build::layer(&mut p, &comp, "s", LayerSource::Solid { item: sid }, (64, 64), None);
        let ids = [a.id.0, pre.id.0, s.id.0];
        let mut comp = comp;
        comp.layers = vec![s, a, pre].into();
        let cid = p.add_item("C", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.into()));
        (p, cid, ids)
    }

    fn with_host<R>(p: &Project, cid: ItemId, on: u64, f: impl FnOnce(&FxHost) -> R) -> R {
        let r = Renderer::new(p, &Ramp, RenderOpts::default());
        let comp = p.comp(cid).unwrap();
        let ctx = EvalCtx::new(p, cid, comp, Tick::ZERO);
        let layer = comp.layer(LayerId(on)).unwrap();
        let host = FxHost { r: &r, ctx: &ctx, layer, origin: [0.0; 2], index: Default::default(), stash: Default::default(), original: None };
        f(&host)
    }

    fn temp_file(name: &str, bytes: &[u8]) -> String {
        let dir = std::env::temp_dir().join("effectcraft-audio-source-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn audio_source_of_a_footage_layer_carries_the_file_stamp() {
        let path = temp_file("stamp.wav", b"abc");
        let (p, cid, [a, pre, s]) = project(&path, 1.5, 100.0);
        let src = with_host(&p, cid, s, |h| h.audio_source(a)).expect("footage with sound");
        assert_eq!(src.key_file, file_key(&path));
        assert_eq!(src.track, 0);
        assert_eq!(src.to_source, (1.5, 1.0));
        // Heard between the layer's in and out points (comp time).
        let layer = p.comp(cid).unwrap().layer(LayerId(a)).unwrap();
        assert_eq!(src.plays, [layer.in_point.seconds(), layer.out_point.seconds()]);
        assert!(src.plays_at(layer.in_point.seconds()) && !src.plays_at(layer.out_point.seconds()));
        assert!(with_host(&p, cid, s, |h| h.audio_source(pre)).is_none(), "a precomp has no audio source");
        assert!(with_host(&p, cid, s, |h| h.audio_source(s)).is_none(), "a solid has no audio source");
        // An edited file (new size) gets a new key; the same file under another layer start the same key.
        std::fs::write(&path, b"abcdef").unwrap();
        let (p2, cid2, [a2, _, s2]) = project(&path, 7.0, 100.0);
        let moved = with_host(&p2, cid2, s2, |h| h.audio_source(a2)).unwrap();
        assert_ne!(moved.key_file, src.key_file);
        let (p3, cid3, [a3, _, s3]) = project(&path, 0.0, 100.0);
        assert_eq!(with_host(&p3, cid3, s3, |h| h.audio_source(a3)).unwrap().key_file, moved.key_file);
    }

    #[test]
    fn audio_source_maps_stretched_comp_time_to_source_time() {
        // 200 % stretch plays at half speed (`Layer::layer_time`): comp t → source t / 2; 50 % → 2t.
        for (stretch, want) in [(200.0, 0.5), (50.0, 2.0)] {
            let (p, cid, [a, _, s]) = project("stretch.wav", 1.0, stretch);
            let src = with_host(&p, cid, s, |h| h.audio_source(a)).unwrap();
            assert!((src.source_time(5.0) - 4.0 * want).abs() < 1e-12, "{stretch}: {}", src.source_time(5.0));
            let layer = p.comp(cid).unwrap().layer(LayerId(a)).unwrap();
            let lt = layer.layer_time(Tick::from_seconds_f64(5.0)).seconds();
            assert!((src.source_time(5.0) - lt).abs() < 1e-9, "agrees with layer_time");
        }
    }

    #[test]
    fn audio_source_fetch_reads_the_requested_source_samples() {
        // Through the host's comp-time audio, whatever the start and stretch.
        for (start, stretch) in [(0.0, 100.0), (2.3, 100.0), (1.0, 200.0), (0.37, 50.0), (0.1, 33.0)] {
            let (p, cid, [a, _, s]) = project("fetch.wav", start, stretch);
            with_host(&p, cid, s, |h| {
                let (_, fetch) = audio_feat::fetch_from_host(h, a).unwrap();
                for first in [0i64, 1, 47_999, 480_000, 5_000_123] {
                    let got = fetch(first, 4).unwrap();
                    assert_eq!(got[0], first as f32, "start {start} stretch {stretch} sample {first}");
                    assert_eq!(got[6], (first + 3) as f32);
                }
            });
        }
    }

    #[test]
    fn audio_source_two_layers_of_one_file_share_the_analysis() {
        let (p, cid, [a, _, s]) = project("shared.wav", 0.0, 100.0);
        let (p2, cid2, [a2, _, s2]) = project("shared.wav", 3.0, 100.0);
        let cache = FeatCache::new(64 << 20);
        let layout = Layout::default();
        let v1 = with_host(&p, cid, s, |h| {
            let (src, fetch) = audio_feat::fetch_from_host(h, a).unwrap();
            cache.at(&src.key(layout), src.source_time(5.0), &fetch).unwrap()
        });
        let v2 = with_host(&p2, cid2, s2, |h| {
            let (src, fetch) = audio_feat::fetch_from_host(h, a2).unwrap();
            cache.at(&src.key(layout), src.source_time(8.0), &fetch).unwrap()
        });
        assert_eq!(cache.analyses(), 1, "one file, one analysis");
        assert_eq!(v1, v2, "the same source time reads the same values");
    }

    // ------------------------------------------------------------ expression Time Remap

    use std::sync::atomic::{AtomicU64, Ordering};

    use effectcraft_keyframe::Value;
    use effectcraft_project::build::Ids;
    use effectcraft_project::{Expression, Node};

    use crate::ExprHost;

    /// An expression engine whose Time Remap is `loopOut("cycle")` of a 0 .. 10 s ramp: the layer
    /// time (the comp time here) modulo 10. It counts its evaluations.
    #[derive(Default)]
    struct Cycle(AtomicU64);
    impl ExprHost for Cycle {
        fn eval(&self, ctx: &EvalCtx, _: &Layer, _: &Property, _: &Value) -> Result<Value, String> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(Value::Scalar(ctx.time.seconds().rem_euclid(10.0)))
        }
    }
    impl Cycle {
        fn evals(&self) -> u64 {
            self.0.load(Ordering::Relaxed)
        }
    }

    /// `project`'s layer "a" of `out` seconds with an expression Time Remap.
    fn expr_project(out: f64) -> (Project, ItemId, u64) {
        let (mut p, cid, [a, _, _]) = project("expr-remap.wav", 0.0, 100.0);
        let mut next = p.next_id;
        let mut tr = Ids(&mut next).prop("timeRemap", "Time Remap", Value::Scalar(0.0));
        p.next_id = next;
        tr.expr = Some(Expression { text: "loopOut(\"cycle\")".into(), enabled: true });
        if let Some(l) = p.comp_mut(cid).and_then(|c| c.layers.iter_mut().find(|l| l.id.0 == a)) {
            l.out_point = Tick::from_seconds_f64(out);
            l.props.children.push(Node::Prop(tr));
        }
        (p, cid, a)
    }

    fn ctx_of<'a>(p: &'a Project, cid: ItemId, host: &'a Cycle, t: f64) -> EvalCtx<'a> {
        let mut ctx = EvalCtx::new(p, cid, p.comp(cid).unwrap(), Tick::from_seconds_f64(t));
        ctx.expr = Some(host);
        ctx
    }

    #[test]
    fn an_expression_remap_on_a_long_layer_reads_the_jump_within_a_step() {
        // 3 min layer: the grid had 256 points (a 0.7 s step), so the cycle's
        // jump at 20 s read silence or the wrong sound for up to a step.
        let _turn = crate::key_memo::TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        crate::key_memo::clear();
        let (p, cid, a) = expr_project(180.0);
        let host = Cycle::default();
        let src = audio_source(&ctx_of(&p, cid, &host, 20.005), a).expect("footage with sound");
        assert!(src.plays_at(20.005), "the segment after the jump sounds");
        assert!((src.source_time(20.005) - 0.005).abs() < 0.01, "{}", src.source_time(20.005));
        assert!(!src.plays_at(19.995), "the segment of the jump itself is silent");
        assert!((src.source_time(19.9) - 9.9).abs() < 0.011, "{}", src.source_time(19.9));
        // After the jump the run began at its target (what `heard_from` tells the followers).
        assert!(src.heard_from(20.1).abs() < 0.011, "{}", src.heard_from(20.1));
        // Another jump, far from the first one, through the effect host's span method.
        let fx = FxHostFor(&p, cid, &host, 150.0);
        let src = effectcraft_effects::EffectHost::audio_source_over(&fx, a, [149.0, 151.0]).expect("source");
        assert!(src.plays_at(150.005) && (src.source_time(150.005) - 0.005).abs() < 0.01);
    }

    /// The effect host's `audio_source_over` at comp time `.3`.
    struct FxHostFor<'a>(&'a Project, ItemId, &'a Cycle, f64);
    impl effectcraft_effects::EffectHost for FxHostFor<'_> {
        fn layer(&self, _: u64, _: bool) -> Option<effectcraft_effects::LayerPixels> {
            None
        }
        fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
            None
        }
        fn audio_source_over(&self, id: u64, span: [f64; 2]) -> Option<AudioSource> {
            audio_source_over(&ctx_of(self.0, self.1, self.2, self.3), id, span)
        }
    }

    #[test]
    fn an_expression_remap_is_evaluated_once_per_chunk_and_revision() {
        // Every audio_source call (each Jolt / Pin Field frame, each React
        // read) ran 257 expression evaluations; now a second of the grid is built once per
        // revision, and an edit builds it again.
        let _turn = crate::key_memo::TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        let (p, cid, a) = expr_project(180.0);
        let live = Arc::new(p);
        crate::key_memo::advance(&live);
        let host = Cycle::default();
        for k in 0..100 {
            let t = 20.0 + f64::from(k) * 0.005;
            assert!(audio_source_over(&ctx_of(&live, cid, &host, t), a, [t, t]).is_some());
        }
        // Span 20.0 .. 20.5 and 2 s before: chunks 18, 19, 20 of 101 points each, once.
        assert!(host.evals() <= 3 * 101, "{} evaluations for 100 calls", host.evals());
        assert!(host.evals() >= 3 * 100, "the chunks were built: {}", host.evals());
        let built = host.evals();
        // Playing on into the next second builds that chunk only.
        assert!(audio_source_over(&ctx_of(&live, cid, &host, 21.2), a, [21.2, 21.2]).is_some());
        assert!(host.evals() - built <= 2 * 101, "{} for the next second", host.evals() - built);
        // An edit (a new revision of the project) builds again.
        let edited = Arc::new(Project::clone(&live));
        crate::key_memo::advance(&edited);
        let before = host.evals();
        assert!(audio_source_over(&ctx_of(&edited, cid, &host, 20.0), a, [20.0, 20.0]).is_some());
        assert!(host.evals() - before >= 3 * 100, "an edit builds the chunks again: {}", host.evals() - before);
        // A project that isn't the live one computes every time, and remembers nothing.
        let other = Project::clone(&live);
        let before = host.evals();
        for _ in 0..2 {
            assert!(audio_source_over(&ctx_of(&other, cid, &host, 20.0), a, [20.0, 20.0]).is_some());
        }
        assert!(host.evals() - before >= 2 * 3 * 100, "no memo for a project that isn't live: {}", host.evals() - before);
        crate::key_memo::clear();
    }

    #[test]
    fn an_export_of_a_revision_the_session_left_builds_each_chunk_once() {
        // An export renders the revision it started from, and the session
        // moves on under it (the Render Queue's status updates are edits): its frames weren't the
        // live project's any more, so each one rebuilt every chunk it read (a Pin Field travelling
        // 60 s: 6464 expression runs a frame, where an earlier version ran 257).
        let _turn = crate::key_memo::TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        crate::key_memo::clear();
        let (p, cid, a) = expr_project(180.0);
        let live = Arc::new(p);
        crate::key_memo::advance(&live);
        let export = Arc::clone(&live);
        let host = Cycle::default();
        // A frame (a Jolt-like window of 1 s) while the export's revision is live.
        let frame = |k: u32| {
            let t = 40.0 + f64::from(k) * 0.04;
            assert!(audio_source_over(&ctx_of(&export, cid, &host, t), a, [t - 1.0, t]).is_some());
        };
        frame(0);
        let built = host.evals();
        assert!(built >= 4 * 100, "chunks 37 ..= 40: {built}");
        // The session moves on; the export keeps rendering its revision.
        let edited = Arc::new(Project::clone(&live));
        crate::key_memo::advance(&edited);
        drop(live);
        for k in 0..10 {
            frame(k);
        }
        assert_eq!(host.evals(), built, "10 frames of the left revision build no chunk again");
        // Further on, each new chunk once.
        for k in 0..10 {
            let t = 41.5 + f64::from(k) * 0.04;
            assert!(audio_source_over(&ctx_of(&export, cid, &host, t), a, [t - 1.0, t]).is_some());
        }
        assert!(host.evals() - built <= 101, "one new chunk (41) for 10 frames: {}", host.evals() - built);
        // The export ends: its revision's chunks go at the next edit.
        assert_eq!(crate::key_memo::kept_count(), 1);
        drop(export);
        let again = Arc::new(Project::clone(&edited));
        crate::key_memo::advance(&again);
        assert_eq!(crate::key_memo::kept_count(), 0, "a revision nobody holds keeps nothing");
        crate::key_memo::clear();
    }

    #[test]
    fn the_chunk_memo_is_bounded_and_a_long_span_is_cut() {
        // The memo starts afresh at 2048 chunks; one call reads at most 64 seconds.
        let _turn = crate::key_memo::TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        let (p, cid, a) = expr_project(180.0);
        let live = Arc::new(p);
        crate::key_memo::advance(&live);
        for i in 0..3000 {
            crate::key_memo::remap_chunk(&live, (cid, LayerId(a), 0, i), false, || Arc::from(vec![(i as f64, 0.0)]));
            assert!(crate::key_memo::chunk_count() <= 2048);
        }
        let host = Cycle::default();
        // Cut from the start: the span's end is where the frame is (a Pin
        // Field travelling 100 s showed its newest rows silent and its oldest ones heard).
        let src = audio_source_over(&ctx_of(&live, cid, &host, 179.0), a, [0.0, 179.0]).expect("source");
        assert!(src.plays_at(178.5) && src.plays_at(120.5), "a 179 s span is read for its last 64 s");
        assert!(!src.plays_at(30.5), "and not before them");
        assert!(host.evals() <= 64 * 101, "{}", host.evals());
        // A span that isn't one keeps the remap (read around the context's
        // time) instead of dropping it, which played the layer as if it had no Time Remap.
        let src = audio_source_over(&ctx_of(&live, cid, &host, 25.0), a, [f64::NAN, f64::NAN]).expect("source");
        assert!(src.remap.is_some() && (src.source_time(25.0) - 5.0).abs() < 0.011, "{}", src.source_time(25.0));
        crate::key_memo::clear();
    }

    // ------------------------------------------------------------ slow remaps, override copies

    /// Time Remap `t` until comp 10 s, then a jump to source 50 s played at 1/6 speed.
    struct Slow;
    impl ExprHost for Slow {
        fn eval(&self, ctx: &EvalCtx, _: &Layer, _: &Property, _: &Value) -> Result<Value, String> {
            let t = ctx.time.seconds();
            Ok(Value::Scalar(if t < 10.0 { t } else { 50.0 + (t - 10.0) / 6.0 }))
        }
    }

    #[test]
    fn a_slow_expression_remap_sees_a_jump_further_back_than_two_comp_seconds() {
        // At 1/6 speed 5 comp s are 0.83 s of source, inside the followers'
        // 2 s look-back, but the grid reached only 2 comp s back: the run "began before the grid"
        // (no bound) and the level carried the sound before the jump.
        let _turn = crate::key_memo::TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        let (p, cid, a) = expr_project(60.0);
        let mut ctx = EvalCtx::new(&p, cid, p.comp(cid).unwrap(), Tick::from_seconds_f64(15.0));
        ctx.expr = Some(&Slow);
        let src = audio_source_over(&ctx, a, [15.0, 15.0]).expect("source");
        assert!(src.plays_at(15.0) && (src.source_time(15.0) - (50.0 + 5.0 / 6.0)).abs() < 1e-9);
        assert_eq!(src.heard_from(15.0), 50.0, "the run began at the jump's target");
        // A run longer than the look-back is still no bound (and isn't searched further back).
        let src = audio_source_over(&ctx, a, [24.0, 24.0]).expect("source");
        assert_eq!(src.heard_from(24.0), f64::NEG_INFINITY, "the jump is 14 comp s = 2.3 s of source back");
    }

    /// Puts Effect ▸ Audio ▸ Backwards on layer `id`.
    fn backwards(p: &mut Project, cid: ItemId, id: u64) {
        let spec = effectcraft_effects::find("ec.audio.backwards").expect("Backwards");
        let mut next = p.next_id;
        let g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 64.0]);
        p.next_id = next;
        let l = p.comp_mut(cid).and_then(|c| c.layers.iter_mut().find(|l| l.id.0 == id)).expect("layer");
        l.props.sub_mut("effects").expect("effects").children.push(g.into());
    }

    /// Source 50 s at 1/6 speed until comp 20 s, then a jump back to the
    /// comp time (heard backwards: the slow run is heard last, from its end down).
    struct SlowThenJump;
    impl ExprHost for SlowThenJump {
        fn eval(&self, ctx: &EvalCtx, _: &Layer, _: &Property, _: &Value) -> Result<Value, String> {
            let t = ctx.time.seconds();
            Ok(Value::Scalar(if t < 20.0 { 50.0 + t / 6.0 } else { t }))
        }
    }

    #[test]
    fn backwards_over_a_slow_expression_remap_sees_the_runs_end_further_on_than_two_comp_seconds() {
        // Backwards mirrors the grid (heard comp c is forward 60 − c), and a
        // run is heard from its end: the grid reached only 2 comp s on, so a slow run's end 5
        // comp s on (0.83 s of source, inside the followers' 2 s look) read "no bound".
        let _turn = crate::key_memo::TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        let (mut p, cid, a) = expr_project(60.0);
        backwards(&mut p, cid, a);
        let mut ctx = EvalCtx::new(&p, cid, p.comp(cid).unwrap(), Tick::from_seconds_f64(45.0));
        ctx.expr = Some(&SlowThenJump);
        let src = audio_source_over(&ctx, a, [45.0, 45.0]).expect("source");
        assert!(src.mirror.is_some() && src.backwards() && src.plays_at(45.0));
        assert!((src.source_time(45.0) - 52.5).abs() < 1e-3, "{}", src.source_time(45.0));
        assert!((src.heard_from(45.0) - (50.0 + 19.99 / 6.0)).abs() < 1e-6, "heard from the slow run's end: {}", src.heard_from(45.0));
        // A run longer than the look is still no bound (15 comp s on = 2.5 s of source).
        let src = audio_source_over(&ctx, a, [55.0, 55.0]).expect("source");
        assert_eq!(src.heard_from(55.0), f64::NEG_INFINITY);
    }

    #[test]
    fn backwards_over_an_expression_remap_cuts_a_long_span_from_its_start() {
        // Mirrored, the span's end (the frame) is the grid's start: the cap
        // kept the far end of the grid, so the frame's own time read silence.
        let _turn = crate::key_memo::TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        crate::key_memo::clear();
        let (mut p, cid, a) = expr_project(180.0);
        backwards(&mut p, cid, a);
        let host = Cycle::default();
        let src = audio_source_over(&ctx_of(&p, cid, &host, 179.0), a, [0.0, 179.0]).expect("source");
        assert!(src.plays_at(178.5) && src.plays_at(120.5), "a 179 s span is read for its last 64 s");
        assert!(!src.plays_at(30.5), "and not before them");
        assert!(host.evals() <= 66 * 101, "{}", host.evals());
        crate::key_memo::clear();
    }

    /// `project`'s comp nested in an outer comp through a precomp layer whose Essential Properties
    /// override the solid's opacity, with a Pin Field (travelling `travel` s) on the solid reading the
    /// audio layer, whose Time Remap is an expression: (project, outer comp).
    fn override_scene(travel: f64) -> (Project, ItemId) {
        use effectcraft_project::GroupKind;
        use effectcraft_project::essential::{self, EgControl, EgKind, EssentialGraphics};
        let (mut p, inner, a) = expr_project(60.0);
        let s = p.comp(inner).unwrap().layers[0].id;
        let pf = effectcraft_effects::pinfield::ID;
        let spec = effectcraft_effects::find(pf).unwrap();
        let mut next = p.next_id;
        let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 64.0]);
        p.next_id = next;
        for (k, v) in [
            ("mapTo", Value::Enum(effectcraft_effects::pinfield::MAP_AUDIO_LUMA)),
            ("audioLayer", Value::Layer(Some(a))),
            ("columns", Value::Scalar(4.0)),
            ("rows", Value::Scalar(8.0)),
            ("travel", Value::Bool(true)),
            ("travelSeconds", Value::Scalar(travel)),
        ] {
            g.prop_mut(k).unwrap().value = v;
        }
        let c = p.comp_mut(inner).unwrap();
        let sl = c.layer_mut(s).unwrap();
        sl.props.sub_mut("effects").unwrap().children.push(g.into());
        let op = sl.props.prop("transform/opacity").unwrap().uid;
        c.essential = Some(EssentialGraphics {
            name: "T".into(),
            controls: vec![EgControl { id: 1, name: "Opacity".into(), kind: EgKind::Property { layer: s, prop: op, links: vec![] }, as_type: None }],
        });
        let outer = Comp::new(64, 64, FrameRate::new(25, 1), Tick::from_seconds_f64(60.0));
        let inst = build::layer(&mut p, &outer, "inst", LayerSource::Comp { item: inner }, (64, 64), None);
        let oid = p.add_item("O", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(Comp { layers: vec![inst].into(), ..outer }.into()));
        let before = p.clone();
        essential::sync_project(&before, &mut p);
        let l = &mut p.comp_mut(oid).unwrap().layers[0];
        let eg = l.props.sub_mut(essential::GROUP).expect("the instance's Essential Properties");
        let mut child = None;
        eg.walk_mut(&mut |pr| {
            pr.value = Value::Scalar(50.0);
            child = Some(pr.uid);
        });
        eg.kind = GroupKind::Essential { overridden: child.into_iter().collect() };
        (p, oid)
    }

    #[test]
    fn an_override_copy_builds_each_remap_chunk_once_per_revision() {
        // An Essential Properties instance renders a fresh copy of the project
        // per frame, which was never the live one: its expression remap chunks were built on every
        // call (each frame of a Pin Field travelling 4 s: its 7 chunks again).
        let _turn = crate::key_memo::TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        crate::key_memo::clear();
        let (p, oid) = override_scene(4.0);
        let live = Arc::new(p);
        crate::key_memo::advance(&live);
        let host = Cycle::default();
        let frame = |t: f64| {
            let mut r = Renderer::new(&live, &Ramp, RenderOpts::default());
            r.expr = Some(&host);
            r.comp_frame(oid, Tick::from_seconds_f64(t))
        };
        let _ = frame(20.0);
        let first = host.evals();
        assert!(first >= 5 * 100, "the frame reads its chunks: {first}");
        let _ = frame(20.0);
        let _ = frame(20.04);
        assert_eq!(host.evals(), first, "two more frames of one revision build no chunk again");
        crate::key_memo::clear();
    }

    /// Time Remap `t + cell` where `cell` stands for what the expression reads (analysed sound
    /// through `react()`, a data file's cell): it counts its evaluations.
    #[derive(Default)]
    struct Data {
        cell: AtomicU64,
        evals: AtomicU64,
    }
    impl ExprHost for Data {
        fn eval(&self, ctx: &EvalCtx, _: &Layer, _: &Property, _: &Value) -> Result<Value, String> {
            self.evals.fetch_add(1, Ordering::Relaxed);
            Ok(Value::Scalar(ctx.time.seconds() + self.cell.load(Ordering::Relaxed) as f64))
        }
    }

    #[test]
    fn a_remap_that_reads_analysed_sound_follows_it_within_max_age_and_a_data_file_is_built_once() {
        // Chunks were kept for the whole revision, as if every expression
        // were a pure function of the project: one reading `react()` (without footage: only what
        // a render analysed) stayed as it first read. a data file's cells
        // are project state (`Footage::data`; a reload is a new revision), so a CSV-driven remap
        // is built once per revision like a pure one: aged, it was rebuilt every 2 s.
        let _turn = crate::key_memo::TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        crate::key_memo::clear();
        let (mut p, cid, a) = expr_project(60.0);
        let set_text = |p: &mut Project, text: &str| {
            let l = p.comp_mut(cid).unwrap().layer_mut(LayerId(a)).unwrap();
            l.props.prop_mut("timeRemap").unwrap().expr = Some(Expression { text: text.into(), enabled: true });
        };
        set_text(&mut p, "time + react(\"a\", \"level\")");
        let live = Arc::new(p);
        crate::key_memo::advance(&live);
        let host = Data::default();
        let read = |t: f64| {
            let mut ctx = EvalCtx::new(&live, cid, live.comp(cid).unwrap(), Tick::from_seconds_f64(t));
            ctx.expr = Some(&host);
            audio_source_over(&ctx, a, [t, t]).unwrap().source_time(t)
        };
        assert!((read(20.0) - 20.0).abs() < 1e-9);
        host.cell.store(5, Ordering::Relaxed);
        assert!((read(20.0) - 20.0).abs() < 1e-9, "trusted within MAX_AGE");
        crate::key_memo::age_chunks(crate::key_memo::MAX_AGE);
        assert!((read(20.0) - 25.0).abs() < 1e-9, "what was analysed since is read after MAX_AGE: {}", read(20.0));
        // A pure expression's chunks (a data file's cell is one) stay for the revision, however old.
        let mut q = Project::clone(&live);
        set_text(&mut q, "time + footage(\"cells.csv\").dataValue([0, 0])");
        let live = Arc::new(q);
        crate::key_memo::advance(&live);
        let host = Data::default();
        let read = |t: f64| {
            let mut ctx = EvalCtx::new(&live, cid, live.comp(cid).unwrap(), Tick::from_seconds_f64(t));
            ctx.expr = Some(&host);
            audio_source_over(&ctx, a, [t, t]).unwrap().source_time(t)
        };
        let _ = read(20.0);
        let built = host.evals.load(Ordering::Relaxed);
        crate::key_memo::age_chunks(crate::key_memo::MAX_AGE * 10);
        let _ = read(20.0);
        assert_eq!(host.evals.load(Ordering::Relaxed), built, "a pure remap's chunks are evaluated once");
        crate::key_memo::clear();
    }

    #[test]
    #[ignore = "bench: prints the expression evaluations per frame of an override copy's Pin Field travelling 60 s"]
    fn override_copy_evaluations_per_frame() {
        let _turn = crate::key_memo::TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        crate::key_memo::clear();
        let (p, oid) = override_scene(60.0);
        let live = Arc::new(p);
        crate::key_memo::advance(&live);
        let host = Cycle::default();
        let mut per_frame = Vec::new();
        for k in 0..4 {
            let before = host.evals();
            let mut r = Renderer::new(&live, &Ramp, RenderOpts::default());
            r.expr = Some(&host);
            let start = std::time::Instant::now();
            let _ = r.comp_frame(oid, Tick::from_seconds_f64(59.0 + f64::from(k) * 0.04));
            per_frame.push((host.evals() - before, start.elapsed().as_secs_f64() * 1000.0));
        }
        crate::key_memo::clear();
        println!("override copy, Pin Field travelling 60 s: (evaluations, ms) per frame {per_frame:?}");
    }
}
