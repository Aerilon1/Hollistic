//! What the renderer's effect host (`FxHost`) does for the AI effects.
//! AI Upscale, and later the depth effects, report a
//! step that couldn't run through [`effectcraft_effects::EffectHost::ai_step_failed`].
//!
//! AI Upscale's Scale ▸ Auto:
//! [`drawn_scale`] (how large a layer is drawn at most over its span, the effect host's
//! `output_scale`) and [`fold_auto_scale`] (the layer cache key follows what Auto makes of it).
//!
//! The depth library's source frames:
//! [`source_frame`] (which source frame a layer shows, by a stable identity), [`source_pixels`]
//! (that frame at full resolution) and [`final_render`].

use std::cell::Cell;
use std::collections::VecDeque;
use std::hash::Hasher;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use effectcraft_effects::source_frame::{self, KeyHasher, SourceFrame};
use effectcraft_geom::{Mat3, Vec2, vec2};
use effectcraft_project::{Comp, FieldOrder, Footage, FootageKind, FrameBlend, GroupKind, ItemId, ItemKind, Layer, LayerSource, Node, PropGroup, Property};
use effectcraft_time::{FrameRate, Tick};

use crate::{EvalCtx, Image, Renderer};

/// An AI effect's step couldn't run (`why` names it). In a final render without a frame job (an
/// export, the CLI, a headless render) that stops the render: it counts as a
/// failed AI step ([`crate::ai::note_step_failure`]), which the Render Queue's `AiFailWatch`
/// sees, quoting `why`. A draft (scrubbing) or a viewer frame (it has a ticket) just shows the
/// layer as it is. Returns whether the failure was counted.
pub(crate) fn step_failed(draft: bool, why: &str) -> bool {
    // An export's ticket counts like no ticket.
    if draft || !crate::ai::exporting() {
        return false;
    }
    crate::ai::note_step_failure(1, why);
    true
}

/// At most this many transforms sampled over a layer's span (an even stride over its frames).
const MAX_SAMPLES: i64 = 600;

/// Remembered [`drawn_scale`] answers: one render job asks once per layer.
const MEMO_SIZE: usize = 64;

static MEMO: Mutex<VecDeque<(u64, f64)>> = Mutex::new(VecDeque::new());

thread_local! {
    /// [`drawn_scale`] answers computed (not remembered) on this thread, for the tests.
    static COMPUTED: Cell<u64> = const { Cell::new(0) };
}

/// Output pixels per layer pixel where `layer` is drawn largest over its in → out span: the
/// largest singular value of the linear part of `opts.scale × outer × layer → comp` (a 3D
/// layer's: the Jacobian of its projection at the layer's centre), the maximum over the comp
/// frames of the span (at most [`MAX_SAMPLES`], an even stride). The same answer on every frame,
/// so AI Upscale's Auto doesn't flip between 2× and 4× in the middle of a zoom. Remembered
/// process-wide by the transforms it depends on (not when one has an expression: those may read
/// anything). A non-collapsed precomp's own scale in its parent isn't seen (its nested render
/// doesn't know it); a collapsed one's is, over its own span (it was `outer` at
/// the current frame).
pub(crate) fn drawn_scale(r: &Renderer, ctx: &EvalCtx, layer: &Layer) -> f64 {
    let key = memo_key(r, ctx, layer);
    if let Some(k) = key
        && let Some(v) = memo_get(k)
    {
        return v;
    }
    COMPUTED.with(|c| c.set(c.get() + 1));
    let v = sample_max(r, ctx, layer);
    if let Some(k) = key {
        memo_put(k, v);
    }
    v
}

#[cfg(test)]
pub(crate) fn computed_here() -> u64 {
    COMPUTED.with(Cell::get)
}

fn memo_get(key: u64) -> Option<f64> {
    let mut m = MEMO.lock().unwrap_or_else(PoisonError::into_inner);
    let i = m.iter().position(|(k, _)| *k == key)?;
    let e = m.remove(i)?;
    m.push_back(e);
    Some(e.1)
}

fn memo_put(key: u64, v: f64) {
    let mut m = MEMO.lock().unwrap_or_else(PoisonError::into_inner);
    m.retain(|(k, _)| *k != key);
    m.push_back((key, v));
    while m.len() > MEMO_SIZE {
        m.pop_front();
    }
}

/// FNV-1a 64 fed by `Debug` output (exact float formatting) and raw values, as the layer cache's.
struct Fnv(u64);

impl Hasher for Fnv {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

impl Fnv {
    fn debug(&mut self, v: &impl std::fmt::Debug) {
        self.write(format!("{v:?}").as_bytes());
        self.write_u8(0xff);
    }

    fn f64(&mut self, v: f64) {
        self.write_u64(v.to_bits());
    }

    /// A layer's transform and timing, and its parents' (up to 64 levels). False: an expression
    /// somewhere (not remembered).
    fn chain(&mut self, ctx: &EvalCtx, layer: &Layer) -> bool {
        let mut cur = Some(layer);
        let mut guard = 0;
        while let Some(l) = cur {
            guard += 1;
            if guard > 64 {
                break;
            }
            self.debug(&l.id);
            self.write_i64(l.start_time.0);
            self.f64(l.stretch);
            self.write_u8(u8::from(l.is_3d()));
            self.debug(&l.auto_orient);
            match l.transform() {
                Some(tr) if has_expression(tr) => return false,
                Some(tr) => self.debug(tr),
                None => self.write_u8(0),
            }
            cur = l.parent.and_then(|p| ctx.comp.layer(p));
        }
        true
    }
}

fn has_expression(g: &PropGroup) -> bool {
    g.children.iter().any(|c| match c {
        Node::Prop(p) => p.has_expression(),
        Node::Group(sub) => has_expression(sub),
    })
}

/// What [`drawn_scale`] depends on, or `None` when that can't be known (expressions).
fn memo_key(r: &Renderer, ctx: &EvalCtx, layer: &Layer) -> Option<u64> {
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    h.write_u64(0x0410);
    h.debug(&ctx.comp_id);
    h.write_u32(ctx.comp.width);
    h.write_u32(ctx.comp.height);
    h.f64(ctx.comp.frame_rate.as_f64());
    h.write_i64(ctx.comp.duration.0);
    h.f64(ctx.comp.pixel_aspect);
    h.f64(r.opts.scale);
    // The collapsed precomps' chain over its span (sampled), not their matrix at
    // this frame: a zooming precomp keeps one entry.
    match links(r) {
        Some(ls) => {
            for l in &ls {
                h.debug(&l.comp_id);
                h.f64(l.comp.frame_rate.as_f64());
                h.write_i64(l.comp.duration.0);
                h.write_i64(l.layer.in_point.0);
                h.write_i64(l.layer.out_point.0);
                if has_expression(&l.layer.props) {
                    return None;
                }
                // Its transform, time remapping and timing, and its parents'.
                h.debug(&l.layer.props);
                if !h.chain(&EvalCtx { comp_id: l.comp_id, comp: l.comp, ..*ctx }, l.layer) {
                    return None;
                }
            }
        }
        None => h.debug(&r.drawn_through().and_then(|d| d.outer)),
    }
    h.write_i64(layer.in_point.0);
    h.write_i64(layer.out_point.0);
    h.f64(ctx.par_ratio(layer));
    if !h.chain(ctx, layer) {
        return None;
    }
    if layer.is_3d() {
        // The camera: a view's override, else the comp's camera layers (and their parents).
        h.debug(&r.opts.view);
        for cam in ctx.comp.layers.iter().filter(|l| l.is_camera()) {
            if has_expression(&cam.props) {
                return None;
            }
            h.debug(&cam.props);
            h.write_i64(cam.in_point.0);
            h.write_i64(cam.out_point.0);
            if !h.chain(ctx, cam) {
                return None;
            }
        }
    }
    Some(h.finish())
}

/// The collapsed precomp layers `r`'s layers are drawn through, outermost first
/// (kept through [`Renderer::nested`]); `None` without any, or past their nesting limit (the
/// current frame's matrix then stands for them).
fn links<'a>(r: &Renderer<'a>) -> Option<Vec<crate::Through<'a>>> {
    let d = r.drawn_through()?;
    let ls: Vec<crate::Through<'a>> = d.through.iter().map_while(|t| *t).collect();
    (!d.lost && !ls.is_empty()).then_some(ls)
}

/// Comp frames k × `fd` in `start..end` (non-negative ticks), at most [`MAX_SAMPLES`] of them (an
/// even stride).
fn sample_ticks(fd: i64, start: i64, end: i64) -> Vec<Tick> {
    if fd <= 0 || end <= start {
        return vec![];
    }
    // Comp frames k with start ≤ k × fd < end (all non-negative here).
    let ceil = |a: i64, b: i64| (a.unsigned_abs().div_ceil(b.unsigned_abs())) as i64;
    let (k0, k1) = (ceil(start, fd), ceil(end, fd));
    let n = k1.saturating_sub(k0).max(1);
    let stride = usize::try_from(ceil(n, MAX_SAMPLES)).unwrap_or(1).max(1);
    (k0..k1).step_by(stride).map(|k| Tick(k.saturating_mul(fd))).collect()
}

/// The largest output pixels per layer pixel at the sampled frames of the layer's span.
/// Drawn through collapsed precomps, at the sampled frames of the outermost one's
/// span in its comp, mapped down through each (its transform at that time, the nested time it
/// shows), where the layer is on: a precomp that zooms gives one answer for all its frames.
fn sample_max(r: &Renderer, ctx: &EvalCtx, layer: &Layer) -> f64 {
    let (size, origin) = ctx.effect_bounds(layer);
    let centre = vec2(origin[0] + size[0] / 2.0, origin[1] + size[1] / 2.0);
    let outer_now = r.drawn_through().and_then(|d| d.outer);
    let at = |t: Tick, outer: Option<Mat3>| {
        let c = ctx.at(t);
        let (l2c, _) = c.layer_to_comp(layer);
        largest_scale(&outer.map_or(l2c, |o| o * l2c), centre)
    };
    let mut best: Option<f64> = None;
    let mut keep = |v: f64| best = Some(best.map_or(v, |b: f64| b.max(v)));
    match links(r) {
        Some(ls) => {
            let Some(top) = ls.first() else { return r.opts.scale };
            let (start, end) = (top.layer.in_point.0.max(0), top.layer.out_point.0.min(top.comp.duration.0));
            for t0 in sample_ticks(top.comp.frame_duration().0, start, end) {
                let mut outer: Option<Mat3> = None;
                let mut t = t0;
                let mut on = true;
                for l in &ls {
                    let c = EvalCtx { comp_id: l.comp_id, comp: l.comp, time: t, ..*ctx };
                    on &= l.layer.in_point <= t && t < l.layer.out_point;
                    let (m, _) = c.layer_to_comp(l.layer);
                    outer = Some(outer.map_or(m, |o| o * m));
                    t = c.nested_time(l.layer);
                }
                if on && layer.in_point <= t && t < layer.out_point {
                    keep(at(t, outer));
                }
            }
        }
        None => {
            let (start, end) = (layer.in_point.0.max(0), layer.out_point.0.min(ctx.comp.duration.0));
            for t in sample_ticks(ctx.comp.frame_duration().0, start, end) {
                keep(at(t, outer_now));
            }
        }
    }
    let v = best.unwrap_or_else(|| at(ctx.time, outer_now));
    let s = r.opts.scale * v;
    if s.is_finite() && s > 0.0 { s } else { r.opts.scale }
}

/// The largest singular value of the Jacobian of `m` at layer point `p` (0 where it isn't
/// defined: behind the camera, degenerate).
fn largest_scale(m: &Mat3, p: Vec2) -> f64 {
    let m = &m.0;
    let a = m[0][0] * p.x + m[0][1] * p.y + m[0][2];
    let b = m[1][0] * p.x + m[1][1] * p.y + m[1][2];
    let w = m[2][0] * p.x + m[2][1] * p.y + m[2][2];
    if !w.is_finite() || w.abs() < 1e-12 {
        return 0.0;
    }
    let w2 = w * w;
    let j = [(m[0][0] * w - a * m[2][0]) / w2, (m[0][1] * w - a * m[2][1]) / w2, (m[1][0] * w - b * m[2][0]) / w2, (m[1][1] * w - b * m[2][1]) / w2];
    let sum = j.iter().map(|v| v * v).sum::<f64>();
    let det = j[0] * j[3] - j[1] * j[2];
    let s = ((sum + (sum * sum - 4.0 * det * det).max(0.0).sqrt()) / 2.0).sqrt();
    if s.is_finite() { s } else { 0.0 }
}

/// The layer's enabled AI Upscale effects: (how many, one of them on Scale ▸ Auto at some time).
fn upscales(layer: &Layer) -> (usize, bool) {
    if !layer.switches.effects {
        return (0, false);
    }
    let Some(fx) = layer.effects() else { return (0, false) };
    let auto = |p: &Property| {
        let a = effectcraft_effects::ai_upscale::SCALE_AUTO;
        p.has_expression() || p.value.as_enum() == a || p.keys.iter().any(|k| k.value.as_enum() == a)
    };
    fx.groups()
        .filter(|g| g.enabled && matches!(&g.kind, GroupKind::Effect { effect } if effect == effectcraft_effects::ai_upscale::ID))
        .fold((0, false), |(n, any), g| (n + 1, any || g.get("scale").is_none_or(auto)))
}

/// The layer cache key of a layer whose AI Upscale is on Scale ▸ Auto: `key` with the need Auto
/// makes of the layer's [`drawn_scale`] at this render's raster scale, in eighths (the step that
/// decides the model factor and the result's size), so a transform that moves it re-renders and
/// one that doesn't, doesn't. Two AI Upscales on one layer fold the exact drawn scale too (the
/// second one's need also depends on the first's ratio). Other layers keep `key`.
pub(crate) fn fold_auto_scale(r: &Renderer, ctx: &EvalCtx, layer: &Layer, key: Option<u64>) -> Option<u64> {
    let k = key?;
    let (n, auto) = upscales(layer);
    if !auto {
        return Some(k);
    }
    let drawn = drawn_scale(r, ctx, layer);
    let need = effectcraft_effects::ai_upscale::need_step(drawn / r.raster_scale(ctx, layer));
    let mut k = crate::cache::derive(crate::cache::derive(k, 0x0410_a0f0), need.to_bits());
    if n > 1 {
        k = crate::cache::derive(k, drawn.to_bits());
    }
    Some(k)
}

/// A final render without a frame job (an export, the CLI, a headless render): the depth
/// library runs a missing steady pass right there instead of leaving it pending
/// ([`effectcraft_effects::EffectHost::final_render`]).
pub(crate) fn final_render(draft: bool) -> bool {
    !draft && crate::ai::exporting() // An export's ticket too
}

/// What the depth library reads of a layer: its footage item (never the proxy) or its precomp.
enum DepthSource<'a> {
    Footage { item: ItemId, f: &'a Footage },
    Comp { item: ItemId, comp: &'a Comp },
}

fn depth_source<'a>(r: &Renderer<'a>, layer: &Layer) -> Option<DepthSource<'a>> {
    if layer.switches.adjustment {
        return None;
    }
    match &layer.source {
        LayerSource::Footage { item } => {
            let ItemKind::Footage(f) = &r.project.item(*item)?.kind else { return None };
            let visual = matches!(f.kind, FootageKind::Video | FootageKind::Still | FootageKind::Sequence);
            (f.has_video && visual).then_some(DepthSource::Footage { item: *item, f })
        }
        LayerSource::Comp { item } => r.project.comp(*item).map(|comp| DepthSource::Comp { item: *item, comp }),
        _ => None,
    }
}

/// Interpret Footage ▸ Separate Fields on footage that has fields: its source frames are fields.
pub(crate) fn fields(f: &Footage) -> bool {
    f.fields != FieldOrder::Off && matches!(f.kind, FootageKind::Video | FootageKind::Sequence)
}

/// File frames of `f` (fields: twice as many); 1 for a still.
pub(crate) fn file_frames(f: &Footage) -> i64 {
    let n = match f.kind {
        FootageKind::Still => return 1,
        FootageKind::Sequence => f.sequence_frames(),
        _ => {
            let (i, w) = crate::frame_position(f.duration, f.frame_rate);
            i.saturating_add(i64::from(w > 1e-9))
        }
    }
    .max(1);
    if fields(f) { n.saturating_mul(2) } else { n }
}

/// `k` within `n` frames, the way Interpret Footage ▸ Loop plays them (else held at the ends).
fn looped(k: i64, n: i64, loops: u32) -> i64 {
    if loops > 1 && k >= 0 && k < n.saturating_mul(i64::from(loops)) { k % n.max(1) } else { k.clamp(0, (n - 1).max(0)) }
}

/// The source frame `layer` shows of `f` now: with frame blending the file frame nearest the
/// source time (`w ≥ 0.5` rounds up: the in-between's nearer drawing), else the one shown;
/// after duplicate removal; a field with Separate Fields; 0 for a still.
fn footage_index(r: &Renderer, ctx: &EvalCtx, layer: &Layer, f: &Footage) -> i64 {
    if f.kind == FootageKind::Still {
        return 0;
    }
    let t = ctx.source_time(layer);
    let blended = r.blend_mode(crate::frame_blend_mode(ctx, layer)) != FrameBlend::Off;
    let near = |(i, w): (i64, f64)| if blended && w >= 0.5 { i.saturating_add(1) } else { i };
    if fields(f) {
        let rate = FrameRate::new(f.frame_rate.num.saturating_mul(2), f.frame_rate.den);
        return looped(near(crate::frame_position(t, rate)), file_frames(f), f.loop_count);
    }
    let v = near(crate::footage_position(f, t));
    match f.dedup.as_ref().filter(|d| !d.kept.is_empty()) {
        Some(d) => d.real_frame(v, f.loop_count),
        None => looped(v, file_frames(f), f.loop_count),
    }
}

thread_local! {
    /// Footage files stat'ed for depth identities on this thread.
    static STATS: Cell<u64> = const { Cell::new(0) };
}

/// Footage files stat'ed on this thread for the depth library's source identities
/// ([`footage_source`], a sequence frame's stamp): `depth.library` keeps them off the UI thread.
pub fn footage_stats_here() -> u64 {
    STATS.with(Cell::get)
}

/// A file's size and modified time (nothing for a file that can't be read). the
/// processed-audio keys stamp files with it too.
pub(crate) fn stamp(h: &mut KeyHasher, path: &str) {
    #[cfg(test)]
    crate::key_memo::note_file_stat();
    STATS.with(|c| c.set(c.get() + 1));
    match std::fs::metadata(path) {
        Ok(md) => {
            h.write(&[1]);
            h.write_u64(md.len());
            let t = md.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos() as u64);
            h.write_u64(t);
        }
        Err(_) => h.write(&[0]),
    }
}

/// [`SourceFrame::source`] of footage `f`: the file (a sequence: its paths and count), the
/// interpretation that changes pixels before effects and the project's working space; never the
/// item id.
pub(crate) fn footage_source(r: &Renderer, f: &Footage) -> u64 {
    footage_source_with(&r.pipe, f)
}

/// [`footage_source`] with the project's colour pipeline `pipe` (no renderer:
/// Flow Retime's drawings analysis keys its thumbnails and kept lists by it).
pub(crate) fn footage_source_with(pipe: &crate::color::Pipe, f: &Footage) -> u64 {
    let mut h = KeyHasher::new();
    h.write_str("ec.depth.source");
    h.write_u64(1);
    h.write_str(&format!("{:?}", f.kind));
    if f.kind == FootageKind::Sequence {
        h.write_u64(f.sequence.len() as u64);
        for p in &f.sequence {
            h.write_str(p);
        }
        h.write(&[u8::from(f.alphabetical)]);
    } else {
        h.write_str(&f.path);
        stamp(&mut h, &f.path);
    }
    h.write_u64(u64::from(f.page));
    h.write_str(&format!("{:?} {:?} {:?} {:?} {:?}", f.alpha, f.layer, f.fields, f.color_profile, pipe.float_curve(f)));
    for c in f.premul_color {
        h.write(&c.to_bits().to_le_bytes());
    }
    h.write(&[u8::from(f.preserve_rgb), u8::from(f.invert_alpha), u8::from(f.linear_light)]);
    h.write_str(&format!("{:?} {} {}", pipe.space, pipe.linear, pipe.gamma24));
    source_frame::fold(h.finish())
}

/// The nested comp of precomp `layer` at its frame `index`, rendered at Full (no proxy, the
/// layer's masks and effects not applied; Essential Properties overrides applied).
/// remembered in a bounded per-thread LRU by `(content, frame, size, renderer state)`.
fn comp_full(r: &Renderer, ctx: &EvalCtx, layer: &Layer, item: ItemId, comp: &Comp, index: i64) -> Option<Arc<Image>> {
    comp_scaled(r, ctx, layer, item, comp, index, 1.0)
}

/// [`comp_full`] at `scale` (clamped to `[0.0625, 1.0]`): viewer preview Flow Retime precomps pass
/// the viewer scale when below `1.0`, while Full preview, Export, and depth paths pass `1.0`.
pub(crate) fn comp_scaled(r: &Renderer, ctx: &EvalCtx, layer: &Layer, item: ItemId, comp: &Comp, index: i64, scale: f64) -> Option<Arc<Image>> {
    if r.depth > crate::MAX_FX_DEPTH || r.project.comp_contains(item, ctx.comp_id) {
        return None;
    }
    let scale = if !scale.is_finite() || scale >= 1.0 { 1.0 } else { scale.clamp(0.0625, 1.0) };
    let ov = crate::essential_overrides(ctx, layer);
    let tmp = if ov.is_empty() { None } else { effectcraft_project::essential::with_overrides(r.project, item, &ov) };
    let base = r.nested_through(layer);
    // CP8 review — and as an export draws it (no draft, no guide layers): the content
    // digest, so the library entry, is then the same while scrubbing, in the viewer and in an export.
    let base = Renderer { opts: crate::RenderOpts { scale, roi: None, draft: false, guides: false, ..base.opts }, ..base };
    let sub = match &tmp {
        Some(p) => Renderer { project: p, ..base },
        None => base,
    };
    let key = {
        let mut h = Fnv(0xcbf2_9ce4_8422_2325);
        h.write_u64(0x0455);
        h.write_u128(crate::key_memo::comp_content_key(sub.project, item));
        h.debug(&item);
        h.write_i64(index);
        h.write_u32(comp.width);
        h.write_u32(comp.height);
        h.debug(&sub.opts);
        h.debug(&sub.inherited);
        h.write_usize(sub.depth);
        h.write_usize(std::ptr::from_ref(sub.project) as usize);
        h.finish()
    };
    // Served only to its own frame job, or to another when nothing its AI steps
    // did went wrong ([`CompMemo::serves`]).
    let ticket = crate::ai::ticket();
    if let Some(img) = {
        let mut entries = comp_memo().lock().unwrap_or_else(PoisonError::into_inner);
        entries.iter().position(|e| e.key == key).and_then(|pos| {
            if !entries[pos].serves(ticket.as_ref()) {
                return None;
            }
            let img = entries[pos].img.clone();
            if pos + 1 < entries.len() {
                let entry = entries.remove(pos);
                entries.push(entry);
            }
            Some(img)
        })
    } {
        return Some(img);
    }
    COMP_RENDERS.with(|c| c.set(c.get() + 1));
    let before = crate::ai::failures();
    let img = Arc::new(sub.comp_frame(item, comp.frame_rate.tick_of(index)));
    let clean = ticket.is_some() || crate::ai::failures() == before;
    // Evicted entries (their tickets, their images) drop outside the lock.
    let _evicted = {
        let mut entries = comp_memo().lock().unwrap_or_else(PoisonError::into_inner);
        let mut evicted = Vec::new();
        while let Some(pos) = entries.iter().position(|e| e.key == key) {
            evicted.push(entries.remove(pos));
        }
        entries.push(CompMemo { key, img: img.clone(), ticket, clean, vouched: false });
        let mut total_bytes: usize = entries.iter().map(|e| e.img.data.len() * 16).sum();
        while entries.len() > MAX_COMP_MEMO_ENTRIES || (total_bytes > MAX_COMP_MEMO_BYTES && entries.len() > 2) {
            let gone = entries.remove(0);
            total_bytes = total_bytes.saturating_sub(gone.img.data.len() * 16);
            evicted.push(gone);
        }
        evicted
    };
    Some(img)
}

/// A [`COMP_MEMO`] entry: a nested comp's render, by its key, and how its AI steps
/// went.
struct CompMemo {
    key: u64,
    img: Arc<Image>,
    /// The ticket of the frame job it rendered under (`None`: a render without one).
    ticket: Option<Arc<crate::ai::Ticket>>,
    /// No AI failure was noted while it rendered without a ticket (always true with one: its
    /// ticket counts them).
    clean: bool,
    /// It was served to another job once: its ticket's marks only grow, so
    /// it rendered clean, and it stays served (that job's identity and pixels stay one render
    /// though its ticket is cancelled or marked meanwhile).
    vouched: bool,
}

impl CompMemo {
    /// Whether the render may serve a lookup of a job under `now` (this thread's ticket): its own
    /// job always (a lookup asks for the frame's identity and then its pixels: one render), any
    /// other only when its job's ticket carries no AI failure, cancel or provisional mark (an
    /// AI step of it may have fallen back), so a later frame job, Save Frame As or analysis
    /// renders a precomp made without its AI step again, under its own ticket, and the layer
    /// cache and the depth library keep nothing made from that render.
    fn serves(&mut self, now: Option<&Arc<crate::ai::Ticket>>) -> bool {
        if let (Some(a), Some(b)) = (&self.ticket, now)
            && Arc::ptr_eq(a, b)
        {
            return true;
        }
        // Once found clean, served from then on ([`CompMemo::vouched`]).
        if !self.vouched {
            self.vouched = self.clean && self.ticket.as_deref().is_none_or(|t| !t.cancelled() && t.failures() == 0 && !t.is_provisional());
        }
        self.vouched
    }
}

const MAX_COMP_MEMO_ENTRIES: usize = 16;
const MAX_COMP_MEMO_BYTES: usize = 512 << 20;

/// process-shared bounded LRU of recent [`comp_scaled`] renders across worker
/// threads, keyed by content + comp/opts/project + ticket.
static COMP_MEMO: OnceLock<Mutex<Vec<CompMemo>>> = OnceLock::new();

fn comp_memo() -> &'static Mutex<Vec<CompMemo>> {
    COMP_MEMO.get_or_init(|| Mutex::new(Vec::new()))
}

thread_local! {
    /// [`comp_full`] / [`comp_scaled`] renders on this thread (the tests count them).
    static COMP_RENDERS: Cell<u64> = const { Cell::new(0) };
}

/// Nested comps [`comp_full`] rendered on this thread.
#[cfg(test)]
pub(crate) fn comp_renders_here() -> u64 {
    COMP_RENDERS.with(Cell::get)
}

/// Frames of nested comp `comp` (at least 1).
pub(crate) fn comp_frames(comp: &Comp) -> i64 {
    comp.frame_rate.frame_at(comp.duration).max(1)
}

/// [`effectcraft_effects::EffectHost::source_frame`] (`index: None`: the frame shown now) and
/// `source_frame_at` (`Some`).
pub(crate) fn source_frame(r: &Renderer, ctx: &EvalCtx, layer: &Layer, index: Option<i64>) -> Option<SourceFrame> {
    match depth_source(r, layer)? {
        DepthSource::Footage { f, .. } => {
            let frames = file_frames(f);
            let index = index.unwrap_or_else(|| footage_index(r, ctx, layer, f));
            if !(0..frames).contains(&index) {
                return None;
            }
            let source = footage_source(r, f);
            let mut h = KeyHasher::new();
            h.write_str("ec.depth.frame");
            h.write_u64(source);
            h.write_u64(index as u64);
            if f.kind == FootageKind::Sequence {
                let file = if fields(f) { index.div_euclid(2) } else { index };
                match f.sequence_file(file) {
                    Some(p) => {
                        h.write_str(p);
                        stamp(&mut h, p);
                    }
                    None => h.write(&[0]),
                }
            }
            Some(SourceFrame {
                source,
                index,
                frame: source_frame::fold(h.finish()),
                size: (f.width, f.height),
                comp: false,
                frames,
                linear: r.pipe.linear,
                space: r.pipe.space,
            })
        }
        DepthSource::Comp { item, comp } => {
            let frames = comp_frames(comp);
            let index = match index {
                Some(i) => i,
                None => {
                    let (i, w) = crate::frame_position(ctx.nested_time(layer), comp.frame_rate);
                    if w >= 0.5 { i.saturating_add(1) } else { i }
                }
            };
            if !(0..frames).contains(&index) {
                return None;
            }
            let img = comp_full(r, ctx, layer, item, comp, index)?;
            let frame = effectcraft_effects::ai_filters::digest(&img);
            Some(SourceFrame { source: item.0, index, frame, size: (comp.width, comp.height), comp: true, frames, linear: r.pipe.linear, space: r.pipe.space })
        }
    }
}

/// [`effectcraft_effects::EffectHost::source_content`]: a precomp's content key
/// (memoised per project revision, nothing renders) and its Essential Properties overrides as
/// keyed, not their values now: a keyed override mustn't move the key (and re-read the detector's
/// frames) on every frame.
pub(crate) fn source_content(r: &Renderer, _ctx: &EvalCtx, layer: &Layer) -> u64 {
    let Some(DepthSource::Comp { item, .. }) = depth_source(r, layer) else { return 0 };
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    h.write_u128(crate::key_memo::comp_content_key(r.project, item));
    write_overrides(&mut h, layer);
    h.finish().max(1)
}

/// The values of `layer`'s overridden Essential Properties (what its instance of the comp shows).
fn write_overrides(h: &mut Fnv, layer: &Layer) {
    use effectcraft_project::essential;
    let over = essential::overridden(layer);
    if let Some(g) = essential::group(layer).filter(|_| !over.is_empty()) {
        g.walk("", &mut |_, p| {
            if over.contains(&p.uid) {
                h.debug(&(&p.match_id, &p.value, &p.keys, &p.expr));
            }
        });
    }
}

/// A hash of `layer`'s overridden Essential Properties as [`source_content`] hashes
/// them; 0 when it overrides none (so no other instance's keys move).
pub(crate) fn overrides_key(layer: &Layer) -> u64 {
    if effectcraft_project::essential::overridden(layer).is_empty() {
        return 0;
    }
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    h.write_u64(0x2605);
    write_overrides(&mut h, layer);
    h.finish().max(1)
}

/// [`effectcraft_effects::EffectHost::source_pixels`]: source frame `index` at full resolution,
/// in the working space.
pub(crate) fn source_pixels(r: &Renderer, ctx: &EvalCtx, layer: &Layer, index: i64) -> Option<Arc<Image>> {
    source_pixels_scaled(r, ctx, layer, index, 1.0)
}

/// [`source_pixels`] for Flow Retime preview rendering: when `scale < 1.0` and the layer is
/// unfielded footage, reads the source frame directly at `(w * scale, h * scale)` instead of
/// decoding and color-converting Full resolution.
pub(crate) fn source_pixels_scaled(r: &Renderer, ctx: &EvalCtx, layer: &Layer, index: i64, scale: f64) -> Option<Arc<Image>> {
    let scale = if !scale.is_finite() || scale >= 1.0 { 1.0 } else { scale.clamp(0.0625, 1.0) };
    match depth_source(r, layer)? {
        DepthSource::Footage { item, f } => {
            if !(0..file_frames(f)).contains(&index) {
                return None;
            }
            let float = r.pipe.float_curve(f);
            let target = (!fields(f) && scale < 1.0 && f.width > 0 && f.height > 0)
                .then(|| (((f64::from(f.width) * scale).ceil() as u32).max(1), ((f64::from(f.height) * scale).ceil() as u32).max(1)));
            let img = if fields(f) {
                let full = r.read(|| r.footage.frame_with(item, f, f.frame_rate.tick_of(index.div_euclid(2)), None, float))?;
                // Upper field = even lines (0, 2, …), as the renderer's fields.
                let upper = f.fields == FieldOrder::UpperFirst;
                let parity = if (index % 2 == 0) == upper { 0 } else { 1 };
                Arc::new(crate::field_frame(&full, parity))
            } else if f.kind == FootageKind::Still {
                r.read(|| r.footage.frame_with(item, f, Tick::ZERO, target, float))?
            } else {
                r.read(|| r.footage.frame_with(item, f, f.frame_rate.tick_of(index), target, float))?
            };
            let img = match target {
                Some((tw, th)) if (img.width, img.height) != (tw, th) => Arc::new(effectcraft_raster::resample(&img, tw, th)),
                _ => img,
            };
            let mut img =
                if f.invert_alpha || f.linear_light_applies() { crate::interpret_pixels(&img, f, r.pipe.linear_footage_space(f)) } else { (*img).clone() };
            if let Some(c) = r.pipe.media_in(f) {
                crate::color::convert(&mut img, &c);
            }
            Some(Arc::new(img))
        }
        DepthSource::Comp { item, comp } => {
            if !(0..comp_frames(comp)).contains(&index) {
                return None;
            }
            comp_scaled(r, ctx, layer, item, comp, index, scale)
        }
    }
}

/// [`effectcraft_effects::EffectHost::source_pixels_each`]: [`source_pixels`] of
/// each of `idx` read in parallel, each on its pool thread under the calling thread's AI ticket
/// ([`crate::ai::carry`]): a failed AI step in a precomp counts on the frame (or analysis) that
/// asked, never on a running export (no ticket) or on another job a pool thread was running.
pub(crate) fn source_pixels_each(r: &Renderer, ctx: &EvalCtx, layer: &Layer, idx: &[i64], f: &(dyn Fn(i64, Option<Arc<Image>>) + Sync)) {
    use rayon::prelude::*;
    let ticket = crate::ai::ticket();
    idx.par_iter().for_each(|&i| crate::ai::carry(ticket.as_ref(), || f(i, source_pixels(r, ctx, layer, i))));
}

/// [`effectcraft_effects::EffectHost::source_between`]: footage shown with frame blending
/// between two file frames (not exactly on one).
pub(crate) fn source_between(r: &Renderer, ctx: &EvalCtx, layer: &Layer) -> bool {
    let Some(DepthSource::Footage { f, .. }) = depth_source(r, layer) else { return false };
    if f.kind == FootageKind::Still || r.blend_mode(crate::frame_blend_mode(ctx, layer)) == FrameBlend::Off {
        return false;
    }
    let t = ctx.source_time(layer);
    let (_, w) =
        if fields(f) { crate::frame_position(t, FrameRate::new(f.frame_rate.num.saturating_mul(2), f.frame_rate.den)) } else { crate::footage_position(f, t) };
    w > 1e-6 && w < 1.0 - 1e-6
}

/// The depth library's view of a layer outside a render (Prepare, the Depth
/// library tab, the effect header's status): which source frame it shows at `ctx`'s time, any
/// source frame's identity and pixels, exactly as the effect sees them in a render
/// ([`effectcraft_effects::EffectHost::source_frame`] and friends), so their keys match. Not a
/// final render (a steady pass runs only through `prepare_shot`); nothing else of the host.
pub struct LayerDepthHost<'h, 'a> {
    r: &'h Renderer<'a>,
    ctx: EvalCtx<'a>,
    layer: &'h Layer,
}

impl<'h, 'a> LayerDepthHost<'h, 'a> {
    pub fn new(r: &'h Renderer<'a>, ctx: EvalCtx<'a>, layer: &'h Layer) -> LayerDepthHost<'h, 'a> {
        LayerDepthHost { r, ctx, layer }
    }

    /// The same layer at comp time `t`.
    pub fn at(&self, t: Tick) -> LayerDepthHost<'h, 'a> {
        LayerDepthHost { r: self.r, ctx: self.ctx.at(t), layer: self.layer }
    }

    /// The layer's source is a precomp (its frames' identities are nested renders: costly).
    pub fn is_comp(&self) -> Option<bool> {
        depth_source(self.r, self.layer).map(|s| matches!(s, DepthSource::Comp { .. }))
    }

    /// The source frame's index the layer shows at `ctx`'s time without its identity (no file
    /// stat, no nested render): what [`source_frame`] would answer. `None` like it.
    pub fn index_now(&self) -> Option<i64> {
        match depth_source(self.r, self.layer)? {
            DepthSource::Footage { f, .. } => {
                let i = footage_index(self.r, &self.ctx, self.layer, f);
                (0..file_frames(f)).contains(&i).then_some(i)
            }
            DepthSource::Comp { comp, .. } => {
                let (i, w) = crate::frame_position(self.ctx.nested_time(self.layer), comp.frame_rate);
                let i = if w >= 0.5 { i.saturating_add(1) } else { i };
                (0..comp_frames(comp)).contains(&i).then_some(i)
            }
        }
    }
}

impl effectcraft_effects::EffectHost for LayerDepthHost<'_, '_> {
    fn layer(&self, _: u64, _: bool) -> Option<effectcraft_effects::LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn source_frame(&self) -> Option<SourceFrame> {
        source_frame(self.r, &self.ctx, self.layer, None)
    }
    fn source_frame_at(&self, index: i64) -> Option<SourceFrame> {
        source_frame(self.r, &self.ctx, self.layer, Some(index))
    }
    fn source_content(&self) -> u64 {
        source_content(self.r, &self.ctx, self.layer)
    }
    fn source_pixels(&self, index: i64) -> Option<Arc<Image>> {
        source_pixels(self.r, &self.ctx, self.layer, index)
    }
    // In parallel under the caller's AI ticket.
    fn source_pixels_each(&self, idx: &[i64], f: &(dyn Fn(i64, Option<Arc<Image>>) + Sync)) {
        source_pixels_each(self.r, &self.ctx, self.layer, idx, f);
    }
    fn source_between(&self) -> bool {
        source_between(self.r, &self.ctx, self.layer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::{RANK_VIEWER, Ticket, failures, last_failure, last_failure_is_step, with_ticket};

    /// An untagged final render counts the failure (named, as another AI step's); a draft or a
    /// ticketed (viewer) render doesn't.
    #[test]
    fn only_an_untagged_final_render_counts_a_failed_ai_step() {
        // The failure count and message are process-wide: the render tests that count AI steps
        // hold the AI turn.
        let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
        let n0 = failures();
        assert!(step_failed(false, "AI Upscale: compact not installed (Window > AI Engine > Models)"));
        assert!(failures() > n0);
        assert!(!step_failed(true, "AI Upscale: a draft"));
        assert!(!with_ticket(Ticket::new(RANK_VIEWER), || step_failed(false, "AI Upscale: the viewer")));
        assert!(step_failed(false, "AI Upscale: named"));
        assert_eq!(last_failure(), "AI Upscale: named");
        assert!(last_failure_is_step());
    }
}

#[cfg(test)]
#[path = "ai_fx_host_tests.rs"]
mod tests_host;
