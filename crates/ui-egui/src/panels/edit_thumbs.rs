//! Filmstrip thumbnails on the Edit timeline's video clips.
//!
//! A video (or still) footage clip's picture bar shows frames side by side, each the source frame
//! under the middle of its column. The frames are decoded and scaled off the UI thread (a few at a
//! time) into a cache shared by every clip of the same file; until a column's frame is ready the
//! colour strip under it shows. Only the columns on screen ask for frames, none while a preview
//! plays (the decoders are busy with it), and the cache keeps at most [`MAX_THUMBS`] frames,
//! dropping the ones drawn longest ago. Precomps and solids keep the colour strip.
//!
//! The frames come from [`FootageSource::thumbnail_at`]: decoded small, on their own
//! decoder, never through the playback frame cache or its decoders.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use effectcraft_engine::project::{Comp, Footage, FootageKind, ItemId, ItemKind, Layer, LayerSource};
use effectcraft_engine::render::{EvalCtx, FootageSource, Image};
use effectcraft_engine::time::Tick;
use egui::{Color32, Rect, pos2, vec2};

use super::timeline_core::TMap;
use crate::EffectcraftApp;

/// Frames the cache keeps (a 48 px high frame is about 9 KB: a few MB at most).
pub const MAX_THUMBS: usize = 240;
/// Frames decoding at once.
pub const MAX_JOBS: usize = 3;
/// Columns one clip may ask for in one repaint (the rest ask on the next ones).
const ASK_PER_CLIP: usize = 4;

type Pixels = Option<(u32, u32, Vec<u8>)>;
type Slot = Arc<Mutex<Option<Pixels>>>;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct Key {
    item: u64,
    /// The file (a relinked item decodes again).
    path: u64,
    frame: i64,
    /// Pixel height.
    h: u32,
}

enum Entry {
    Pending(Slot),
    Ready(egui::TextureHandle),
    Failed,
}

/// The shared thumbnail cache (kept in the egui context).
#[derive(Default)]
pub struct Cache {
    map: HashMap<Key, (Entry, u64)>,
    clock: u64,
    /// Frames asked for so far (for tests and diagnostics).
    requested: u64,
}

/// What the cache holds: (frames, still decoding, ready, asked for in all).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub entries: usize,
    pub pending: usize,
    pub ready: usize,
    pub requested: u64,
}

impl Cache {
    fn pending(&self) -> usize {
        self.map.values().filter(|(e, _)| matches!(e, Entry::Pending(_))).count()
    }

    pub fn stats(&self) -> Stats {
        Stats {
            entries: self.map.len(),
            pending: self.pending(),
            ready: self.map.values().filter(|(e, _)| matches!(e, Entry::Ready(_))).count(),
            requested: self.requested,
        }
    }

    /// Drop the frames drawn longest ago (never one still decoding) down to [`MAX_THUMBS`].
    fn evict(&mut self) {
        while self.map.len() > MAX_THUMBS {
            let oldest = self.map.iter().filter(|(_, (e, _))| !matches!(e, Entry::Pending(_))).min_by_key(|(_, (_, used))| *used).map(|(k, _)| *k);
            match oldest {
                Some(k) => {
                    self.map.remove(&k);
                }
                None => break,
            }
        }
    }

    /// The texture of `key` if it is ready; a finished decode is uploaded first.
    fn get(&mut self, ctx: &egui::Context, key: Key) -> Option<egui::TextureHandle> {
        self.clock += 1;
        let clock = self.clock;
        let (e, used) = self.map.get_mut(&key)?;
        *used = clock;
        if let Entry::Pending(slot) = e {
            let done = slot.lock().ok().and_then(|mut s| s.take());
            match done {
                Some(Some((w, h, px))) if px.len() == w as usize * h as usize * 4 => {
                    let ci = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &px);
                    *e = Entry::Ready(ctx.load_texture(format!("edit-thumb-{}-{}-{}", key.item, key.frame, key.h), ci, egui::TextureOptions::LINEAR));
                }
                Some(_) => *e = Entry::Failed,
                None => {}
            }
        }
        match e {
            Entry::Ready(t) => Some(t.clone()),
            _ => None,
        }
    }

    /// Start decoding `key` with `job` unless it is known or [`MAX_JOBS`] are running.
    fn ask(&mut self, key: Key, job: impl FnOnce() -> Pixels + Send + 'static) -> bool {
        if self.map.contains_key(&key) || self.pending() >= MAX_JOBS {
            return false;
        }
        let slot: Slot = Arc::default();
        let s = slot.clone();
        let spawned = std::thread::Builder::new().name("edit-thumb".into()).spawn(move || {
            let r = job();
            if let Ok(mut s) = s.lock() {
                *s = Some(r);
            }
        });
        self.clock += 1;
        let entry = if spawned.is_ok() { Entry::Pending(slot) } else { Entry::Failed };
        self.map.insert(key, (entry, self.clock));
        self.requested += 1;
        self.evict();
        true
    }
}

fn cache(ctx: &egui::Context) -> Arc<Mutex<Cache>> {
    ctx.data_mut(|d| d.get_temp_mut_or_default::<Arc<Mutex<Cache>>>(egui::Id::unique("edit-thumbs")).clone())
}

/// The cache's counts (tests).
pub fn stats(ctx: &egui::Context) -> Stats {
    cache(ctx).lock().map(|c| c.stats()).unwrap_or_default()
}

/// `img` box-filtered to `h` pixels high (its aspect kept), as straight 8-bit RGBA.
fn scaled(img: &Image, h: u32) -> Pixels {
    if img.width == 0 || img.height == 0 {
        return None;
    }
    let h = h.clamp(1, img.height);
    let w = ((img.width as f64 * h as f64 / img.height as f64).round() as u32).max(1);
    let mut out = Image::new(w, h);
    for y in 0..h {
        let (y0, y1) = (y * img.height / h, ((y + 1) * img.height / h).max(y * img.height / h + 1));
        for x in 0..w {
            let (x0, x1) = (x * img.width / w, ((x + 1) * img.width / w).max(x * img.width / w + 1));
            let mut sum = [0.0f32; 4];
            let mut n = 0.0f32;
            for sy in y0..y1.min(img.height) {
                for sx in x0..x1.min(img.width) {
                    if let Some(px) = img.data.get(sy as usize * img.width as usize + sx as usize) {
                        for (a, b) in sum.iter_mut().zip(px) {
                            *a += b;
                        }
                        n += 1.0;
                    }
                }
            }
            if n > 0.0 {
                out.set(x, y, sum.map(|v| v / n));
            }
        }
    }
    Some((w, h, out.to_rgba8()))
}

/// The thumbnail size ([`FootageSource::thumbnail_at`]'s larger side) a column
/// `h` pixels high needs of footage `f`.
fn thumb_side(f: &Footage, h: u32) -> u32 {
    let w = (h as f64 * f.width as f64 / f.height.max(1) as f64).ceil();
    (w.clamp(1.0, 16_384.0) as u32).max(h)
}

/// Footage a filmstrip can show: (item, footage) of a video, image sequence or still clip.
fn picture(app: &EffectcraftApp, l: &Layer) -> Option<(ItemId, Footage)> {
    let LayerSource::Footage { item } = l.source else { return None };
    match &app.session.project.item(item)?.kind {
        ItemKind::Footage(f) if f.width > 0 && f.height > 0 && (f.has_video || matches!(f.kind, FootageKind::Still | FootageKind::Sequence)) => {
            Some((item, f.clone()))
        }
        _ => None,
    }
}

/// Whether clip `l` gets a filmstrip (footage with pictures).
pub fn shows(app: &EffectcraftApp, l: &Layer) -> bool {
    picture(app, l).is_some()
}

/// The source frame the filmstrip shows at the context time (the middle of a column), rounded to
/// every `q`-th frame so the frames asked for stay the same while zooming. The source time is
/// the renderer's own (`EvalCtx::source_time`: Time Remap, Lip Flap), not just the stretched layer
/// time, so a remapped clip's strip shows what the picture shows.
fn thumb_frame(ectx: &EvalCtx, l: &Layer, fps: f64, q: i64, last: i64) -> i64 {
    let src = (ectx.source_time(l).seconds() * fps).round() as i64;
    ((src as f64 / q as f64).round() as i64 * q).clamp(0, last.max(0))
}

/// The context a strip column's source time is read in: with the session's expression
/// host, so an expression on Time Remap (or anything `source_time` reads) shows its frames.
fn strip_ctx<'a>(app: &'a EffectcraftApp, cid: ItemId, comp: &'a Comp, time: Tick) -> EvalCtx<'a> {
    EvalCtx { expr: app.session.expr.as_deref(), ..EvalCtx::new(&app.session.project, cid, comp, time) }
}

/// Draw the filmstrip of clip `l` into `strip` (part of its picture bar, screen space), only the
/// columns inside `visible`. Frames not decoded yet are asked for (unless a preview plays) and
/// leave what is under them (the colour strip) showing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw(app: &EffectcraftApp, ctx: &egui::Context, p: &egui::Painter, comp: &Comp, l: &Layer, strip: Rect, visible: Rect, tm: &TMap) {
    let Some((item, f)) = picture(app, l) else { return };
    let Some(cid) = app.session.active_comp_id() else { return };
    let th = strip.height();
    if th < 8.0 || strip.width() < 1.0 {
        return;
    }
    let tw = (th * f.width as f32 / f.height as f32).clamp(th * 0.25, th * 4.0);
    let (vx0, vx1) = (strip.min.x.max(visible.min.x), strip.max.x.min(visible.max.x));
    if vx1 <= vx0 {
        return;
    }
    let still = f.kind == FootageKind::Still;
    let fps = f.frame_rate.as_f64().max(1.0);
    // Source frames per column, rounded up to a power of two so the frames asked for stay the
    // same while zooming a little.
    let per_col = (tw as f64 / tm.pps.max(1e-6) * 100.0 / l.stretch.abs().max(1e-6) * fps).max(1.0);
    let q = (per_col.ceil() as u64).max(1).next_power_of_two() as i64;
    let last = (f.duration.seconds() * fps).floor() as i64 - 1;
    let hpx = (((th * ctx.pixels_per_point()) / 16.0).ceil() * 16.0).clamp(16.0, 128.0) as u32;
    let path = {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        f.path.hash(&mut h);
        h.finish()
    };
    let playing = app.playback.playing;
    let first = ((vx0 - strip.min.x) / tw).floor().max(0.0) as i64;
    let end = ((vx1 - strip.min.x) / tw).ceil() as i64;
    let cache = cache(ctx);
    let Ok(mut c) = cache.lock() else { return };
    let mut asked = 0;
    let mut waiting = false;
    let sp = p.with_clip_rect(strip.intersect(visible).intersect(p.clip_rect()));
    for i in first..end.min(first + 400) {
        let x = strip.min.x + i as f32 * tw;
        let frame = if still {
            0
        } else {
            let mid = Tick::from_seconds_f64(tm.t(x + tw * 0.5)).max(l.in_point).min(l.out_point);
            thumb_frame(&strip_ctx(app, cid, comp, mid), l, fps, q, last)
        };
        let key = Key { item: item.0, path, frame, h: hpx };
        match c.get(ctx, key) {
            Some(tex) => {
                let r = Rect::from_min_size(pos2(x, strip.min.y), vec2(tw, th));
                sp.image(tex.id(), r, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
                sp.line_segment([r.right_top(), r.right_bottom()], egui::Stroke::new(1.0, Color32::from_black_alpha(90)));
            }
            None if !c.map.contains_key(&key) && !playing && asked < ASK_PER_CLIP && !cfg!(target_arch = "wasm32") => {
                let footage: Arc<dyn FootageSource> = app.session.footage.clone();
                let ff = f.clone();
                let t = Tick::from_seconds_f64(frame as f64 / fps);
                let side = thumb_side(&ff, hpx);
                if c.ask(key, move || footage.thumbnail_at(item, &ff, t, side).and_then(|img| scaled(&img, hpx))) {
                    asked += 1;
                }
                waiting = true;
            }
            // Decoding, or not asked for yet; a frame that failed (missing footage) waits for nothing.
            None => waiting |= c.map.get(&key).is_none_or(|(e, _)| matches!(e, Entry::Pending(_))),
        }
    }
    if waiting && !playing {
        ctx.request_repaint_after(std::time::Duration::from_millis(60));
    }
}

/// The filmstrip of a whole footage item across `strip` (the Footage panel's trim
/// window): the column under x shows the source frame at `tm.t(x)` (source seconds), rounded to
/// every `q`-th frame so the frames asked for stay the same while the panel resizes. Same cache,
/// background decode and caps as [`draw`]; `ask` false (the panel plays) draws only what is cached.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_item(
    app: &EffectcraftApp,
    ctx: &egui::Context,
    p: &egui::Painter,
    item: ItemId,
    f: &Footage,
    strip: Rect,
    visible: Rect,
    tm: &TMap,
    ask: bool,
) {
    let th = strip.height();
    if th < 8.0 || strip.width() < 1.0 || f.width == 0 || f.height == 0 {
        return;
    }
    let tw = (th * f.width as f32 / f.height as f32).clamp(th * 0.25, th * 4.0);
    let (vx0, vx1) = (strip.min.x.max(visible.min.x), strip.max.x.min(visible.max.x));
    if vx1 <= vx0 {
        return;
    }
    let fr = f.frame_rate;
    let fps = fr.as_f64().max(1.0);
    let per_col = (tw as f64 / tm.pps.max(1e-6) * fps).max(1.0);
    let q = (per_col.ceil() as u64).max(1).next_power_of_two() as i64;
    let last = fr.frame_at((f.duration - fr.frame_duration()).max(Tick::ZERO)).max(0);
    let hpx = (((th * ctx.pixels_per_point()) / 16.0).ceil() * 16.0).clamp(16.0, 128.0) as u32;
    let path = {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        f.path.hash(&mut h);
        h.finish()
    };
    let playing = app.playback.playing || !ask;
    let first = ((vx0 - strip.min.x) / tw).floor().max(0.0) as i64;
    let end = ((vx1 - strip.min.x) / tw).ceil() as i64;
    let cache = cache(ctx);
    let Ok(mut c) = cache.lock() else { return };
    let mut asked = 0;
    let mut waiting = false;
    let sp = p.with_clip_rect(strip.intersect(visible).intersect(p.clip_rect()));
    for i in first..end.min(first + 400) {
        let x = strip.min.x + i as f32 * tw;
        let src = (tm.t(x + tw * 0.5).max(0.0) * fps).round() as i64;
        let frame = ((src as f64 / q as f64).round() as i64 * q).clamp(0, last);
        let key = Key { item: item.0, path, frame, h: hpx };
        match c.get(ctx, key) {
            Some(tex) => {
                let r = Rect::from_min_size(pos2(x, strip.min.y), vec2(tw, th));
                sp.image(tex.id(), r, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
                sp.line_segment([r.right_top(), r.right_bottom()], egui::Stroke::new(1.0, Color32::from_black_alpha(90)));
            }
            None if !c.map.contains_key(&key) && !playing && asked < ASK_PER_CLIP && !cfg!(target_arch = "wasm32") => {
                let footage: Arc<dyn FootageSource> = app.session.footage.clone();
                let ff = f.clone();
                let t = fr.tick_of(frame);
                let side = thumb_side(&ff, hpx);
                if c.ask(key, move || footage.thumbnail_at(item, &ff, t, side).and_then(|img| scaled(&img, hpx))) {
                    asked += 1;
                }
                waiting = true;
            }
            None => waiting |= c.map.get(&key).is_none_or(|(e, _)| matches!(e, Entry::Pending(_))),
        }
    }
    if waiting && !playing {
        ctx.request_repaint_after(std::time::Duration::from_millis(60));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cache_stays_bounded_and_keeps_pending_frames() {
        let ctx = egui::Context::default();
        let mut c = Cache::default();
        // Decodes that finish at once.
        for i in 0..(MAX_THUMBS as i64 + 50) {
            let key = Key { item: 1, path: 0, frame: i, h: 16 };
            // At most MAX_JOBS at a time: wait for the running ones to land.
            for _ in 0..500 {
                if c.ask(key, || Some((1, 1, vec![255, 0, 0, 255]))) {
                    break;
                }
                // Only the decoding ones (a lookup counts as drawing the frame).
                let keys: Vec<Key> = c.map.iter().filter(|(_, (e, _))| matches!(e, Entry::Pending(_))).map(|(k, _)| *k).collect();
                for k in keys {
                    let _ = c.get(&ctx, k);
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert!(c.pending() <= MAX_JOBS);
        }
        assert!(c.map.len() <= MAX_THUMBS, "{}", c.map.len());
        assert_eq!(c.requested, MAX_THUMBS as u64 + 50);
        // The newest frames stayed, the oldest went.
        assert!(c.map.contains_key(&Key { item: 1, path: 0, frame: MAX_THUMBS as i64 + 49, h: 16 }));
        assert!(!c.map.contains_key(&Key { item: 1, path: 0, frame: 0, h: 16 }));
    }

    #[test]
    fn frames_scale_down_keeping_their_aspect() {
        let mut img = Image::new(64, 36);
        for y in 0..36 {
            for x in 0..64 {
                img.set(x, y, if x < 32 { [1.0, 0.0, 0.0, 1.0] } else { [0.0, 0.0, 1.0, 1.0] });
            }
        }
        let Some((w, h, px)) = scaled(&img, 18) else { panic!("no frame") };
        assert_eq!((w, h, px.len()), (32, 18, 32 * 18 * 4));
        assert!(px[0] > 200 && px[2] < 50, "red on the left");
        assert!(scaled(&Image::new(0, 0), 16).is_none());
    }

    /// An expression on Time Remap decides the frame the strip shows (the strip's context
    /// has the session's expression host).
    #[test]
    fn an_expression_on_time_remap_picks_the_strips_frame() {
        use effectcraft_engine::Session;
        use effectcraft_engine::keyframe::Value;
        use effectcraft_engine::project::Property;
        use effectcraft_engine::render::ExprHost;
        use serde_json::json;
        struct Remap;
        impl ExprHost for Remap {
            fn eval(&self, _: &EvalCtx, _: &Layer, p: &Property, v: &Value) -> Result<Value, String> {
                Ok(if p.match_id == "timeRemap" { Value::Scalar(3.0) } else { v.clone() })
            }
        }
        let mut s = Session { expr: Some(Arc::new(Remap)), ..Session::default() };
        s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 30})).unwrap();
        let master = s.active_comp_id().unwrap();
        let inner = s.execute("comp.new", json!({"name": "A", "width": 64, "height": 36, "frameRate": 30, "duration": 8, "open": false})).unwrap()["comp"]
            .as_u64()
            .unwrap();
        s.execute("comp.open", json!({"comp": master.0})).unwrap();
        let id = s.execute("clip.add", json!({"item": inner, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap();
        s.execute("layer.enableTimeRemap", json!({"layers": [id]})).unwrap();
        s.execute("prop.setExpression", json!({"layer": id, "path": "timeRemap", "expression": "3"})).unwrap();
        let app = EffectcraftApp::new(s);
        let comp = app.session.project.comp(master).unwrap().clone();
        let l = comp.layer(effectcraft_engine::project::LayerId(id)).unwrap();
        let ctx = strip_ctx(&app, master, &comp, Tick::from_seconds_f64(1.0));
        assert_eq!(thumb_frame(&ctx, l, 30.0, 1, 1000), 90, "3 s at 30 fps, not the layer time (1 s = frame 30)");
    }

    #[test]
    fn thumbnails_are_asked_for_the_columns_size() {
        let f = |width, height| Footage { width, height, ..Default::default() };
        assert_eq!(thumb_side(&f(1920, 1080), 48), 86, "landscape: the width");
        assert_eq!(thumb_side(&f(1080, 1920), 48), 48, "portrait: the height");
        assert_eq!(thumb_side(&f(16, 0), 48), 768, "no height: kept finite");
    }
}
