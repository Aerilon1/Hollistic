//! Audio waveforms for the Timeline's Audio > Waveform property (revealed with `LL`).
//!
//! Each footage item's audio is summarised once into min/max peaks
//! (`effectcraft_render::audio::footage_peaks`, [`BINS_PER_SEC`] bins per second) on a
//! background thread; the timeline draws from that summary at any zoom.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use effectcraft_engine::project::{ItemId, ItemKind, Layer, LayerSource, Project, Property};
use effectcraft_engine::render::audio::db_to_gain;
use effectcraft_engine::time::Tick;
use egui::{Color32, Painter, Rect, Stroke, pos2};

use super::timeline_core::TMap;
use crate::EffectcraftApp;

/// Peak-summary resolution.
pub const BINS_PER_SEC: u32 = 200;

/// A footage item's peak summary: `[min L, max L, min R, max R]` per bin.
pub struct Summary {
    pub bins_per_sec: u32,
    pub peaks: Vec<[f32; 4]>,
}

/// Maximum waveform summaries retained in RAM simultaneously.
const MAX_WAVEFORMS: usize = 64;

#[derive(Default)]
struct WaveformMap {
    entries: HashMap<(u64, u32), Option<Arc<Summary>>>,
    /// The file each entry was made from: Replace Footage keeps the item id, so a summary
    /// whose file is no longer the item's is stale.
    sources: HashMap<(u64, u32), String>,
    order: VecDeque<(u64, u32)>,
    generation: u64,
}

impl WaveformMap {
    /// The entry for `k` if it was made from `path` (`Some(None)` while it computes).
    fn cached(&self, k: (u64, u32), path: &str) -> Option<Option<Arc<Summary>>> {
        if self.sources.get(&k).is_some_and(|p| p == path) { self.entries.get(&k).cloned() } else { None }
    }
}

/// Summaries by footage item and audio track (`None` while computing), bounded in FIFO order.
#[derive(Default)]
pub struct Cache {
    map: Arc<Mutex<WaveformMap>>,
}

impl Cache {
    /// Drop all cached waveform summaries (e.g. on Cache Purge / footage reload).
    pub fn clear(&self) {
        if let Ok(mut m) = self.map.lock() {
            m.entries.clear();
            m.sources.clear();
            m.order.clear();
            m.generation = m.generation.wrapping_add(1);
        }
    }
}

/// The footage item whose audio a layer plays, when it has audio.
pub fn audio_item(project: &Project, l: &Layer) -> Option<ItemId> {
    let LayerSource::Footage { item } = &l.source else { return None };
    match &project.item(*item)?.kind {
        ItemKind::Footage(f) if f.has_audio && !f.missing => Some(*item),
        _ => None,
    }
}

/// The summary for audio track `track` of `item` (Audio ▸ Audio Track; 0 = the first),
/// starting its computation on first request.
pub fn summary(app: &EffectcraftApp, ctx: &egui::Context, item: ItemId, track: u32) -> Option<Arc<Summary>> {
    let mut m = app.waveforms.map.lock().ok()?;
    let k = (item.0, track);
    let ItemKind::Footage(f) = &app.session.project.item(item)?.kind else { return None };
    if let Some(s) = m.cached(k, &f.path) {
        return s;
    }
    // A new file under the same item (Replace Footage, or its undo) is computed again; a
    // computation still running for the old file doesn't land (its source no longer matches).
    let epoch = m.generation;
    m.entries.insert(k, None);
    m.sources.insert(k, f.path.clone());
    m.order.retain(|o| *o != k);
    m.order.push_back(k);
    while m.entries.len() > MAX_WAVEFORMS
        && let Some(old) = m.order.pop_front()
    {
        m.entries.remove(&old);
        m.sources.remove(&old);
    }
    let (f, footage, map, ctx) = (f.clone(), app.session.footage.clone(), app.waveforms.map.clone(), ctx.clone());
    // Settings ▸ Disk ▸ Database and Cache Folder: summaries are kept on disk between sessions.
    let cache = app.session.media_cache_folder();
    std::thread::Builder::new()
        .name("ec-waveform".into())
        .spawn(move || {
            use effectcraft_engine::media_cache;
            let file = cache
                .filter(|_| !f.missing)
                .and_then(|d| media_cache::peaks_path(&d, &f.path, BINS_PER_SEC))
                .map(|p| if track == 0 { p } else { p.with_extension(format!("t{track}.ecpk")) });
            let peaks = match file.as_deref().and_then(media_cache::load_peaks) {
                Some(p) => p,
                None => {
                    let p = effectcraft_engine::render::audio::footage_peaks_track(footage.as_ref(), item, &f, track, f.duration, BINS_PER_SEC);
                    if let Some(file) = &file
                        && let Err(e) = media_cache::store_peaks(file, &p)
                    {
                        log::warn!("media cache: {}: {e}", file.display());
                    }
                    p
                }
            };
            if let Ok(mut m) = map.lock()
                && m.generation == epoch
                && m.entries.contains_key(&k)
                && m.sources.get(&k).is_some_and(|p| *p == f.path)
            {
                m.entries.insert(k, Some(Arc::new(Summary { bins_per_sec: BINS_PER_SEC, peaks })));
            }
            ctx.request_repaint();
        })
        .ok()?;
    None
}

/// Left/right gain of the layer's Audio Levels (dB) at comp time `t`; unity without the property.
fn level_gains(levels: Option<&Property>, t: Tick) -> [f32; 2] {
    match levels {
        Some(p) => {
            let [l, r] = p.value_at(t).as_vec2();
            [db_to_gain(l), db_to_gain(r)]
        }
        None => [1.0, 1.0],
    }
}

/// The Audio Levels gain at comp time `comp_secs`: keys live in layer time (upstream
/// evaluated them at the comp time, so a moved or stretched layer's fades were drawn offset).
fn column_gains(layer: &Layer, levels: Option<&Property>, comp_secs: f64) -> [f32; 2] {
    level_gains(levels, layer.layer_time(Tick::from_seconds_f64(comp_secs)))
}

/// The source time (seconds) a layer's sound plays at comp time `t`: its layer time (a reversed
/// layer's runs down), mirrored over its [in, out) span when `back` (the Backwards effect).
fn source_secs(layer: &Layer, back: bool, t: f64) -> f64 {
    let t = if back { layer.in_point.seconds() + layer.out_point.seconds() - t } else { t };
    layer.layer_time(Tick::from_seconds_f64(t)).seconds()
}

/// Draw `layer`'s waveform in `rect` (left channel above right), columns mapped through the
/// timeline's time map and the layer's time mapping, limited to its [in, out) span.
pub(crate) fn draw(p: &Painter, rect: Rect, tm: &TMap, layer: &Layer, s: &Summary, color: Color32) {
    let mid = [rect.min.y + rect.height() * 0.25, rect.min.y + rect.height() * 0.75];
    let half = rect.height() * 0.25 - 1.0;
    // And to what the painter shows: a long clip zoomed in spans far more columns than
    // the panel (each one shapes, every UI frame).
    let vis = rect.intersect(p.clip_rect());
    let x0 = tm.x(layer.in_point.seconds()).max(vis.min.x).floor() as i32;
    let x1 = tm.x(layer.out_point.seconds()).min(vis.max.x).ceil() as i32;
    let n = s.peaks.len() as i64;
    let levels = layer.props.sub("audio").and_then(|g| g.get("levels"));
    let back = effectcraft_engine::render::audio::plays_backwards(layer);
    for c in 0..2 {
        p.line_segment([pos2(x0 as f32, mid[c]), pos2(x1 as f32, mid[c])], Stroke::new(1.0, color.gamma_multiply(0.5)));
    }
    for x in x0..x1 {
        let (ta, tb) = (tm.t(x as f32), tm.t(x as f32 + 1.0));
        let src = |t: f64| source_secs(layer, back, t) * s.bins_per_sec as f64;
        let (ba, bb) = (src(ta).floor() as i64, src(tb).ceil() as i64);
        let (ba, bb) = (ba.min(bb).clamp(0, n), ba.max(bb).max(ba + 1).clamp(0, n));
        if ba >= bb {
            continue;
        }
        let mut agg = [0.0f32; 4];
        for b in &s.peaks[ba as usize..bb as usize] {
            agg[0] = agg[0].min(b[0]);
            agg[1] = agg[1].max(b[1]);
            agg[2] = agg[2].min(b[2]);
            agg[3] = agg[3].max(b[3]);
        }
        let gain = column_gains(layer, levels, (ta + tb) * 0.5);
        for c in 0..2 {
            let (lo, hi) = ((agg[c * 2] * gain[c]).clamp(-1.0, 1.0), (agg[c * 2 + 1] * gain[c]).clamp(-1.0, 1.0));
            let (ya, yb) = (mid[c] - hi * half, mid[c] - lo * half);
            p.line_segment([pos2(x as f32 + 0.5, ya), pos2(x as f32 + 0.5, yb.max(ya + 1.0))], Stroke::new(1.0, color));
        }
    }
}

#[cfg(test)]
mod tests {
    /// Replace Footage keeps the item id: the old file's
    /// summary must not be shown for the new file.
    #[test]
    fn a_summary_is_only_reused_for_the_file_it_was_made_from() {
        let mut m = super::WaveformMap::default();
        let k = (7, 0);
        m.entries.insert(k, Some(std::sync::Arc::new(super::Summary { bins_per_sec: 100, peaks: vec![] })));
        m.sources.insert(k, "old.wav".into());
        assert!(m.cached(k, "old.wav").is_some_and(|s| s.is_some()));
        assert!(m.cached(k, "new.wav").is_none(), "a replaced file is computed again");
    }

    use super::*;
    use effectcraft_engine::project::Value;

    /// A long clip zoomed in draws only the columns the painter shows, not one per
    /// pixel of the whole clip (100k+ shapes every UI frame).
    #[test]
    fn a_long_clip_draws_only_the_visible_columns() {
        let ctx = egui::Context::default();
        let mut s = effectcraft_engine::Session::default();
        s.execute("comp.new", serde_json::json!({"name": "A", "width": 8, "height": 8, "duration": 600})).unwrap();
        s.execute("layer.newSolid", serde_json::json!({"color": "#808080"})).unwrap();
        let mut layer = s.active_comp().unwrap().layers[0].clone();
        layer.in_point = Tick::ZERO;
        layer.out_point = Tick::from_seconds_f64(600.0);
        let s = Summary { bins_per_sec: BINS_PER_SEC, peaks: vec![[-0.5, 0.5, -0.5, 0.5]; 600 * BINS_PER_SEC as usize] };
        // 600 s at 400 px/s: the clip is 240 000 px wide; the panel 500.
        let tm = TMap { x0: 0.0, start: 0.0, pps: 400.0 };
        let clip = Rect::from_min_max(pos2(0.0, 0.0), pos2(240_000.0, 40.0));
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let p = Painter::new(ui.ctx().clone(), egui::LayerId::background(), Rect::from_min_max(pos2(100.0, 0.0), pos2(600.0, 40.0)));
            draw(&p, clip, &tm, &layer, &s, Color32::WHITE);
        });
        out.textures_delta.clear();
        let n = out.shapes.len();
        assert!((500..=1100).contains(&n), "{n} shapes for 500 visible columns");
    }

    /// The waveform shows what the mix plays: a reversed layer's sound runs backwards, and
    /// the Backwards effect mirrors the clip's span (both together play forwards).
    #[test]
    fn waveform_follows_reversed_layers_and_the_backwards_effect() {
        let mut s = effectcraft_engine::Session::default();
        s.execute("comp.new", serde_json::json!({"name": "A", "width": 8, "height": 8, "duration": 10})).unwrap();
        let l = s.execute("layer.newSolid", serde_json::json!({"color": "#808080"})).unwrap()["layer"].as_u64().unwrap();
        let layer = |s: &effectcraft_engine::Session| s.active_comp().unwrap().layers[0].clone();
        assert!(!effectcraft_engine::render::audio::plays_backwards(&layer(&s)));
        let forward = layer(&s);
        assert!(source_secs(&forward, false, 1.0) < source_secs(&forward, false, 2.0));
        s.execute("effect.apply", serde_json::json!({"layers": [l], "effect": "ec.audio.backwards"})).unwrap();
        let back = layer(&s);
        assert!(effectcraft_engine::render::audio::plays_backwards(&back));
        let mirror = back.in_point.seconds() + back.out_point.seconds() - 1.0;
        assert!((source_secs(&back, true, 1.0) - source_secs(&forward, false, mirror)).abs() < 1e-6, "mirrored over the clip");
        assert!(source_secs(&back, true, 1.0) > source_secs(&back, true, 2.0));
        let mut reversed = forward.clone();
        reversed.stretch = -100.0;
        reversed.start_time = Tick::from_seconds_f64(10.0);
        assert!(source_secs(&reversed, false, 1.0) > source_secs(&reversed, false, 2.0), "a reversed layer runs down");
        assert!(source_secs(&reversed, true, 1.0) < source_secs(&reversed, true, 2.0), "reversed and Backwards: forwards");
    }

    #[test]
    fn waveform_follows_audio_levels() {
        let p = Property::new(1, "levels", "Audio Levels", Value::Vec2([-6.0206, -96.0]));
        let g = level_gains(Some(&p), Tick::ZERO);
        assert!((g[0] - 0.5).abs() < 1e-3, "{}", g[0]);
        assert_eq!(g[1], 0.0);
        assert_eq!(level_gains(None, Tick::ZERO), [1.0, 1.0]);
    }

    /// Keyed Audio Levels on a layer that starts at 2 s are read in layer time.
    #[test]
    fn keyed_levels_follow_a_moved_layer() {
        let mut s = effectcraft_engine::Session::default();
        s.execute("comp.new", serde_json::json!({"name": "A", "width": 8, "height": 8, "duration": 10})).unwrap();
        s.execute("layer.newSolid", serde_json::json!({"color": "#808080"})).unwrap();
        let mut layer = s.active_comp().unwrap().layers[0].clone();
        layer.start_time = Tick::from_seconds_f64(2.0);
        let mut p = Property::new(1, "levels", "Audio Levels", Value::Vec2([0.0, 0.0]));
        p.keys = vec![
            effectcraft_engine::project::Keyframe::new(Tick::ZERO, Value::Vec2([-96.0, -96.0])),
            effectcraft_engine::project::Keyframe::new(Tick::from_seconds_f64(1.0), Value::Vec2([0.0, 0.0])),
        ];
        // Comp 2 s is layer 0 s (silent); comp 3 s is layer 1 s (full).
        assert!(column_gains(&layer, Some(&p), 2.0)[0] < 1e-3, "{:?}", column_gains(&layer, Some(&p), 2.0));
        assert!((column_gains(&layer, Some(&p), 3.0)[0] - 1.0).abs() < 1e-3);
    }
}
