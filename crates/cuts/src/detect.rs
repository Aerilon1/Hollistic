//! The pure parts of Layer ▸ Detect Objects (moved out of
//! `effectcraft-engine`'s `commands/detect.rs`, which keeps the specs, the detector run and the
//! `Session` code): the run's plan and sampling, and the readers of the boxes stored on a layer.

use std::collections::BTreeMap;
use std::sync::Arc;

use effectcraft_effects::ai_detect::{self as fx, DETECT_ID, DETECTIONS, Detections};
use effectcraft_effects::autoreframe;
use effectcraft_keyframe::Value as KV;
use effectcraft_project::{GroupKind, ItemId, Layer, LayerId, PropGroup, Uid};
use effectcraft_raster::Image;
use effectcraft_time::Tick;
use effectcraft_track::reframe::{Analysis, ObjDet};

/// Frames per detector request.
pub const BATCH: usize = 16;
/// The most frames one run analyses (longer layers are sampled more sparsely).
pub const MAX_SAMPLES: usize = 20_000;
/// The comment prefix of the markers `detect.addMarkers` makes.
pub const MARKER_PREFIX: &str = "Detected: ";

pub fn is_detect(g: &PropGroup) -> bool {
    matches!(&g.kind, GroupKind::Effect { effect } if effect == DETECT_ID)
}

pub fn is_reframe(g: &PropGroup) -> bool {
    matches!(&g.kind, GroupKind::Effect { effect } if effect == autoreframe::ID)
}

pub fn str_of(g: &PropGroup, m: &str) -> String {
    match g.get(m).map(|p| &p.value) {
        Some(KV::Str(s)) => s.clone(),
        _ => String::new(),
    }
}

pub fn set_str(g: &mut PropGroup, m: &str, v: String) {
    if let Some(p) = g.get_mut(m) {
        p.value = KV::Str(v);
        p.keys.clear();
    }
}

/// The layer's AI Object Detection instance (the first).
pub fn detect_group(l: &Layer) -> Option<&PropGroup> {
    l.effects()?.groups().find(|g| is_detect(g))
}

/// The boxes stored on layer `l` (its first AI Object Detection instance).
pub fn layer_detections(l: &Layer) -> Option<Arc<Detections>> {
    fx::parse_cached(&str_of(detect_group(l)?, DETECTIONS))
}

/// `d`'s boxes as the objects of each frame of an Auto Reframe analysis (by layer time).
/// Only the largest box of each class (all the "Detected Object" subject
/// reads; the same box `track::reframe`'s pick would choose), so the analysis stays small.
pub fn objects_into(a: &mut Analysis, d: &Detections) {
    // The nearest detected frame (within one step) of the same shot: a box from the other
    // side of a cut started the new shot's window on the old shot's subject.
    let cuts = a.cuts.clone();
    let shot = |x: f64| cuts.iter().filter(|c| **c <= x + 1e-9).count();
    for f in &mut a.frames {
        let mut ks: Vec<i64> = if f.t.is_finite() {
            let i = d.index(f.t);
            vec![i, i.saturating_sub(1), i.saturating_add(1)]
        } else {
            vec![]
        };
        ks.sort_by(|x, y| (d.time(*x) - f.t).abs().total_cmp(&(d.time(*y) - f.t).abs()));
        let objs = ks.iter().filter(|k| shot(d.time(**k)) == shot(f.t)).find_map(|k| d.frames.get(k)).map_or(&[][..], Vec::as_slice);
        let mut best: BTreeMap<u16, fx::Obj> = BTreeMap::new();
        for o in objs {
            match best.get(&o.c) {
                // `max_by` keeps the last of equal areas: so does this.
                Some(b) if o.area() < b.area() => {}
                _ => {
                    best.insert(o.c, *o);
                }
            }
        }
        f.objects = best.into_values().map(|o| ObjDet { b: o.b, s: o.s, c: o.c }).collect();
    }
}

/// A detection run, detached from the session.
#[derive(Clone, Debug, PartialEq)]
pub struct DetectPlan {
    pub comp: ItemId,
    pub layer: LayerId,
    /// The layer's size (boxes are normalised to it).
    pub width: u32,
    pub height: u32,
    /// Comp times of the frames and their layer times (seconds).
    pub times: Vec<Tick>,
    pub layer_times: Vec<f64>,
    pub model: String,
    pub confidence: f32,
}

impl DetectPlan {
    /// Frames per second of layer time between samples.
    pub fn rate(&self) -> f64 {
        let d = match self.layer_times.as_slice() {
            [a, b, ..] => (b - a).abs(),
            _ => 0.0,
        };
        // Within what the stored text allows.
        if d > 1e-9 { (1.0 / d).clamp(fx::MIN_RATE, fx::MAX_RATE) } else { 30.0 }
    }
}

/// The longest side of the frames sent to the detector. The models see a
/// 640 square; a batch of 4K or 8K frames at full size would hold gigabytes (16 float RGBA frames
/// plus their float16 copy) for nothing. Boxes are normalised to the frame, so they don't move.
pub const DETECT_SIDE: u32 = 1920;

/// `img` shrunk (box pre-filter) to at most [`DETECT_SIDE`] on its longest side.
pub fn detector_frame(img: Image) -> Image {
    let long = img.width.max(img.height);
    if long <= DETECT_SIDE {
        return img;
    }
    let k = DETECT_SIDE as f64 / long as f64;
    let (w, h) = (((img.width as f64 * k).round() as u32).max(1), ((img.height as f64 * k).round() as u32).max(1));
    effectcraft_raster::resample(&img, w, h)
}

/// Move AI Object Detection instance `uid` above the layer's first Auto Reframe
/// (as `effect.apply` now places it): its boxes are in the source's place, and Auto Reframe
/// shifts the picture, so an instance after it drew its boxes away from the subject. An
/// instance from before this fix moves on the next Detect Objects run.
pub fn above_reframe(l: &mut Layer, uid: Uid) {
    let Some(fx) = l.props.sub_mut("effects") else { return };
    let pos = |fx: &PropGroup, f: &dyn Fn(&PropGroup) -> bool| fx.children.iter().position(|c| c.as_group().is_some_and(f));
    let (Some(at), Some(r)) = (pos(fx, &|g| g.uid == uid), pos(fx, &is_reframe)) else { return };
    if at > r {
        let g = fx.children.remove(at);
        fx.children.insert(r, g);
    }
}

/// The comp times to analyse: every `step`-th comp frame of the layer's In to Out (or the work
/// area), at most [`MAX_SAMPLES`].
pub fn sample_times(comp: &effectcraft_project::Comp, l: &Layer, range: &str, max_rate: f64) -> std::result::Result<Vec<Tick>, String> {
    let fr = comp.frame_rate;
    let (a, b) = match range {
        "entire" | "layer" => (l.in_point, l.out_point),
        "workArea" => (comp.work_area.0.max(l.in_point), comp.work_area.1.min(l.out_point)),
        o => return Err(format!("range \"{o}\": entire|workArea")),
    };
    let (a, b) = (a.max(Tick::ZERO), b.min(comp.duration));
    if b <= a {
        return Err("the range doesn't overlap the layer".into());
    }
    let (fa, fb) = (fr.frame_at(fr.snap_nearest(a)), fr.frame_at(b - Tick(1)));
    let fps = fr.as_f64().max(1.0);
    let mut step = if max_rate > 0.0 { (fps / max_rate).ceil().max(1.0) as i64 } else { 1 };
    let count = (fb - fa + 1).max(0);
    // The samples are `ceil(count / step)`.
    while (count + step - 1) / step > MAX_SAMPLES as i64 {
        step += 1;
    }
    Ok((fa..=fb).step_by(step.max(1) as usize).map(|f| fr.tick_of(f)).collect())
}

/// Runs of layer-time frames (`(start, end)` seconds) where class `c` appears with at least
/// `min` score, absences of up to `gap` seconds bridged.
pub fn appearances(d: &Detections, c: u16, min: f32, gap: f64) -> Vec<(f64, f64)> {
    let step = 1.0 / d.rate.max(1e-9);
    let mut runs: Vec<(f64, f64)> = vec![];
    for (i, objs) in &d.frames {
        if !objs.iter().any(|o| o.c == c && o.s >= min) {
            continue;
        }
        let t = d.time(*i);
        match runs.last_mut() {
            Some(r) if t - r.1 <= gap + step * 1.01 => r.1 = t,
            _ => runs.push((t, t)),
        }
    }
    runs.into_iter().map(|(a, b)| (a, b + step)).collect()
}
