//! Layer ▸ Detect Objects… (`detect.run`) and Layer ▸ Add Markers per Detected
//! Class (`detect.addMarkers`).
//!
//! `detect.run` runs a COCO detector (YOLOv9 in the ML worker, `effectcraft_effects::ai_detect`'s
//! detector slot) over a layer's source frames in the background (Window ▸ Progress,
//! cancellable): every comp frame of the layer (or fewer a second: `maxRate`), at most
//! [`MAX_SAMPLES`] frames, in batches of [`BATCH`]. The boxes go into the layer's AI Object
//! Detection effect (added when missing; the Auto Reframe pattern: hidden `Str` parameters with
//! the boxes and the key of the layer they were made from, so `detect.info` tells when the source
//! changed since), and into the layer's analysed Auto Reframe instances (their "Detected Object"
//! subject follows them). Storing is one undo step. A job whose layer changed while it ran is not
//! applied.
//!
//! `detect.addMarkers` puts a layer marker where each class appears (runs of frames with it,
//! short absences bridged), its comment the class; again one undo step, replacing the markers it
//! made before.

use std::collections::{BTreeMap, BTreeSet};

use effectcraft_effects::ai_detect::{self as fx, COCO, DETECT_ID, DETECT_KEY, DETECTIONS, Detections};
use effectcraft_effects::autoreframe;
use effectcraft_keyframe::Value as KV;
use effectcraft_project::{ItemId, LayerId, Marker, Uid};
use effectcraft_raster::Image;
use effectcraft_time::Tick;
use effectcraft_track::reframe::Analysis;
use serde_json::{Value, json};

// The pure parts live in `effectcraft-cuts` (re-exported: callers name them here).
pub use effectcraft_cuts::detect::{
    BATCH, DETECT_SIDE, DetectPlan, MARKER_PREFIX, MAX_SAMPLES, appearances, detector_frame, layer_detections, objects_into, sample_times,
};
use effectcraft_cuts::detect::{above_reframe, detect_group, is_reframe, set_str, str_of};

use super::scene_detect::LayerFrames;
use super::{CommandSpec, b_p, bad, has_layers, layer_p, str_p};
use crate::jobs::Apply;
use crate::{EngineError, Result, Session, query};

const RUN: &str = "detect.run";
const MARKERS: &str = "detect.addMarkers";

/// `img` (any size; layer pixel `p` at image pixel `p + offset`, as
/// `crate::tracking::source_frame` gives it) on a `w × h` canvas of layer pixels.
fn on_canvas(img: &Image, offset: [f64; 2], w: u32, h: u32) -> Image {
    if img.width == w && img.height == h && offset == [0.0, 0.0] {
        return img.clone();
    }
    let mut out = Image::new(w, h);
    let (ox, oy) = (offset[0].round() as i64, offset[1].round() as i64);
    for y in 0..h {
        for x in 0..w {
            let p = img.get(x as i64 + ox, y as i64 + oy);
            out.set(x, y, p);
        }
    }
    out
}

/// Run a plan: the boxes of every sampled frame.
pub(crate) fn run_plan(plan: &DetectPlan, lf: &LayerFrames, progress: &mut dyn FnMut(u64, u64) -> bool) -> std::result::Result<Detections, String> {
    let det = fx::detector().ok_or("object detection needs the AI runtime (Help ▸ AI Add-ons)")?;
    let rate = plan.rate();
    let mut out = Detections { rate, w: plan.width, h: plan.height, model: plan.model.clone(), frames: BTreeMap::new() };
    let n = plan.times.len();
    let r = lf.with(|get| {
        for (k, chunk) in plan.times.chunks(BATCH).enumerate() {
            let mut frames: Vec<Image> = Vec::with_capacity(chunk.len());
            for t in chunk {
                let (img, off) = get(*t).ok_or_else(|| format!("no frame of the layer at {:.3} s", t.seconds()))?;
                frames.push(detector_frame(on_canvas(&img, off, plan.width, plan.height)));
            }
            let refs: Vec<&Image> = frames.iter().collect();
            let boxes = det
                .detect(&plan.model, plan.confidence, &refs)
                .ok_or_else(|| format!("the detector {} failed (a missing model: Help ▸ AI Add-ons ▸ Object finder)", plan.model))?;
            if boxes.len() != frames.len() {
                return Err("the detector answered the wrong number of frames".to_string());
            }
            for (j, objs) in boxes.into_iter().enumerate() {
                let Some(lt) = plan.layer_times.get(k * BATCH + j) else { continue };
                out.frames.insert(out.index(*lt), objs);
            }
            let done = ((k + 1) * BATCH).min(n);
            if !progress(done as u64, n as u64) {
                return Err(crate::render_queue::CANCELLED.into());
            }
        }
        Ok(())
    });
    match r {
        Some(r) => r.map(|()| out),
        None => Err("the layer is gone".into()),
    }
}

/// Store `d` in the layer's AI Object Detection effect (added when missing) and its analysed
/// Auto Reframe instances: one undo step. `made_from`: the layer's key when the run started.
pub fn store(s: &mut Session, cid: ItemId, lid: LayerId, d: &Detections, made_from: String) -> Result<Value> {
    let (now, existing, feeds_reframe) = {
        let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
        let l = comp.layer(lid).ok_or_else(|| bad(RUN, "the layer is gone"))?;
        let feeds_reframe = l.effects().is_some_and(|f| f.groups().any(is_reframe));
        (super::reframe::key(&s.project, cid, l), detect_group(l).map(|g| g.uid), feeds_reframe)
    };
    if now != made_from {
        return Err(bad(RUN, "the layer's source or timing changed while it was analysed: run Detect Objects again"));
    }
    let snap = s.project.clone();
    let history = s.history.clone();
    let uid: Uid = match existing {
        Some(u) => u,
        None => {
            let r = s.execute("effect.apply", json!({"comp": cid.0, "layers": [lid.0], "effect": DETECT_ID}))?;
            r["effects"].get(0).and_then(Value::as_u64).ok_or_else(|| EngineError::Other("the effect could not be applied".into()))?
        }
    };
    // On a layer with Auto Reframe the boxes are there to feed it: a new AI Object
    // Detection effect is added switched off, so its boxes and labels don't draw over the
    // reframed picture (switch it on to see them).
    let hide = existing.is_none() && feeds_reframe;
    let text = d.encode();
    // What is stored (bounded: see `Detections::encode`) is what Auto
    // Reframe gets and what the reply counts.
    let stored = fx::parse_cached(&text).ok_or_else(|| EngineError::Other("the boxes could not be stored".into()))?;
    let model = fx::MODELS.iter().position(|(m, _)| *m == d.model).unwrap_or(0) as u32;
    let mut reframed = 0usize;
    let mut shown = !hide;
    s.edit("Detect Objects", None, |proj, _| {
        let l = super::layer_mut(proj, cid, lid)?;
        above_reframe(l, uid);
        let g = l.props.find_group_mut(uid).ok_or_else(|| EngineError::Other("the AI Object Detection effect was removed".into()))?;
        set_str(g, DETECTIONS, text);
        set_str(g, DETECT_KEY, made_from.clone());
        if hide {
            g.enabled = false;
        }
        // The reply says whether the boxes show (an effect switched off
        // by hand stays off).
        shown = g.enabled;
        if let Some(p) = g.prop_mut("model") {
            p.value = KV::Enum(model);
        }
        // Auto Reframe's "Detected Object" subject follows the new boxes.
        let ids: Vec<Uid> = l.effects().map(|f| f.groups().filter(|g| is_reframe(g)).map(|g| g.uid).collect()).unwrap_or_default();
        for u in ids {
            let Some(g) = l.props.find_group_mut(u) else { continue };
            let Some(mut a) = Analysis::from_json(&str_of(g, autoreframe::ANALYSIS)) else { continue };
            objects_into(&mut a, &stored);
            set_str(g, autoreframe::ANALYSIS, a.to_json());
            reframed += 1;
        }
        Ok(())
    })?;
    s.fold_undo("Detect Objects", &snap, history);
    let found: usize = d.frames.values().map(Vec::len).sum();
    let boxes: usize = stored.frames.values().map(Vec::len).sum();
    Ok(json!({
        "layer": lid.0,
        "effect": uid,
        "frames": stored.frames.len(),
        "boxes": boxes,
        "dropped": found - boxes.min(found),
        "model": d.model,
        "reframes": reframed,
        "shown": shown
    }))
}

fn run(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, lid) = layer_p(s, p, RUN)?;
    let model = str_p(p, "model").unwrap_or(effectcraft_ml_protocol::DEFAULT_DETECT_MODEL).to_string();
    if !effectcraft_ml_protocol::DETECT_MODELS.contains(&model.as_str()) {
        return Err(bad(RUN, format!("unknown detection model \"{model}\" (known: {})", effectcraft_ml_protocol::DETECT_MODELS.join(", "))));
    }
    let confidence = p.get("confidence").and_then(Value::as_f64).unwrap_or(f64::from(effectcraft_ml_protocol::DEFAULT_CONFIDENCE));
    if !(0.0..=1.0).contains(&confidence) {
        return Err(bad(RUN, "confidence: 0..1"));
    }
    let max_rate = p.get("maxRate").and_then(Value::as_f64).unwrap_or(0.0);
    if !max_rate.is_finite() || max_rate < 0.0 {
        return Err(bad(RUN, "maxRate: frames a second, 0 = every frame"));
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?.clone();
    let layer = comp.layer(lid).ok_or(EngineError::NoComp)?.clone();
    if !layer.source.is_av() || layer.source.item().is_none() {
        return Err(bad(RUN, "Detect Objects needs a footage, solid or precomp layer"));
    }
    if layer.stretch < 0.0 {
        return Err(bad(RUN, "the layer plays in reverse: Time-Reverse it back first"));
    }
    let size = crate::roto::layer_size(&s.project, &comp, &layer);
    let (w, h) = (size[0].round().max(0.0) as u32, size[1].round().max(0.0) as u32);
    if w == 0 || h == 0 {
        return Err(bad(RUN, "the layer has no pixels"));
    }
    if fx::detector().is_none() {
        return Err(bad(RUN, "object detection needs the AI runtime, which isn't available here"));
    }
    let times = sample_times(&comp, &layer, str_p(p, "range").unwrap_or("entire"), max_rate).map_err(|e| bad(RUN, e))?;
    let layer_times = times.iter().map(|t| layer.layer_time(*t).seconds()).collect();
    let plan = DetectPlan { comp: cid, layer: lid, width: w, height: h, times, layer_times, model, confidence: confidence as f32 };
    let made_from = super::reframe::key(&s.project, cid, &layer);
    let wait = b_p(p, "wait").unwrap_or(false);
    let lf = LayerFrames::new(s, cid, lid);
    let label = format!("Detect Objects: {}", layer.name);
    s.spawn_task("detect", label, wait, move |ctl| {
        ctl.message("Detecting objects".to_string());
        let d = run_plan(&plan, &lf, &mut |done, total| ctl.progress(done, total))?;
        let apply: Apply = Box::new(move |s: &mut Session| store(s, cid, lid, &d, made_from));
        Ok(apply)
    })
}

fn add_markers(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, lid) = layer_p(s, p, MARKERS)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let l = comp.layer(lid).ok_or(EngineError::NoComp)?;
    let d = layer_detections(l).ok_or_else(|| bad(MARKERS, "no detections on this layer: run AI > Detect Objects first"))?;
    let min = p.get("minScore").and_then(Value::as_f64).unwrap_or(0.5).clamp(0.0, 1.0) as f32;
    let gap = p.get("gap").and_then(Value::as_f64).unwrap_or(0.5).clamp(0.0, 3600.0);
    let classes: BTreeSet<u16> = match p.get("classes") {
        Some(Value::Array(v)) => {
            let mut out = BTreeSet::new();
            for c in v {
                let i = match c {
                    Value::String(n) => fx::class_index(n),
                    Value::Number(n) => n.as_u64().filter(|i| (*i as usize) < COCO.len()).map(|i| i as u16),
                    _ => None,
                };
                out.insert(i.ok_or_else(|| bad(MARKERS, format!("unknown class {c} (COCO names: person, car, dog…)")))?);
            }
            out
        }
        Some(_) => return Err(bad(MARKERS, "classes: an array of COCO class names")),
        None => d.frames.values().flatten().filter(|o| o.s >= min).map(|o| o.c).collect(),
    };
    // Layer ▸ Markers ▸ Lock Markers is respected.
    if l.markers_locked {
        return Err(bad(MARKERS, "the layer's markers are locked (Clip > Markers > Lock Markers)"));
    }
    let mut marks: Vec<Marker> = vec![];
    for c in &classes {
        let name = COCO.get(*c as usize).copied().unwrap_or("?");
        for (a, b) in appearances(&d, *c, min, gap) {
            let (ta, tb) = (Tick::from_seconds_f64(a), Tick::from_seconds_f64(b));
            // A marker's time is layer time but its duration is comp time
            // (the Timeline draws it from the marker's comp time): a stretched layer's run.
            let duration = (l.comp_time(tb) - l.comp_time(ta)).max(Tick::ZERO);
            marks.push(Marker { time: ta, duration, comment: format!("{MARKER_PREFIX}{name}"), ..Default::default() });
        }
    }
    let n = marks.len();
    s.edit("Add Markers per Detected Class", None, |proj, _| {
        let l = super::layer_mut(proj, cid, lid)?;
        l.markers.retain(|m| !m.comment.starts_with(MARKER_PREFIX));
        l.markers.extend(marks);
        l.markers.sort_by_key(|m| m.time);
        Ok(())
    })?;
    let names: Vec<&str> = classes.iter().filter_map(|c| COCO.get(*c as usize).copied()).collect();
    Ok(json!({"layer": lid.0, "markers": n, "classes": names}))
}

/// `detect.info`: a layer's detections (Effect Controls and agents read it).
fn info(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, lid) = layer_p(s, p, "detect.info")?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let l = comp.layer(lid).ok_or(EngineError::NoComp)?;
    let running = s.jobs().into_iter().find(|j| j.kind == "detect" && j.running).map(|j| j.fraction.unwrap_or(0.0));
    let mut out = json!({"layer": lid.0, "running": running.is_some(), "progress": running, "available": fx::detector().is_some()});
    let Some(g) = detect_group(l) else {
        out["analyzed"] = json!(false);
        return Ok(out);
    };
    out["effect"] = json!(g.uid);
    match fx::parse_cached(&str_of(g, DETECTIONS)) {
        Some(d) => {
            let mut per: BTreeMap<&str, usize> = BTreeMap::new();
            for objs in d.frames.values() {
                let seen: BTreeSet<u16> = objs.iter().map(|o| o.c).collect();
                for c in seen {
                    *per.entry(COCO.get(c as usize).copied().unwrap_or("?")).or_default() += 1;
                }
            }
            out["analyzed"] = json!(true);
            out["frames"] = json!(d.frames.len());
            out["boxes"] = json!(d.frames.values().map(Vec::len).sum::<usize>());
            out["model"] = json!(d.model);
            out["rate"] = json!(d.rate);
            out["framesWithClass"] = json!(per);
            out["stale"] = json!(str_of(g, DETECT_KEY) != super::reframe::key(&s.project, cid, l));
        }
        None => out["analyzed"] = json!(false),
    }
    Ok(out)
}

fn has_detections(s: &Session) -> std::result::Result<(), String> {
    has_layers(s)?;
    let c = s.active_comp().ok_or("no sequence or composition is open")?;
    let any = s.state.selected_layers.iter().filter_map(|id| c.layer(*id)).any(|l| detect_group(l).is_some());
    if any { Ok(()) } else { Err("the selected layer has no detections (AI > Detect Objects…)".into()) }
}

pub(crate) fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: RUN,
            label: "Detect Objects...",
            menu: &["AI"],
            shortcut: None,
            alt_shortcuts: &[],
            params: "{layer?, model?: yolov9-s, confidence?: 0..1 (0.25), range?: entire|workArea, maxRate?: frames a second (0 = every frame), wait?: bool}",
            enabled: has_layers,
            run,
            journal: true,
        },
        CommandSpec {
            id: MARKERS,
            label: "Add Markers per Detected Class",
            menu: &["AI"],
            shortcut: None,
            alt_shortcuts: &[],
            params: "{layer?, classes?: [COCO names], minScore?: 0..1 (0.5), gap?: seconds bridged (0.5)}",
            enabled: has_detections,
            run: add_markers,
            journal: true,
        },
        query!("detect.info", "Detected Objects Info", "{comp?, layer?}", info),
    ]
}
