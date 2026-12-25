//! The AI retime workflow (the frame engine, an optical-flow retimer and a motion-blur plug-in, built into Hollistic).
//!
//! - `footage.removeDeadFrames` / `footage.restoreDeadFrames`: Interpret Footage ▸ Remove Dead
//!   Frames. A background job decodes the video and keeps one frame per drawing
//!   (`effectcraft_raster::dedup`, SSIM or MSE like the frame engine's `--dedup`); the footage
//!   then plays only those frames ([`effectcraft_project::DedupMap`]). Nothing is baked into
//!   keyframes, so the time-remap curve stays two keys.
//! - `keys.easePreset`: a cubic-bezier ease (easings.net, Material, Fluent, or any
//!   `cubic-bezier(x1, y1, x2, y2)`) applied to each consecutive pair of selected keys, converted
//!   to temporal ease exactly like the frame engine's graph editor.

use effectcraft_color::Label;
use effectcraft_project::{Comp, DedupMap, Footage, FootageKind, FrameBlend, ItemId, ItemKind, LayerId, LayerSource, Project};
use effectcraft_raster::dedup::{self, Method};
use effectcraft_retime::dead_frames::{self, KEPT_SUFFIX, KeptCopy, METHODS, frame_count, map_report, same_file, set_maps};
use effectcraft_retime::ease::{ease_segment, ease_spec};
use effectcraft_time::Tick;
use serde_json::{Value, json};

// The logic moved to `effectcraft_retime`; the names callers and tests use stay here.
pub use effectcraft_retime::dead_frames::{Detect, FILL_GAPS_NOTE, drawing_step};
pub use effectcraft_retime::ease::{PRESETS, bezier_eases, parse_bezier};

use super::{CommandSpec, b_p, bad, f_p, has_keys, has_layers, layers_p, str_p};
use crate::jobs::Apply;
use crate::{EngineError, Result, Session, cmd};

// ---------------------------------------------------------------- dead frames

/// Video footage the command acts on: `item`/`items`, else the selected footage in the Project
/// panel, else the sources of the selected layers.
fn video_items(s: &Session, p: &Value) -> Vec<ItemId> {
    let explicit: Vec<ItemId> = match p.get("items").or(p.get("item")) {
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).map(ItemId).collect(),
        Some(Value::Number(n)) => n.as_u64().map(ItemId).into_iter().collect(),
        _ => vec![],
    };
    let mut v = if !explicit.is_empty() {
        explicit
    } else {
        let mut sel: Vec<ItemId> = s.state.project_selection.clone();
        if !sel.iter().any(|i| is_video(&s.project, *i))
            && let Some(c) = s.active_comp()
        {
            sel = s.state.selected_layers.iter().filter_map(|l| c.layer(*l)).filter_map(|l| l.source.item()).collect();
        }
        sel
    };
    v.retain(|i| is_video(&s.project, *i));
    v.dedup();
    v
}

fn is_video(p: &Project, i: ItemId) -> bool {
    matches!(p.item(i).map(|x| &x.kind), Some(ItemKind::Footage(f)) if f.has_video && matches!(f.kind, FootageKind::Video | FootageKind::Sequence))
}

fn has_video_selection(s: &Session) -> std::result::Result<(), String> {
    if video_items(s, &Value::Null).is_empty() { Err("select video footage (or a layer of it)".into()) } else { Ok(()) }
}

/// Decode every frame of `f` and keep one per drawing. `progress(done, total)` returns false to
/// cancel.
pub fn analyse(
    footage: &dyn effectcraft_render::FootageSource,
    item: ItemId,
    f: &Footage,
    detect: Detect,
    sensitivity: f32,
    progress: &dyn Fn(u64, u64) -> bool,
) -> std::result::Result<DedupMap, String> {
    let mut real = f.clone();
    real.dedup = None;
    let n = frame_count(&real).max(0);
    let rate = real.frame_rate;
    // The similarity and cadence analyses live in `effectcraft_retime`, over this
    // frame source.
    let frame = |i: i64| footage.frame(item, &real, rate.tick_of(i));
    let method = match detect {
        Detect::Similar(m) => m,
        // Animation on twos / threes, kept at its timing.
        Detect::Cadence(step) => return dead_frames::analyse_cadence(&frame, &real.path, n, step, progress),
    };
    // FlowNetS runs in the ML worker, in batches.
    if method.needs_model() {
        return analyse_flow(footage, item, &real, n, sensitivity, progress);
    }
    dead_frames::analyse_similar(&frame, &real.path, n, method, sensitivity, progress)
}

/// The long side of the frames FlowNetS compares (its flow is measured at this size
/// and scaled to the file's: the threshold `s/100` is in the file's pixels ÷ 20, FlowNetS's units).
pub const FLOW_SIDE: u32 = 512;
/// Frames per `dedup` request.
const FLOW_BATCH: usize = 16;

/// Remove Dead Frames with FlowNetS ([`Method::FlowNetS`]): each frame against the
/// last one kept, in the ML worker ([`effectcraft_render::ai::FrameAnalyser::motion_dedup`]).
fn analyse_flow(
    footage: &dyn effectcraft_render::FootageSource,
    item: ItemId,
    real: &Footage,
    n: i64,
    sensitivity: f32,
    progress: &dyn Fn(u64, u64) -> bool,
) -> std::result::Result<DedupMap, String> {
    let an = effectcraft_render::ai::analyser().ok_or("FlowNetS needs the AI runtime (the desktop app or the CLI)")?;
    let mut kept: Vec<u32> = vec![];
    let mut reference: Option<effectcraft_raster::Image> = None;
    let mut batch: Vec<(u32, effectcraft_raster::Image)> = vec![];
    let mut threshold = dedup::flownets_threshold(sensitivity);
    let flush = |batch: &mut Vec<(u32, effectcraft_raster::Image)>, reference: &mut Option<effectcraft_raster::Image>, kept: &mut Vec<u32>, threshold: f32| {
        let Some(r) = reference.clone() else { return Ok(()) };
        if batch.is_empty() {
            return Ok(());
        }
        let mut frames = vec![r];
        frames.extend(batch.iter().map(|(_, img)| img.clone()));
        let (k, _) = an.motion_dedup(Some("flownets"), &frames, threshold)?;
        for i in k {
            if let Some((idx, img)) = i.checked_sub(1).and_then(|j| batch.get(j)) {
                kept.push(*idx);
                *reference = Some(img.clone());
            }
        }
        batch.clear();
        Ok::<(), String>(())
    };
    for i in 0..n {
        let Some(img) = footage.frame(item, real, real.frame_rate.tick_of(i)) else { continue };
        let long = img.width.max(img.height).max(1);
        let k = (f64::from(FLOW_SIDE) / f64::from(long)).min(1.0);
        let (w, h) = (((f64::from(img.width) * k).round() as u32).max(8), ((f64::from(img.height) * k).round() as u32).max(8));
        let small = if (w, h) == (img.width, img.height) { (*img).clone() } else { effectcraft_raster::resample(&img, w, h) };
        if reference.is_none() {
            // The flow is measured at the working size: scale the file-pixel threshold.
            threshold = dedup::flownets_threshold(sensitivity) * (w as f32 / img.width.max(1) as f32);
            kept.push(i as u32);
            reference = Some(small);
            continue;
        }
        batch.push((i as u32, small));
        if batch.len() >= FLOW_BATCH {
            flush(&mut batch, &mut reference, &mut kept, threshold)?;
        }
        if i % 4 == 3 && !progress(i as u64 + 1, n as u64) {
            return Err(crate::render_queue::CANCELLED.to_string());
        }
    }
    flush(&mut batch, &mut reference, &mut kept, threshold)?;
    if kept.is_empty() {
        return Err(format!("{}: no frames could be decoded", real.path));
    }
    Ok(DedupMap { kept, total: n as u32, method: Method::FlowNetS.name().into(), sensitivity, timed: false, packed_from: None })
}

// ---------------------------------------------------------------- cadence

/// The cadence code lives in `effectcraft_raster::cadence` (Flow Retime's drawings
/// analysis in the renderer uses it too); re-exported for this module's callers and tests.
pub use effectcraft_raster::cadence::{CADENCE_STEPS, anchored, cadence_kept, cadence_window};

/// The file frames (first, last) the layers of `item` show, in to out point through
/// their Time Remap: the layers given (`layers` / `layer`), else the selected layers.
fn layer_ranges(s: &Session, p: &Value, item: ItemId, f: &Footage) -> Vec<(i64, i64)> {
    let Ok((cid, layers)) = layers_p(s, p) else { return vec![] };
    let Some(comp) = s.project.comp(cid) else { return vec![] };
    let fps = f.frame_rate.as_f64();
    if fps <= 0.0 {
        return vec![];
    }
    let fd = comp.frame_duration();
    let mut out: Vec<(i64, i64)> = layers
        .iter()
        .filter_map(|l| comp.layer(*l))
        .filter(|l| l.source.item() == Some(item))
        .filter_map(|l| {
            let frame = |t: Tick| {
                let ctx = effectcraft_render::EvalCtx {
                    project: &s.project,
                    comp_id: cid,
                    comp,
                    time: t,
                    expr: s.expr.as_deref(),
                    footage: None,
                    property_overrides: &[],
                    media_overrides: &[],
                    reads: None,
                };
                (ctx.source_time(l).seconds() * fps + 1e-6).floor() as i64
            };
            let (a, b) = (frame(l.in_point.max(Tick::ZERO)), frame((l.out_point.min(comp.duration) - fd).max(l.in_point)));
            (a.max(b) >= 0).then(|| (a.min(b).max(0), a.max(b)))
        })
        .collect();
    out.sort_unstable();
    out
}

fn remove_dead_frames(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "footage.removeDeadFrames";
    let items = video_items(s, p);
    if items.is_empty() {
        return Err(bad(c, "select video footage (or a layer of it)"));
    }
    // A kept-frames copy is interpreted at its drawing rate, which a new map would keep.
    if let Some(i) = items
        .iter()
        .find(|i| matches!(s.project.item(**i).map(|x| &x.kind), Some(ItemKind::Footage(f)) if f.dedup.as_ref().is_some_and(|m| m.packed_from.is_some())))
    {
        let name = s.project.item(*i).map(|x| x.name.clone()).unwrap_or_default();
        return Err(bad(c, format!("“{name}” is a kept-frames copy: Remove Dead Frames on the original (or Restore Dead Frames on the copy first)")));
    }
    let method = Detect::parse(str_p(p, "method").unwrap_or(dedup::NEW_RUN_METHOD), f_p(p, "step")).ok_or_else(|| bad(c, METHODS))?;
    // The default depends on the method (FlowNetS 20).
    let sens = f_p(p, "sensitivity").map_or(method.default_sensitivity(), |v| v as f32).clamp(0.0, 100.0);
    // Keep the file's timing (a cadence always does).
    let timed = b_p(p, "keepTiming").unwrap_or(false);
    let jobs: Vec<(ItemId, Footage)> = items
        .iter()
        .filter_map(|i| match s.project.item(*i).map(|x| &x.kind) {
            Some(ItemKind::Footage(f)) => Some((*i, f.clone())),
            _ => None,
        })
        .collect();
    // A set step counts from the first frame of each layer of the footage (the layers
    // given, else the selected ones): a shot starts on a drawing.
    let ranges: Vec<Vec<(i64, i64)>> = match method {
        Detect::Cadence(Some(_)) => jobs.iter().map(|(i, f)| layer_ranges(s, p, *i, f)).collect(),
        _ => vec![],
    };
    let name = s.project.item(items[0]).map(|i| i.name.clone()).unwrap_or_default();
    let footage = s.footage.clone();
    s.spawn_task("dedup", format!("Remove Dead Frames: {name}"), b_p(p, "wait").unwrap_or(false), move |ctl| {
        let mut maps = vec![];
        for (k, (item, f)) in jobs.iter().enumerate() {
            let mut m = analyse(footage.as_ref(), *item, f, method, sens, &|d, t| ctl.progress(k as u64 * t + d, jobs.len() as u64 * t))?;
            if let (Detect::Cadence(Some(step)), Some(r)) = (method, ranges.get(k)) {
                m.kept = anchored(&m.kept, m.total, step, r);
            }
            m.timed |= timed;
            maps.push((*item, Some(m)));
        }
        let apply: Apply = Box::new(move |s: &mut Session| {
            let maps: Vec<(ItemId, Option<DedupMap>)> =
                maps.into_iter().filter(|(i, _)| jobs.iter().any(|(j, f)| j == i && same_file(&s.project, *i, f))).collect();
            if maps.is_empty() {
                return Err(bad(c, "the footage changed while it was analysed: run Remove Dead Frames again"));
            }
            let past = s.edit("Remove Dead Frames", None, |proj, _| Ok(set_maps(proj, &maps)))?;
            let report: Vec<Value> = maps.iter().filter_map(|(i, m)| m.as_ref().map(|m| map_report(*i, m))).collect();
            if past > 0 {
                s.toast(format!("{past} layer(s) extend past the shortened clip (their audio is unchanged)"));
            }
            let mut out = json!({"items": report, "layersPastEnd": past});
            // Where the frames between the kept drawings come from.
            if maps.iter().any(|(_, m)| m.as_ref().is_some_and(|m| m.timed)) {
                out["note"] = json!(FILL_GAPS_NOTE);
            }
            Ok(out)
        });
        Ok(apply)
    })
}

fn restore_dead_frames(s: &mut Session, p: &Value) -> Result<Value> {
    let items: Vec<ItemId> =
        video_items(s, p).into_iter().filter(|i| matches!(s.project.item(*i).map(|x| &x.kind), Some(ItemKind::Footage(f)) if f.dedup.is_some())).collect();
    if items.is_empty() {
        return Err(bad("footage.restoreDeadFrames", "the selected footage has no dead frames removed"));
    }
    let maps: Vec<(ItemId, Option<DedupMap>)> = items.iter().map(|i| (*i, None)).collect();
    s.edit("Restore Dead Frames", None, |proj, _| Ok(set_maps(proj, &maps)))?;
    Ok(json!({"items": items.iter().map(|i| i.0).collect::<Vec<_>>()}))
}

// ---------------------------------------------------------------- ease presets

/// `linear` → `None` (true linear keys), else the bezier.
fn ease_param(c: &str, v: &str) -> Result<Option<[f64; 4]>> {
    ease_spec(v).map_err(|m| bad(c, m))
}

fn ease_preset(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "keys.easePreset";
    let spec = match (p.get("bezier"), str_p(p, "preset")) {
        (Some(Value::Array(a)), _) => {
            let v: Vec<f64> = a.iter().filter_map(Value::as_f64).collect();
            Some(<[f64; 4]>::try_from(v).map_err(|_| bad(c, "bezier: [x1, y1, x2, y2]"))?)
        }
        (Some(Value::String(t)), _) if !t.trim().is_empty() => ease_param(c, t)?,
        (_, Some(name)) => ease_param(c, name)?,
        _ => return Err(bad(c, "missing `preset` or `bezier`")),
    };
    let cid = s.active_comp_id().ok_or(EngineError::NoComp)?;
    let sel = s.state.selected_keys.clone();
    let n = s.edit("Ease Preset", None, |proj, _| {
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let mut groups: std::collections::BTreeMap<(LayerId, u64), Vec<Tick>> = Default::default();
        for k in &sel {
            groups.entry((k.layer, k.prop)).or_default().push(k.time);
        }
        let mut n = 0;
        for ((lid, uid), times) in groups {
            let Some(pr) = comp.layer_mut(lid).and_then(|l| l.props.find_mut(uid)) else { continue };
            let spatial = pr.spatial;
            let mut idx: Vec<usize> = times.iter().filter_map(|t| effectcraft_keyframe::key_at(&pr.keys, *t)).collect();
            idx.sort_unstable();
            idx.dedup();
            for w in idx.windows(2) {
                if w[1] == w[0] + 1 {
                    ease_segment(&mut pr.keys, w[0], spatial, spec);
                    n += 1;
                }
            }
        }
        Ok(n)
    })?;
    if n == 0 {
        return Err(bad(c, "select at least two neighbouring keyframes of a property"));
    }
    Ok(json!({"segments": n}))
}

// ---------------------------------------------------------------- drawings only

/// Layer ▸ Frame Blending ▸ Fill Gaps Between Drawings: sets the layers' Frame Blending
/// ▸ Pixel Motion and turns on the composition's switch (Hollistic: the Flow Retime modes `ai`,
/// `frameMix` and `hold` are gone with Flow Retime). One undo step.
fn fill_gaps(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "layer.fillGaps";
    let (cid, ids) = layers_p(s, p)?;
    if ids.is_empty() {
        return Err(bad(c, "select the layers whose drawings to fill between"));
    }
    let mode = str_p(p, "mode").unwrap_or("pixelMotion");
    if mode != "pixelMotion" {
        return Err(bad(c, format!("mode must be pixelMotion, not `{mode}`")));
    }
    let layers: Vec<u64> = ids.iter().map(|l| l.0).collect();
    let on = s.edit("Fill Gaps Between Drawings", None, |proj, _| {
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        comp.enable_frame_blending = true;
        for l in comp.layers.iter_mut().filter(|l| ids.contains(&l.id)) {
            l.switches.frame_blend = FrameBlend::PixelMotion;
        }
        Ok(comp.enable_frame_blending)
    })?;
    Ok(json!({"layers": layers, "mode": mode, "compFrameBlending": on}))
}

/// The footage item `footage.keptFramesComp` acts on: `item`, else `layer`'s source, else (`from:
/// "layer"`, the Layer menu) the first selected layer of video footage, else the selected footage
/// in the Project panel, else the selected layer's footage.
fn kept_frames_item(s: &Session, p: &Value) -> Result<ItemId> {
    let c = "footage.keptFramesComp";
    if let Some(i) = p.get("item").and_then(Value::as_u64) {
        return Ok(ItemId(i));
    }
    if p.get("layer").is_some_and(|v| !v.is_null()) {
        let (cid, lid) = super::layer_p(s, p, c)?;
        return s.project.comp(cid).and_then(|c| c.layer(lid)).and_then(|l| l.source.item()).ok_or_else(|| bad(c, "the layer has no footage"));
    }
    // The Layer menu acts on the selected layer, not on whatever the Project panel last selected.
    if str_p(p, "from") == Some("layer") {
        let comp = s.active_comp().ok_or(EngineError::NoComp)?;
        let layers = s.state.selected_layers.iter().filter_map(|l| comp.layer(*l)).filter_map(|l| l.source.item());
        return layers.into_iter().find(|i| is_video(&s.project, *i)).ok_or_else(|| bad(c, "select a layer of video footage"));
    }
    video_items(s, &Value::Null).first().copied().ok_or_else(|| bad(c, "select video footage (or a layer of it)"))
}

/// Layer ▸ Time / Project ▸ New Composition from Kept Frames: the drawings of footage
/// whose dead frames were removed, back to back at the drawing rate (the footage's rate ÷ the
/// step: 12 fps for 24 fps on twos), so they play at their real speed with nothing in between.
/// It makes a copy of the footage item (its map not timed, interpreted at the drawing rate) and a
/// composition at that rate holding it, with Frame Blending and audio off (back to back, the
/// sound can't stay in sync). The original footage and compositions are untouched. One undo step.
fn kept_frames_comp(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "footage.keptFramesComp";
    let item = kept_frames_item(s, p)?;
    let it = s.project.item(item).ok_or_else(|| bad(c, "no such item"))?.clone();
    let ItemKind::Footage(f) = &it.kind else { return Err(bad(c, "not footage")) };
    if !is_video(&s.project, item) {
        return Err(bad(c, "not video footage"));
    }
    let m = f.dedup.as_ref().filter(|m| !m.kept.is_empty()).ok_or_else(|| bad(c, "the footage has no dead frames removed: run Remove Dead Frames first"))?;
    let KeptCopy { copy, rate, packed, step, exact } = dead_frames::kept_copy(f, m);
    let dur = copy.play_duration().max(rate.frame_duration());
    let frames = m.kept.len();
    let name = it.name.strip_suffix(KEPT_SUFFIX).unwrap_or(&it.name);
    let base = name.rsplit_once('.').map_or(name, |(a, _)| a).to_string();
    let (w, h) = (f.width.max(1), f.height.max(1));
    let pixel_aspect = f.pixel_aspect;
    let layout = s.prefs.editing.layout();
    let cid = s.edit("New Timeline from Kept Frames", None, |proj, st| {
        let copy_name = if packed { it.name.clone() } else { format!("{base}{KEPT_SUFFIX}") };
        let copy_id = if packed { item } else { proj.add_item(&copy_name, it.label, it.parent, ItemKind::Footage(copy)) };
        let mut comp = Comp { pixel_aspect, enable_frame_blending: false, ..Comp::new(w, h, rate, dur) };
        let mut l = effectcraft_project::build::layer(proj, &comp, &copy_name, LayerSource::Footage { item: copy_id }, (w, h), Some(dur));
        l.out_point = dur;
        l.switches.audio = false;
        l.switches.frame_blend = FrameBlend::Off;
        comp.layers.push(l);
        effectcraft_project::edit_sequence::adopt_comp(proj, &mut comp, layout); // a sequence
        let cid = proj.add_item(&format!("{base} Kept Frames"), Label::Sandstone, it.parent, ItemKind::Comp(comp.into()));
        st.project_selection = vec![cid];
        Ok(cid)
    })?;
    s.open_comp(cid);
    let copy = s.project.comp(cid).and_then(|c| c.layers.first()).and_then(|l| l.source.item()).map(|i| i.0);
    let mut out = json!({"comp": cid.0, "item": copy, "frameRate": rate.as_f64(), "frames": frames, "step": step, "duration": dur.seconds()});
    if !exact {
        out["approximate"] = json!(true);
        out["note"] =
            json!(format!("The drawings don't all last {step} frames (mixed timing): played at {:.3} fps, the timing is approximate.", rate.as_f64()));
    }
    Ok(out)
}

/// Enabled for video footage (or a layer of it); the run explains a missing dead-frame map.
fn has_kept_frames_source(s: &Session) -> std::result::Result<(), String> {
    has_video_selection(s)
}

pub(crate) fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "footage.removeDeadFrames",
            "Remove Dead Frames...",
            ["File", "Clip Properties"],
            None,
            "{items?, method?: ssim|mse|vmaf|flownets|cadence (default vmaf: VMAF-lite; FlowNetS in the ML worker; cadence: animation on twos / threes, one frame per drawing even when the background moves on every frame, always keeps timing), sensitivity? 0–100 (default 2: ssim 1, flownets 20; higher removes more: ssim ≥ 1 − s/1000, mse < s, vmaf ≥ 100 − s/10, flownets mean |flow| < s/100 (FlowNetS units: px ÷ 20)), step?: 2|3|4 (cadence; default: found from the footage), layers? (a set step counts from each of these layers' first frame; default the selected layers), keepTiming?: bool (default false: the kept frames play back to back; true: each stays at its time and frame blending makes the frames between), wait?}",
            has_video_selection,
            remove_dead_frames
        ),
        cmd!("footage.restoreDeadFrames", "Restore Dead Frames", ["File", "Clip Properties"], None, "{items?}", has_video_selection, restore_dead_frames),
        cmd!(
            "keys.easePreset",
            "Ease Preset...",
            ["Clip", "Keyframes"],
            None,
            "{preset?: linear|easeInOutCubic|materialStandard|… , bezier?: [x1, y1, x2, y2] | \"cubic-bezier(…)\"}",
            has_keys,
            ease_preset
        ),
        // Drawings only / in-betweens for a timed dead-frame map.
        cmd!(
            "layer.fillGaps",
            "Fill Gaps Between Drawings",
            [],
            None,
            "{layers?, mode?: pixelMotion (default)}: sets the layers' Frame Blending ▸ Pixel Motion and turns on the composition's switch; returns {layers, mode, compFrameBlending}. One undo step",
            has_layers,
            fill_gaps
        ),
        cmd!(
            "footage.keptFramesComp",
            "New Timeline from Kept Frames",
            [],
            None,
            "{item? | layer? | from?: \"layer\" (default: the selected footage in the Project panel, else the selected layer's; from \"layer\": the selected layer's first): a copy of the footage playing only its kept drawings back to back at the drawing rate (footage rate ÷ step), in a new composition at that rate with Frame Blending and audio off; needs Remove Dead Frames first}",
            has_kept_frames_source,
            kept_frames_comp
        ),
    ]
}
