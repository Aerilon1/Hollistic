//! Layer ▸ Auto Reframe… and the Auto Reframe effect's Analyze / Bake / Un-bake.
//!
//! `layer.autoReframe` scales each clip to fill the comp's height (or width), centres it, adds
//! the Auto Reframe effect (`effectcraft_effects::autoreframe`) and analyses it in the
//! background: per frame (about 15 a second) the faces (the face model of Track Face, when one is
//! loaded, else an installed face model), where things move, and the shot cuts, over the clip's In to Out plus 2 s handles
//! (so small trims stay covered). The analysis is stored in the effect; the path is solved in
//! the effect, so its settings re-solve instantly. **Bake** writes the path as Anchor Point keys
//! (the exact same picture without the effect, a handful of linear keys) and switches the effect
//! off; **Un-bake** restores the anchor and switches it back on.

use effectcraft_cuts::detect::{is_reframe, set_str, str_of};
use effectcraft_cuts::reframe::{bake_keys, bake_points, fill_scale, job_label, skip_reason, times};
use effectcraft_effects::autoreframe::{self as fx, ANALYSIS, ANALYSIS_KEY, BAKED};
use effectcraft_keyframe::Value as KV;
use effectcraft_project::{ItemId, Layer, LayerId, PropGroup, Uid};
use effectcraft_time::Tick;
use effectcraft_track::reframe::Analysis;
use serde_json::{Value, json};

use super::scene_detect::LayerFrames;
use super::{CommandSpec, b_p, bad, comp_id, has_comp, layers_p, str_p};
use crate::jobs::Apply;
use crate::{EngineError, Result, Session, cmd, query};

// The analysis key moved to `effectcraft-cuts`; `detect` reads it from here.
pub(super) use effectcraft_cuts::reframe::key;

/// (comp, layer, effect uid) of an Auto Reframe: `layer` and `effect` (uid), else the selected
/// layers', else any layer's.
fn reframe_p(s: &Session, p: &Value, cmd: &str) -> Result<(ItemId, LayerId, Uid)> {
    let cid = comp_id(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let mut candidates: Vec<LayerId> = match p.get("layer") {
        Some(v) => vec![super::resolve_layer(comp, v).ok_or_else(|| bad(cmd, format!("no layer {v}")))?],
        None => s.state.selected_layers.clone(),
    };
    if p.get("layer").is_none() {
        candidates.extend(comp.layers.iter().map(|l| l.id));
    }
    let want = p.get("effect").and_then(Value::as_u64);
    for lid in candidates {
        let Some(fxs) = comp.layer(lid).and_then(Layer::effects) else { continue };
        if let Some(g) = fxs.groups().find(|g| is_reframe(g) && want.is_none_or(|u| g.uid == u)) {
            return Ok((cid, lid, g.uid));
        }
    }
    Err(bad(cmd, "no Auto Reframe found (Clip ▸ Auto Reframe adds it)"))
}

/// Analyse `lid`'s frames `times` (comp time): faces, motion and cuts, in layer time and
/// normalised to the layer's size (`effectcraft_cuts::reframe::analyse` over the layer's frames).
fn analyse(
    lf: &LayerFrames,
    layer: &Layer,
    size: [f64; 2],
    times: &[Tick],
    face: Option<std::sync::Arc<dyn effectcraft_segment::face::FaceModel>>,
    progress: &dyn Fn(u64, u64) -> bool,
) -> std::result::Result<Analysis, String> {
    lf.with(|get| effectcraft_cuts::reframe::analyse(get, layer, size, times, face, progress))
        .ok_or_else(|| "the layer is gone".to_string())?
        .map_err(|effectcraft_cuts::reframe::Cancelled| crate::render_queue::CANCELLED.to_string())
}

/// Store an analysis in the effect (one undo step called `label`). `made_from`: the [`key`] of
/// the layer the analysis was made from (a background analysis stays out of date
/// when the clip changed while it ran), `None` for the layer as it is now.
fn store(s: &mut Session, cid: ItemId, lid: LayerId, uid: Uid, a: &Analysis, label: &str, made_from: Option<String>) -> Result<Value> {
    let k = {
        let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
        let l = comp.layer(lid).ok_or(EngineError::NoComp)?;
        made_from.unwrap_or_else(|| key(&s.project, cid, l))
    };
    let json = a.to_json();
    s.edit(label, None, |proj, _| {
        let g = super::layer_mut(proj, cid, lid)?.props.find_group_mut(uid).ok_or_else(|| EngineError::Other("the Auto Reframe effect was removed".into()))?;
        set_str(g, ANALYSIS, json);
        set_str(g, ANALYSIS_KEY, k);
        Ok(())
    })?;
    let faces = a.frames.iter().filter(|f| !f.faces.is_empty()).count();
    Ok(json!({"layer": lid.0, "effect": uid, "frames": a.frames.len(), "framesWithFaces": faces, "cuts": a.cuts.len(), "faceModel": a.faces}))
}

/// Start analysing one Auto Reframe in the background.
fn start(s: &mut Session, cid: ItemId, lid: LayerId, uid: Uid, wait: bool) -> Result<Value> {
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let l = comp.layer(lid).ok_or(EngineError::NoComp)?.clone();
    let size = crate::roto::layer_size(&s.project, comp, &l);
    if l.stretch < 0.0 {
        return Err(bad("reframe.analyze", "the layer plays in reverse: Time-Reverse it back first"));
    }
    let ts = times(comp, &l);
    if ts.len() < 2 {
        return Err(bad("reframe.analyze", "the layer is too short to analyse"));
    }
    let subject = subject_of(&l, uid);
    // Layer ▸ Detect Objects' boxes, for the "Detected Object" subject.
    let objects = super::detect::layer_detections(&l);
    // "Detected Object" on a clip nobody ran Detect Objects on: the job detects them first
    // (5 frames a second), instead of finding nothing and holding the centre.
    let detect = if subject == SUBJECT_OBJECT && objects.is_none() { Some(detect_plan(comp, &l, cid, lid, size)?) } else { None };
    let made_from = key(&s.project, cid, &l);
    let lf = LayerFrames::new(s, cid, lid);
    // Track Face's model, else an installed one (loaded on the job's thread).
    let face = s.reframe_face();
    let notice = face_notice(subject, face.id().is_some());
    let label = job_label(&l);
    s.spawn_task("reframe", label, wait, move |ctl| {
        let model = match (&face, face.load()) {
            (crate::analysis::models::ReframeFace::Installed { info, .. }, Ok(m)) => {
                ctl.message(format!("Faces: {} (installed)", info.name));
                m
            }
            (crate::analysis::models::ReframeFace::Installed { info, .. }, Err(e)) => {
                ctl.message(format!("Faces: {} failed to load ({e}): following motion", info.name));
                None
            }
            (_, Ok(m)) => m,
            (_, Err(_)) => None,
        };
        if notice.is_some() && model.is_none() {
            ctl.message("Following movement: the face model isn't installed".to_string());
        }
        let mut a = analyse(&lf, &l, size, &ts, model, &|d, t| ctl.progress(d, t))?;
        let found = match &detect {
            Some(plan) => {
                ctl.message("Finding objects".to_string());
                Some(super::detect::run_plan(plan, &lf, &mut |d, t| ctl.progress(d, t))?)
            }
            None => None,
        };
        if let Some(d) = found.as_ref().or(objects.as_deref()) {
            super::detect::objects_into(&mut a, d);
        }
        let apply: Apply = Box::new(move |s: &mut Session| {
            let mut r = store(s, cid, lid, uid, &a, "Auto Reframe Analysis", Some(made_from.clone()))?;
            // The boxes found go where Detect Objects keeps them too (Effect Controls shows them).
            if let Some(d) = &found {
                let _ = super::detect::store(s, cid, lid, d, made_from);
            }
            // The finish says so (it was empty).
            r["toast"] = json!(REFRAMED);
            if let Some(n) = notice {
                r["toast"] = n["message"].clone();
                r["missing"] = n;
            }
            Ok(r)
        });
        Ok(apply)
    })
}

/// The "Detected Object" subject (the effect's `subject` menu).
const SUBJECT_OBJECT: u32 = 4;

/// The `subject` an Auto Reframe instance is set to (0 Auto, 1 Faces, 2 Motion, 3 Centre, 4 Object).
fn subject_of(l: &Layer, uid: Uid) -> u32 {
    match l.props.find_group(uid).and_then(|g| g.get("subject")).map(|p| &p.value) {
        Some(KV::Enum(e)) => *e,
        _ => 0,
    }
}

/// The component a reframe that follows faces is missing, for the UI to offer it (the
/// result's and the finished job's `missing`: `{component, message}`).
/// (The catalog's id: `effectcraft_components`' "faces".)
pub(crate) const FACE_MODEL: &str = "faces";
/// What a reframe that would follow faces says without the face model (after the catalog's
/// "Face finder needs a … download first.").
/// What a finished Auto Reframe says.
pub const REFRAMED: &str = "Auto Reframe is done: play the clip to check the framing.";
pub(crate) const FACE_MODEL_NEEDED: &str = "Auto Reframe followed movement instead of faces. Get it to follow faces, or choose Centre for a plain centre crop.";

/// `{component, message}` when an Auto or Faces reframe runs without the face model
/// (`None` with the model, or for a subject that doesn't look for faces: Centre is a plain
/// centre crop the user chose). The message starts with the catalog's own sentence
/// ([`effectcraft_components::needs_download_text`]), so `component_in_message` finds it too.
pub(crate) fn face_notice(subject: u32, face_model: bool) -> Option<Value> {
    if face_model || subject > 1 {
        return None;
    }
    let needs = effectcraft_components::component(FACE_MODEL).map(effectcraft_components::needs_download_text).unwrap_or_default();
    Some(json!({"component": FACE_MODEL, "message": format!("{needs} {FACE_MODEL_NEEDED}").trim().to_string()}))
}

/// The Detect Objects run a "Detected Object" reframe makes when the clip has no boxes yet.
fn detect_plan(comp: &effectcraft_project::Comp, l: &Layer, cid: ItemId, lid: LayerId, size: [f64; 2]) -> Result<super::detect::DetectPlan> {
    const CMD: &str = "layer.autoReframe";
    if effectcraft_effects::ai_detect::detector().is_none() {
        return Err(bad(CMD, "following a detected object needs the AI helper, which isn't available here. Choose Auto or Centre instead"));
    }
    let times = super::detect::sample_times(comp, l, "entire", 5.0).map_err(|e| bad(CMD, e))?;
    let layer_times = times.iter().map(|t| l.layer_time(*t).seconds()).collect();
    let (w, h) = (size[0].round().max(1.0) as u32, size[1].round().max(1.0) as u32);
    Ok(super::detect::DetectPlan {
        comp: cid,
        layer: lid,
        width: w,
        height: h,
        times,
        layer_times,
        model: effectcraft_ml_protocol::DEFAULT_DETECT_MODEL.to_string(),
        confidence: effectcraft_ml_protocol::DEFAULT_CONFIDENCE,
    })
}

/// The size of a `w` × `h` sequence made `ratio` (width ÷ height) wide, keeping
/// the shorter side (1920×1080 to 9:16 is 1080×1920).
pub(crate) fn sequence_size_for(w: u32, h: u32, ratio: f64) -> (u32, u32) {
    let short = w.min(h).max(2) as f64;
    let (nw, nh) = if ratio < 1.0 { (short, short / ratio) } else { (short * ratio, short) };
    // Even sizes: the video encoders want them.
    (((nw / 2.0).round() as u32).max(1) * 2, ((nh / 2.0).round() as u32).max(1) * 2)
}

/// `layer.autoReframe`: fill the comp with each clip, add Auto Reframe and analyse it.
fn auto_reframe(s: &mut Session, p: &Value) -> Result<Value> {
    auto_reframe_from(s, p, None)
}

/// `added_in`: the sequence size the clips were added at (Make Sequence
/// resizes it first), for the zoom over their base.
fn auto_reframe_from(s: &mut Session, p: &Value, added_in: Option<(u32, u32)>) -> Result<Value> {
    const CMD: &str = "layer.autoReframe";
    let cid = comp_id(s, p)?;
    // `makeSequence`: first give the sequence that aspect (its short side kept),
    // then reframe; the two are one undo step, and a reframe with nothing to do puts the size back.
    if let Some(target) = str_p(p, "makeSequence") {
        let i = fx::ASPECTS.iter().position(|a| *a == target).ok_or_else(|| bad(CMD, format!("makeSequence: one of {:?}", fx::ASPECTS)))?;
        let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
        let (w, h) = sequence_size_for(comp.width, comp.height, fx::aspect_ratio(i as u32));
        let was = (comp.width, comp.height);
        let snap = s.project.clone();
        let history = s.history.clone();
        s.execute("comp.settings", json!({"comp": cid.0, "width": w, "height": h}))?;
        let mut rest = p.clone();
        if let Some(m) = rest.as_object_mut() {
            m.remove("makeSequence");
            m.insert("aspect".into(), json!(target));
        }
        let r = auto_reframe_from(s, &rest, Some(was));
        // A size that was already right records no step: then there is nothing to put back (an
        // undo would take back the user's previous edit).
        if !std::sync::Arc::ptr_eq(&s.project, &snap) {
            // review: a failure puts the history back as it was, Redo included
            if r.is_err() {
                s.rollback_undo("Auto Reframe", &snap, history);
            } else {
                s.fold_undo("Auto Reframe", &snap, history);
            }
        }
        return r;
    }
    let (_, mut ids) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    if ids.is_empty() || str_p(p, "scope") == Some("all") {
        ids =
            comp.layers.iter().filter(|l| l.has_video() && l.source.item().is_some() && !l.switches.adjustment && l.caption.is_none()).map(|l| l.id).collect();
    }
    let (cw, ch) = (comp.width as f64, comp.height as f64);
    let (comp_w, comp_h) = added_in.unwrap_or((comp.width, comp.height));
    let aspect = match p.get("aspect") {
        Some(Value::String(x)) => {
            fx::ASPECTS.iter().position(|a| a == x).map(|i| i as u32).ok_or_else(|| bad(CMD, format!("aspect: one of {:?}", fx::ASPECTS)))?
        }
        Some(Value::Number(n)) => n.as_u64().unwrap_or(0).min(fx::ASPECTS.len() as u64 - 1) as u32,
        _ => fx::aspect_index(cw, ch),
    };
    let subject = match str_p(p, "subject") {
        None | Some("auto") => 0,
        Some("faces") => 1,
        Some("motion") => 2,
        Some("centre" | "center") => 3,
        // Layer ▸ Detect Objects' boxes.
        Some("object") => 4,
        Some(x) => return Err(bad(CMD, format!("subject: auto|faces|motion|centre|object, not `{x}`"))),
    };
    // The "object" subject's COCO class (name or index; default person).
    let object_class = match p.get("objectClass") {
        None => 0u32,
        Some(Value::String(n)) => {
            u32::from(effectcraft_effects::ai_detect::class_index(n).ok_or_else(|| bad(CMD, format!("objectClass: a COCO class name, not `{n}`")))?)
        }
        Some(Value::Number(n)) => {
            n.as_u64().filter(|i| (*i as usize) < effectcraft_effects::ai_detect::COCO.len()).ok_or_else(|| bad(CMD, "objectClass: 0..79"))? as u32
        }
        Some(_) => return Err(bad(CMD, "objectClass: a COCO class name")),
    };
    let tracking = str_p(p, "tracking").unwrap_or("default");
    let (_, smooth, dead, speed) =
        *fx::PRESETS.iter().find(|x| x.0 == tracking).ok_or_else(|| bad(CMD, format!("tracking: slower|default|faster, not `{tracking}`")))?;
    let mut todo: Vec<(LayerId, [f64; 2])> = vec![];
    let mut skipped: Vec<Value> = vec![];
    for id in &ids {
        let Some(l) = comp.layer(*id) else { continue };
        let size = crate::roto::layer_size(&s.project, comp, l);
        let why = skip_reason(l, size, aspect);
        match why {
            Some(w) => skipped.push(json!({"layer": id.0, "why": w})),
            None => todo.push((*id, size)),
        }
    }
    if todo.is_empty() {
        let why = skipped.first().and_then(|v| v["why"].as_str()).unwrap_or("select a video clip");
        return Err(bad(CMD, format!("nothing to reframe: {why}")));
    }
    let snap = s.project.clone();
    let history = s.history.clone();
    let mut done = vec![];
    // One layer's effect and framing; an error on any layer takes the
    // whole command back (the earlier layers' steps too), as an earlier version did for Make Sequence.
    let reframe_one = |s: &mut Session, lid: LayerId, size: [f64; 2]| -> Result<u64> {
        let r = s.execute("effect.apply", json!({"comp": cid.0, "layers": [lid.0], "effect": fx::ID}))?;
        let uid = r["effects"].get(0).and_then(Value::as_u64).ok_or_else(|| EngineError::Other("the effect could not be applied".into()))?;
        s.edit("Auto Reframe", None, |proj, _| {
            let l = super::layer_mut(proj, cid, lid)?;
            // Fill the target: the full height of a wider source, else the full width.
            let k = fill_scale(size, aspect, cw, ch);
            // Times the zoom the clip has over its own size (a Punch-in join's
            // 108 %, over 100 % or over the Fit / Fill a clip of another size was added at): every
            // piece got the same absolute scale, so the punch-ins were gone.
            let px = (size[0].round().max(0.0) as u32, size[1].round().max(0.0) as u32);
            // Never under the fill (a Scale set by hand below the base read as a
            // zoom-out, and the reframed clip no longer covered the frame).
            let zoom = |v: f64| effectcraft_sequence_edit::zoom_over_base(v, px, (comp_w, comp_h)).max(1.0);
            let (zx, zy) = match l.props.prop("transform/scale").map(|p| &p.value) {
                Some(KV::Vec3(v)) => (zoom(v[0]), zoom(v[1])),
                Some(KV::Vec2(v)) => (zoom(v[0]), zoom(v[1])),
                _ => (1.0, 1.0),
            };
            for (path, v) in [
                ("transform/scale", KV::Vec3([k * zx, k * zy, 100.0])),
                ("transform/anchor", KV::Vec3([size[0] / 2.0, size[1] / 2.0, 0.0])),
                ("transform/position", KV::Vec3([cw / 2.0, ch / 2.0, 0.0])),
            ] {
                if let Some(pr) = l.props.prop_mut(path)
                    && pr.keys.is_empty()
                {
                    pr.value = v;
                }
            }
            if let Some(g) = l.props.find_group_mut(uid) {
                for (m, v) in [
                    ("aspect", KV::Enum(aspect)),
                    ("subject", KV::Enum(subject)),
                    ("smoothness", KV::Scalar(smooth)),
                    ("deadZone", KV::Scalar(dead)),
                    ("maxSpeed", KV::Scalar(speed)),
                    (fx::OBJECT_CLASS, KV::Enum(object_class)),
                ] {
                    if let Some(pr) = g.prop_mut(m) {
                        pr.value = v;
                    }
                }
            }
            Ok(())
        })?;
        Ok(uid)
    };
    for (lid, size) in &todo {
        match reframe_one(s, *lid, *size) {
            Ok(uid) => done.push((*lid, uid)),
            Err(e) => {
                s.rollback_undo("Auto Reframe", &snap, history);
                return Err(e);
            }
        }
    }
    s.fold_undo("Auto Reframe", &snap, history);
    let analyze = b_p(p, "analyze").unwrap_or(true);
    let wait = b_p(p, "wait").unwrap_or(false);
    let mut out = vec![];
    for (lid, uid) in &done {
        let r = if analyze { start(s, cid, *lid, *uid, wait).unwrap_or_else(|e| json!({"error": e.to_string()})) } else { json!({}) };
        out.push(json!({"layer": lid.0, "effect": uid, "analysis": r}));
    }
    let mut r = json!({"reframed": out, "skipped": skipped});
    // Said up front too (the finished job says it again).
    if let Some(n) = face_notice(subject, s.models.face().is_some()) {
        r["missing"] = n;
    }
    Ok(r)
}

fn analyze_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, lid, uid) = reframe_p(s, p, "reframe.analyze")?;
    start(s, cid, lid, uid, b_p(p, "wait").unwrap_or(false))
}

/// `reframe.setAnalysis`: store an analysis made elsewhere (scripts, tests).
fn set_analysis(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "reframe.setAnalysis";
    let (cid, lid, uid) = reframe_p(s, p, CMD)?;
    let a: Analysis = match p.get("analysis") {
        Some(Value::String(j)) => Analysis::from_json(j),
        Some(v) => serde_json::from_value(v.clone()).ok(),
        None => None,
    }
    .ok_or_else(|| bad(CMD, "missing or bad `analysis`: {w, h, frames: [{t, faces: [{b: [x0, y0, x1, y1], s}], motion?}], cuts?}"))?;
    store(s, cid, lid, uid, &a, "Set Reframe Analysis", None)
}

/// The effect's params as the renderer sees them now.
fn params_of(s: &Session, cid: ItemId, l: &Layer, g: &PropGroup) -> effectcraft_effects::Params {
    let Some(comp) = s.project.comp(cid) else { return Default::default() };
    let ctx = effectcraft_render::EvalCtx::new(&s.project, cid, comp, s.time_of(cid));
    effectcraft_effects::flatten_params(g, &mut |pr| ctx.value(l, pr))
}

/// `reframe.bake`: the path as Anchor Point keys; the effect is switched off.
fn bake(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "reframe.bake";
    let (cid, lid, uid) = reframe_p(s, p, CMD)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let l = comp.layer(lid).ok_or(EngineError::NoComp)?;
    let g = l.props.find_group(uid).ok_or(EngineError::NoComp)?;
    if !str_of(g, BAKED).is_empty() || !g.enabled {
        return Err(bad(CMD, "already baked (Un-bake first)"));
    }
    if l.props.prop("transform/anchor").is_some_and(|p| !p.keys.is_empty()) {
        return Err(bad(CMD, "the Anchor Point already has keyframes"));
    }
    let params = params_of(s, cid, l, g);
    let size = crate::roto::layer_size(&s.project, comp, l);
    let path = fx::path(&params, size).ok_or_else(|| bad(CMD, "analyse the clip first"))?;
    let anchor = match l.props.prop("transform/anchor").map(|p| &p.value) {
        Some(KV::Vec3(a)) => *a,
        _ => [size[0] / 2.0, size[1] / 2.0, 0.0],
    };
    // Every comp frame from In to Out.
    let pts = bake_points(comp, l, &path, anchor, size);
    if pts.is_empty() {
        return Err(bad(CMD, "the analysis doesn't cover the clip (Analyze again)"));
    }
    // A cut is a hold followed by a jump: keep the frame before each cut.
    let keys = bake_keys(&pts, anchor[2]);
    let n = keys.len();
    let original = json!(anchor).to_string();
    s.edit("Bake Auto Reframe", None, |proj, _| {
        let l = super::layer_mut(proj, cid, lid)?;
        if let Some(pr) = l.props.prop_mut("transform/anchor") {
            pr.keys = keys;
        }
        if let Some(g) = l.props.find_group_mut(uid) {
            set_str(g, BAKED, original);
            g.enabled = false;
        }
        Ok(())
    })?;
    Ok(json!({"layer": lid.0, "keys": n}))
}

/// `reframe.unbake`: remove the baked keys, restore the anchor and switch the effect back on.
fn unbake(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "reframe.unbake";
    let (cid, lid, uid) = reframe_p(s, p, CMD)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let g = comp.layer(lid).and_then(|l| l.props.find_group(uid)).ok_or(EngineError::NoComp)?;
    let baked = str_of(g, BAKED);
    let anchor: [f64; 3] = serde_json::from_str(&baked).map_err(|_| bad(CMD, "not baked"))?;
    s.edit("Un-bake Auto Reframe", None, |proj, _| {
        let l = super::layer_mut(proj, cid, lid)?;
        if let Some(pr) = l.props.prop_mut("transform/anchor") {
            pr.keys.clear();
            pr.value = KV::Vec3(anchor);
        }
        if let Some(g) = l.props.find_group_mut(uid) {
            set_str(g, BAKED, String::new());
            g.enabled = true;
        }
        Ok(())
    })?;
    Ok(json!({"layer": lid.0}))
}

/// `reframe.info`: an Auto Reframe's state (Effect Controls' header reads it).
fn info(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, lid, uid) = reframe_p(s, p, "reframe.info")?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let l = comp.layer(lid).ok_or(EngineError::NoComp)?;
    let g = l.props.find_group(uid).ok_or(EngineError::NoComp)?;
    // This layer's analysis, not any layer's (two clips analysed together each show their own).
    let label = job_label(l);
    let running = s.jobs().into_iter().find(|j| j.kind == "reframe" && j.running && j.label == label).map(|j| j.fraction.unwrap_or(0.0));
    let face = s.reframe_face().id();
    let mut out = json!({
        "layer": lid.0,
        "effect": uid,
        "running": running.is_some(),
        "progress": running,
        "baked": !str_of(g, BAKED).is_empty(),
        // The face model an analysis uses now (Track Face's or an installed
        // one), and its id.
        "faceModel": face.is_some(),
        "faceModelId": face,
    });
    let params = params_of(s, cid, l, g);
    // "Faces" without a face model follows Auto: say so.
    if let Some(n) = fx::faces_note(&params, face.is_some()) {
        out["note"] = json!(n);
    }
    // The face model an Auto or Faces reframe is missing (`{component, message}`).
    if let Some(n) = face_notice(params.e("subject"), face.is_some()) {
        out["missing"] = n;
    }
    if let Some((_, a)) = fx::analysis(&params) {
        let (lo, hi) = a.range().unwrap_or((0.0, 0.0));
        let (a_in, a_out) = (l.layer_time(l.in_point).seconds(), l.layer_time(l.out_point).seconds());
        let fd = comp.frame_duration().seconds();
        out["analyzed"] = json!(true);
        out["frames"] = json!(a.frames.len());
        out["framesWithFaces"] = json!(a.frames.iter().filter(|f| !f.faces.is_empty()).count());
        out["cuts"] = json!(a.cuts.len());
        out["faces"] = json!(a.faces);
        // Frames with detected objects (the "Detected Object" subject).
        out["framesWithObjects"] = json!(a.frames.iter().filter(|f| !f.objects.is_empty()).count());
        out["partial"] = json!(a_in < lo - fd || a_out > hi + 2.0 * fd);
        out["stale"] = json!(str_of(g, ANALYSIS_KEY) != key(&s.project, cid, l));
    } else {
        out["analyzed"] = json!(false);
    }
    Ok(out)
}

/// Auto Reframe for clip `lid` just added to a reframed version (a sequence that
/// fills the clips added to it and has Auto Reframe on another clip: `sequence.makeVersion`),
/// framed for the sequence's aspect like the version's own clips. `None`: not a version, or the
/// clip has nothing to reframe (no picture, already the aspect). `analyze: false` leaves the
/// analysis to the caller (`reframe.analyze` after a grouped command placed all its clips).
/// A failure leaves the clip as added and is reported, not raised.
pub(crate) fn reframe_added(s: &mut Session, cid: ItemId, lid: LayerId, analyze: bool) -> Option<Value> {
    let comp = s.project.comp(cid)?;
    if !comp.edit.as_ref().is_some_and(|e| e.fill_clips) {
        return None;
    }
    if !comp.layers.iter().any(|l| l.id != lid && l.effects().is_some_and(|f| f.groups().any(is_reframe))) {
        return None;
    }
    let l = comp.layer(lid)?;
    let size = crate::roto::layer_size(&s.project, comp, l);
    if skip_reason(l, size, fx::aspect_index(f64::from(comp.width), f64::from(comp.height))).is_some() {
        return None;
    }
    Some(match s.execute("layer.autoReframe", json!({"comp": cid.0, "layers": [lid.0], "analyze": analyze})) {
        Ok(r) => r["reframed"].get(0).cloned().unwrap_or(Value::Null),
        Err(e) => json!({"error": e.to_string()}),
    })
}

/// Start the analyses of the clips a grouped command added to a version with
/// `analyze: false` (`clip.add` replies with `autoReframe {layer, effect}`), once all of them are
/// placed: they are analysed at their final length, and nothing runs for a command taken back.
/// A clip that can't be analysed (too short) keeps its effect unanalysed, as Auto Reframe does.
pub(crate) fn analyze_added(s: &mut Session, cid: ItemId, added: &[Value]) {
    for r in added {
        let (Some(lid), Some(uid)) = (r["autoReframe"]["layer"].as_u64(), r["autoReframe"]["effect"].as_u64()) else { continue };
        // The error is the clip's (gone, too short); the others still start.
        if let Err(e) = start(s, cid, LayerId(lid), uid, false) {
            log::info!("Auto Reframe analysis of clip {lid} not started: {e}");
        }
    }
}

fn has_reframe(s: &Session) -> std::result::Result<(), String> {
    has_comp(s)?;
    let c = s.active_comp().ok_or("no sequence or composition is open")?;
    if c.layers.iter().any(|l| l.effects().is_some_and(|f| f.groups().any(is_reframe))) { Ok(()) } else { Err("no layer has Auto Reframe".into()) }
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "layer.autoReframe",
            "Auto Reframe",
            [],
            None,
            "{comp?, layers?, scope?: selected|all, aspect?: 9:16|1:1|4:5|16:9|4:3 (default: the comp's), subject?: auto|faces|motion|centre|object, objectClass?: COCO name (object; default person; AI > Detect Objects first), tracking?: slower|default|faster, analyze? (true), wait?}",
            has_comp,
            auto_reframe
        ),
        cmd!("reframe.analyze", "Analyze", [], None, "{comp?, layer?, effect? (uid), wait?}", has_reframe, analyze_cmd),
        cmd!("reframe.setAnalysis", "Set Reframe Analysis", [], None, "{comp?, layer?, effect?, analysis}", has_reframe, set_analysis),
        cmd!("reframe.bake", "Bake to Keyframes", [], None, "{comp?, layer?, effect?}", has_reframe, bake),
        cmd!("reframe.unbake", "Un-bake", [], None, "{comp?, layer?, effect?}", has_reframe, unbake),
        query!("reframe.info", "Auto Reframe Info", "{comp?, layer?, effect?}", info),
    ]
}
