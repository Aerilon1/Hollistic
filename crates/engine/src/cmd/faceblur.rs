//! Layer ▸ Blur Faces (`layer.autoFaceBlur`) and the Face Blur effect's Analyse Again,
//! face list and status (`faceblur.*`).
//!
//! `layer.autoFaceBlur` adds the Face Blur effect (`effectcraft_effects::faceblur`) to each
//! selected clip, or reuses the one it has, and analyses the clip in the background
//! (Window ▸ Progress, cancellable): `effectcraft_cuts::faceblur` samples the frames, finds the
//! faces with the face model (MediaPipe's, `s.models.face()`) and links them into tracks. The
//! tracks are stored in the effect in layer time (the Auto Reframe pattern: hidden `Str`
//! parameters with the tracks and the key of the clip timing they were made from), one undo step.
//! Without a face model the effect is still added, and its Effect Controls header offers the model
//! (as Auto Reframe's does).

use effectcraft_cuts::detect::{set_str, str_of};
use effectcraft_cuts::faceblur::{Settings, analyse, job_label, skip_reason, times};
use effectcraft_effects::faceblur::{self as fx, ID, OFF, TRACKS, TRACKS_KEY};
use effectcraft_project::{GroupKind, ItemId, Layer, LayerId, PropGroup, Uid};
use effectcraft_track::faceblur::{FaceTracks, format_off, parse_off};
use serde_json::{Value, json};

use super::reframe::key;
use super::scene_detect::LayerFrames;
use super::{CommandSpec, b_p, bad, comp_id, f_p, has_comp, layers_p};
use crate::jobs::Apply;
use crate::{EngineError, Result, Session, cmd, query};

const CMD: &str = "layer.autoFaceBlur";
/// What a clip analysed without a face model is told.
pub const NEEDS_MODEL: &str = "Blur Faces needs the face model: click Get Face Model in Effect Controls, then Analyse Again";

/// Is `g` a Face Blur instance?
pub fn is_faceblur(g: &PropGroup) -> bool {
    matches!(&g.kind, GroupKind::Effect { effect } if effect == ID)
}

/// (comp, layer, effect uid) of a Face Blur: `layer` and `effect` (uid), else the selected
/// layers', else any layer's.
fn faceblur_p(s: &Session, p: &Value, cmd: &str) -> Result<(ItemId, LayerId, Uid)> {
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
        if let Some(g) = fxs.groups().find(|g| is_faceblur(g) && want.is_none_or(|u| g.uid == u)) {
            return Ok((cid, lid, g.uid));
        }
    }
    Err(bad(cmd, "no Face Blur found (right-click a clip > Blur Faces adds it)"))
}

/// The analysis settings in `p`: `rate` (samples a second, 1–30), `maxSide` (pixels, 160–1920),
/// `hold` (seconds a lost face stays covered, 0–5).
fn settings_p(p: &Value, cmd: &str) -> Result<Settings> {
    let mut s = Settings::default();
    if let Some(v) = p.get("rate") {
        let r = v.as_f64().filter(|r| r.is_finite() && (1.0..=30.0).contains(r)).ok_or_else(|| bad(cmd, "rate: samples a second, 1 to 30"))?;
        s.rate = r;
    }
    if let Some(v) = p.get("maxSide") {
        let m = v.as_u64().filter(|m| (160..=1920).contains(m)).ok_or_else(|| bad(cmd, "maxSide: pixels, 160 to 1920"))?;
        s.max_side = m as u32;
    }
    if let Some(h) = f_p(p, "hold").or_else(|| p.get("hold").map(|_| f64::NAN)) {
        if !(h.is_finite() && (0.0..=5.0).contains(&h)) {
            return Err(bad(cmd, "hold: seconds, 0 to 5"));
        }
        s.tracks.hold = h;
    }
    Ok(s)
}

/// Store tracks in the effect (one undo step called `label`); every face is switched back on
/// (a new analysis numbers them anew). `made_from`: the [`key`] of the layer the analysis was
/// made from, `None` for the layer as it is now.
fn store(s: &mut Session, cid: ItemId, lid: LayerId, uid: Uid, ft: &FaceTracks, label: &str, made_from: Option<String>) -> Result<Value> {
    let k = {
        let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
        let l = comp.layer(lid).ok_or(EngineError::NoComp)?;
        made_from.unwrap_or_else(|| key(&s.project, cid, l))
    };
    let json = ft.to_json();
    s.edit(label, None, |proj, _| {
        let g = super::layer_mut(proj, cid, lid)?.props.find_group_mut(uid).ok_or_else(|| EngineError::Other("the Face Blur effect was removed".into()))?;
        set_str(g, TRACKS, json);
        set_str(g, TRACKS_KEY, k);
        set_str(g, OFF, String::new());
        Ok(())
    })?;
    let n = ft.tracks.len();
    let toast = format!("Blurred {n} face{}. {CHECK}", if n == 1 { "" } else { "s" });
    Ok(json!({"layer": lid.0, "effect": uid, "faces": n, "samples": ((ft.range[1] - ft.range[0]) / ft.step).round() as i64 + 1, "toast": toast}))
}

/// What a finished analysis says besides the count: no detector finds every face.
pub const CHECK: &str = "Check the video before sharing: small or turned-away faces can be missed.";

/// Start analysing one Face Blur in the background.
fn start(s: &mut Session, cid: ItemId, lid: LayerId, uid: Uid, set: Settings, wait: bool) -> Result<Value> {
    const A: &str = "faceblur.analyze";
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let l = comp.layer(lid).ok_or(EngineError::NoComp)?.clone();
    if let Some(why) = skip_reason(&l) {
        return Err(bad(A, format!("can't blur faces here: {why}")));
    }
    let Some(face) = s.models.face() else { return Err(bad(A, NEEDS_MODEL)) };
    let size = crate::roto::layer_size(&s.project, comp, &l);
    if !(size[0] >= 1.0 && size[1] >= 1.0) {
        return Err(bad(A, "the clip has no pixels"));
    }
    let ts = times(comp, &l, set.rate);
    if ts.is_empty() {
        return Err(bad(A, "the clip is too short to analyse"));
    }
    let made_from = key(&s.project, cid, &l);
    let lf = LayerFrames::new(s, cid, lid);
    let label = job_label(&l);
    s.spawn_task("faceblur", label, wait, move |ctl| {
        ctl.message("Finding faces".to_string());
        let ft = lf
            .with(|get| analyse(get, &l, size, &ts, face, &set, &|d, t| ctl.progress(d, t)))
            .ok_or_else(|| "the clip is gone".to_string())?
            .map_err(|effectcraft_cuts::faceblur::Cancelled| crate::render_queue::CANCELLED.to_string())?;
        let apply: Apply = Box::new(move |s: &mut Session| store(s, cid, lid, uid, &ft, "Blur Faces Analysis", Some(made_from)));
        Ok(apply)
    })
}

/// `layer.autoFaceBlur`: add Face Blur to each selected clip (or reuse its own) and analyse it.
fn auto_face_blur(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = comp_id(s, p)?;
    let set = settings_p(p, CMD)?;
    let (_, ids) = layers_p(s, p)?;
    if ids.is_empty() {
        return Err(bad(CMD, "select a video clip first"));
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let mut todo: Vec<(LayerId, Option<Uid>)> = vec![];
    let mut skipped: Vec<Value> = vec![];
    for id in &ids {
        let Some(l) = comp.layer(*id) else { continue };
        match skip_reason(l) {
            Some(why) => skipped.push(json!({"layer": id.0, "why": why})),
            None => todo.push((*id, l.effects().and_then(|f| f.groups().find(|g| is_faceblur(g))).map(|g| g.uid))),
        }
    }
    if todo.is_empty() {
        let why = skipped.first().and_then(|v| v["why"].as_str()).unwrap_or("select a video clip");
        return Err(bad(CMD, format!("no faces to blur: {why}")));
    }
    let snap = s.project.clone();
    let mut done = vec![];
    for (lid, existing) in todo {
        let uid = match existing {
            Some(u) => u,
            None => {
                let r = s.execute("effect.apply", json!({"comp": cid.0, "layers": [lid.0], "effect": ID}))?;
                r["effects"].get(0).and_then(Value::as_u64).ok_or_else(|| EngineError::Other("the effect could not be applied".into()))?
            }
        };
        done.push((lid, uid));
    }
    if !std::sync::Arc::ptr_eq(&s.project, &snap) {
        s.collapse_undo("Blur Faces", &snap);
    }
    let analyze = b_p(p, "analyze").unwrap_or(true);
    let wait = b_p(p, "wait").unwrap_or(false);
    let model = s.models.face().is_some();
    let mut out = vec![];
    for (lid, uid) in done {
        let r = if !analyze {
            json!({})
        } else if !model {
            json!({"error": NEEDS_MODEL, "needsModel": true})
        } else {
            start(s, cid, lid, uid, set, wait).unwrap_or_else(|e| json!({"error": e.to_string()}))
        };
        out.push(json!({"layer": lid.0, "effect": uid, "analysis": r}));
    }
    Ok(json!({"blurred": out, "skipped": skipped, "faceModel": model}))
}

/// `faceblur.analyze`: analyse a Face Blur's clip again.
fn analyze_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    const A: &str = "faceblur.analyze";
    let (cid, lid, uid) = faceblur_p(s, p, A)?;
    let set = settings_p(p, A)?;
    start(s, cid, lid, uid, set, b_p(p, "wait").unwrap_or(false))
}

/// `faceblur.setTracks`: store tracks made elsewhere (scripts, tests).
fn set_tracks(s: &mut Session, p: &Value) -> Result<Value> {
    const A: &str = "faceblur.setTracks";
    let (cid, lid, uid) = faceblur_p(s, p, A)?;
    let ft = match p.get("tracks") {
        Some(Value::String(j)) => FaceTracks::from_json(j),
        Some(v) => serde_json::from_value::<FaceTracks>(v.clone()).ok().map(|mut t| {
            t.sanitize();
            t
        }),
        None => None,
    }
    .ok_or_else(|| bad(A, "missing or bad `tracks`: {w, h, step, range: [from, to], tracks: [{id, keys: [[t, x0, y0, x1, y1, held]]}]}"))?;
    store(s, cid, lid, uid, &ft, "Set Face Tracks", None)
}

/// `faceblur.setFace`: switch one face (`face`: its id) or every face (`"all"`) on or off.
fn set_face(s: &mut Session, p: &Value) -> Result<Value> {
    const A: &str = "faceblur.setFace";
    let (cid, lid, uid) = faceblur_p(s, p, A)?;
    let on = b_p(p, "on").ok_or_else(|| bad(A, "on: true or false"))?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let g = comp.layer(lid).and_then(|l| l.props.find_group(uid)).ok_or(EngineError::NoComp)?;
    let ids: Vec<u32> = fx::parse_cached(&str_of(g, TRACKS)).map(|t| t.tracks.iter().map(|t| t.id).collect()).unwrap_or_default();
    let mut off = parse_off(&str_of(g, OFF));
    let which: Vec<u32> = match p.get("face") {
        Some(Value::String(a)) if a == "all" => ids.clone(),
        Some(v) => {
            let id = v
                .as_u64()
                .and_then(|i| u32::try_from(i).ok())
                .filter(|i| ids.contains(i))
                .ok_or_else(|| bad(A, format!("no face {v} (faceblur.info lists them)")))?;
            vec![id]
        }
        None => return Err(bad(A, "face: a face id or \"all\"")),
    };
    if on {
        off.retain(|i| !which.contains(i));
    } else {
        off.extend(which);
    }
    let text = format_off(&off);
    let label = if on { "Blur Face" } else { "Don't Blur Face" };
    s.edit(label, None, |proj, _| {
        let g = super::layer_mut(proj, cid, lid)?.props.find_group_mut(uid).ok_or_else(|| EngineError::Other("the Face Blur effect was removed".into()))?;
        set_str(g, OFF, text);
        Ok(())
    })?;
    Ok(json!({"layer": lid.0, "effect": uid, "off": parse_off(&format_off(&off))}))
}

/// `faceblur.info`: a Face Blur's state (Effect Controls' header reads it).
fn info(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, lid, uid) = faceblur_p(s, p, "faceblur.info")?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let l = comp.layer(lid).ok_or(EngineError::NoComp)?;
    let g = l.props.find_group(uid).ok_or(EngineError::NoComp)?;
    let label = job_label(l);
    let running = s.jobs().into_iter().find(|j| j.kind == "faceblur" && j.running && j.label == label).map(|j| j.fraction.unwrap_or(0.0));
    let mut out = json!({
        "layer": lid.0,
        "effect": uid,
        "running": running.is_some(),
        "progress": running,
        "faceModel": s.models.face().is_some(),
    });
    match fx::parse_cached(&str_of(g, TRACKS)) {
        Some(ft) => {
            let off = parse_off(&str_of(g, OFF));
            let faces: Vec<Value> =
                ft.faces().iter().map(|f| json!({"id": f.id, "from": f.from, "to": f.to, "seen": f.seen, "on": !off.contains(&f.id)})).collect();
            let (a_in, a_out) = (l.layer_time(l.in_point).seconds(), l.layer_time(l.out_point).seconds());
            out["analyzed"] = json!(true);
            out["faces"] = json!(faces);
            out["step"] = json!(ft.step);
            out["partial"] = json!(a_in < ft.range[0] - ft.step || a_out > ft.range[1] + 2.0 * ft.step);
            out["stale"] = json!(str_of(g, TRACKS_KEY) != key(&s.project, cid, l));
        }
        None => {
            out["analyzed"] = json!(false);
            out["faces"] = json!([]);
        }
    }
    Ok(out)
}

fn has_faceblur(s: &Session) -> std::result::Result<(), String> {
    has_comp(s)?;
    let c = s.active_comp().ok_or("no sequence or composition is open")?;
    if c.layers.iter().any(|l| l.effects().is_some_and(|f| f.groups().any(is_faceblur))) { Ok(()) } else { Err("no clip has Face Blur".into()) }
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "layer.autoFaceBlur",
            "Blur Faces",
            [],
            None,
            "{comp?, layers?, rate?: samples a second 1..30 (10), maxSide?: analysis pixels 160..1920 (640), hold?: seconds a lost face stays blurred 0..5 (0.8), analyze? (true), wait?}",
            has_comp,
            auto_face_blur
        ),
        cmd!("faceblur.analyze", "Analyse Again", [], None, "{comp?, layer?, effect? (uid), rate?, maxSide?, hold?, wait?}", has_faceblur, analyze_cmd),
        cmd!("faceblur.setTracks", "Set Face Tracks", [], None, "{comp?, layer?, effect?, tracks}", has_faceblur, set_tracks),
        cmd!("faceblur.setFace", "Blur Face On or Off", [], None, "{comp?, layer?, effect?, face: id|\"all\", on: bool}", has_faceblur, set_face),
        query!("faceblur.info", "Face Blur Info", "{comp?, layer?, effect?}", info),
    ]
}
