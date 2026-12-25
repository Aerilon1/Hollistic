//! The Curve Editor's engine side: cubic-bezier curves applied to and read from the
//! selected keyframes, built-in and user curve presets, and preset interchange.
//!
//! * `curves.apply` eases each pair of neighbouring selected keys of a property with one curve
//!   (scope `pairs`, like `keys.easePreset`), or plays one curve over the whole selection of each
//!   property (scope `whole`: the first and last selected keys stay, the keys between them are
//!   retimed so the motion follows the curve, and each segment gets its exact part of it). Bounce
//!   and Elastic, which no single cubic plays, need `whole` and insert keyframes (approximate).
//!   One undo step; steps sent with the same `merge` key (handle drags) fold into one step and
//!   each applies to the keys as they were when the gesture started.
//! * `curves.read`: the current pair's curve (`keyframe::curve::segment_bezier`, exact), per
//!   dimension, with the progress curve the segment actually plays.
//! * Presets: `curves.presets`, `curves.savePreset`, `curves.deletePreset`, kept in
//!   [`PRESETS_FILE`] in the settings store; `curves.import` / `curves.export` (`.flow` JSON
//!   libraries: a list of `{name, x1, y1, x2, y2}`; other shapes are read leniently),
//!   `curves.importScriptUi` (the Ease Presets ScriptUI panel's library) and `curves.format`
//!   (CSS `cubic-bezier()` / `linear()` and GSAP `CustomEase` text).
//!
//! Units: curves are `[x1, y1, x2, y2]` in the progress square (`keyframe::curve`). Eases in
//! replies use the Keyframe Velocity dialog's units (`keys.setEase`: speed per second, influence
//! in percent); `keyframe::Ease` keeps influence as a 0..1 fraction. [`influence_percent`] and
//! [`influence_fraction`] are the only conversions between the two.

use std::collections::BTreeMap;

use effectcraft_keyframe::curve::{self, Bezier};
use effectcraft_project::{LayerId, Uid};
use effectcraft_retime::curves::{
    apply_pair, bezier_of, builtin_json, clean_bezier, clean_name, ease_json, indices, interp_name, is_spatial_value, loose, merge_presets, merged_json,
    number, same_bezier, stretch_range, tags_of, user_json, whole_bezier, whole_function,
};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::{CommandSpec, always, b_p, bad, f_p, has_keys, merge_p, str_p};
use crate::{EngineError, KeyRef, Result, Session, cmd, query};

// The logic moved to `effectcraft_retime::curves`; the names callers and tests use stay here.
pub use effectcraft_retime::curves::{
    BuiltIn, Shape, UserPreset, builtin_presets, find_builtin, flow_json, influence_fraction, influence_percent, parse_library, scriptui_bezier,
};

/// User curve presets in the settings store: `{"version": 1, "presets": [UserPreset…]}`.
pub const PRESETS_FILE: &str = "curve_presets.json";
/// Largest preset library file `curves.import` reads.
const MAX_LIBRARY_BYTES: usize = 8 << 20;

/// The user presets in the settings store (none without a store; unreadable entries skipped).
pub fn user_presets(s: &Session) -> Vec<UserPreset> {
    s.config.as_ref().and_then(|c| c.read(PRESETS_FILE)).map(|t| parse_library(&t)).unwrap_or_default()
}

/// The user presets for a command that rewrites the file: an error when the file holds text that
/// isn't JSON (hand-edited, cut short), which writing would replace with the few presets this
/// command adds, losing every other one.
fn user_presets_to_edit(s: &Session, c: &str) -> Result<Vec<UserPreset>> {
    let text = s.config.as_ref().and_then(|cfg| cfg.read(PRESETS_FILE)).unwrap_or_default();
    let body = text.trim_start_matches('\u{feff}').trim();
    if !body.is_empty() && serde_json::from_str::<Value>(body).is_err() {
        return Err(bad(c, format!("{PRESETS_FILE} in the settings folder is not valid JSON; fix or remove it first (it is left as it is)")));
    }
    Ok(parse_library(&text))
}

fn store_user_presets(s: &Session, c: &str, list: &[UserPreset]) -> Result<()> {
    let cfg = s.config.as_ref().ok_or_else(|| bad(c, "there is no settings store to keep curve presets in"))?;
    let text = serde_json::to_string_pretty(&json!({"version": 1, "presets": list})).map_err(|e| EngineError::Other(format!("curve presets: {e}")))?;
    cfg.write(PRESETS_FILE, &text).map_err(|e| EngineError::Other(format!("cannot save curve presets: {e}")))
}

// ---------------------------------------------------------------- the curve parameter

/// The curve a command was given.
#[derive(Clone, Copy, Debug)]
enum Spec {
    Bezier(Bezier),
    Function(fn(f64) -> f64),
}

/// A preset (built-in id or name, else a user preset's name) by name.
fn named(s: &Session, name: &str) -> Option<Spec> {
    if let Some(b) = find_builtin(name) {
        return Some(match b.shape {
            Shape::Bezier(b) => Spec::Bezier(b),
            Shape::Function(f) => Spec::Function(f),
        });
    }
    let n = name.trim();
    user_presets(s).into_iter().find(|u| u.name.eq_ignore_ascii_case(n)).map(|u| Spec::Bezier(u.bezier))
}

/// `bezier` (any form, or a preset name) or `preset`, then `transform`. `None` when neither is
/// given.
fn spec_p(s: &Session, p: &Value, c: &str) -> Result<Option<Spec>> {
    let spec = if let Some(v) = p.get("bezier").filter(|v| !v.is_null()) {
        let from_text = |t: &str| named(s, t).or_else(|| curve::parse_curve(t).and_then(|(b, _)| clean_bezier(b)).map(Spec::Bezier));
        let found = match v {
            Value::String(t) => from_text(t),
            other => bezier_of(other).map(Spec::Bezier),
        };
        found.ok_or_else(|| bad(c, "bezier: [x1, y1, x2, y2], \"cubic-bezier(…)\", \"linear(…)\", a GSAP CustomEase or a preset name"))?
    } else if let Some(name) = str_p(p, "preset") {
        named(s, name).ok_or_else(|| bad(c, format!("no curve preset `{name}` (curves.presets lists them)")))?
    } else {
        return Ok(None);
    };
    let Some(t) = str_p(p, "transform") else { return Ok(Some(spec)) };
    let f: fn(Bezier) -> Bezier = match loose(t).as_str() {
        "reverse" => curve::reverse,
        "mirror" => curve::mirror,
        "flipy" => curve::flip_y,
        "" | "none" => return Ok(Some(spec)),
        _ => return Err(bad(c, "transform: reverse|mirror|flipY")),
    };
    match spec {
        Spec::Bezier(b) => clean_bezier(f(b)).map(|b| Some(Spec::Bezier(b))).ok_or_else(|| bad(c, "the transformed curve is not usable")),
        Spec::Function(_) => Err(bad(c, "transforms apply to cubic-bezier curves, not Bounce or Elastic")),
    }
}

// ---------------------------------------------------------------- applying

/// The selected keys grouped by (layer, property).
fn groups(sel: &[KeyRef]) -> BTreeMap<(LayerId, Uid), Vec<Tick>> {
    let mut g: BTreeMap<(LayerId, Uid), Vec<Tick>> = BTreeMap::new();
    for k in sel {
        g.entry((k.layer, k.prop)).or_default().push(k.time);
    }
    g
}

/// `stretch: {seconds} | {frames} | seconds` → comp seconds.
fn stretch_p(s: &Session, p: &Value, c: &str) -> Result<Option<f64>> {
    let Some(v) = p.get("stretch").filter(|v| !v.is_null()) else { return Ok(None) };
    let secs = match (number(v), v.get("seconds").and_then(number), v.get("frames").and_then(number)) {
        (Some(x), _, _) | (None, Some(x), _) => x,
        (None, None, Some(fr)) => {
            let comp = s.active_comp().ok_or(EngineError::NoComp)?;
            fr * comp.frame_rate.frame_duration().seconds()
        }
        _ => return Err(bad(c, "stretch: {seconds} or {frames}")),
    };
    if !secs.is_finite() || secs <= 0.0 {
        return Err(bad(c, "stretch: the duration must be positive"));
    }
    Ok(Some(secs))
}

/// `dims: [d…] | "all"`.
fn dims_p(p: &Value, c: &str) -> Result<Option<Vec<usize>>> {
    match p.get("dims") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(t)) if t.eq_ignore_ascii_case("all") => Ok(None),
        Some(Value::Array(a)) => {
            a.iter().map(|d| d.as_u64().map(|d| d as usize)).collect::<Option<Vec<_>>>().map(Some).ok_or_else(|| bad(c, "dims: [0, 1, …] or \"all\""))
        }
        Some(Value::Number(n)) => n.as_u64().map(|d| Some(vec![d as usize])).ok_or_else(|| bad(c, "dims: [0, 1, …] or \"all\"")),
        _ => Err(bad(c, "dims: [0, 1, …] or \"all\"")),
    }
}

fn apply(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "curves.apply";
    let spec = spec_p(s, p, C)?;
    let whole = match str_p(p, "scope").map(loose).as_deref() {
        None | Some("pairs") | Some("pair") | Some("eachpair") => false,
        Some("whole") | Some("selection") | Some("wholeselection") => true,
        _ => return Err(bad(C, "scope: pairs|whole")),
    };
    let dims = dims_p(p, C)?;
    let stretch = stretch_p(s, p, C)?;
    if spec.is_none() && stretch.is_none() {
        return Err(bad(C, "missing `bezier` or `preset` (or `stretch`)"));
    }
    if matches!(spec, Some(Spec::Function(_))) && !whole {
        return Err(bad(C, "Bounce and Elastic need scope \"whole\": they insert keyframes (no single cubic-bezier bounces)"));
    }
    let cid = s.active_comp_id().ok_or(EngineError::NoComp)?;
    // A gesture (same merge key as the last step): every step applies to the keys as they were
    // when it started, so repeated steps never compound (inserted keys, retimes).
    let merge = merge_p(p);
    let gesture = merge.is_some_and(|m| s.history.merge_key.as_deref() == Some(m)) && s.key_move.as_ref().map(|g| g.merge.as_str()) == merge;
    let (sel, base) = match (&s.key_move, s.history.undo.last()) {
        (Some(g), Some((_, b))) if gesture => (g.from.clone(), Some(b.clone())),
        _ => (s.state.selected_keys.clone(), None),
    };
    if let Some(m) = merge {
        s.key_move = Some(crate::KeyMove { merge: m.to_string(), from: sel.clone(), total: Tick::ZERO });
    }
    let dims_ref = dims.as_deref();
    let r = s.edit("Apply Curve", merge, |proj, st| {
        if let Some(b) = &base {
            *proj = (**b).clone();
        }
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let (mut segments, mut props, mut inserted, mut retimed, mut err) = (0usize, 0usize, 0usize, 0usize, 0.0f64);
        for ((lid, uid), times) in groups(&sel) {
            let Some(layer) = comp.layer_mut(lid) else { continue };
            let layer_stretch = layer.stretch;
            let Some(pr) = layer.props.find_mut(uid) else { continue };
            let spatial = pr.spatial;
            let idx = indices(&pr.keys, &times);
            let (Some(&lo), Some(&hi)) = (idx.first(), idx.last()) else { continue };
            if hi == lo || !pr.keys[lo].value.interpolates() {
                continue;
            }
            if let Some(secs) = stretch {
                let layer_secs = if layer_stretch.abs() > 1e-9 { secs * 100.0 / layer_stretch } else { secs };
                stretch_range(&mut pr.keys, lo, hi, Tick::from_seconds_f64(layer_secs.abs()).0).map_err(|m| bad(C, m))?;
            }
            let mut added = 0;
            let n = match spec {
                None => 0,
                Some(Spec::Bezier(b)) if whole => {
                    let (n, moved) = whole_bezier(&mut pr.keys, lo, hi, b, dims_ref, spatial).map_err(|m| bad(C, m))?;
                    retimed += moved;
                    n
                }
                Some(Spec::Bezier(b)) => idx.windows(2).filter(|w| w[1] == w[0] + 1 && apply_pair(&mut pr.keys, w[0], b, dims_ref, spatial)).count(),
                Some(Spec::Function(f)) => {
                    let (n, k, e) = whole_function(&mut pr.keys, lo, hi, f, dims_ref, spatial).map_err(|m| bad(C, m))?;
                    added = k;
                    err = err.max(e);
                    n
                }
            };
            inserted += added;
            segments += n;
            props += 1;
            // The same keys stay selected (at their new times), with the inserted ones.
            let at = |i: usize| if added > 0 && i > lo { i + added } else { i };
            let mut now: Vec<Tick> = idx.iter().filter_map(|i| pr.keys.get(at(*i)).map(|k| k.time)).collect();
            now.extend((lo + 1..lo + 1 + added).filter_map(|i| pr.keys.get(i).map(|k| k.time)));
            effectcraft_keyframe::retime_roving(&mut pr.keys, spatial);
            st.selected_keys.retain(|k| !(k.layer == lid && k.prop == uid));
            st.selected_keys.extend(now.into_iter().map(|time| KeyRef { layer: lid, prop: uid, time }));
        }
        Ok((segments, props, inserted, retimed, err))
    });
    let (segments, props, inserted, retimed, err) = r?;
    if segments == 0 && stretch.is_none() {
        return Err(bad(C, if whole { "select at least two keyframes of a property" } else { "select at least two neighbouring keyframes of a property" }));
    }
    Ok(json!({
        "segments": segments,
        "properties": props,
        "inserted": inserted,
        "retimed": retimed,
        "approximate": matches!(spec, Some(Spec::Function(_))),
        "maxError": err,
    }))
}

// ---------------------------------------------------------------- reading

/// The pair `curves.read` describes: (layer, property uid, first key index, selected pairs).
fn read_target(s: &Session, p: &Value, c: &str) -> Result<(LayerId, Uid, usize, usize)> {
    let comp = s.active_comp().ok_or(EngineError::NoComp)?;
    // `path` names the property too (as in `prop.get`).
    if p.get("prop").is_some() || p.get("path").is_some() || p.get("time").is_some() {
        let (_, lid, uid) = super::prop::prop_ref(s, p, c)?;
        let keys = &comp.layer(lid).and_then(|l| l.props.find(uid)).ok_or_else(|| bad(c, "no property"))?.keys;
        let t = f_p(p, "time").map(Tick::from_seconds_f64).unwrap_or(Tick::ZERO);
        // The key at or before `time` starts the pair (the last key: the pair it ends).
        let i = keys.partition_point(|k| k.time <= t).saturating_sub(1).min(keys.len().saturating_sub(2));
        if keys.len() < 2 {
            return Err(bad(c, "the property has fewer than two keyframes"));
        }
        return Ok((lid, uid, i, 0));
    }
    let mut first: Option<(LayerId, Uid, usize)> = None;
    let mut fallback: Option<(LayerId, Uid, usize)> = None;
    let mut pairs = 0;
    for ((lid, uid), times) in groups(&s.state.selected_keys) {
        let Some(pr) = comp.layer(lid).and_then(|l| l.props.find(uid)) else { continue };
        let idx = indices(&pr.keys, &times);
        for w in idx.windows(2).filter(|w| w[1] == w[0] + 1) {
            pairs += 1;
            first.get_or_insert((lid, uid, w[0]));
        }
        if let Some(&i) = idx.first()
            && i + 1 < pr.keys.len()
        {
            fallback.get_or_insert((lid, uid, i));
        }
    }
    let (lid, uid, i) = first.or(fallback).ok_or_else(|| bad(c, "select two neighbouring keyframes (or pass `path` or `prop`, and `time`)"))?;
    Ok((lid, uid, i, pairs))
}

fn read(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "curves.read";
    let (lid, uid, i, pairs) = read_target(s, p, C)?;
    let samples = f_p(p, "samples").map(|v| v.clamp(2.0, 1024.0) as usize).unwrap_or(64);
    let comp = s.active_comp().ok_or(EngineError::NoComp)?;
    let layer = comp.layer(lid).ok_or_else(|| bad(C, "no layer"))?;
    let pr = layer.props.find(uid).ok_or_else(|| bad(C, "no property"))?;
    let keys = &pr.keys;
    let (Some(a), Some(z)) = (keys.get(i), keys.get(i + 1)) else { return Err(bad(C, "no keyframe pair")) };
    let is_spatial = is_spatial_value(pr.spatial, &a.value);
    let (ca, cb) = (a.value.components(), z.value.components());
    let n = if is_spatial || ca.is_empty() || ca.len() != cb.len() { 1 } else { ca.len() };
    let per: Vec<(usize, Option<curve::SegmentEase>, Option<Bezier>)> =
        (0..n).map(|d| (d, curve::segment_ease(keys, i, d, pr.spatial), curve::segment_bezier(keys, i, d, pr.spatial))).collect();
    // The dimension that changes most stands for the pair (as the Ease Presets panel reads it).
    let main = per.iter().filter(|x| x.2.is_some()).max_by(|x, y| {
        let dv = |e: &Option<curve::SegmentEase>| e.map_or(0.0, |e| e.dv.abs());
        dv(&x.1).total_cmp(&dv(&y.1))
    });
    let dim = main.map_or(0, |m| m.0);
    let bezier = main.and_then(|m| m.2);
    let separated = per.iter().filter_map(|x| x.2).any(|b| bezier.is_some_and(|m| !same_bezier(m, b)));
    let per_json: Vec<Value> = per
        .iter()
        .map(|(d, e, b)| {
            json!({
                "dim": d,
                "bezier": b,
                "out": e.map(|e| ease_json(e.out)),
                "in": e.map(|e| ease_json(e.inn)),
                "change": e.map(|e| e.dv),
            })
        })
        .collect();
    Ok(json!({
        "layer": lid.0,
        "prop": uid,
        "name": pr.name,
        "path": super::match_path_of(&layer.props, uid),
        "time": a.time.seconds(),
        "endTime": z.time.seconds(),
        "duration": (z.time - a.time).seconds(),
        "spatial": is_spatial,
        "dims": n,
        "dim": dim,
        "bezier": bezier,
        "cubicBezier": bezier.map(curve::format_cubic_bezier),
        "separated": separated,
        "perDim": per_json,
        "samples": curve::segment_progress(keys, i, dim, pr.spatial, samples),
        "outInterp": interp_name(a.out_interp),
        "inInterp": interp_name(z.in_interp),
        "pairs": pairs,
    }))
}

// ---------------------------------------------------------------- presets

fn presets(s: &mut Session, p: &Value) -> Result<Value> {
    let group = str_p(p, "group");
    let tag = str_p(p, "tag");
    let favourites = b_p(p, "favourites").unwrap_or(false);
    let mut all: Vec<Value> = builtin_presets().iter().map(builtin_json).collect();
    all.extend(user_presets(s).iter().map(user_json));
    let mut groups: Vec<String> = vec![];
    for v in &all {
        if let Some(g) = v["group"].as_str()
            && !groups.iter().any(|x| x == g)
        {
            groups.push(g.to_string());
        }
    }
    all.retain(|v| {
        group.is_none_or(|g| v["group"].as_str().is_some_and(|x| x.eq_ignore_ascii_case(g)))
            && tag.is_none_or(|t| v["tags"].as_array().is_some_and(|a| a.iter().any(|x| x.as_str().is_some_and(|x| x.eq_ignore_ascii_case(t)))))
            && (!favourites || v["favourite"] == true)
    });
    Ok(json!({"presets": all, "groups": groups}))
}

fn save_preset(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "curves.savePreset";
    let name = str_p(p, "name").and_then(clean_name).ok_or_else(|| bad(C, "missing `name`"))?;
    if find_builtin(&name).is_some() {
        return Err(bad(C, format!("“{name}” is a built-in preset; choose another name")));
    }
    let bezier = match spec_p(s, p, C)? {
        Some(Spec::Bezier(b)) => Some(b),
        Some(Spec::Function(_)) => return Err(bad(C, "Bounce and Elastic can't be saved: a preset is one cubic-bezier")),
        None => None,
    };
    let tags = tags_of(p.get("tags"));
    let favourite = b_p(p, "favourite");
    let mut lib = user_presets_to_edit(s, C)?;
    let pos = lib.iter().position(|u| u.name.eq_ignore_ascii_case(&name));
    let replaced = pos.is_some();
    let preset = match pos {
        Some(i) => {
            let u = &mut lib[i];
            if let Some(b) = bezier {
                u.bezier = b;
            }
            if let Some(t) = tags {
                u.tags = t;
            }
            if let Some(f) = favourite {
                u.favourite = f;
            }
            u.clone()
        }
        None => {
            // No curve given: the selected pair's.
            let b = match bezier {
                Some(b) => b,
                None => {
                    let r = read(s, &json!({}))?;
                    serde_json::from_value::<Bezier>(r["bezier"].clone())
                        .map_err(|_| bad(C, "the selected keyframes have no curve to save (they hold or don't change)"))?
                }
            };
            let u = UserPreset { name, bezier: b, tags: tags.unwrap_or_default(), favourite: favourite.unwrap_or(false) };
            lib.push(u.clone());
            u
        }
    };
    store_user_presets(s, C, &lib)?;
    Ok(json!({"preset": user_json(&preset), "replaced": replaced}))
}

fn delete_preset(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "curves.deletePreset";
    let name = str_p(p, "name").map(str::trim).ok_or_else(|| bad(C, "missing `name`"))?;
    let mut lib = user_presets_to_edit(s, C)?;
    let Some(i) = lib.iter().position(|u| u.name.eq_ignore_ascii_case(name)) else {
        if find_builtin(name).is_some() {
            return Err(bad(C, "built-in presets can't be deleted"));
        }
        return Err(bad(C, format!("no user curve preset `{name}`")));
    };
    let u = lib.remove(i);
    store_user_presets(s, C, &lib)?;
    Ok(json!({"deleted": u.name, "total": lib.len()}))
}

fn import(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "curves.import";
    let path = str_p(p, "path").ok_or_else(|| bad(C, "missing `path`"))?;
    let bytes = s.services.read_file(path).map_err(|e| EngineError::Other(format!("cannot read {path}: {e}")))?;
    if bytes.len() > MAX_LIBRARY_BYTES {
        return Err(bad(C, format!("{path} is too large for a curve library")));
    }
    let found = parse_library(&String::from_utf8_lossy(&bytes));
    if found.is_empty() {
        return Err(bad(C, format!("no curves found in {path}")));
    }
    let mut lib = user_presets_to_edit(s, C)?;
    let m = merge_presets(&mut lib, found, b_p(p, "replace").unwrap_or(false));
    store_user_presets(s, C, &lib)?;
    Ok(merged_json(&m, lib.len()))
}

fn export(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "curves.export";
    let path = str_p(p, "path").ok_or_else(|| bad(C, "missing `path`"))?;
    let mut path = path.to_string();
    if std::path::Path::new(&path).extension().is_none() {
        path.push_str(".flow");
    }
    let names: Option<Vec<String>> = p.get("names").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect());
    let mut lib = user_presets(s);
    if let Some(n) = &names {
        lib.retain(|u| n.iter().any(|x| x.trim().eq_ignore_ascii_case(&u.name)));
    }
    if lib.is_empty() {
        return Err(bad(C, "no user curve presets to export"));
    }
    s.services.write_file(&path, flow_json(&lib).as_bytes()).map_err(|e| EngineError::Other(format!("cannot write {path}: {e}")))?;
    Ok(json!({"path": path, "count": lib.len()}))
}

/// The Ease Presets ScriptUI panel's settings: section and key (`commands::scripts`), and the
/// file its library lived in before it became a ScriptUI panel (which `scripts` moves there).
const SCRIPTUI_LIBRARY: (&str, &str) = ("Ease Presets", "userPresets");
const LEGACY_EASE_PRESETS_FILE: &str = "ease_presets.json";

fn import_scriptui(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "curves.importScriptUi";
    let (section, key) = SCRIPTUI_LIBRARY;
    let from = |settings: &super::scripts::ScriptSettings| settings.get(section).and_then(|m| m.get(key)).cloned();
    let stored = || -> Option<String> {
        let cfg = s.config.as_ref()?;
        let settings: super::scripts::ScriptSettings = serde_json::from_str(&cfg.read(super::scripts::SCRIPT_SETTINGS_FILE)?).ok()?;
        from(&settings)
    };
    let text = from(&s.script_settings)
        .or_else(stored)
        .or_else(|| s.config.as_ref().and_then(|c| c.read(LEGACY_EASE_PRESETS_FILE)))
        .ok_or_else(|| bad(C, "the Ease Presets panel has no saved presets"))?;
    let found = parse_library(&text);
    if found.is_empty() {
        return Err(bad(C, "the Ease Presets panel's library has no usable presets"));
    }
    let mut lib = user_presets_to_edit(s, C)?;
    let m = merge_presets(&mut lib, found, b_p(p, "replace").unwrap_or(false));
    store_user_presets(s, C, &lib)?;
    Ok(merged_json(&m, lib.len()))
}

fn format(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "curves.format";
    let b = match spec_p(s, p, C)? {
        Some(Spec::Bezier(b)) => b,
        Some(Spec::Function(_)) => return Err(bad(C, "Bounce and Elastic have no single cubic-bezier")),
        None => return Err(bad(C, "missing `bezier` or `preset`")),
    };
    let name = str_p(p, "name").or_else(|| str_p(p, "preset")).unwrap_or("custom");
    let n = f_p(p, "samples").map(|v| v.clamp(2.0, 1000.0) as usize).unwrap_or(32);
    Ok(json!({
        "bezier": b,
        "cubicBezier": curve::format_cubic_bezier(b),
        "linear": curve::format_css_linear(b, n),
        "gsap": curve::format_gsap(b, name),
    }))
}

pub(crate) fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "curves.apply",
            "Apply Curve",
            [],
            None,
            "{bezier?: [x1, y1, x2, y2] | \"cubic-bezier(…)\" | \"linear(…)\" | GSAP CustomEase | preset name, preset?: id or name (built-in or user), transform?: reverse|mirror|flipY, scope?: pairs|whole (default pairs), dims?: [d…] | \"all\", stretch?: {seconds} | {frames} (the selection from its first key), merge?}",
            has_keys,
            apply
        ),
        query!(
            "curves.read",
            "Read Curve",
            "{layer?, path? (e.g. transform/position) | prop? (uid), time? (layer s of the pair's first key; default the selected pair), samples? (default 64)}",
            read
        ),
        query!("curves.presets", "Curve Presets", "{group?, tag?, favourites?: bool}", presets),
        cmd!(
            "curves.savePreset",
            "Save Curve Preset",
            [],
            None,
            "{name, bezier? | preset? (default: the selected pair's curve), transform?, tags?: [..], favourite?: bool}",
            always,
            save_preset
        ),
        cmd!("curves.deletePreset", "Delete Curve Preset", [], None, "{name}", always, delete_preset),
        cmd!("curves.import", "Import Curve Presets...", [], None, "{path (.flow JSON), replace?: bool}", always, import),
        cmd!("curves.export", "Export Curve Presets...", [], None, "{path (.flow), names?: [..]}", always, export),
        cmd!("curves.importScriptUi", "Import Ease Presets Library", [], None, "{replace?: bool}", always, import_scriptui),
        query!("curves.format", "Format Curve", "{bezier? | preset?, transform?, name? (GSAP), samples? (linear(), default 32)}", format),
    ]
}
