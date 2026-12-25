//! The checks of W5 `roundtrip-undo`: what a project renders and holds
//! is captured at one checkpoint and must come back bit for bit at later ones (after save and
//! reopen, undo-all and redo-all, an auto-save reopened). These compare within the run: the
//! frames are the included workflows' checkpoint frames (`$included`), re-rendered here, so W5
//! keeps no reference frames of W1's and W2's own (its checkpoints' renders are compared with
//! W5's references as usual).

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::fail;
use crate::workflow::{Check, HookCtx, StepCtx, read_json, subst, write_json};

/// The capture file in a checkpoint's folder.
const FILE: &str = "roundtrip.json";
/// The rate the comps' mixes are captured at.
const RATE: u32 = 48_000;

fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// One render to capture: a comp (resolved), its frames, and whether its mix counts.
struct Render {
    label: String,
    comp: Value,
    frames: Vec<i64>,
    audio: bool,
}

/// `args.renders` (`[{comp, frames?, audio?}]`), else the `$included` checkpoints (only those of
/// `args.workflow` when it is given).
fn renders(cx: &HookCtx<'_>) -> Result<Vec<Render>, String> {
    let from_args = cx.args.get("renders").and_then(Value::as_array);
    let list: Vec<(String, Value)> = match from_args {
        Some(a) => a.iter().enumerate().map(|(i, r)| (format!("render {}", i + 1), r.clone())).collect(),
        None => {
            let only = cx.args.get("workflow").and_then(Value::as_str);
            cx.vars
                .get("included")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|e| Some((e.get("checkpoint")?.as_str()?.to_string(), e.get("render").cloned().unwrap_or(Value::Null))))
                .filter(|(name, _)| only.is_none_or(|w| name.starts_with(&format!("{w}/"))))
                .collect()
        }
    };
    if list.is_empty() {
        return Err("nothing to capture: args.renders, or `$included` checkpoints (of args.workflow)".into());
    }
    list.into_iter()
        .map(|(label, r)| {
            let r = subst(&r, cx.vars).map_err(|e| format!("{label}: {e}"))?;
            let comp = r.get("comp").cloned().filter(|c| !c.is_null()).ok_or_else(|| format!("{label}: render.comp: which comp"))?;
            let frames = match r.get("frames") {
                None | Some(Value::Null) => vec![0],
                Some(v) => v.as_array().into_iter().flatten().map(Value::as_i64).collect::<Option<_>>().ok_or_else(|| format!("{label}: render.frames"))?,
            };
            let audio = r.get("audio").is_some_and(|a| !a.is_null() && *a != Value::Bool(false));
            Ok(Render { label, comp, frames, audio })
        })
        .collect()
}

/// What a capture holds: `frames` (`c<comp>/f<frame>` → hash of its RGBA), `audio` (`c<comp>` →
/// hash of its mix), `layers` (`c<comp>/l<layer>` → {comp, name, layer: the layer as saved}) and
/// `counts`.
fn capture(cx: &mut HookCtx<'_>, list: &[Render]) -> Result<Value, String> {
    let s = cx.backend.session().ok_or("not a headless session")?;
    let (mut frames, mut audio) = (BTreeMap::new(), BTreeMap::new());
    for r in list {
        let cid = s.resolve_comp(Some(&r.comp)).map_err(|e| format!("{}: {e}", r.label))?;
        let c = s.project.comp(cid).ok_or_else(|| format!("{}: no such comp", r.label))?;
        for f in &r.frames {
            let (w, h, px) = s.render_rgba8(cid, c.frame_rate.tick_of(*f), 0).map_err(|e| format!("{} frame {f}: {e}", r.label))?;
            frames.insert(format!("c{}/f{f}", cid.0), json!(format!("{w}x{h}:{}", sha(&px))));
        }
        if r.audio {
            let n = (c.duration.seconds() * f64::from(RATE)).round().max(0.0) as usize;
            let mix = effectcraft_render::audio::mix_comp(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, effectcraft_time::Tick(0), n, RATE);
            let bytes: Vec<u8> = mix.iter().flat_map(|v| v.to_le_bytes()).collect();
            audio.insert(format!("c{}", cid.0), json!(sha(&bytes)));
        }
    }
    let mut layers = Map::new();
    let (mut comps, mut count) = (0usize, 0usize);
    for item in s.project.items.values() {
        let effectcraft_project::ItemKind::Comp(c) = &item.kind else { continue };
        comps += 1;
        for l in &c.layers {
            count += 1;
            let saved = serde_json::to_value(l).map_err(|e| format!("layer {}: {e}", l.name))?;
            layers.insert(format!("c{}/l{}", item.id.0, l.id.0), json!({"comp": item.name, "name": l.name, "layer": saved}));
        }
    }
    Ok(json!({
        "frames": frames,
        "audio": audio,
        "layers": layers,
        "counts": {"comps": comps, "layers": count, "items": s.project.items.len()},
    }))
}

/// The first place two JSON values differ, as `path: old → new` (values cut short).
pub fn first_difference(a: &Value, b: &Value, path: &str) -> Option<String> {
    let short = |v: &Value| {
        let t = v.to_string();
        if t.chars().count() > 80 { format!("{}…", t.chars().take(80).collect::<String>()) } else { t }
    };
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            let mut keys: Vec<&String> = x.keys().chain(y.keys()).collect();
            keys.sort();
            keys.dedup();
            keys.into_iter().find_map(|k| match (x.get(k), y.get(k)) {
                (Some(p), Some(q)) => first_difference(p, q, &format!("{path}/{k}")),
                (Some(p), None) => Some(format!("{path}/{k}: {} → (gone)", short(p))),
                (None, Some(q)) => Some(format!("{path}/{k}: (none) → {}", short(q))),
                (None, None) => None,
            })
        }
        (Value::Array(x), Value::Array(y)) => x
            .iter()
            .zip(y)
            .enumerate()
            .find_map(|(i, (p, q))| first_difference(p, q, &format!("{path}/{i}")))
            .or_else(|| (x.len() != y.len()).then(|| format!("{path}: {} entries → {}", x.len(), y.len()))),
        _ if a == b => None,
        _ => Some(format!("{path}: {} → {}", short(a), short(b))),
    }
}

/// The checks of `now` against `then` (both [`capture`]s), named after `other`.
pub fn compare_captures(then: &Value, now: &Value, other: &str) -> Vec<Check> {
    let mut out = vec![];
    // Structure: counts, then every layer as saved (naming the first that differs).
    let name = format!("roundtrip structure vs {other}");
    let layer_problem = || -> Option<String> {
        if then["counts"] != now["counts"] {
            return Some(format!("counts {} vs {} in {other}", now["counts"], then["counts"]));
        }
        let (a, b) = (then["layers"].as_object()?, now["layers"].as_object()?);
        for (k, old) in a {
            let label = format!("comp `{}` layer `{}` ({k})", old["comp"].as_str().unwrap_or("?"), old["name"].as_str().unwrap_or("?"));
            match b.get(k) {
                None => return Some(format!("{label} is gone")),
                Some(new) => {
                    if let Some(d) = first_difference(&old["layer"], &new["layer"], "") {
                        return Some(format!("{label}: {d}"));
                    }
                }
            }
        }
        b.iter()
            .find(|(k, _)| !a.contains_key(*k))
            .map(|(k, new)| format!("comp `{}` layer `{}` ({k}) is new", new["comp"].as_str().unwrap_or("?"), new["name"].as_str().unwrap_or("?")))
    };
    out.push(match (then["layers"].as_object(), now["layers"].as_object()) {
        (Some(_), Some(_)) => match layer_problem() {
            None => Check::structure(&name, true, format!("{} as in {other}", now["counts"])),
            Some(p) => Check::structure(&name, false, p),
        },
        _ => Check::structure(&name, false, format!("no capture to compare in {other}")),
    });
    // Frames and mixes, bit for bit.
    for (what, key) in [("frames", "frames"), ("audio", "audio")] {
        let name = format!("roundtrip {what} vs {other}");
        let (Some(a), Some(b)) = (then[key].as_object(), now[key].as_object()) else {
            out.push(Check::structure(&name, false, format!("no {what} captured")));
            continue;
        };
        let differ: Vec<&String> = a.iter().filter(|(k, v)| b.get(*k) != Some(*v)).map(|(k, _)| k).chain(b.keys().filter(|k| !a.contains_key(*k))).collect();
        out.push(if differ.is_empty() {
            Check::structure(&name, true, format!("{} identical", a.len()))
        } else {
            let shown: Vec<&str> = differ.iter().take(6).map(|k| k.as_str()).collect();
            Check::structure(&name, false, format!("{} of {} differ: {}", differ.len(), a.len().max(b.len()), shown.join(", ")))
        });
    }
    out
}

/// `{"hook": "roundtrip", "args": {capture: true | same_as: checkpoint, workflow?: name, renders?:
/// [{comp, frames?, audio?}]}}`: renders every included checkpoint's sampled frames (`$included`,
/// only `workflow`'s when given; or `renders`), mixes the comps of those with `render.audio`, and
/// records every layer of every comp as it would be saved. `capture` stores that in this
/// checkpoint's folder; `same_as` compares it with what the earlier checkpoint captured: the
/// counts and every layer (a difference names the comp, the layer and the first property that
/// changed), each frame's pixels and each mix, bit for bit.
pub fn roundtrip(cx: &mut HookCtx<'_>) -> Vec<Check> {
    const NAME: &str = "roundtrip";
    let list = match renders(cx) {
        Ok(l) => l,
        Err(e) => return fail(NAME, e),
    };
    let now = match capture(cx, &list) {
        Ok(v) => v,
        Err(e) => return fail(NAME, e),
    };
    if let Err(e) = write_json(&cx.dir.join(FILE), &now) {
        return fail(NAME, e);
    }
    if cx.args.get("capture").and_then(Value::as_bool) == Some(true) {
        let frames = now["frames"].as_object().map_or(0, Map::len);
        return vec![Check::structure(
            "roundtrip capture",
            true,
            format!("{frames} frames, {} mixes, {}", now["audio"].as_object().map_or(0, Map::len), now["counts"]),
        )];
    }
    let Some(other) = cx.args.get("same_as").and_then(Value::as_str) else { return fail(NAME, "args: capture: true, or same_as: an earlier checkpoint") };
    let Some(then) = cx.dir.parent().and_then(|p| read_json(&p.join(other).join(FILE))) else {
        return fail(NAME, format!("`{other}` captured nothing (is it an earlier checkpoint with roundtrip capture?)"));
    };
    compare_captures(&then, &now, other)
}

/// `{"hook": "autosave_folder", "args": {folder}}` (a hook step): the session's auto-saves go to
/// `folder` (created), as the MCP server isolates them (`autosave_folder_override`, a session
/// field no command sets). The CPU session has no settings store, so nothing else would.
pub fn autosave_folder(cx: &mut StepCtx<'_>) -> Result<Value, String> {
    let folder = cx.args.get("folder").and_then(Value::as_str).filter(|f| !f.trim().is_empty()).ok_or("args.folder: a folder")?;
    let path = Path::new(folder);
    std::fs::create_dir_all(path).map_err(|e| format!("{folder}: {e}"))?;
    let s = cx.backend.session().ok_or("not a headless session")?;
    s.autosave_folder_override = Some(path.to_path_buf());
    Ok(json!({"folder": folder}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::refs::Dirs;
    use crate::workflow::{Runner, Workflow};

    /// A test-only hook step: drops the last keyframe of the first animated property of layer
    /// `layer` in the project file at `path` (a reopen that loses a key).
    fn drop_last_key(cx: &mut StepCtx<'_>) -> Result<Value, String> {
        fn walk(v: &mut Value, layer: &str, inside: bool) -> bool {
            match v {
                Value::Object(m) => {
                    let here = inside || m.get("name").and_then(Value::as_str) == Some(layer) && m.contains_key("props");
                    if here
                        && let Some(Value::Array(keys)) = m.get_mut("keys")
                        && keys.len() >= 2
                    {
                        keys.pop();
                        return true;
                    }
                    m.values_mut().any(|x| walk(x, layer, here))
                }
                Value::Array(a) => a.iter_mut().any(|x| walk(x, layer, inside)),
                _ => false,
            }
        }
        let path = cx.args.get("path").and_then(Value::as_str).ok_or("args.path")?;
        let layer = cx.args.get("layer").and_then(Value::as_str).ok_or("args.layer")?;
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        if !walk(&mut v, layer, false) {
            return Err(format!("no keyframes on layer `{layer}`"));
        }
        std::fs::write(path, v.to_string()).map_err(|e| e.to_string())?;
        Ok(json!({"dropped": true}))
    }

    const FIXTURE: &str = r##"{"steps": [
      {"cmd": "comp.new", "params": {"name": "Fix", "width": 32, "height": 18, "frameRate": 30, "duration": 1}, "as": "comp"},
      {"cmd": "layer.newSolid", "params": {"name": "Red", "color": "#ff0000"}, "as": "red"},
      {"cmd": "prop.addKey", "params": {"layer": "$red.layer", "path": "transform/opacity", "time": 0, "value": 0}},
      {"cmd": "prop.addKey", "params": {"layer": "$red.layer", "path": "transform/opacity", "time": 0.5, "value": 100}},
      {"checkpoint": "built", "render": {"comp": "$comp.comp", "frames": [0]}, "checks": [
        {"hook": "roundtrip", "args": {"capture": true, "renders": [{"comp": "$comp.comp", "frames": [0, 10, 20]}]}}
      ]},
      {"cmd": "file.saveAs", "params": {"path": "${run.work}/fixture.ecproj"}},
      {"hook": "drop_last_key", "args": {"path": "${run.work}/fixture.ecproj", "layer": "Red"}},
      {"tool": "open_project", "params": {"new": true}},
      {"cmd": "file.open", "params": {"path": "${run.work}/fixture.ecproj"}},
      {"checkpoint": "reopened", "render": {"comp": "$comp.comp", "frames": [0]}, "checks": [
        {"hook": "roundtrip", "args": {"same_as": "built", "renders": [{"comp": "$comp.comp", "frames": [0, 10, 20]}]}}
      ]}
    ]}"##;

    fn runner() -> Runner {
        let mut r = Runner::new();
        r.register("roundtrip", roundtrip).register_step("drop_last_key", drop_last_key).register_step("autosave_folder", autosave_folder);
        r
    }

    /// The plan's test: a reopen that loses one keyframe fails the structure check, naming the
    /// layer, and the frames it changed; a clean save and reopen passes.
    #[test]
    fn roundtrip_detects_a_lost_property() {
        let clean = Workflow::parse(
            "roundtrip-clean",
            &FIXTURE.replace(
                r##"      {"hook": "drop_last_key", "args": {"path": "${run.work}/fixture.ecproj", "layer": "Red"}},
"##,
                "",
            ),
        )
        .unwrap();
        let r = runner().run(&clean, &Dirs::scratch("roundtrip-clean"));
        assert!(r.error.is_none(), "{:?}", r.error);
        assert!(r.checkpoints.iter().all(|c| c.structure_ok()), "{:?}", r.checkpoints.iter().map(|c| &c.checks).collect::<Vec<_>>());
        let broken = Workflow::parse("roundtrip-broken", FIXTURE).unwrap();
        let r = runner().run(&broken, &Dirs::scratch("roundtrip-broken"));
        assert!(r.error.is_none(), "{:?}", r.error);
        let reopened = &r.checkpoints[1];
        let structure = reopened.checks.iter().find(|c| c.name == "roundtrip structure vs built").unwrap();
        assert!(!structure.pass && structure.detail.contains("layer `Red`") && structure.detail.contains("keys"), "{}", structure.detail);
        let frames = reopened.checks.iter().find(|c| c.name == "roundtrip frames vs built").unwrap();
        assert!(!frames.pass, "frame 20 (opacity 100 at 0.5 s) changes: {}", frames.detail);
    }

    #[test]
    fn the_first_difference_names_the_path() {
        let a = json!({"props": {"opacity": {"keys": [1, 2]}}, "name": "Red"});
        assert_eq!(first_difference(&a, &a, ""), None);
        let b = json!({"props": {"opacity": {"keys": [1]}}, "name": "Red"});
        assert_eq!(first_difference(&a, &b, "").as_deref(), Some("/props/opacity/keys: 2 entries → 1"));
        let c = json!({"props": {"opacity": {"keys": [1, 3]}}, "name": "Red"});
        assert_eq!(first_difference(&a, &c, "").as_deref(), Some("/props/opacity/keys/1: 2 → 3"));
        assert_eq!(first_difference(&a, &json!({"name": "Red"}), "").as_deref().map(|d| d.starts_with("/props: ")), Some(true));
    }

    #[test]
    fn the_autosave_folder_step_sets_the_session_override() {
        let text = r##"{"steps": [
          {"cmd": "comp.new", "params": {"name": "A", "width": 32, "height": 18, "frameRate": 30, "duration": 0.1}, "as": "comp"},
          {"cmd": "file.saveAs", "params": {"path": "${run.work}/a.ecproj"}},
          {"hook": "autosave_folder", "args": {"folder": "${run.dir}/autosave"}},
          {"cmd": "file.autoSave", "as": "saved"},
          {"cmd": "file.recoveryInfo", "as": "rec"},
          {"checkpoint": "a", "checks": [{"eq": ["$rec.latestOnDisk", "$saved.path"], "name": "the auto-save is the latest on disk"}]}
        ]}"##;
        let wf = Workflow::parse("autosave-folder", text).unwrap();
        let r = runner().run(&wf, &Dirs::scratch("autosave-folder"));
        assert!(r.error.is_none(), "{:?}", r.error);
        assert!(r.checkpoints[0].structure_ok(), "{:?}", r.checkpoints[0].checks);
        let folder = r.dir.join("autosave");
        assert!(std::fs::read_dir(&folder).map(|d| d.count()).unwrap_or(0) >= 1, "nothing in {}", folder.display());
    }
}
