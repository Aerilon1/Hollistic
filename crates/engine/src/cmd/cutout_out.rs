//! What you do with a finished Remove Background:
//! `cutout.useMasks` (the layer's masks after the model), `cutout.toLayer` (Cut Out to New
//! Layer), `cutout.toMasks` (Convert to Masks), `cutout.freeze` / `cutout.unfreeze` (the
//! finished matte in a sidecar folder, `autocutout::frozen`). A submodule of `cutout.rs` (its
//! helpers); the frames are read through `crate::effect_frame`. Each is one undo step.

use effectcraft_effects::autocutout::frozen;
use effectcraft_keyframe::{Interp, Keyframe};
use effectcraft_path::trace::{TraceOpts, Traced};
use effectcraft_project::build;
use effectcraft_project::{GroupKind, MaskMode, Node as PropNode};
use effectcraft_time::Tick;
use rayon::prelude::*;
use std::sync::atomic::AtomicU64;

use super::*;

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "cutout.useMasks",
            "Remove Background Masks",
            [],
            None,
            "{layer?, effect?, include?: [mask index], exclude?: [mask index] (1-based, at most 4 each)}: the layer's masks add (include) or take away (exclude) their area after the model and before the overrides; the masks named are set to mode None so they don't cut the layer before the effect (one undo step)",
            has_cutout,
            use_masks
        ),
        cmd!(
            "cutout.toLayer",
            "Cut Out to New Layer",
            [],
            None,
            "{layer?, effect?}: duplicates the layer directly above as “<name> Cutout” with Remove Background (Replace Alpha) and removes the effect from the original, which shows the full shot underneath (one undo step; the copy uses the same masks)",
            has_cutout,
            to_layer
        ),
        cmd!(
            "cutout.toMasks",
            "Convert to Masks",
            [],
            None,
            "{layer?, effect?, range?: [from, to] (source frames; default the span), tolerance? (px, 1), object? (id; default each visible one), wait?}: traces the cutout on every frame into one animated mask per object (a path key per frame) and turns the Remove Background off (one undo step; a background job unless `wait`). A frozen cutout whose every frame renders frozen traces the frozen matte (`object` ignored; reply `frozen: true`)",
            has_cutout,
            to_masks
        ),
        cmd!(
            "cutout.freeze",
            "Freeze Remove Background",
            [],
            None,
            "{layer?, effect?, wait?, auto? (Hollistic: the automatic freeze after a run: in the cache folder, no undo step, ended by the next prompt edit)}: writes the finished matte of every frame of the span to <project folder>\\Cutout\\<name>_Cutout_<k>\\; the effect then renders those frames, whatever the model, the mask cache or later prompt edits say (one undo step; the project must be saved; a background job unless `wait`)",
            has_cutout,
            freeze
        ),
        cmd!(
            "cutout.unfreeze",
            "Unfreeze Remove Background",
            [],
            None,
            "{layer?, effect?}: the effect renders the live cutout again (the frozen frames stay on disk)",
            has_frozen,
            unfreeze
        ),
    ]
    .into_iter()
    .chain(edges::specs())
    .collect()
}

// Refine Remove Background Edges (the soft alphas in a background job).
#[path = "cutout_edges.rs"]
mod edges;

/// The first selected layer's first Remove Background (with its params), if any.
fn selected_cutout(s: &Session) -> Option<effectcraft_effects::Params> {
    let comp = s.active_comp()?;
    let lid = s.state.selected_layers.first()?;
    let g = comp.layer(*lid)?.effects()?.groups().find(|g| g.match_id == ac::ID)?;
    Some(crate::roto::params_static(g))
}

/// Enabled with a Remove Background on the selected layer (the Layer ▸ Remove Background rows).
pub(crate) fn has_cutout(s: &Session) -> std::result::Result<(), String> {
    has_comp(s)?;
    selected_cutout(s).map(|_| ()).ok_or_else(|| "select a layer with Remove Background".into())
}

fn has_frozen(s: &Session) -> std::result::Result<(), String> {
    has_comp(s)?;
    match selected_cutout(s) {
        Some(p) if frozen::is_frozen(&p) => Ok(()),
        Some(_) => Err("Remove Background isn't frozen".into()),
        None => Err("select a layer with Remove Background".into()),
    }
}

/// `p[k]` as 1-based mask indices (at most [`ac::MASK_SLOTS`]), checked against the layer's masks.
fn indices(p: &Value, k: &str, masks: usize, cmd: &str) -> Result<Option<Vec<usize>>> {
    let Some(v) = p.get(k).filter(|v| !v.is_null()) else { return Ok(None) };
    let a = v.as_array().ok_or_else(|| bad(cmd, format!("`{k}` is a list of mask indices (1-based)")))?;
    let mut out = vec![];
    for x in a {
        let i = x
            .as_u64()
            .and_then(|i| usize::try_from(i).ok())
            .filter(|i| *i >= 1 && *i <= masks)
            .ok_or_else(|| bad(cmd, format!("`{k}`: the layer has {masks} mask(s); indices are 1-based")))?;
        if !out.contains(&i) {
            out.push(i);
        }
    }
    if out.len() > ac::MASK_SLOTS {
        return Err(bad(cmd, format!("`{k}`: at most {} masks", ac::MASK_SLOTS)));
    }
    Ok(Some(out))
}

fn use_masks(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "cutout.useMasks";
    let (cid, lid, uid, _) = existing(s, p, cmd)?;
    let n = s.project.comp(cid).and_then(|c| c.layer(lid)).and_then(|l| l.masks()).map_or(0, |m| m.groups().count());
    let inc = indices(p, "include", n, cmd)?;
    let exc = indices(p, "exclude", n, cmd)?;
    if inc.is_none() && exc.is_none() {
        return Err(bad(cmd, "give `include` and / or `exclude` (mask indices)"));
    }
    let (i2, e2) = (inc.clone(), exc.clone());
    s.edit("Remove Background Masks", None, |proj, _| {
        let l = layer_mut(proj, cid, lid)?;
        let g = l.props.find_group_mut(uid).ok_or_else(|| EngineError::Other("the Remove Background effect is gone".into()))?;
        for (prefix, list) in [("include", &i2), ("exclude", &e2)] {
            let Some(list) = list else { continue };
            let sub = g.sub_mut(prefix).ok_or_else(|| bad(cmd, "this effect has no mask slots (reopen the project to update it)"))?;
            for k in 1..=ac::MASK_SLOTS {
                if let Some(pr) = sub.get_mut(&format!("mask{k}")) {
                    pr.value = KV::Scalar(list.get(k - 1).map_or(0.0, |i| *i as f64));
                    pr.keys.clear();
                }
            }
        }
        // AE applies masks before effects: the masks the cutout reads must not cut the layer.
        let used: Vec<usize> = i2.iter().chain(e2.iter()).flatten().copied().collect();
        if let Some(masks) = l.props.sub_mut("masks") {
            for (k, m) in masks.children.iter_mut().filter_map(|c| if let PropNode::Group(g) = c { Some(g) } else { None }).enumerate() {
                if used.contains(&(k + 1))
                    && let GroupKind::Mask { ref mut mode, .. } = m.kind
                {
                    *mode = MaskMode::None;
                }
            }
        }
        Ok(())
    })?;
    Ok(json!({"layer": lid.0, "effect": uid, "include": inc, "exclude": exc}))
}

fn to_layer(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "cutout.toLayer";
    let (cid, lid, uid, _) = existing(s, p, cmd)?;
    let layer = s.project.comp(cid).and_then(|c| c.layer(lid)).ok_or(EngineError::NoComp)?;
    let k = crate::effect_frame::effect_index(layer, uid).ok_or_else(|| bad(cmd, "the Remove Background effect is gone"))?;
    let (copy, cuid) = s.edit("Cut Out to New Layer", None, |proj, st| {
        let mut next = proj.next_id;
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let i = comp.layers.iter().position(|l| l.id == lid).ok_or(EngineError::NoComp)?;
        let mut l = comp.layers[i].clone();
        crate::commands::edit::reid(&mut l, &mut next);
        l.name = comp.unique_layer_name(&format!("{} Cutout", comp.layers[i].name));
        // The copy keeps the cutout, as Replace Alpha.
        let cuid = {
            let g =
                l.props.sub_mut("effects").and_then(|fx| fx.children.iter_mut().filter_map(|c| if let PropNode::Group(g) = c { Some(g) } else { None }).nth(k));
            let g = g.ok_or_else(|| bad(cmd, "the Remove Background effect is gone"))?;
            if let Some(pr) = g.get_mut("output") {
                pr.value = KV::Enum(0);
                pr.keys.clear();
            }
            g.uid
        };
        // The original shows the full shot.
        if let Some(fx) = comp.layers[i].props.sub_mut("effects") {
            fx.children.retain(|c| !matches!(c, PropNode::Group(g) if g.uid == uid));
        }
        let id = l.id;
        comp.layers.insert(i, l);
        proj.next_id = next;
        st.selected_layers = vec![id];
        Ok((id, cuid))
    })?;
    Ok(json!({"layer": copy.0, "effect": cuid, "original": lid.0}))
}

/// The source frames of instance `uid` on `lid` to work on (the layer's frames ∩ the data's span
/// ∩ `range`), each with the first comp time showing it, in source order.
fn frames(s: &Session, cid: ItemId, lid: LayerId, uid: Uid, range: Option<[i64; 2]>, cmd: &str) -> Result<Vec<(i64, Tick)>> {
    let inp = crate::cutout_job::inputs(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, s.time_of(cid), range).map_err(EngineError::Other)?;
    let [mut lo, mut hi] = inp.span;
    if let Some([a, b]) = inp.data.span {
        (lo, hi) = (lo.max(a), hi.min(b));
    }
    let mut out: Vec<(i64, Tick)> = vec![];
    for (t, f) in crate::cutout_job::shown_frames(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid) {
        if let Some(f) = f.filter(|f| *f >= lo && *f <= hi)
            && !out.iter().any(|(g, _)| *g == f)
        {
            out.push((f, t));
        }
    }
    out.sort_by_key(|(f, _)| *f);
    if out.is_empty() {
        return Err(bad(cmd, "no frame of the cutout's span is on the layer"));
    }
    Ok(out)
}

fn range_p(p: &Value, cmd: &str) -> Result<Option<[i64; 2]>> {
    match p.get("range").filter(|v| !v.is_null()) {
        Some(v) => {
            let a: Vec<i64> = v.as_array().map(|a| a.iter().filter_map(Value::as_i64).collect()).unwrap_or_default();
            let [from, to] = a[..] else { return Err(bad(cmd, "`range` is [from, to] (source frames)")) };
            Ok(Some([from.min(to), from.max(to)]))
        }
        None => Ok(None),
    }
}

/// The `keep` largest filled outlines of a frame, largest first (one mask per object).
fn largest(outlines: Vec<Traced>, keep: usize) -> Vec<Traced> {
    let mut filled: Vec<Traced> = outlines.into_iter().filter(|t| t.depth % 2 == 0).collect();
    filled.sort_by(|a, b| b.area.abs().total_cmp(&a.area.abs()));
    filled.truncate(keep);
    filled
}

/// Convert to Masks' and Freeze's job kind in Window ▸ Progress: both run as
/// background tasks (progress, cancel; `wait: true` runs them before answering, as scripts and
/// tests do), so a long shot doesn't hold the app.
pub const JOB_KIND: &str = "cutoutOutput";

/// One frame finished of `n`: the task's progress and message; `false` once cancelled.
fn step(ctl: &crate::jobs::TaskCtl, done: &AtomicU64, n: u64, what: &str) -> bool {
    let d = done.fetch_add(1, Ordering::Relaxed) + 1;
    ctl.message(format!("{what}… {d} / {n} frames"));
    ctl.progress(d, n)
}

fn cancelled() -> String {
    crate::render_queue::CANCELLED.to_string()
}

fn to_masks(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "cutout.toMasks";
    let (cid, lid, uid, d) = existing(s, p, cmd)?;
    let frames = frames(s, cid, lid, uid, range_p(p, cmd)?, cmd)?;
    // A frozen cutout whose every frame renders frozen converts the frozen matte
    // (all objects together, whatever the prompts say now): what the viewer shows.
    // review — a frame outside the frozen ones, or a setting changed since Freeze, renders live.
    let fz = {
        let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
        let l = comp.layer(lid).ok_or(EngineError::NoComp)?;
        let g = l.props.find_group(uid).ok_or_else(|| bad(cmd, "the Remove Background effect is gone"))?;
        let (size, fps) = (crate::roto::layer_size(&s.project, comp, l), comp.frame_rate.as_f64());
        frames.iter().all(|(f, t)| frozen::current(&crate::roto::params_at(&s.project, cid, l, g, *t, s.expr.as_deref()), size, fps, *f))
    };
    // The frozen matte doesn't tell the objects apart: its largest shapes (one
    // mask each, as many as objects, ranked per frame), so a second object isn't dropped.
    let keep = if fz { d.objects.len().max(1) } else { 1 };
    let objects: Vec<(u32, String)> = if fz {
        vec![(0, String::new())]
    } else {
        match p.get("object").filter(|v| !v.is_null()) {
            Some(v) => {
                let id = v.as_u64().and_then(|v| u32::try_from(v).ok()).ok_or_else(|| bad(cmd, "`object` is an object id"))?;
                let o = d.object(id).ok_or_else(|| bad(cmd, format!("no object {id}")))?;
                vec![(o.id, o.name.clone())]
            }
            None => d.objects.iter().filter(|o| o.visible).map(|o| (o.id, o.name.clone())).collect(),
        }
    };
    if objects.is_empty() {
        return Err(bad(cmd, "the cutout has no visible object"));
    }
    let o =
        TraceOpts { threshold: 0.5, tolerance: f_p(p, "tolerance").filter(|v| v.is_finite()).unwrap_or(1.0).max(0.01), min_area: 10.0, corner_roundness: 0.5 };
    let layer = s.project.comp(cid).and_then(|c| c.layer(lid)).ok_or(EngineError::NoComp)?.clone();
    let k = crate::effect_frame::effect_index(&layer, uid).ok_or_else(|| bad(cmd, "the Remove Background effect is gone"))?;
    let times: Vec<Tick> = frames.iter().map(|(_, t)| layer.layer_time(*t)).collect();
    let (project, footage, expr) = (s.project.clone(), s.footage.clone(), s.expr.clone());
    let wait = b_p(p, "wait").unwrap_or(false);
    let name = layer.name.clone();
    s.spawn_task(JOB_KIND, format!("Convert to Masks: {name}"), wait, move |ctl| {
        // Each object alone (the others hidden), as Replace Alpha, through the effect.
        let mut traced: Vec<(String, Vec<Option<Traced>>)> = vec![];
        let ai = effectcraft_render::ai::Analysis::new("Convert to Masks");
        let n = (frames.len() * objects.len()) as u64;
        let done = AtomicU64::new(0);
        for (id, oname) in &objects {
            let mut proj: effectcraft_project::Project = (*project).clone();
            let mut solo = d.clone();
            solo.objects.iter_mut().for_each(|x| x.visible = x.id == *id);
            let g = layer_mut(&mut proj, cid, lid).map_err(|e| e.to_string())?.props.find_group_mut(uid).ok_or("the Remove Background effect is gone")?;
            if !fz && let Some(pr) = g.get_mut(ac::DATA) {
                pr.value = KV::Str(solo.to_json());
                pr.keys.clear();
            }
            if let Some(pr) = g.get_mut("output") {
                pr.value = KV::Enum(0);
                pr.keys.clear();
            }
            if !fz && let Some(pr) = g.get_mut(frozen::FROZEN) {
                pr.value = KV::Str(String::new()); // trace the cutout itself
            }
            let comp = proj.comp(cid).ok_or("the composition is gone")?;
            let l = comp.layer(lid).ok_or("the layer is gone")?;
            let mut r = Renderer::new(&proj, footage.as_ref(), RenderOpts::default());
            r.expr = expr.as_deref();
            let (r, expr) = (&r, expr.as_deref());
            let per: Vec<std::result::Result<Vec<Traced>, String>> = frames
                .par_iter()
                .map(|(_, t)| {
                    if ctl.cancelled() {
                        return Err(cancelled());
                    }
                    let got = ai.run(|| crate::effect_frame::effect_frame(r, &proj, cid, comp, l, *t, k + 1, expr)).map_or(vec![], |(img, off)| {
                        // The shift negated, as in `autotrace::run` (upstream's offset sign)
                        largest(
                            crate::commands::autotrace::trace_frame(&img, [-off[0], -off[1]], crate::commands::autotrace::Channel::Alpha, false, 0.0, &o),
                            keep,
                        )
                    });
                    if !step(ctl, &done, n, "Tracing") {
                        return Err(cancelled());
                    }
                    Ok(got)
                })
                .collect();
            if ctl.cancelled() {
                return Err(cancelled());
            }
            let per: Vec<Vec<Traced>> = per.into_iter().collect::<std::result::Result<_, _>>()?;
            let ranks = per.iter().map(Vec::len).max().unwrap_or(0).max(1);
            let mut shapes: Vec<Vec<Option<Traced>>> = (0..ranks).map(|_| Vec::with_capacity(per.len())).collect();
            for frame in per {
                let mut frame = frame.into_iter();
                shapes.iter_mut().for_each(|c| c.push(frame.next()));
            }
            traced.extend(shapes.into_iter().map(|c| (oname.clone(), c)));
        }
        // Nothing read under a failed AI step is kept.
        if let Some(why) = ai.ticket().first_failure() {
            return Err(format!("{why}; no mask was made (propagate the cutout first)"));
        }
        if traced.iter().all(|(_, v)| v.iter().all(Option::is_none)) {
            return Err("nothing to trace: the cutout is empty".into());
        }
        let n_frames = frames.len();
        let apply: crate::jobs::Apply = Box::new(move |s: &mut Session| {
            let mut r = add_traced_masks(s, cid, lid, uid, &name, &traced, &times, n_frames)?;
            if fz {
                // Say what was traced.
                r["frozen"] = json!(true);
                r["toast"] = json!(format!("Converted the frozen matte of “{name}” to {} mask(s)", r["masks"]));
            }
            Ok(r)
        });
        Ok(apply)
    })
}

/// Convert to Masks' undo step: one animated mask per traced object, the Remove Background turned off.
#[allow(clippy::too_many_arguments)]
fn add_traced_masks(
    s: &mut Session,
    cid: ItemId,
    lid: LayerId,
    uid: Uid,
    name: &str,
    traced: &[(String, Vec<Option<Traced>>)],
    times: &[Tick],
    n_frames: usize,
) -> Result<Value> {
    let cmd = "cutout.toMasks";
    let made = traced.iter().filter(|(_, v)| v.iter().any(Option::is_some)).count();
    s.edit("Convert to Masks", None, |proj, _| {
        let mut next = proj.next_id;
        let l = layer_mut(proj, cid, lid)?;
        let masks = l.props.sub_mut("masks").ok_or_else(|| bad(cmd, "this layer can't have masks"))?;
        let base = masks.children.len();
        for (n, (oname, per)) in traced.iter().filter(|(_, v)| v.iter().any(Option::is_some)).enumerate() {
            let Some(first) = per.iter().flatten().next() else { continue };
            let label = if oname.trim().is_empty() { format!("Cutout {}", n + 1) } else { oname.clone() };
            let mut g = build::mask(&mut Ids(&mut next), &label, first.path.clone(), MaskMode::Add, build::MASK_COLORS[(base + n) % build::MASK_COLORS.len()]);
            if per.len() > 1 {
                if let Some(path) = g.get_mut("path") {
                    for (tr, lt) in per.iter().zip(times) {
                        if let Some(tr) = tr {
                            effectcraft_keyframe::set_key(&mut path.keys, Keyframe::new(*lt, KV::Path(tr.path.clone())));
                        }
                    }
                }
                // Frames without the object: the mask is off there.
                if per.iter().any(Option::is_none)
                    && let Some(op) = g.get_mut("opacity")
                {
                    for (tr, lt) in per.iter().zip(times) {
                        let mut key = Keyframe::new(*lt, KV::Scalar(if tr.is_some() { 100.0 } else { 0.0 }));
                        key.in_interp = Interp::Hold;
                        key.out_interp = Interp::Hold;
                        effectcraft_keyframe::set_key(&mut op.keys, key);
                    }
                }
            }
            masks.children.push(g.into());
        }
        let g = l.props.find_group_mut(uid).ok_or_else(|| EngineError::Other("the Remove Background effect is gone".into()))?;
        g.enabled = false;
        proj.next_id = next;
        Ok(())
    })?;
    Ok(json!({"layer": lid.0, "effect": uid, "masks": made, "frames": n_frames, "toast": format!("Converted “{name}” to {made} mask(s)")}))
}

/// `<project folder>\Cutout\<name>_Cutout_<k>` (the first `k` not taken), as Content-Aware Fill
/// names its folders. Unsaved projects are refused (no temporary folder).
fn sidecar(s: &Session, name: &str, cmd: &str) -> Result<std::path::PathBuf> {
    let base = s
        .path
        .as_deref()
        .and_then(|p| std::path::Path::new(p).parent().map(|d| d.join("Cutout")))
        .ok_or_else(|| bad(cmd, "Save the project first: the frozen frames go next to it"))?;
    let safe: String = name.chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
    (1..100_000).map(|k| base.join(format!("{safe}_Cutout_{k}"))).find(|d| !d.exists()).ok_or_else(|| bad(cmd, "no free Cutout folder"))
}

/// Remove what a Freeze that didn't finish wrote (its frames and its own, new folder).
fn remove_frozen(dir: &std::path::Path, frames: &[(i64, Tick)]) {
    for (f, _) in frames {
        let _ = std::fs::remove_file(dir.join(frozen::file_name(*f)));
    }
    let _ = std::fs::remove_file(dir.join(frozen::INDEX));
    let _ = std::fs::remove_dir(dir);
}

/// Hollistic: an automatic Freeze's folder: one per project and instance in the cache folder
/// (`<cache>\AutoCutout\<project>_<uid>`), emptied first, so repeated runs don't pile up frames.
fn auto_folder(s: &Session, uid: Uid, cmd: &str) -> Result<std::path::PathBuf> {
    let root = crate::cache_budget::cache_root(s).ok_or_else(|| bad(cmd, "no cache folder"))?;
    let project = s.path.as_deref().unwrap_or("unsaved").bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
    let dir = root.join("AutoCutout").join(format!("{project:016x}_{uid}"));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).map_err(|e| bad(cmd, format!("couldn't empty {}: {e}", dir.display())))?;
    }
    Ok(dir)
}

fn freeze(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "cutout.freeze";
    let (cid, lid, uid, _) = existing(s, p, cmd)?;
    let layer = s.project.comp(cid).and_then(|c| c.layer(lid)).ok_or(EngineError::NoComp)?.clone();
    if layer.props.find_group(uid).and_then(|g| g.get(frozen::FROZEN)).is_none() {
        return Err(bad(cmd, "this effect can't freeze (reopen the project to update it)"));
    }
    let auto = b_p(p, "auto").unwrap_or(false); // Hollistic
    if auto && let Some(why) = crate::cutout_job::auto_ready(s, cid, lid, uid) {
        return Ok(json!({"layer": lid.0, "effect": uid, "auto": true, "skipped": why}));
    }
    if auto && s.tasks.iter().any(|t| t.kind == JOB_KIND && t.label == format!("Getting playback ready: {}", layer.name) && !t.ctl.cancelled()) {
        return Ok(json!({"layer": lid.0, "effect": uid, "auto": true, "skipped": "running already"}));
    }
    // Hollistic: what an automatic Freeze was made from: it is dropped when the prompts changed meanwhile.
    let data_then = layer.props.find_group(uid).and_then(|g| g.get(ac::DATA)).map(|pr| pr.value.clone());
    let dir = if auto { auto_folder(s, uid, cmd)? } else { sidecar(s, &layer.name, cmd)? };
    // Kept relative to the project file too (a moved project folder).
    let rel = if auto {
        String::new()
    } else {
        s.path.as_deref().and_then(|p| std::path::Path::new(p).parent()).map(|d| frozen::relative_to(&dir, d)).unwrap_or_default()
    };
    let frames = frames(s, cid, lid, uid, None, cmd)?;
    let k = crate::effect_frame::effect_index(&layer, uid).ok_or_else(|| bad(cmd, "the Remove Background effect is gone"))?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let size = crate::roto::layer_size(&s.project, comp, &layer);
    let fps = comp.frame_rate.as_f64();
    // Made now, so a second Freeze started meanwhile takes the next folder.
    std::fs::create_dir_all(&dir).map_err(|e| bad(cmd, format!("couldn't make {}: {e}", dir.display())))?;
    let (project, footage, expr) = (s.project.clone(), s.footage.clone(), s.expr.clone());
    let wait = b_p(p, "wait").unwrap_or(false);
    let name = layer.name.clone();
    let label = if auto { format!("Getting playback ready: {name}") } else { format!("Freeze Remove Background: {name}") };
    s.spawn_task(JOB_KIND, label, wait, move |ctl| {
        let mut fz = match write_frozen(&project, footage.as_ref(), expr.as_deref(), cid, &layer, uid, k, size, fps, &frames, &dir, ctl, auto) {
            Ok(fz) => fz,
            Err(e) => {
                remove_frozen(&dir, &frames);
                return Err(e);
            }
        };
        fz.rel = rel;
        fz.auto = auto;
        let n = frames.len();
        let apply: crate::jobs::Apply = Box::new(move |s: &mut Session| {
            frozen::forget(&fz.folder);
            if auto {
                return auto_frozen(s, cid, lid, uid, &fz, data_then.as_ref(), n);
            }
            let json_v = fz.to_json();
            let set = s.edit("Freeze Remove Background", None, |proj, _| {
                let g =
                    layer_mut(proj, cid, lid)?.props.find_group_mut(uid).ok_or_else(|| EngineError::Other("the Remove Background effect is gone".into()))?;
                let pr = g.get_mut(frozen::FROZEN).ok_or_else(|| bad(cmd, "this effect can't freeze (reopen the project to update it)"))?;
                pr.value = KV::Str(json_v);
                pr.keys.clear();
                Ok(())
            });
            if let Err(e) = set {
                remove_frozen(&dir, &frames); // the effect went away meanwhile: nothing refers to them
                return Err(e);
            }
            Ok(json!({"layer": lid.0, "effect": uid, "folder": fz.folder, "frames": n, "range": fz.frames, "toast": format!("Froze {n} frames of “{name}”")}))
        });
        Ok(apply)
    })
}

/// Hollistic: an automatic Freeze lands with no undo step (it is a cache of the matte the prompts
/// make, as Roto Brush's tracked frames are), unless the prompts changed or a Freeze arrived
/// meanwhile.
fn auto_frozen(s: &mut Session, cid: ItemId, lid: LayerId, uid: Uid, fz: &frozen::Frozen, data_then: Option<&KV>, n: usize) -> Result<Value> {
    let p = std::sync::Arc::make_mut(&mut s.project);
    let g = p.comp_mut(cid).and_then(|c| c.layer_mut(lid)).and_then(|l| l.props.find_group_mut(uid));
    let kept = match g {
        Some(g) if g.get(ac::DATA).map(|pr| &pr.value) == data_then && frozen::frozen(&crate::roto::params_static(g)).is_none_or(|f| f.auto) => {
            g.get_mut(frozen::FROZEN).map(|pr| pr.value = KV::Str(fz.to_json())).is_some()
        }
        _ => false,
    };
    if kept {
        s.bump();
    } else {
        let _ = std::fs::remove_dir_all(&fz.folder);
    }
    Ok(json!({"layer": lid.0, "effect": uid, "folder": fz.folder, "frames": n, "range": fz.frames, "auto": true, "kept": kept}))
}

/// Freeze's work: the instance's live matte of every frame as a 16-bit PNG in `dir`, then the
/// index. Nothing read under a failed AI step (a frame still propagating) or after a cancel
/// is kept: an error, and the caller removes what was written.
#[allow(clippy::too_many_arguments)]
fn write_frozen(
    project: &effectcraft_project::Project,
    footage: &dyn effectcraft_render::FootageSource,
    expr: Option<&dyn effectcraft_render::ExprHost>,
    cid: ItemId,
    layer: &Layer,
    uid: Uid,
    k: usize,
    size: [f64; 2],
    fps: f64,
    frames: &[(i64, Tick)],
    dir: &std::path::Path,
    ctl: &crate::jobs::TaskCtl,
    auto: bool,
) -> std::result::Result<frozen::Frozen, String> {
    let comp = project.comp(cid).ok_or("the composition is gone")?;
    let g = layer.props.find_group(uid).ok_or("the Remove Background effect is gone")?;
    let (w, h) = (size[0].round().max(1.0) as u32, size[1].round().max(1.0) as u32);
    let mut r = Renderer::new(project, footage, RenderOpts::default());
    r.expr = expr;
    let r = &r;
    let ai = effectcraft_render::ai::Analysis::new("Freeze Remove Background");
    let n = frames.len() as u64;
    let done = AtomicU64::new(0);
    let made: Vec<std::result::Result<(i64, frozen::Entry), String>> = frames
        .par_iter()
        .map(|(f, t)| {
            if ctl.cancelled() {
                return Err(cancelled());
            }
            // Hollistic: an automatic Freeze makes the soft edges there and then (as Refine Edges
            // does), so it never keeps the hard edge drawn while they were missing.
            let frame = || crate::effect_frame::effect_frame(r, project, cid, comp, layer, *t, k + 1, expr);
            let (got, matte) =
                ai.run(|| frozen::capture(uid as u32, *f, || if auto { effectcraft_effects::autocutout::edges::refining(frame).0 } else { frame() }));
            got.ok_or_else(|| format!("source frame {f} couldn't be rendered"))?;
            // No matte handed over: the effect passed the layer through there (a full matte).
            let matte = matte.unwrap_or_else(|| effectcraft_effects::util::Plane { w: w as usize, h: h as usize, data: vec![1.0; (w * h) as usize] });
            let matte = if (matte.w, matte.h) == (w as usize, h as usize) {
                matte
            } else {
                effectcraft_effects::util::guided::resample(
                    &matte,
                    (w as usize, h as usize),
                    effectcraft_effects::util::guided::Mapping::fit((matte.w, matte.h), (w as usize, h as usize)),
                    None,
                )
            };
            let v = frozen::quantize(&matte);
            let png = frozen::encode(&v, w, h)?;
            std::fs::write(dir.join(frozen::file_name(*f)), png).map_err(|e| e.to_string())?;
            let params = crate::roto::params_at(project, cid, layer, g, *t, expr);
            if !step(ctl, &done, n, "Freezing") {
                return Err(cancelled());
            }
            Ok((*f, frozen::Entry { sum: frozen::plane_sum(&v), key: frozen::key(&params, size, fps) }))
        })
        .collect();
    if ctl.cancelled() {
        return Err(cancelled());
    }
    // Nothing made under a failed AI step (a frame still propagating) is kept.
    if let Some(why) = ai.ticket().first_failure() {
        return Err(format!("{why}; nothing was frozen (propagate the cutout first)"));
    }
    if let Some(why) = made.iter().find_map(|m| m.as_ref().err().cloned()) {
        return Err(why);
    }
    let index = frozen::Index { size: [w, h], frames: made.into_iter().flatten().collect() };
    let bytes = serde_json::to_vec(&index).map_err(|e| e.to_string())?;
    std::fs::write(dir.join(frozen::INDEX), &bytes).map_err(|e| format!("couldn't write the index: {e}"))?;
    let first = frames.first().map_or(0, |(f, _)| *f);
    let last = frames.last().map_or(0, |(f, _)| *f);
    Ok(frozen::Frozen { folder: dir.to_string_lossy().to_string(), rel: String::new(), frames: [first, last], checksum: frozen::checksum(&bytes), auto: false })
}

fn unfreeze(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "cutout.unfreeze";
    let (cid, lid, uid, _) = existing(s, p, cmd)?;
    let (_, g) = instance(s, cid, lid, uid)?;
    let Some(fz) = frozen::frozen(&crate::roto::params_static(g)) else { return Ok(json!({"layer": lid.0, "effect": uid, "frozen": false})) };
    s.edit("Unfreeze Remove Background", None, |proj, _| {
        let g = layer_mut(proj, cid, lid)?.props.find_group_mut(uid).ok_or_else(|| EngineError::Other("the Remove Background effect is gone".into()))?;
        if let Some(pr) = g.get_mut(frozen::FROZEN) {
            pr.value = KV::Str(String::new());
        }
        Ok(())
    })?;
    frozen::forget(&fz.folder);
    Ok(json!({"layer": lid.0, "effect": uid, "frozen": false, "folder": fz.folder}))
}
