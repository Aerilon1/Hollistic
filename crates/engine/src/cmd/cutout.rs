//! Remove Background's editing commands.
//!
//! The prompts live in the effect's hidden Data parameter ([`CutoutData`]); every command here
//! edits it as one undo step (drags merge by `merge`). Times are comp times (`time`, default the
//! comp's current time), converted to the layer's **source frame** the way the effect's host
//! sees it (`LayerDepthHost`), so a prompt stays on the picture it was made on when the layer is
//! moved, trimmed or retimed. Points are source pixels (= layer pixels of a footage or precomp
//! layer). `cutout.pick` applies Remove Background at the top of the layer's effects on the first
//! prompt (one undo step together, as `objectMatte.apply` does). Making the masks is the
//! worker's and propagation's.
//!
//! After an edit the frame's mask is decoded (`render::cutout_model`, through
//! the installed model): before the reply with `wait`, else on a background thread (the viewer
//! redraws when it lands). The reply's `mask` says which (`ready` / `queued` / `failed` /
//! `unavailable`) and whether the frame's embedding was `cached` or is `computing`.
//!
//! `cutout.propagate` / `cutout.cancel`: the propagation job (`crate::cutout_job`).
//!
//! Corrections become anchors (a prompt on a frame that isn't one starts from the
//! frame's current mask), `cutout.override` (Force In / Force Out), `cutout.setSpan`,
//! `cutout.problems` and `cutout.nextProblem` / `cutout.previousProblem`.
//!
//! The outputs (`cutout.useMasks`, `cutout.toLayer`, `cutout.toMasks`,
//! `cutout.freeze`, `cutout.unfreeze`): `cutout_out.rs`.

use effectcraft_effects::autocutout::{self as ac, CutoutData, Prompt, Stroke};
use effectcraft_keyframe::Value as KV;
use effectcraft_project::build::Ids;
use effectcraft_project::{ItemId, Layer, LayerId, PropGroup, Uid};
use effectcraft_render::{EvalCtx, LayerDepthHost, RenderOpts, Renderer};
use effectcraft_track::cutout::overrides::Duration;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use super::{CommandSpec, always, b_p, bad, f_p, has_comp, layer_mut, layer_p, merge_p, str_p};
use crate::{EngineError, Result, Session, cmd, query};

pub fn specs() -> Vec<CommandSpec> {
    let mut v = vec![
        cmd!(
            "cutout.pick",
            "Remove Background: Pick",
            [],
            None,
            "{layer?, effect? (uid), time? (comp seconds; default now), point?: [x, y], box?: [x0, y0, x1, y1] (source pixels; one or both), object? (id, or \"new\"; default the first, Object 1 when there is none), wait? (decode the mask before answering)}: the frame's prompts of that object become this one; applies Remove Background on the first pick",
            has_comp,
            pick
        ),
        cmd!(
            "cutout.point",
            "Remove Background: Point",
            [],
            None,
            "{layer?, effect?, time?, x, y (source pixels), positive? (default true), object?, merge?, wait?}: adds a point to the frame's anchor; it refines the mask the anchor's earlier prompts made (kept with the project), so when adding several in a row pass `wait` on each: a point sent while the previous one still decodes refines from the mask before that",
            has_comp,
            point
        ),
        cmd!(
            "cutout.stroke",
            "Remove Background: Stroke",
            [],
            None,
            "{layer?, effect?, time?, positive? (default true), radius (source px), points: [[x, y], …], object?, merge?, wait?}",
            has_comp,
            stroke
        ),
        cmd!(
            "cutout.objects",
            "Remove Background: Objects",
            [],
            None,
            "{layer?, effect?, action: add | remove | rename | colour | visible, object? (id), name?, colour?: [r, g, b] (0-255), visible?}",
            has_comp,
            objects
        ),
        // People from the object detector, one object each.
        // allCharacters (the animation matte model).
        cmd!(
            "cutout.auto",
            "Remove Background: Find Subject",
            [],
            None,
            "{layer?, effect?, time?, kind: mainSubject | allPeople | mainCharacter | allCharacters, wait?, background? (the people kinds as a background task), propagate? (then carry them through the clip)}: detects people on the frame and adds one object per box (mainSubject: the largest near the centre; allPeople: every one above 2 % of the frame); allCharacters: the animation matte model's characters, for drawn video (mainCharacter: the largest near the centre; each part above 2 % of the frame: its box and three interior points)",
            has_comp,
            auto
        ),
        // Propagation through the shot (a background job; `cutout_job`).
        cmd!(
            "cutout.propagate",
            "Remove Background: Track Through Clip",
            [],
            None,
            "{layer?, effect? (uid), range?: [from, to] (source frames), wait?}: carries every object's masks from its anchors through the layer's frames in the background (only the stretches still missing; the playhead's first); edits nothing (no undo step); a running one for the instance restarts. With `wait`: {frames, total, passes, skipped, …}",
            has_comp,
            propagate
        ),
        // Hollistic: Remove Background's "Fix this frame, re-track".
        cmd!(
            "cutout.fixFrame",
            "Fix This Frame and Re-track",
            [],
            None,
            "{layer?, effect?, time? (comp seconds; default now), object? (id; default each object edited on the frame), direction?: forward | backward | both (default forward), wait?}: the frame's Force In / Force Out paint becomes + / − brush strokes of the frame's anchor (one undo step), then the cutout is tracked again from it in that direction (`cutout.propagate` with a range); the rest of the clip follows once that part is done",
            out::has_cutout,
            fix_frame
        ),
        cmd!(
            "cutout.cancel",
            "Remove Background: Cancel",
            [],
            None,
            "{layer?, effect? (uid)}: stops the layer's propagation (all of them without `layer`; with `effect`, just that instance's); the finished masks stay",
            always,
            cancel
        ),
        query!(
            "cutout.status",
            "Remove Background: Status",
            "{layer?, effect?}: objects, anchors (source frames) and which anchor frames have their mask (ready / pending), the job state (waiting: a Propagate waits for an export's pass)",
            status
        ),
        // Overrides, the span, problem frames.
        cmd!(
            "cutout.override",
            "Remove Background: Override",
            [],
            None,
            "{layer?, effect?, time? (comp seconds; default now), add?: {kind: in | out | refine (a Refine Edge stroke, soft matting there), radius (source px), points: [[x, y], …], duration?: frame | {frames: n} | untilNextAnchor (default frame), follow? (carry it with the picture's motion), object?}, update?: {id, kind?, radius?, points?, duration?, follow?}, remove? (an id), merge?}: one of add / update / remove; Force In / Force Out paint applied after the model (the most recent wins); one undo step each (a stroke's updates merge by `merge`, e.g. cutout.<uid>.override.<id>)",
            has_comp,
            override_cmd
        ),
        cmd!(
            "cutout.setSpan",
            "Remove Background: Set Span",
            [],
            None,
            "{layer?, effect?, from?, to? (source frames; neither: every frame)}: the frames masks are made for (one undo step); propagation stops at its ends",
            has_comp,
            set_span
        ),
        query!(
            "cutout.problems",
            "Remove Background: Problems",
            "{layer?, effect?}: the frames where the cutout is unsure: [{frame (source), time (comp seconds of its first showing), object, confidence, reasons: [iou | area | disagreement | lost]}]",
            problems
        ),
        // Enabled with a Remove Background on the selected layer (Layer ▸ Remove Background).
        cmd!(
            "cutout.nextProblem",
            "Next Problem Frame",
            [],
            None,
            "{layer?, effect?}: moves the current time to the next problem frame",
            out::has_cutout,
            |s, p| { step_problem(s, p, true) }
        ),
        cmd!(
            "cutout.previousProblem",
            "Previous Problem Frame",
            [],
            None,
            "{layer?, effect?}: moves the current time to the previous problem frame",
            out::has_cutout,
            |s, p| step_problem(s, p, false)
        ),
    ];
    v.extend(out::specs());
    v
}

// Cut Out to New Layer, Convert to Masks, Freeze, the layer's masks.
#[path = "cutout_out.rs"]
mod out;

/// The layer and its Remove Background instance (`effect`: uid; else the first on the layer). `None`
/// for the instance when the layer has none.
fn target(s: &Session, p: &Value, cmd: &str) -> Result<(ItemId, LayerId, Option<Uid>)> {
    let (cid, lid) = layer_p(s, p, cmd)?;
    let layer = s.project.comp(cid).and_then(|c| c.layer(lid)).ok_or(EngineError::NoComp)?;
    let is = |g: &PropGroup| g.match_id == ac::ID;
    let fx = layer.effects();
    let uid = match p.get("effect").filter(|v| !v.is_null()) {
        Some(v) => {
            let u = v.as_u64().ok_or_else(|| bad(cmd, "`effect` is a Remove Background effect's uid"))?;
            Some(
                fx.and_then(|f| f.groups().find(|g| g.uid == u && is(g)))
                    .ok_or_else(|| bad(cmd, format!("no Remove Background effect {u} on “{}”", layer.name)))?
                    .uid,
            )
        }
        None => fx.and_then(|f| f.groups().find(|g| is(g))).map(|g| g.uid),
    };
    Ok((cid, lid, uid))
}

fn instance(s: &Session, cid: ItemId, lid: LayerId, uid: Uid) -> Result<(&Layer, &PropGroup)> {
    let l = s.project.comp(cid).and_then(|c| c.layer(lid)).ok_or(EngineError::NoComp)?;
    let g = l.props.find_group(uid).ok_or_else(|| EngineError::Other("the Remove Background effect is gone".into()))?;
    Ok((l, g))
}

fn data_of(g: &PropGroup) -> CutoutData {
    match g.get(ac::DATA).map(|p| &p.value) {
        Some(KV::Str(s)) => CutoutData::from_json(s),
        _ => CutoutData::default(),
    }
}

/// The source frame layer `lid` shows at comp time `time` (default now) and its source stamp.
fn source_frame(s: &Session, p: &Value, cid: ItemId, lid: LayerId, cmd: &str) -> Result<(i64, u64)> {
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let layer = comp.layer(lid).ok_or_else(|| bad(cmd, "no layer"))?;
    let t = match f_p(p, "time") {
        Some(sec) if sec.is_finite() => effectcraft_time::Tick::from_seconds_f64(sec),
        Some(_) => return Err(bad(cmd, "`time` is a number of seconds")),
        None => s.time_of(cid),
    };
    let mut r = Renderer::new(&s.project, s.footage.as_ref(), RenderOpts::default());
    r.expr = s.expr.as_deref();
    let ctx = EvalCtx { expr: s.expr.as_deref(), ..EvalCtx::new(&s.project, cid, comp, t) };
    let host = LayerDepthHost::new(&r, ctx, layer);
    let not_here = || bad(cmd, format!("“{}” shows no source frame there (Remove Background works on footage and composition layers)", layer.name));
    let index = host.index_now().ok_or_else(not_here)?;
    let sf = effectcraft_render::ai::locally(|| effectcraft_effects::EffectHost::source_frame_at(&host, index)).ok_or_else(not_here)?;
    Ok((index, ac::stamp_of(&sf)))
}

/// The object a prompt goes to: `object` (id, or "new" to add one), else the first, else a new
/// Object 1.
fn object_p(d: &mut CutoutData, p: &Value, cmd: &str) -> Result<u32> {
    match p.get("object").filter(|v| !v.is_null()) {
        Some(Value::String(s)) if s == "new" => Ok(d.add_object("")),
        Some(v) => {
            let id = v.as_u64().and_then(|id| u32::try_from(id).ok()).ok_or_else(|| bad(cmd, "`object` is an object id or \"new\""))?;
            d.object(id).map(|o| o.id).ok_or_else(|| bad(cmd, format!("no object {id}")))
        }
        None => Ok(match d.objects.first() {
            Some(o) => o.id,
            None => d.add_object(""),
        }),
    }
}

/// Write `d` into instance `uid` (one undo step, merged by `merge`).
fn write(s: &mut Session, label: &str, merge: Option<&str>, cid: ItemId, lid: LayerId, uid: Uid, d: &CutoutData) -> Result<()> {
    let json = d.to_json();
    let thawed = s.edit(label, merge, |proj, _| {
        let l = layer_mut(proj, cid, lid)?;
        let g = l.props.find_group_mut(uid).ok_or_else(|| EngineError::Other("the Remove Background effect is gone".into()))?;
        let pr = g.get_mut(ac::DATA).ok_or_else(|| EngineError::Other("the Remove Background effect has no data".into()))?;
        pr.value = KV::Str(json);
        pr.keys.clear();
        Ok(thaw_auto(g))
    })?;
    if let Some(folder) = thawed {
        ac::frozen::forget(&folder);
    }
    Ok(())
}

/// Hollistic: an automatic Freeze ends when the prompts are edited (in the same undo step), so the
/// edit shows; a Freeze the user made stays. The folder it read, if it was one.
fn thaw_auto(g: &mut PropGroup) -> Option<String> {
    let pr = g.get_mut(ac::frozen::FROZEN)?;
    let KV::Str(v) = &pr.value else { return None };
    let fz = ac::frozen::Frozen::from_json(v).filter(|f| f.auto)?;
    pr.value = KV::Str(String::new());
    Some(fz.folder)
}

fn finite(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn numbers(p: &Value, k: &str, n: usize, cmd: &str) -> Result<Option<Vec<f32>>> {
    let Some(v) = p.get(k).filter(|v| !v.is_null()) else { return Ok(None) };
    let a: Vec<f64> = v.as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
    if a.len() != n || !finite(&a) {
        return Err(bad(cmd, format!("`{k}` is {n} numbers (source pixels)")));
    }
    Ok(Some(a.into_iter().map(|x| x as f32).collect()))
}

fn pick(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "cutout.pick";
    let (cid, lid, existing) = target(s, p, cmd)?;
    let pt = numbers(p, "point", 2, cmd)?;
    let bx = numbers(p, "box", 4, cmd)?;
    if pt.is_none() && bx.is_none() {
        return Err(bad(cmd, "give `point` [x, y] or `box` [x0, y0, x1, y1] (source pixels)"));
    }
    let (frame, _) = source_frame(s, p, cid, lid, cmd)?;
    let mut d = match existing {
        Some(uid) => data_of(instance(s, cid, lid, uid)?.1),
        None => CutoutData::default(),
    };
    let object = object_p(&mut d, p, cmd)?;
    // A pick starts the frame's prompts over: no correction base.
    if let Some(uid) = existing
        && let Ok((_, g)) = instance(s, cid, lid, uid)
        && let Ok((_, stamp, _)) = source_info(s, p, cid, lid, cmd)
    {
        effectcraft_render::cutout_model::forget_base(stamp, object, frame, ac::model(&crate::roto::params_static(g)));
    }
    let a = d.anchor_mut(object, frame);
    a.points.clear();
    a.boxes.clear();
    a.strokes.clear();
    a.base = None;
    if let Some(v) = &pt {
        a.points.push(Prompt { x: v[0], y: v[1], positive: true });
    }
    if let Some(b) = &bx {
        a.boxes.push([b[0].min(b[2]), b[1].min(b[3]), b[0].max(b[2]), b[1].max(b[3])]);
    }
    let uid = match existing {
        Some(uid) => {
            write(s, "Remove Background: Pick", None, cid, lid, uid, &d)?;
            uid
        }
        None => apply(s, cid, lid, &d, cmd)?,
    };
    s.state.selected_layers = vec![lid];
    let mask = decode(s, p, cid, lid, uid, &[object]);
    Ok(json!({"layer": lid.0, "effect": uid, "object": object, "frame": frame, "applied": existing.is_none(), "mask": mask}))
}

/// Apply Remove Background at the top of the layer's effects with data `d` (one undo step).
fn apply(s: &mut Session, cid: ItemId, lid: LayerId, d: &CutoutData, cmd: &str) -> Result<Uid> {
    apply_for(s, cid, lid, d, cmd, false)
}

/// [`apply`]; `drawn`: the user said the clip is animation, so the assist for it starts On.
fn apply_for(s: &mut Session, cid: ItemId, lid: LayerId, d: &CutoutData, cmd: &str, drawn: bool) -> Result<Uid> {
    let spec = effectcraft_effects::find(ac::ID).ok_or_else(|| EngineError::Other("Remove Background effect missing".into()))?;
    let layer = s.project.comp(cid).and_then(|c| c.layer(lid)).ok_or(EngineError::NoComp)?;
    if layer.switches.adjustment || layer.effects().is_none() {
        return Err(bad(cmd, "Remove Background works on footage and composition layers"));
    }
    let size = crate::roto::layer_size(&s.project, s.project.comp(cid).ok_or(EngineError::NoComp)?, layer);
    let json = d.to_json();
    // Hollistic: the model that suits the card (Tiny on 6 GB or less).
    let base_plus = effectcraft_render::cutout_model::model().is_some_and(|m| m.installed(ac::MODELS[0]));
    let quality = default_quality(crate::hardware::facts(s).vram_total, base_plus);
    s.edit("Remove Background", None, |proj, _| {
        let mut next = proj.next_id;
        let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, size);
        if let Some(pr) = g.get_mut(ac::DATA) {
            pr.value = KV::Str(json);
        }
        if let Some(pr) = g.get_mut("quality") {
            pr.value = KV::Enum(quality);
        }
        if drawn && let Some(pr) = g.get_mut("animeAssist") {
            pr.value = KV::Enum(1);
        }
        let uid = g.uid;
        let l = layer_mut(proj, cid, lid)?;
        let fxg = l.props.sub_mut("effects").ok_or_else(|| bad(cmd, "this layer has no effects"))?;
        fxg.children.insert(0, g.into());
        proj.next_id = proj.next_id.max(next);
        Ok(uid)
    })
}

/// Hollistic: cards with this much video memory or less start on SAM 2.1 Tiny (a 6 GB card reports
/// a little under or over 6 GiB).
pub const TINY_VRAM: u64 = 6 * (1 << 30) + (1 << 29);

/// Hollistic: the Quality a new Remove Background starts with (the index of [`ac::QUALITIES`]):
/// Best (Base+) on a card with more than [`TINY_VRAM`] when Base+ is installed, else Fast (Tiny),
/// the one AI Add-ons installs (no card known: Tiny, the light one).
pub fn default_quality(vram: Option<u64>, base_plus_installed: bool) -> u32 {
    let big = vram.is_some_and(|v| v > TINY_VRAM);
    if big && base_plus_installed { 0 } else { 1 }
}

/// The instance a prompt edits (it must exist: pick first).
fn existing(s: &Session, p: &Value, cmd: &str) -> Result<(ItemId, LayerId, Uid, CutoutData)> {
    let (cid, lid, uid) = target(s, p, cmd)?;
    let name = s.project.comp(cid).and_then(|c| c.layer(lid)).map(|l| l.name.clone()).unwrap_or_default();
    let uid = uid.ok_or_else(|| bad(cmd, format!("“{name}” has no Remove Background yet: click what to keep first (cutout.pick)")))?;
    let d = data_of(instance(s, cid, lid, uid)?.1);
    Ok((cid, lid, uid, d))
}

fn point(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "cutout.point";
    let (cid, lid, uid, mut d) = existing(s, p, cmd)?;
    let (Some(x), Some(y)) = (f_p(p, "x"), f_p(p, "y")) else { return Err(bad(cmd, "missing `x` / `y` (source pixels)")) };
    if !finite(&[x, y]) {
        return Err(bad(cmd, "`x` / `y` are numbers"));
    }
    let (frame, _) = source_frame(s, p, cid, lid, cmd)?;
    let object = object_p(&mut d, p, cmd)?;
    // The anchor's prompts before this one: the logits they made guide the refine.
    let prev = effectcraft_render::cutout_model::prompt_hash(&d, object, frame);
    let refine = prev.is_some();
    let base = correction_base(s, p, cid, lid, uid, &d, object, frame);
    let a = d.anchor_mut(object, frame);
    a.points.push(Prompt { x: x as f32, y: y as f32, positive: b_p(p, "positive").unwrap_or(true) });
    let n = a.points.len();
    base.write_anchor(&mut d, prev); // Hollistic: the refine's mask prompt too
    write(s, "Remove Background: Point", merge_p(p), cid, lid, uid, &d)?;
    base.keep(refine);
    let mask = decode(s, p, cid, lid, uid, &[object]);
    Ok(json!({"layer": lid.0, "effect": uid, "object": object, "frame": frame, "points": n, "mask": mask}))
}

fn stroke(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "cutout.stroke";
    // Hollistic: + Brush is the tool's first gesture: a + stroke on a clip without the effect
    // applies it with the stroke as the first prompt (as `cutout.pick` does).
    if b_p(p, "positive").unwrap_or(true) && target(s, p, cmd)?.2.is_none() {
        return first_stroke(s, p);
    }
    let (cid, lid, uid, mut d) = existing(s, p, cmd)?;
    let radius = f_p(p, "radius").filter(|r| r.is_finite() && *r > 0.0).ok_or_else(|| bad(cmd, "`radius` is a positive number (source px)"))?;
    let raw = p.get("points").and_then(Value::as_array).ok_or_else(|| bad(cmd, "missing `points` [[x, y], …]"))?;
    let mut pts = vec![];
    for q in raw {
        let a: Vec<f64> = q.as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
        if a.len() != 2 || !finite(&a) {
            return Err(bad(cmd, "each point is [x, y]"));
        }
        pts.push([a[0] as f32, a[1] as f32]);
    }
    if pts.is_empty() {
        return Err(bad(cmd, "a stroke needs points"));
    }
    let (frame, _) = source_frame(s, p, cid, lid, cmd)?;
    let object = object_p(&mut d, p, cmd)?;
    let prev = effectcraft_render::cutout_model::prompt_hash(&d, object, frame);
    let refine = prev.is_some();
    let base = correction_base(s, p, cid, lid, uid, &d, object, frame);
    d.anchor_mut(object, frame).strokes.push(Stroke { positive: b_p(p, "positive").unwrap_or(true), radius: radius as f32, points: pts });
    base.write_anchor(&mut d, prev); // Hollistic: the refine's mask prompt too
    write(s, "Remove Background: Stroke", merge_p(p), cid, lid, uid, &d)?;
    base.keep(refine);
    let mask = decode(s, p, cid, lid, uid, &[object]);
    Ok(json!({"layer": lid.0, "effect": uid, "object": object, "frame": frame, "mask": mask}))
}

/// Hollistic: `cutout.stroke` on a layer without Remove Background: applied with the stroke as
/// Object 1's prompt on the frame (one undo step), then the mask decoded.
fn first_stroke(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "cutout.stroke";
    let (cid, lid, _) = target(s, p, cmd)?;
    let radius = f_p(p, "radius").filter(|r| r.is_finite() && *r > 0.0).ok_or_else(|| bad(cmd, "`radius` is a positive number (source px)"))?;
    let pts = points_p(p.get("points").unwrap_or(&Value::Null), cmd)?;
    let (frame, _) = source_frame(s, p, cid, lid, cmd)?;
    let mut d = CutoutData::default();
    let object = object_p(&mut d, p, cmd)?;
    d.anchor_mut(object, frame).strokes.push(Stroke { positive: true, radius: radius as f32, points: pts });
    let uid = apply(s, cid, lid, &d, cmd)?;
    s.state.selected_layers = vec![lid];
    let mask = decode(s, p, cid, lid, uid, &[object]);
    Ok(json!({"layer": lid.0, "effect": uid, "object": object, "frame": frame, "applied": true, "mask": mask}))
}

fn objects(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "cutout.objects";
    let (cid, lid, uid, mut d) = existing(s, p, cmd)?;
    let action = str_p(p, "action").ok_or_else(|| bad(cmd, "missing `action` (add | remove | rename | colour | visible)"))?;
    let id = || -> Result<u32> {
        let id = p.get("object").and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok()).ok_or_else(|| bad(cmd, "missing `object` (id)"))?;
        d.object(id).map(|o| o.id).ok_or_else(|| bad(cmd, format!("no object {id}")))
    };
    let (label, object) = match action {
        "add" => ("Add Cutout Object", d.add_object(str_p(p, "name").unwrap_or(""))),
        "remove" => {
            let o = id()?;
            d.remove_object(o);
            ("Remove Cutout Object", o)
        }
        "rename" => {
            let o = id()?;
            let name = str_p(p, "name").filter(|n| !n.trim().is_empty()).ok_or_else(|| bad(cmd, "missing `name`"))?.to_string();
            d.objects.iter_mut().filter(|x| x.id == o).for_each(|x| x.name.clone_from(&name));
            ("Rename Cutout Object", o)
        }
        "colour" | "color" => {
            let o = id()?;
            let c: Vec<u64> =
                p.get("colour").or_else(|| p.get("color")).and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).collect()).unwrap_or_default();
            let [r, g, b] = c[..] else { return Err(bad(cmd, "`colour` is [r, g, b] (0-255)")) };
            let c = [r.min(255) as u8, g.min(255) as u8, b.min(255) as u8];
            d.objects.iter_mut().filter(|x| x.id == o).for_each(|x| x.colour = c);
            ("Cutout Object Colour", o)
        }
        "visible" => {
            let o = id()?;
            let v = b_p(p, "visible").ok_or_else(|| bad(cmd, "missing `visible` (true / false)"))?;
            d.objects.iter_mut().filter(|x| x.id == o).for_each(|x| x.visible = v);
            ("Cutout Object Visibility", o)
        }
        other => return Err(bad(cmd, format!("unknown action `{other}` (add | remove | rename | colour | visible)"))),
    };
    write(s, label, None, cid, lid, uid, &d)?;
    Ok(json!({"layer": lid.0, "effect": uid, "object": object, "objects": d.objects.len()}))
}

fn status(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "cutout.status";
    let (cid, lid, uid, d) = existing(s, p, cmd)?;
    let (_, g) = instance(s, cid, lid, uid)?;
    let params = crate::roto::params_static(g);
    let model = ac::model(&params);
    // The source stamp (masks are keyed by it): from the layer's current frame.
    let stamp = source_frame(s, &json!({}), cid, lid, cmd).ok().map(|(_, st)| st);
    let mut ready = 0;
    let mut pending = 0;
    let anchors: Vec<Value> = d
        .anchors
        .iter()
        .map(|a| {
            let req = stamp.and_then(|st| ac::requests(&d, st, a.frame, model).into_iter().find(|r| r.object == a.object));
            let has = req.is_some_and(|r| effectcraft_render::cutout_store::mask(&r).is_some());
            if has {
                ready += 1;
            } else {
                pending += 1;
            }
            json!({"frame": a.frame, "object": a.object, "points": a.points.len(), "boxes": a.boxes.len(), "strokes": a.strokes.len(), "ready": has})
        })
        .collect();
    let objects: Vec<Value> = d.objects.iter().map(|o| json!({"id": o.id, "name": o.name, "colour": o.colour, "visible": o.visible})).collect();
    Ok(json!({
        "layer": lid.0,
        "effect": uid,
        "model": model,
        "objects": objects,
        "anchors": anchors,
        "span": d.span,
        "frames": {"ready": ready, "pending": pending, "failed": 0},
        // A running propagation.
        "job": if crate::cutout_job::progress(uid).is_some() { "propagating" } else if BUSY.load(Ordering::SeqCst) > 0 { "decoding" } else { "idle" },
        "propagation": crate::cutout_job::progress(uid).map(|(r, t)| json!({"ready": r, "total": t})),
        "waiting": crate::cutout_job::waiting(uid), // For an export's pre-stage
        "lastError": last_error(),
        "frozen": ac::frozen::frozen(&params).map(|f| json!({"folder": f.folder, "frames": f.frames, "intact": ac::frozen::intact(&params)})),
    }))
}

// ---------------------------------------------------------------- propagation

fn propagate(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "cutout.propagate";
    let (cid, lid, uid, _) = existing(s, p, cmd)?;
    let range = match p.get("range").filter(|v| !v.is_null()) {
        Some(v) => {
            let a: Vec<i64> = v.as_array().map(|a| a.iter().filter_map(Value::as_i64).collect()).unwrap_or_default();
            let [from, to] = a[..] else { return Err(bad(cmd, "`range` is [from, to] (source frames)")) };
            Some([from, to])
        }
        None => None,
    };
    let name = s.project.comp(cid).and_then(|c| c.layer(lid)).map(|l| l.name.clone()).unwrap_or_default();
    // The viewer's automatic run would stop this one a moment later (a caller that waits read
    // "cancelled" while the clip was tracked all the same).
    if range.is_none()
        && let Ok((_, g)) = instance(s, cid, lid, uid)
        && let Some(KV::Str(data)) = g.get(ac::DATA).map(|pr| &pr.value)
    {
        crate::cutout_job::fixed(uid, data);
    }
    crate::cutout_job::start(s, cid, lid, uid, &name, range, b_p(p, "wait").unwrap_or(false))
}

/// Hollistic: `cutout.fixFrame`'s directions as `cutout.propagate` ranges from source frame
/// `frame` (`None`: the whole clip); `None` for an unknown direction.
pub fn fix_range(direction: &str, frame: i64) -> Option<Option<[i64; 2]>> {
    match direction {
        "forward" => Some(Some([frame, i64::MAX])),
        "backward" => Some(Some([i64::MIN, frame])),
        "both" => Some(None),
        _ => None,
    }
}

/// Whether `object` has prompts on `frame`.
fn prompted_at(d: &CutoutData, object: u32, frame: i64) -> bool {
    d.anchor_at(object, frame).and_then(|i| d.anchors.get(i)).is_some_and(|a| !a.is_empty())
}

/// The ids of `object`'s Force In / Force Out paint made on `frame`.
fn painted(d: &CutoutData, object: u32, frame: i64) -> Vec<u32> {
    d.overrides.iter().filter(|o| o.object == object && o.frame == frame && o.kind != ac::OverrideKind::Refine && !o.is_empty()).map(|o| o.id).collect()
}

/// Hollistic: `cutout.fixFrame` — the frame's fixes become an anchor, then tracking runs again
/// from it in one direction (the rest of the clip after that: `cutout_job::start_then_rest`).
fn fix_frame(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "cutout.fixFrame";
    let (cid, lid, uid, mut d) = existing(s, p, cmd)?;
    let direction = str_p(p, "direction").unwrap_or("forward");
    let (frame, _) = source_frame(s, p, cid, lid, cmd)?;
    let range = fix_range(direction, frame).ok_or_else(|| bad(cmd, format!("`direction` is forward, backward or both, not “{direction}”")))?;
    // The objects: the one named, else each with paint or prompts on this frame.
    let objects: Vec<u32> = match p.get("object").filter(|v| !v.is_null()) {
        Some(_) => vec![object_p(&mut d, p, cmd)?],
        None => d.objects.iter().map(|o| o.id).filter(|o| prompted_at(&d, *o, frame) || !painted(&d, *o, frame).is_empty()).collect(),
    };
    if !objects.iter().any(|o| prompted_at(&d, *o, frame) || !painted(&d, *o, frame).is_empty()) {
        return Err(bad(cmd, "Nothing to fix on this frame: paint over the mistake with + Brush or − Brush first"));
    }
    let mut moved = 0;
    for o in &objects {
        let ids = painted(&d, *o, frame);
        if ids.is_empty() {
            continue;
        }
        // Read before `d` changes: a frame that isn't an anchor yet starts from its current mask.
        let base = correction_base(s, p, cid, lid, uid, &d, *o, frame);
        let refine = prompted_at(&d, *o, frame);
        // Hollistic: the anchor's prompts before the paint joins them (their logits: the mask prompt).
        let prev = if refine { effectcraft_render::cutout_model::prompt_hash(&d, *o, frame) } else { None };
        let strokes: Vec<Stroke> = d
            .overrides
            .iter()
            .filter(|x| ids.contains(&x.id))
            .map(|x| Stroke { positive: x.kind == ac::OverrideKind::In, radius: x.radius, points: x.points.clone() })
            .collect();
        moved += strokes.len();
        d.overrides.retain(|x| !ids.contains(&x.id));
        d.anchor_mut(*o, frame).strokes.extend(strokes);
        base.write_anchor(&mut d, prev);
        write(s, "Fix This Frame", Some(&format!("cutout.{uid}.fixFrame.{frame}")), cid, lid, uid, &d)?;
        base.keep(refine);
    }
    if moved > 0 {
        decode(s, p, cid, lid, uid, &objects);
    }
    let name = s.project.comp(cid).and_then(|c| c.layer(lid)).map(|l| l.name.clone()).unwrap_or_default();
    if range.is_some()
        && let Ok((_, g)) = instance(s, cid, lid, uid)
        && let Some(KV::Str(data)) = g.get(ac::DATA).map(|pr| &pr.value)
    {
        crate::cutout_job::fixed(uid, data); // the clip's own run waits for this one
    }
    let job = crate::cutout_job::start_then_rest(s, cid, lid, uid, &name, range, b_p(p, "wait").unwrap_or(false))?;
    Ok(json!({"layer": lid.0, "effect": uid, "frame": frame, "objects": objects, "moved": moved, "direction": direction, "propagation": job}))
}

fn cancel(s: &mut Session, p: &Value) -> Result<Value> {
    // `effect`: just that instance's run (the header's Cancel).
    // One that isn't a uid is refused (it fell through to "stop them all").
    if let Some(e) = p.get("effect").filter(|v| !v.is_null()) {
        let uid = e.as_u64().ok_or_else(|| bad("cutout.cancel", "`effect` is the instance's uid"))?;
        return Ok(json!({"stopped": usize::from(crate::cutout_job::stop(uid))}));
    }
    let layer = match p.get("layer").filter(|v| !v.is_null()) {
        Some(_) => Some(layer_p(s, p, "cutout.cancel")?),
        None => None,
    };
    Ok(json!({"stopped": crate::cutout_job::stop_layer(layer)}))
}

// ---------------------------------------------------------------- the masks

/// Decodes running in the background.
static BUSY: AtomicUsize = AtomicUsize::new(0);

/// Test hook: how many decodes run in the background (a UI test waits for an
/// earlier test's to end: each mask it stores moves the process-wide cutout epoch).
#[doc(hidden)]
pub fn decoding() -> usize {
    BUSY.load(Ordering::SeqCst)
}

static LAST_ERROR: Mutex<String> = Mutex::new(String::new());

fn last_error() -> String {
    LAST_ERROR.lock().unwrap_or_else(PoisonError::into_inner).clone()
}

fn note_error(e: &str) {
    e.clone_into(&mut LAST_ERROR.lock().unwrap_or_else(PoisonError::into_inner));
}

/// Decode the masks of `objects` on the edited source frame and store them (Hollistic: from the
/// mask prompt the anchor keeps, `Base::write_anchor`: a refine's previous logits are no longer
/// looked up in the caches here, so the decode is the same one a run makes after a purge). The
/// reply's `mask`. the frame is read under a ticket of
/// its own: when an AI step under the layer fails meanwhile, nothing the decode made is kept
/// (`cutout_prop::forget_anchor`) and the reply says `failed` with the `step`.
fn decode(s: &Session, p: &Value, cid: ItemId, lid: LayerId, uid: Uid, objects: &[u32]) -> Value {
    let Some(m) = effectcraft_render::cutout_model::model() else {
        return json!({"state": "unavailable", "error": "Remove Background's model isn't installed (the ML worker)"});
    };
    let Ok((_, g)) = instance(s, cid, lid, uid) else { return json!({"state": "unavailable", "error": "the effect is gone"}) };
    let d = data_of(g);
    let params = crate::roto::params_static(g);
    let model = ac::model(&params);
    let pick = ac::animation::assist_pick(&params);
    let Ok((frame, stamp, size)) = source_info(s, p, cid, lid, "cutout") else {
        return json!({"state": "unavailable", "error": "no source frame"});
    };
    let embedding = if effectcraft_render::cutout_store::embedding(stamp, frame, model).is_some() { "cached" } else { "computing" };
    let wait = b_p(p, "wait").unwrap_or(false);
    let (project, footage, expr, t) = (s.project.clone(), s.footage.clone(), s.expr.clone(), s.time_of(cid));
    let objects = objects.to_vec();
    // `Ok(Some(step))`: the frame was read without that failed AI step.
    let ticket = effectcraft_render::ai::Ticket::local();
    let read = ticket.clone();
    let job = move || -> std::result::Result<Option<String>, String> {
        let comp = project.comp(cid).ok_or("the comp is gone")?;
        let layer = comp.layer(lid).ok_or("the layer is gone")?;
        let mut r = Renderer::new(&project, footage.as_ref(), RenderOpts::default());
        r.expr = expr.as_deref();
        let ctx = EvalCtx { expr: expr.as_deref(), ..EvalCtx::new(&project, cid, comp, t) };
        let host = LayerDepthHost::new(&r, ctx, layer);
        // Encoded for the models in a linear working space.
        let space = effectcraft_effects::EffectHost::source_frame_at(&host, frame).map(|sf| sf.model_space()).unwrap_or_default();
        let pixels = || effectcraft_effects::EffectHost::source_pixels(&host, frame).map(|i| crate::cutout_job::model_pixels(i, space));
        // Animation Assist (Auto: the verdict around the frame, read under this ticket).
        let animation = ac::animation::assisted(pick, &host, frame);
        ac::animation::note_assist(uid, animation);
        for o in &objects {
            let made =
                effectcraft_render::cutout_model::decode_anchor_assisted(m.as_ref(), &d, model, *o, frame, stamp, size, &pixels, None, !wait, animation.on)
                    .inspect_err(|_| effectcraft_render::cutout_prop::forget_failed_decode(&read, stamp, frame, model))?;
            if let Some(step) = effectcraft_render::cutout_prop::degraded(&read) {
                effectcraft_render::cutout_prop::forget_anchor(&made);
                return Ok(Some(step));
            }
        }
        Ok(None)
    };
    let lost = move |step: &str| format!("{step}; nothing Remove Background made from source frame {frame} was kept");
    if wait {
        // A failed AI step under the layer stops no export (the
        // decode's own local ticket).
        return match effectcraft_render::ai::with_ticket(ticket, job) {
            Ok(None) => json!({"state": "ready", "embedding": embedding}),
            Ok(Some(step)) => {
                note_error(&lost(&step));
                json!({"state": "failed", "error": lost(&step), "step": step, "embedding": embedding})
            }
            Err(e) => {
                note_error(&e);
                json!({"state": "failed", "error": e, "embedding": embedding})
            }
        };
    }
    BUSY.fetch_add(1, Ordering::SeqCst);
    let spawned = std::thread::Builder::new().name("auto-cutout".into()).spawn(move || {
        match effectcraft_render::ai::with_ticket(ticket, job) {
            Ok(None) => {}
            Ok(Some(step)) => {
                log::warn!("Remove Background: {}", lost(&step));
                note_error(&lost(&step));
            }
            Err(e) => {
                log::warn!("Remove Background: {e}");
                note_error(&e);
            }
        }
        BUSY.fetch_sub(1, Ordering::SeqCst);
    });
    if spawned.is_err() {
        BUSY.fetch_sub(1, Ordering::SeqCst);
        return json!({"state": "failed", "error": "couldn't start the decode"});
    }
    json!({"state": "queued", "embedding": embedding})
}

/// The source frame layer `lid` shows (as [`source_frame`]), its stamp and its size.
fn source_info(s: &Session, p: &Value, cid: ItemId, lid: LayerId, cmd: &str) -> Result<(i64, u64, (u32, u32))> {
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let layer = comp.layer(lid).ok_or_else(|| bad(cmd, "no layer"))?;
    let (index, _) = source_frame(s, p, cid, lid, cmd)?;
    let mut r = Renderer::new(&s.project, s.footage.as_ref(), RenderOpts::default());
    r.expr = s.expr.as_deref();
    let ctx = EvalCtx { expr: s.expr.as_deref(), ..EvalCtx::new(&s.project, cid, comp, s.time_of(cid)) };
    let host = LayerDepthHost::new(&r, ctx, layer);
    let sf = effectcraft_render::ai::locally(|| effectcraft_effects::EffectHost::source_frame_at(&host, index)).ok_or_else(|| bad(cmd, "no source frame"))?;
    Ok((index, ac::stamp_of(&sf), sf.size))
}

/// Normalised boxes `[x0, y0, x1, y1]` of the people to cut out (`main`: the one whose area,
/// weighted by the closeness of its centre to the frame's, is largest; else every one above 2 %
/// of the frame).
pub fn people(objs: &[effectcraft_effects::ai_detect::Obj], main: bool) -> Vec<[f32; 4]> {
    let people = objs.iter().filter(|o| o.c == 0 && o.b.iter().all(|v| v.is_finite()));
    if main {
        people.filter(|o| o.area() > 0.0).max_by(|a, b| main_score(a.b).total_cmp(&main_score(b.b))).map(|o| vec![o.b]).unwrap_or_default()
    } else {
        people.filter(|o| o.area() >= 0.02).map(|o| o.b).collect()
    }
}

/// How likely a box (0..1 of the frame) is the main one: its area, and the centre counts more
/// than size: one at the frame's edge weighs a hundredth.
fn main_score(b: [f32; 4]) -> f32 {
    let (cx, cy) = ((b[0] + b[2]) / 2.0 - 0.5, (b[1] + b[3]) / 2.0 - 0.5);
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0) * (1.0 - 2.0 * cx.hypot(cy)).max(0.1).powi(2)
}

/// What the Cut Out menu says when it finds nobody: what to try instead.
const NO_PERSON: &str = "no person found on this frame. Move to a frame that shows them, or use Cut Out > Click or Paint It Yourself (for a drawn character, one of the Animation choices)";
const NO_CHARACTER: &str = "no character found on this frame. Move to a frame that shows them, or use Cut Out > Click or Paint It Yourself (for a filmed person, one of the Real Life choices)";

/// The detector the Auto picks use (the fast one).
const AUTO_DETECTOR: &str = "yolov9-s";

fn auto(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "cutout.auto";
    let main = match str_p(p, "kind") {
        Some("mainSubject") => true,
        Some("allPeople") => false,
        Some("mainCharacter" | "allCharacters") => return auto_task(s, p, None),
        // Hollistic: "…, not None" (a Rust Option) became "no kind was given".
        other => {
            let got = other.map_or_else(|| "no kind was given".to_string(), |o| format!("not “{o}”"));
            return Err(bad(cmd, format!("`kind` is mainSubject, allPeople, mainCharacter or allCharacters ({got})")));
        }
    };
    if b_p(p, "background").unwrap_or(false) {
        return auto_task(s, p, Some(main)); // The options bar's Auto ▾
    }
    let (cid, lid, existing) = target(s, p, cmd)?;
    let (frame, _, (w, h)) = source_info(s, p, cid, lid, cmd)?;
    let det = effectcraft_effects::ai_detect::detector().ok_or_else(|| bad(cmd, "the object detector isn't installed (the ML worker)"))?;
    let img = {
        let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
        let layer = comp.layer(lid).ok_or_else(|| bad(cmd, "no layer"))?;
        let mut r = Renderer::new(&s.project, s.footage.as_ref(), RenderOpts::default());
        r.expr = s.expr.as_deref();
        let ctx = EvalCtx { expr: s.expr.as_deref(), ..EvalCtx::new(&s.project, cid, comp, s.time_of(cid)) };
        let host = LayerDepthHost::new(&r, ctx, layer);
        // Encoded for the detector, as the background path.
        let space =
            effectcraft_render::ai::locally(|| effectcraft_effects::EffectHost::source_frame_at(&host, frame)).map(|sf| sf.model_space()).unwrap_or_default();
        let img = effectcraft_render::ai::locally(|| effectcraft_effects::EffectHost::source_pixels(&host, frame))
            .ok_or_else(|| bad(cmd, format!("source frame {frame} couldn't be read")))?;
        crate::cutout_job::model_pixels(img, space)
    };
    let objs = det.detect(AUTO_DETECTOR, 0.35, &[img.as_ref()]).and_then(|v| v.into_iter().next()).ok_or_else(|| bad(cmd, detector_failed()))?;
    let boxes = people(&objs, main);
    if boxes.is_empty() {
        return Err(bad(cmd, NO_PERSON));
    }
    let mut d = match existing {
        Some(uid) => data_of(instance(s, cid, lid, uid)?.1),
        None => CutoutData::default(),
    };
    let (fw, fh) = (w as f32, h as f32);
    let mut ids = vec![];
    for b in &boxes {
        let id = d.add_object(if main { "Main Subject" } else { "" });
        d.anchor_mut(id, frame).boxes.push([b[0] * fw, b[1] * fh, b[2] * fw, b[3] * fh]);
        ids.push(id);
    }
    let uid = match existing {
        Some(uid) => {
            write(s, "Remove Background: Find Subject", None, cid, lid, uid, &d)?;
            uid
        }
        None => apply(s, cid, lid, &d, cmd)?,
    };
    s.state.selected_layers = vec![lid];
    let mask = decode(s, p, cid, lid, uid, &ids);
    then_propagate(s, p, cid, lid, uid); // Hollistic: the Cut Out menu
    Ok(json!({"layer": lid.0, "effect": uid, "objects": ids, "frame": frame, "mask": mask}))
}

/// Hollistic: `cutout.auto {propagate: true}` (the clip menu's Cut Out
/// menu) carries the picked objects through the clip at once (`cutout.propagate`, a
/// background job); a refusal is a toast, the picks stay.
fn then_propagate(s: &mut Session, p: &Value, cid: ItemId, lid: LayerId, uid: Uid) {
    if b_p(p, "propagate") == Some(true)
        && let Err(e) = s.execute("cutout.propagate", json!({"comp": cid.0, "layer": lid.0, "effect": uid}))
    {
        s.events.push(crate::Event::Toast { message: format!("Remove Background: {e}"), error: true });
    }
}

/// The job kind of `cutout.auto` as a background task in Window ▸ Progress.
pub const AUTO_JOB: &str = "cutoutAuto";

/// What an Auto pick found: an object's name ("": Object N), its box and its
/// interior points (source pixels).
struct Found {
    name: String,
    bbox: [f32; 4],
    points: Vec<[f32; 2]>,
}

/// `cutout.auto` as a background task (Window ▸ Progress; the model may have to
/// load): `{kind: allCharacters | mainCharacter}` always (the animation matte model on the frame, one object per
/// character, each connected part ≥ 2 % of the frame with its box and three interior points as
/// the prompts), the people kinds with `background` (the options bar's Auto ▾). `wait` blocks.
/// The objects are added in one undo step when it finishes. The frame is read under a ticket of
/// its own: when an AI step under the layer fails, nothing is added or kept.
fn auto_task(s: &mut Session, p: &Value, people: Option<bool>) -> Result<Value> {
    let cmd = "cutout.auto";
    let (cid, lid, _) = target(s, p, cmd)?;
    let (frame, _, size) = source_info(s, p, cid, lid, cmd)?;
    match people {
        None if effectcraft_effects::ai_matte::matter().is_none() => return Err(bad(cmd, "the animation matte needs the AI runtime (Help ▸ AI Add-ons)")),
        Some(_) if effectcraft_effects::ai_detect::detector().is_none() => return Err(bad(cmd, "the object detector isn't installed (the ML worker)")),
        _ => {}
    }
    let main_character = str_p(p, "kind") == Some("mainCharacter");
    let wait = b_p(p, "wait").unwrap_or(false);
    let t = s.time_of(cid);
    let name = s.project.comp(cid).and_then(|c| c.layer(lid)).map(|l| l.name.clone()).unwrap_or_default();
    // The apply decodes the frame the command was given, wherever the playhead is by then.
    let mut q = p.clone();
    if f_p(p, "time").is_none() {
        q["time"] = json!(t.seconds());
    }
    let label = format!("{}: {name}", if people.is_some() { "Find People" } else { "Find Characters" });
    // A second pick while one runs would add every object twice (a cold model
    // load takes many seconds, with nothing to see but the Progress row).
    if s.tasks.iter().any(|t| t.kind == AUTO_JOB && t.label == label && !t.ctl.cancelled()) {
        return Err(bad(cmd, format!("\"{label}\" is running already (Window > Progress)")));
    }
    let (project, footage, expr) = (s.project.clone(), s.footage.clone(), s.expr.clone());
    s.spawn_task(AUTO_JOB, label, wait, move |ctl| {
        let comp = project.comp(cid).ok_or("the composition is gone")?;
        let layer = comp.layer(lid).ok_or("the layer is gone")?;
        let mut r = Renderer::new(&project, footage.as_ref(), RenderOpts::default());
        r.expr = expr.as_deref();
        let ctx = EvalCtx { expr: expr.as_deref(), ..EvalCtx::new(&project, cid, comp, t) };
        let host = LayerDepthHost::new(&r, ctx, layer);
        let ticket = effectcraft_render::ai::Ticket::local();
        let found = effectcraft_render::ai::with_ticket(ticket.clone(), || -> std::result::Result<Vec<Found>, String> {
            let img = effectcraft_effects::EffectHost::source_pixels(&host, frame).ok_or_else(|| format!("source frame {frame} couldn't be read"))?;
            // Encoded for the models in a linear working space.
            let space = effectcraft_effects::EffectHost::source_frame_at(&host, frame).map(|sf| sf.model_space()).unwrap_or_default();
            let img = crate::cutout_job::model_pixels(img, space);
            match people {
                Some(main) => Ok(detect_people(&img, main, size)?
                    .into_iter()
                    .map(|bbox| Found { name: if main { "Main Subject".into() } else { String::new() }, bbox, points: vec![] })
                    .collect()),
                None => {
                    let keep = effectcraft_render::cutout_prop::degraded(&ticket).is_none();
                    let m = ac::animation::frame_matte(&img, keep).map_err(matte_failed)?;
                    let mut all = ac::animation::characters_of(&m, size);
                    if main_character {
                        let (w, h) = (size.0.max(1) as f32, size.1.max(1) as f32);
                        let score = |c: &ac::animation::Character| main_score([c.bbox[0] / w, c.bbox[1] / h, c.bbox[2] / w, c.bbox[3] / h]);
                        all = all.into_iter().max_by(|a, b| score(a).total_cmp(&score(b))).into_iter().collect();
                    }
                    Ok(all
                        .into_iter()
                        .enumerate()
                        .map(|(k, c)| Found {
                            name: if main_character { "Main Character".into() } else { format!("Character {}", k + 1) },
                            bbox: c.bbox,
                            points: c.points,
                        })
                        .collect())
                }
            }
        })?;
        if let Some(step) = effectcraft_render::cutout_prop::degraded(&ticket) {
            return Err(format!("{step}; nothing was picked from source frame {frame}"));
        }
        if ctl.cancelled() {
            return Err("cancelled".into());
        }
        if found.is_empty() {
            return Err(if people.is_some() { NO_PERSON } else { NO_CHARACTER }.into());
        }
        let apply: crate::jobs::Apply = Box::new(move |s: &mut Session| add_found(s, &q, cid, lid, frame, &found));
        Ok(apply)
    })
}

/// Hollistic: why the person detector gave nothing. Without the Object finder add-on it says so
/// in the catalog's words (the add-ons UI offers the download, `component_in_message`) and names
/// the command; it only said "the object detector failed", and Remove Background's own add-on
/// was installed, so neither a person nor an agent could tell what was missing.
fn detector_failed() -> String {
    if let (Some(m), Some(c)) = (super::setup_components::manager(), effectcraft_components::component(OBJECTS))
        && !m.installed(c)
    {
        return format!(
            "{} Finding the person needs it (Help ▸ AI Add-ons, or setup.download {{\"ids\": [\"{OBJECTS}\"]}})",
            effectcraft_components::needs_download_text(c)
        );
    }
    "the object detector failed".into()
}

/// Why no character was looked for: without the AI matte add-on, in the catalog's words (the
/// add-ons UI offers the download).
fn matte_failed(e: String) -> String {
    match effectcraft_components::component("matte") {
        Some(c) if e == ac::animation::NOT_INSTALLED => format!(
            "{} Finding drawn characters in one click needs it (Help ▸ AI Add-ons, or setup.download {{\"ids\": [\"matte\"]}}); clicking on the character works without it",
            effectcraft_components::needs_download_text(c)
        ),
        _ => e,
    }
}

/// The add-on with the person detector ([`AUTO_DETECTOR`]).
const OBJECTS: &str = "objects";

/// The people boxes on `img` (a `size` frame, source pixels; see [`people`]).
fn detect_people(img: &effectcraft_raster::Image, main: bool, (w, h): (u32, u32)) -> std::result::Result<Vec<[f32; 4]>, String> {
    let det = effectcraft_effects::ai_detect::detector().ok_or("the object detector isn't installed (the ML worker)")?;
    let objs = det.detect(AUTO_DETECTOR, 0.35, &[img]).and_then(|v| v.into_iter().next()).ok_or_else(detector_failed)?;
    let (fw, fh) = (w as f32, h as f32);
    Ok(people(&objs, main).into_iter().map(|b| [b[0] * fw, b[1] * fh, b[2] * fw, b[3] * fh]).collect())
}

/// An Auto pick's objects added to the layer's Remove Background (applied when missing):
/// one undo step, then their masks decoded.
fn add_found(s: &mut Session, p: &Value, cid: ItemId, lid: LayerId, frame: i64, found: &[Found]) -> Result<Value> {
    let cmd = "cutout.auto";
    let (_, _, existing) = target(s, &json!({"comp": cid.0, "layer": lid.0, "effect": p.get("effect")}), cmd)?;
    let mut d = match existing {
        Some(uid) => data_of(instance(s, cid, lid, uid)?.1),
        None => CutoutData::default(),
    };
    let mut ids = vec![];
    for f in found {
        let id = d.add_object(&f.name);
        let a = d.anchor_mut(id, frame);
        a.boxes.push(f.bbox);
        a.points.extend(f.points.iter().map(|q| Prompt { x: q[0], y: q[1], positive: true }));
        ids.push(id);
    }
    let uid = match existing {
        Some(uid) => {
            write(s, "Remove Background: Find Subject", None, cid, lid, uid, &d)?;
            uid
        }
        None => apply_for(s, cid, lid, &d, cmd, matches!(str_p(p, "kind"), Some("mainCharacter" | "allCharacters")))?,
    };
    s.state.selected_layers = vec![lid];
    let mask = decode(s, p, cid, lid, uid, &ids);
    then_propagate(s, p, cid, lid, uid); // Hollistic: the Cut Out menu
    let n = ids.len();
    Ok(
        json!({"layer": lid.0, "effect": uid, "objects": ids, "frame": frame, "mask": mask, "toast": format!("Cut Out: {n} selection{} added", if n == 1 { "" } else { "s" })}),
    )
}

/// The masks the viewer's overlays show for `lid`'s Remove Background (the first on
/// the layer) at comp time `t`: each visible object's colour and its mask on the source frame
/// shown (that frame's own, else the nearest stored in its segment). Empty without the effect.
pub fn shown_masks(s: &Session, cid: ItemId, lid: LayerId, t: effectcraft_time::Tick) -> Vec<([u8; 3], std::sync::Arc<ac::Mask>)> {
    let Some(comp) = s.project.comp(cid) else { return vec![] };
    let Some(layer) = comp.layer(lid) else { return vec![] };
    let Some(g) = layer.effects().and_then(|f| f.groups().find(|g| g.match_id == ac::ID)) else { return vec![] };
    let d = data_of(g);
    if d.anchors.is_empty() {
        return vec![];
    }
    let model = ac::model(&crate::roto::params_static(g));
    let mut r = Renderer::new(&s.project, s.footage.as_ref(), RenderOpts::default());
    r.expr = s.expr.as_deref();
    let ctx = EvalCtx { expr: s.expr.as_deref(), ..EvalCtx::new(&s.project, cid, comp, t) };
    let host = LayerDepthHost::new(&r, ctx, layer);
    let Some(index) = host.index_now() else { return vec![] };
    let Some(sf) = effectcraft_render::ai::locally(|| effectcraft_effects::EffectHost::source_frame_at(&host, index)) else { return vec![] };
    ac::requests(&d, ac::stamp_of(&sf), index, model)
        .iter()
        .filter_map(|req| {
            let o = d.object(req.object).filter(|o| o.visible)?;
            let m = match effectcraft_render::cutout_store::lookup(req) {
                ac::CutoutFrame::Ready(m) => m,
                ac::CutoutFrame::Pending { nearest } => nearest?,
                ac::CutoutFrame::Missing => return None,
            };
            Some((o.colour, m))
        })
        .collect()
}

// ---------------------------------------------------------------- corrections

/// What a prompt on a frame that isn't yet an anchor of its object starts from.
struct Base {
    /// (stamp, object, frame, model, the frame's mask before the correction).
    at: Option<(u64, u32, i64, &'static str, Option<std::sync::Arc<ac::Mask>>)>,
}

impl Base {
    /// Before the prompt is written: a correction keeps the mask the frame showed
    /// in its anchor (the decode's mask prompt, saved with the project, so nothing derived can
    /// lose it). Hollistic: a refine (`prev`: the hash of the anchor's prompts before this one)
    /// keeps the logits those prompts made there instead, as SAM's interactive refine wants: the
    /// mask prompt was only in the caches before, so the same prompts decoded again after a purge
    /// (or an emptied cache folder) gave another mask. The decode reads the anchor's copy alone
    /// (never the cache), so what the viewer showed is what any later decode makes. Logits not made
    /// yet (a click while the previous one still decodes) leave the anchor's earlier mask prompt.
    fn write_anchor(&self, d: &mut CutoutData, prev: Option<u64>) {
        let Some((stamp, object, frame, model, m)) = &self.at else { return };
        let text = match prev {
            None => m.as_deref().and_then(effectcraft_render::cutout_model::base_text),
            Some(h) => effectcraft_render::cutout_model::logits(*stamp, *object, *frame, model, h).map(|l| effectcraft_render::cutout_model::logits_text(&l)),
        };
        if let Some(t) = text {
            d.anchor_mut(*object, *frame).base = Some(t);
        }
    }

    /// Once the prompt is written: a new anchor forgets any logits and cached base a removed
    /// anchor left on the frame. `refine`: the frame was an anchor already (nothing to do).
    fn keep(self, refine: bool) {
        let Some((stamp, object, frame, model, _)) = self.at else { return };
        if refine {
            return;
        }
        effectcraft_render::cutout_model::forget_logits(stamp, object, frame, model);
        effectcraft_render::cutout_model::forget_base(stamp, object, frame, model);
    }
}

/// Item 1: a + / − click or a stroke on a frame that isn't an anchor of `object`
/// makes it one whose decode starts from the frame's current mask (its own, else the nearest
/// finished one of its segment) plus the new prompt; the job then re-runs the two segments it
/// splits. Read before `d` changes (the mask is keyed by the old segments).
#[allow(clippy::too_many_arguments)]
fn correction_base(s: &Session, p: &Value, cid: ItemId, lid: LayerId, uid: Uid, d: &CutoutData, object: u32, frame: i64) -> Base {
    let Ok((_, g)) = instance(s, cid, lid, uid) else { return Base { at: None } };
    let model = ac::model(&crate::roto::params_static(g));
    let Ok((_, stamp, _)) = source_info(s, p, cid, lid, "cutout") else { return Base { at: None } };
    if d.anchor_at(object, frame).is_some() {
        return Base { at: Some((stamp, object, frame, model, None)) };
    }
    let mask = ac::requests(d, stamp, frame, model).into_iter().find(|r| r.object == object).and_then(|r| match effectcraft_render::cutout_store::lookup(&r) {
        ac::CutoutFrame::Ready(m) => Some(m),
        ac::CutoutFrame::Pending { nearest } => nearest,
        ac::CutoutFrame::Missing => None,
    });
    Base { at: Some((stamp, object, frame, model, mask)) }
}

// ---------------------------------------------------------------- overrides

fn kind_p(v: &Value, cmd: &str) -> Result<ac::OverrideKind> {
    match v.as_str() {
        Some("in") => Ok(ac::OverrideKind::In),
        Some("out") => Ok(ac::OverrideKind::Out),
        Some("refine") => Ok(ac::OverrideKind::Refine), // A Refine Edge stroke
        _ => Err(bad(cmd, "`kind` is in, out or refine")),
    }
}

fn duration_p(v: &Value, cmd: &str) -> Result<Duration> {
    match v {
        Value::String(s) if s == "frame" => Ok(Duration::Frame),
        Value::String(s) if s == "untilNextAnchor" => Ok(Duration::UntilNextAnchor),
        Value::Object(o) => match o.get("frames").and_then(Value::as_u64).and_then(|n| u32::try_from(n).ok()).filter(|n| *n >= 1) {
            Some(n) => Ok(Duration::Frames(n)),
            None => Err(bad(cmd, "`duration` {frames: n} needs n ≥ 1")),
        },
        _ => Err(bad(cmd, "`duration` is frame, {frames: n} or untilNextAnchor")),
    }
}

fn points_p(v: &Value, cmd: &str) -> Result<Vec<[f32; 2]>> {
    let raw = v.as_array().ok_or_else(|| bad(cmd, "`points` is [[x, y], …] (source pixels)"))?;
    let mut pts = vec![];
    for q in raw {
        let a: Vec<f64> = q.as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
        if a.len() != 2 || !finite(&a) {
            return Err(bad(cmd, "each point is [x, y]"));
        }
        pts.push([a[0] as f32, a[1] as f32]);
    }
    if pts.is_empty() {
        return Err(bad(cmd, "an override needs points"));
    }
    Ok(pts)
}

fn radius_p(v: &Value, cmd: &str) -> Result<f32> {
    v.as_f64().filter(|r| r.is_finite() && *r > 0.0).map(|r| r as f32).ok_or_else(|| bad(cmd, "`radius` is a positive number (source px)"))
}

/// The fields of `q` (an `add` or `update`) set on `o`.
fn set_fields(o: &mut ac::Override, q: &Value, cmd: &str) -> Result<()> {
    if let Some(v) = q.get("kind").filter(|v| !v.is_null()) {
        o.kind = kind_p(v, cmd)?;
    }
    if let Some(v) = q.get("radius").filter(|v| !v.is_null()) {
        o.radius = radius_p(v, cmd)?;
    }
    if let Some(v) = q.get("points").filter(|v| !v.is_null()) {
        o.points = points_p(v, cmd)?;
    }
    if let Some(v) = q.get("duration").filter(|v| !v.is_null()) {
        o.duration = duration_p(v, cmd)?;
    }
    if let Some(v) = q.get("follow").filter(|v| !v.is_null()) {
        o.follow = v.as_bool().ok_or_else(|| bad(cmd, "`follow` is true or false"))?;
    }
    Ok(())
}

fn override_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "cutout.override";
    let (cid, lid, uid, mut d) = existing(s, p, cmd)?;
    let given = [p.get("add"), p.get("update"), p.get("remove")].iter().filter(|v| v.is_some_and(|v| !v.is_null())).count();
    if given != 1 {
        return Err(bad(cmd, "give one of `add`, `update` or `remove`"));
    }
    let (label, id) = if let Some(q) = p.get("add").filter(|v| !v.is_null()) {
        let (frame, _) = source_frame(s, p, cid, lid, cmd)?;
        let mut sub = q.clone();
        let object = object_p(&mut d, &sub, cmd)?;
        if sub.get("points").is_none_or(Value::is_null) || sub.get("radius").is_none_or(Value::is_null) {
            return Err(bad(cmd, "`add` needs `radius` and `points`"));
        }
        if sub.get("kind").is_none_or(Value::is_null) {
            sub["kind"] = json!("in");
        }
        let mut o = ac::Override { id: d.next_override_id(), object, frame, ..Default::default() };
        set_fields(&mut o, &sub, cmd)?;
        let id = o.id;
        d.overrides.push(o);
        let label = match d.overrides.last().map(|o| o.kind) {
            Some(ac::OverrideKind::Out) => "Force Out",
            Some(ac::OverrideKind::Refine) => "Refine Edge",
            _ => "Force In",
        };
        (label, id)
    } else if let Some(q) = p.get("update").filter(|v| !v.is_null()) {
        let id = q.get("id").and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok()).ok_or_else(|| bad(cmd, "`update` needs `id`"))?;
        let o = d.overrides.iter_mut().find(|o| o.id == id).ok_or_else(|| bad(cmd, format!("no override {id}")))?;
        set_fields(o, q, cmd)?;
        ("Edit Override", id)
    } else {
        let id = p.get("remove").and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok()).ok_or_else(|| bad(cmd, "`remove` is an override id"))?;
        let n = d.overrides.len();
        d.overrides.retain(|o| o.id != id);
        if d.overrides.len() == n {
            return Err(bad(cmd, format!("no override {id}")));
        }
        ("Remove Override", id)
    };
    write(s, label, merge_p(p), cid, lid, uid, &d)?;
    Ok(json!({"layer": lid.0, "effect": uid, "id": id, "overrides": d.overrides.len()}))
}

fn set_span(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "cutout.setSpan";
    let (cid, lid, uid, mut d) = existing(s, p, cmd)?;
    let end = |k: &str| -> Result<Option<i64>> {
        match p.get(k).filter(|v| !v.is_null()) {
            Some(v) => v.as_i64().map(Some).ok_or_else(|| bad(cmd, format!("`{k}` is a source frame"))),
            None => Ok(None),
        }
    };
    d.span = match (end("from")?, end("to")?) {
        (None, None) => None,
        (a, b) => {
            let cur = d.span.unwrap_or([i64::MIN, i64::MAX]);
            let (a, b) = (a.unwrap_or(cur[0]), b.unwrap_or(cur[1]));
            Some([a.min(b), a.max(b)])
        }
    };
    write(s, "Remove Background: Set Span", merge_p(p), cid, lid, uid, &d)?;
    Ok(json!({"layer": lid.0, "effect": uid, "span": d.span}))
}

/// The problem frames of the instance `p` names and the comp times showing each (first showing).
fn problem_list(
    s: &Session,
    p: &Value,
    cmd: &str,
) -> Result<(ItemId, LayerId, Uid, Vec<(u32, effectcraft_track::cutout::confidence::Problem)>, Vec<(effectcraft_time::Tick, i64)>)> {
    let (cid, lid, uid, _) = existing(s, p, cmd)?;
    let inp = crate::cutout_job::inputs(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, uid, s.time_of(cid), None).map_err(EngineError::Other)?;
    let list = effectcraft_render::cutout_prop::problems(&inp.data, inp.span, inp.stamp, inp.model);
    let frames: std::collections::BTreeSet<i64> = list.iter().map(|(_, p)| p.frame).collect();
    let times: Vec<(effectcraft_time::Tick, i64)> = crate::cutout_job::shown_frames(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid)
        .into_iter()
        .filter_map(|(t, f)| f.filter(|f| frames.contains(f)).map(|f| (t, f)))
        .collect();
    Ok((cid, lid, uid, list, times))
}

fn problems(s: &mut Session, p: &Value) -> Result<Value> {
    let (_, lid, uid, list, times) = problem_list(s, p, "cutout.problems")?;
    let frames: Vec<Value> = list
        .iter()
        .map(|(o, q)| {
            let t = times.iter().find(|(_, f)| *f == q.frame).map(|(t, _)| t.seconds());
            json!({"frame": q.frame, "time": t, "object": o, "confidence": q.confidence, "reasons": q.reasons.iter().map(|r| r.key()).collect::<Vec<_>>()})
        })
        .collect();
    Ok(json!({"layer": lid.0, "effect": uid, "count": frames.len(), "frames": frames}))
}

/// `cutout.nextProblem` / `cutout.previousProblem`: as the marker jumps, the current time
/// stays with a notice past the last / before the first; an error when there are none.
fn step_problem(s: &mut Session, p: &Value, next: bool) -> Result<Value> {
    let cmd = if next { "cutout.nextProblem" } else { "cutout.previousProblem" };
    let (cid, _, _, list, times) = problem_list(s, p, cmd)?;
    if list.is_empty() || times.is_empty() {
        return Err(bad(cmd, "No problem frames"));
    }
    let now = s.time_of(cid);
    let ticks: Vec<i64> = times.iter().map(|(t, _)| t.0).collect();
    let found = effectcraft_track::cutout::confidence::step(&ticks, now.0, next);
    match found {
        Some(t) => s.set_time_of(cid, effectcraft_time::Tick(t)),
        None => s.toast(if next { "No next problem frame" } else { "No previous problem frame" }),
    }
    let t = s.time_of(cid);
    let frame = times.iter().find(|(x, _)| *x == t).map(|(_, f)| *f);
    Ok(json!({"time": t.seconds(), "frame": frame, "moved": found.is_some()}))
}
