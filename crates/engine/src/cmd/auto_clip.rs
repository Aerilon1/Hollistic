//! Edit ▸ Clean Up ▸ Auto Clip…: find the scene cuts and cut there.
//!
//! - **What is analysed**: on a sequence (Edit mode) its picture, frame by frame from the start to
//!   the end of its last clip; in a classic comp the footage or precomp layer given (or the first
//!   selected one), over its in–out span, like Layer ▸ Scene Edit Detection.
//! - **How** (`method`): `fast` (default) is the weight-free detector of
//!   [`effectcraft_raster::cuts`] (colour histograms and a motion-compensated difference, adaptive
//!   peaks); `model` asks the installed [`effectcraft_render::ai::FrameAnalyser`] (the ML worker's
//!   scene-change classifier, `maxxvit`) for the probability of a cut between each pair of frames.
//!   `sensitivity` (0…100) maps to the threshold `1 − s/100` for both (defaults: fast 75 = the
//!   detector's 0.25; model 75 too, see [`Method::default_sensitivity`]).
//! - **Preview**: `edit.autoClipAnalyze` runs the analysis as a background job (Window ▸
//!   Progress) and keeps every frame's score (per comp, target and method, until the comp
//!   changes); `edit.autoClipPreview` thresholds them at once, so the dialog's slider is live; its
//!   list shows a small picture of each cut ([`thumbnail`]).
//! - **Apply** (`edit.autoClip`, one undo step): on a sequence, `split` cuts every unlocked clip
//!   that spans a cut (linked clips stay linked to their own part; fades stay on the outer ends)
//!   inside one `with_seq`, or `markers` adds comp markers ("Scene n"); in a classic comp the
//!   layer is split (or marked) by Scene Edit Detection's apply with these cuts. by
//!   default only picture clips and the sound linked to them are cut (`unlinkedAudio: true` also
//!   cuts music and other sound with no picture), and a link group with a locked member at the cut
//!   is skipped whole (its picture would be cut without its sound) and reported in `skipped`.

use std::collections::HashMap;
use std::sync::Arc;

use effectcraft_project::{Comp, ItemId, LayerId, LayerSource, Marker, Project};
use effectcraft_raster::Image;
use effectcraft_raster::cuts;
use effectcraft_render::{ExprHost, FootageSource, LayerCache, RenderOpts, Renderer};
use effectcraft_time::Tick;
use serde_json::{Value, json};

// The analysis, its store and the picks of the clips to split live in
// `effectcraft-cuts` (re-exported: callers name them here).
use effectcraft_cuts::auto_clip::{self, Key, current, cut_targets, put, small, thumb_of};
pub use effectcraft_cuts::auto_clip::{ANALYSIS_SIDE, Analysis, Method, THUMB_W, Thumb, thumbnail};

use super::edit_tracks::{split_at, with_seq};
use super::scene_detect::{self, LayerFrames};
use super::{CommandSpec, b_p, bad, comp_id, f_p, has_comp, resolve_layer, str_p};
use crate::jobs::Apply;
use crate::{EngineError, Result, Session, cmd};

/// Frames per batch (rendered in parallel; one classifier request per batch).
const BATCH: usize = 32;
// ---------------------------------------------------------------- parameters

struct Target {
    comp: ItemId,
    /// `None`: the sequence's picture.
    layer: Option<LayerId>,
    method: Method,
    model: Option<String>,
    stamp: u128,
}

impl Target {
    fn key(&self) -> Key {
        Key { comp: self.comp, layer: self.layer, method: self.method, model: self.model.clone().filter(|_| self.method == Method::Model) }
    }
}

fn target(s: &Session, p: &Value, c: &str) -> Result<Target> {
    let cid = comp_id(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let method = match str_p(p, "method") {
        None => Method::Fast,
        Some(m) => Method::parse(m).ok_or_else(|| bad(c, format!("method: fast|model, not `{m}`")))?,
    };
    let analysable = |id: LayerId| comp.layer(id).is_some_and(|l| matches!(l.source, LayerSource::Footage { .. } | LayerSource::Comp { .. }));
    let layer = if let Some(v) = p.get("layer").filter(|v| !v.is_null()) {
        let id = resolve_layer(comp, v).ok_or_else(|| bad(c, format!("no layer {v}")))?;
        if !analysable(id) {
            return Err(bad(c, "Auto Clip needs a footage or precomp layer"));
        }
        Some(id)
    } else if comp.edit.is_some() {
        None
    } else {
        Some(s.state.selected_layers.iter().copied().find(|l| analysable(*l)).ok_or_else(|| bad(c, "select a footage or precomp layer (or open a sequence)"))?)
    };
    let model = str_p(p, "model").filter(|m| !m.is_empty()).map(str::to_string);
    Ok(Target { comp: cid, layer, method, model, stamp: effectcraft_render::disk_cache::comp_content_key(&s.project, cid) })
}

fn sensitivity_p(p: &Value, m: Method) -> f64 {
    f_p(p, "sensitivity").filter(|v| v.is_finite()).unwrap_or(m.default_sensitivity()).clamp(0.0, 100.0)
}

/// The comp times of the frames to analyse.
fn frame_times(s: &Session, t: &Target) -> Result<Vec<Tick>> {
    let comp = s.project.comp(t.comp).ok_or(EngineError::NoComp)?;
    auto_clip::frame_times(comp, t.layer).ok_or(EngineError::NoComp)
}

// ---------------------------------------------------------------- analysis

/// Where the frames come from (a background job's copy of the session's state).
enum Frames {
    Sequence { project: Arc<Project>, footage: Arc<dyn FootageSource>, expr: Option<Arc<dyn ExprHost>>, cache: Arc<LayerCache>, comp: ItemId },
    Layer(LayerFrames),
}

impl Frames {
    fn new(s: &Session, t: &Target) -> Frames {
        match t.layer {
            Some(l) => Frames::Layer(LayerFrames::new(s, t.comp, l)),
            None => {
                Frames::Sequence { project: s.project.clone(), footage: s.footage.clone(), expr: s.expr.clone(), cache: s.layer_cache.clone(), comp: t.comp }
            }
        }
    }

    /// Run `f` with a getter: comp time → a small frame (long side ≤ [`ANALYSIS_SIDE`]).
    fn with<R>(&self, f: impl FnOnce(&(dyn Fn(Tick) -> Option<Image> + Sync)) -> R) -> Option<R> {
        match self {
            Frames::Layer(lf) => lf.with(|get| f(&|t| get(t).map(|(img, _)| small(&img)))),
            Frames::Sequence { project, footage, expr, cache, comp } => {
                let c = project.comp(*comp)?;
                let scale = (ANALYSIS_SIDE / f64::from(c.width.max(c.height).max(1))).min(1.0);
                let mut r = Renderer::new(project, footage.as_ref(), RenderOpts { scale, draft: true, motion_blur: false, ..RenderOpts::default() });
                r.expr = expr.as_deref();
                r.cache = Some(cache);
                let r = &r;
                Some(f(&|t| Some(small(&r.comp_frame_cpu(*comp, t)))))
            }
        }
    }
}

/// Score every frame of `times` with `method` (see the module docs).
fn analyse(
    frames: &Frames,
    times: &[Tick],
    method: Method,
    model: Option<&str>,
    progress: &dyn Fn(u64, u64) -> bool,
) -> std::result::Result<(Vec<f32>, HashMap<usize, Thumb>), String> {
    use rayon::prelude::*;
    let analyser = match method {
        Method::Model => Some(effectcraft_render::ai::analyser().ok_or("the accurate method needs the AI runtime (the desktop app or the CLI)")?),
        Method::Fast => None,
    };
    let n = times.len() as u64;
    frames
        .with(|get| {
            let mut scores = vec![0f32];
            let mut thumbs: Vec<Thumb> = Vec::with_capacity(times.len());
            let mut prev_sig: Option<cuts::Signature> = None;
            let mut prev_img: Option<Image> = None;
            for (k, chunk) in times.chunks(BATCH).enumerate() {
                let mut imgs: Vec<Option<Image>> = chunk.par_iter().map(|t| get(*t).filter(|i| !i.is_empty())).collect();
                // A frame that can't be made (past the footage's end) is black at the others' size.
                let size = imgs.iter().flatten().map(|i| (i.width, i.height)).next().or(prev_img.as_ref().map(|i| (i.width, i.height))).unwrap_or((64, 36));
                let imgs: Vec<Image> = imgs
                    .iter_mut()
                    .map(|i| i.take().filter(|i| (i.width, i.height) == size).unwrap_or_else(|| Image::filled(size.0, size.1, [0.0, 0.0, 0.0, 1.0])))
                    .collect();
                thumbs.extend(imgs.par_iter().map(thumb_of).collect::<Vec<_>>());
                match &analyser {
                    None => {
                        let sigs: Vec<cuts::Signature> = imgs.par_iter().map(cuts::signature).collect();
                        let mut pairs: Vec<(Option<&cuts::Signature>, &cuts::Signature)> = vec![];
                        for (i, s) in sigs.iter().enumerate() {
                            pairs.push((if i == 0 { prev_sig.as_ref() } else { sigs.get(i - 1) }, s));
                        }
                        let d: Vec<Option<f32>> = pairs.par_iter().map(|(a, b)| a.map(|a| cuts::dissimilarity(a, b))).collect();
                        scores.extend(d.into_iter().flatten());
                        prev_sig = sigs.last().cloned();
                    }
                    Some(an) => {
                        // The last frame of the previous batch leads, so every pair is scored once.
                        let mut run: Vec<Image> = prev_img.take().into_iter().collect();
                        run.extend(imgs.iter().cloned());
                        let base = (k * BATCH) as u64;
                        let s = an.cut_scores(model, &run, &|d, _| progress(base + d as u64, n))?;
                        scores.extend(s);
                        prev_img = run.pop();
                    }
                }
                if !progress((((k + 1) * BATCH).min(times.len())) as u64, n) {
                    return Err(crate::render_queue::CANCELLED.to_string());
                }
            }
            scores.truncate(times.len());
            scores.resize(times.len(), 0.0);
            // Keep the pictures of every possible cut and the frame before it.
            let a = Analysis { method, scores: scores.clone(), ..Analysis::default() };
            let mut keep: HashMap<usize, Thumb> = HashMap::new();
            for c in a.cuts(100.0) {
                for i in [c.saturating_sub(1), c] {
                    if let Some(t) = thumbs.get(i) {
                        keep.insert(i, t.clone());
                    }
                }
            }
            Ok((scores, keep))
        })
        .ok_or_else(|| "the composition or layer is gone".to_string())?
}

/// Start the analysis of `t` as a background job; `then` runs on the UI thread with the session
/// when it is stored (its value is the job's result).
/// `what` names the job in Window ▸ Progress ("Auto Clip"; Hollistic: "Split Scenes").
fn spawn(
    s: &mut Session,
    t: Target,
    wait: bool,
    what: &str,
    then: impl FnOnce(&mut Session, Arc<Analysis>) -> Result<Value> + Send + 'static,
) -> Result<Value> {
    let times = frame_times(s, &t)?;
    if times.len() < 2 {
        return Err(bad("edit.autoClip", "too short to have cuts"));
    }
    let frames = Frames::new(s, &t);
    let label = match t.layer.and_then(|l| s.project.comp(t.comp).and_then(|c| c.layer(l))) {
        Some(l) => format!("{what}: {}", l.name),
        None => format!("{what}: {}", s.project.item(t.comp).map(|i| i.name.clone()).unwrap_or_default()),
    };
    s.spawn_task("autoClip", label, wait, move |ctl| {
        let (scores, thumbs) = analyse(&frames, &times, t.method, t.model.as_deref(), &|d, n| ctl.progress(d, n))?;
        let a = Arc::new(Analysis { stamp: t.stamp, method: t.method, times, scores, thumbs });
        put(t.key(), a.clone());
        let apply: Apply = Box::new(move |s: &mut Session| then(s, a));
        Ok(apply)
    })
}

// ---------------------------------------------------------------- commands

fn analyze(s: &mut Session, p: &Value) -> Result<Value> {
    let t = target(s, p, "edit.autoClipAnalyze")?;
    if current(&t.key(), t.stamp).is_some() {
        return Ok(json!({"analysed": true}));
    }
    // One analysis of a target at a time.
    if s.jobs().iter().any(|j| j.kind == "autoClip" && j.running) {
        return Ok(json!({"analysed": false, "running": true}));
    }
    spawn(s, t, b_p(p, "wait").unwrap_or(false), "Auto Clip", |_, a| Ok(json!({"analysed": true, "frames": a.times.len()})))
}

fn cut_list(a: &Analysis, sensitivity: f64) -> Vec<Value> {
    a.cuts(sensitivity)
        .into_iter()
        .filter_map(|i| Some(json!({"frame": i, "time": a.times.get(i)?.seconds(), "score": a.scores.get(i).copied().unwrap_or(0.0)})))
        .collect()
}

fn preview(s: &mut Session, p: &Value) -> Result<Value> {
    let t = target(s, p, "edit.autoClipPreview")?;
    let sens = sensitivity_p(p, t.method);
    match current(&t.key(), t.stamp) {
        Some(a) => {
            let cuts = cut_list(&a, sens);
            Ok(
                json!({"analysed": true, "method": t.method.name(), "sensitivity": sens, "frames": a.times.len(), "count": cuts.len(), "cuts": cuts, "comp": t.comp.0, "layer": t.layer.map(|l| l.0)}),
            )
        }
        None => {
            let job = s.jobs().into_iter().find(|j| j.kind == "autoClip" && j.running);
            Ok(json!({"analysed": false, "running": job.is_some(), "fraction": job.and_then(|j| j.fraction), "comp": t.comp.0, "layer": t.layer.map(|l| l.0)}))
        }
    }
}

/// How cuts are applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApplyAs {
    Split,
    Markers,
}

fn apply_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "edit.autoClip";
    let t = target(s, p, c)?;
    let sens = sensitivity_p(p, t.method);
    let mode = match str_p(p, "apply").unwrap_or("split") {
        "split" => ApplyAs::Split,
        "markers" => ApplyAs::Markers,
        x => return Err(bad(c, format!("apply: split|markers, not `{x}`"))),
    };
    let targets: Option<Vec<LayerId>> = match p.get("layers") {
        Some(Value::Array(_)) => Some(super::layers_p(s, p)?.1),
        _ => None,
    };
    let unlinked_audio = b_p(p, "unlinkedAudio").unwrap_or(false);
    let (cid, layer) = (t.comp, t.layer);
    let run = move |s: &mut Session, a: Arc<Analysis>| -> Result<Value> {
        // An analysis run in the background is applied when it ends: not to
        // a sequence edited meanwhile (its cut times would be the old picture's).
        if a.stamp != effectcraft_render::disk_cache::comp_content_key(&s.project, cid) {
            return Err(bad(c, "the composition changed while it was analysed: run Auto Clip again"));
        }
        let times: Vec<Tick> = a.cuts(sens).into_iter().filter_map(|i| a.times.get(i).copied()).collect();
        apply(s, cid, layer, mode, &times, targets.as_deref(), unlinked_audio)
    };
    match current(&t.key(), t.stamp) {
        Some(a) => run(s, a),
        None => spawn(s, t, b_p(p, "wait").unwrap_or(false), "Auto Clip", run),
    }
}

/// Hollistic: the end of the toast Split Scenes leaves ("3 cuts · Undo"); a click on a toast that
/// ends with it undoes.
pub const UNDO_TOAST: &str = " · Undo";

/// Hollistic: `edit.splitScenes`, the clip menu's and the Edit toolbar's Split Scenes in one
/// click: Auto Clip's analysis of the sequence (the fast method, its default sensitivity; a
/// background job when it isn't stored yet), then the clips `layers` (default the selected clips,
/// or every clip) split at the cuts as one undo step ("Split Scenes"), and a toast "N cuts · Undo".
fn split_scenes(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "edit.splitScenes";
    let cid = comp_id(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    if comp.edit.is_none() {
        return Err(bad(c, "Split Scenes cuts the clips of a sequence: open it in the Edit view"));
    }
    let only: Option<Vec<LayerId>> = match p.get("layers") {
        Some(Value::Array(_)) => Some(super::layers_p(s, p)?.1),
        _ => {
            let sel: Vec<LayerId> = s.state.selected_layers.iter().copied().filter(|id| comp.layer(*id).is_some()).collect();
            (!sel.is_empty()).then_some(sel)
        }
    };
    let t = target(s, &json!({"comp": cid.0}), c)?;
    let sens = sensitivity_p(p, t.method);
    let run = move |s: &mut Session, a: Arc<Analysis>| -> Result<Value> {
        if a.stamp != effectcraft_render::disk_cache::comp_content_key(&s.project, cid) {
            return Err(bad(c, "the sequence changed while it was analysed: run Split Scenes again"));
        }
        let times: Vec<Tick> = a.cuts(sens).into_iter().filter_map(|i| a.times.get(i).copied()).collect();
        let mut r = apply_as(s, cid, None, ApplyAs::Split, &times, only.as_deref(), false, "Split Scenes")?;
        r["toast"] = json!(split_toast(r.get("made").and_then(Value::as_u64).unwrap_or(0)));
        Ok(r)
    };
    match current(&t.key(), t.stamp) {
        Some(a) => {
            let r = run(s, a)?;
            s.toast(split_toast(r.get("made").and_then(Value::as_u64).unwrap_or(0)));
            Ok(r)
        }
        None => spawn(s, t, b_p(p, "wait").unwrap_or(false), "Split Scenes", run),
    }
}

/// Hollistic: what Split Scenes says when it is done (`cuts`: the cuts that split something).
pub fn split_toast(cuts: u64) -> String {
    match cuts {
        0 => "Split Scenes found no scene change in these clips".to_string(),
        1 => format!("1 cut{UNDO_TOAST}"),
        n => format!("{n} cuts{UNDO_TOAST}"),
    }
}

/// Apply `cuts` (comp times) to the sequence or layer, as one undo step.
pub fn apply(
    s: &mut Session,
    cid: ItemId,
    layer: Option<LayerId>,
    mode: ApplyAs,
    cuts: &[Tick],
    only: Option<&[LayerId]>,
    unlinked_audio: bool,
) -> Result<Value> {
    apply_as(s, cid, layer, mode, cuts, only, unlinked_audio, "Auto Clip")
}

/// [`apply`] as the undo step `label`. On a sequence the reply's `made` counts the cuts that
/// split something.
#[allow(clippy::too_many_arguments)]
fn apply_as(
    s: &mut Session,
    cid: ItemId,
    layer: Option<LayerId>,
    mode: ApplyAs,
    cuts: &[Tick],
    only: Option<&[LayerId]>,
    unlinked_audio: bool,
    label: &str,
) -> Result<Value> {
    let secs: Vec<f64> = cuts.iter().map(|t| t.seconds()).collect();
    if cuts.is_empty() {
        return Ok(json!({"cuts": secs, "split": 0, "made": 0}));
    }
    super::app_more::grouped(s, label, |s| match layer {
        // A classic comp's layer: Scene Edit Detection's apply with these cuts.
        Some(lid) => {
            let m = if mode == ApplyAs::Split { scene_detect::Mode::Split } else { scene_detect::Mode::Markers };
            let r = scene_detect::apply(s, cid, lid, m, cuts)?;
            Ok(json!({"cuts": secs, "layers": r.get("layers").cloned().unwrap_or(Value::Null)}))
        }
        None if mode == ApplyAs::Markers => {
            s.edit("Auto Clip", None, |proj, _| {
                let c = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
                for (i, t) in cuts.iter().enumerate() {
                    let comment = format!("Scene {}", i + 2);
                    c.markers.retain(|m| !(m.time == *t && m.comment == comment));
                    c.markers.push(Marker { time: *t, comment, ..Default::default() });
                }
                c.markers.sort_by_key(|m| m.time);
                Ok(())
            })?;
            Ok(json!({"cuts": secs, "markers": cuts.len()}))
        }
        None => {
            let only: Option<Vec<LayerId>> = only.map(|ids| s.project.comp(cid).map(|c| super::edit_tracks::expand_links(c, ids)).unwrap_or_default());
            let (n, made, skipped) = s.edit(label, None, |proj, st| {
                with_seq(proj, cid, true, |_, c, next| {
                    let mut created_all = vec![];
                    let mut skipped: Vec<Value> = vec![];
                    let mut made = 0usize;
                    // Hollistic: the pieces of the clips named are cut at the later cuts too.
                    let mut only = only.clone();
                    for t in cuts {
                        let busy = in_transition(c, *t);
                        let (ids, locked_groups) = cut_targets(c, *t, &busy, only.as_deref(), unlinked_audio);
                        let created = split_at(c, &ids, *t, next);
                        made += usize::from(!created.is_empty());
                        if let Some(o) = only.as_mut() {
                            o.extend(created.iter().copied());
                        }
                        // Each cut's pieces get link groups of their own (one per group split).
                        super::cuts::relink(c, &created, next);
                        created_all.extend(created);
                        skipped.extend(locked_groups.into_iter().map(|g| {
                            json!({"time": t.seconds(), "layers": g.iter().map(|id| id.0).collect::<Vec<_>>(), "why": "a linked clip is on a locked track"})
                        }));
                    }
                    st.selected_layers.retain(|id| c.layer(*id).is_some());
                    Ok((created_all.len(), made, skipped))
                })
            })?;
            if !skipped.is_empty() {
                s.toast(format!("{label} left {} linked clip group(s) uncut: one of each is on a locked track", skipped.len()));
            }
            Ok(json!({"cuts": secs, "split": n, "made": made, "skipped": skipped}))
        }
    })
}

/// The clips of a transition whose overlap contains `t`, with their linked
/// clips (`effectcraft_cuts::auto_clip::transition_clips`).
fn in_transition(c: &Comp, t: Tick) -> Vec<LayerId> {
    super::edit_tracks::expand_links(c, &auto_clip::transition_clips(c, t))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "edit.autoClipAnalyze",
            "Auto Clip Analysis",
            [],
            None,
            "{comp?, layer? (a classic comp's footage/precomp layer; default the selection, or the sequence's picture), method?: fast|model, model?, wait?}",
            has_comp,
            analyze
        ),
        crate::query!("edit.autoClipPreview", "Auto Clip Preview", "{comp?, layer?, method?, sensitivity? (0–100)}", preview),
        cmd!(
            "edit.autoClip",
            "Auto Clip",
            [],
            None,
            "{comp?, layer?, method?: fast|model, model?, sensitivity? (0–100; threshold 1 − s/100; default 75 for both), apply?: split|markers, layers? (sequence clips to split; default every unlocked picture clip and its linked sound), unlinkedAudio? (also cut sound with no picture), wait?}",
            has_comp,
            apply_cmd
        ),
        cmd!("edit.autoClipDialog", "Auto Clip...", [], None, "{}", has_comp, |s, p| super::frontend(s, "edit.autoClipDialog", p)),
        // Hollistic: the clip menu's and the Edit toolbar's one-click Split Scenes.
        cmd!(
            "edit.splitScenes",
            "Split Scenes",
            [],
            None,
            "{comp?, layers? (default the selected clips, or every clip), sensitivity? (0-100, default 75), wait?}: finds the scene changes of the sequence (Auto Clip's fast analysis) and splits the clips there, one undo step; toasts \"N cuts · Undo\"",
            has_comp,
            split_scenes
        ),
    ]
}
