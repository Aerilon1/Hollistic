//! The Warp Stabilizer keeps its analysis.
//!
//! - **Keys of older builds** ([`migrate_keys`]): an analysis key (and a 3D Camera Tracker tracks
//!   key) is [`frames_signature`] now; a key equal to the older [`signature`] of the
//!   project as read (or as its footage paths resolved) is rewritten to the new form when the
//!   project opens, so it isn't cleared by the next edit.
//! - **A finished analysis is no undo step** ([`land`]): it is written into the current project
//!   (modified, revision bumped, like Resolution) and into every state of the history where the
//!   same effect is unanalysed with the frames it was made from (the states its edit cleared it
//!   in), so Undo undoes the user's edit and keeps the analysis where it holds. After Undo /
//!   Redo, a Warp Stabilizer left unanalysed is queued again ([`requeue`]).
//! - **An export runs a queued analysis first** ([`prepare`]): before an item's first frame,
//!   every unanalysed Warp Stabilizer in its comps (and the comps they nest) is analysed into the
//!   project it renders, "Analysing Warp Stabilizer for <layer>" being the progress note; a
//!   failure fails the item naming the layer, a stop stops it. The results are written into
//!   the session when the render is polled ([`Session::land_export_analyses`]).

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use effectcraft_effects::camera_tracker as ct;
use effectcraft_effects::warp_stab::{self, ANALYSIS, ANALYSIS_KEY};
use effectcraft_keyframe::Value;
use effectcraft_project::{GroupKind, ItemId, ItemKind, LayerId, LayerSource, Project, PropGroup, Uid};
use effectcraft_render::{ExprHost, FootageSource, LayerCache};

use super::warp::{
    RunningWarp, WarpShared, WarpTurn, WarpWork, analysis_key, analysis_times, analyze_now, best_seed, frames_signature, grid, reuse_base, seed_candidates,
    signature,
};
use crate::tracking::lock;
use crate::{EngineError, Session};

fn effect_is(g: &PropGroup, id: &str) -> bool {
    matches!(&g.kind, GroupKind::Effect { effect } if effect == id)
}

fn str_of(g: &PropGroup, m: &str) -> String {
    match g.prop(m).map(|p| &p.value) {
        Some(Value::Str(s)) => s.clone(),
        _ => String::new(),
    }
}

fn set_str(g: &mut PropGroup, m: &str, v: &str) {
    if let Some(p) = g.prop_mut(m) {
        p.value = Value::Str(v.to_string());
        p.keys.clear();
    }
}

/// The key a Warp Stabilizer (its analysis) or a 3D Camera Tracker (its tracks) stores.
fn key_member(g: &PropGroup) -> Option<&'static str> {
    if effect_is(g, warp_stab::ID) {
        Some(ANALYSIS_KEY)
    } else if effect_is(g, ct::ID) {
        Some(ct::TRACKS_KEY)
    } else {
        None
    }
}

/// Rewrite the keys of `p` that an older build made: equal to the older signature of the layer in
/// `read` (the project as read, before its footage paths were resolved) or in `p`, followed by
/// what the key adds to it (a tracker's "+detailed"). Returns how many were rewritten. Other keys
/// stay: the next edit clears their analysis as before.
pub(crate) fn migrate_keys(read: &Project, p: &mut Project) -> usize {
    let mut fixes = vec![];
    for (cid, it) in &p.items {
        let ItemKind::Comp(c) = &it.kind else { continue };
        for l in c.layers.iter() {
            let Some(fx) = l.effects() else { continue };
            if !fx.groups().any(|g| key_member(g).is_some()) {
                continue;
            }
            let mut olds = vec![signature(p, *cid, l)];
            if let Some(rl) = read.comp(*cid).and_then(|rc| rc.layer(l.id)) {
                olds.push(signature(read, *cid, rl));
            }
            let new = frames_signature(p, *cid, l);
            for g in fx.groups() {
                let Some(m) = key_member(g) else { continue };
                let key = str_of(g, m);
                let rest = olds.iter().find_map(|o| key.strip_prefix(o.as_str()).filter(|r| r.is_empty() || *r == "+detailed"));
                if let Some(rest) = rest {
                    fixes.push((*cid, l.id, g.uid, m, format!("{new}{rest}")));
                }
            }
        }
    }
    let n = fixes.len();
    for (cid, lid, uid, m, key) in fixes {
        if let Some(g) = p.comp_mut(cid).and_then(|c| c.layer_mut(lid)).and_then(|l| l.props.find_group_mut(uid)) {
            set_str(g, m, &key);
        }
    }
    n
}

/// Every analysis key an older build made, rewritten where it holds for the project
/// as read (`read`) or as it is now: the Warp Stabilizer's and 3D Camera Tracker's
/// ([`migrate_keys`]), the Roto Brush / Object Matte Input Keys ([`crate::roto::migrate_keys`]) and
/// the Auto Reframe / AI Object Detection keys (`effectcraft_cuts::reframe::migrate_keys`).
/// Every path that loads a saved project calls it (open, Import Project, a template).
pub(crate) fn migrate_analysis_keys(read: &Project, p: &mut Project) -> usize {
    migrate_keys(read, p) + crate::roto::migrate_keys(read, p) + effectcraft_cuts::reframe::migrate_keys(read, p)
}

/// Import Project offsets every id of `p` by `offset` (`offset_ids`): the
/// keys that held in `before` (the project before that) are rewritten for the new ids, as
/// [`frames_signature`] names the source item. Others stay (the next edit clears them as before).
pub(crate) fn rekey(before: &Project, p: &mut Project, offset: u64) {
    let mut fixes = vec![];
    for (cid, it) in &before.items {
        let ItemKind::Comp(c) = &it.kind else { continue };
        for l in c.layers.iter() {
            let Some(fx) = l.effects() else { continue };
            let (old, ncid, nlid) = (frames_signature(before, *cid, l), ItemId(cid.0.saturating_add(offset)), LayerId(l.id.0.saturating_add(offset)));
            for g in fx.groups() {
                let Some(m) = key_member(g) else { continue };
                let key = str_of(g, m);
                if let Some(rest) = key.strip_prefix(old.as_str()).filter(|r| r.is_empty() || *r == "+detailed") {
                    fixes.push((ncid, nlid, g.uid.saturating_add(offset), m, rest.to_string()));
                }
            }
        }
    }
    for (cid, lid, uid, m, rest) in fixes {
        let Some(new) = p.comp(cid).and_then(|c| c.layer(lid)).map(|l| frames_signature(p, cid, l)) else { continue };
        if let Some(g) = p.comp_mut(cid).and_then(|c| c.layer_mut(lid)).and_then(|l| l.props.find_group_mut(uid)) {
            set_str(g, m, &format!("{new}{rest}"));
        }
    }
    crate::roto::rekey(before, p, offset); // Roto Brush / Object Matte too
}

/// Whether `p` gives Warp Stabilizer `uid` of `l` the input an analysis was made
/// from (`None`: not checked, the web's worker).
fn same_input(p: &Project, cid: ItemId, l: &effectcraft_project::Layer, uid: Uid, input: Option<&str>) -> bool {
    input.is_none_or(|i| crate::analysis::frames_key::fork::input_text(p, cid, l, uid) == i)
}

/// `p` with `values` written into Warp Stabilizer `uid`, when it is there unanalysed and its
/// layer's frames are the ones `key` names (and its input is `input`); else `None`.
fn patched(p: &Project, (cid, lid, uid): (ItemId, LayerId, Uid), key: &str, input: Option<&str>, values: &[(&str, String)]) -> Option<Project> {
    let l = p.comp(cid)?.layer(lid)?;
    let g = l.props.find_group(uid)?;
    if !str_of(g, ANALYSIS).is_empty() || analysis_key(p, cid, l, g) != key || !same_input(p, cid, l, uid, input) {
        return None;
    }
    let mut out = p.clone();
    let g = out.comp_mut(cid)?.layer_mut(lid)?.props.find_group_mut(uid)?;
    for (m, v) in values {
        set_str(g, m, v);
    }
    Some(out)
}

/// Write a finished analysis of Warp Stabilizer `t` (made from the frames `key` names) into the
/// session without an undo step: `apply` writes it into the current project; `values` (the
/// effect's Analysis and its key) go into every history state where the effect is unanalysed with
/// those frames. When the layer's frames changed during the analysis nothing is written to the
/// current project and the effect is queued again (the history still gets it). Fails, changing
/// nothing, when the effect is gone or `apply` fails.
/// `input` ([`crate::analysis::frames_key::fork::input_text`]) is what it was made
/// from besides the frames: the masks, effects above, a precomp's contents. It lands, in the
/// project and the history, only where they are the same: the saved key names only the frames, so
/// no later edit would notice.
#[allow(clippy::too_many_arguments)]
pub(crate) fn land(
    s: &mut Session,
    t: (ItemId, LayerId, Uid),
    key: &str,
    input: Option<&str>,
    values: &[(&str, String)],
    apply: impl FnOnce(&mut PropGroup) -> crate::Result<()>,
) -> crate::Result<()> {
    let (cid, lid, uid) = t;
    let gone = || EngineError::Other("the Warp Stabilizer was removed during analysis".into());
    let l = s.project.comp(cid).and_then(|c| c.layer(lid)).ok_or_else(gone)?;
    let g = l.props.find_group(uid).ok_or_else(gone)?;
    let current = analysis_key(&s.project, cid, l, g) == key && same_input(&s.project, cid, l, uid, input);
    let before = s.project.clone();
    if current {
        let mut p = (*s.project).clone();
        let g = p.comp_mut(cid).and_then(|c| c.layer_mut(lid)).and_then(|l| l.props.find_group_mut(uid)).ok_or_else(gone)?;
        apply(g)?;
        s.project = Arc::new(p);
    }
    patch_history(s, &before, t, key, input, values);
    s.bump();
    if !current {
        // Hollistic (warp reuse): not when Undo / Redo left it analysed meanwhile (it would be
        // analysed again for nothing).
        let unanalysed = s.project.comp(cid).and_then(|c| c.layer(lid)).and_then(|l| l.props.find_group(uid)).is_some_and(|g| str_of(g, ANALYSIS).is_empty());
        if unanalysed && !s.warp_pending.contains(&t) {
            s.warp_pending.push(t);
        }
        return Err(EngineError::Other("the layer's frames or input changed during the analysis: it is analysed again".into()));
    }
    Ok(())
}

/// [`land`]'s history part: every state of the undo / redo line and the branches, each patched
/// once (a state shared by two places stays one state: the History panel knows states by
/// address), `before` (the current project before the result) becoming the current one.
fn patch_history(s: &mut Session, before: &Arc<Project>, t: (ItemId, LayerId, Uid), key: &str, input: Option<&str>, values: &[(&str, String)]) {
    let addr = |a: &Arc<Project>| Arc::as_ptr(a) as usize;
    let mut map: HashMap<usize, Arc<Project>> = HashMap::new();
    map.insert(addr(before), s.project.clone());
    // The replaced states live until every place is patched: no address is reused meanwhile.
    let mut old: Vec<Arc<Project>> = vec![];
    let mut fix = |a: &mut Arc<Project>| {
        let k = addr(a);
        let n = map.entry(k).or_insert_with(|| patched(a, t, key, input, values).map(Arc::new).unwrap_or_else(|| a.clone())).clone();
        if !Arc::ptr_eq(&n, a) {
            old.push(std::mem::replace(a, n));
        }
    };
    for (_, a) in s.history.undo.iter_mut().chain(s.history.redo.iter_mut()) {
        fix(a);
    }
    for b in &mut s.history.branches {
        fix(&mut b.parent);
        for (_, a) in &mut b.steps {
            fix(a);
        }
    }
    drop(old);
}

/// The key and the values [`land`] writes into the history, from a worker's analysed group.
pub(crate) fn result_values(g: &PropGroup) -> (String, [(&'static str, String); 2]) {
    let key = str_of(g, ANALYSIS_KEY);
    (key.clone(), [(ANALYSIS, str_of(g, ANALYSIS)), (ANALYSIS_KEY, key)])
}

/// After Undo / Redo: the Warp Stabilizers left unanalysed are queued again (but not the one being
/// analysed: its result lands where it holds). left so by the step:
/// analysed (or not there) in `was`, the state before it; one the user cancelled, or whose
/// analysis failed, isn't started by an unrelated Undo.
pub(crate) fn requeue(s: &mut Session, was: &Project) {
    super::warp::drop_stale(s); // Hollistic (warp reuse): the job the step made unnecessary stops
    let running = s.warp_target();
    let had = |cid: ItemId, lid: LayerId, uid: Uid| {
        was.comp(cid).and_then(|c| c.layer(lid)).and_then(|l| l.props.find_group(uid)).is_none_or(|g| !str_of(g, ANALYSIS).is_empty())
    };
    let mut todo = vec![];
    for (cid, it) in &s.project.items {
        let ItemKind::Comp(c) = &it.kind else { continue };
        for l in c.layers.iter() {
            let mut fresh = l
                .effects()
                .into_iter()
                .flat_map(|e| e.groups())
                .filter(|g| effect_is(g, warp_stab::ID) && str_of(g, ANALYSIS).is_empty())
                .map(|g| (*cid, l.id, g.uid))
                .filter(|t| running != Some(*t) && !s.warp_pending.contains(t) && had(t.0, t.1, t.2))
                .peekable();
            // (an adjustment layer or a single frame can't be analysed: `start_warp` refuses)
            if fresh.peek().is_some() && !l.switches.adjustment && analysis_times(c, l).len() >= 2 {
                todo.extend(fresh);
            }
        }
    }
    s.warp_pending.extend(todo);
}

/// An analysis an export's pre-stage made, for the session ([`Session::land_export_analyses`]).
#[derive(Clone, Debug)]
pub struct ExportAnalysis {
    pub target: (ItemId, LayerId, Uid),
    pub key: String,
    /// The input it was made from ([`land`]).
    pub input: String,
    pub analysis: String,
}

/// What [`prepare`] made, waiting for the session.
pub type ExportAnalyses = Mutex<Vec<ExportAnalysis>>;

/// Before an export's first frame: the unanalysed Warp Stabilizers of `comps` and the comps they
/// nest (enabled, on a layer with its effects on, footage at least two frames long) are analysed
/// into `project`, with `note` saying which. A failure is the error, naming the layer; a stop
/// returns `effectcraft_render::flow_drawings::CANCELLED`.
pub(crate) fn prepare(
    project: &mut Arc<Project>,
    footage: &Arc<dyn FootageSource>,
    expr: &Option<Arc<dyn ExprHost>>,
    comps: &[ItemId],
    turn: &Mutex<WarpTurn>,
    note: &mut dyn FnMut(&str),
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<ExportAnalysis>, String> {
    let mut todo = vec![];
    let mut seen = BTreeSet::new();
    let mut stack = comps.to_vec();
    while let Some(cid) = stack.pop() {
        if !seen.insert(cid) || seen.len() > 10_000 {
            continue;
        }
        let Some(c) = project.comp(cid) else { continue };
        for l in c.layers.iter() {
            if let LayerSource::Comp { item } = l.source {
                stack.push(item);
            }
            if !l.switches.effects || l.switches.adjustment || analysis_times(c, l).len() < 2 {
                continue;
            }
            for (index, g) in l.effects().into_iter().flat_map(|e| e.groups()).enumerate() {
                if effect_is(g, warp_stab::ID) && g.enabled && str_of(g, ANALYSIS).is_empty() {
                    todo.push((cid, l.id, g.uid, index, l.name.clone()));
                }
            }
        }
    }
    let mut out = vec![];
    if todo.is_empty() {
        return Ok(out);
    }
    let cache = Arc::new(LayerCache::new(256 << 20));
    let seeds = lock(turn).seeds.clone(); // Hollistic (warp reuse)
    for (cid, lid, uid, index, name) in todo {
        if cancel() {
            return Err(effectcraft_render::flow_drawings::CANCELLED.to_string());
        }
        let label = format!("Analysing Warp Stabilizer for {name}");
        note(&label);
        let (work, key, input) = {
            let Some(c) = project.comp(cid) else { continue };
            let Some(l) = c.layer(lid) else { continue };
            let Some(g) = l.props.find_group(uid) else { continue };
            let size = effectcraft_render::effect_bounds(project, c, l).0;
            let detailed = g.prop("advanced/detailedAnalysis").is_some_and(|p| p.value.as_bool());
            let times = analysis_times(c, l);
            // Hollistic (warp reuse): only the frames no earlier analysis of them holds.
            // (the pre-stage reports no AI warning: the seeds' are left out)
            let reuse = grid(c, l, &times)
                .and_then(|gr| {
                    best_seed(seed_candidates(project, &seeds, &reuse_base(project, cid, l, g), &Default::default()), gr, times.len(), size, detailed)
                })
                .map(|(r, _)| r);
            let work = WarpWork {
                project: project.clone(),
                footage: footage.clone(),
                expr: expr.clone(),
                cache: cache.clone(),
                comp: cid,
                layer: lid,
                effect_index: index,
                size,
                detailed,
                times,
                reuse,
            };
            (work, analysis_key(project, cid, l, g), crate::analysis::frames_key::fork::input_text(project, cid, l, uid))
        };
        // The session's background analysis of this effect from these frames: wait
        // for it and take its result; else claim the effect (until the caller has its result, in
        // `JobShared::warp`), so the session doesn't analyse it in the background meanwhile.
        let target = (cid, lid, uid);
        let running = {
            let mut t = lock(turn);
            let r = t.running.clone().filter(|r| r.target == target && r.key == key && r.input == input && r.shared.usable());
            if r.is_none() {
                t.claimed.push(target);
            }
            r
        };
        let waited = match &running {
            Some(r) => wait_for(r, &label, note, cancel)?,
            None => None,
        };
        if let Some(analysis) = waited {
            if let Some(g) = Arc::make_mut(project).comp_mut(cid).and_then(|c| c.layer_mut(lid)).and_then(|l| l.props.find_group_mut(uid)) {
                set_str(g, ANALYSIS, &analysis);
                set_str(g, ANALYSIS_KEY, &key);
            }
            out.push(ExportAnalysis { target, key, input, analysis });
            continue;
        }
        {
            // (the background analysis failed or was stopped: it is made here)
            let mut t = lock(turn);
            if !t.claimed.contains(&target) {
                t.claimed.push(target);
            }
        }
        let shared = WarpShared::default();
        let r = std::thread::scope(|sc| {
            let job = std::thread::Builder::new().name("warp-export".into()).spawn_scoped(sc, || analyze_now(work, &shared)).map_err(|e| e.to_string())?;
            let mut shown = u64::MAX;
            while !job.is_finished() {
                if cancel() {
                    shared.cancel.store(true, Ordering::Relaxed);
                }
                let p = shared.state.lock().map(|s| (s.done, s.total)).unwrap_or_default();
                let pc = (100 * p.0).checked_div(p.1).unwrap_or(0);
                if pc != shown {
                    shown = pc;
                    note(&format!("{label}: {pc}%"));
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            job.join().map_err(|_| "the analysis stopped unexpectedly".to_string())?
        });
        let analysis = match r {
            Ok(a) => a,
            Err(e) if e == effectcraft_render::flow_drawings::CANCELLED => return Err(e),
            Err(e) => return Err(format!("Warp Stabilizer on “{name}”: {e}")),
        };
        if let Some(g) = Arc::make_mut(project).comp_mut(cid).and_then(|c| c.layer_mut(lid)).and_then(|l| l.props.find_group_mut(uid)) {
            set_str(g, ANALYSIS, &analysis);
            set_str(g, ANALYSIS_KEY, &key);
        }
        out.push(ExportAnalysis { target: (cid, lid, uid), key, input, analysis });
    }
    Ok(out)
}

/// Wait for the session's background analysis `r` (its progress in `note`): the
/// analysis as stored, `None` when it failed or was cancelled (the pre-stage makes it then), or the
/// export's stop.
fn wait_for(r: &RunningWarp, label: &str, note: &mut dyn FnMut(&str), cancel: &dyn Fn() -> bool) -> Result<Option<String>, String> {
    let mut shown = u64::MAX;
    loop {
        let (finished, done, total) = {
            let st = lock(&r.shared.state);
            (st.finished, st.done, st.total)
        };
        if finished {
            return Ok(r.shared.stored());
        }
        if cancel() {
            return Err(effectcraft_render::flow_drawings::CANCELLED.to_string());
        }
        let pc = (100 * done).checked_div(total).unwrap_or(0);
        if pc != shown {
            shown = pc;
            note(&format!("{label}: {pc}% (the background analysis)"));
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

impl Session {
    /// The analyses a render's pre-stage made ([`prepare`]), written into the project as a
    /// finished background analysis is ([`land`]): where the effect is still unanalysed.
    pub(crate) fn land_export_analyses(&mut self, made: Vec<ExportAnalysis>) {
        for a in made {
            let unanalysed = self
                .project
                .comp(a.target.0)
                .and_then(|c| c.layer(a.target.1))
                .and_then(|l| l.props.find_group(a.target.2))
                .is_some_and(|g| str_of(g, ANALYSIS).is_empty());
            if !unanalysed {
                continue;
            }
            let values = [(ANALYSIS, a.analysis.clone()), (ANALYSIS_KEY, a.key.clone())];
            let r = land(self, a.target, &a.key, Some(&a.input), &values, |g| {
                for (m, v) in &values {
                    set_str(g, m, v);
                }
                Ok(())
            });
            if r.is_ok() {
                self.warp_pending.retain(|t| *t != a.target);
            }
        }
    }
}
