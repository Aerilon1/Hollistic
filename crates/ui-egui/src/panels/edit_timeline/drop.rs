//! Dropping and importing files onto the tracks (split out of `panels/edit_timeline.rs`; a pure move).

use super::*;

/// `ids` plus the clips linked to them (detached audio, groups).
pub(crate) fn linked(comp: &Comp, ids: &[u64]) -> Vec<u64> {
    let links: Vec<u64> = comp.layers.iter().filter(|l| ids.contains(&l.id.0)).filter_map(|l| l.clip.as_ref().and_then(|c| c.link)).collect();
    let mut out = ids.to_vec();
    for l in &comp.layers {
        if l.clip.as_ref().and_then(|c| c.link).is_some_and(|k| links.contains(&k)) && !out.contains(&l.id.0) {
            out.push(l.id.0);
        }
    }
    out
}

/// What dropping the Project item `dragged` on lane `lane` at `time` does: a dragged
/// item that is part of the selection takes the whole selection with it, end to end in selection
/// order, in one undo step (as the Layer timeline's drop and the viewer's do). No command when
/// nothing can be added (the sequence itself).
pub(crate) fn drop_items_action(
    app: &EffectcraftApp,
    comp: &Comp,
    dragged: u64,
    kind: BarKind,
    lane: u16,
    time: f64,
    mode: &str,
) -> Option<(&'static str, Value)> {
    // A dragged folder brings its clips (it was refused: "folders can't be clips").
    let picked = folder_clips(app, dragged).unwrap_or_else(|| crate::panels::project_drop_items(app, dragged, app.session.state.active_comp));
    let mut items = crate::panels::droppable_into_active(&app.session, picked);
    // A 3D model in the selection can't be a clip: it stays out instead of
    // failing the whole batch (one dragged alone still gets `clip.add`'s message).
    if items.len() > 1 {
        use effectcraft_engine::project::{FootageKind, ItemId, ItemKind};
        let model = |i: &u64| matches!(app.session.project.item(ItemId(*i)).map(|x| &x.kind), Some(ItemKind::Footage(f)) if f.kind == FootageKind::Model);
        items.retain(|i| !model(i));
    }
    let mut t = time;
    let mut steps = Vec::with_capacity(items.len());
    for item in items {
        steps.push(add_params(item, kind, lane, t, mode));
        t += crate::panels::edit_viewer::item_span(app, comp, item).seconds();
    }
    if steps.len() > 1 {
        let steps: Vec<Value> = steps.into_iter().map(|p| json!({"command": "clip.add", "params": p})).collect();
        return Some(("engine.batch", json!({"label": "Add Clips", "steps": steps})));
    }
    steps.pop().map(|p| ("clip.add", p))
}

/// When the drag holds a Project folder (dragged alone, or part of the
/// dragged selection): the items it would add, each folder replaced by the clips in it (and in its
/// folders) in the Project panel's order. `None`: no folder, the usual drop.
/// The walk is `sequence-edit`'s (the engine's `clip.addItems` / `sequence.fromFootage` share it).
pub(crate) fn folder_clips(app: &EffectcraftApp, dragged: u64) -> Option<Vec<u64>> {
    let selected = &app.session.state.project_selection;
    let roots: Vec<u64> = if selected.iter().any(|i| i.0 == dragged) { selected.iter().map(|i| i.0).collect() } else { vec![dragged] };
    project_folder_clips(app, &roots, app.session.state.active_comp)
}

/// `roots` with every folder replaced by its clips in the Project panel's sort order; `None` without a folder.
pub(crate) fn project_folder_clips(app: &EffectcraftApp, roots: &[u64], target: Option<effectcraft_engine::project::ItemId>) -> Option<Vec<u64>> {
    use effectcraft_engine::project::ItemId;
    let ids: Vec<ItemId> = roots.iter().map(|i| ItemId(*i)).collect();
    let sort = |kids: &mut [&effectcraft_engine::project::Item]| crate::panels::project::sort_items(kids, &app.ui.project_sort, app.ui.project_sort_desc);
    let out = effectcraft_engine::commands::edit_tracks::expand_folders(&app.session.project, &ids, target, &sort);
    ids.iter().any(|i| app.session.project.item(*i).is_some_and(|x| x.is_folder())).then(|| out.into_iter().map(|i| i.0).collect())
}

/// Insert or overwrite for a drop: the ripple mode decides (insert when it's on), Alt flips it.
pub(crate) fn drop_mode(edit: &edit_sequence::EditLayout, mods: egui::Modifiers) -> &'static str {
    let insert = (edit.ripple != RippleMode::Off) != mods.alt;
    if insert { "insert" } else { "overwrite" }
}

pub(crate) fn add_params(item: u64, kind: BarKind, lane: u16, time: f64, mode: &str) -> Value {
    let mut p = json!({"item": item, "lane": lane, "time": time, "mode": mode});
    if kind == BarKind::Audio {
        p["audioLane"] = json!(lane);
    }
    p
}

/// The track and time a drop at `pos` lands on: (section, lane, comp seconds snapped to frames).
/// A pointer between the sections, above the first row or below the last one clamps
/// to the nearest track instead of dropping nothing; well below the last track (more than half
/// its height) it is the track after it, which the sync creates.
pub(super) fn drop_target_in(rows: &[Row], tm: &TMap, pos: Pos2, fr: effectcraft_engine::time::FrameRate) -> Option<(BarKind, u16, f64)> {
    let (kind, lane) = drop_lane_at(rows, pos.y)?;
    let t = snap_drop_to_start(tm, pos.x, tm.t(pos.x));
    Some((kind, lane, fr.snap_nearest(Tick::from_seconds_f64(t.max(0.0))).seconds()))
}

/// A drop this many pixels or fewer from the start lands on it…
const DROP_SNAP_PX: f32 = 6.0;
/// …when that is also this close in time: zoomed far out, 6 px spans seconds and the pointer's time stands.
const DROP_SNAP_MAX_S: f64 = 0.5;

/// The time `t` a drop at `x` asked for, or 0 near the start (a still
/// dropped 2 px right of it landed on frame 1, leaving a black first frame).
pub(crate) fn snap_drop_to_start(tm: &TMap, x: f32, t: f64) -> f64 {
    if (x - tm.x(0.0)).abs() <= DROP_SNAP_PX && t.abs() <= DROP_SNAP_MAX_S { 0.0 } else { t }
}

/// The (section, lane) a drop at height `y` lands on; see [`drop_target_in`].
pub(super) fn drop_lane_at(rows: &[Row], y: f32) -> Option<(BarKind, u16)> {
    let of_row = |row: &Row| {
        let kind = if row.kind == BarKind::Fx { BarKind::Video } else { row.kind };
        let lane = if row.kind == BarKind::Fx { rows.iter().filter(|r| r.kind == BarKind::Video).map(|r| r.lane).max().unwrap_or(0) } else { row.lane };
        (kind, lane)
    };
    if let Some(row) = row_at(rows, y) {
        return Some(of_row(row));
    }
    let (first, last) = (rows.first()?, rows.last()?);
    if y < first.y0 {
        return Some(of_row(first));
    }
    if y >= last.y0 + last.h {
        let beyond = y - (last.y0 + last.h);
        return Some(match last.kind {
            BarKind::Audio if beyond > last.h * 0.5 => (BarKind::Audio, last.lane.saturating_add(1)),
            // No audio tracks: below the picture tracks is where the first audio track goes.
            BarKind::Video if beyond > last.h * 0.5 => (BarKind::Audio, 0),
            _ => of_row(last),
        });
    }
    // The divider: the nearer side.
    let above = rows.iter().rev().find(|r| r.y0 + r.h <= y)?;
    let below = rows.iter().find(|r| r.y0 > y)?;
    Some(of_row(if y - (above.y0 + above.h) <= below.y0 - y { above } else { below }))
}

/// Files dropped on the timeline, being imported in the background: the clips are
/// added when the import's job has finished ([`resolve_pending_adds`]).
#[derive(Clone, Debug)]
struct PendingAdd {
    /// The import job (`task:N`).
    job: String,
    comp: u64,
    kind: BarKind,
    lane: u16,
    time: f64,
    mode: &'static str,
    /// The status shown meanwhile ("Importing …"), cleared when the job ends so the import's own
    /// "Imported N items" or failure toast shows (the status hides toasts while it is up).
    status: String,
}

fn pending_adds_id() -> egui::Id {
    egui::Id::unique("edit-timeline-pending-adds")
}

/// Import `paths` and add them end to end from `time` on the target track. The import runs in the
/// background (a 4K movie used to freeze the window); the clips follow when it is done.
pub(crate) fn import_and_add(app: &mut EffectcraftApp, ctx: &egui::Context, paths: &[String], kind: BarKind, lane: u16, time: f64, mode: &'static str) {
    let Some(cid) = app.session.active_comp_id() else { return };
    let r = match crate::menus::invoke(app, ctx, "file.import", json!({"paths": paths, "background": true})) {
        Ok(v) => v,
        Err(e) => {
            app.ui.status = e;
            return;
        }
    };
    match r["job"].as_str() {
        Some(job) => {
            let name = paths.first().map(|p| p.rsplit(['/', '\\']).next().unwrap_or(p).to_string()).unwrap_or_default();
            let status = if paths.len() > 1 {
                crate::i18n::tr_args("Importing {} files…", &[&paths.len()])
            } else {
                crate::i18n::tr_args("Importing {}…", &[&name])
            };
            app.ui.status = status.clone();
            let add = PendingAdd { job: job.to_string(), comp: cid.0, kind, lane, time, mode, status };
            ctx.data_mut(|d| d.get_temp_mut_or_default::<Vec<PendingAdd>>(pending_adds_id()).push(add));
            ctx.request_repaint();
        }
        // Nothing to read in the background (a project file, comps): already in.
        None => add_imported(app, cid.0, &r, kind, lane, time, mode),
    }
}

/// Add the items of an import result `r` as clips of sequence `comp`, end to end from `time`.
/// Several files are one `engine.batch` "Add Clips" undo step, timed by
/// each item's span as [`drop_items_action`] does (they were one undo step per file, and an
/// error left the clips before it in place).
fn add_imported(app: &mut EffectcraftApp, comp: u64, r: &Value, kind: BarKind, lane: u16, time: f64, mode: &str) {
    let Some(target) = app.session.project.comp(effectcraft_engine::project::ItemId(comp)) else { return };
    let mut items: Vec<u64> = r["items"].as_array().into_iter().flatten().filter_map(Value::as_u64).collect();
    // A folder, data file or 3D model among several stays out (as in
    // `drop_items_action`) instead of failing the whole batch; the rest still become clips.
    if items.len() > 1 {
        use effectcraft_engine::project::{FootageKind, ItemId, ItemKind};
        let clip = |i: &u64| match app.session.project.item(ItemId(*i)).map(|x| &x.kind) {
            Some(ItemKind::Folder) => false,
            Some(ItemKind::Footage(f)) => !matches!(f.kind, FootageKind::Data | FootageKind::Model),
            _ => true,
        };
        let kept: Vec<u64> = items.iter().copied().filter(clip).collect();
        if !kept.is_empty() {
            items = kept;
        }
    }
    let mut at = time;
    let mut steps = Vec::new();
    for it in items {
        let mut p = add_params(it, kind, lane, at, mode);
        p["comp"] = json!(comp);
        steps.push(p);
        at += crate::panels::edit_viewer::item_span(app, target, it).seconds();
    }
    let run = if steps.len() > 1 {
        let steps: Vec<Value> = steps.into_iter().map(|p| json!({"command": "clip.add", "params": p})).collect();
        app.session.execute("engine.batch", json!({"label": "Add Clips", "steps": steps}))
    } else if let Some(p) = steps.pop() {
        app.session.execute("clip.add", p)
    } else {
        return;
    };
    if let Err(e) = run {
        app.ui.status = e.to_string();
    }
}

/// Every frame: add the clips of the imports that have finished (the status says what
/// is still being read); a failed or cancelled import adds nothing.
pub(super) fn resolve_pending_adds(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let Some(pending) = ctx.data(|d| d.get_temp::<Vec<PendingAdd>>(pending_adds_id())).filter(|v| !v.is_empty()) else { return };
    let mut keep = vec![];
    for add in pending {
        let rec = app.session.job_log.iter().rev().find(|r| r.id == add.job).cloned();
        if rec.is_none() && app.session.tasks.iter().any(|t| format!("task:{}", t.id) == add.job) {
            keep.push(add);
            continue;
        }
        // Ended (or dropped with its project): the status goes so the job's own toast shows.
        if app.ui.status == add.status {
            app.ui.status.clear();
        }
        if let Some(rec) = rec
            && rec.status == "done"
        {
            add_imported(app, add.comp, &rec.result, add.kind, add.lane, add.time, add.mode);
        }
    }
    if !keep.is_empty() {
        ctx.request_repaint_after(std::time::Duration::from_millis(100));
    }
    ctx.data_mut(|d| d.insert_temp(pending_adds_id(), keep));
}

/// Files dropped from the OS onto the Edit timeline become clips where they land. False when the
/// pointer isn't over it (the caller imports them as usual).
pub fn drop_files(app: &mut EffectcraftApp, ctx: &egui::Context, paths: &[String]) -> bool {
    if !edit_view(app) {
        return false;
    }
    if ctx.data(|d| d.get_temp::<Geometry>(geometry_id())).is_none() {
        return false;
    }
    match ctx.input(|i| i.pointer.hover_pos()) {
        Some(pos) => place_files(app, ctx, paths, pos),
        // An OLE drag from Explorer leaves no pointer position at the drop: the
        // files wait for the first one after it ([`resolve_pending_drop`]). Files a
        // floating Timeline window hands over go the usual way (added to the comp), as before.
        None if !ctx.data(|d| d.get_temp::<bool>(handed_over_id())).unwrap_or(false) => {
            let since = ctx.input(|i| i.time);
            // (a second drop while one waits joins it)
            let mut pending = ctx.data(|d| d.get_temp::<PendingDrop>(pending_drop_id())).unwrap_or(PendingDrop { paths: vec![], since });
            pending.paths.extend(paths.iter().cloned());
            ctx.data_mut(|d| d.insert_temp(pending_drop_id(), pending));
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
            true
        }
        None => false,
    }
}

/// Add `paths` as clips at `pos` when it is over the timeline's tracks (false: it isn't).
fn place_files(app: &mut EffectcraftApp, ctx: &egui::Context, paths: &[String], pos: egui::Pos2) -> bool {
    let Some(g) = ctx.data(|d| d.get_temp::<Geometry>(geometry_id())) else { return false };
    if !g.lanes.contains(pos) {
        return false;
    }
    let Some(fr) = app.session.active_comp().map(|c| c.frame_rate) else { return false };
    let tm = TMap { x0: g.tm.0, start: g.tm.1, pps: g.tm.2 };
    let Some((kind, lane, tt)) = drop_target_in(&g.rows, &tm, pos, fr) else { return false };
    let mode = app.session.active_comp().and_then(|c| c.edit.clone()).map(|e| drop_mode(&e, ctx.input(|i| i.modifiers))).unwrap_or("overwrite");
    import_and_add(app, ctx, paths, kind, lane, tt, mode);
    true
}

/// Files dropped while the pointer position was unknown.
#[derive(Clone, Debug)]
struct PendingDrop {
    paths: Vec<String>,
    /// `ctx.input().time` of the drop.
    since: f64,
}

/// How long a drop waits for a pointer position before it is only imported (seconds).
const DROP_WAIT: f64 = 0.3;

fn pending_drop_id() -> egui::Id {
    egui::Id::unique("edit-timeline-pending-drop")
}

/// Whether this frame's dropped files were handed over by a floating
/// Timeline window (read before the drop handler takes the flag).
fn handed_over_id() -> egui::Id {
    egui::Id::unique("edit-timeline-drop-handed-over")
}

/// Every frame: place a waiting drop at the first known pointer position after it
/// (over the tracks: clips there; elsewhere: imported only), or import it alone after
/// [`DROP_WAIT`] without one.
pub(super) fn resolve_pending_drop(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let handed = app.forwarded.dropped_on_timeline;
    ctx.data_mut(|d| d.insert_temp(handed_over_id(), handed));
    let Some(p) = ctx.data(|d| d.get_temp::<PendingDrop>(pending_drop_id())) else { return };
    let pos = ctx.input(|i| i.pointer.hover_pos());
    let now = ctx.input(|i| i.time);
    if pos.is_none() && now - p.since < DROP_WAIT {
        ctx.request_repaint_after(std::time::Duration::from_millis(50));
        return;
    }
    ctx.data_mut(|d| d.remove::<PendingDrop>(pending_drop_id()));
    if pos.is_some_and(|pos| place_files(app, ctx, &p.paths, pos)) {
        return;
    }
    let mut params = json!({"paths": p.paths, "drag": true, "addToComp": false, "background": true});
    if !p.paths.iter().any(|f| f.rsplit('.').next().is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "psd" | "psb"))) {
        params["importAs"] = json!(app.session.prefs.drag_import_as());
    }
    if let Err(e) = crate::menus::invoke(app, ctx, "file.import", params) {
        app.ui.status = crate::i18n::tr_args("Cannot import dropped files: {}", &[&e]);
    }
}
