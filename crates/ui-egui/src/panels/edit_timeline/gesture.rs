//! An Edit-view gesture survives what isn't an edit and ends cleanly when its
//! sequence goes away: a background revision bump (a render-queue item, a finished offload job,
//! a footage relink) ended a drag that hadn't applied a step yet, and a comp switch mid-drag left
//! the old sequence's gesture without its drop step, its merge key still set.

use super::*;

/// What the undo history looks like: the steps either way and the newest one. Revisions also move
/// for changes no undo step records; a gesture that applied nothing yet tells an edit made
/// elsewhere (Ctrl+Z, Delete, an agent) from those by this.
pub(super) fn history_mark(app: &EffectcraftApp) -> (usize, usize, usize) {
    let h = &app.session.history;
    (h.undo.len(), h.redo.len(), h.undo.last().map_or(0, |(_, p)| std::sync::Arc::as_ptr(p) as usize))
}

/// The drop step of a gesture: a move resolves its overlaps, a slide, trim, stretch or roll
/// settles (a transition whose overlap it took away is cleared); the rest need none. `comp`: the
/// sequence it runs in when that isn't the active one.
pub(super) fn drop_step(app: &mut EffectcraftApp, d: &Drag, comp: Option<u64>) {
    let run = |app: &mut EffectcraftApp, cmd: &str, mut params: Value| {
        if let (Some(c), Some(o)) = (comp, params.as_object_mut()) {
            o.insert("comp".into(), json!(c));
        }
        if let Err(e) = app.session.execute(cmd, params) {
            app.ui.status = e.to_string();
        }
    };
    match d {
        Drag::Move { layers, unlinked, key, .. } => run(app, "clip.move", json!({"layers": layers, "resolve": true, "unlinked": unlinked, "merge": key})),
        // A slide settles at the drop as a trim does.
        Drag::Slide { layers, key, applied, .. } if applied.abs() > 1e-9 => {
            run(app, "clip.slide", json!({"layers": layers, "delta": 0, "resolve": true, "merge": key}));
        }
        // A trim, stretch or roll settles at the drop too: a transition whose overlap
        // it took away is cleared (fades, volume and slips don't change where clips are).
        Drag::Trim { mode, out, layers, unlinked, key, .. } => {
            let edge_s = if *out { "out" } else { "in" };
            let (cmd, params) = match mode {
                EdgeMode::Trim => ("clip.trim", json!({"layers": layers, "edge": edge_s, "delta": 0, "unlinked": unlinked, "resolve": true, "merge": key})),
                EdgeMode::Stretch => ("clip.stretch", json!({"layers": layers, "edge": edge_s, "delta": 0, "resolve": true, "merge": key})),
                EdgeMode::Roll => ("clip.roll", json!({"layers": layers, "delta": 0, "resolve": true, "merge": key})),
            };
            run(app, cmd, params);
        }
        _ => {}
    }
}

/// The one-frame step a Move drag takes at the drop when it never applied one: a drag
/// that ended under half a frame from where it began moved nothing, silently (every step rounds to
/// the frame grid). `net_secs` is the pointer's net travel in seconds; the step is one frame toward
/// it, or `None` when the drag did move something, changed lanes, or the pointer ended under
/// `min_px` (egui's click distance) from where it began: a press held past egui's click time
/// starts a drag too, and its hand tremor is no move.
pub(super) fn sub_frame_step(applied: f64, lanes: i64, net_secs: f64, pps: f64, frame: f64, min_px: f64) -> Option<f64> {
    let moved_px = net_secs.abs() * pps;
    (applied.abs() <= 1e-9 && lanes == 0 && moved_px >= min_px.max(1.0) && frame > 0.0).then(|| frame.copysign(net_secs))
}

/// Runs [`sub_frame_step`] for a finished Move drag, as the drag's own merged step.
/// Not when snapping held the clips where they were (`cands`: the snapping
/// candidates, empty with snapping off; `tol`: its reach in seconds): a clip butted against
/// another or the playhead stays put, as it did while dragging.
#[allow(clippy::too_many_arguments)]
pub(super) fn nudge_unmoved_drag(app: &mut EffectcraftApp, comp: &Comp, d: &Drag, pointer_x: f32, pps: f64, frame: f64, cands: &[f64], tol: f64, min_px: f64) {
    let Drag::Move { anchor, applied, lanes, layers, unlinked, key, .. } = d else { return };
    let net = f64::from(pointer_x - anchor.x) / pps.max(1e-9);
    let Some(step) = sub_frame_step(*applied, *lanes, net, pps, frame, min_px) else { return };
    let held = comp
        .layers
        .iter()
        .filter(|l| layers.contains(&l.id.0))
        .flat_map(|l| [l.in_point.seconds(), l.out_point.seconds()])
        .any(|e| super::super::timeline_core::snap_time(cands, e + net, tol) != e + net);
    if held {
        return;
    }
    if let Err(e) = app.session.execute("clip.move", json!({"layers": layers, "delta": step, "unlinked": unlinked, "merge": key})) {
        app.ui.status = e.to_string();
    }
}

fn gesture_id() -> egui::Id {
    egui::Id::unique("edit-timeline-gesture-comp")
}

/// After the panel drew sequence `cid`: remember it while it has an editing gesture running.
pub(super) fn note_gesture(ctx: &egui::Context, cid: u64, st: &PanelState) {
    if st.drag.as_ref().and_then(edit_key).is_some() {
        ctx.data_mut(|d| d.insert_temp(gesture_id(), cid));
    } else if ctx.data(|d| d.get_temp::<u64>(gesture_id())) == Some(cid) {
        ctx.data_mut(|d| d.remove::<u64>(gesture_id()));
    }
}

/// Every frame: a gesture whose sequence is no longer the active one (an agent's `comp.open`
/// mid-drag) ends there and then: its drop step runs in its own sequence when it applied a step
/// (its merge key is still the last one), and the merge key is cleared, so the next edit is a
/// step of its own.
pub(super) fn end_left_gesture(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let Some(old) = ctx.data(|d| d.get_temp::<u64>(gesture_id())) else { return };
    if app.session.active_comp_id().map(|c| c.0) == Some(old) {
        return;
    }
    ctx.data_mut(|d| d.remove::<u64>(gesture_id()));
    let Some(mut st) = ctx.data(|d| d.get_temp::<PanelState>(state_id(old))) else { return };
    let Some(drag) = st.drag.take() else { return };
    ctx.data_mut(|d| d.insert_temp(state_id(old), st));
    let Some(key) = edit_key(&drag).map(str::to_string) else { return };
    if app.session.history.merge_key.as_deref() != Some(key.as_str()) {
        return;
    }
    drop_step(app, &drag, Some(old));
    app.session.history.merge_key = None;
}

#[cfg(test)]
mod sub_frame_tests {
    use super::sub_frame_step;

    #[test]
    fn a_drag_that_moved_nothing_steps_one_frame_toward_the_pointer() {
        let f = 1.0 / 30.0;
        assert_eq!(sub_frame_step(0.0, 0, 0.01, 600.0, f, 6.0), Some(f));
        assert_eq!(sub_frame_step(0.0, 0, -0.01, 600.0, f, 6.0), Some(-f));
        // Something moved already, a lane changed, or the pointer came back: nothing to add.
        assert_eq!(sub_frame_step(f, 0, 0.01, 600.0, f, 6.0), None);
        assert_eq!(sub_frame_step(0.0, 1, 0.01, 600.0, f, 6.0), None);
        assert_eq!(sub_frame_step(0.0, 0, 0.0001, 600.0, f, 6.0), None);
        // 3 px of tremor in a press held long enough to start a drag is no move.
        assert_eq!(sub_frame_step(0.0, 0, 0.005, 600.0, f, 6.0), None);
    }
}
