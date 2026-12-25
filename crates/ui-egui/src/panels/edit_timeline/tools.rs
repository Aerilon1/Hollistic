//! The Razor tool and zoom to selection (split out of `panels/edit_timeline.rs`; a pure move).

use super::*;

// ---------------------------------------------------------------- tools ()

fn tool_id() -> egui::Id {
    egui::Id::unique("edit-timeline-tool")
}

/// The Edit timeline's tools: Select (the default), Razor, and Rolling Edit (an edge
/// drag rolls the cut: both sides move, whatever Ripple says; a plain edge drag only trims).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Tool {
    #[default]
    Select,
    Razor,
    Roll,
    /// Track Select Forward: a clip and every clip after it.
    TrackForward,
}

/// What Track Select Forward picks at clip `layer`: it and every clip that
/// starts with or after it, on every track, or only on the clip's own tracks (`own_tracks`, Shift).
/// Locked clips are left out.
pub(super) fn clips_from(comp: &Comp, lay: &Layout, layer: LayerId, own_tracks: bool) -> Vec<LayerId> {
    let Some(from) = comp.layer(layer).map(|l| l.in_point) else { return vec![] };
    let mine: Vec<(BarKind, u16)> = lay.bars.iter().filter(|b| b.layer == layer).map(|b| (b.kind, b.lane)).collect();
    let mut out: Vec<LayerId> = vec![];
    for b in lay.bars.iter().filter(|b| !own_tracks || mine.contains(&(b.kind, b.lane))) {
        if !out.contains(&b.layer) && comp.layer(b.layer).is_some_and(|l| l.in_point >= from && !l.switches.locked) {
            out.push(b.layer);
        }
    }
    out
}

/// The tool that is on.
pub(crate) fn current_tool(ctx: &egui::Context) -> Tool {
    ctx.data(|d| d.get_temp::<Tool>(tool_id())).unwrap_or_default()
}

/// `timeline.editTool`: switch the tool.
pub(crate) fn set_tool(ctx: &egui::Context, razor: bool) {
    set_tool_to(ctx, if razor { Tool::Razor } else { Tool::Select });
}

/// `timeline.editTool`: switch to `tool`.
pub(crate) fn set_tool_to(ctx: &egui::Context, tool: Tool) {
    ctx.data_mut(|d| d.insert_temp(tool_id(), tool));
}

/// `timeline.zoomToSelection`: the time axis shows the selected clips (a little margin
/// each side), or the whole sequence when none is selected. The Layer view's Timeline shares the
/// area and zoom state, so it works there too.
pub fn zoom_to_selection(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let Some((_, w)) = ctx.data(|d| d.get_temp::<(f32, f32)>(egui::Id::unique("timeline-graph-area"))) else { return };
    let Some(comp) = app.session.active_comp_arc() else { return };
    let fit = crate::panels::timeline_core::fit_pps(w, &comp);
    let sel = &app.session.state.selected_layers;
    let span = comp.layers.iter().filter(|l| sel.contains(&l.id)).fold(None, |acc: Option<(f64, f64)>, l| {
        let (a, b) = (l.in_point.seconds(), l.out_point.seconds());
        Some(acc.map_or((a, b), |(x, y)| (x.min(a), y.max(b))))
    });
    match span {
        Some((a, b)) if b > a => {
            let (pps, start) = zoom_target(a, b, w);
            crate::panels::timeline_core::set_zoom(&mut app.ui.timeline, &comp, pps, fit, start, 0.0);
        }
        _ => crate::panels::timeline_core::set_zoom(&mut app.ui.timeline, &comp, fit, fit, 0.0, 0.0),
    }
}

/// The zoom (points per second) and the view start that show `a`..`b` seconds with 2 %
/// of margin each side in lanes `width` points wide (the lanes' graph area: 4 points go to the
/// left margin and the scroll bar).
pub(super) fn zoom_target(a: f64, b: f64, width: f32) -> (f64, f64) {
    let span = (b - a).max(1e-6);
    ((width as f64 - 4.0).max(1.0) / (span * 1.04), a - span * 0.02)
}

/// The Razor tool switches back to Select outside an Edit view.
pub(super) fn reset_tool_outside_edit(app: &EffectcraftApp, ctx: &egui::Context) {
    if !edit_view(app) && current_tool(ctx) != Tool::Select {
        set_tool(ctx, false);
    }
}
