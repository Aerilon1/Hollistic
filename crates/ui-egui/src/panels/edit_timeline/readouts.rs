//! The toolbar's and drag's text readouts (split out of `panels/edit_timeline.rs`; a pure move).

use super::*;

/// A length of `frames` frames as the project's Time Display Style shows it
/// (timecode, or the frame count in the Frames style).
pub(super) fn duration_text(session: &effectcraft_engine::Session, comp: &Comp, frames: i64) -> String {
    match session.project.settings.time_display {
        effectcraft_engine::project::TimeDisplayStyle::Frames => frames.to_string(),
        _ => effectcraft_engine::time::format_timecode_ae(frames, comp.frame_rate, false),
    }
}

/// "In 0:00:01:12 · Out 0:00:05:00 · Dur 0:00:03:18" for the span from `a` to `b`.
fn span_text(session: &effectcraft_engine::Session, comp: &Comp, a: Tick, b: Tick) -> String {
    let fr = comp.frame_rate;
    let dur = duration_text(session, comp, fr.frame_at(b) - fr.frame_at(a));
    crate::i18n::tr_args("In {} · Out {} · Dur {}", &[&super::timecode(session, comp, a), &super::timecode(session, comp, b), &dur])
}

/// The span of the selected clips, first in point to last out point (None: no clip
/// of the sequence is selected).
pub(super) fn selection_text(session: &effectcraft_engine::Session, comp: &Comp, sel: &[LayerId]) -> Option<String> {
    let (a, b) = comp
        .layers
        .iter()
        .filter(|l| sel.contains(&l.id))
        .fold(None, |acc: Option<(Tick, Tick)>, l| Some(acc.map_or((l.in_point, l.out_point), |(a, b)| (a.min(l.in_point), b.max(l.out_point)))))?;
    Some(span_text(session, comp, a, b))
}

/// The selection's span in `r` (the corner over the track headers); the automation
/// id `edit.selection` carries the text, empty when nothing is selected.
pub(super) fn selection_readout(app: &mut EffectcraftApp, p: &egui::Painter, t: &Tokens, comp: &Comp, r: Rect) {
    let text = selection_text(&app.session, comp, &app.session.state.selected_layers).unwrap_or_default();
    app.auto.add("edit.selection", r, &text);
    if text.is_empty() {
        return;
    }
    let mut galley = p.layout_no_wrap(text.clone(), Tokens::ui(9.5), t.tl_ruler_text);
    // Too long for one line: the duration goes under the In and Out points, whole.
    if galley.size().x > r.width() {
        let two = text.rsplit_once(" · ").map_or_else(|| text.clone(), |(a, b)| format!("{a}\n{b}"));
        galley = p.layout(two, Tokens::ui(9.5), t.tl_ruler_text, r.width());
    }
    let y = r.center().y - galley.size().y / 2.0;
    p.with_clip_rect(r).galley(pos2(r.min.x, y), galley, t.tl_ruler_text);
}

/// What the pointer readout says while gesture `d` runs, from the clips as the last
/// step left them: the first dragged clip's new In / Out / Duration and how far the gesture has
/// gone in frames, the slip or slide offset, the fade's length. None for a scrub, a selection box and
/// a volume drag (which has its own tooltip).
pub(super) fn drag_readout(session: &effectcraft_engine::Session, comp: &Comp, d: &Drag) -> Option<String> {
    use crate::i18n::tr_args;
    let fd = comp.frame_duration().seconds().max(1e-9);
    let frames = |secs: f64| (secs / fd).round() as i64;
    let signed = |secs: f64| format!("{:+}", frames(secs));
    let clip = |layers: &[u64], applied: f64| -> Option<String> {
        let l = layers.iter().find_map(|id| comp.layer(LayerId(*id)))?;
        let fr = comp.frame_rate;
        let dur = duration_text(session, comp, fr.frame_at(l.out_point) - fr.frame_at(l.in_point));
        let (a, b) = (super::timecode(session, comp, l.in_point), super::timecode(session, comp, l.out_point));
        Some(tr_args("In {} · Out {} · Dur {} ({} f)", &[&a, &b, &dur, &signed(applied)]))
    };
    match d {
        Drag::Move { layers, applied, .. } => clip(layers, *applied),
        Drag::Trim { layers, applied, .. } => clip(layers, *applied),
        Drag::Slip { applied, .. } => Some(tr_args("Slip {} f", &[&signed(*applied)])),
        Drag::Slide { applied, .. } => Some(tr_args("Slide {} f", &[&signed(*applied)])),
        Drag::Fade { out, len0, last, .. } => {
            let len = last.unwrap_or(*len0);
            let (f, s) = (frames(len), format!("{len:.2}"));
            Some(if *out { tr_args("Fade Out {} f ({} s)", &[&f, &s]) } else { tr_args("Fade In {} f ({} s)", &[&f, &s]) })
        }
        // The overlap now (read from the clips) and how far it moved.
        Drag::Transition { layer, len0, clamped, .. } => {
            let l = comp.layer(LayerId(*layer))?;
            let (_, ov) = transition_any(comp, l)?;
            let fr = comp.frame_rate;
            let now = fr.frame_at(l.in_point + ov) - fr.frame_at(l.in_point);
            let delta = format!("{:+}", now - frames(*len0));
            Some(if *clamped { tr_args("Transition {} f ({} f, the longest)", &[&now, &delta]) } else { tr_args("Transition {} f ({} f)", &[&now, &delta]) })
        }
        Drag::Gain { .. } | Drag::Scrub | Drag::Marquee { .. } => None,
    }
}

/// The readout next to the pointer, above everything (a tooltip would wait for the
/// pointer to rest); the automation id `edit.dragReadout` carries the text.
pub(super) fn paint_readout(ctx: &egui::Context, auto: &mut crate::automation::Registry, t: &Tokens, pos: Pos2, text: &str) {
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::unique("edit-drag-readout")));
    let galley = painter.layout_no_wrap(text.to_string(), Tokens::ui(11.5), t.text);
    let size = galley.size() + vec2(14.0, 8.0);
    let screen = ctx.content_rect();
    let mut min = pos + vec2(14.0, 18.0);
    if min.x + size.x > screen.max.x - 4.0 {
        min.x = pos.x - 14.0 - size.x;
    }
    if min.y + size.y > screen.max.y - 4.0 {
        min.y = pos.y - 18.0 - size.y;
    }
    let r = Rect::from_min_size(pos2(min.x.max(screen.min.x), min.y.max(screen.min.y)), size);
    painter.rect_filled(r, 4.0, t.panel_bg);
    painter.rect_stroke(r, 4.0, Stroke::new(1.0, t.separator), StrokeKind::Inside);
    painter.galley(r.min + vec2(7.0, 4.0), galley, t.text);
    auto.add("edit.dragReadout", r, text);
}

/// The bar is switched off: a muted sound, a hidden picture (the effective switch,
/// which holds a track's override too; an effect bar is never off).
pub(super) fn bar_off(l: &Layer, kind: BarKind) -> bool {
    match kind {
        BarKind::Audio => !l.switches.audio,
        _ => !l.switches.video && !edit_sequence::is_fx(l),
    }
}

/// The automation label of a bar: the clip's name, and what it is when it is locked,
/// muted or hidden (`Interview [locked, hidden]`).
pub(super) fn bar_label(l: &Layer, kind: BarKind) -> String {
    let mut state = vec![];
    if l.switches.locked {
        state.push("locked");
    }
    if bar_off(l, kind) {
        state.push(if kind == BarKind::Audio { "muted" } else { "hidden" });
    }
    if state.is_empty() { l.name.clone() } else { format!("{} [{}]", l.name, state.join(", ")) }
}

/// The width the ⚠ and the parent / matte / 3D badges take at the right end of a
/// bar `width` wide (what `draw_layer_badges` and the ⚠ draw), so the duration label stays left of them.
pub(super) fn badges_width(l: &Layer, kind: BarKind, width: f32, warned: bool) -> f32 {
    let n = if kind == BarKind::Audio { 0 } else { usize::from(l.parent.is_some()) + usize::from(l.track_matte.is_some()) + usize::from(l.switches.three_d) };
    let layers = if n > 0 && width >= 36.0 + 15.0 * n as f32 { 15.0 * n as f32 } else { 0.0 };
    layers + if warned && width >= 36.0 { 15.0 } else { 0.0 }
}
