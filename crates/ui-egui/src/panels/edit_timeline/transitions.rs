//! Crossfade spans and their tooltips (split out of `panels/edit_timeline.rs`; a pure move).

use super::*;

// ---------------------------------------------------------------- transitions ()

/// The clip `l` crossfades from through the transition on its in edge, on its picture
/// (`audio` false) or sound track, with the length of the overlap.
pub(super) fn transition_span<'a>(comp: &'a Comp, l: &Layer, audio: bool) -> Option<(&'a Layer, Tick)> {
    l.clip.as_ref()?.transition_in?;
    let i = comp.layers.iter().position(|o| o.id == l.id)?;
    let prev = comp.layers.get(edit_sequence::partner(comp, i, audio)?)?;
    let end = prev.out_point.min(l.out_point);
    (end > l.in_point).then(|| (prev, end - l.in_point))
}

/// [`transition_span`] on the picture, else on the sound.
pub(super) fn transition_any<'a>(comp: &'a Comp, l: &Layer) -> Option<(&'a Layer, Tick)> {
    transition_span(comp, l, false).or_else(|| transition_span(comp, l, true))
}

/// The longest overlap (seconds) `clip.transition` makes between `prev` and `l`: half of
/// the shorter clip, in whole frames, one frame at least.
pub(super) fn transition_max(comp: &Comp, prev: &Layer, l: &Layer) -> f64 {
    let fd = comp.frame_duration().seconds().max(1e-9);
    let half = (prev.out_point - prev.in_point).min(l.out_point - l.in_point).seconds() / 2.0;
    ((half / fd + 1e-6).floor() * fd).max(fd)
}

/// "Dissolve" or "Dip" (translated). "Wipe ←", "Push →" (the way the
/// incoming picture moves).
pub(super) fn transition_name(tr: edit_sequence::Transition) -> String {
    match tr.kind {
        TransitionKind::DipToColour => crate::i18n::tr("Dip").to_string(),
        TransitionKind::Dissolve => crate::i18n::tr("Dissolve").to_string(),
        // Hollistic: the other kinds by their label, with the arrow when they have a direction.
        k if k.directed() => format!("{} {}", tr.kind.label(), tr.direction.arrow()),
        k => k.label().to_string(),
    }
}

/// Hollistic: the kinds the Transition submenus list under More (the first four stay on top).
const MORE_FROM: usize = 4;

/// The Transition submenus' kind rows: Cross Dissolve; Dip to Colour ▸ Background /
/// Black / White; Wipe and Push ▸ the four directions. Hollistic: More ▸ the other kinds (the
/// ones with a direction ▸ the four directions). Each row sends `clip.transition` with `base`
/// (layer, edge) and its kind, colour or direction.
pub(super) fn transition_kind_rows(ui: &mut egui::Ui, cur: Option<edit_sequence::Transition>, base: &Value, actions: &mut Vec<(String, Value)>) {
    let mut pick = |ui: &mut egui::Ui, extra: Value| {
        let mut p = base.clone();
        if let (Some(o), Some(e)) = (p.as_object_mut(), extra.as_object()) {
            o.extend(e.iter().map(|(k, v)| (k.clone(), v.clone())));
        }
        actions.push(("clip.transition".into(), p));
        ui.close();
    };
    let mut row = |ui: &mut egui::Ui, k: TransitionKind| {
        let on = cur.filter(|t| t.kind == k);
        match k {
            TransitionKind::DipToColour => {
                ui.menu_button(k.label(), |ui| {
                    for (label, id, c) in [("Background", "background", None), ("Black", "black", Some([0.0f32; 3])), ("White", "white", Some([1.0f32; 3]))] {
                        if ui.selectable_label(on.is_some_and(|t| t.colour == c), label).clicked() {
                            pick(ui, json!({"kind": k.id(), "colour": id}));
                        }
                    }
                });
            }
            k if k.directed() => {
                ui.menu_button(k.label(), |ui| {
                    for d in edit_sequence::Direction::ALL {
                        if ui.selectable_label(on.is_some_and(|t| t.direction == d), format!("{} {}", d.label(), d.arrow())).clicked() {
                            pick(ui, json!({"kind": k.id(), "direction": d.id()}));
                        }
                    }
                });
            }
            k => {
                if ui.selectable_label(on.is_some(), k.label()).clicked() {
                    pick(ui, json!({"kind": k.id()}));
                }
            }
        }
    };
    for k in TransitionKind::ALL.into_iter().take(MORE_FROM) {
        row(ui, k);
    }
    ui.menu_button("More", |ui| {
        for k in TransitionKind::ALL.into_iter().skip(MORE_FROM) {
            row(ui, k);
        }
    });
}

/// The hover text of a transition: "Dissolve · 0:12 · Smooth" (kind, length as the
/// project shows durations, curve).
pub(super) fn transition_tip(session: &effectcraft_engine::Session, comp: &Comp, l: &Layer, tr: edit_sequence::Transition, overlap: Tick) -> String {
    let fr = comp.frame_rate;
    let dur = duration_text(session, comp, fr.frame_at(l.in_point + overlap) - fr.frame_at(l.in_point));
    crate::i18n::tr_args("{} · {} · {}", &[&transition_name(tr), &dur, &crate::i18n::tr(tr.curve.label())])
}

/// The length a drag of the transition asks for: `len0` seconds, longer by the pointer's
/// move to the left (`dx` points of the pointer from where it went down, `pps` points per second),
/// in whole frames of `fd` seconds, between one frame and `max`; and whether it was cut short.
pub(super) fn transition_want(len0: f64, dx: f32, pps: f64, fd: f64, max: f64) -> (f64, bool) {
    let want = ((len0 - dx as f64 / pps) / fd).round() * fd;
    (want.min(max).max(fd), want > max + fd * 0.01)
}

/// The lengths of Transition at In / Out Point ▸ Duration: seconds, then frames of
/// the sequence (6 f, 12 f, 15 f). With a transition on the edge each says what it sets
/// ("Cross Dissolve, 0.5 s"). `base` holds the layer (and edge) the command takes.
pub(super) fn duration_rows(ui: &mut egui::Ui, comp: &Comp, kind: Option<edit_sequence::TransitionKind>, base: &Value, actions: &mut Vec<(String, Value)>) {
    let frame = comp.frame_duration().seconds();
    let rows = menus::TRANSITION_SECS.iter().map(|s| (format!("{s} s"), *s)).chain([6u32, 12, 15].map(|f| (format!("{f} f"), f64::from(f) * frame)));
    for (n, (text, len)) in rows.enumerate() {
        if n == menus::TRANSITION_SECS.len() {
            ui.separator();
        }
        let label = kind.map_or(text.clone(), |k| format!("{}, {text}", crate::i18n::tr(k.label())));
        if ui.button(label).clicked() {
            let mut p = base.clone();
            p["length"] = json!(len);
            actions.push(("clip.transition".into(), p));
            ui.close();
        }
    }
    // Lengths in beats (when Detect Beats left markers): the beat markers' spacing at the cut.
    if effectcraft_engine::commands::edit_tracks::beat_marker_times(comp).len() >= 2 {
        ui.separator();
        for (text, beats) in [("1 beat", "1 beat"), ("2 beats", "2 beats"), ("4 beats", "4 beats")] {
            let label = kind.map_or(text.to_owned(), |k| format!("{}, {text}", crate::i18n::tr(k.label())));
            if ui.button(label).clicked() {
                let mut p = base.clone();
                p["length"] = json!(beats);
                actions.push(("clip.transition".into(), p));
                ui.close();
            }
        }
    }
}

/// Centre / Start / End at Cut: where the transition on this cut sits, made from the
/// clips' handles. `base` holds the layer (and edge) the command takes.
pub(super) fn align_rows(ui: &mut egui::Ui, base: &Value, actions: &mut Vec<(String, Value)>) {
    for (label, id) in [("Centre at Cut", "centre"), ("Start at Cut", "start"), ("End at Cut", "end")] {
        if ui.button(label).clicked() {
            let mut p = base.clone();
            p["align"] = json!(id);
            actions.push(("clip.transition".into(), p));
            ui.close();
        }
    }
}
