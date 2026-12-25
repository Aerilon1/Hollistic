//! The "Match Colour to" submenu of the Edit view's clip menu and the Layer view's
//! layer menu: the other clips with a picture, in time order; a click runs `color.match` with that
//! clip as the reference and the menu's clips as the targets (Lumetri Color in Effect Controls
//! then holds the values; its switch is the before / after toggle).

use effectcraft_engine::commands::color_match::can_match;
use effectcraft_engine::project::{Comp, LayerId, Project};
use serde_json::{Value, json};

/// The clips `targets` can be matched to: every other layer of `comp` with a picture, in time
/// order (then stack order), each with its row label ("name  in-point").
pub(crate) fn references(project: &Project, comp: &Comp, targets: &[u64]) -> Vec<(u64, String)> {
    let mut rows: Vec<(i64, usize, u64, String)> = comp
        .layers
        .iter()
        .enumerate()
        .filter(|(_, l)| !targets.contains(&l.id.0) && can_match(project, l))
        .map(|(i, l)| {
            let fr = comp.frame_rate;
            let tc = effectcraft_time::format_timecode_ae(fr.frame_at(l.in_point + comp.display_start), fr, false);
            (l.in_point.0, i, l.id.0, format!("{}  {tc}", l.name))
        })
        .collect();
    rows.sort_by_key(|r| (r.0, r.1));
    rows.into_iter().map(|(_, _, id, label)| (id, label)).collect()
}

/// The targets a match grades (the menu shows the row only when there is one): those with a
/// picture, unlocked. `color.match` refuses the whole match on any other, so
/// a mixed selection with a sound, text or adjustment layer failed.
pub(crate) fn gradable(project: &Project, comp: &Comp, targets: &[u64]) -> Vec<u64> {
    targets.iter().copied().filter(|id| comp.layer(LayerId(*id)).is_some_and(|l| !l.switches.locked && can_match(project, l))).collect()
}

/// The `color.match` action for reference `reference` and `targets`.
pub(crate) fn action(reference: u64, targets: &[u64]) -> (String, Value) {
    ("color.match".into(), json!({"reference": {"layer": reference}, "targets": targets}))
}

/// The submenu (nothing when no target has a picture; disabled, saying why, with no reference).
pub(crate) fn submenu(ui: &mut egui::Ui, project: &Project, comp: &Comp, targets: &[u64], actions: &mut Vec<(String, Value)>) {
    let targets = &gradable(project, comp, targets)[..];
    if targets.is_empty() {
        return;
    }
    let refs = references(project, comp, targets);
    if refs.is_empty() {
        ui.add_enabled(false, egui::Button::new(crate::i18n::tr("Match Color to")))
            .on_disabled_hover_text(crate::i18n::tr("Needs another clip with a picture to match to"));
        return;
    }
    ui.menu_button(crate::i18n::tr("Match Color to"), |ui| {
        crate::widgets::menu_scroll(ui, false, |ui| {
            for (id, label) in &refs {
                let b = ui
                    .button(label)
                    .on_hover_text(crate::i18n::tr("Sets the white balance, exposure, contrast and saturation of the clip (Lumetri Color) to match this one"));
                if b.clicked() {
                    actions.push(action(*id, targets));
                    ui.close();
                }
            }
        });
    });
}
