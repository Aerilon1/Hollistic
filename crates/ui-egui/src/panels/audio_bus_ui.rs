//! The audio buses in the Edit view's track headers.
//!
//! - [`index`]: one pass over a sequence's layers that finds every live bus and whether it has an
//!   enabled audio effect (the header's FX button is lit then).
//! - [`fx_button`]: the audio track header's FX button (`edit.track.a.<lane>.fx`, plus
//!   `.fx.lit` while lit): opens the track's bus in Effect Controls (`audio.bus.select`).
//! - [`pan_field`]: the 44 px pan drag value beside the volume (`edit.track.a.<lane>.pan`,
//!   `L50` / `C` / `R50`; `tracks.set {pan}` with the merge key `edit-track-pan-<lane>`).
//! - [`header_menu`]: the audio track header menu's "Track Audio Effects…", "Add Audio Effect" and
//!   "Remove Track Effects" rows.
//! - [`audio_effects`]: the registry's audio effects, by display name (also the mixer's "+" list).
//! - [`slots`] / [`position`]: a bus's audio effects in stack order (the Audio Mixer's FX slots) and
//!   an effect's 1-based place among all of the layer's effects (`effect.reorder`'s `index`).
//! - [`duck_key`] / [`duck_badge`] / [`duck_menu`]: the sidechain badge "◂A1" on a
//!   ducked track's FX button (`edit.track.a.<lane>.duck`) and in its mixer strip, and the header
//!   menu's "Duck Under Track ▸" (`audio.duck`).
//!
//! Every drawn string goes through `tr()` (this file is in `i18n::ui::tests::CONVERTED`).

use std::collections::HashMap;

use effectcraft_engine::effects::{audio_fx, audio_rack};
use effectcraft_engine::project::audio_mix::AudioBus;
use effectcraft_engine::project::{Comp, GroupKind, Layer, LayerId};
use egui::Rect;
use serde_json::json;

use super::custom_fx_ui::Actions;
use crate::i18n::tr;
use crate::icons::Icon;
use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

/// Width of the pan field (the volume field keeps its 64 px).
pub const PAN_W: f32 = 44.0;

/// What a header needs to know about one bus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BusInfo {
    pub layer: LayerId,
    /// It has at least one enabled audio effect (and its Effects switch is on).
    pub lit: bool,
    /// The audio track its first enabled Auto Duck listens to (the sidechain badge).
    pub duck: Option<u16>,
    /// How many more bus layers of the same key lie below this one in the stack:
    /// inert duplicates, which the mixdown skips.
    pub inert: u16,
}

/// The buses of one comp, found in a single pass over its layers (the first of a key wins, as in
/// the mixdown).
#[derive(Clone, Debug, Default)]
pub struct BusIndex {
    tracks: HashMap<u16, BusInfo>,
    master: Option<BusInfo>,
}

impl BusIndex {
    /// The bus of audio lane `lane` (0 = A1), if it has one.
    pub fn track(&self, lane: u16) -> Option<BusInfo> {
        self.tracks.get(&lane).copied()
    }
    /// The master bus, if any.
    pub fn master(&self) -> Option<BusInfo> {
        self.master
    }
}

/// Does `l` have an enabled audio effect that its Effects switch lets run?
pub fn has_active_effect(l: &Layer) -> bool {
    l.switches.effects
        && l.effects().is_some_and(|fx| fx.groups().any(|g| g.enabled && matches!(&g.kind, GroupKind::Effect { effect } if audio_fx::is_audio_effect(effect))))
}

/// The buses of `comp`, one pass over its layers.
pub fn index(comp: &Comp) -> BusIndex {
    let mut ix = BusIndex::default();
    for l in &comp.layers {
        let Some(key) = l.audio_bus else { continue };
        let info = BusInfo { layer: l.id, lit: has_active_effect(l), duck: duck_key(comp, l), inert: 0 };
        match key {
            AudioBus::Master => match ix.master.as_mut() {
                Some(live) => live.inert = live.inert.saturating_add(1),
                None => ix.master = Some(info),
            },
            AudioBus::Track(n) => {
                ix.tracks.entry(n).and_modify(|live| live.inert = live.inert.saturating_add(1)).or_insert(info);
            }
        }
    }
    ix
}

/// The audio track whose bus the first enabled sidechain effect of bus `l` listens
/// to (with its Effects switch on), if it listens to one.
pub fn duck_key(comp: &Comp, l: &Layer) -> Option<u16> {
    if !l.switches.effects {
        return None;
    }
    l.effects()?.groups().filter(|g| g.enabled).find_map(|g| {
        let GroupKind::Effect { effect } = &g.kind else { return None };
        let key = g.get(audio_rack::sidechain_param(effect)?)?.value.as_layer()?;
        match comp.layer(LayerId(key))?.audio_bus? {
            AudioBus::Track(n) => Some(n),
            AudioBus::Master => None,
        }
    })
}

/// The marker for a track or master bus with inert duplicates (`n` of them): a small
/// warning tag in `r`; the tooltip says why, and a right-click offers "Remove inert buses".
pub fn inert_marker(app: &mut EffectcraftApp, ui: &mut egui::Ui, t: &Tokens, r: Rect, auto: &str, n: u16, actions: &mut Actions) {
    let p = ui.painter().with_clip_rect(r.expand(1.0));
    p.rect_filled(r, 3.0, t.warning);
    p.text(r.center(), egui::Align2::CENTER_CENTER, "!", Tokens::semibold(9.0), egui::Color32::BLACK);
    app.auto.add(auto, r, &format!("{n} inert duplicate bus layer(s)"));
    let resp = ui.interact(r, egui::Id::unique(("bus-inert", auto.to_string())), egui::Sense::click());
    let tip = tr("A duplicate of this bus lies below it in the stack: the mixdown uses the first bus and skips the others. Right-click to remove them");
    widgets::context_menu(&resp.on_hover_text(tip), |ui| remove_inert_row(ui, actions));
}

/// The "Remove inert buses" row (`audio.bus.removeInert`).
pub fn remove_inert_row(ui: &mut egui::Ui, actions: &mut Actions) {
    if ui.button(tr("Remove inert buses")).clicked() {
        actions.push(("audio.bus.removeInert".into(), json!({})));
        ui.close();
    }
}

/// The sidechain badge "◂A1" (a left-pointing triangle and the key track) in `r`.
pub fn duck_badge(p: &egui::Painter, t: &Tokens, r: Rect, key: u16) {
    let fill = t.accent;
    p.rect_filled(r, 3.0, fill.gamma_multiply(0.85));
    let cy = r.center().y;
    let x = r.min.x + 3.0;
    let tri = vec![egui::pos2(x, cy), egui::pos2(x + 4.0, cy - 3.0), egui::pos2(x + 4.0, cy + 3.0)];
    p.add(egui::Shape::convex_polygon(tri, egui::Color32::WHITE, egui::Stroke::NONE));
    let text = format!("A{}", u32::from(key) + 1);
    p.text(egui::pos2(x + 6.0, cy), egui::Align2::LEFT_CENTER, text, Tokens::semibold(9.0), egui::Color32::WHITE);
}

/// The header menu's "Duck Under Track ▸ A1 / A2 …" (the other audio tracks):
/// `audio.duck` on track `lane` listening to the picked track. `names`: every audio track's name.
pub fn duck_menu(ui: &mut egui::Ui, lane: u16, names: &[String], actions: &mut Actions) {
    if names.len() < 2 {
        return;
    }
    ui.menu_button(tr("Duck Under Track"), |ui| {
        for (n, name) in names.iter().enumerate() {
            let Ok(n) = u16::try_from(n) else { break };
            if n == lane {
                continue;
            }
            if ui.button(name).clicked() {
                actions.push(("audio.duck".into(), json!({"track": lane, "key": n})));
                ui.close();
            }
        }
    });
}

/// One audio effect on a bus layer: an Audio Mixer FX slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot {
    pub uid: u64,
    /// The registry id (`ec.audio.…`).
    pub effect: String,
    /// The name drawn: the interface language's name of the effect, or the user's rename.
    pub name: String,
    pub enabled: bool,
}

/// The audio effects of `l` in stack order.
pub fn slots(l: &Layer) -> Vec<Slot> {
    let Some(fx) = l.effects() else { return vec![] };
    fx.groups()
        .filter_map(|g| match &g.kind {
            GroupKind::Effect { effect } if audio_fx::is_audio_effect(effect) => {
                Some(Slot { uid: g.uid, effect: effect.clone(), name: crate::i18n::effects::group(effect, &g.name), enabled: g.enabled })
            }
            _ => None,
        })
        .collect()
}

/// The 1-based place of effect `uid` among all of `l`'s effects (the `index` of `effect.reorder`).
pub fn position(l: &Layer, uid: u64) -> Option<usize> {
    l.effects()?.groups().position(|g| g.uid == uid).map(|i| i + 1)
}

/// The audio effects the Effect menu offers, as (id, display name), sorted by name.
pub fn audio_effects() -> Vec<(&'static str, String)> {
    let mut v: Vec<(&'static str, String)> = effectcraft_engine::effects::all()
        .into_iter()
        .filter(|s| audio_fx::is_audio_effect(s.id))
        .map(|s| (s.id, crate::i18n::effects::name(s.id, s.name)))
        .collect();
    v.sort_by_key(|(_, n)| n.to_lowercase());
    v
}

/// A pan (−100 … 100) as the field shows it: `L50`, `C`, `R50`.
pub fn pan_text(pan: f64) -> String {
    let v = if pan.is_finite() { pan.clamp(-100.0, 100.0).round() as i32 } else { 0 };
    match v {
        0 => "C".into(),
        v if v < 0 => format!("L{}", -v),
        v => format!("R{v}"),
    }
}

/// A typed pan: `L50`, `r20`, `C`, `center`, or a signed number (−100 … 100).
pub fn parse_pan(text: &str) -> Option<f64> {
    let t = text.trim();
    let lower = t.to_lowercase();
    if lower == "c" || lower == "center" || lower == "centre" {
        return Some(0.0);
    }
    let (sign, rest) = match lower.chars().next()? {
        'l' => (-1.0, &lower[1..]),
        'r' => (1.0, &lower[1..]),
        _ => (1.0, lower.as_str()),
    };
    let v: f64 = rest.trim().parse().ok()?;
    v.is_finite().then(|| (sign * v).clamp(-100.0, 100.0))
}

/// The FX button of audio track `lane` in rect `r`: lit while its bus has an enabled effect; a
/// click opens the bus (made when missing) in Effect Controls.
#[allow(clippy::too_many_arguments)]
pub fn fx_button(app: &mut EffectcraftApp, ui: &mut egui::Ui, t: &Tokens, r: Rect, lane: u16, lit: bool, duck: Option<u16>, inert: u16, actions: &mut Actions) {
    let tip = "Track audio effects";
    let resp = widgets::icon_button(ui, r, Icon::Fx, lit, t, egui::Id::unique(("edit-track-fx", lane))).on_hover_text(tr(tip));
    app.auto.add(&format!("edit.track.a.{lane}.fx"), r, tip);
    if lit {
        app.auto.add(&format!("edit.track.a.{lane}.fx.lit"), r, "Track audio effects (on)");
    }
    // The sidechain badge on the button's lower edge: this track ducks under `key`.
    if let Some(key) = duck {
        let b = Rect::from_min_size(egui::pos2(r.max.x - 20.0, r.max.y - 7.0), egui::vec2(20.0, 10.0));
        duck_badge(ui.painter(), t, b, key);
        app.auto.add(&format!("edit.track.a.{lane}.duck"), b, &format!("Ducks under A{}", u32::from(key) + 1));
    }
    // The inert-duplicate marker on the button's upper edge.
    if inert > 0 {
        let m = Rect::from_min_size(egui::pos2(r.max.x - 9.0, r.min.y - 1.0), egui::vec2(10.0, 10.0));
        inert_marker(app, ui, t, m, &format!("edit.track.a.{lane}.inert"), inert, actions);
    }
    if resp.clicked() {
        actions.push(("audio.bus.select".into(), json!({"track": lane})));
    }
}

/// The pan field of audio track `lane` in rect `gr` (`pan` is the track's pan). A drag is one undo
/// step (the merge key ends on release); a double click types a value.
pub fn pan_field(app: &mut EffectcraftApp, ui: &mut egui::Ui, gr: Rect, lane: u16, pan: f64, actions: &mut Actions) {
    let mut v = pan;
    let r = ui
        .scope_builder(egui::UiBuilder::new().max_rect(gr), |ui| {
            ui.spacing_mut().interact_size.y = gr.height();
            ui.spacing_mut().button_padding.y = 1.0;
            ui.add_sized(
                gr.size(),
                egui::DragValue::new(&mut v).range(-100.0..=100.0).speed(0.5).max_decimals(0).custom_formatter(|n, _| pan_text(n)).custom_parser(parse_pan),
            )
        })
        .inner;
    app.auto.add(&format!("edit.track.a.{lane}.pan"), r.rect, "Pan");
    let changed = r.changed();
    let ended = r.drag_stopped() || r.lost_focus();
    r.on_hover_text(tr("Pan"));
    if changed {
        actions.push(("tracks.set".into(), json!({"audio": true, "index": lane, "pan": v.round(), "merge": format!("edit-track-pan-{lane}")})));
    }
    if ended {
        actions.push(("__endMerge".into(), json!({})));
    }
}

/// The audio track header menu's bus rows: open the bus, add an audio effect to it, remove it.
/// `has_bus`: the track already has one (Remove needs it); `inert`: it has inert duplicates.
pub fn header_menu(ui: &mut egui::Ui, lane: u16, has_bus: bool, inert: bool, actions: &mut Actions) {
    if ui.button(tr("Track Audio Effects…")).clicked() {
        actions.push(("audio.bus.select".into(), json!({"track": lane})));
        ui.close();
    }
    ui.menu_button(tr("Add Audio Effect"), |ui| {
        for (id, name) in audio_effects() {
            if ui.button(name).clicked() {
                actions.push(("audio.bus.addEffect".into(), json!({"track": lane, "effect": id})));
                ui.close();
            }
        }
    });
    if ui.add_enabled(has_bus, egui::Button::new(tr("Remove Track Effects"))).clicked() {
        actions.push(("audio.bus.remove".into(), json!({"track": lane})));
        ui.close();
    }
    if inert {
        remove_inert_row(ui, actions);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pan_reads_left_centre_right() {
        assert_eq!(pan_text(0.0), "C");
        assert_eq!(pan_text(-50.0), "L50");
        assert_eq!(pan_text(50.4), "R50");
        assert_eq!(pan_text(100.0), "R100");
        assert_eq!(pan_text(-0.4), "C", "rounds to the centre");
        assert_eq!(pan_text(f64::NAN), "C");
        assert_eq!(pan_text(250.0), "R100");
    }

    #[test]
    fn a_typed_pan_is_a_side_a_centre_or_a_number() {
        assert_eq!(parse_pan("L50"), Some(-50.0));
        assert_eq!(parse_pan(" r20 "), Some(20.0));
        assert_eq!(parse_pan("C"), Some(0.0));
        assert_eq!(parse_pan("center"), Some(0.0));
        assert_eq!(parse_pan("-30"), Some(-30.0));
        assert_eq!(parse_pan("30"), Some(30.0));
        assert_eq!(parse_pan("L500"), Some(-100.0));
        assert_eq!(parse_pan("left"), None);
        assert_eq!(parse_pan(""), None);
    }

    #[test]
    fn the_audio_effect_list_is_sorted_and_only_audio() {
        let v = audio_effects();
        assert!(v.iter().any(|(id, _)| *id == "ec.audio.compressor"));
        assert!(v.iter().all(|(id, _)| audio_fx::is_audio_effect(id)));
        let names: Vec<String> = v.iter().map(|(_, n)| n.to_lowercase()).collect();
        let mut sorted = names.clone();
        sorted.sort();
        assert_eq!(names, sorted);
    }
}
