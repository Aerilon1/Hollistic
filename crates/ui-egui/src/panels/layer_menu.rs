//! The layer context menu the viewer's right-click shows (and the layer
//! timeline's rows and bars, while it exists): New, Layer Settings, Masks, Transform, Time,
//! Markers, the Guide Layer switch, Blending Mode, Effects, Arrange, Pre-compose,
//! Duplicate, Split and Delete. Moved out of `panels/timeline.rs` unchanged, so it no longer
//! depends on the layer timeline.

use effectcraft_engine::color::BlendMode;
use effectcraft_engine::project::{Layer, LayerSource};
use serde_json::json;

use crate::widgets;

/// Whether `layer` shows vector footage (SVG, PDF, AI, EPS).
pub(crate) fn vector_footage_layer(project: &effectcraft_engine::project::Project, layer: &Layer) -> bool {
    layer
        .source
        .item()
        .and_then(|item| project.item(item))
        .is_some_and(|item| matches!(&item.kind, effectcraft_engine::project::ItemKind::Footage(footage) if effectcraft_engine::vector::is_vector(footage)))
}

/// Whether Clip Settings… has something to open for `layer`: color and adjustment clips,
/// helpers, cameras and lights (the engine's `layer.settings` refuses the rest, "this kind of
/// layer has no settings"). The context menus grey the row out on the others, where it did nothing.
pub(crate) fn has_clip_settings(layer: &Layer) -> bool {
    matches!(layer.source, LayerSource::Solid { .. } | LayerSource::Null | LayerSource::Camera | LayerSource::Light { .. })
}

/// Which Create ▸ conversions and Reveal ▸ actions the layer context menu offers, from the
/// targeted layer's kind.
#[derive(Clone, Copy, Default)]
pub(crate) struct LayerMenuCaps {
    /// SVG / PDF / AI / EPS footage: Create Shapes from Vector Layer.
    pub vector: bool,
    /// A text layer: Create Shapes from Text / Create Masks from Text.
    pub text: bool,
    /// The layer has a source item to reveal in the Project panel.
    pub source: bool,
    /// Clip Settings… has something to open ([`has_clip_settings`]).
    pub settings: bool,
}

impl LayerMenuCaps {
    pub(crate) fn of(project: &effectcraft_engine::project::Project, layer: &Layer) -> Self {
        Self {
            vector: vector_footage_layer(project, layer),
            text: matches!(layer.source, LayerSource::Text),
            source: layer.source.item().is_some_and(|item| project.item(item).is_some()),
            settings: has_clip_settings(layer),
        }
    }
}

/// The layer switches the layer context menus toggle (After Effects lists them after Time):
/// `layer.setSwitch` name and label.
const MENU_SWITCHES: [(&str, &str); 1] = [("guide", "Guide Clip")];

/// Shared layer actions for Timeline rows and Composition context menus. `auto` is the automation
/// registry and the id prefix of the menu's items.
pub(crate) fn layer_menu(
    ui: &mut egui::Ui,
    layers: &[u64],
    caps: LayerMenuCaps,
    auto: (&mut crate::automation::Registry, &str),
    actions: &mut Vec<(String, serde_json::Value)>,
) {
    let Some(&id) = layers.first() else { return };
    let (auto, prefix) = auto;
    let mut item = |ui: &mut egui::Ui, label: &str, cmd: &str, params: serde_json::Value| {
        if ui.button(crate::i18n::context_item(cmd, &params, label)).clicked() {
            actions.push(("layer.select".into(), json!({"layers": layers})));
            actions.push((cmd.into(), params));
            ui.close();
        }
    };
    ui.menu_button(crate::i18n::tr("New"), |ui| {
        item(ui, "Text", "layer.newText", json!({}));
        item(ui, "Color Clip…", "layer.newSolid", json!({}));
        item(ui, "Light…", "layer.newLight", json!({}));
        item(ui, "Camera…", "layer.newCamera", json!({}));
        item(ui, "Helper", "layer.newNull", json!({}));
        item(ui, "Shape Layer", "layer.newShape", json!({"kind": "none"}));
        item(ui, "Adjustment Layer", "layer.newAdjustment", json!({}));
    });
    if caps.settings {
        item(ui, "Clip Settings…", "layer.settings", json!({}));
    } else {
        ui.add_enabled(false, egui::Button::new(crate::i18n::context_item("layer.settings", &json!({}), "Clip Settings…")))
            .on_disabled_hover_text(crate::i18n::tr("This kind of clip has no settings"));
    }
    if caps.source {
        item(ui, "Reveal Layer Source in Project", "layer.revealSource", json!({"layers": layers}));
    }
    if caps.vector {
        item(ui, "Create Shapes from Vector Layer", "layer.create", json!({"op": "shapesFromVector", "layers": layers}));
    }
    ui.separator();
    ui.menu_button(crate::i18n::tr("Masks"), |ui| {
        item(ui, "New Mask", "layer.addMask", json!({"layer": id}));
    });
    ui.menu_button(crate::i18n::tr("Transform"), |ui| {
        item(ui, "Reset", "layer.transform", json!({"layers": layers, "op": "reset"}));
        item(ui, "Center In View", "layer.transform", json!({"layers": layers, "op": "center"}));
        item(ui, "Fit to Frame", "layer.transform", json!({"layers": layers, "op": "fit"}));
        item(ui, "Flip Horizontal", "layer.transform", json!({"layers": layers, "op": "flipH"}));
        item(ui, "Flip Vertical", "layer.transform", json!({"layers": layers, "op": "flipV"}));
    });
    ui.menu_button(crate::i18n::tr("Time"), |ui| {
        item(ui, "Enable Time Remapping", "layer.enableTimeRemap", json!({"layers": layers}));
        item(ui, "Reverse Clip", "layer.timeReverse", json!({"layers": layers}));
        item(ui, "Time Stretch…", "layer.timeStretch", json!({}));
        item(ui, "Freeze Frame", "layer.freezeFrame", json!({"layers": layers}));
        item(ui, "Freeze On Last Frame", "layer.freezeOnLastFrame", json!({"layers": layers}));
        // Retiming through Time Remap (`commands/retime.rs`).
        item(ui, "Stretch to Playhead", "layer.retimeToTime", json!({"layers": layers, "edge": "end"}));
        item(ui, "Add Speed Point", "layer.addSpeedPoint", json!({"layers": layers}));
        item(ui, "Reset Time", "layer.resetTime", json!({"layers": layers}));
        // The Graph Editor's speed graph on this layer's Time Remap.
        item(ui, "Edit Speed Curve", "timeline.editSpeedCurve", json!({"layer": id}));
    });
    ui.menu_button(crate::i18n::tr("Markers"), |ui| {
        item(ui, "Add Marker", "layer.addMarker", json!({"layers": layers}));
    });
    // A click toggles the switch on the target layers, as Layer ▸ Guide Layer does.
    // (Pushed after the other items: `item` holds `actions` until its last use.)
    let mut switch_actions: Vec<(String, serde_json::Value)> = Vec::new();
    for (switch, label) in MENU_SWITCHES {
        let response = ui.button(crate::i18n::tr(label));
        auto.add(&format!("{prefix}.switch.{switch}"), response.rect, label);
        if response.clicked() {
            switch_actions.push(("layer.select".into(), json!({"layers": layers})));
            switch_actions.push(("layer.setSwitch".into(), json!({"layers": layers, "switch": switch})));
            ui.close();
        }
    }
    ui.menu_button(crate::i18n::tr("Blending Mode"), |ui| {
        widgets::menu_scroll(ui, false, |ui| {
            for m in BlendMode::ALL {
                item(ui, m.label(), "layer.setBlendMode", json!({"layers": layers, "mode": m.label()}));
                if m.ends_group() {
                    ui.separator();
                }
            }
        })
    });
    ui.menu_button(crate::i18n::tr("Effects"), |ui| effects_submenu(ui, layers, &mut item));
    ui.menu_button(crate::i18n::tr("Arrange"), |ui| {
        item(ui, "Bring to Front", "layer.arrange", json!({"layers": layers, "to": "front"}));
        item(ui, "Bring Forward", "layer.arrange", json!({"layers": layers, "to": "forward"}));
        item(ui, "Send Backward", "layer.arrange", json!({"layers": layers, "to": "backward"}));
        item(ui, "Send to Back", "layer.arrange", json!({"layers": layers, "to": "back"}));
    });
    ui.separator();
    item(ui, "Group into One Clip…", "layer.precompose", json!({"layers": layers}));
    item(ui, "Duplicate", "edit.duplicate", json!({"layers": layers}));
    item(ui, "Split Clip", "edit.splitLayer", json!({"layers": layers}));
    item(ui, "Delete", "edit.clear", json!({"layers": layers}));
    actions.extend(switch_actions);
}

/// The layer context menu's Effects submenu: every effect from the registry grouped by category,
/// in the same order as the Effect menu's palette, so the two stay in sync automatically.
fn effects_submenu(ui: &mut egui::Ui, layers: &[u64], item: &mut dyn FnMut(&mut egui::Ui, &str, &str, serde_json::Value)) {
    let mut cats: Vec<(&str, Vec<&'static effectcraft_engine::effects::EffectSpec>)> = Vec::new();
    for e in effectcraft_engine::effects::all().into_iter().filter(|e| effectcraft_engine::effects::curation::offered(e.id)) {
        match cats.iter_mut().find(|(c, _)| *c == e.category) {
            Some((_, v)) => v.push(e),
            None => cats.push((e.category, vec![e])),
        }
    }
    cats.sort_by_key(|(c, _)| c.to_ascii_lowercase());
    widgets::menu_scroll(ui, false, |ui| {
        for (cat, mut fx) in cats {
            fx.sort_by_key(|e| e.name.to_ascii_lowercase());
            ui.menu_button(crate::i18n::effects::category(cat), |ui| {
                widgets::menu_scroll(ui, false, |ui| {
                    for e in fx {
                        item(ui, e.name, "effect.apply", json!({"effect": e.id, "layers": layers}));
                    }
                });
            });
        }
    });
}
