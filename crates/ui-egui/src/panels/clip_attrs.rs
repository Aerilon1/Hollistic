//! Hollistic: the clip-attributes strip at the top of the inspector's Effect
//! Controls list (under the clip inspector), which edits what only the layer timeline's columns
//! reached:
//!
//! - always shown: **Blend** (the blending mode), **3D** and **Motion blur**;
//! - under **More ▸** (folded at first): **Parent** (a picker and a pick whip: drag it onto a clip
//!   on the timeline), **Mask with** (the track matte: a clip, then how it masks) and **Use clip
//!   above as mask**, **Keep sharp when scaled** (precomps, shapes, titles, vector footage),
//!   **Adjustment layer** (not on an adjustment clip, which is one already), **Effects on** (with
//!   effects), **Preserve transparency** (draw only over the picture under it) and the **Label**
//!   colour.
//!
//! Each edit goes to the selected clips with a picture, through the layer commands the layer
//! timeline used (`layer.setBlendMode`, `layer.setSwitch`, `layer.setParent`,
//! `layer.setTrackMatte`, `layer.trackMatte`, `edit.label`).
//!
//! Automation ids: `clipInspector.blend` (`.blend.<Mode>`, letters only), `clipInspector.switch.<name>`
//! (`threeD`, `motionBlur`, `collapse`, `adjustment`, `fx`, `preserveTransparency`), `clipInspector.more`,
//! `clipInspector.parent` (`.none`, `.layer.<id>`, `.pickWhip`), `clipInspector.matte` (`.none`,
//! `.layer.<id>`, `.kind.<alpha|alphaInverted|luma|lumaInverted>`), `clipInspector.matte.above`,
//! `clipInspector.label` (`.label.<i>`).

use effectcraft_engine::color::{BlendMode, Label};
use effectcraft_engine::project::edit_sequence;
use effectcraft_engine::project::{Comp, Layer, LayerId, MatteKind, Project};
use serde_json::{Value, json};

use crate::automation::Registry;
use crate::i18n::tr;
use crate::theme::Tokens;

type Cmds = Vec<(String, Value)>;

/// The track matte kinds in plain words: (kind, `layer.trackMatte` op, label).
const MATTE_KINDS: [(MatteKind, &str, &str); 4] = [
    (MatteKind::Alpha, "alpha", "Its shape"),
    (MatteKind::AlphaInverted, "alphaInverted", "Its shape, inverted"),
    (MatteKind::Luma, "luma", "Its brightness"),
    (MatteKind::LumaInverted, "lumaInverted", "Its brightness, inverted"),
];

/// The clip's attributes, as the strip shows them.
#[derive(Clone, Debug)]
pub struct Attrs {
    id: LayerId,
    /// The selected clips with a picture (the clip first): what an edit goes to.
    targets: Vec<u64>,
    blend: BlendMode,
    three_d: bool,
    motion_blur: bool,
    /// Keep sharp when scaled (Collapse Transformations), when it applies.
    collapse: Option<bool>,
    /// The adjustment switch; `None` on an adjustment clip.
    adjustment: Option<bool>,
    /// Effects on, when the clip has effects.
    fx: Option<bool>,
    /// Preserve Transparency (the layer timeline's Modes column).
    preserve_transparency: bool,
    parent: Option<u64>,
    matte: Option<(u64, MatteKind)>,
    /// The other layers: (id, name, can mask, can be the parent).
    others: Vec<(u64, String, bool, bool)>,
    label: usize,
    /// The label colours: (name, rgb).
    labels: Vec<(String, [u8; 3])>,
}

/// Hollistic: whether `o` follows `of` through its parents (as `of`'s own parent it would close a
/// loop, which `layer.setParent` refuses).
fn follows(comp: &Comp, o: &Layer, of: LayerId) -> bool {
    let mut up = o.parent;
    for _ in 0..1000 {
        match up {
            None => return false,
            Some(p) if p == of => return true,
            Some(p) => up = comp.layer(p).and_then(|l| l.parent),
        }
    }
    true
}

/// The attributes of clip `l` of `comp`: `None` for a clip without a picture.
pub fn read(project: &Project, prefs: &effectcraft_engine::prefs::Prefs, comp: &Comp, l: &Layer, selected: &[LayerId]) -> Option<Attrs> {
    l.clip.as_ref()?.video?;
    let picture = |o: &Layer| o.source.is_av() && o.clip.as_ref().is_none_or(|m| m.video.is_some());
    let mut targets = vec![l.id.0];
    targets.extend(selected.iter().filter(|s| **s != l.id).filter(|s| comp.layer(**s).is_some_and(picture)).map(|s| s.0));
    let fx = l.effects().is_some_and(|f| !f.children.is_empty()).then_some(l.switches.effects);
    Some(Attrs {
        id: l.id,
        targets,
        blend: l.blend_mode,
        three_d: l.is_3d(),
        motion_blur: l.switches.motion_blur,
        collapse: collapse_applies(l, project).then_some(l.switches.collapse),
        adjustment: (!edit_sequence::is_adjustment_clip(l)).then_some(l.switches.adjustment),
        fx,
        preserve_transparency: l.preserve_transparency,
        parent: l.parent.map(|p| p.0),
        matte: l.track_matte.map(|m| (m.layer.0, m.kind)),
        others: comp
            .layers
            .iter()
            .filter(|o| o.id != l.id)
            .map(|o| {
                let bus = edit_sequence::is_bus(o);
                (o.id.0, o.name.clone(), picture(o) && !bus, !bus && !follows(comp, o, l.id))
            })
            .collect(),
        label: Label::ALL.iter().position(|x| *x == l.label).unwrap_or(0),
        labels: Label::ALL.iter().map(|x| (prefs.label_name(*x), prefs.label_rgb(*x))).collect(),
    })
}

/// The automation key of blending mode `m`: its name's letters ("Linear Dodge (Add)": `LinearDodgeAdd`).
pub fn blend_key(m: BlendMode) -> String {
    m.label().chars().filter(char::is_ascii_alphanumeric).collect()
}

/// Whether **More** is open (one state for every clip).
fn more_id() -> egui::Id {
    egui::Id::unique("clipInspector.more")
}

/// The strip, in the inspector's top-down `ui`; edits go on `cmds`.
pub fn strip(ui: &mut egui::Ui, auto: &mut Registry, t: &Tokens, a: &Attrs, cmds: &mut Cmds) {
    let layers = json!(a.targets);
    let dim = |text: &str| egui::RichText::new(tr(text)).size(11.0).color(t.text_dim);
    let switch = |ui: &mut egui::Ui, auto: &mut Registry, cmds: &mut Cmds, name: &str, label: &str, tip: &str, on: bool| {
        let mut v = on;
        let r = ui.checkbox(&mut v, tr(label)).on_hover_text(tr(tip));
        auto.add(&format!("clipInspector.switch.{name}"), r.rect, label);
        if r.changed() {
            cmds.push(("layer.setSwitch".into(), json!({"layers": a.targets, "switch": name, "value": v})));
        }
    };
    let more = more_open(ui.ctx());
    ui.horizontal_wrapped(|ui| {
        ui.label(dim("Blend"));
        let r = craft_ui::ComboBox::from_id_salt(("clipInspector.blend", a.id.0)).selected_text(tr(a.blend.label())).width(110.0).show_ui(ui, |ui| {
            crate::widgets::menu_scroll(ui, false, |ui| {
                for m in BlendMode::ALL {
                    let row = ui.selectable_label(m == a.blend, tr(m.label()));
                    auto.add(&format!("clipInspector.blend.{}", blend_key(m)), row.rect, m.label());
                    if row.clicked() && m != a.blend {
                        cmds.push(("layer.setBlendMode".into(), json!({"layers": layers, "mode": m.label()})));
                    }
                    if m.ends_group() {
                        ui.separator();
                    }
                }
            })
        });
        auto.add("clipInspector.blend", r.response.rect, "Blend");
        crate::a11y::name(&r.response, tr("Blend"));
        r.response.on_hover_text(tr("How the clip mixes with the clips under it"));
        switch(ui, auto, cmds, "threeD", "3D", "The clip moves and turns in depth and reacts to cameras and lights", a.three_d);
        switch(ui, auto, cmds, "motionBlur", "Motion blur", "Blurs the clip along its movement", a.motion_blur);
        let b = ui.small_button(if more { tr("Less ▾") } else { tr("More ▸") }).on_hover_text(tr("Parent, mask, label and more"));
        auto.add("clipInspector.more", b.rect, "More");
        if b.clicked() {
            ui.data_mut(|d| d.insert_temp(more_id(), !more));
        }
    });
}

/// Whether **More** is open.
pub fn more_open(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<bool>(more_id())).unwrap_or(false)
}

/// The rows under **More**: parent, track matte, the other switches and the label.
pub fn more_rows(ui: &mut egui::Ui, auto: &mut Registry, t: &Tokens, a: &Attrs, cmds: &mut Cmds) {
    let dim = |text: &str| egui::RichText::new(tr(text)).size(11.0).color(t.text_dim);
    let switch = |ui: &mut egui::Ui, auto: &mut Registry, cmds: &mut Cmds, name: &str, label: &str, tip: &str, on: bool| {
        let mut v = on;
        let r = ui.checkbox(&mut v, tr(label)).on_hover_text(tr(tip));
        auto.add(&format!("clipInspector.switch.{name}"), r.rect, label);
        if r.changed() {
            cmds.push(("layer.setSwitch".into(), json!({"layers": a.targets, "switch": name, "value": v})));
        }
    };
    // Parent: the picker and the pick whip.
    ui.horizontal_wrapped(|ui| {
        ui.label(dim("Parent"));
        let shown = a.parent.and_then(|p| a.others.iter().find(|o| o.0 == p)).map_or_else(|| tr("None").to_string(), |o| o.1.clone());
        let r = craft_ui::ComboBox::from_id_salt(("clipInspector.parent", a.id.0)).selected_text(shown).width(130.0).show_ui(ui, |ui| {
            crate::widgets::menu_scroll(ui, false, |ui| {
                let none = ui.selectable_label(a.parent.is_none(), tr("None"));
                auto.add("clipInspector.parent.none", none.rect, "None");
                if none.clicked() && a.parent.is_some() {
                    cmds.push(("layer.setParent".into(), json!({"layers": a.targets, "parent": null})));
                }
                for (id, name, ..) in a.others.iter().filter(|o| o.3) {
                    let row = ui.selectable_label(a.parent == Some(*id), name);
                    auto.add(&format!("clipInspector.parent.layer.{id}"), row.rect, name);
                    if row.clicked() && a.parent != Some(*id) {
                        // (The new parent itself, if selected, stays as it is.)
                        let linked: Vec<u64> = a.targets.iter().copied().filter(|l| l != id).collect();
                        cmds.push(("layer.setParent".into(), json!({"layers": linked, "parent": id})));
                    }
                }
            })
        });
        auto.add("clipInspector.parent", r.response.rect, "Parent");
        crate::a11y::name(&r.response, tr("Parent"));
        r.response.on_hover_text(tr("The clip follows its parent's position, scale and rotation"));
        let (wr, _) = ui.allocate_exact_size(egui::vec2(16.0, 16.0), egui::Sense::hover());
        let p = ui.painter().clone();
        super::inspector_whip::button(
            ui,
            auto,
            t,
            &p,
            wr,
            (super::inspector_whip::PARENT, a.id.0, 0),
            &a.targets,
            super::inspector_whip::WhipText {
                auto: "clipInspector.parent.pickWhip",
                label: "Parent pick whip",
                hint: tr("Pick whip: drag onto a clip on the timeline to make it the parent"),
            },
        );
    });
    // Mask with (the track matte) and Use clip above as mask.
    ui.horizontal_wrapped(|ui| {
        ui.label(dim("Mask with"));
        let kind_label = |k: MatteKind| MATTE_KINDS.iter().find(|m| m.0 == k).map_or("", |m| m.2);
        let shown = match a.matte {
            Some((m, k)) => format!("{} · {}", a.others.iter().find(|o| o.0 == m).map_or("?", |o| o.1.as_str()), tr(kind_label(k))),
            None => tr("Nothing").to_string(),
        };
        let r = craft_ui::ComboBox::from_id_salt(("clipInspector.matte", a.id.0)).selected_text(shown).width(150.0).show_ui(ui, |ui| {
            crate::widgets::menu_scroll(ui, false, |ui| {
                let none = ui.selectable_label(a.matte.is_none(), tr("Nothing"));
                auto.add("clipInspector.matte.none", none.rect, "Nothing");
                if none.clicked() && a.matte.is_some() {
                    cmds.push(("layer.setTrackMatte".into(), json!({"layers": a.targets, "matte": null})));
                }
                ui.separator();
                for (id, name, ..) in a.others.iter().filter(|o| o.2) {
                    let row = ui.selectable_label(a.matte.is_some_and(|m| m.0 == *id), name);
                    auto.add(&format!("clipInspector.matte.layer.{id}"), row.rect, name);
                    if row.clicked() {
                        let layers: Vec<u64> = a.targets.iter().copied().filter(|l| l != id).collect();
                        cmds.push(("layer.setTrackMatte".into(), json!({"layers": layers, "matte": id, "kind": "preserve"})));
                    }
                }
                ui.separator();
                for (k, op, label) in MATTE_KINDS {
                    let row = ui.selectable_label(a.matte.is_some_and(|m| m.1 == k), tr(label));
                    auto.add(&format!("clipInspector.matte.kind.{op}"), row.rect, label);
                    if row.clicked() {
                        // Without a matte clip yet, the clip above masks it.
                        cmds.push(("layer.trackMatte".into(), json!({"layers": a.targets, "op": op})));
                    }
                }
            })
        });
        auto.add("clipInspector.matte", r.response.rect, "Mask with");
        crate::a11y::name(&r.response, tr("Mask with"));
        r.response.on_hover_text(tr("Show the clip only where another clip is (its shape) or bright (its brightness)"));
        let b = ui.small_button(tr("Use clip above as mask")).on_hover_text(tr("The clip on the track above masks this one"));
        auto.add("clipInspector.matte.above", b.rect, "Use clip above as mask");
        if b.clicked() {
            cmds.push(("layer.trackMatte".into(), json!({"layers": a.targets, "op": "above"})));
        }
    });
    // The other switches.
    ui.horizontal_wrapped(|ui| {
        if let Some(on) = a.collapse {
            switch(ui, auto, cmds, "collapse", "Keep sharp when scaled", "Draw the clip again at its size, so scaling it up stays sharp", on);
        }
        if let Some(on) = a.adjustment {
            switch(ui, auto, cmds, "adjustment", "Adjustment layer", "The clip's effects change every clip under it instead", on);
        }
        if let Some(on) = a.fx {
            switch(ui, auto, cmds, "fx", "Effects on", "Turn all the clip's effects on or off", on);
        }
        switch(ui, auto, cmds, "preserveTransparency", "Preserve transparency", "Draw the clip only where the clips under it show", a.preserve_transparency);
    });
    // Label colour.
    ui.horizontal_wrapped(|ui| {
        ui.label(dim("Label"));
        let swatch = |rgb: [u8; 3]| egui::RichText::new("■").color(egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2]));
        let (name, rgb) = a.labels.get(a.label).cloned().unwrap_or_default();
        let mut job = egui::text::LayoutJob::default();
        swatch(rgb).append_to(&mut job, ui.style(), egui::FontSelection::Default, egui::Align::Center);
        egui::RichText::new(format!(" {name}")).append_to(&mut job, ui.style(), egui::FontSelection::Default, egui::Align::Center);
        let r = craft_ui::ComboBox::from_id_salt(("clipInspector.label", a.id.0)).selected_text(job).width(110.0).show_ui(ui, |ui| {
            crate::widgets::menu_scroll(ui, false, |ui| {
                for (i, (name, rgb)) in a.labels.iter().enumerate() {
                    let row = ui.horizontal(|ui| {
                        ui.label(swatch(*rgb));
                        ui.selectable_label(i == a.label, name)
                    });
                    auto.add(&format!("clipInspector.label.{i}"), row.inner.rect, name);
                    if row.inner.clicked()
                        && i != a.label
                        && let Some(l) = Label::ALL.get(i)
                    {
                        cmds.push(("edit.label".into(), json!({"layers": a.targets, "label": l.name()})));
                    }
                }
            })
        });
        auto.add("clipInspector.label", r.response.rect, "Label");
        crate::a11y::name(&r.response, tr("Label"));
    });
}

/// Whether the Collapse Transformations / Continuously Rasterize switch applies: precomps, shape and text
/// layers, and vector footage (SVG, PDF, AI, EPS), which the renderer re-rasterizes at the layer's scale.
pub(crate) fn collapse_applies(layer: &Layer, project: &Project) -> bool {
    match &layer.source {
        effectcraft_engine::project::LayerSource::Comp { .. }
        | effectcraft_engine::project::LayerSource::Shape
        | effectcraft_engine::project::LayerSource::Text => true,
        effectcraft_engine::project::LayerSource::Footage { item } => {
            let kind = project.item(*item).map(|i| &i.kind);
            matches!(kind, Some(effectcraft_engine::project::ItemKind::Footage(f)) if effectcraft_engine::render::is_vector_footage(f))
        }
        _ => false,
    }
}
