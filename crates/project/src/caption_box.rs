//! The caption box: a fork-only subgroup `captionBox` of a layer's Layer Styles.
//!
//! A caption layer whose theme has a background box ([`crate::caption_theme::Background`]) or a
//! Box / Underline active word carries one; the caption sync writes it (and keys its `activeWord`
//! index at each spoken word, like the active-word selectors) and the renderer
//! (`effectcraft_render::caption_box`) draws rounded boxes from the laid-out, animated letters,
//! under the text. It is **not** a [`crate::styles::STYLES`] row: no menu, Layer Styles dialog row
//! or `layer.style.*` command offers it. Upstream builds open a project with it and draw nothing
//! for it (their style code skips subgroups it doesn't know).

use effectcraft_keyframe::Value;

use crate::Layer;
use crate::build::Ids;
use crate::props::{GroupKind, ParamUi, PropGroup, Property};
use crate::styles::{self, GlobalLight};

/// Match id of the group (inside `layerStyles`).
pub const GROUP: &str = "captionBox";
/// Its display name (the timeline shows it under Layer Styles).
pub const NAME: &str = "Caption Box";
/// The `kind` popup, in [`crate::caption_theme::BoxKind`] order.
pub const KINDS: &[&str] = &["None", "Lines", "Block", "Word"];
/// The `activeKind` popup: what the spoken word gets on top of the boxes.
pub const ACTIVE_KINDS: &[&str] = &["None", "Box", "Underline"];
/// `activeWord` meaning every word of the text (a single-word caption's).
pub const ALL_WORDS: f64 = -1.0;

/// `kind` values.
pub const KIND_NONE: u32 = 0;
pub const KIND_LINES: u32 = 1;
pub const KIND_BLOCK: u32 = 2;
pub const KIND_WORD: u32 = 3;
/// `activeKind` values.
pub const ACTIVE_NONE: u32 = 0;
pub const ACTIVE_BOX: u32 = 1;
pub const ACTIVE_UNDERLINE: u32 = 2;

fn slider(min: f64, max: f64, decimals: u8) -> ParamUi {
    ParamUi::Slider { min, max, slider_min: min, slider_max: max, decimals }
}
fn popup(opts: &[&str]) -> ParamUi {
    ParamUi::Popup { options: opts.iter().map(|s| s.to_string()).collect() }
}

/// The properties for emphasised words' boxes (`emphasisMask` holds bit `i` for word
/// `i`; files from before have none, and [`ensure`] adds them).
fn emphasis_props(ids: &mut Ids) -> Vec<Property> {
    vec![
        ids.prop("emphasisMask", "Emphasis Words", Value::Scalar(0.0)),
        ids.prop("emphasisColor", "Emphasis Box Color", Value::Color([0.0, 0.0, 0.0, 1.0])).with_ui(ParamUi::Color),
        ids.prop("emphasisOpacity", "Emphasis Box Opacity", Value::Scalar(60.0)).with_ui(slider(0.0, 100.0, 0)),
        ids.prop("emphasisPadding", "Emphasis Box Padding (em)", Value::Scalar(0.2)).with_ui(slider(0.0, 2.0, 2)),
        ids.prop("emphasisRadius", "Emphasis Box Corner Radius (em)", Value::Scalar(0.15)).with_ui(slider(0.0, 2.0, 2)),
    ]
}

/// A caption box group with no box (the sync fills it in).
pub fn group(ids: &mut Ids) -> PropGroup {
    let mut g = ids.group(GROUP, NAME);
    g.kind = GroupKind::Plain;
    let props: Vec<Property> = vec![
        ids.prop("kind", "Box", Value::Enum(KIND_NONE)).with_ui(popup(KINDS)),
        ids.prop("color", "Color", Value::Color([0.0, 0.0, 0.0, 1.0])).with_ui(ParamUi::Color),
        ids.prop("opacity", "Opacity", Value::Scalar(60.0)).with_ui(slider(0.0, 100.0, 0)),
        ids.prop("padding", "Padding (em)", Value::Scalar(0.2)).with_ui(slider(0.0, 2.0, 2)),
        ids.prop("radius", "Corner Radius (em)", Value::Scalar(0.15)).with_ui(slider(0.0, 2.0, 2)),
        ids.prop("offset", "Offset (em)", Value::Vec2([0.0, 0.0])),
        ids.prop("activeKind", "Active Word", Value::Enum(ACTIVE_NONE)).with_ui(popup(ACTIVE_KINDS)),
        ids.prop("activeColor", "Active Word Color", Value::Color([1.0, 0.85, 0.24, 1.0])).with_ui(ParamUi::Color),
        ids.prop("activeWord", "Active Word Index", Value::Scalar(0.0)),
    ];
    for p in props.into_iter().chain(emphasis_props(ids)) {
        g.children.push(p.into());
    }
    g
}

/// The layer's caption box group, when it has one.
pub fn get(layer: &Layer) -> Option<&PropGroup> {
    layer.layer_styles()?.sub(GROUP)
}

/// The layer's caption box group, added (with a Layer Styles group after Transform when there is
/// none) when missing.
pub fn ensure<'a>(layer: &'a mut Layer, ids: &mut Ids) -> Option<&'a mut PropGroup> {
    if layer.props.sub(styles::GROUP).is_none() {
        let g = styles::layer_styles(ids, &GlobalLight::default());
        let at = layer.props.children.iter().position(|c| c.match_id() == "transform").map(|i| i + 1).unwrap_or(layer.props.children.len());
        layer.props.children.insert(at, g.into());
    }
    let ls = layer.props.sub_mut(styles::GROUP)?;
    if ls.sub(GROUP).is_none() {
        let g = group(ids);
        ls.children.push(g.into());
    }
    // A box from before emphasis gets its properties.
    let g = ls.sub_mut(GROUP)?;
    for p in emphasis_props(ids) {
        if g.get(&p.match_id).is_none() {
            g.children.push(p.into());
        }
    }
    Some(g)
}

/// Take the caption box off `layer` (the Layer Styles group stays, as when the caption sync takes
/// its drop shadow off). Whether there was one.
pub fn remove(layer: &mut Layer) -> bool {
    let Some(ls) = layer.props.sub_mut(styles::GROUP) else { return false };
    let before = ls.children.len();
    ls.children.retain(|c| c.match_id() != GROUP);
    ls.children.len() != before
}
