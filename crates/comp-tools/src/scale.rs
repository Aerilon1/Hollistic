//! The maths of `comp.scale` (resize a composition and scale everything in it
//! with it, like After Effects' "Scale Composition" script) and `comp.upscale` (Composition ▸ Upscale
//! Composition to 4K…: `comp.scale` plus Interpret Footage ▸ AI Processing ▸ Upscale on the
//! footage it shows, in one undo step).
//!
//! The result is the script's: every unparented layer is parented to a 3D null at the comp's
//! top-left corner (0, 0, 0), the null is scaled by the factor, and the null is removed with its
//! transform baked into the layers. So, for a uniform factor `s`:
//!
//! - unparented layers: Position (values, keyframes, spatial tangents, temporal ease speeds;
//!   z too; separated X/Y/Z dimensions as well) × `s`, Scale % × `s` (all three dimensions);
//!   cameras and lights: Position and Point of Interest × `s` (they have no Scale);
//! - parented layers: unchanged (the parent's scale carries them; scaling them too would scale
//!   them twice) — except children of cameras and lights, which have no Scale to carry them:
//!   they get the unparented treatment (without the centring offset);
//! - Anchor Point, masks (vertices, feather, expansion), effect parameters, paint,
//!   text and shape contents: unchanged — they are in the layer's own space, which the layer's
//!   Scale now enlarges (an anchor scaled as well would be scaled twice); except an adjustment
//!   layer's effects, which work on the comp below in comp pixels: their point and path
//!   parameters move with the content and their pixel sizes × `s` (effect parameters carry no
//!   unit: the common blur, glow and shadow sizes are listed in `PIXEL_SIZES`); and text and
//!   shape layers' effect points, which are measured from the corner of a comp-sized rectangle
//!   centred on the layer: they move by half the comp's growth;
//! - every camera's Zoom (the script's other step), and — beyond the script, so depth of field and
//!   light falloff keep their look — Focus Distance and Aperture, and the lights' Radius,
//!   Falloff Distance and Shadow Diffusion × `s`;
//! - shape layers get Continuously Rasterize (they are drawn at their on-screen size, sharp, as
//!   text layers always are); guides × `s`; work area, markers, timing and expressions are not
//!   changed (expressions on changed properties are reported: numbers in them, a `wiggle`
//!   amplitude for example, are in the old pixels);
//! - caption layers are left to Auto Captions, which lays them out again for the new size.
//!
//! A new size of another aspect (1440×1080 → 3840×2160) can't be one non-uniform scale (rotated
//! layers would skew): the factor is the one that fits the old frame inside the new one
//! (`fit: contain`, the default; `cover` fills it and crops) and the content is centred (the
//! layers move by the margin, like Composition Settings' centre anchor).
//!
//! `recursive`: precomps shown in the comp are scaled too (each once, by the same factor,
//! keeping their aspect), so their layers render at the new size instead of being enlarged from
//! the old one. A precomp layer whose source was scaled keeps its Scale (its source is bigger
//! already) and gets its Anchor Point, masks, effect point, path and pixel-size parameters and
//! Layer Style distances and sizes × `s` (its layer space is `s` times
//! larger); its children get the treatment of unparented layers.
//! A precomp that a comp outside the scaled ones also uses is not scaled (that comp would change
//! too); it is reported as skipped.

use std::collections::{BTreeSet, HashMap, HashSet};

use effectcraft_keyframe::{Keyframe, Value as KValue};
use effectcraft_project::{Comp, FootageKind, GroupKind, ItemId, ItemKind, Layer, LayerId, LayerSource, Node, ParamUi, Project, PropGroup, Property};

/// How a new size of another aspect is reached with one uniform factor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Fit {
    /// The old frame fits inside the new one (bars at two sides).
    #[default]
    Contain,
    /// The old frame covers the new one (cropped at two sides).
    Cover,
}

/// What [`scale_comp`] did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scaled {
    pub factor: f64,
    pub width: u32,
    pub height: u32,
    /// Every comp resized: the comp itself first, then the precomps (`recursive`).
    pub comps: Vec<ItemId>,
    /// Precomps not scaled because a comp outside the scaled ones uses them.
    pub skipped: Vec<ItemId>,
    pub warnings: Vec<String>,
}

const MIN_SIDE: u32 = 4;
const MAX_SIDE: u32 = 30_000;

/// The uniform factor and the centring offset for `old` → `new` with `fit`.
pub fn factor_for(old: (u32, u32), new: (u32, u32), fit: Fit) -> (f64, [f64; 2]) {
    let (ow, oh) = (old.0.max(1) as f64, old.1.max(1) as f64);
    let (nw, nh) = (new.0 as f64, new.1 as f64);
    let (sx, sy) = (nw / ow, nh / oh);
    let s = match fit {
        Fit::Contain => sx.min(sy),
        Fit::Cover => sx.max(sy),
    };
    (s, [(nw - ow * s) / 2.0, (nh - oh * s) / 2.0])
}

/// `v` × `m` + `off` (components that exist), for points; `m` alone for scalars/sizes.
fn affine(v: &mut KValue, m: f64, off: [f64; 3]) {
    match v {
        KValue::Scalar(x) => *x = *x * m + off[0],
        KValue::Vec2(x) => {
            x[0] = x[0] * m + off[0];
            x[1] = x[1] * m + off[1];
        }
        KValue::Vec3(x) => {
            for (c, o) in x.iter_mut().zip(off) {
                *c = *c * m + o;
            }
        }
        KValue::Path(p) => {
            for q in &mut p.vertices {
                q[0] = q[0] * m + off[0];
                q[1] = q[1] * m + off[1];
            }
            for t in p.in_tangents.iter_mut().chain(p.out_tangents.iter_mut()) {
                t[0] *= m;
                t[1] *= m;
            }
            for f in &mut p.feather {
                f.radius *= m;
            }
        }
        _ => {}
    }
}

/// Scale a property: the value and every key (`off` added to values; spatial tangents and
/// temporal ease speeds × `m`, so the motion keeps its timing and path shape). Returns whether
/// it has an enabled expression (left as it is).
fn scale_prop(p: &mut Property, m: f64, off: [f64; 3]) -> bool {
    if (m - 1.0).abs() < 1e-12 && off == [0.0; 3] {
        return false;
    }
    affine(&mut p.value, m, off);
    for k in &mut p.keys {
        scale_key(k, m, off);
    }
    p.has_expression()
}

fn scale_key(k: &mut Keyframe, m: f64, off: [f64; 3]) {
    affine(&mut k.value, m, off);
    for t in k.spatial_in.iter_mut().chain(k.spatial_out.iter_mut()) {
        *t *= m;
    }
    for e in k.in_ease.iter_mut().chain(k.out_ease.iter_mut()) {
        e.speed *= m;
    }
}

/// The comps `cid` shows through precomp layers, transitively (not `cid`).
fn nested(p: &Project, cid: ItemId) -> BTreeSet<ItemId> {
    let mut seen = BTreeSet::new();
    let mut todo = vec![cid];
    while let Some(c) = todo.pop() {
        let Some(comp) = p.comp(c) else { continue };
        for l in &comp.layers {
            if let LayerSource::Comp { item } = l.source
                && item != cid
                && p.comp(item).is_some()
                && seen.insert(item)
            {
                todo.push(item);
            }
        }
    }
    seen
}

/// The comps `cid` and its precomps that can be scaled together: a precomp also used by a comp
/// outside the set is left out (with everything only it shows). Returns (scaled precomps,
/// skipped precomps).
fn scalable_nested(p: &Project, cid: ItemId) -> (BTreeSet<ItemId>, Vec<ItemId>) {
    let all = nested(p, cid);
    let mut set = all.clone();
    loop {
        let users: Vec<(ItemId, ItemId)> = p
            .comps()
            .flat_map(|(id, c)| {
                c.layers.iter().filter_map(move |l| match l.source {
                    LayerSource::Comp { item } => Some((*id, item)),
                    _ => None,
                })
            })
            .collect();
        let out: Vec<ItemId> = set.iter().copied().filter(|n| users.iter().any(|(user, used)| used == n && *user != cid && !set.contains(user))).collect();
        if out.is_empty() {
            break;
        }
        for n in out {
            set.remove(&n);
        }
    }
    let skipped = all.difference(&set).copied().collect();
    (set, skipped)
}

/// Effect parameters that are pixel sizes although their UI is a plain
/// slider (effect parameters carry no unit): the common blurs, glows and shadows. They grow with
/// a layer space or a comp that grew (precomp layers whose source was scaled, adjustment layers).
pub const PIXEL_SIZES: &[(&str, &str)] = &[
    ("ec.blur.gaussian", "blurriness"),
    ("ec.blur.fastbox", "radius"),
    ("ec.blur.directional", "length"),
    ("ec.blur.unsharp", "radius"),
    ("ec.blur.cameralens", "blurRadius"),
    ("ec.stylize.glow", "radius"),
    ("ec.perspective.dropshadow", "distance"),
    ("ec.perspective.dropshadow", "softness"),
];

/// Layer Style measures in layer pixels (sliders): Drop Shadow / Inner Shadow
/// / Satin Distance, every style's Size, Bevel and Emboss Soften.
const STYLE_PIXELS: &[&str] = &["distance", "size", "soften"];

/// The effect-space measures of an `effects` group: points and paths × `m` + `off`, and with
/// `sizes` pixel sizes × `m`. Returns how many changed properties have expressions.
fn scale_effects(fx: &mut PropGroup, m: f64, off: [f64; 3], sizes: bool) -> usize {
    let mut exprs = 0;
    for node in &mut fx.children {
        let Node::Group(g) = node else { continue };
        let effect = match &g.kind {
            GroupKind::Effect { effect } => effect.clone(),
            _ => String::new(),
        };
        g.walk_mut(&mut |p| {
            let changed = match p.ui {
                ParamUi::Point | ParamUi::Point3 | ParamUi::Path => scale_prop(p, m, off),
                ParamUi::Pixels if sizes => scale_prop(p, m, [0.0; 3]),
                ParamUi::Slider { .. } if sizes && PIXEL_SIZES.contains(&(effect.as_str(), p.match_id.as_str())) => scale_prop(p, m, [0.0; 3]),
                _ => false,
            };
            if changed {
                exprs += 1;
            }
        });
    }
    exprs
}

/// Scale the layer-space measures of a layer whose space grew by `k` (a precomp layer whose
/// source was scaled): points, pixel sizes and paths in its masks, effects and layer styles (an
/// adjustment layer's effects work in comp pixels: [`scale_comp`] scales them with the comp).
fn scale_layer_space(l: &mut Layer, k: f64) -> usize {
    let mut exprs = 0;
    let adjustment = l.switches.adjustment;
    if let Some(m) = l.props.sub_mut("masks") {
        m.walk_mut(&mut |p| {
            if matches!(p.ui, ParamUi::Point | ParamUi::Point3 | ParamUi::Pixels | ParamUi::Path) && scale_prop(p, k, [0.0; 3]) {
                exprs += 1;
            }
        });
    }
    if !adjustment && let Some(fx) = l.props.sub_mut("effects") {
        exprs += scale_effects(fx, k, [0.0; 3], true);
    }
    if let Some(st) = l.props.sub_mut(effectcraft_project::styles::GROUP) {
        st.walk_mut(&mut |p| {
            let px = match p.ui {
                ParamUi::Point | ParamUi::Point3 | ParamUi::Pixels | ParamUi::Path => true,
                ParamUi::Slider { .. } => STYLE_PIXELS.contains(&p.match_id.as_str()),
                _ => false,
            };
            if px && scale_prop(p, k, [0.0; 3]) {
                exprs += 1;
            }
        });
    }
    exprs
}

/// The factor of the space a layer's children live in: the layer's own
/// (`own`), except for cameras and lights, which have no Scale to carry the comp's growth: their
/// children live in their parent's space (`s` for an unparented camera).
fn child_space(c: &Comp, own: &HashMap<LayerId, f64>, s: f64, id: LayerId) -> f64 {
    let mut cur = id;
    for _ in 0..64 {
        let Some(l) = c.layer(cur) else { return 1.0 };
        if !(l.is_camera() || l.is_light()) {
            return own.get(&cur).copied().unwrap_or(1.0);
        }
        match l.parent {
            None => return s,
            Some(p) => cur = p,
        }
    }
    1.0
}

/// Why [`scale_comp`] did nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleError {
    /// The composition isn't in the project.
    NoComp,
    /// The new size gives no usable scale factor.
    NoFactor,
}

/// Resize comp `cid` to `size` and scale its contents (see the module docs). Changes `p` only;
/// the caller makes it one undo step.
pub fn scale_comp(p: &mut Project, cid: ItemId, size: (u32, u32), fit: Fit, recursive: bool) -> Result<Scaled, ScaleError> {
    let c = p.comp(cid).ok_or(ScaleError::NoComp)?;
    let (w, h) = (size.0.clamp(MIN_SIDE, MAX_SIDE), size.1.clamp(MIN_SIDE, MAX_SIDE));
    let (s, off) = factor_for((c.width, c.height), (w, h), fit);
    if !s.is_finite() || s <= 0.0 {
        return Err(ScaleError::NoFactor);
    }
    let (nested, skipped) = if recursive { scalable_nested(p, cid) } else { (BTreeSet::new(), vec![]) };
    let mut out = Scaled { factor: s, width: w, height: h, comps: vec![cid], skipped, warnings: vec![] };
    out.comps.extend(nested.iter().copied());
    let mut exprs = 0usize;
    let mut soft_precomps = 0usize;
    let mut default_camera_3d = false;
    for &id in &out.comps {
        let top = id == cid;
        let Some(c) = p.comp(id) else { continue };
        let (nw, nh) = if top {
            (w, h)
        } else {
            (((c.width as f64 * s).round() as u32).clamp(MIN_SIDE, MAX_SIDE), ((c.height as f64 * s).round() as u32).clamp(MIN_SIDE, MAX_SIDE))
        };
        let off = if top { off } else { [0.0; 2] };
        let off3 = [off[0], off[1], 0.0];
        // A text or shape layer's effect space is a comp-sized rectangle
        // centred on the layer (`effect_bounds`): its corner moves with the comp size, so the
        // layer's effect points move by half the growth to stay on the content.
        let comp_sized: HashSet<LayerId> =
            c.layers.iter().filter(|l| !l.switches.adjustment && effectcraft_render::source_size(p, l).0 == 0).map(|l| l.id).collect();
        let fx_shift = [(nw as f64 - c.width as f64) / 2.0, (nh as f64 - c.height as f64) / 2.0, 0.0];
        let Some(c) = p.comp_mut(id) else { continue };
        c.width = nw;
        c.height = nh;
        for g in &mut c.guides {
            g.position = g.position * s + if g.vertical { off[0] } else { off[1] };
        }
        // Each layer's own space factor (k_L: s for a precomp layer whose source was scaled).
        let k_self: HashMap<LayerId, f64> =
            c.layers.iter().map(|l| (l.id, if matches!(l.source, LayerSource::Comp { item } if nested.contains(&item)) { s } else { 1.0 })).collect();
        // The factor of the space each layer's children live in (cameras and
        // lights: their parent's).
        let k_space: HashMap<LayerId, f64> = c.layers.iter().map(|l| (l.id, child_space(c, &k_self, s, l.id))).collect();
        let has_camera = c.layers.iter().any(|l| l.is_camera());
        if !has_camera && off != [0.0; 2] && c.layers.iter().any(|l| l.is_3d()) {
            default_camera_3d = true;
        }
        for l in &mut c.layers {
            if l.caption.is_some() {
                continue;
            }
            let k_l = k_self.get(&l.id).copied().unwrap_or(1.0);
            // The factor of the space the layer's transform lives in, and its offset.
            let (k_q, o) = match l.parent {
                None => (s, off3),
                Some(par) => (k_space.get(&par).copied().unwrap_or(1.0), [0.0; 3]),
            };
            if matches!(l.source, LayerSource::Comp { .. }) && k_l == 1.0 && s > 1.0 && !l.switches.collapse {
                soft_precomps += 1;
            }
            if let Some(tr) = l.props.sub_mut("transform") {
                for (id, m, off) in [
                    ("position", k_q, o),
                    ("poi", k_q, o),
                    ("positionX", k_q, [o[0], 0.0, 0.0]),
                    ("positionY", k_q, [o[1], 0.0, 0.0]),
                    ("positionZ", k_q, [0.0; 3]),
                    ("scale", k_q / k_l, [0.0; 3]),
                    ("anchor", k_l, [0.0; 3]),
                ] {
                    // While separated, the combined Position is ignored: it is scaled all the
                    // same, so joining the dimensions again shows the scaled place.
                    if let Some(pr) = tr.get_mut(id)
                        && scale_prop(pr, m, off)
                    {
                        exprs += 1;
                    }
                }
            }
            if k_l != 1.0 {
                exprs += scale_layer_space(l, k_l);
            }
            // An adjustment layer's effects work on the comp below, in comp pixels: their
            // points and paths move with the content and their pixel sizes grow with the comp.
            if l.switches.adjustment
                && let Some(fx) = l.props.sub_mut("effects")
            {
                exprs += scale_effects(fx, s, off3, true);
            }
            if comp_sized.contains(&l.id)
                && fx_shift != [0.0; 3]
                && let Some(fx) = l.props.sub_mut("effects")
            {
                exprs += scale_effects(fx, 1.0, fx_shift, false);
            }
            // Views and light reach scale with the scene (every camera and light of the comp).
            for path in [
                "cameraOptions/zoom",
                "cameraOptions/focusDistance",
                "cameraOptions/aperture",
                "lightOptions/radius",
                "lightOptions/falloffDistance",
                "lightOptions/shadowDiffusion",
            ] {
                if let Some(pr) = l.props.prop_mut(path)
                    && scale_prop(pr, s, [0.0; 3])
                {
                    exprs += 1;
                }
            }
            if matches!(l.source, LayerSource::Shape) && s > 1.0 {
                l.switches.collapse = true;
            }
        }
    }
    if exprs > 0 {
        out.warnings.push(format!(
            "{exprs} scaled propert{} have expressions, left as they are (numbers in them are in the old pixels)",
            if exprs == 1 { "y" } else { "ies" }
        ));
    }
    if soft_precomps > 0 {
        out.warnings.push(format!(
            "{soft_precomps} precomp layer{} render their comps at the old size and are enlarged (scale the precomps too: recursive)",
            if soft_precomps == 1 { "" } else { "s" }
        ));
    }
    if !out.skipped.is_empty() {
        out.warnings.push(format!("{} precomp(s) also used by other comps were not scaled", out.skipped.len()));
    }
    if default_camera_3d {
        out.warnings.push("3D layers without a camera: the default camera follows the new comp width, so depth looks slightly different".into());
    }
    Ok(out)
}

// ---------------------------------------------------------------- Upscale Composition to 4K

/// Footage the AI upscaler can run on (pixels; not vector footage, which is drawn sharp at any
/// size anyway; nor a baked depth map, which is data for effects, not a picture).
fn upscalable(p: &Project, item: ItemId) -> bool {
    matches!(p.item(item).map(|x| &x.kind), Some(ItemKind::Footage(f)) if f.has_video && matches!(f.kind, FootageKind::Video | FootageKind::Sequence | FootageKind::Still) && !effectcraft_render::is_vector_footage(f) && f.depth_bake.is_none())
}

/// The footage items the layers of `comps` show (each once, in order).
pub fn footage_in(p: &Project, comps: &[ItemId]) -> Vec<ItemId> {
    let mut seen = HashSet::new();
    let mut v = vec![];
    for c in comps.iter().filter_map(|id| p.comp(*id)) {
        for l in &c.layers {
            if let LayerSource::Footage { item } = l.source
                && upscalable(p, item)
                && seen.insert(item)
            {
                v.push(item);
            }
        }
    }
    v
}

/// The AI factor for a comp factor: 2 up to 2×, else 4.
pub fn ai_factor_for(s: f64) -> u8 {
    if s <= 2.0 + 1e-6 { 2 } else { 4 }
}
