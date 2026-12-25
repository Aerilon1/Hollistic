//! One material model. Every 3D layer's Material is edited as **Metallic** and
//! **Roughness** (with the shadow and light switches every layer has, and a primitive's own Base
//! Color and Emissive). A 3D primitive stores them (`materialOptions/metallic`, `/roughness`); a
//! footage, solid, text, shape or precomp layer keeps upstream's classic Material Options
//! (Ambient, Diffuse, Specular Intensity, Specular Shininess, Metal) and the two rows read and
//! write those through the mapping here: no new property, no project-format change, so an old
//! project renders as before.
//!
//! The mapping follows what the renderers do with the classic values:
//! - **Roughness** = 100 % − Specular Shininess: the Advanced 3D renderer's own card roughness
//!   (`render/src/three_d/adv/scene.rs` `card_material`).
//! - **Metallic** moves Specular Intensity from 50 % (a dielectric: the Advanced renderer's
//!   F0 0.04) to [`full_specular`] (a metal's reflectance: F0 0.9 in Advanced 3D; a strong,
//!   tinted Classic highlight), Diffuse to 0 (a metal has no diffuse light) and Metal (the
//!   classic highlight's tint by the layer colour) along with it. Diffuse keeps its brightness
//!   across Metallic edits ([`classic_for`]).
//!
//! Classic values the rows can't express (Specular Intensity below 50 %, Diffuse above the
//! brightness the metallic share leaves) read as the nearest row value; the rows never touch
//! Ambient or Light Transmission.

use effectcraft_time::Tick;

use crate::{Layer, LayerSource, Renderer, Value};

/// How a layer's Material is held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialKind {
    /// A 3D primitive: Metallic / Roughness / Base Color / Emissive are its own properties.
    Pbr,
    /// A footage, solid, text, shape or precomp layer: the classic properties, mapped.
    Classic,
    /// A 3D model layer: its file's materials (only the shadow and light switches).
    File,
    /// No Material Options (cameras, lights, nulls, a layer without the group).
    None,
}

/// The kind of `layer`'s Material.
pub fn kind(layer: &Layer) -> MaterialKind {
    let Some(g) = layer.props.sub("materialOptions") else { return MaterialKind::None };
    match layer.source {
        LayerSource::Primitive { .. } if g.get("metallic").is_some() => MaterialKind::Pbr,
        LayerSource::Primitive { .. } | LayerSource::Model { .. } => MaterialKind::File,
        _ if layer.source.is_av() && g.get("specularIntensity").is_some() => MaterialKind::Classic,
        _ => MaterialKind::None,
    }
}

/// The classic properties the Metallic / Roughness rows drive (match ids). The Properties panel
/// shows the two rows instead of these; the Timeline keeps them.
pub const MAPPED: [&str; 4] = ["diffuse", "specularIntensity", "specularShininess", "metal"];

/// Specular Intensity of a dielectric (Metallic 0 %): the classic default, F0 0.04 in Advanced 3D.
pub const DIELECTRIC_SPECULAR: f64 = 50.0;

/// Specular Intensity of a full metal (Metallic 100 %) under `renderer`: Advanced 3D's
/// F0 = 0.04 × Specular / 50 % reaches a metal's 0.9 at 1125 %; the Classic renderer has no
/// Fresnel (its highlight is Specular × the light), so a metal stops at 100 %.
pub fn full_specular(renderer: Renderer) -> f64 {
    match renderer {
        Renderer::Advanced3D => DIELECTRIC_SPECULAR * 0.9 / 0.04,
        Renderer::Classic3D => 100.0,
    }
}

/// Diffuse at Metallic 0 % when nothing else says (a preset, a layer that was fully metallic):
/// the full diffuse light, as a primitive gets.
pub const FULL_DIFFUSE: f64 = 100.0;

/// The classic values (percent), as the Timeline shows them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Classic {
    pub ambient: f64,
    pub diffuse: f64,
    pub specular: f64,
    pub shininess: f64,
    pub metal: f64,
}

impl Default for Classic {
    /// Upstream's defaults (`build::material_options`).
    fn default() -> Self {
        Classic { ambient: 100.0, diffuse: 50.0, specular: 50.0, shininess: 5.0, metal: 100.0 }
    }
}

impl Classic {
    /// Read through `value` (a match id → its value, e.g. at a time or with its expression);
    /// a property it doesn't give keeps the default.
    pub fn read_with(value: impl Fn(&str) -> Option<f64>) -> Classic {
        let d = Classic::default();
        let f = |m: &str, def: f64| value(m).filter(|v| v.is_finite()).unwrap_or(def);
        Classic {
            ambient: f("ambient", d.ambient),
            diffuse: f("diffuse", d.diffuse),
            specular: f("specularIntensity", d.specular),
            shininess: f("specularShininess", d.shininess),
            metal: f("metal", d.metal),
        }
    }

    /// `layer`'s keyframed values at layer time `lt` (no expression).
    pub fn of(layer: &Layer, lt: Tick) -> Classic {
        let g = layer.props.sub("materialOptions");
        Classic::read_with(|m| g.and_then(|g| g.get(m)).map(|p| p.value_at(lt).as_f64()))
    }

    /// Write the values that differ from `layer`'s at `lt` (a key at `lt` where a property is
    /// animated, as `prop.set` does). The match ids it wrote.
    pub fn write(&self, layer: &mut Layer, lt: Tick) -> Vec<&'static str> {
        let Some(g) = layer.props.sub_mut("materialOptions") else { return vec![] };
        let mut out = vec![];
        for (m, v) in [
            ("ambient", self.ambient),
            ("diffuse", self.diffuse),
            ("specularIntensity", self.specular),
            ("specularShininess", self.shininess),
            ("metal", self.metal),
        ] {
            let Some(p) = g.get_mut(m) else { continue };
            if !v.is_finite() || (p.value_at(lt).as_f64() - v).abs() < 1e-9 {
                continue;
            }
            p.set_value_at(lt, Value::Scalar(v));
            out.push(m);
        }
        out
    }
}

/// Metallic and Roughness, percent (0..100).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pbr {
    pub metallic: f64,
    pub roughness: f64,
}

fn share(metallic: f64) -> f64 {
    if metallic.is_finite() { (metallic / 100.0).clamp(0.0, 1.0) } else { 0.0 }
}

/// What the classic values `c` are as Metallic / Roughness under `renderer`.
pub fn pbr_of(c: &Classic, renderer: Renderer) -> Pbr {
    let span = full_specular(renderer) - DIELECTRIC_SPECULAR;
    let m = ((c.specular - DIELECTRIC_SPECULAR) / span).clamp(0.0, 1.0);
    let m = if m.is_finite() { m } else { 0.0 };
    let r = (100.0 - c.shininess).clamp(0.0, 100.0);
    Pbr { metallic: m * 100.0, roughness: if r.is_finite() { r } else { 100.0 } }
}

/// The classic values for `c` with `metallic` and / or `roughness` (percent) set under
/// `renderer`. Roughness sets only Specular Shininess. Metallic sets Specular Intensity and
/// Metal, and scales Diffuse by the dielectric share, keeping the brightness Diffuse had at the
/// old Metallic (a fully metallic layer gets [`FULL_DIFFUSE`] back). Ambient is untouched.
pub fn classic_for(c: &Classic, renderer: Renderer, metallic: Option<f64>, roughness: Option<f64>) -> Classic {
    let mut out = *c;
    if let Some(r) = roughness.filter(|r| r.is_finite()) {
        out.shininess = 100.0 - r.clamp(0.0, 100.0);
    }
    if let Some(m) = metallic.filter(|m| m.is_finite()) {
        let (old, new) = (share(pbr_of(c, renderer).metallic), share(m));
        let brightness = if old < 0.999 { c.diffuse / (1.0 - old) } else { FULL_DIFFUSE };
        out.diffuse = brightness * (1.0 - new);
        out.specular = DIELECTRIC_SPECULAR + new * (full_specular(renderer) - DIELECTRIC_SPECULAR);
        out.metal = new * 100.0;
    }
    out
}

/// A material preset: one click sets Metallic and Roughness (and, on a classic layer, a full
/// diffuse brightness and Ambient 100 %, so it shades as a primitive does).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    Matte,
    GlossyPlastic,
    BrushedMetal,
    Glass,
}

impl Preset {
    pub const ALL: [Preset; 4] = [Preset::Matte, Preset::GlossyPlastic, Preset::BrushedMetal, Preset::Glass];

    /// The id commands take.
    pub fn id(self) -> &'static str {
        match self {
            Preset::Matte => "matte",
            Preset::GlossyPlastic => "glossyPlastic",
            Preset::BrushedMetal => "brushedMetal",
            Preset::Glass => "glass",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Preset::Matte => "Matte",
            Preset::GlossyPlastic => "Glossy Plastic",
            Preset::BrushedMetal => "Brushed Metal",
            Preset::Glass => "Glass",
        }
    }

    /// By id or name (any case, spaces and dashes ignored).
    pub fn parse(s: &str) -> Option<Preset> {
        let key = |x: &str| x.chars().filter(|c| c.is_alphanumeric()).collect::<String>().to_ascii_lowercase();
        let want = key(s);
        Preset::ALL.into_iter().find(|p| key(p.id()) == want || key(p.name()) == want)
    }

    /// Metallic / Roughness (percent). Glass is a clear, very smooth dielectric: the shading
    /// of glass (sharp highlights, reflections in Advanced 3D); see-through needs the layer's
    /// Opacity.
    pub fn pbr(self) -> Pbr {
        let (metallic, roughness) = match self {
            Preset::Matte => (0.0, 90.0),
            Preset::GlossyPlastic => (0.0, 20.0),
            Preset::BrushedMetal => (100.0, 40.0),
            Preset::Glass => (0.0, 3.0),
        };
        Pbr { metallic, roughness }
    }

    /// The classic values of the preset under `renderer`: from a full-brightness dielectric, so
    /// two presets in a row land on the same values whatever was there before.
    pub fn classic(self, renderer: Renderer) -> Classic {
        let base = Classic { ambient: 100.0, diffuse: FULL_DIFFUSE, specular: DIELECTRIC_SPECULAR, shininess: 0.0, metal: 0.0 };
        let p = self.pbr();
        classic_for(&base, renderer, Some(p.metallic), Some(p.roughness))
    }
}
