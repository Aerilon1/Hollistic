//! Radiant Glow (`ec.stylize.radiantglow`): a wide, layered glow.
//!
//! A normal glow is one blur. This one is a sum of blurs of doubling radius (the levels of an
//! image pyramid, [`crate::pyramid`]), weighted so the light falls off like a power law
//! (≈ 1 / r^p) the way scatter in a lens or haze does: bright things throw soft light far into
//! the frame while the core stays tight, and the cost hardly depends on the radius.
//!
//! The steps (the GPU kernels `rg_*` in `effectcraft-gpu` `shaders/fx_sig_glow.wgsl` do the same
//! arithmetic in the same order; this CPU render is their oracle):
//!
//! 1. **Pad** ([`pad_px`]): with Pad Edges ▸ To Comp Size the buffer grows by the radius, capped
//!    by the layer's diagonal and by a pixel budget (a 4000 px radius on a 4K layer must not
//!    allocate a 4 GB image); never on adjustment layers.
//! 2. **Glow source**, per texel, folded into the first downsample: the pixel is decoded to
//!    linear light (the project's working space, unless Linearize Working Space already made it
//!    linear), then Highlights keeps what is above Threshold with a soft Knee (measured on the
//!    *unpremultiplied* colour, so a soft edge doesn't hide its highlights), Whole Layer keeps
//!    everything, Layer Matte keeps this layer's colour where the matte layer is opaque; Tint
//!    replaces the colour by the source's luma × the tint.
//! 3. **Down**: the pyramid's levels 1..n, the first Karis-weighted (no fireflies).
//! 4. **Up**: `U_n = W_n·L_n`, `U_k = W_k·L_k + tent(U_k+1)` with per-channel weights
//!    ([`Plan::weights`]) and tent taps stretched by Aspect / Angle ([`Tent`], anamorphic
//!    streaks).
//! 5. **Composite**, while writing the last upsample: the glow (`tent(U_1)` plus the level-0
//!    term [`Plan::w0`], the glow source itself, which only Half / Quarter previews weigh) is
//!    added (Add), screened (Screen) or shown alone (Glow Only); with Alpha ▸ Extend the halo
//!    reaches over transparency (`a' = a + luma(glow)·(1 − a)`); an optional soft shoulder
//!    (Roll-off) keeps highlights from clipping harshly; then the colour is encoded back.
//!
//! **Weights.** Level `k` at buffer scale `s` blurs about `2^k / s` layer pixels: octave
//! `x = k − log2 s`. Octave `x` weighs `2^(x·(2 − p))` (equal energy per octave at `p = 2`) ×
//! the radius mask (octaves up to `log2 radius`, the next one by its fraction, so Radius animates
//! smoothly). Red's and blue's octaves are shifted by ± Chromatic Spread. Each channel's weights
//! are normalised to `Amount × 2^Exposure`, so the glow adds exactly that much of the source's
//! light, whatever the radius or preview scale.

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use effectcraft_raster::{Image, Px};

use crate::pyramid::{self, bilerp, level_sizes, ratio};
use crate::util::gen_image;
use crate::{Buf, EffectCtx, EffectSpec, Params, col, num, p, popup, slider};

pub const ID: &str = "ec.stylize.radiantglow";

/// The matte layer parameter (Source ▸ Layer Matte).
pub const MATTE_LAYER: &str = "advanced/matteLayer";

// Popups: append-only from the first release (`radiant_glow_popups_are_append_only`).
pub const COLORS: [&str; 2] = ["Source", "Tint"];
pub const SOURCES: [&str; 3] = ["Highlights", "Whole Layer", "Layer Matte"];
pub const COMPOSITES: [&str; 3] = ["Add", "Screen", "Glow Only"];
pub const PAD_EDGES: [&str; 2] = ["To Comp Size", "None"];
pub const ALPHAS: [&str; 2] = ["Extend", "Keep"];

/// Source modes ([`Plan::mode`]).
pub const SOURCE_HIGHLIGHTS: u32 = 0;
pub const SOURCE_WHOLE: u32 = 1;
pub const SOURCE_MATTE: u32 = 2;

/// Alpha below which a pixel has no colour of its own.
pub const EPS_A: f32 = 1e-6;
/// The padded buffer's largest area (buffer pixels). With the input, the output and the levels
/// a 4K layer at any radius stays well under 1 GB of GPU memory.
pub const PAD_BUDGET_PX: f64 = 16_000_000.0;
/// The largest side a padded buffer may reach (the GPU's texture limit).
pub const MAX_SIDE: f64 = 16384.0;
/// 1 / 2.4, the same `f32` on both sides.
pub const INV_GAMMA: f32 = 0.416_666_66;

pub fn specs() -> Vec<EffectSpec> {
    vec![EffectSpec {
        id: ID,
        name: "Radiant Glow",
        category: "Stylize",
        params: vec![
            p("amount", "Amount", num(100.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
            p("exposure", "Exposure", num(0.0), slider(-10.0, 10.0, -4.0, 4.0, 2)),
            p("radius", "Radius", num(150.0), slider(0.0, 4000.0, 0.0, 4000.0, 1)),
            p("threshold", "Threshold", num(0.8), slider(0.0, 100.0, 0.0, 4.0, 2)),
            p("knee", "Knee", num(0.5), slider(0.0, 1.0, 0.0, 1.0, 2)),
            p("falloff", "Falloff", num(40.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
            p("color", "Color", Value::Enum(0), popup(&COLORS)),
            p("tint", "Tint", col(1.0, 0.78, 0.5), ParamUi::Color),
            p("advanced/source", "Source", Value::Enum(0), popup(&SOURCES)),
            p(MATTE_LAYER, "Matte Layer", Value::Layer(None), ParamUi::Layer),
            p("advanced/chromaticSpread", "Chromatic Spread", num(0.0), slider(-4.0, 4.0, -1.0, 1.0, 2)),
            p("advanced/aspect", "Aspect", num(1.0), slider(0.1, 10.0, 0.25, 4.0, 2)),
            p("advanced/angle", "Angle", num(0.0), ParamUi::Angle),
            p("advanced/composite", "Composite", Value::Enum(0), popup(&COMPOSITES)),
            p("advanced/rollOff", "Roll-off", num(0.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
            p("advanced/padEdges", "Pad Edges", Value::Enum(0), popup(&PAD_EDGES)),
            p("advanced/alpha", "Alpha", Value::Enum(0), popup(&ALPHAS)),
        ],
        render,
        gpu: true,
        float: true,
    }]
}

/// Effect Controls hides the controls that do nothing with the current switches
/// (`catalog::param_shown`): Tint only with Color ▸ Tint, Threshold / Knee only with Source ▸
/// Highlights, the matte layer only with Source ▸ Layer Matte.
pub fn shown(param: &str, e: &dyn Fn(&str) -> u32) -> bool {
    match param {
        "tint" => e("color") == 1,
        "threshold" | "knee" => e("advanced/source") == SOURCE_HIGHLIGHTS,
        MATTE_LAYER => e("advanced/source") == SOURCE_MATTE,
        _ => true,
    }
}

// ---------------------------------------------------------------- plan (shared with the GPU)

/// Room for the glow: buffer pixels to pad on every side of a `w` × `h` buffer at `scale`.
/// `min(radius, layer diagonal) · scale` with Pad Edges ▸ To Comp Size, capped so the padded
/// buffer stays within [`PAD_BUDGET_PX`] and [`MAX_SIDE`]; 0 with None and on adjustment layers.
pub fn pad_px(ctx: &EffectCtx, scale: f64, w: u32, h: u32) -> u32 {
    if ctx.adjustment || ctx.params.e("advanced/padEdges") != 0 || w == 0 || h == 0 {
        return 0;
    }
    let r = ctx.params.f("radius").max(0.0);
    let diag = ctx.layer_size[0].hypot(ctx.layer_size[1]);
    let want = r.min(diag) * scale;
    if !want.is_finite() || want <= 0.0 {
        return 0;
    }
    let (w, h) = (w as f64, h as f64);
    // (w + 2d)(h + 2d) ≤ B: 4d² + 2(w + h)d + wh − B ≤ 0.
    let b = 2.0 * (w + h);
    let budget = (-b + (b * b - 16.0 * (w * h - PAD_BUDGET_PX)).max(0.0).sqrt()) / 8.0;
    let side = (MAX_SIDE - w.max(h)) / 2.0;
    want.min(budget).min(side).max(0.0).floor() as u32
}

/// Everything the CPU render and the GPU kernels share for one buffer (see the module docs).
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// `Amount × 2^Exposure × the radius ramp`: 0 = the effect only pads.
    pub gain: f32,
    /// Pyramid levels to build (≤ what the buffer has).
    pub levels: usize,
    /// Per-channel weight of level `k` at `weights[k − 1]` (RGBA; alpha uses green's).
    pub weights: Vec<[f32; 4]>,
    /// Weight of the glow source itself (level 0; non-zero only below full resolution or with
    /// a chromatic spread that reaches below the first octave).
    pub w0: [f32; 4],
    /// The up-sample taps (Aspect / Angle).
    pub tent: Tent,
    /// Transfer curve of the buffer: 0 linear, 1 sRGB, 2 gamma 2.4.
    pub curve: u32,
    /// Source popup ([`SOURCE_HIGHLIGHTS`], [`SOURCE_WHOLE`], [`SOURCE_MATTE`]).
    pub source: u32,
    pub threshold: f32,
    /// Knee width: `threshold · knee + 1e-5`.
    pub knee: f32,
    /// Linear tint (Color ▸ Tint).
    pub tint: Option<[f32; 3]>,
    /// Composite popup (0 Add, 1 Screen, 2 Glow Only).
    pub composite: u32,
    /// Roll-off, 0..1.
    pub roll: f32,
    pub keep_alpha: bool,
}

impl Plan {
    /// The glow source mode of the prepass: Highlights or Whole Layer (Layer Matte multiplies
    /// the matte in first, then takes the whole layer).
    pub fn mode(&self) -> u32 {
        if self.source == SOURCE_HIGHLIGHTS { SOURCE_HIGHLIGHTS } else { SOURCE_WHOLE }
    }
}

/// The transfer curve of the effect's pixels: linear when Linearize Working Space is on, else
/// the working space's (unmanaged = sRGB; HDR encodings, never a working space, as gamma 2.4).
pub fn curve(ctx: &EffectCtx) -> u32 {
    use effectcraft_color::space::Curve;
    if ctx.env.working_linear {
        return 0;
    }
    match ctx.env.working_space.unwrap_or(effectcraft_color::ColorSpace::Srgb).curve() {
        Curve::Linear => 0,
        Curve::Srgb => 1,
        _ => 2,
    }
}

/// The power `p` of the falloff: Tight (0) = 3.0 … Atmospheric (100) = 0.6.
pub fn falloff_power(falloff: f64) -> f64 {
    3.0 - 2.4 * (falloff / 100.0).clamp(0.0, 1.0)
}

/// The weight of octave `x` (see the module docs) for radius octave `l = log2 radius`.
fn octave_weight(x: f64, l: f64, p: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    (x * (2.0 - p)).exp2() * x.min(1.0) * (l + 1.0 - x).clamp(0.0, 1.0)
}

/// The up-sample taps: 3 across the long axis (offsets −1, 0, 1, weights ¼ ½ ¼) × `2n + 1`
/// along it (offsets `j·step`, weights `(n + 1 − |j|) / (n + 1)²`, a triangle). Aspect 1 is
/// the plain 3 × 3 tent (`n = 1`, step 1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tent {
    /// The long axis × the step (texels of the smaller level).
    pub along: [f32; 2],
    /// The short axis (unit).
    pub across: [f32; 2],
    pub n: u32,
    /// `1 / (n + 1)²`.
    pub inv: f32,
}

/// Most taps on each side of the long axis (Aspect 10).
pub const MAX_TENT_N: u32 = 32;

/// How much longer the long axis's taps reach than the short axis's for an effective glow
/// `aspect` times as wide as it is tall. The down filter (isotropic) and the bilinear
/// interpolation blur both axes alike, so the up taps alone must stretch further than
/// `aspect`: per level the down chain adds about 0.44 texel², the interpolation 0.19 and the
/// tent 0.5 · s² (variances in texels of the smaller level).
pub fn tap_stretch(aspect: f64) -> f64 {
    let a = if aspect.is_finite() { aspect.clamp(0.1, 10.0) } else { 1.0 };
    let a = a.max(1.0 / a);
    ((1.13 * a * a - 0.63) / 0.5).max(1.0).sqrt()
}

/// The taps for Aspect / Angle: the long axis along `angle_deg` (below 1 the long axis turns
/// across it).
pub fn tent_shape(aspect: f64, angle_deg: f64) -> Tent {
    let s = tap_stretch(aspect);
    let a = if aspect.is_finite() { aspect.clamp(0.1, 10.0) } else { 1.0 };
    let mut t = if angle_deg.is_finite() { angle_deg.to_radians() } else { 0.0 };
    if a < 1.0 {
        t += std::f64::consts::FRAC_PI_2;
    }
    let (sn, cs) = t.sin_cos();
    // A triangle of 2n + 1 taps with the tent's variance 0.5 · s²: n(n + 2) / 6 · step² = s² / 2.
    let n = if s <= 1.0 + 1e-9 { 1 } else { ((1.5 * (s - 1.0)).ceil() as u32 + 1).min(MAX_TENT_N) };
    let nf = n as f64;
    let step = (3.0 * s * s / (nf * (nf + 2.0))).sqrt();
    Tent { along: [(cs * step) as f32, (sn * step) as f32], across: [(-sn) as f32, cs as f32], n, inv: (1.0 / ((nf + 1.0) * (nf + 1.0))) as f32 }
}

/// The plan for a `w` × `h` buffer (already padded) at `scale`.
pub fn plan(ctx: &EffectCtx, scale: f64, w: u32, h: u32) -> Plan {
    plan_from(ctx.params, curve(ctx), scale, w, h)
}

/// [`plan`] from the parameters and the buffer's transfer curve.
pub fn plan_from(pr: &Params, curve: u32, scale: f64, w: u32, h: u32) -> Plan {
    let amount = (pr.f("amount") / 100.0).clamp(0.0, 1.0);
    let exposure = pr.f("exposure").clamp(-20.0, 20.0);
    let radius = pr.f("radius").max(0.0);
    let l = if radius.is_finite() { radius.max(1.0).log2() } else { 0.0 };
    let ramp = l.clamp(0.0, 1.0);
    let gain = amount * exposure.exp2() * ramp;
    let o = if scale.is_finite() && scale > 0.0 { -scale.log2() } else { 0.0 };
    let p = falloff_power(pr.f("falloff"));
    let spread = pr.f("advanced/chromaticSpread");
    let spread = if spread.is_finite() { spread.clamp(-4.0, 4.0) } else { 0.0 };
    // Red's octaves shift out by the spread, blue's in; alpha follows green.
    let shift = [spread, 0.0, -spread, 0.0];
    let g = |c: usize, x: f64| octave_weight(x - shift[c], l, p);

    let available = level_sizes(w, h, pyramid::MAX_LEVELS).len();
    let raw: Vec<[f64; 4]> = (1..=available).map(|k| std::array::from_fn(|c| g(c, k as f64 + o))).collect();
    let levels = raw.iter().rposition(|w| w.iter().any(|v| *v > 0.0)).map_or(0, |i| i + 1);
    let raw0: [f64; 4] = std::array::from_fn(|c| (0..64).map(|j| g(c, o - j as f64)).sum());
    let mut weights = vec![[0.0f32; 4]; levels];
    let mut w0 = [0.0f32; 4];
    for c in 0..4 {
        let sum = raw0[c] + raw[..levels].iter().map(|w| w[c]).sum::<f64>();
        let norm = if sum > 1e-12 && gain > 0.0 { gain / sum } else { 0.0 };
        w0[c] = (raw0[c] * norm) as f32;
        for (k, w) in weights.iter_mut().enumerate() {
            w[c] = (raw[k][c] * norm) as f32;
        }
    }

    let tint = (pr.e("color") == 1).then(|| {
        let t = pr.color("tint");
        [decode(curve, t[0]), decode(curve, t[1]), decode(curve, t[2])]
    });
    let threshold = (pr.f("threshold").max(0.0)) as f32;
    let knee = threshold * (pr.f("knee").clamp(0.0, 1.0) as f32) + 1e-5;
    Plan {
        gain: if gain.is_finite() { gain as f32 } else { 0.0 },
        levels,
        weights,
        w0,
        tent: tent_shape(pr.f("advanced/aspect"), pr.f("advanced/angle")),
        curve,
        source: pr.e("advanced/source").min(SOURCE_MATTE),
        threshold,
        knee,
        tint,
        composite: pr.e("advanced/composite").min(2),
        roll: (pr.f("advanced/rollOff") / 100.0).clamp(0.0, 1.0) as f32,
        keep_alpha: pr.e("advanced/alpha") == 1,
    }
}

/// The plan of Flicker's glow kick for a `w` × `h` buffer at `scale`: this
/// effect's default look (Highlights, radius 150, no pad) adding `gain` × the highlights' light.
pub fn kick_plan(gain: f64, curve: u32, scale: f64, w: u32, h: u32) -> Plan {
    let mut pr = Params::default();
    for s in specs() {
        for ps in s.params {
            pr.values.insert(ps.id.to_string(), ps.default);
        }
    }
    let exposure = if gain.is_finite() && gain > 0.0 { gain.log2() } else { -20.0 };
    pr.values.insert("amount".into(), num(100.0));
    pr.values.insert("exposure".into(), num(exposure));
    pr.values.insert("advanced/padEdges".into(), Value::Enum(1));
    let mut pl = plan_from(&pr, curve, scale, w, h);
    if !(gain.is_finite() && gain > 0.0) {
        pl.gain = 0.0;
    }
    pl
}

// ---------------------------------------------------------------- per-pixel steps

/// Encoded → linear (`rg_decode1`).
pub fn decode(curve: u32, v: f32) -> f32 {
    let a = v.abs();
    let l = match curve {
        0 => a,
        1 => {
            if a <= 0.04045 {
                a / 12.92
            } else {
                ((a + 0.055) / 1.055).powf(2.4)
            }
        }
        _ => a.powf(2.4),
    };
    if v < 0.0 { -l } else { l }
}

/// Linear → encoded (`rg_encode1`).
pub fn encode(curve: u32, v: f32) -> f32 {
    let a = v.abs();
    let e = match curve {
        0 => a,
        1 => {
            if a <= 0.003_130_8 {
                a * 12.92
            } else {
                1.055 * a.powf(INV_GAMMA) - 0.055
            }
        }
        _ => a.powf(INV_GAMMA),
    };
    if v < 0.0 { -e } else { e }
}

/// Premultiplied linear colour of premultiplied working-space pixel `p` (`rg_lin`).
pub fn lin(curve: u32, p: Px) -> [f32; 3] {
    if curve == 0 {
        return [p[0], p[1], p[2]];
    }
    let a = p[3];
    if a > EPS_A {
        return [decode(curve, p[0] / a) * a, decode(curve, p[1] / a) * a, decode(curve, p[2] / a) * a];
    }
    [0.0; 3]
}

/// Rec. 709 luma, negatives as 0 (`sig_luma`).
fn luma3(g: [f32; 3]) -> f32 {
    (0.2126 * g[0] + 0.7152 * g[1] + 0.0722 * g[2]).max(0.0)
}

/// The glow source of one texel (`rg_pre`): premultiplied linear light, alpha × the kept
/// fraction.
pub fn prepass(pl: &Plan, mode: u32, p: Px) -> Px {
    let l = lin(pl.curve, p);
    let a = p[3];
    let mut w = 1.0f32;
    if mode == SOURCE_HIGHLIGHTS {
        let c = if a > EPS_A { [l[0] / a, l[1] / a, l[2] / a] } else { [0.0; 3] };
        let br = c[0].max(c[1].max(c[2]));
        let (t, k) = (pl.threshold, pl.knee);
        let soft = (br - t + k).max(0.0).min(2.0 * k);
        let soft = soft * soft / (4.0 * k);
        w = soft.max(br - t) / br.max(1e-5);
    }
    let mut g = [l[0] * w, l[1] * w, l[2] * w];
    if let Some(tc) = pl.tint {
        let y = luma3(g);
        g = [tc[0] * y, tc[1] * y, tc[2] * y];
    }
    [g[0], g[1], g[2], a * w]
}

/// Roll-off: identity up to `1 − r`, then a soft shoulder towards 1 (`rg_shoulder`).
pub fn shoulder(x: f32, r: f32) -> f32 {
    let s = 1.0 - r;
    if r <= 0.0 || x <= s {
        return x;
    }
    s + r * (1.0 - (-(x - s) / r).exp())
}

/// The output pixel from source pixel `s` and the glow (`rg_comp`).
pub fn composite(pl: &Plan, s: Px, glow: [f32; 3]) -> Px {
    let l = lin(pl.curve, s);
    let a = s[3];
    let (rgb, base) = match pl.composite {
        0 => ([l[0] + glow[0], l[1] + glow[1], l[2] + glow[2]], a),
        1 => {
            let sc = |c: usize| l[c] + glow[c] * (1.0 - l[c]).clamp(0.0, 1.0);
            ([sc(0), sc(1), sc(2)], a)
        }
        _ => (glow, 0.0),
    };
    let ao = if pl.keep_alpha { a } else { (base + luma3(glow) * (1.0 - base)).clamp(0.0, 1.0) };
    if ao.is_nan() || ao <= EPS_A {
        return [0.0, 0.0, 0.0, ao.max(0.0)];
    }
    if pl.curve == 0 && pl.roll <= 0.0 {
        return [rgb[0], rgb[1], rgb[2], ao];
    }
    let c = |v: f32| encode(pl.curve, shoulder(v / ao, pl.roll)) * ao;
    [c(rgb[0]), c(rgb[1]), c(rgb[2]), ao]
}

/// The tent of `small` around `(u, v)` with taps `t` (`rg_tent`), summed from 0: `j` (along)
/// outer, `i` (across) inner.
pub fn tent(small: &Image, u: f32, v: f32, t: &Tent) -> [f32; 4] {
    const ACROSS: [(f32, f32); 3] = [(-1.0, 0.25), (0.0, 0.5), (1.0, 0.25)];
    let n = t.n as i32;
    let mut acc = [0.0f32; 4];
    // When every tap's footprint is inside `small` (most pixels; the corner taps
    // bound them all: each coordinate is monotone in `fi` and `fj`), the taps skip the edge
    // clamps: the same texels, the same sums.
    let corner = |fi: f32, fj: f32| (u + t.across[0] * fi + t.along[0] * fj, v + t.across[1] * fi + t.along[1] * fj);
    let (w, h) = (small.width as f32, small.height as f32);
    let fast = [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)].iter().all(|&(fi, s)| {
        let (x, y) = corner(fi, s * n as f32);
        x >= 1.5 && y >= 1.5 && x <= w - 1.5 && y <= h - 1.5
    });
    for j in -n..=n {
        let fj = j as f32;
        let wj = (n + 1 - j.abs()) as f32 * t.inv;
        for (fi, wi) in ACROSS {
            let (x, y) = (u + t.across[0] * fi + t.along[0] * fj, v + t.across[1] * fi + t.along[1] * fj);
            let s = if fast { pyramid::bilerp_inside(small, x, y) } else { bilerp(small, x, y) };
            let w = wj * wi;
            for c in 0..4 {
                acc[c] += s[c] * w;
            }
        }
    }
    acc
}

/// One up pixel (`rg_up`): `weight ⊙ src(x, y)` (after the prepass in `mode` when given) plus
/// the stretched tent of `small`.
fn up_px(pl: &Plan, src: &Image, weight: [f32; 4], pre: Option<u32>, small: Option<&Image>, x: usize, y: usize) -> Px {
    let mut s = src.get(x as i64, y as i64);
    if let Some(mode) = pre {
        s = prepass(pl, mode, s);
    }
    let mut acc = [s[0] * weight[0], s[1] * weight[1], s[2] * weight[2], s[3] * weight[3]];
    if let Some(small) = small {
        let u = (x as f32 + 0.5) * ratio(small.width, src.width);
        let v = (y as f32 + 0.5) * ratio(small.height, src.height);
        let t = tent(small, u, v, &pl.tent);
        for i in 0..4 {
            acc[i] += t[i];
        }
    }
    acc
}

/// `U_1` of `levels` (from level `levels.len()` up), `None` without levels.
pub fn up_chain(pl: &Plan, levels: &[Image]) -> Option<Image> {
    let mut acc: Option<Image> = None;
    for (k, level) in levels.iter().enumerate().rev() {
        let w = pl.weights.get(k).copied().unwrap_or([0.0; 4]);
        let small = acc.as_ref();
        acc = Some(gen_image(level.width, level.height, |x, y| up_px(pl, level, w, None, small, x, y)));
    }
    acc
}

// ---------------------------------------------------------------- the CPU render

fn render(ctx: &EffectCtx, mut b: Buf) -> Buf {
    if b.img.is_empty() {
        return b;
    }
    b.pad(pad_px(ctx, b.scale, b.img.width, b.img.height));
    let pl = plan(ctx, b.scale, b.img.width, b.img.height);
    if pl.gain <= 0.0 {
        return b;
    }
    let matte = if pl.source == SOURCE_MATTE { ctx.layer_param(MATTE_LAYER, true).map(|o| crate::util::fit_layer(ctx, &b, &o, false)) } else { None };
    b.img = glow_image(&pl, &b.img, matte.as_ref());
    b
}

/// The glow composited over `src` (a padded buffer), `matte` = the fitted matte layer
/// (Source ▸ Layer Matte with a layer chosen). The GPU path's steps, on the CPU.
pub fn glow_image(pl: &Plan, src: &Image, matte: Option<&Image>) -> Image {
    let (w, h) = (src.width, src.height);
    let matted = matte.map(|m| {
        gen_image(w, h, |x, y| {
            let (p, a) = (src.get(x as i64, y as i64), m.get(x as i64, y as i64)[3]);
            [p[0] * a, p[1] * a, p[2] * a, p[3] * a]
        })
    });
    let (gsrc, mode) = match &matted {
        Some(s) => (s, SOURCE_WHOLE),
        None => (src, pl.mode()),
    };
    let pre = |p: Px| prepass(pl, mode, p);
    let levels = pyramid::down(gsrc, pl.levels, true, Some(&pre));
    let u1 = up_chain(pl, &levels);
    match &matted {
        // Layer Matte: U_0 = w0 ⊙ glow source + tent(U_1) at full size, then the composite.
        Some(s) => {
            let u0 = gen_image(w, h, |x, y| up_px(pl, s, pl.w0, Some(SOURCE_WHOLE), u1.as_ref(), x, y));
            gen_image(w, h, |x, y| {
                let g = u0.get(x as i64, y as i64);
                composite(pl, src.get(x as i64, y as i64), [g[0], g[1], g[2]])
            })
        }
        None => gen_image(w, h, |x, y| {
            let s = src.get(x as i64, y as i64);
            let mut g = match &u1 {
                Some(u1) => tent(u1, (x as f32 + 0.5) * ratio(u1.width, w), (y as f32 + 0.5) * ratio(u1.height, h), &pl.tent),
                None => [0.0; 4],
            };
            let q = prepass(pl, mode, s);
            for i in 0..4 {
                g[i] += q[i] * pl.w0[i];
            }
            composite(pl, s, [g[0], g[1], g[2]])
        }),
    }
}

#[cfg(test)]
#[path = "radiant_glow_tests.rs"]
mod tests;
