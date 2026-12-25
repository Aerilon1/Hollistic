//! The effects library.
//!
//! Every effect is an [`EffectSpec`]: a stable id (`ec.blur.gaussian`), its display name and
//! category (the Effects & Presets tree), typed parameters with defaults and UI hints, and a CPU
//! render function. Effect instances on layers are ordinary property groups (see
//! [`instantiate`]), so parameters animate, take expressions and are addressable like any other
//! property.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

mod analysis_cache;
pub mod audio_fx;
mod blur2;
mod blur3;
pub mod camera_tracker;
mod card3d;
pub mod catalog;
mod channel;
mod channel2;
mod color2;
mod color3;
mod color_fx;
pub mod controls;
pub mod curation; // Removed, hidden and Essentials effects
#[cfg(test)]
mod display_names;
mod distort;
mod distort2;
mod distort3;
pub mod distort4;
pub mod face_track;
pub mod fidelity;
pub mod filters; // The built-in colour Filters (LUTs made in code)
mod generate;
mod generate2;
mod generate3;
mod keying;
mod keying2;
pub mod keylight;
pub mod outline; // Outline (the Stroke layer style as an effect)
// Camera Lens Blur's Prevent Foreground Bleed.
mod lens_bleed;
pub mod lens_gamma; // aep3-fx
// Peak Glow.
mod matte;
pub mod peak_glow;

mod file_cache;
pub mod migrate;
mod misc;
pub mod mocha_shape;
mod noise;
mod noise2;
mod noise3;
pub mod object_matte;
mod ocio;
pub mod paint;
mod perspective;
mod perspective2;
pub mod plugin;
pub mod psim;
pub mod roto;
mod sim;
mod sim2;
mod sim3;
// Smooth Spectrum (a smooth, flowing audio spectrum curve).
pub mod smooth_spectrum;
pub mod starter; // visible starting values
// Auto Reframe.
pub mod autoreframe;
pub mod faceblur; // Blur Faces
// AI Restore and the weight-free restoration filters (CAS, line darken / thin).
pub mod ai_filters;
pub mod source_frame; // Which source frame a layer shows (Remove Background's keys)
// The Auto model choice of the AI effects.
pub mod ai_auto;
// AI Upscale (an AI upscaler at its place in the effect stack).
pub mod ai_upscale;
// AI Upscale's temporal upscalers: a frame's chunk.
pub mod ai_upscale_seq;
// Classic (no-AI) upscaling: AI Upscale ▸ Classic and the bench's candidates.
pub mod upscale_classic;
// Flow Retime's host access.
pub mod flow_retime;
// The flow library (Flow Retime's flow per drawing pair, RAM and disk).
pub mod flow_lib;
// The cel library (a drawing's line map and segments, RAM).
pub mod flow_cels;
// Flow Retime's warp scores and Auto Rigidity.
pub mod flow_warp;
// Flow Retime's Warp Fix (stored fixes, resolution, fixed fields, masks).
pub mod flow_fix;
// Flow Retime's guides (points and paths the flow honours).
pub mod flow_guides;
// Flow Retime's FG mattes, Track Layer, Vectors In and Show ▸ Confidence.
pub mod flow_layers;
// The on-screen handle table (Radius ring, box, angle arm, picked point).
pub mod handles;
// Object detection (Layer ▸ Detect Objects) and mattes.
pub mod ai_detect;
pub mod ai_matte;
// Remove Background (SAM 2.1 masks of named objects).
pub mod autocutout;
pub mod autocutout_follow; // Follow subject (overrides carried by the flow)
// Pixel Motion Blur's sub-frame weights over AI frames.
pub mod moblur;
pub mod pmb_smear; // Pixel Motion Blur ▸ Method ▸ Vector Smear
// Loudness meter and true-peak limiter (BS.1770-4 / EBU R128) shared by the meter, export normalisation and the Limiter effect.
pub mod loudness;
// The audio effect framework (rack effects) and its DSP blocks.
pub mod audio_dsp;
pub mod audio_rack;
// Audio dynamics (Limiter, De-esser, Expander, Multiband Compressor, Stereo Width).
pub mod audio_dyn;
// Audio utility effects (Multi-Tap Delay, Phaser, Wah-Wah).
pub mod audio_fx2;
// The EQ (eight bands, response graph, presets).
pub mod audio_eq;
// The Graphic EQ and the spectrum the EQ graphs draw behind their curve.
pub mod audio_geq;
// Auto Duck (sidechain ducking).
pub mod audio_side;
pub mod audio_spectrum;
// Audio restoration (Noise Reduction, Hum Removal, Click Removal, Clip Fix),
// Convolution Reverb and the STFT they share.
pub mod audio_convreverb;
// Pitch Shift (phase vocoder with identity phase locking).
pub mod audio_pitch;
pub mod audio_restore;
pub mod audio_stft;
// Spectral dereverb (Voice Isolation's Dereverb).
pub mod audio_dereverb;
// Voice Isolation (the ML worker's `separate`).
pub mod audio_voice;
// Signature effects groundwork: the continuous-time random signal and the CPU
// twin of the GPU pyramid.
pub mod pyramid;
pub mod signal;
// Radiant Glow.
pub mod radiant_glow;
// Flicker.
pub mod flicker;
// Bokeh Blur and its span-gather core.
pub mod bokeh;
pub mod bokeh_core;
pub mod bokeh_map; // Its Blur Map
// Facet Trace.
pub mod facet;
// The audio feature cache (RMS, peak, onset, log bands per source-time hop).
pub mod audio_feat;
pub mod beat_grid; // Detect Beats: tempo, beats and downbeats from the onset envelope.
// Match Colour: statistics and the Lumetri Color solve.
pub mod color_match;
// Particles hidden behind the comp's 3D layers.
pub mod depth3d;
pub mod emit3d; // CC Particle World emitted from a 3D layer.
pub mod on_beat; // Flicker / Jolt on the beat: Phase From, Trigger ▸ Sequence Markers.
pub mod visualiser; // The audio visualisers' Audio Source (Sequence Mix, All Audio Layers).
// Pin Field 3D.
pub mod pinfield;
// The size and time of the files effects read (LUTs).
pub mod file_stamp;
mod stylize2;
mod stylize3;
mod textfx;
mod time_fx;
mod transition;
mod transition2;
pub mod util;
mod utility;
mod utility2;
pub mod warp_stab;

use std::collections::HashMap;
use std::sync::OnceLock;

pub use card3d::{CompLight, CompScene};
pub use color_fx::{
    BW_TINT_LUMA, EXPOSURE_LINEAR_GAMMA, HUESAT_CHANNELS, HUESAT_RANGES, LEVELS_CHANNELS, LUMA_601, PHOTO_FILTER_CUSTOM, PHOTO_FILTERS, exposure_settings,
    fill_uses_masks, huesat_ranges_identity, levels_channel_ids, levels_channel_settings, levels_channels_identity, levels_clip,
};
pub use color_fx::{COLORAMA_PRESETS, ColoramaPalette};
pub use color2::{Curve, auto_correct_settings, color_link_mode, color_link_sample, equalize_tables, luma_clip_points, shadow_highlight_amounts};
pub use color3::OffsetCurve;
pub use distort::{transform_grow, transform_matrix_px, transform_shutter};
pub use distort2::{MAGNIFY_MODES, bezier_grid, parse_mesh, turbulent_amount_px};
pub use distort3::{
    POWER_PIN_SHEET_EPSILON, RESHAPE_POINTS, ReshapeSetup, SmearSetup, cc_smear_pad, power_pin_domain, power_pin_pad, power_pin_partial_padding, reshape_setup,
    smear_setup, warp_inverse_map,
};
use effectcraft_keyframe::Value;
use effectcraft_project::build::Ids;
use effectcraft_project::{GroupKind, ParamUi, PropGroup, Property};
pub use effectcraft_raster::Image;
pub use misc::{
    GLOW_GAIN, GLOW_KNEE, INVERT_ALPHA, INVERT_CHANNELS, glow_ab_t, glow_operation, glow_sigma, linear_wipe_axis, linear_wipe_sigma, radial_wipe_sigma,
    radial_wipe_wedge, venetian_cover, venetian_origin,
};
pub use perspective::sphere_grow;
pub use sim::particle_state;
pub use stylize2::strobe_on;
// CPU helpers the GPU kernels share (effectcraft-gpu).
pub use blur2::{CAMERA_LENS_MAX_RADIUS, camera_lens_plain, camera_lens_radius, camera_lens_spans, radial_fast_pad};
pub use generate::{four_color_jitter, four_color_softening, gen_mode};
pub use generate2::pattern_kind as cell_pattern_kind;
pub use generate2::{BoltSeg, Contour, Ghost, RadioPlan, Wave, flare_ghosts, flare_style, lightning_segments, radio_plan};
pub use generate3::{
    Coverage, MarksPlan, PaintPlan, Seg, eyedropper_color, marks_plan, paint_bucket_region, paint_plan, plan_reads_pixels, poly_segs, scribble_style,
};
pub use noise::{GrainLook, MEDIAN_MAX_RADIUS};
pub use textfx::{BoltPlan, bolt_plan};
pub use transition::{GridWipe, place_layer};
// effectcraft-gpu fx_noise.
pub use keying2::{InnerOuterPlan, inner_outer_plan};
pub use noise::remove_grain_level;
pub use noise3::{FractalGpu, NOISE_CELL, OCTAVE_SCALE_MAX, fractal_gpu, sub_scaling_ratio};
pub use stylize3::{BumpLight, HexTile, bump_layer_id};
pub use textfx::{TextLayer, text_layer};
pub use time_fx::{PixelMotion, TimewarpPlan, TwStep, ai_motion_blur, pmb_plan, posterized_time, time_frames, timewarp_crop, timewarp_plan};
// The retime bench's Timewarp rows.
pub use time_fx::{timewarp_flow, timewarp_interpolate};
// effectcraft-gpu fx_tone.
pub use ocio::color_stabilizer_maps;
// GPU effects, part B (Immersive Video, colour management, simulation render passes).
pub use file_cache::{check_lut_files, lut_generation};
pub use ocio::{ColorOp, Straight, Tf, color_program};
pub use sim::{Acc, Bubble, Post, Shape, Sprite, SpritePlan, Tint, bubble_list, bubble_sample_bounds, drizzle_drops, sprite_plan};
pub use sim2::{Piece, PiecePlan, PieceTex, PixelPlan, piece_plan, pixel_plan};
pub use utility::{Lut, load_lut, lut_file, lut_files, lut_params};

/// Effect categories in Effects & Presets order.
pub const CATEGORIES: &[&str] = &[
    "3D Channel",
    "AI", // Every ec.ai.* effect
    "Audio",
    "Blur & Sharpen",
    "Channel",
    "Color Correction",
    "Distort",
    "Expression Controls",
    "Generate",
    "Immersive Video",
    "Keying",
    "Matte",
    "Noise & Grain",
    "Obsolete",
    "Paint",
    "Perspective",
    "Simulation",
    "Stylize",
    "Text",
    "Time",
    "Transition",
    "Utility",
];

pub struct ParamSpec {
    /// Point defaults are fractions of the layer size (0.5, 0.5 = layer centre).
    pub id: &'static str,
    pub name: &'static str,
    pub default: Value,
    pub ui: ParamUi,
}

/// Parameter values evaluated at the current time.
#[derive(Clone, Debug, Default)]
pub struct Params {
    pub values: HashMap<String, Value>,
}

impl Params {
    pub fn get(&self, id: &str) -> Option<&Value> {
        self.values.get(id)
    }
    pub fn f(&self, id: &str) -> f64 {
        self.values.get(id).map(Value::as_f64).unwrap_or(0.0)
    }
    pub fn v2(&self, id: &str) -> [f64; 2] {
        self.values.get(id).map(Value::as_vec2).unwrap_or([0.0; 2])
    }
    pub fn color(&self, id: &str) -> [f32; 4] {
        self.values.get(id).map(Value::as_color).unwrap_or([1.0; 4])
    }
    pub fn b(&self, id: &str) -> bool {
        self.values.get(id).map(Value::as_bool).unwrap_or(false)
    }
    pub fn e(&self, id: &str) -> u32 {
        self.values.get(id).map(Value::as_enum).unwrap_or(0)
    }
    /// String parameter (`Value::Str`), empty when missing or of another kind.
    pub fn s(&self, id: &str) -> &str {
        match self.values.get(id) {
            Some(Value::Str(s)) => s,
            _ => "",
        }
    }
    /// Key prefixes (`{prefix}#1/`, `{prefix}#2/`, …) of the nested groups flattened under
    /// `prefix` by [`flatten_params`], in order.
    pub fn groups(&self, prefix: &str) -> Vec<String> {
        let mut out = vec![];
        for i in 1.. {
            let pre = format!("{prefix}#{i}/");
            if !self.values.contains_key(&format!("{pre}@match")) {
                break;
            }
            out.push(pre);
        }
        out
    }
    /// The first nested group under `prefix` with match id `m`.
    pub fn group(&self, prefix: &str, m: &str) -> Option<String> {
        self.groups(prefix).into_iter().find(|g| self.s(&format!("{g}@match")) == m)
    }
}

/// Evaluate an effect instance's parameters, including nested groups (Paint strokes, Puppet
/// meshes and pins). Direct properties keep their match id as the key. The `i`-th child group
/// (1-based, counting groups only) of a group with key prefix `pre` gets the prefix
/// `{pre}#{i}/`, its properties `{pre}#{i}/{match}`, and metadata keys `@match`, `@name`
/// (`Value::Str`), `@enabled` (`Value::Bool`) and `@uid` (`Value::Scalar`). Nested properties
/// are also keyed by their match path (`group/sub/param`, the first group with each match id),
/// which is how effects with twirl-down groups declare and read them.
pub fn flatten_params(g: &PropGroup, eval: &mut dyn FnMut(&Property) -> Value) -> Params {
    fn walk(g: &PropGroup, pre: &str, mpre: &str, eval: &mut dyn FnMut(&Property) -> Value, out: &mut HashMap<String, Value>) {
        let mut gi = 0;
        for c in &g.children {
            match c {
                effectcraft_project::Node::Prop(p) => {
                    let v = eval(p);
                    if !mpre.is_empty() {
                        out.entry(format!("{mpre}{}", p.match_id)).or_insert_with(|| v.clone());
                    }
                    out.insert(format!("{pre}{}", p.match_id), v);
                }
                effectcraft_project::Node::Group(sg) => {
                    gi += 1;
                    let sp = format!("{pre}#{gi}/");
                    out.insert(format!("{sp}@match"), Value::Str(sg.match_id.clone()));
                    out.insert(format!("{sp}@name"), Value::Str(sg.name.clone()));
                    out.insert(format!("{sp}@enabled"), Value::Bool(sg.enabled));
                    out.insert(format!("{sp}@uid"), Value::Scalar(sg.uid as f64));
                    walk(sg, &sp, &format!("{mpre}{}/", sg.match_id), eval, out);
                }
            }
        }
    }
    let mut values = HashMap::new();
    walk(g, "", "", eval, &mut values);
    Params { values }
}

/// The warning shown with effect instance `g` (Effect Controls, `effect.warning`), its
/// parameters evaluated by `eval`: settings it can't render as asked (an AI
/// upscaler that has to fall back). `None` when it renders as asked.
pub fn warning(g: &PropGroup, eval: &mut dyn FnMut(&Property) -> Value) -> Option<String> {
    let GroupKind::Effect { effect } = &g.kind else { return None };
    if effect == ai_upscale::ID {
        return ai_upscale::warning(&flatten_params(g, eval));
    }
    None
}

/// A layer image in flight: point `p` sits at pixel `p * scale + offset`. Points are in layer
/// space, or in effect space while the layer's effects run (see [`Buf::rebase`]).
///
/// `draw_scale` is how much larger than its authored transform the layer is drawn (AI Upscale
/// ▸ Placement ▸ Expand). It defaults to 1. A derived `Default` would store 0 and collapse the
/// layer, so [`Default`] sets it by hand.
#[derive(Clone, Debug)]
pub struct Buf {
    pub img: Image,
    pub offset: [f64; 2],
    pub scale: f64,
    /// Expand about the layer anchor. Keep size, and every buffer that was not upscaled, stays at 1.
    pub draw_scale: f64,
}

impl Default for Buf {
    fn default() -> Self {
        Self { img: Image::default(), offset: [0.0, 0.0], scale: 0.0, draw_scale: 1.0 }
    }
}

impl Buf {
    pub fn to_px(&self, p: [f64; 2]) -> (f64, f64) {
        (p[0] * self.scale + self.offset[0], p[1] * self.scale + self.offset[1])
    }
    /// Grow the buffer so it covers a `size`-layer-pixel region starting at its offset (see
    /// [`cover_plan`]): the whole layer rectangle a sized source's buffer already is. Content
    /// keeps its place; the new area is transparent. No-op when the buffer already covers it.
    pub fn cover(&mut self, size: [f64; 2]) {
        let Some((dx, dy, w, h)) = cover_plan(self.offset, self.scale, size, self.img.width, self.img.height) else { return };
        let src = std::mem::replace(&mut self.img, Image::new(w, h));
        let (sw, sh) = (src.width as usize, src.height as usize);
        for y in 0..sh {
            let s = y * sw;
            let d = (y + dy as usize) * w as usize + dx as usize;
            self.img.data[d..d + sw].copy_from_slice(&src.data[s..s + sw]);
        }
        self.offset[0] += dx as f64;
        self.offset[1] += dy as f64;
    }
    /// Measure from `origin` (in the current coordinates): a point `p` becomes `p − origin`.
    /// Moves between layer space and effect space (the renderer's `effect_bounds`).
    pub fn rebase(&mut self, origin: [f64; 2]) {
        self.offset[0] += origin[0] * self.scale;
        self.offset[1] += origin[1] * self.scale;
    }
    /// Grow by transparent pixels: `sides` = left, top, right, bottom. Content keeps its place.
    pub fn pad_sides(&mut self, sides: [u32; 4]) {
        let [l, t, r, b] = sides;
        if l == 0 && t == 0 && r == 0 && b == 0 {
            return;
        }
        let (Some(w), Some(h)) = (self.img.width.checked_add(l).and_then(|v| v.checked_add(r)), self.img.height.checked_add(t).and_then(|v| v.checked_add(b)))
        else {
            return;
        };
        let mut out = Image::new(w, h);
        let (sw, ow) = (self.img.width as usize, w as usize);
        for y in 0..self.img.height as usize {
            let at = (y + t as usize) * ow + l as usize;
            let (Some(src), Some(dst)) = (self.img.data.get(y * sw..(y + 1) * sw), out.data.get_mut(at..at + sw)) else { continue };
            dst.copy_from_slice(src);
        }
        self.img = out;
        self.offset[0] += l as f64;
        self.offset[1] += t as f64;
    }
    /// Grow by `left` and `top` transparent pixels on those sides only.
    pub fn grow_left_top(&mut self, left: u32, top: u32) {
        self.pad_sides([left, top, 0, 0]);
    }
    /// Give the buffer the pixel-grid phase (modulo [`GRID_ALIGN`]) that [`Buf::cover`] of
    /// `size` would, by growing left/top only ([`align_plan`]). A downscaled layer is resampled
    /// through a pyramid whose 2x2 blocks follow the buffer's grid, so a buffer that starts at
    /// its content's corner instead of the cover's resamples to different pixels.
    pub fn align(&mut self, size: [f64; 2]) {
        if let Some((l, t)) = align_plan(self.offset, self.scale, size, self.img.width, self.img.height) {
            self.grow_left_top(l, t);
        }
    }
    /// Grow by `pad` transparent pixels on every side, within [`pad_within_budget`] and as
    /// clamped by [`Image::effective_pad`].
    pub fn pad(&mut self, pad: u32) {
        let eff = self.img.effective_pad(pad_within_budget(self.img.width, self.img.height, pad));
        if eff == 0 {
            return;
        }
        self.img = self.img.padded(eff);
        self.offset[0] += eff as f64;
        self.offset[1] += eff as f64;
    }
}

/// The most pixels a `w` × `h` effect buffer may grow to: 16 Mpx (256 MiB of f32 RGBA) or four
/// times its own area, whichever is larger. Shared by every effect that grows its buffer.
fn pixel_budget(w: f64, h: f64) -> f64 {
    const MIN_BUDGET: f64 = 16_777_216.0;
    MIN_BUDGET.max(4.0 * w * h)
}

/// `pad` on every side of a `w` × `h` effect buffer, cut so the padded buffer stays within
/// [`pixel_budget`]: a small layer far from an effect's centre can't ask for gigabytes.
/// Shared with the GPU path.
pub fn pad_within_budget(w: u32, h: u32, pad: u32) -> u32 {
    let (w, h) = (f64::from(w), f64::from(h));
    let budget = pixel_budget(w, h);
    if (w + 2.0 * f64::from(pad)) * (h + 2.0 * f64::from(pad)) <= budget {
        return pad;
    }
    // (w + 2p)(h + 2p) = budget, solved for p.
    let p = (((w - h).powi(2) + 4.0 * budget).sqrt() - (w + h)) / 4.0;
    (p.floor().max(0.0) as u32).min(pad)
}

/// The most pixels on a side that [`grow_sides`] grows a buffer to.
const MAX_GROWN_SIDE: f64 = 16384.0;

/// The transparent pixels to add (left, top, right, bottom; for [`Buf::pad_sides`]) so a
/// `width` × `height` buffer also spans the pixel box `lo`..`hi`, in the buffer's own coordinates.
/// When the full growth would pass [`MAX_GROWN_SIDE`] or the [`pixel_budget`], every side is cut
/// by the same factor instead of giving up, so the picture shrinks smoothly rather than popping.
/// `None` when the buffer already spans the box, or the box is not finite.
pub fn grow_sides(lo: [f64; 2], hi: [f64; 2], width: u32, height: u32) -> Option<[u32; 4]> {
    if !lo.iter().chain(hi.iter()).all(|v| v.is_finite()) {
        return None;
    }
    let (w, h) = (f64::from(width), f64::from(height));
    let want = |v: f64| v.clamp(0.0, MAX_GROWN_SIDE);
    let [l, t] = [want(-lo[0].floor()), want(-lo[1].floor())];
    let [r, b] = [want(hi[0].ceil() - w), want(hi[1].ceil() - h)];
    let (sx, sy) = (l + r, t + b);
    if sx == 0.0 && sy == 0.0 {
        return None;
    }
    let mut f = 1.0_f64;
    if sx > 0.0 {
        f = f.min((MAX_GROWN_SIDE - w).max(0.0) / sx);
    }
    if sy > 0.0 {
        f = f.min((MAX_GROWN_SIDE - h).max(0.0) / sy);
    }
    let budget = pixel_budget(w, h);
    if (w + sx * f) * (h + sy * f) > budget {
        // (w + sx·f)(h + sy·f) = budget, solved for f.
        let (a, bq, c) = (sx * sy, w * sy + h * sx, w * h - budget);
        let q = if a > 0.0 { (-bq + (bq * bq - 4.0 * a * c).max(0.0).sqrt()) / (2.0 * a) } else { -c / bq };
        f = f.min(q);
    }
    let f = if f.is_finite() { f.clamp(0.0, 1.0) } else { 0.0 };
    let sides = [l, t, r, b].map(|v| (v * f).floor() as u32);
    sides.iter().any(|&v| v != 0).then_some(sides)
}

/// Edge Tile Repeat's expansions `[left, right, up, down]` (pixels, not negative) for a `w` × `h`
/// layer, cut by one factor so the grown image stays within [`MAX_GROWN_SIDE`] a side and the
/// [`pixel_budget`] in all while keeping the requested proportions. Unchanged when they
/// already fit. Shared with the GPU path so both render the same size.
///
/// `w`, `h` and the expansions are in buffer pixels at render `scale`. Up to scale 1 the factor
/// is worked out in layer units (all divided by `scale`), so a reduced-resolution preview is cut
/// exactly as much as the full render. Above scale 1 (an output render at up to 400 %) the
/// limits apply to the buffer pixels themselves, so the allocated image never passes
/// [`MAX_GROWN_SIDE`] a side or the budget. The result is in buffer pixels. The factor is solved
/// in two steps, the side limit first and then the budget on the side-capped growth, so it stays finite
/// however large the request is. A request that is not finite gives no growth.
pub fn repetile_growth(w: f64, h: f64, scale: f64, [l, r, u, d]: [f64; 4]) -> [f64; 4] {
    if ![l, r, u, d].iter().all(|v| v.is_finite()) {
        return [0.0; 4];
    }
    // Layer units below scale 1; buffer pixels above it, where an output render's buffer is
    // bigger than the layer and is what gets allocated.
    let s = if scale.is_finite() && scale > 0.0 { scale.min(1.0) } else { 1.0 };
    let (w, h) = (w / s, h / s);
    // Half the per-axis sums, so a huge pair of values doesn't overflow while adding.
    let (hx, hy) = ((l * 0.5 + r * 0.5) / s, (u * 0.5 + d * 0.5) / s);
    let mut f = 1.0_f64;
    if hx > 0.0 {
        f = f.min(0.5 * (MAX_GROWN_SIDE - w).max(0.0) / hx);
    }
    if hy > 0.0 {
        f = f.min(0.5 * (MAX_GROWN_SIDE - h).max(0.0) / hy);
    }
    // The growth that is left after the side limit: at most MAX_GROWN_SIDE per axis.
    let (gx, gy) = (hx * f * 2.0, hy * f * 2.0);
    let budget = pixel_budget(w, h);
    if (w + gx) * (h + gy) > budget {
        // (w + gx·g)(h + gy·g) = budget, solved for g with the root that doesn't cancel:
        // a·g² + bq·g + c = 0 with c < 0, so g = -2c / (bq + √(bq² - 4ac)).
        let (a, bq, c) = (gx * gy, w * gy + h * gx, w * h - budget);
        let g = -2.0 * c / (bq + (bq * bq - 4.0 * a * c).max(0.0).sqrt());
        f *= g.clamp(0.0, 1.0);
    }
    [l, r, u, d].map(|v| if f.is_finite() && f > 0.0 { v * f } else { 0.0 })
}

/// The pixel box (min, max) enclosing the four points of a quad.
pub fn quad_bounds(q: &[[f64; 2]; 4]) -> ([f64; 2], [f64; 2]) {
    let f = |i: usize, init: f64, g: fn(f64, f64) -> f64| q.iter().fold(init, |a, p| g(a, p[i]));
    ([f(0, f64::INFINITY, f64::min), f(1, f64::INFINITY, f64::min)], [f(0, f64::NEG_INFINITY, f64::max), f(1, f64::NEG_INFINITY, f64::max)])
}

/// Motion Tile's output frame for a buffer with layer origin `offset` (pixels) at `scale`:
/// `(width, height, offset)`. Output Width / Height grow (or crop) the layer rectangle about its
/// centre, on adjustment layers too, where the rectangle is the comp's and starts at the comp
/// origin in the buffer below (After Effects; a Transform after it brings the tiles into view,
/// #1727). An adjustment at 100 % keeps the buffer it was given; one whose frame would pass
/// 16 384 pixels a side does too.
pub fn motion_tile_frame(ctx: &EffectCtx, offset: [f64; 2], size: (u32, u32), scale: f64) -> (u32, u32, [f64; 2]) {
    let (lw, lh) = (ctx.layer_size[0], ctx.layer_size[1]);
    let (pw, ph) = (ctx.params.f("outputWidth"), ctx.params.f("outputHeight"));
    let ow = (lw * pw / 100.0).max(1.0 / scale);
    let oh = (lh * ph / 100.0).max(1.0 / scale);
    let (nw, nh) = ((ow * scale).round().max(1.0), (oh * scale).round().max(1.0));
    let grow = [(ow - lw) * 0.5 * scale, (oh - lh) * 0.5 * scale];
    if !ctx.adjustment {
        return (nw as u32, nh as u32, grow);
    }
    // The grown rectangle's top-left in the buffer below, on whole pixels so the result lines
    // up with the comp again when the stack ends.
    let (x0, y0) = ((offset[0] - grow[0]).round(), (offset[1] - grow[1]).round());
    let fits = [x0, y0, nw, nh].iter().all(|v| v.is_finite()) && nw <= 16384.0 && nh <= 16384.0;
    if (pw == 100.0 && ph == 100.0) || !fits {
        return (size.0, size.1, offset);
    }
    (nw as u32, nh as u32, [offset[0] - x0, offset[1] - y0])
}

/// Where an adjustment stack's result (comp origin at `offset`, `size` pixels) lies on the canvas
/// it came from (comp origin at `canvas_offset`): the result pixel at canvas pixel (0, 0).
/// `None` when it already is the canvas, frame for frame.
pub fn adjustment_crop(offset: [f64; 2], canvas_offset: [f64; 2], size: (u32, u32), canvas: (u32, u32)) -> Option<(i64, i64)> {
    let (dx, dy) = ((offset[0] - canvas_offset[0]).round(), (offset[1] - canvas_offset[1]).round());
    if !dx.is_finite() || !dy.is_finite() || (dx == 0.0 && dy == 0.0 && size == canvas) {
        return None;
    }
    Some((dx as i64, dy as i64))
}

/// Effects that grow their own buffer by what they need (blur and glow margins, Repeat Edge
/// Pixels through [`Buf::cover`], displacement through [`cover_pad`]): a stack of only these
/// skips the renderer's cover of the whole layer rectangle.
/// Drop Shadow also pads by its distance and softness on both CPU and GPU: covering the
/// layer rectangle first only inflates working images on highly scaled text and shapes.
pub const SKIPS_COVER: &[&str] = &["ec.blur.gaussian", "ec.blur.fastbox", "ec.stylize.glow", "ec.distort.turbulentdisplace", "ec.perspective.dropshadow"];

/// The grid phase [`Buf::align`] keeps and the step [`cover_pad`] grows in: covers the levels
/// of the resampling pyramid used for downscaled layers.
pub const GRID_ALIGN: u32 = 64;

/// Left/top growth giving a buffer [`cover_plan`]'s grid phase modulo [`GRID_ALIGN`]; `None`
/// when there is nothing to add.
pub fn align_plan(offset: [f64; 2], scale: f64, size: [f64; 2], width: u32, height: u32) -> Option<(u32, u32)> {
    let (dx, dy, _, _) = cover_plan(offset, scale, size, width, height)?;
    let (l, t) = (dx % GRID_ALIGN, dy % GRID_ALIGN);
    (l != 0 || t != 0).then_some((l, t))
}

/// Padding for an effect that moves pixels up to `want` past the content (not an adjustment
/// layer): `want`, capped at what reaches the layer rectangle, in whole [`GRID_ALIGN`] steps so
/// the grid phase stays. 0 once the buffer covers the layer.
pub fn cover_pad(ctx: &EffectCtx, size: [u32; 2], offset: [f64; 2], scale: f64, want: u32) -> u32 {
    if ctx.adjustment {
        return 0;
    }
    want.min(util::layer_cover_pad(ctx, size, offset, scale)).div_ceil(GRID_ALIGN) * GRID_ALIGN
}

/// Where [`Buf::cover`] would take a buffer: shift its pixels by `(dx, dy)` and resize it to
/// `width` × `height` so it spans the `size`-layer-pixel region that starts at its offset — the
/// whole layer rectangle, which a sized source's buffer already is. `None` when the buffer
/// already covers that region unchanged (footage, solids, the comp below an adjustment).
pub fn cover_plan(offset: [f64; 2], scale: f64, size: [f64; 2], width: u32, height: u32) -> Option<(u32, u32, u32, u32)> {
    if scale <= 0.0 || !scale.is_finite() || !offset[0].is_finite() || !offset[1].is_finite() || !size[0].is_finite() || !size[1].is_finite() {
        return None;
    }
    // Region and content, both as pixel ranges in the buffer's own coordinates.
    let (rw, rh) = (offset[0] + (size[0] * scale).ceil(), offset[1] + (size[1] * scale).ceil());
    let (lo_x, lo_y) = (offset[0].min(0.0).floor(), offset[1].min(0.0).floor());
    let (hi_x, hi_y) = (rw.max(width as f64).ceil(), rh.max(height as f64).ceil());
    let (nw_f, nh_f) = (hi_x - lo_x, hi_y - lo_y);
    if !(nw_f <= 16384.0 && nh_f <= 16384.0) {
        return None;
    }
    let (dx, dy) = ((-lo_x) as u32, (-lo_y) as u32);
    let (nw, nh) = (nw_f.round().max(1.0) as u32, nh_f.round().max(1.0) as u32);
    (dx != 0 || dy != 0 || nw != width || nh != height).then_some((dx, dy, nw, nh))
}

/// A layer mask at the current time, flattened to a polyline in layer coordinates.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MaskShape {
    pub name: String,
    pub points: Vec<[f64; 2]>,
    pub closed: bool,
    pub inverted: bool,
}

/// Pixels of another layer referenced by a layer parameter: its buffer (layer space, see
/// [`Buf`]) and its source size in layer pixels.
#[derive(Clone, Debug, Default)]
pub struct LayerPixels {
    pub buf: Buf,
    pub size: [f64; 2],
}

/// Services the renderer offers effects that look beyond their own pixels.
pub trait EffectHost: Sync {
    /// Pixels entering the effect stack, in effect space, before any effects. For an
    /// adjustment layer this is the composition below it, in the effect working space.
    fn original(&self) -> Option<&Buf> {
        None
    }

    /// Layer `id` of the same composition at the current comp time. `masks_and_effects`
    /// selects "Effects & Masks" over "Source". `None` for missing/recursive references; own Source reads are supported.
    fn layer(&self, id: u64, masks_and_effects: bool) -> Option<LayerPixels>;
    /// `frames` stereo sample frames (interleaved L R …) of layer `id`'s audio starting at comp
    /// time `start` seconds, at `rate` Hz. `None` when the layer has no audio.
    fn audio(&self, id: u64, start: f64, frames: usize, rate: u32) -> Option<Vec<f32>>;
    /// Layer `id` with its masks but none of its effects (a layer parameter's "Masks" choice).
    /// Defaults to the plain source.
    fn layer_masks(&self, id: u64) -> Option<LayerPixels> {
        self.layer(id, false)
    }
    /// The effect's own layer at another **layer time** `layer_time` (seconds): its source with
    /// masks applied, followed by the first `effects` effects of its stack (0 = none; the host
    /// never goes past the effect being rendered). `None` when unavailable (no host, recursion
    /// limit, adjustment layers). Time effects use this to read neighbouring frames.
    fn self_at(&self, _layer_time: f64, _effects: usize) -> Option<Buf> {
        None
    }
    /// Layer `id` of the same composition at comp time `comp_time` (seconds), like
    /// [`EffectHost::layer`] but at another time.
    fn layer_at(&self, _id: u64, _comp_time: f64, _masks_and_effects: bool) -> Option<LayerPixels> {
        None
    }
    /// What a layer parameter reads of layer `id` ([`EffectCtx::layer_param`]) at
    /// comp time `comp_time`: `source` is its Source companion (0 Source, 1 Masks, else Effects &
    /// Masks). `None` (the default): unavailable.
    fn layer_param_at(&self, _id: u64, _comp_time: f64, _source: u32) -> Option<LayerPixels> {
        None
    }
    /// The comp time (seconds) of **layer time** `layer_time` on the effect's own
    /// layer, stretch-aware (`Layer::comp_time`). `None` (the default): unknown, and callers keep
    /// `env.comp_time - ctx.time + layer_time`, which is right only at Stretch 100 %.
    fn comp_time_of(&self, _layer_time: f64) -> Option<f64> {
        None
    }
    /// The composition's camera and first light relative to the effect's layer (Card
    /// Dance / Shatter / Card Wipe's Comp Camera and First Comp Light). `None` when unknown.
    fn comp_scene(&self) -> Option<CompScene> {
        None
    }
    /// The running effect's own parameters evaluated at another **layer time** (Radio Waves'
    /// Parameters Are Set At: Birth). `None` when unavailable.
    fn params_at(&self, _layer_time: f64) -> Option<Params> {
        None
    }
    /// Parameter `id` (a [`flatten_params`] id such as `birthRate`) of effect `effect_index` in
    /// the layer's stack (the running effect's [`EffectEnv::effect_index`]) at another **layer
    /// time**: Particle Emitter 3D samples its Birth Rate at every step it simulates.
    /// `None` when unavailable.
    fn param_at(&self, _effect_index: usize, _id: &str, _layer_time: f64) -> Option<Value> {
        None
    }
    /// Parameter `id` of effect `effect_index` has one value at every time (no keyframes, no
    /// expression), so sampling it over time can be skipped. `false` when unknown.
    fn param_is_static(&self, _effect_index: usize, _id: &str) -> bool {
        false
    }
    /// A particle simulation backend (GPU particles; see [`psim`]). `None` = simulate on the
    /// CPU.
    fn particles(&self) -> Option<&dyn psim::ParticleSim> {
        None
    }
    /// The effect's own layer plays footage with Frame Blending ▸ AI (its frames
    /// at other times are AI in-betweens; Pixel Motion Blur weights them, [`moblur`]).
    fn ai_frames(&self) -> bool {
        // Also when a Neural Flow Retime precedes the running effect.
        self.ai_frames_through() > 0
    }
    /// 1 + the stack index of the last enabled Flow Retime in Neural mode before
    /// the running effect (0: none). A **flag only**: the effects before the running one are read
    /// with `self_at(.., usize::MAX)` whatever this says, so Pixel Motion Blur after Flow Retime
    /// already sees its frames; this makes [`EffectHost::ai_frames`] true, so AI Frames Weights /
    /// Linear Light apply ([`moblur`]) and the batched prefetch asks for the Flow Retime's pairs.
    ///
    /// The renderer counts every interpolating mode (Blend, Neural, Motion Weighted,
    /// Cel Synth; not Hold): Pixel Motion Blur then averages the retimed frames at its shutter
    /// times ([`ai_motion_blur`]) instead of measuring motion between whole frames. Its
    /// `ai_frames` stays true only for Neural (the AI Frames Weights / Linear Light).
    fn ai_frames_through(&self) -> usize {
        0
    }
    /// The effect is about to read its layer at these **layer times** with
    /// [`EffectHost::self_at`]: a host that makes AI frames asks for all of a source pair's
    /// in-betweens in one request. Does nothing by default.
    fn prefetch_at(&self, _layer_times: &[f64]) {}
    /// The comp's other visible 3D layers at the current time as a depth buffer
    /// on a `w` × `h` buffer of the effect's space at `offset` / `scale` ([`depth3d`]). `behind`:
    /// a 3D layer left out of it whose anchor depth is returned (`None`
    /// when that layer isn't 3D). A 0 × 0 request is a probe: nothing is rendered, the depth is
    /// empty. `None` (the default): nothing to hide behind (no other 3D layer, an orthographic
    /// camera, too deep a nesting).
    fn scene_depth(&self, _w: u32, _h: u32, _offset: [f64; 2], _scale: f64, _behind: Option<u64>) -> Option<depth3d::SceneDepth> {
        None
    }
    /// CC Particle World's Layer (3D) emitter ([`emit3d`]): layer `id`'s triangles
    /// as the comp places it in 3D at **layer time** `layer_time` (the effect's own layer's, at
    /// any stretch), in the effect's space ([`emit3d::Mesh`]), whether or not the comp draws it.
    /// `None` (the default): no such 3D layer then (2D, outside its in / out points, missing, the
    /// effect's own layer, too deep a nesting).
    fn layer_mesh(&self, _id: u64, _layer_time: f64) -> Option<emit3d::Mesh> {
        None
    }
    /// Keys of what [`EffectHost::layer_mesh`] gives for layer `id`: one for its
    /// definition (the layer, its parents and the effect layer's placement, at every time) and
    /// one per **layer time** of `layer_times` (where it and the effect's layer are then), equal
    /// where the meshes are. `None` (the default): the host gives no meshes.
    fn layer_mesh_keys(&self, _id: u64, _layer_times: &[f64]) -> Option<(u64, Vec<u64>)> {
        None
    }
    /// This is a draft render (scrubbing). The AI effects pass the layer through
    /// when "AI while scrubbing" is off ([`ai_draft_skip`]).
    fn draft(&self) -> bool {
        false
    }
    /// An AI step of the running effect couldn't run (no AI runtime, the model
    /// isn't installed, a wrong answer); `why` names it ("AI Upscale: compact not installed …").
    /// The effect passes its layer through; the renderer stops an export over it
    /// and leaves the viewer's frames alone. Does nothing by default.
    fn ai_step_failed(&self, _why: &str) {}
    /// The running effect's layer's name, for a step that stops an export to name it.
    fn layer_name(&self) -> Option<String> {
        None
    }
    /// Output pixels per layer pixel where the running effect's layer is drawn
    /// largest over its span (render scale, parents, collapsed precomps, 3D at the layer's
    /// centre; the same answer on every frame of a render job). AI Upscale's Scale ▸ Auto picks
    /// its factor from it. `None` (the default): unknown.
    fn output_scale(&self) -> Option<f64> {
        None
    }
    /// The source frame the running effect's layer shows (what
    /// Remove Background keys its masks by): footage (the file frame nearest the source time with
    /// frame blending, else the one shown) or a precomp's nested frame. `None` (the default): other
    /// layer kinds, adjustment layers, no host.
    fn source_frame(&self) -> Option<source_frame::SourceFrame> {
        None
    }
    /// [`EffectHost::source_frame`] of the layer's source frame `index` instead.
    fn source_frame_at(&self, _index: i64) -> Option<source_frame::SourceFrame> {
        None
    }
    /// What the layer's source is drawn from, for a verdict kept per source: a key
    /// that moves when a precomp's nested comp is redrawn (its `SourceFrame::source` is only the
    /// comp's id). Cheap: nothing renders. 0 (the default): footage, whose stamp says it all.
    fn source_content(&self) -> u64 {
        0
    }
    /// Source frame `index` of the running effect's layer at full resolution: the
    /// file frame decoded (never the proxy or a reduced decode, no frame blending, AI processing,
    /// masks or effects; the interpretation and the conversion to the working space applied), or
    /// a precomp's nested frame rendered at Full.
    fn source_pixels(&self, _index: i64) -> Option<std::sync::Arc<Image>> {
        None
    }
    // A batch of source frames for a parallel read (the depth library's shot scan).
    /// Call `f` with each source frame of `idx` ([`EffectHost::source_pixels`]) as
    /// it is read, in any order and maybe on other threads. A rendering host reads them in
    /// parallel under the caller's AI ticket, so a failed AI step in a precomp counts on the frame
    /// that asked, never on a running export or another job. Default: one after another here.
    fn source_pixels_each(&self, idx: &[i64], f: &(dyn Fn(i64, Option<std::sync::Arc<Image>>) + Sync)) {
        for &i in idx {
            f(i, self.source_pixels(i));
        }
    }
    /// A final render without a frame job (an export, the CLI, a headless render):
    /// AI work it needs runs here and now instead of being left pending (the depth library's
    /// steady pass). False by default.
    fn final_render(&self) -> bool {
        false
    }
    /// What the running effect makes now shows a pending depth result (an
    /// unsteadied map, a shot still being found): the renderer keeps the frame out of its layer
    /// and disk caches. Does nothing by default.
    fn provisional(&self) {}
    /// The layer shows an in-between of two of its source frames now (frame
    /// blending between file frames, AI frames included): its picture is no single source frame,
    /// so AI Depth Map's In-Betweens ▸ Compute Each Frame estimates it from its pixels. False by
    /// default.
    fn source_between(&self) -> bool {
        false
    }
    /// Where the layer's timing lands in its source at **layer time**
    /// `layer_time` ([`flow_retime::SourcePos`]: Time Remap and Time Stretch applied, frame
    /// blending not). `None` (the default): solids, text, shapes, adjustment layers, layers Lip
    /// Flap drives, no host.
    fn source_position(&self, _layer_time: f64) -> Option<flow_retime::SourcePos> {
        None
    }
    /// The layer's input showing (virtual) source frame `frame`, ignoring Time
    /// Remap and the layer's Frame Blending switch: its masks and the first `effects` effects at
    /// the current time (the host never goes past the effect being rendered). Flow Retime calls
    /// it with **0** effects, unlike upstream's time effects (Timewarp, Echo and Pixel Motion
    /// Blur read [`EffectHost::self_at`] with `usize::MAX`): it needs the source frame's identity
    /// and the AI model cache, so it reads the footage, not the stack above it. `None` (the
    /// default): no source frames ([`EffectHost::source_position`] is `None`).
    fn self_frame(&self, _frame: i64, _effects: usize) -> Option<Buf> {
        None
    }
    /// An AI in-between `w` (0…1, rounded to 1/64 as Frame Blending ▸ AI does) of
    /// the way from (virtual) source frame `a` to `b`, made by the same code as Frame Blending ▸
    /// AI's, as [`EffectHost::self_frame`] with no effects shows it. A weight of 0 or 1 is that
    /// frame (no request); a failed in-between holds the nearer frame. `None` (the default):
    /// no source frames.
    fn ai_inbetween(&self, _a: i64, _b: i64, _w: f32, _opts: &flow_retime::InbetweenOpts) -> Option<Buf> {
        None
    }
    /// The kept drawings of the running Flow Retime instance
    /// ([`flow_retime::DrawingsState`]): derived data the host finds from the instance's Drawings
    /// settings (never stored in the project). `Pending` while it is being found (the host
    /// queues the analysis; a final render finds it first). `EveryFrame` (the default): no
    /// analysis, every source frame is a drawing.
    fn drawings(&self) -> flow_retime::DrawingsState {
        flow_retime::DrawingsState::EveryFrame
    }
    /// The (virtual) source frame position the layer's source shows at `seconds` of
    /// its own source time: through a timed duplicate-frame map, so Flow Retime's Speed / Source
    /// Frame count in the same frames as Layer timing. `None` (the default): `seconds × rate`.
    fn source_frame_at_seconds(&self, _seconds: f64) -> Option<f64> {
        None
    }
    /// The scene-cut threshold of the AI Engine (`None`: no guard, or no AI frame
    /// engine installed). Flow Retime's Motion Weighted / Cel Synth hold across a cut with it.
    fn cut_threshold(&self) -> Option<f32> {
        None
    }
    /// The AI Engine's kept scene-cut verdict for Neural's in-between of (virtual)
    /// drawings `a` → `b` with `opts` (whether the picture held the nearer drawing); no request
    /// is made. `None` (the default): no verdict yet, or no AI frame engine.
    fn ai_cut(&self, _a: i64, _b: i64, _opts: &flow_retime::InbetweenOpts) -> Option<bool> {
        None
    }
    /// (virtual) source frame `frame` of the layer at full resolution, as
    /// [`EffectHost::source_pixels`] decodes it (through the duplicate-frame map and loops): what
    /// Flow Retime measures motion on, independent of the preview resolution and the proxy.
    /// `None` (the default): no source frames.
    fn flow_pixels(&self, _frame: i64) -> Option<std::sync::Arc<Image>> {
        None
    }
    /// Preview-scaled precomp dimensions when `flow_pixels` renders a nested comp below 1.0
    /// (`None` for footage, Full preview, or Export): keeps preview flow keys separate from
    /// Full/Export keys.
    fn flow_preview_size(&self) -> Option<(u32, u32)> {
        None
    }
    /// Nominal precomp dimensions `(width, height)` when `flow_preview_size()` is `Some(...)`,
    /// so guides scale from comp coordinates to the preview-scaled working grid.
    fn flow_nominal_size(&self) -> Option<(u32, u32)> {
        None
    }
    /// Whether the calling frame job has been cancelled (cooperative early abort).
    fn cancelled(&self) -> bool {
        false
    }
    /// The working space [`EffectHost::flow_pixels`]' frames are in, for a model
    /// that reads them ([`ai_matte::model_frame`]: Flow Retime's Auto FG). Default: sRGB.
    fn model_space(&self) -> ai_matte::ModelSpace {
        ai_matte::ModelSpace::default()
    }
    /// The source frame behind (virtual) source frame `frame` (through the
    /// duplicate-frame map and loops, as [`EffectHost::flow_pixels`] reads it): its identities
    /// key the pair's flow in [`flow_lib`], so the disk tier keeps it across sessions. `None`
    /// (the default): no file frames (a precomp, other layers): the flow is kept in RAM only.
    fn flow_source(&self, _frame: i64) -> Option<source_frame::SourceFrame> {
        None
    }
    /// The in-between the first enabled Flow Retime **before** the running effect
    /// shows now ([`flow_retime::inbetween_for`]): the depth effects' Depth for In-betweens ▸
    /// Flow-warped reads it. `None` (the default): no Flow Retime before it, it shows a drawing,
    /// or the layer has no source position.
    fn flow_inbetween(&self) -> Option<flow_retime::Inbetween> {
        None
    }
    /// The neural flow of (virtual) drawings `a`, `b` of a layer whose source is
    /// `source` ([`flow_retime::SourcePos::id`]) through the host's AI frame engine
    /// ([`flow_lib::neural`]), and whether it runs from `b` to `a`. `None` (the default): no AI
    /// frame engine or flow model, or no source frames.
    fn neural_flow(&self, _source: u64, _a: i64, _b: i64) -> Option<(std::sync::Arc<flow_lib::PairFlow>, bool)> {
        None
    }
    /// The identity of the host's neural flow model ([`flow_lib::NeuralSource::identity`],
    /// part of a Quality ▸ Best pair's key). `None` (the default): no AI frame engine or flow model
    /// (Best then shows Good, and a final render stops).
    fn flow_model(&self) -> Option<u64> {
        None
    }
    /// The smallest short side (px) of a working-size pair whose neural flow Best
    /// fuses ([`flow_lib::NEURAL_MIN_SIDE`] for an engine whose flow model is good no lower); a
    /// smaller pair is fused without the neural candidate. 0 (the default): no floor.
    fn neural_min_side(&self) -> u32 {
        0
    }
    /// The identity of the layer's source as Warp Fix keys it
    /// ([`flow_fix::source_identity`]); fixes made for another one are ignored. `None` (the
    /// default): unknown, the fixes apply.
    fn fix_source(&self) -> Option<u64> {
        None
    }
    /// The **layer time** being rendered and the comp's frame rate: Flow Retime's
    /// guides find the times showing a drawing pair's drawings from it ([`flow_guides`]). `None`
    /// (the default): unknown (no guides).
    fn layer_time(&self) -> Option<(f64, f64)> {
        None
    }
    /// Mask `index` (1-based among the layer's enabled masks, as
    /// [`EffectEnv::masks`] counts them) at **layer time** `layer_time`: its Bézier path in layer
    /// pixels (Flow Retime's guide paths). `None` (the default): no such mask, or unknown.
    fn mask_path_at(&self, _index: usize, _layer_time: f64) -> Option<effectcraft_keyframe::ShapePath> {
        None
    }
    /// Remove Background: an object's mask on a source frame ([`autocutout::CutoutReq`];
    /// the renderer's `cutout_store`). `Missing` (the default): no mask store.
    fn cutout_mask(&self, _req: &autocutout::CutoutReq) -> autocutout::CutoutFrame {
        autocutout::CutoutFrame::Missing
    }
    // Remove Background's soft edges (`autocutout::edges`).
    /// The refined alpha kept as `key`, if any (`None`, the default: none kept).
    fn cutout_soft(&self, _key: u64) -> Option<std::sync::Arc<autocutout::edges::SoftAlpha>> {
        None
    }
    /// Refine `req`'s trimap with the matting model now and keep the alpha as its
    /// key (a final render or the refine job). The default: this host has no matting model.
    fn cutout_refine(&self, _req: &autocutout::edges::SoftReq) -> Result<std::sync::Arc<autocutout::edges::SoftAlpha>, String> {
        Err("this host has no matting model".into())
    }
    /// Whether matting model `model`'s files are installed (a quick look: Auto picks
    /// Soft only then). False by default.
    fn matte_installed(&self, _model: &str) -> bool {
        false
    }
    /// Layer `id` of the same comp at the running effect's **layer time**
    /// `layer_time`, rendered as a layer (its source, masks and effects; draft off, no proxies,
    /// no motion blur) and stretched from its bounds over a `w × h` image, with its size in layer
    /// pixels: Flow Retime's FG mattes, Track Layer and Vectors In at the working size. `None`
    /// (the default): no such layer (or the effect's own), or unknown.
    fn flow_layer(&self, _id: u64, _layer_time: f64, _w: u32, _h: u32) -> Option<(std::sync::Arc<Image>, [f64; 2])> {
        None
    }
    /// Layer `id`'s sound as [`audio_feat`] keys it: its file stamp, audio track
    /// and comp → source time mapping. `None` (the default): not a footage layer with sound.
    fn audio_source(&self, _id: u64) -> Option<audio_feat::AudioSource> {
        None
    }
    /// What an audio visualiser with Audio Source `from` hears of the running
    /// effect's comp (`effectcraft_project::mix_heard`: its mix, or every layer's own sound), as
    /// [`EffectHost::audio`] returns a layer's. `None` (the default): no comp sound here.
    fn comp_audio(&self, _from: u32, _start: f64, _frames: usize, _rate: u32) -> Option<Vec<f32>> {
        None
    }
    /// [`EffectHost::audio_source`] for a caller that will ask it about comp times
    /// `span` (`[from, to]`): an expression Time Remap is read only there (and a little before,
    /// for [`audio_feat::AudioSource::heard_from`]), so a time outside is not heard. The default
    /// ignores the span.
    fn audio_source_over(&self, id: u64, _span: [f64; 2]) -> Option<audio_feat::AudioSource> {
        self.audio_source(id)
    }
    /// The motion of the frame the last enabled Flow Retime **before** the running
    /// effect shows now, when it is in a flow mode (Motion Weighted / Cel Synth;
    /// [`flow_retime::motion::motion_field`]): Pixel Motion Blur blurs along it in one pass. `None`
    /// (the default): no such Flow Retime, another mode, or no motion there (a hold).
    fn flow_motion(&self) -> Option<std::sync::Arc<flow_retime::motion::MotionField>> {
        None
    }
    /// An identity of a layer's input **at every time** (scale and time
    /// independent): `None` = the running effect's own layer up to the effect before it, `Some(id)`
    /// = layer `id` with all its effects. It covers the source, timing, switches, masks and the
    /// effects with every keyframe and expression as written (not expression results that read
    /// other layers). Facet Trace keys its held frames by it. `None` (the default):
    /// unknown.
    fn input_identity(&self, _layer: Option<u64>) -> Option<u64> {
        None
    }
    /// The running effect's layer's in point as a **layer time** (seconds). `None`
    /// (the default): unknown (time 0).
    fn in_point(&self) -> Option<f64> {
        None
    }
    /// The start times of the comp markers inside the running effect's layer's in /
    /// out span, as **layer times** (seconds): Flicker / Jolt's Trigger ▸ Sequence Markers
    /// ([`on_beat`]). `None` (the default): unknown (no hits).
    fn span_markers(&self) -> Option<Vec<f64>> {
        None
    }
}

/// A draft render whose AI model doesn't run while scrubbing (`on_draft` false):
/// the effect leaves its input as it is. Nothing is cached from this frame as the model's result
/// (the layer cache keys draft renders apart from final ones).
pub fn ai_draft_skip(ctx: &EffectCtx, on_draft: bool) -> bool {
    !on_draft && ctx.env.host.is_some_and(|h| h.draft())
}

impl<'a> EffectEnv<'a> {
    /// The mask a popup's `number` names (1-based, counting every mask).
    /// `None` for 0 ("None") and for a mask that is disabled, gone or empty.
    pub fn mask(&self, number: usize) -> Option<&'a MaskShape> {
        self.masks.get(number.checked_sub(1)?).filter(|m| !m.points.is_empty())
    }
}

/// Extra context the renderer may supply (all optional; `Default` is "nothing known").
#[derive(Clone, Copy, Default)]
pub struct EffectEnv<'a> {
    /// The layer's masks, top to bottom, in the places the Mask popups count. A disabled mask keeps
    /// its place with no points: read one by its number with [`EffectEnv::mask`].
    pub masks: &'a [MaskShape],
    pub host: Option<&'a dyn EffectHost>,
    /// Composition time in seconds.
    pub comp_time: f64,
    /// Composition frame rate (0 when unknown).
    pub frame_rate: f64,
    /// Index of the running effect in its layer's stack (for [`EffectHost::self_at`]).
    pub effect_index: usize,
    /// The project's working colour space (`None` = unmanaged, treated as sRGB).
    pub working_space: Option<effectcraft_color::ColorSpace>,
    /// Working-space pixels are linear light (Linearize Working Space).
    pub working_linear: bool,
    /// Encode linear color written as RGB by effects that read raw auxiliary planes. None for a
    /// linear working buffer or an effect invoked without a colour pipeline.
    pub linear_aux_encoding: Option<effectcraft_color::ColorSpace>,
    /// The project works in 32 bpc float (Levels' "Off for 32 bpc Color" clips only below it).
    pub float_depth: bool,
    /// The composition's shutter (angle and phase in degrees, samples per frame) when both the
    /// comp's and the layer's motion blur switches are on (Transform's Use Composition's
    /// Shutter Angle).
    pub shutter: Option<(f64, f64, u32)>,
    /// The layer's source time range in **layer time** seconds as (first, end): the layer time of
    /// the first source frame and the time just past the last one (so the source lasts
    /// `end - first` seconds and its last frame starts one frame before `end`). `None` when the
    /// source has no duration (stills, solids, text, shapes) or the renderer does not know it.
    /// Retimers clamp their source requests to it.
    pub layer_span: Option<(f64, f64)>,
}

/// What an effect gets to render with.
pub struct EffectCtx<'a> {
    pub params: &'a Params,
    /// Layer time in seconds.
    pub time: f64,
    /// Layer source size in layer pixels (the effect's "layer bounds").
    pub layer_size: [f64; 2],
    /// Instance seed (stable per effect instance).
    pub seed: u32,
    /// Rendering for an adjustment layer (operating on the comp below).
    pub adjustment: bool,
    /// Masks, other layers, audio, comp timing.
    pub env: EffectEnv<'a>,
}

impl EffectCtx<'_> {
    /// The layer chosen in layer parameter `id`, via the host.
    /// `masks_and_effects` is the effect's built-in choice, used when the instance has no
    /// source companion parameter (see [`layer_source_id`]).
    pub fn layer_param(&self, id: &str, masks_and_effects: bool) -> Option<LayerPixels> {
        let lid = self.params.get(id)?.as_layer()?;
        let host = self.env.host?;
        match self.params.get(&layer_source_id(id)).map(Value::as_enum) {
            Some(0) => host.layer(lid, false),
            Some(1) => host.layer_masks(lid),
            Some(_) => host.layer(lid, true),
            None => host.layer(lid, masks_and_effects),
        }
    }
    /// Frame rate for frame-based maths (comp rate, else 30).
    pub fn fps(&self) -> f64 {
        if self.env.frame_rate > 0.0 { self.env.frame_rate } else { 30.0 }
    }
}

pub type RenderFn = fn(&EffectCtx, Buf) -> Buf;

pub struct EffectSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub category: &'static str,
    pub params: Vec<ParamSpec>,
    pub render: RenderFn,
    /// Implemented on the GPU path too (shown with a badge).
    pub gpu: bool,
    /// Supports 32 bpc float (badge).
    pub float: bool,
}

impl EffectSpec {
    /// True when this effect grows its own buffer (blur/glow margins, Repeat Edge
    /// [`Buf::cover`], displacement [`cover_pad`]) so a stack of only these can skip the
    /// renderer's full-layer cover and keep the pyramid grid phase.
    pub fn skips_cover(&self) -> bool {
        SKIPS_COVER.contains(&self.id)
    }

    /// [`EffectSpec::skips_cover`] for one instance, given its current parameters (evaluated only
    /// when the answer depends on them). Fill without Invert or feather only recolours pixels the
    /// layer already has, masked or not, so it needs no room beyond them: covering the whole layer
    /// rectangle only inflated working images on scaled-up text. Inverted, it paints the
    /// layer's transparent area; feathered, a mask edge outside the painted pixels still blurs into
    /// them. Both keep the cover.
    pub fn skips_cover_for(&self, params: impl FnOnce() -> Params) -> bool {
        self.skips_cover()
            || (self.id == "ec.generate.fill" && {
                let p = params();
                !p.b("invert") && p.f("horizontalFeather") <= 0.0 && p.f("verticalFeather") <= 0.0
            })
    }
}

pub(crate) fn p(id: &'static str, name: &'static str, default: Value, ui: ParamUi) -> ParamSpec {
    ParamSpec { id, name, default, ui }
}
pub(crate) fn slider(min: f64, max: f64, smin: f64, smax: f64, decimals: u8) -> ParamUi {
    ParamUi::Slider { min, max, slider_min: smin, slider_max: smax, decimals }
}
/// A file parameter offering files with these extensions (Effect Controls' Choose…).
pub(crate) fn file_ui(exts: &[&str]) -> ParamUi {
    ParamUi::File { filters: exts.iter().map(|s| s.to_string()).collect() }
}
pub(crate) fn popup(opts: &[&str]) -> ParamUi {
    ParamUi::Popup { options: opts.iter().map(|s| s.to_string()).collect() }
}
pub(crate) fn num(v: f64) -> Value {
    Value::Scalar(v)
}
pub(crate) fn col(r: f64, g: f64, b: f64) -> Value {
    Value::Color([r, g, b, 1.0])
}

/// All effects, sorted by category then name.
pub fn registry() -> &'static [EffectSpec] {
    static R: OnceLock<Vec<EffectSpec>> = OnceLock::new();
    R.get_or_init(|| {
        let mut v = Vec::new();
        v.extend(misc::specs());
        v.extend(color_fx::specs());
        v.extend(generate::specs());
        v.extend(distort::specs());
        v.extend(controls::specs());
        v.extend(keying::specs());
        v.extend(matte::specs());
        v.extend(channel::specs());
        v.extend(blur2::specs());
        v.extend(color2::specs());
        v.extend(stylize2::specs());
        v.extend(noise::specs());
        v.extend(generate2::specs());
        v.extend(distort2::specs());
        v.extend(perspective::specs());
        v.extend(transition::specs());
        v.extend(utility::specs());
        v.extend(sim::specs());
        v.extend(sim2::specs());
        v.extend(distort3::specs());
        v.extend(perspective2::specs());
        v.extend(utility2::specs());
        v.extend(generate3::specs());
        v.extend(textfx::specs());
        v.extend(stylize3::specs());
        v.extend(transition2::specs());
        v.extend(channel2::specs());
        v.extend(keying2::specs());
        v.extend(noise2::specs());
        v.extend(noise3::specs());
        v.extend(color3::specs());
        v.extend(ocio::specs());
        v.extend(blur3::specs());
        v.extend(distort4::specs());
        v.extend(keylight::specs());
        v.extend(mocha_shape::specs());
        v.extend(sim3::specs());
        v.extend(time_fx::specs());
        v.extend(audio_fx::specs());
        v.extend(paint::specs());
        v.extend(warp_stab::specs());
        v.extend(camera_tracker::specs());
        v.extend(face_track::specs());
        v.extend(roto::specs());
        v.extend(smooth_spectrum::specs());
        v.extend(autoreframe::specs());
        v.extend(faceblur::specs()); // Blur Faces
        v.extend(ai_filters::specs());
        v.extend(ai_upscale::specs());
        // Mattes and object detection.
        v.extend(ai_matte::specs());
        v.extend(ai_detect::specs());
        v.extend(object_matte::specs());
        v.extend(autocutout::specs());
        // Rack audio effects.
        v.extend(audio_rack::specs());
        // Radiant Glow.
        v.extend(radiant_glow::specs());
        // Peak Glow.
        v.extend(peak_glow::specs());
        // Flicker.
        v.extend(flicker::specs());
        // Bokeh Blur.
        v.extend(bokeh::specs());
        // Facet Trace.
        v.extend(facet::specs());
        // Pin Field 3D.
        v.extend(pinfield::specs());
        visualiser::add_source_param(&mut v); // Audio Spectrum / Waveform's Audio Source
        v.extend(outline::specs());
        v.retain(|s| !curation::REMOVED.contains(&s.id)); // Out of the build (§9)
        v.sort_by(|a, b| a.category.cmp(b.category).then(a.name.cmp(b.name)));
        for s in v.iter_mut() {
            if GPU_EFFECTS.contains(&s.id) {
                s.gpu = true;
            }
        }
        v
    })
}

/// A built-in effect or a registered plug-in by id.
pub fn find(id: &str) -> Option<&'static EffectSpec> {
    registry()
        .iter()
        .find(|s| s.id == id)
        .or_else(|| plugin::plugins().into_iter().find(|s| s.id == id))
        // Hollistic: Flow Retime is out of the registry (no menu, no browser, no apply) but an
        // old project's instance and Fill frames' implicit one still render through it.
        .or_else(|| if id == flow_retime::ID { flow_retime::spec() } else { None })
}

/// Every effect: the built-ins ([`registry`]) and the registered plug-ins
/// ([`plugin::register_plugin`]), sorted by category then name.
pub fn all() -> Vec<&'static EffectSpec> {
    let plugins = plugin::plugins();
    let mut v: Vec<&'static EffectSpec> = registry().iter().collect();
    if !plugins.is_empty() {
        v.extend(plugins);
        v.sort_by(|a, b| a.category.cmp(b.category).then(a.name.cmp(b.name)));
    }
    v
}

/// Effects & Presets categories: [`CATEGORIES`] then the plug-ins' own, alphabetically.
pub fn categories() -> Vec<&'static str> {
    let mut v: Vec<&'static str> = CATEGORIES.to_vec();
    let mut extra: Vec<&'static str> = plugin::plugins().iter().map(|s| s.category).filter(|c| !CATEGORIES.contains(c)).collect();
    extra.sort_unstable();
    extra.dedup();
    v.extend(extra);
    v
}

/// Legacy display names accepted for saved scripts and searches. Never display these as
/// native feature names; stable effect IDs and external format match names stay unchanged.
const ALIASES: &[(&str, &[&str])] = &[
    ("ec.sim.ccballaction", &["CC Ball Action"]),
    ("ec.distort.ccbendit", &["CC Bend It"]),
    ("ec.distort.ccbender", &["CC Bender"]),
    ("ec.distort.ccblobbylize", &["CC Blobbylize"]),
    ("ec.stylize.ccblockload", &["CC Block Load"]),
    ("ec.sim.ccbubbles", &["CC Bubbles"]),
    ("ec.stylize.ccburnfilm", &["CC Burn Film"]),
    ("ec.color.cccolorneutralizer", &["CC Color Neutralizer"]),
    ("ec.color.cccoloroffset", &["CC Color Offset"]),
    ("ec.channel.cccomposite", &["CC Composite"]),
    ("ec.blur.cccross", &["CC Cross Blur"]),
    ("ec.perspective.cccylinder", &["CC Cylinder"]),
    ("ec.sim.ccdrizzle", &["CC Drizzle"]),
    ("ec.perspective.ccenvironment", &["CC Environment"]),
    ("ec.distort.ccflomotion", &["CC Flo Motion"]),
    ("ec.time.ccforcemotionblur", &["CC Force Motion Blur"]),
    ("ec.stylize.ccglass", &["CC Glass"]),
    ("ec.transition.ccglasswipe", &["CC Glass Wipe"]),
    ("ec.generate.ccgluegun", &["CC Glue Gun"]),
    ("ec.transition.ccgridwipe", &["CC Grid Wipe"]),
    ("ec.distort.ccgriddler", &["CC Griddler"]),
    ("ec.sim.cchair", &["CC Hair"]),
    ("ec.stylize.cchextile", &["CC HexTile"]),
    ("ec.transition.ccimagewipe", &["CC Image Wipe"]),
    ("ec.transition.ccjaws", &["CC Jaws"]),
    ("ec.stylize.cckaleida", &["CC Kaleida"]),
    ("ec.color.cckernel", &["CC Kernel"]),
    ("ec.distort.cclens", &["CC Lens"]),
    ("ec.generate.cclightburst", &["CC Light Burst 2.5"]),
    ("ec.generate.cclightrays", &["CC Light Rays"]),
    ("ec.generate.cclightsweep", &["CC Light Sweep"]),
    ("ec.transition.cclightwipe", &["CC Light Wipe"]),
    ("ec.transition.cclinesweep", &["CC Line Sweep"]),
    ("ec.stylize.ccmrsmoothie", &["CC Mr. Smoothie"]),
    ("ec.utility.ccoverbrights", &["CC Overbrights"]),
    ("ec.distort.ccpageturn", &["CC Page Turn"]),
    ("ec.sim.ccparticlesystems2", &["CC Particle Systems II"]),
    ("ec.sim.ccparticleworld", &["CC Particle World"]),
    ("ec.sim.ccpixelpolly", &["CC Pixel Polly"]),
    ("ec.stylize.ccplastic", &["CC Plastic"]),
    ("ec.distort.ccpowerpin", &["CC Power Pin"]),
    ("ec.blur.ccradial", &["CC Radial Blur"]),
    ("ec.blur.ccradialfast", &["CC Radial Fast Blur"]),
    ("ec.transition.ccradialscalewipe", &["CC Radial ScaleWipe"]),
    ("ec.sim.ccrainfall", &["CC Rainfall"]),
    ("ec.stylize.ccrepetile", &["CC RepeTile"]),
    ("ec.distort.ccripplepulse", &["CC Ripple Pulse"]),
    ("ec.transition.ccscalewipe", &["CC Scale Wipe"]),
    ("ec.sim.ccscatterize", &["CC Scatterize"]),
    ("ec.key.ccsimplewireremoval", &["CC Simple Wire Removal"]),
    ("ec.distort.ccslant", &["CC Slant"]),
    ("ec.distort.ccsmear", &["CC Smear"]),
    ("ec.sim.ccsnowfall", &["CC Snowfall"]),
    ("ec.perspective.ccsphere", &["CC Sphere"]),
    ("ec.distort.ccsplit", &["CC Split"]),
    ("ec.distort.ccsplit2", &["CC Split 2"]),
    ("ec.perspective.ccspotlight", &["CC Spotlight"]),
    ("ec.sim.ccstarburst", &["CC Star Burst"]),
    ("ec.generate.ccthreads", &["CC Threads"]),
    ("ec.stylize.ccthreshold", &["CC Threshold"]),
    ("ec.stylize.ccthresholdrgb", &["CC Threshold RGB"]),
    ("ec.distort.cctiler", &["CC Tiler"]),
    ("ec.color.cctoner", &["CC Toner"]),
    ("ec.transition.cctwister", &["CC Twister"]),
    ("ec.blur.ccvector", &["CC Vector Blur"]),
    ("ec.stylize.ccvignette", &["CC Vignette"]),
    ("ec.transition.ccwarpomatic", &["CC WarpoMatic"]),
    ("ec.time.ccwidetime", &["CC Wide Time"]),
    ("ec.color.lumetri", &["Lumetri Color"]),
    ("ec.obsolete.mochashape", &["Mocha shape", "mocha shape"]),
    ("ec.keying.keylight", keylight::KEYLIGHT_ALIASES),
];

/// Other names effect `id` answers to (in [`lookup`] and searches).
pub fn aliases(id: &str) -> &'static [&'static str] {
    ALIASES.iter().find(|(i, _)| *i == id).map_or(&[], |(_, a)| a)
}

/// Search (Effects & Presets, `effect.list`): the display name or one of its [`aliases`]
/// contains `query` (lowercase).
pub fn name_matches(spec: &EffectSpec, query: &str) -> bool {
    std::iter::once(spec.name).chain(aliases(spec.id).iter().copied()).any(|n| n.to_lowercase().contains(query))
        || SEARCH_TERMS.iter().any(|(id, terms)| *id == spec.id && terms.iter().any(|t| t.contains(query)))
}

/// Words a user types for what an effect does (searches only; [`lookup`] ignores them).
const SEARCH_TERMS: &[(&str, &[&str])] = &[
    ("ec.color.lumetri", &["look", "teal", "orange", "cinematic", "grade", "grading"]),
    ("ec.generate.lensflare", &["flash", "muzzle", "glint"]),
    ("ec.generate.cclightburst", &["flash", "muzzle", "rays"]),
    // What a user types for a voice waveform / audiogram.
    ("ec.generate.audiowaveform", &["audiogram", "visualizer", "visualiser", "sound wave", "vu"]),
    ("ec.generate.audiospectrum", &["audiogram", "visualizer", "visualiser", "sound wave", "vu"]),
    ("ec.generate.smoothspectrum", &["audiogram", "visualizer", "visualiser", "sound wave", "vu"]),
];

/// Find by id or (case-insensitive) display name.
pub fn lookup(name_or_id: &str) -> Option<&'static EffectSpec> {
    lookup_any(name_or_id).filter(|s| s.id != flow_retime::ID) // Hollistic: Flow Retime can't be applied
}

fn lookup_any(name_or_id: &str) -> Option<&'static EffectSpec> {
    find(name_or_id)
        .or_else(|| all().into_iter().find(|s| s.name.eq_ignore_ascii_case(name_or_id)))
        .or_else(|| ALIASES.iter().find(|(_, names)| names.iter().any(|a| a.eq_ignore_ascii_case(name_or_id))).and_then(|(id, _)| find(id)))
        .or_else(|| {
            // Display names of earlier versions.
            migrate::EFFECT_NAME_ALIASES.iter().find(|(old, _)| old.eq_ignore_ascii_case(name_or_id)).and_then(|(_, id)| find(id))
        })
}

/// A parameter's default value on a layer of `layer_size` (point defaults are fractions of the
/// layer size).
pub fn default_value(ps: &ParamSpec, layer_size: [f64; 2]) -> Value {
    match (&ps.ui, &ps.default) {
        (ParamUi::Point, Value::Vec2(f)) => Value::Vec2([f[0] * layer_size[0], f[1] * layer_size[1]]),
        _ => ps.default.clone(),
    }
}

/// Options of a layer parameter's source popup (After Effects shows it next to the layer
/// popup): what of the chosen layer the effect sees.
pub const LAYER_SOURCE_OPTIONS: [&str; 3] = ["Source", "Masks", "Effects & Masks"];

/// Id of the hidden companion parameter holding layer parameter `id`'s source choice (an index
/// into [`LAYER_SOURCE_OPTIONS`]).
pub fn layer_source_id(id: &str) -> String {
    format!("{id}Source")
}

/// Build the property group for a new instance of an effect.
pub fn instantiate(spec: &EffectSpec, ids: &mut Ids, instance_name: &str, layer_size: [f64; 2]) -> PropGroup {
    let mut g = ids.group(spec.id, instance_name);
    g.kind = GroupKind::Effect { effect: spec.id.to_string() };
    for ps in &spec.params {
        let default = default_value(ps, layer_size);
        // `group/sub/param` ids nest the parameter in twirl-down groups (Warp Stabilizer's
        // Stabilization / Borders / Advanced).
        let (path, leaf) = ps.id.rsplit_once('/').map(|(g, l)| (Some(g), l)).unwrap_or((None, ps.id));
        let mut pr = Property::new(ids.alloc(), leaf, ps.name, default).with_ui(ps.ui.clone());
        if matches!(ps.ui, ParamUi::Point) {
            pr.spatial = true;
        }
        if matches!(ps.ui, ParamUi::Checkbox | ParamUi::Popup { .. } | ParamUi::Layer) {
            pr.hold_only = true;
        }
        match path.and_then(|path| nested_group(&mut g, ids, path)) {
            Some(sub) => sub.children.push(pr.into()),
            None => g.children.push(pr.into()),
        }
        // Layer parameters carry a source choice (Source / Masks / Effects & Masks) unless the
        // effect declares its own (with its own default).
        // A grouped layer parameter's companion sits next to it in its group, so it flattens
        // to `group/paramSource` = `layer_source_id("group/param")`.
        let sid = layer_source_id(ps.id);
        if matches!(ps.ui, ParamUi::Layer) && !spec.params.iter().any(|q| q.id == sid) {
            let mut src = Property::new(ids.alloc(), &layer_source_id(leaf), &format!("{} Source", ps.name), Value::Enum(2)).with_ui(ParamUi::Hidden);
            src.hold_only = true;
            match path.and_then(|path| nested_group(&mut g, ids, path)) {
                Some(sub) => sub.children.push(src.into()),
                None => g.children.push(src.into()),
            }
        }
    }
    g
}

/// Display names of twirl-down parameter groups (`group/param` spec ids) by match id, for
/// effects without their own table.
pub const PARAM_GROUPS: &[(&str, &str)] = &[
    // Color Correction: Exposure, Levels (Individual Controls), Change to Color, Colorama,
    // Shadow/Highlight, Color Grading.
    ("master", "Master"),
    ("rgb", "RGB"),
    ("red", "Red"),
    ("green", "Green"),
    ("blue", "Blue"),
    ("alpha", "Alpha"),
    ("toleranceGroup", "Tolerance"),
    ("inputPhase", "Input Phase"),
    ("outputCycle", "Output Cycle"),
    ("modify", "Modify"),
    ("pixelSelection", "Pixel Selection"),
    ("masking", "Masking"),
    ("details", "Details"),
    ("reds", "Reds"),
    ("yellows", "Yellows"),
    ("greens", "Greens"),
    ("cyans", "Cyans"),
    ("blues", "Blues"),
    ("magentas", "Magentas"),
    ("whites", "Whites"),
    ("neutrals", "Neutrals"),
    ("blacks", "Blacks"),
    ("moreOptions", "More Options"),
    ("basicCorrection", "Basic Correction"),
    ("whiteBalance", "White Balance"),
    ("tone", "Tone"),
    ("creative", "Creative"),
    ("adjustments", "Adjustments"),
    ("curves", "Curves"),
    ("colorWheels", "Color Wheels"),
    ("vignette", "Vignette"),
    ("rgbCurves", "RGB Curves"),
    ("hueSaturationCurves", "Hue Saturation Curves"),
    ("hslSecondary", "HSL Secondary"),
    ("key", "Key"),
    ("refine", "Refine"),
    ("correction", "Correction"),
    // Camera Lens Blur.
    ("irisProperties", "Iris Properties"),
    ("highlight", "Highlight"),
    ("blurMap", "Blur Map"),
    // Numbers.
    ("format", "Format"),
    ("fillAndStroke", "Fill and Stroke"),
    // Stylize: Cartoon, Roughen Edges.
    ("fill", "Fill"),
    ("edge", "Edge"),
    ("evolutionOptions", "Evolution Options"),
    // Noise & Grain: Fractal / Turbulent Noise, Add / Match Grain, Remove Grain, Noise Alpha.
    ("transform", "Transform"),
    ("subSettings", "Sub Settings"),
    ("tweaking", "Tweaking"),
    ("channelIntensities", "Channel Intensities"),
    ("channelSize", "Channel Size"),
    ("color", "Color"),
    ("application", "Application"),
    ("animation", "Animation"),
    ("noiseReductionSettings", "Noise Reduction Settings"),
    ("fineTuning", "Fine Tuning"),
    ("unsharpMask", "Unsharp Mask"),
    ("noiseOptions", "Noise Options (Animation)"),
    ("previewRegion", "Preview Region"),
    ("sampling", "Sampling"),
    ("temporalFiltering", "Temporal Filtering"),
    // Time: Timewarp.
    ("tuning", "Tuning"),
    ("motionBlur", "Motion Blur"),
    ("smoothing", "Smoothing"),
    ("weighting", "Weighting"),
    ("sourceCrops", "Source Crops"),
    // Simulation.
    ("extras", "Extras"),
    ("effectCamera", "Effect Camera"),
    ("wiggle", "Wiggle"),
    ("light", "Light"),
    ("shading", "Shading"),
    ("producer", "Producer"),
    ("physics", "Physics"),
    ("directionAxis", "Direction Axis"),
    ("gravityVector", "Gravity Vector"),
    ("particle", "Particle"),
    ("hairfallMap", "Hairfall Map"),
    ("hairColor", "Hair Color"),
    ("bottom", "Bottom"),
    ("water", "Water"),
    ("sky", "Sky"),
    ("lighting", "Lighting"),
    ("material", "Material"),
    ("shape", "Shape"),
    ("force1", "Force 1"),
    ("force2", "Force 2"),
    ("bubbles", "Bubbles"),
    ("rendering", "Rendering"),
    ("flowMap", "Flow Map"),
    ("heightMapControls", "Height Map Controls"),
    ("wireframeControls", "Wireframe Controls"),
    ("ground", "Ground"),
    ("geometric", "Geometric Distortion"),
    ("target", "Target Point"),
    ("simulation", "Simulation"),
    ("producer1", "Producer 1"),
    ("producer2", "Producer 2"),
    ("xPosition", "X Position"),
    ("yPosition", "Y Position"),
    ("zPosition", "Z Position"),
    ("xRotation", "X Rotation"),
    ("yRotation", "Y Rotation"),
    ("zRotation", "Z Rotation"),
    ("xScale", "X Scale"),
    ("yScale", "Y Scale"),
    ("cameraPosition", "Camera Position"),
    ("cornerPins", "Corner Pins"),
    ("positionJitter", "Position Jitter"),
    ("rotationJitter", "Rotation Jitter"),
    ("textures", "Textures"),
    ("gradient", "Gradient"),
    ("cannon", "Cannon"),
    ("grid", "Grid"),
    ("layerExploder", "Layer Exploder"),
    ("layerMap", "Layer Map"),
    ("gravity", "Gravity"),
    ("repel", "Repel"),
    ("wall", "Wall"),
    ("persistentPropertyMapper", "Persistent Property Mapper"),
    ("ephemeralPropertyMapper", "Ephemeral Property Mapper"),
    ("particleExploder", "Particle Exploder"),
    ("affects", "Affects"),
    ("options", "Options"),
    // Keying, Matte, Obsolete (Screen Color Key's groups are in `keylight::GROUPS`).
    ("ultraSettings", "Ultra Settings"),
    ("additionalForeground", "Additional Foreground"),
    ("additionalBackground", "Additional Background"),
    ("cleanupForeground", "Cleanup Foreground"),
    ("cleanupBackground", "Cleanup Background"),
    ("cleanupForeground1", "Cleanup Foreground 1"),
    ("cleanupForeground2", "Cleanup Foreground 2"),
    ("cleanupForeground3", "Cleanup Foreground 3"),
    ("cleanupForeground4", "Cleanup Foreground 4"),
    ("cleanupForeground5", "Cleanup Foreground 5"),
    ("cleanupForeground6", "Cleanup Foreground 6"),
    ("cleanupForeground7", "Cleanup Foreground 7"),
    ("cleanupForeground8", "Cleanup Foreground 8"),
    ("cleanupForeground9", "Cleanup Foreground 9"),
    ("cleanupForeground10", "Cleanup Foreground 10"),
    ("cleanupBackground1", "Cleanup Background 1"),
    ("cleanupBackground2", "Cleanup Background 2"),
    ("cleanupBackground3", "Cleanup Background 3"),
    ("cleanupBackground4", "Cleanup Background 4"),
    ("cleanupBackground5", "Cleanup Background 5"),
    ("cleanupBackground6", "Cleanup Background 6"),
    ("cleanupBackground7", "Cleanup Background 7"),
    ("cleanupBackground8", "Cleanup Background 8"),
    ("cleanupBackground9", "Cleanup Background 9"),
    ("cleanupBackground10", "Cleanup Background 10"),
    ("fillAndStroke", "Fill and Stroke"),
    ("pathOptions", "Path Options"),
    ("controlPoints", "Control Points"),
    ("character", "Character"),
    ("orientation", "Orientation"),
    ("paragraph", "Paragraph"),
    ("preview", "Preview"),
    ("jitterSettings", "Jitter Settings"),
    // Generate.
    ("positionsColors", "Positions & Colors"),
    ("feather", "Feather"),
    ("tilingOptions", "Tiling Options"),
    ("polygon", "Polygon"),
    ("waveMotion", "Wave Motion"),
    ("waveStroke", "Stroke"),
    ("imageContour", "Image Contour"),
    ("waveMask", "Mask"),
    ("coreSettings", "Core Settings"),
    ("glowSettings", "Glow Settings"),
    ("expertSettings", "Expert Settings"),
    ("mandelbrot", "Mandelbrot"),
    ("julia", "Julia"),
    ("postInversionOffset", "Post-Inversion Offset"),
    ("fractalColor", "Color"),
    ("highQualitySettings", "High Quality Settings"),
    ("edgeOptions", "Edge Options"),
    ("strokeOptions", "Stroke Options"),
    ("followBox", "Follow Box"), // Flow Retime
    ("guides", "Guides"),        // Flow Retime
    // The signature effects' groups: Jolt, Flicker, Bokeh Blur.
    ("trigger", "Trigger"),
    ("shutter", "Shutter"),
    ("channels", "Channels"),
    ("edges", "Edges"),
    ("targets", "Targets"),
    ("spatial", "Spatial"),
    ("dropouts", "Dropouts"),
    ("aperture", "Aperture"),
    ("highlights", "Highlights"),
    ("motionBlur", "Motion Blur"), // Flow Retime
    ("include", "Include Masks"),  // Remove Background
    ("exclude", "Exclude Masks"),  // Remove Background
    ("axis", "Axis"),              // Jolt
    // Facet Trace.
    ("camera", "Camera"),
    ("texture", "Texture"),
    ("emitter", "Emitter"),
    ("palette", "Palette"),
    ("build", "Build"),
    ("contours", "Contours"),
    ("extrude", "Extrude"),
    ("motion", "Motion"),
    ("shatter", "Shatter"),
    ("stroke", "Stroke"),
    ("keyed", "Keyed Slide"), // Jolt
];

/// Display names of nested parameter groups by match id.
fn group_name(m: &str) -> &str {
    warp_stab::GROUPS
        .iter()
        .chain(roto::GROUPS)
        .chain(object_matte::GROUPS)
        .chain(keylight::GROUPS)
        .chain(PARAM_GROUPS)
        .find(|(id, _)| *id == m)
        .map(|(_, n)| *n)
        .unwrap_or(m)
}

/// The nested group at `path` (`borders/autoScale`) under `g`, created on first use.
fn nested_group<'a>(g: &'a mut PropGroup, ids: &mut Ids, path: &str) -> Option<&'a mut PropGroup> {
    let (first, rest) = match path.split_once('/') {
        Some((a, b)) => (a, Some(b)),
        None => (path, None),
    };
    if g.sub(first).is_none() {
        g.children.push(ids.group(first, group_name(first)).into());
    }
    let sub = g.sub_mut(first)?;
    match rest {
        Some(r) => nested_group(sub, ids, r),
        None => Some(sub),
    }
}

/// Effects the GPU compositor (`effectcraft-gpu`) implements with the CPU effect's semantics
/// (GPU Acceleration; the Effects & Presets GPU badge). Expression controls are
/// pass-throughs and count as GPU effects too.
pub const GPU_EFFECTS: &[&str] = &[
    // Auto Reframe only moves the buffer's offset.
    autoreframe::ID,
    "ec.blur.gaussian",
    "ec.blur.fastbox",
    "ec.blur.directional",
    "ec.stylize.glow",
    "ec.color.levels",
    "ec.color.curves",
    "ec.color.huesaturation",
    "ec.color.tint",
    "ec.generate.fill",
    "ec.generate.gradientramp",
    "ec.noise.fractal",
    "ec.perspective.dropshadow",
    "ec.color.brightnesscontrast",
    "ec.color.exposure",
    "ec.channel.invert",
    "ec.distort.transform",
    "ec.distort.turbulentdisplace",
    "ec.distort.displacementmap",
    "ec.distort.wavewarp",
    "ec.distort.ripple",
    "ec.distort.twirl",
    "ec.distort.bulge",
    "ec.distort.cclens",
    "ec.distort.meshwarp",
    "ec.stylize.mosaic",
    "ec.stylize.findedges",
    "ec.stylize.emboss",
    // Blur, transition and generate family (effectcraft-gpu `fx_generate`).
    "ec.blur.radial",
    "ec.blur.cameralens",
    "ec.blur.ccradialfast",
    "ec.transition.venetian",
    "ec.transition.linearwipe",
    "ec.transition.radialwipe",
    "ec.transition.gradientwipe",
    "ec.generate.cellpattern",
    "ec.generate.checkerboard",
    "ec.generate.grid",
    "ec.generate.fourcolor",
    "ec.noise.noise",
    "ec.noise.addgrain",
    // effectcraft-gpu fx_color
    "ec.color.colorbalance",
    "ec.color.vibrance",
    "ec.color.lumetri",
    "ec.color.blackwhite",
    "ec.color.tritone",
    "ec.color.colorama",
    "ec.color.channelmixer",
    "ec.color.selectivecolor",
    "ec.key.linearcolor",
    "ec.keying.keylight",
    // effectcraft-gpu fx_key (keying, matte, channel)
    "ec.key.colorrange",
    "ec.key.extract",
    "ec.key.differencematte",
    "ec.key.colordifference",
    "ec.key.screen",
    "ec.key.advancedspill",
    "ec.key.keycleaner",
    "ec.key.unmult",
    "ec.matte.simplechoker",
    "ec.matte.mattechoker",
    "ec.matte.refinesoft",
    "ec.matte.refinehard",
    "ec.channel.setmatte",
    "ec.channel.setchannels",
    "ec.channel.shiftchannels",
    "ec.channel.removecolormatting",
    "ec.channel.arithmetic",
    "ec.channel.solidcomposite",
    "ec.channel.combiner",
    "ec.channel.blend",
    "ec.channel.calculations",
    "ec.channel.compoundarithmetic",
    // effectcraft-gpu fx_tone (colour correction)
    "ec.color.levelsic",
    "ec.color.gammapedestalgain",
    "ec.color.photofilter",
    "ec.color.changecolor",
    "ec.color.changetocolor",
    "ec.color.leavecolor",
    "ec.color.broadcast",
    "ec.color.colorbalancehls",
    "ec.color.videolimiter",
    "ec.color.psarbitrarymap",
    "ec.color.cctoner",
    "ec.color.cccoloroffset",
    "ec.color.cckernel",
    "ec.color.autolevels",
    "ec.color.autocontrast",
    "ec.color.autocolor",
    "ec.color.equalize",
    "ec.color.shadowhighlight",
    "ec.color.cccolorneutralizer",
    "ec.color.colorstabilizer",
    // effectcraft-gpu fx_stylize (stylize, distort)
    "ec.stylize.posterize",
    "ec.stylize.threshold",
    "ec.stylize.ccthreshold",
    "ec.stylize.ccthresholdrgb",
    "ec.stylize.strobe",
    "ec.stylize.ccvignette",
    "ec.stylize.scatter",
    "ec.stylize.brushstrokes",
    "ec.stylize.roughenedges",
    "ec.stylize.texturize",
    "ec.stylize.motiontile",
    "ec.stylize.cckaleida",
    "ec.stylize.ccrepetile",
    "ec.distort.mirror",
    "ec.distort.offset",
    "ec.distort.polar",
    "ec.distort.spherize",
    "ec.distort.cornerpin",
    "ec.distort.opticscompensation",
    "ec.distort.magnify",
    "ec.distort.ccslant",
    "ec.distort.ccsmear",
    "ec.distort.ccsplit",
    "ec.distort.ccsplit2",
    "ec.distort.cctiler",
    "ec.distort.ccgriddler",
    "ec.distort.ccripplepulse",
    "ec.distort.ccpowerpin",
    "ec.distort.ccflomotion",
    // effectcraft-gpu fx_noise (noise, blur, time)
    "ec.noise.turbulent",
    "ec.noise.median",
    "ec.noise.dustscratches",
    "ec.noise.removegrain",
    "ec.noise.noisealpha",
    "ec.noise.noisehls",
    "ec.noise.noisehlsauto",
    "ec.blur.smart",
    "ec.blur.bilateral",
    "ec.blur.sharpen",
    "ec.blur.unsharp",
    "ec.blur.compound",
    "ec.blur.channel",
    "ec.channel.minimax",
    "ec.time.echo",
    "ec.time.posterizetime",
    // effectcraft-gpu fx_warp (warps, cartoon)
    "ec.distort.warp",
    "ec.distort.bezierwarp",
    "ec.distort.ccbendit",
    "ec.distort.ccpageturn",
    "ec.distort.smear",
    "ec.distort.reshape",
    "ec.stylize.coloremboss",
    "ec.stylize.cartoon",
    // effectcraft-gpu fx_extra (shapes, bevels)
    "ec.generate.circle",
    "ec.generate.ellipse",
    "ec.transition.iriswipe",
    "ec.perspective.bevelalpha",
    "ec.perspective.beveledges",
    // Colour management.
    "ec.utility.applylut",
    "ec.utility.colorprofileconverter",
    // Simulation render passes.
    "ec.sim.ccrainfall",
    "ec.sim.ccsnowfall",
    "ec.sim.ccstarburst",
    "ec.sim.ccbubbles",
    "ec.sim.ccdrizzle",
    "ec.sim.cchair",
    "ec.sim.shatter",
    "ec.sim.carddance",
    "ec.transition.cardwipe",
    // effectcraft-gpu fx_particles (particle render passes)
    "ec.sim.ccparticleworld",
    "ec.sim.ccparticlesystems2",
    "ec.sim.ccballaction",
    "ec.sim.ccpixelpolly",
    "ec.sim.ccscatterize",
    "ec.noise.curlnoise",
    // effectcraft-gpu fx_light (the CC light family)
    "ec.generate.cclightrays",
    "ec.generate.cclightburst",
    "ec.generate.cclightsweep",
    "ec.transition.cclightwipe",
    // effectcraft-gpu fx_transition (transitions, perspective)
    "ec.transition.blockdissolve",
    "ec.transition.ccglasswipe",
    "ec.transition.ccgridwipe",
    "ec.transition.ccimagewipe",
    "ec.transition.ccjaws",
    "ec.transition.cclinesweep",
    "ec.transition.ccradialscalewipe",
    "ec.transition.ccscalewipe",
    "ec.transition.cctwister",
    "ec.transition.ccwarpomatic",
    "ec.perspective.radialshadow",
    "ec.distort.ccbender",
    "ec.distort.ccblobbylize",
    "ec.perspective.cccylinder",
    "ec.perspective.ccsphere",
    "ec.perspective.ccspotlight",
    "ec.perspective.ccenvironment",
    "ec.perspective.3dglasses",
    // effectcraft-gpu fx_text (glyph coverage rasterised on the CPU)
    "ec.text.numbers",
    "ec.text.timecode",
    // effectcraft-gpu fx_time (frames fetched by the host, combined on the GPU)
    "ec.time.timedifference",
    "ec.time.timedisplacement",
    "ec.time.ccforcemotionblur",
    "ec.time.ccwidetime",
    "ec.time.pixelmotionblur",
    "ec.time.timewarp",
    // effectcraft-gpu fx_pixel2 (pixel ports, part C)
    "ec.blur.cccross",
    "ec.blur.ccradial",
    "ec.blur.ccvector",
    "ec.channel.cccomposite",
    "ec.color.colorlink",
    "ec.utility.cineon",
    "ec.utility.hdrcompander",
    "ec.utility.hdrcompression",
    "ec.utility.growbounds",
    "ec.utility.ccoverbrights",
    "ec.stylize.ccblockload",
    "ec.stylize.ccburnfilm",
    "ec.stylize.ccglass",
    "ec.stylize.cchextile",
    "ec.stylize.ccmrsmoothie",
    "ec.stylize.ccplastic",
    "ec.key.innerouter",
    "ec.key.ccsimplewireremoval",
    // effectcraft-gpu fx_gen2 (generators, part C: CPU plans rasterised on the GPU)
    "ec.generate.advancedlightning",
    "ec.generate.beam",
    "ec.generate.lensflare",
    "ec.generate.radiowaves",
    "ec.generate.vegas",
    "ec.generate.stroke",
    "ec.generate.scribble",
    "ec.generate.writeon",
    "ec.generate.paintbucket",
    "ec.generate.eyedropperfill",
    "ec.generate.ccgluegun",
    "ec.generate.ccthreads",
    "ec.generate.audiospectrum",
    "ec.generate.audiowaveform",
    // The weight-free restoration filters.
    ai_filters::SHARPEN_ID,
    ai_filters::LINE_DARKEN_ID,
    ai_filters::LINE_THIN_ID,
    radiant_glow::ID,
    flicker::ID,
    bokeh::ID,
    facet::ID,
    // Motion Weighted / Cel Synth synthesise on the GPU (the other modes on the CPU).
    flow_retime::ID,
    pinfield::ID,
    // Model ▸ Classic (no AI), and Auto meaning it, upscale on the GPU (the models on the CPU).
    ai_upscale::ID,
    // Hollistic: the homography methods (one-click Stabilize's Position, Scale, Rotation) warp on
    // the GPU; Subspace Warp, Synthesize Edges and Show Track Points on the CPU (`gpu_declines`).
    warp_stab::ID,
];

/// Whether the GPU declines effect `id` of [`GPU_EFFECTS`] for its settings
/// (AI Upscale with a model, or Show ▸ Compare; Warp Stabilizer's Subspace Warp, Synthesize Edges
/// or Show Track Points: the CPU renders them). The renderer runs such a
/// step on the CPU without sending it to the GPU, so the GPU effects of its run stay on the GPU
/// (a run with it failed every frame and went to the CPU whole). `params` is asked only for such
/// an effect.
pub fn gpu_declines(id: &str, params: &mut dyn FnMut() -> Params) -> bool {
    gpu_declines_reads_params(id) && gpu_declines_given(id, &params())
}

/// Whether [`gpu_declines`] reads the instance's parameters for effect `id` (otherwise it never
/// declines it).
pub fn gpu_declines_reads_params(id: &str) -> bool {
    matches!(id, ai_upscale::ID | warp_stab::ID)
}

/// [`gpu_declines`] with the instance's parameters already evaluated: a renderer that evaluates
/// them once per frame passes them by reference (Warp Stabilizer's parameters hold its whole
/// analysis, megabytes of text that every evaluation copies).
pub fn gpu_declines_given(id: &str, params: &Params) -> bool {
    match id {
        ai_upscale::ID => ai_upscale::gpu_declines(params),
        warp_stab::ID => warp_stab::gpu_declines(params),
        _ => false,
    }
}

/// Effects that can read [`EffectHost::comp_scene`] (the comp camera or the first comp light):
/// their output changes when the camera, the lights or the layer's own transform move, so the
/// renderer's layer cache folds the comp scene into the key for these.
pub const READS_COMP_SCENE: &[&str] = &["ec.sim.carddance", "ec.sim.shatter", "ec.transition.cardwipe", "ec.sim.ccparticleworld", pinfield::ID];

/// Effects whose output depends on [`EffectCtx::time`] directly (not only through animated
/// parameters). The renderer's layer cache folds the layer time into the key for these.
/// The `time_dependence_is_declared` test checks the list against every registered effect.
pub const TIME_DEPENDENT: &[&str] = &[
    "ec.distort.wavewarp",
    "ec.distort.ripple",
    "ec.generate.radiowaves",
    "ec.stylize.scatter",
    "ec.stylize.strobe",
    "ec.noise.noise",
    "ec.noise.addgrain",
    // Remove Grain's temporal filtering reads neighbouring frames.
    "ec.noise.removegrain",
    "ec.noise.noisealpha",
    "ec.noise.noisehlsauto",
    "ec.text.timecode",
    "ec.text.numbers",
    // The audio visualisers read the Audio Layer's samples around the frame time.
    "ec.generate.audiospectrum",
    "ec.generate.audiowaveform",
    smooth_spectrum::ID,
    // Path Text's jitter changes every frame.
    // Time effects read neighbouring frames of the layer.
    "ec.time.echo",
    "ec.time.posterizetime",
    "ec.time.timedifference",
    "ec.time.timedisplacement",
    "ec.time.timewarp",
    "ec.time.ccforcemotionblur",
    "ec.time.ccwidetime",
    "ec.time.pixelmotionblur",
    // Refine mattes' Reduce Chatter / motion blur read neighbouring frames.
    "ec.matte.refinesoft",
    "ec.matte.refinehard",
    // Card Wipe's position / rotation jitter moves with time.
    "ec.transition.cardwipe",
    // Transform's motion blur and Radio Waves' birth parameters read the parameters at
    // other times.
    "ec.distort.transform",
    // And Write-on draws its stroke from its parameters over [0, t].
    "ec.generate.writeon",
    // Temporal Smoothing reads neighbouring frames.
    "ec.color.autolevels",
    "ec.color.autocontrast",
    "ec.color.autocolor",
    "ec.color.shadowhighlight",
    "ec.obsolete.mochashape",
    // Each frame gets its own stabilizing warp.
    warp_stab::ID,
    // The reframing window moves every frame.
    autoreframe::ID,
    faceblur::ID, // Blur Faces — the tracked faces move every frame.
    // Render Track Points draws each frame's solved points.
    camera_tracker::ID,
    // Each frame has its own segmentation.
    roto::ID,
    // The detected boxes change from frame to frame.
    ai_detect::DETECT_ID,
    object_matte::ID,
    // Flow Retime shows another source frame at each time.
    flow_retime::ID,
    // Wire Removal's Frame Offset reads the layer at another frame.
    "ec.key.ccsimplewireremoval",
    // Flicker's signal moves with the layer time.
    flicker::ID,
    // Bokeh Blur's Noise re-adds grain that changes every frame.
    bokeh::ID,
    // Facet Trace's Evolution / Jitter and Hold (the hold frame) follow the time.
    facet::ID,
    // Pin Field's noise moves and its audio modes follow the sound.
    pinfield::ID,
];

/// See [`TIME_DEPENDENT`].
pub fn is_time_dependent(id: &str) -> bool {
    // Simulations replay from layer time 0, so every frame differs even when the defaults
    // happen to look static at the test's two sample times.
    id.starts_with("ec.sim.") || TIME_DEPENDENT.contains(&id) || (!id.starts_with("ec.") && plugin::reads_other_times(id))
}

/// [`is_time_dependent`] for one instance, given its current values (`value` by
/// spec id): Bokeh Blur only while its Noise adds grain. The renderer's layer cache asks this.
/// And AI Upscale, not in [`TIME_DEPENDENT`] (Classic joins GPU runs), while its
/// model is temporal (RealViformer reads its chunk's earlier frames).
pub fn instance_time_dependent(id: &str, value: &dyn Fn(&str) -> Option<Value>) -> bool {
    match id {
        bokeh::ID => bokeh::time_dependent(value),
        ai_upscale::ID => ai_upscale::time_dependent(value),
        _ => is_time_dependent(id),
    }
}

/// The fork's effects that read their layer at other times (besides `ec.time.*`):
/// Facet Trace adds its id. The renderer's layer
/// cache treats them like Time effects (`render/src/cache.rs` `reads_other_times`: no cached
/// layer when an expression could read other layers at those times), and so does the frame
/// cache's migration on edits (`ui-egui` `frame_migrate`). one list with the dirty
/// spans' (`effectcraft_project::FORK_READS_OTHER_TIMES`): AI depth's window, Pin Field and a
/// temporal AI Upscale were missing here (9030-03).
pub const READS_OTHER_TIMES: &[&str] = effectcraft_project::FORK_READS_OTHER_TIMES;

/// Does effect `id` read its own parameters at earlier times (the stepped particle systems sample
/// their Birth Rate at every step)? Caches keyed on the current values can't see what an
/// expression returned then.
pub fn reads_param_history(id: &str) -> bool {
    matches!(id, "ec.sim.ccparticleworld" | "ec.sim.ccparticlesystems2")
}

/// Run an effect on a buffer.
pub fn apply(spec: &EffectSpec, ctx: &EffectCtx, buf: Buf) -> Buf {
    (spec.render)(ctx, buf)
}

/// Test helper: run effect `id` on `img` (scale 1, layer size = image size) with its defaults
/// overridden by `vals`, at layer time `time`, with an optional environment.
#[cfg(test)]
pub(crate) fn run_fx(id: &str, vals: &[(&str, Value)], img: Image, time: f64, env: EffectEnv) -> Buf {
    let s = find(id).unwrap_or_else(|| panic!("no effect {id}"));
    let size = [img.width as f64, img.height as f64];
    let mut params = Params { values: s.params.iter().map(|p| (p.id.to_string(), default_value(p, size))).collect() };
    for (k, v) in vals {
        assert!(params.values.contains_key(*k), "{id}: unknown param {k}");
        params.values.insert(k.to_string(), v.clone());
    }
    let ctx = EffectCtx { params: &params, time, layer_size: [img.width as f64, img.height as f64], seed: 1, adjustment: false, env };
    apply(s, &ctx, Buf { img, offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Corner Pin's growth spans the pinned quad, and past the side cap or the pixel
    /// budget it is cut by one factor instead of being dropped.
    #[test]
    fn grow_sides_spans_the_box_and_clamps_instead_of_giving_up() {
        let area = |w: u32, h: u32, s: [u32; 4]| (u64::from(w) + u64::from(s[0]) + u64::from(s[2])) * (u64::from(h) + u64::from(s[1]) + u64::from(s[3]));
        assert_eq!(grow_sides([-3.5, 2.0], [30.0, 40.2], 20, 10), Some([4, 0, 10, 31]));
        assert_eq!(grow_sides([1.0, 1.0], [19.0, 9.0], 20, 10), None, "already inside");
        assert_eq!(grow_sides([f64::NAN, 0.0], [30.0, 40.0], 20, 10), None);
        assert_eq!(grow_sides([0.0, 0.0], [f64::INFINITY, 40.0], 20, 10), None);
        // A pin near (16000, 16000) on a small layer: cut to the budget, still growing, in the same ratio.
        let s = grow_sides([0.0, 0.0], [16000.0, 16000.0], 20, 10).unwrap();
        assert!(s[2] > 1000 && s[3] > 1000 && area(20, 10, s) <= 1 << 24, "{s:?}");
        // An absurdly far pin is still bounded and still grows.
        let s = grow_sides([-1e12, -1e12], [1e12, 1e12], 1920, 1080).unwrap();
        assert!(s.iter().all(|&v| v > 0) && area(1920, 1080, s) <= 1 << 24, "{s:?}");
        assert!(1920 + u64::from(s[0]) + u64::from(s[2]) <= 16384);
        // A layer already past the side cap does not grow.
        assert_eq!(grow_sides([0.0, 0.0], [20000.0, 100.0], 17000, 50), None);
        // A degenerate quad (all four points equal) grows to its point only.
        let q = [[50.0, 30.0]; 4];
        let (lo, hi) = quad_bounds(&q);
        assert_eq!(grow_sides(lo, hi, 20, 10), Some([0, 0, 30, 20]));
    }

    /// A 20 × 20 layer with Fast Radial Blur's Center far away grows to at most 16 Mpx;
    /// big layers may still grow to four times their area, and small pads are untouched.
    #[test]
    fn padded_buffers_stay_within_the_budget() {
        let area = |w: u32, h: u32, p: u32| (u64::from(w) + 2 * u64::from(p)) * (u64::from(h) + 2 * u64::from(p));
        let far = radial_fast_pad((6500.0, 6500.0), 20, 20, 0.8);
        assert_eq!(far, 4096, "the effect asks for its full pad");
        let mut b = Buf { img: Image::new(20, 20), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 };
        b.pad(far);
        assert!(area(20, 20, 0) < area(b.img.width, b.img.height, 0) && area(b.img.width, b.img.height, 0) <= 1 << 24, "{}x{}", b.img.width, b.img.height);
        assert_eq!(b.offset, [f64::from((b.img.width - 20) / 2); 2], "the content keeps its place");
        let p = pad_within_budget(3840, 2160, 4096);
        assert!(p > 1000 && area(3840, 2160, p) <= 4 * 3840 * 2160 && area(3840, 2160, p + 1) > 4 * 3840 * 2160);
        assert_eq!(pad_within_budget(640, 360, 200), 200);
        assert_eq!(pad_within_budget(20, 20, 0), 0);
    }

    #[test]
    fn run_fx_passthrough() {
        let img = Image::filled(4, 3, [0.5, 0.25, 0.125, 1.0]);
        let out = run_fx("ec.control.slider", &[("slider", num(3.0))], img.clone(), 0.0, EffectEnv::default());
        assert_eq!(out.img.data, img.data);
    }

    #[test]
    fn pad_offset_follows_the_clamped_pad() {
        // Image::padded clamps a hostile pad to keep each side within MAX_PADDED_SIDE; the offset
        // must move by the pad actually applied, or the content drifts from its layer position.
        let mut img = Image::new(29_990, 2);
        img.set(0, 0, [1.0, 0.0, 0.0, 1.0]);
        let mut buf = Buf { img, offset: [3.0, 4.0], scale: 1.0, draw_scale: 1.0 };
        buf.pad(u32::MAX);
        // Width binds: (MAX_PADDED_SIDE - 29 990) / 2 = 5.
        assert_eq!(buf.offset, [8.0, 9.0]);
        let (x, y) = buf.to_px([-3.0, -4.0]);
        assert_eq!(buf.img.get(x as i64, y as i64), [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    #[ignore]
    fn dump_registry() {
        for s in registry() {
            println!("{} | {} | {}", s.category, s.name, s.id);
        }
    }

    #[test]
    fn registry_is_consistent() {
        let r = registry();
        assert!(r.len() >= 40, "{}", r.len());
        let mut ids = std::collections::HashSet::new();
        for s in r {
            assert!(ids.insert(s.id), "duplicate {}", s.id);
            assert!(CATEGORIES.contains(&s.category), "{} in unknown category {}", s.id, s.category);
            let mut pids = std::collections::HashSet::new();
            for p in &s.params {
                assert!(pids.insert(p.id), "{}: duplicate param {}", s.id, p.id);
            }
        }
    }

    /// Registry-wide parameter sanity: unique ids and names, non-empty display names, defaults
    /// of the right kind and inside their ranges, popup defaults inside their options.
    #[test]
    fn every_param_is_well_formed() {
        let mut problems = vec![];
        let mut names = std::collections::HashSet::new();
        for s in registry() {
            if s.name.trim().is_empty() {
                problems.push(format!("{}: empty display name", s.id));
            }
            if !names.insert(s.name) {
                problems.push(format!("{}: duplicate display name {}", s.id, s.name));
            }
            let mut ids = std::collections::HashSet::new();
            for p in &s.params {
                let at = format!("{} / {}", s.id, p.id);
                if !ids.insert(p.id) {
                    problems.push(format!("{at}: duplicate id"));
                }
                if p.id.is_empty() || p.id.contains(char::is_whitespace) {
                    problems.push(format!("{at}: bad id"));
                }
                if p.name.trim().is_empty() {
                    problems.push(format!("{at}: empty display name"));
                }
                match (&p.ui, &p.default) {
                    (ParamUi::Slider { min, max, slider_min, slider_max, .. }, d) => {
                        if !(min <= max && slider_min <= slider_max) {
                            problems.push(format!("{at}: inverted range"));
                        }
                        if !(slider_min >= min && slider_max <= max) {
                            problems.push(format!("{at}: slider range {slider_min}..{slider_max} outside valid range {min}..{max}"));
                        }
                        match d {
                            Value::Scalar(v) if v < min || v > max => problems.push(format!("{at}: default {v} outside {min}..{max}")),
                            Value::Scalar(_) => {}
                            d => problems.push(format!("{at}: slider default {d:?} is not a number")),
                        }
                    }
                    (ParamUi::Popup { options }, d) => {
                        if options.is_empty() || options.iter().any(|o| o.trim().is_empty()) {
                            problems.push(format!("{at}: empty popup option"));
                        }
                        let uniq: std::collections::HashSet<_> = options.iter().collect();
                        if uniq.len() != options.len() {
                            problems.push(format!("{at}: duplicate popup option"));
                        }
                        match d {
                            Value::Enum(i) if (*i as usize) < options.len() => {}
                            d => problems.push(format!("{at}: popup default {d:?} not among {} options", options.len())),
                        }
                    }
                    (ParamUi::Checkbox, d) if !matches!(d, Value::Bool(_)) => problems.push(format!("{at}: checkbox default {d:?}")),
                    (ParamUi::Color, d) if !matches!(d, Value::Color(_)) => problems.push(format!("{at}: color default {d:?}")),
                    (ParamUi::Point, d) if !matches!(d, Value::Vec2(_)) => problems.push(format!("{at}: point default {d:?}")),
                    (ParamUi::Point3, d) if !matches!(d, Value::Vec3(_)) => problems.push(format!("{at}: 3D point default {d:?}")),
                    (ParamUi::Layer, d) if !matches!(d, Value::Layer(_)) => problems.push(format!("{at}: layer default {d:?}")),
                    (ParamUi::Percent | ParamUi::Angle | ParamUi::Pixels | ParamUi::Number, d) if !matches!(d, Value::Scalar(_) | Value::Vec2(_)) => {
                        problems.push(format!("{at}: numeric default {d:?}"))
                    }
                    _ => {}
                }
            }
        }
        assert!(problems.is_empty(), "{} problems:\n{}", problems.len(), problems.join("\n"));
    }

    /// Every effect runs on a small image with its default parameters without panicking and
    /// keeps alpha in range.
    #[test]
    fn all_effects_run_with_defaults() {
        let mut img = Image::new(48, 32);
        for y in 0..32 {
            for x in 0..48 {
                let a = if (8..40).contains(&x) && (6..26).contains(&y) { 1.0 } else { 0.0 };
                img.set(x, y, [x as f32 / 48.0 * a, y as f32 / 32.0 * a, 0.5 * a, a]);
            }
        }
        for s in registry() {
            let params = Params { values: s.params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect() };
            let ctx = EffectCtx { params: &params, time: 0.5, layer_size: [48.0, 32.0], seed: 1, adjustment: false, env: Default::default() };
            let out = apply(s, &ctx, Buf { img: img.clone(), offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 });
            assert!(!out.img.is_empty(), "{}", s.id);
            assert!(out.img.data.iter().all(|p| p[3].is_finite() && p[3] >= -1e-4 && p[3] <= 1.0001), "{} alpha out of range", s.id);
        }
    }

    /// Effects that read the clock must be listed in `TIME_DEPENDENT`, or the layer cache would
    /// serve stale pixels. Render every effect at two times with default parameters (plus
    /// "random…" switches turned on) and require identical output from unlisted ones.
    #[test]
    fn time_dependence_is_declared() {
        let mut img = Image::new(40, 30);
        for y in 0..30 {
            for x in 0..40 {
                let a = if (6..34).contains(&x) && (5..25).contains(&y) { 1.0 } else { 0.3 };
                img.set(x, y, [((x * 7 + y * 3) % 11) as f32 / 11.0 * a, y as f32 / 30.0 * a, 0.4 * a, a]);
            }
        }
        let mut missing = vec![];
        for s in registry() {
            let mut params = Params { values: s.params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect() };
            for (k, v) in params.values.iter_mut() {
                if k.to_lowercase().contains("random") && matches!(v, Value::Bool(_)) {
                    *v = Value::Bool(true);
                }
            }
            let run = |t: f64| {
                let ctx = EffectCtx { params: &params, time: t, layer_size: [40.0, 30.0], seed: 7, adjustment: false, env: Default::default() };
                apply(s, &ctx, Buf { img: img.clone(), offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 }).img
            };
            let (a, b) = (run(0.0), run(1.37));
            if a != b && !is_time_dependent(s.id) {
                missing.push(s.id);
            }
        }
        assert!(missing.is_empty(), "these depend on time but are not in TIME_DEPENDENT: {missing:?}");
    }

    /// A host that tags the returned pixels with the requested mode (R = 0 source, 0.5 masks,
    /// 1 effects & masks).
    struct ModeHost;
    impl EffectHost for ModeHost {
        fn layer(&self, _: u64, me: bool) -> Option<LayerPixels> {
            let v = if me { 1.0 } else { 0.0 };
            Some(LayerPixels { buf: Buf { img: Image::filled(1, 1, [v, 0.0, 0.0, 1.0]), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }, size: [1.0, 1.0] })
        }
        fn layer_masks(&self, _: u64) -> Option<LayerPixels> {
            Some(LayerPixels { buf: Buf { img: Image::filled(1, 1, [0.5, 0.0, 0.0, 1.0]), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 }, size: [1.0, 1.0] })
        }
        fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
            None
        }
    }

    #[test]
    fn layer_param_source_companion_selects_the_mode() {
        let host = ModeHost;
        let mode = |companion: Option<u32>, builtin: bool| {
            let mut params = Params::default();
            params.values.insert("l".into(), Value::Layer(Some(3)));
            if let Some(c) = companion {
                params.values.insert(layer_source_id("l"), Value::Enum(c));
            }
            let env = EffectEnv { host: Some(&host), ..Default::default() };
            let ctx = EffectCtx { params: &params, time: 0.0, layer_size: [1.0, 1.0], seed: 0, adjustment: false, env };
            ctx.layer_param("l", builtin).unwrap().buf.img.get(0, 0)[0]
        };
        assert_eq!(mode(None, true), 1.0);
        assert_eq!(mode(None, false), 0.0);
        assert_eq!(mode(Some(0), true), 0.0);
        assert_eq!(mode(Some(1), true), 0.5);
        assert_eq!(mode(Some(2), false), 1.0);
        // Instances get a companion (default Effects & Masks) unless the effect declares one.
        let mut next = 0;
        let g = instantiate(find("ec.channel.blend").unwrap(), &mut Ids(&mut next), "Blend", [10.0, 10.0]);
        assert_eq!(g.get("blendWithLayerSource").map(|p| p.value.clone()), Some(Value::Enum(2)));
        let g = instantiate(find("ec.distort.displacementmap").unwrap(), &mut Ids(&mut next), "Displacement Map", [10.0, 10.0]);
        assert_eq!(g.get("displacementMapLayerSource").map(|p| p.value.clone()), Some(Value::Enum(0)));
        assert_eq!(g.props().filter(|p| p.match_id == "displacementMapLayerSource").count(), 1);
    }

    #[test]
    fn align_plan_is_cover_shift_mod_grid() {
        // Content inset from the layer origin: pixel 0 maps to layer (50, 30).
        let offset = [-50.0, -30.0];
        let scale = 1.0;
        let size = [1920.0, 1080.0];
        let (dx, dy, _, _) = cover_plan(offset, scale, size, 80, 40).unwrap();
        assert_eq!((dx, dy), (50, 30));
        assert_eq!(align_plan(offset, scale, size, 80, 40), Some((50, 30)));
        assert_eq!(align_plan([-64.0, -128.0], 1.0, size, 80, 40), None);
    }

    #[test]
    fn known_margin_effects_skip_cover_and_twirl_does_not() {
        for id in SKIPS_COVER {
            assert!(find(id).expect(id).skips_cover(), "{id}");
        }
        assert!(!find("ec.distort.twirl").unwrap().skips_cover());
    }
}
