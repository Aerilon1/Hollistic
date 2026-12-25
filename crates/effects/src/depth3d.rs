//! Particles hidden behind the comp's 3D layers.
//!
//! An effect on a 2D layer draws into a flat buffer that composites over the whole scene, so CC
//! Particle World's particles (which already fly through the comp camera, `EffectHost::comp_scene`)
//! covered a 3D product they should pass behind. The host renders the
//! comp's **other** visible 3D layers (models, primitives, extruded shapes and text, 3D cards)
//! through the camera into a depth buffer ([`EffectHost::scene_depth`], the Advanced 3D
//! rasteriser, unlit), resampled onto the effect's buffer grid; the effect then weights what it
//! draws at each pixel by [`SceneDepth::shows`]: a point farther than the nearest surface there
//! shows only where that surface doesn't cover the pixel (its anti-aliased edge, a texture's
//! clear parts). Transparent surfaces don't write depth and hide nothing.
//!
//! - **CC Particle World** (Extras ▸ Hide Behind 3D Layers, [`PW_BEHIND_3D`]): each sprite is
//!   tested per pixel at its own camera depth, through the comp camera (with Extras ▸ Effect
//!   Camera, the particles live in their own space and nothing is hidden).
//!
//! The switch is on in new instances and off in instances saved in earlier versions
//! (`migrate::legacy_default`), whose renders don't change. A 2D comp has nothing to test
//! against: the host returns `None` and the effects draw as before.

use crate::EffectCtx;

/// CC Particle World's switch (Extras).
pub const PW_BEHIND_3D: &str = "extras/hideBehind3d";

/// The switch's label (Particle World).
pub const LABEL: &str = "Hide Behind 3D Layers";

/// A surface hides a point only when nearer by this share of the point's depth (coplanar points
/// and the resolve's averaged edge depths stay in front).
pub const TOLERANCE: f32 = 0.0025;

/// The comp's other 3D layers on an effect buffer's grid ([`EffectHost::scene_depth`]).
#[derive(Clone, Debug, Default)]
pub struct SceneDepth {
    pub width: u32,
    pub height: u32,
    /// Per buffer pixel: the camera depth (comp pixels in front of the camera) of the nearest
    /// opaque surface, ∞ where there is none. Empty: nothing to hide behind (a probe, or no other
    /// 3D layer drawn).
    pub depth: Vec<f32>,
    /// Per buffer pixel: how much of it those surfaces cover (0..1).
    pub cover: Vec<f32>,
    /// Per buffer pixel: camera depth per unit of the effect camera's W (the depth
    /// [`crate::CompScene`]'s camera gives a point: `depth = W × this`). Empty: 1 everywhere (a 2D
    /// layer, whose effect space maps to the comp affinely).
    pub w_to_depth: Vec<f32>,
    /// The camera depth of the `behind` layer's anchor (the subject an effect sits behind).
    pub behind: Option<f32>,
    /// The `behind` layer is drawn in the comp (video on, active, visible).
    pub behind_drawn: bool,
}

impl SceneDepth {
    /// How much of a point at camera depth `z` shows at buffer pixel `i` (1: in front of
    /// everything there).
    pub fn shows(&self, i: usize, z: f32) -> f32 {
        let (Some(&d), Some(&c)) = (self.depth.get(i), self.cover.get(i)) else { return 1.0 };
        if d.is_finite() && z.is_finite() && d < z - TOLERANCE * z.abs().max(1.0) { (1.0 - c).clamp(0.0, 1.0) } else { 1.0 }
    }

    /// [`Self::shows`] at buffer point (x, y) (a pixel centre is +½) for a point the effect
    /// camera sees at W `w` (`card3d::Proj::view`'s depth).
    pub fn shows_w(&self, x: f32, y: f32, w: f32) -> f32 {
        if self.depth.is_empty() || !(x >= 0.0 && y >= 0.0) {
            return 1.0;
        }
        let (xi, yi) = (x as usize, y as usize);
        if xi >= self.width as usize || yi >= self.height as usize {
            return 1.0;
        }
        let i = yi * self.width as usize + xi;
        let z = w * self.w_to_depth.get(i).copied().unwrap_or(1.0);
        self.shows(i, z)
    }
}

/// Whether switch `id` is on in the running instance (off when missing: a saved instance reads
/// its legacy default first, so this is the spec's default only without migration).
pub fn switch_on(ctx: &EffectCtx, id: &str) -> bool {
    ctx.params.get(id).is_some_and(|v| v.as_bool())
}

/// CC Particle World draws through the comp camera: a camera layer's, or the
/// comp's default view for a Layer (3D) emitter (`emit3d`).
fn comp_camera(ctx: &EffectCtx, sc: &crate::CompScene) -> bool {
    sc.camera.is_some() && (sc.camera_layer || crate::emit3d::pw_layer_emitter(ctx).is_some())
}

/// CC Particle World draws through the comp camera with Hide Behind 3D Layers on and the comp
/// has something to hide behind (the host's probe: nothing is rendered). The GPU particle pass
/// doesn't depth-test, so this case renders on the CPU (`catalog::gpu_supported`).
pub fn particle_world_hides(ctx: &EffectCtx) -> bool {
    switch_on(ctx, PW_BEHIND_3D)
        && ctx.env.host.is_some_and(|h| h.comp_scene().is_some_and(|sc| comp_camera(ctx, &sc)) && h.scene_depth(0, 0, [0.0; 2], 1.0, None).is_some())
}

/// The scene depth for CC Particle World on a `w` × `h` buffer at `offset` / `scale`, `None`
/// when it doesn't hide (see [`particle_world_hides`]).
pub fn particle_world_depth(ctx: &EffectCtx, w: u32, h: u32, offset: [f64; 2], scale: f64) -> Option<SceneDepth> {
    if !switch_on(ctx, PW_BEHIND_3D) {
        return None;
    }
    let host = ctx.env.host?;
    host.comp_scene().filter(|sc| comp_camera(ctx, sc))?;
    host.scene_depth(w, h, offset, scale, None).filter(|d| !d.depth.is_empty())
}
