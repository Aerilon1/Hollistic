//! CC Particle World's sprites hidden behind the comp's other 3D layers (Extras ▸
//! Hide Behind 3D Layers, `crate::depth3d`): each sprite's colour at a pixel is weighted by how
//! much of a point at its camera depth shows there. Same rasteriser, order and shading as the
//! plain splat; the GPU particle pass doesn't depth-test, so these frames render here.

use super::particle_fx::textured_shade;
use super::sprites::{SpritePlan, raster, sprite_bbox, sprite_shade};
use super::{Image, Px};
use crate::depth3d::SceneDepth;

/// The plan's sprites (far to near) at their depths `z` (the effect camera's W, one per
/// sprite) over a transparent `w` × `h` image, textured with `tex` when given.
pub(super) fn splat_behind(w: u32, h: u32, plan: &SpritePlan, z: &[f32], sd: &SceneDepth, tex: Option<&crate::LayerPixels>) -> Image {
    let mut img = Image::new(w, h);
    let items: Vec<u32> = (0..plan.sprites.len().min(z.len()) as u32).collect();
    let bbox = |i: &u32| plan.sprites.get(*i as usize).and_then(sprite_bbox);
    let shade = |i: &u32, x: f32, y: f32| -> Option<Px> {
        let s = plan.sprites.get(*i as usize)?;
        let c = match tex {
            Some(t) => textured_shade(s, x, y, t),
            None => sprite_shade(s, x, y),
        }?;
        let k = sd.shows_w(x, y, z.get(*i as usize).copied().unwrap_or(f32::INFINITY));
        (k > 0.0).then(|| c.map(|v| v * k))
    };
    raster(&mut img, &items, bbox, shade, plan.acc);
    img
}
