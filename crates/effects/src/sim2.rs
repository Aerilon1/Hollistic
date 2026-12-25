//! Simulation effects, part 2: layer-shattering and surface simulations — CC Ball Action,
//! CC Pixel Polly, CC Scatterize, Card Dance, Shatter (planar pieces in perspective), Caustics,
//! Wave World (stepped 2D wave equation) and Foam (stepped bubble sim).
//!
//! Written from the public descriptions of the effects' behaviour. Pieces are textured convex
//! polygons placed in 3D and drawn through a per-piece inverse homography, far to near.

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use effectcraft_raster::Image;
use rayon::prelude::*;

use crate::card3d::{Lighting, Proj};
use crate::sim::{Acc, Post, Shape, Sprite, SpritePlan, h, hs, pct, pt, raster, spec};
use crate::util::{layer_or_self, unpremul};
use crate::{Buf, EffectCtx, EffectSpec, col, num, p, popup, slider};

mod foam;
mod pieces;
mod pixels;
mod registry;
mod shatter;
mod surfaces;

#[cfg(test)]
use pieces::Cam;
#[cfg(test)]
pub(crate) use pieces::draw_pieces;
pub use pieces::{Piece, PiecePlan, PieceTex, piece_plan};
pub(crate) use pieces::{rot_axis, sort_far_first};
pub use pixels::{PixelPlan, pixel_plan};
pub use registry::specs;
#[cfg(test)]
use shatter::SHATTER_PATTERNS;

#[cfg(test)]
mod tests;
