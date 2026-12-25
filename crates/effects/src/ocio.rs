//! Color Profile Converter and Color Stabilizer, and the colour spaces they share.
//!
//! Colour spaces are defined by primaries, white point and transfer function: ACES2065-1 (AP0)
//! and ACEScg / ACEScct (AP1) from SMPTE ST 2065-1 and Academy S-2014-004 / S-2016-001, sRGB
//! (IEC 61966-2-1), Rec. 709 / Rec. 2020 with the BT.1886 gamma 2.4 EOTF, Display P3 (SMPTE
//! EG 432-1 primaries, D65, sRGB curve), their linear variants and CIE XYZ D65. The reference
//! space is CIE XYZ D65; spaces with another white point (the ACES white, x 0.32168 y 0.33767)
//! are adapted with the Bradford chromatic adaptation transform.

use std::sync::Arc;

use effectcraft_color::ColorSpace;
use effectcraft_color::space::{invert, mul, mul_vec, rgb_to_xyz};
use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use rayon::prelude::*;

use crate::util::unpremul;
use crate::utility::Lut;
use crate::{Buf, EffectCtx, EffectSpec, num, p, popup, slider};

mod effects;
mod program;
mod registry;
mod space;

pub use effects::color_stabilizer_maps;
pub use program::{ColorOp, Straight, color_program};
pub use registry::specs;
pub use space::Tf;
#[cfg(test)]
use space::{ACES_CG, ACES2065_1, D65, M3, REC709, matrix, sp};

#[cfg(test)]
mod tests;
