use super::effects::profile;
use super::space::{IDENTITY, Tf, matrix};
use super::{Arc, EffectCtx, Lut, invert, mul};
// ---- Colour programs (the GPU compositor's colour-management kernels)

/// One per-pixel step of a colour transform, in the order the CPU effect applies them (see
/// [`color_program`]).
#[derive(Clone, Debug)]
pub enum ColorOp {
    /// Transfer function, encoded → linear.
    Decode(Tf),
    /// Transfer function, linear → encoded.
    Encode(Tf),
    /// Linear-RGB matrix.
    Matrix([[f32; 3]; 3]),
    /// Color Profile Converter's perceptual gamut compression toward luminance `luma`.
    Gamut([f64; 3]),
    /// Negative channels to 0 (the saturation intent).
    Max0,
    /// A LUT (0 nearest, 1 trilinear, 2 tetrahedral) with an optional per-channel shaper, forward
    /// or inverse (as `FileXform::apply`).
    Lut { lut: Arc<Lut>, shaper: Option<Arc<[Vec<(f32, f32)>; 3]>>, interp: u32, inverse: bool },
}

/// How a colour program meets premultiplied pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Straight {
    /// `unpremul` (colour 0 below alpha 1e-6); fully transparent pixels untouched (OCIO effects).
    Unpremul,
    /// Colour ÷ alpha; fully transparent pixels untouched (`Image::map_straight`, Apply Color LUT).
    Divide,
}

/// Effect `id`'s per-pixel transform as a list of [`ColorOp`]s that reproduces the CPU effect
/// (empty = the layer passes through). `None`
/// for another effect.
pub fn color_program(id: &str, ctx: &EffectCtx) -> Option<(Vec<ColorOp>, Straight)> {
    let pr = ctx.params;
    let mut ops = vec![];
    match id {
        "ec.utility.applylut" => {
            if let Some(lut) = crate::utility::load_lut(pr.s("lut")) {
                ops.push(ColorOp::Lut { lut, shaper: None, interp: 2, inverse: false });
            }
            return Some((ops, Straight::Divide));
        }
        "ec.utility.colorprofileconverter" => {
            let (inp, in_lin_default) = profile(ctx, pr.e("inputProfile"));
            let (out, out_lin_default) = profile(ctx, pr.e("outputProfile"));
            let in_lin = pr.b("linearizeInputProfile") || in_lin_default && pr.e("inputProfile") == 0;
            let out_lin = pr.b("linearizeOutputProfile") || out_lin_default && pr.e("outputProfile") == 0;
            let intent = pr.e("intent");
            let dec = if in_lin { Tf::Linear } else { inp.tf };
            let enc = if out_lin { Tf::Linear } else { out.tf };
            let m = if intent == 3 { mul(&invert(&out.to_ref(false)), &inp.to_ref(false)) } else { matrix(&inp, &out) };
            let identity = dec == enc && (0..3).all(|i| (0..3).all(|j| (m[i][j] - IDENTITY[i][j]).abs() < 1e-9));
            if !identity {
                ops.push(ColorOp::Decode(dec));
                ops.push(ColorOp::Matrix(m.map(|r| r.map(|v| v as f32))));
                match intent {
                    0 => ops.push(ColorOp::Gamut(out.to_ref(true)[1])),
                    2 => ops.push(ColorOp::Max0),
                    _ => {}
                }
                ops.push(ColorOp::Encode(enc));
            }
        }
        _ => return None,
    }
    Some((ops, Straight::Unpremul))
}
