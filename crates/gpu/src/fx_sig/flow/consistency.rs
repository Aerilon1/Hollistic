//! forward-backward consistency on the GPU (`flow::consistency`): `ofl_consist`
//! gives one direction's confidence `exp(−e²/σ²)·exp(−ρ/σ_p)` and its occlusion (Sundaram, or
//! leaving the frame) in one pass (they share the round trip), run once per direction; the
//! results are read back into a `flow::FlowField`. with the occlusion term
//! (`flow::OccOpts`: the motion-boundary rule, the photometric gate) when it is on.

use effectcraft_flow::FlowField;
use effectcraft_flow::OccOpts;
use effectcraft_flow::consistency::{GRAD_C, GRAD_K, SIGMA, SIGMA_P};

use super::graph::{B, Graph, Params, groups16};
use super::pyramid::GLevel;

/// The buffers one direction's consistency fills.
pub(crate) struct Consist {
    pub(crate) conf: B,
    pub(crate) occ: B,
}

/// Confidence and occlusion of `there` (vectors from `from`'s level-0 pixels into `to`'s) against
/// `back`, with the occlusion term `occ`. `cw`: the structure image's channel
/// weights (the levels' `ch` channels).
#[allow(clippy::too_many_arguments)] // `occ`
pub(crate) fn one_way(g: &mut Graph, there: B, back: B, from: &GLevel, to: &GLevel, cw: &[f32], occ: &OccOpts) -> Consist {
    let (w, h) = (from.w, from.h);
    let c = Consist { conf: g.buf(w * h), occ: g.buf(w * h) };
    let mut p = Params::default();
    let flags = u32::from(occ.boundary) | (u32::from(occ.photometric) << 1);
    let (wv, wsum) = super::pyramid::weights4(cw, from.ch);
    p.u[0] = [w as u32, h as u32, flags, from.ch as u32];
    p.f[0] = [wv[0], wsum, SIGMA, SIGMA_P];
    p.f[1] = [occ.boundary_scale, occ.rho, GRAD_K, GRAD_C];
    p.f[2] = [occ.round_trip_scale, 0.0, 0.0, 0.0];
    p.f[3] = wv;
    g.run("ofl_consist", p, &[there, back, from.pack, to.pack], &[c.conf, c.occ], groups16(w, h));
    c
}

/// The read-back buffers (fw, bw, conf, occ fw, conf bw, occ bw) as a field.
pub(crate) fn field(w: usize, h: usize, mut parts: Vec<Vec<f32>>) -> Option<FlowField> {
    let n = w * h;
    if parts.len() != 6 || parts.iter().any(|p| p.len() < n) {
        return None;
    }
    let occ_bw = parts.pop()?;
    let conf_bw = parts.pop()?;
    let occ_fw = parts.pop()?;
    let conf = parts.pop()?;
    let bw = parts.pop()?;
    let fw = parts.pop()?;
    let vecs = |v: &[f32]| -> Vec<[f32; 2]> { v.as_chunks::<2>().0.iter().take(n).copied().collect() };
    let fw = vecs(&fw);
    let bw = vecs(&bw);
    if fw.len() != n || bw.len() != n {
        return None;
    }
    Some(FlowField {
        w,
        h,
        fw,
        bw,
        conf: conf[..n].to_vec(),
        conf_bw: conf_bw[..n].to_vec(),
        occ_fw: occ_fw[..n].iter().map(|o| *o > 0.5).collect(),
        occ_bw: occ_bw[..n].iter().map(|o| *o > 0.5).collect(),
    })
}
