//! Cel Synth's bidirectional softmax splat on the GPU (`effectcraft_flow::splat` +
//! `synth::cel_splat`'s combination): both sides splat into the fixed-point accumulator of
//! [`crate::fx_sig::atomics`] (`ofl_splat`, 7 sums per output pixel in the CPU's channel order),
//! each is normalised (`ofl_norm`), and the second normalisation combines them with the temporal
//! weights. One accumulator is alive at a time (cleared between the sides), as on the CPU.

use super::graph::{B, Graph, Params, groups16};
use crate::fx_sig::atomics::Scale;

/// The CPU splat's fraction bits (`flow::splat::FIXED_BITS`).
pub(crate) const SCALE: Scale = Scale { bits: effectcraft_flow::splat::FIXED_BITS };

/// Coverage below this is a hole, and the floor added to each side's confidence (`synth`'s).
pub(crate) const MIN_COVER: f32 = 1e-3;
pub(crate) const CONF_FLOOR: f32 = 1e-3;

/// Accumulator words per output pixel: 7 sums of two `u32`.
pub(crate) const ACC_WORDS: usize = 14;

/// A pair's buffers in a graph, all `w × h`: frames A and B (premultiplied rgba), the field's
/// vectors `[fw.x, fw.y, bw.x, bw.y]` and `[conf, conf_bw, occ_fw, occ_bw]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pair {
    pub a: B,
    pub b: B,
    pub vec: B,
    pub aux: B,
    pub w: usize,
    pub h: usize,
}

/// The combined bidirectional splat at `t` (holes not filled yet): (colour, coverage 1 / 0).
/// `masks`: the source pixels that don't splat (A's, B's: the line layer's fill
/// exclusion, 1 / 0 per pixel; `None`: all of them splat, as before). and, with
/// `agree`, the two sides' agreement per pixel (`ofl_agree`: `effectcraft_flow::synth`'s, −1
/// where only one side or neither reaches).
pub(crate) fn cel_splat_agree(g: &mut Graph, p: &Pair, t: f32, masks: Option<(B, B)>, agree: bool) -> (B, B, Option<B>) {
    let (w, h) = (p.w, p.h);
    let n = w * h;
    let acc = g.buf(ACC_WORDS * n);
    let one = SCALE.one();
    let side = |g: &mut Graph, src: B, which: u32, ts: f32| {
        let mut sp = Params::default();
        let mask = masks.map(|(a, b)| if which == 0 { a } else { b });
        sp.u[0] = [w as u32, h as u32, which, u32::from(mask.is_some())];
        sp.f[0] = [ts, one, 0.0, 0.0];
        match mask {
            Some(m) => g.run_acc("ofl_splat", sp, &[src, p.vec, p.aux, m], &[], Some(acc), groups16(w, h)),
            None => g.run_acc("ofl_splat", sp, &[src, p.vec, p.aux], &[], Some(acc), groups16(w, h)),
        }
    };
    let norm = |mode: u32| {
        let mut np = Params::default();
        np.u[0] = [w as u32, h as u32, mode, 0];
        np.f[0] = [t, one, MIN_COVER, CONF_FLOOR];
        np
    };
    side(g, p.a, 0, t);
    let (ac, aq) = (g.buf(4 * n), g.buf(2 * n));
    g.run_acc("ofl_norm", norm(0), &[], &[ac, aq], Some(acc), groups16(w, h));
    g.clear(acc);
    side(g, p.b, 1, 1.0 - t);
    let (out, cover) = (g.buf(4 * n), g.buf(n));
    g.run_acc("ofl_norm", norm(1), &[ac, aq], &[out, cover], Some(acc), groups16(w, h));
    let q = agree.then(|| {
        let q = g.buf(n);
        let mut qp = Params::default();
        qp.u[0] = [w as u32, h as u32, 0, 0];
        qp.f[0] = [one, MIN_COVER, effectcraft_flow::tuning::DISAGREE_SIGMA, 0.0];
        g.run_acc("ofl_agree", qp, &[ac, aq], &[q], Some(acc), groups16(w, h));
        q
    });
    (out, cover, q)
}

/// Bytes the accumulator of a `w × h` splat takes (one storage binding).
pub(crate) fn acc_bytes(w: usize, h: usize) -> u64 {
    (ACC_WORDS * 4) as u64 * w as u64 * h as u64
}
