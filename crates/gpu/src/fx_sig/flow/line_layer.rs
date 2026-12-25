//! Cel Synth's line layer and palette snap on the GPU (`effectcraft_flow::line_layer`,
//! `effectcraft_flow::palette`): the CPU makes
//! each drawing's preparation (`effectcraft_flow::DrawingPrep`: strokes and quantisation) and
//! [`upload`] puts it on the device once per resident pair ([`CelBufs`]); every frame of the pair
//! then runs
//!
//! - the fill's splat without the outlines (`ofl_splat` with the exclusion mask),
//! - [`snap`]: `ofl_palette_build` (per 32 px tile, an integer histogram in workgroup memory and
//!   the fixed-order merge; and each pixel's two palette indices after the tiles,
//!   for the flatness gate) and `ofl_palette_snap`,
//! - [`draw`]: `ofl_line_splat` (the side's centre-line points into the accumulator's cells, an
//!   integer max), `ofl_line_thin` (each pixel's best covering point and links), `ofl_line_comp`.
//!
//! Each kernel computes a pixel from its own reads (or an integer max / count): two runs give the
//! same bits; against the CPU the f32 arithmetic is the same per pixel (the Lab cube root is a
//! `pow`), within 1/255 on the fixtures (`tests_fx_flow`).

use effectcraft_flow::line_layer::Side;
use effectcraft_flow::palette::{MAX_ENTRIES, SLOTS, TILE};
use effectcraft_flow::{DrawingPrep, FlowField};

use super::graph::{B, Graph, Params, groups16};
use super::pipes::FlowPipes;
use super::splat;
use crate::context::GpuContext;

/// Floats per palette entry / slot: L, a, b, valid, r, g, b, 0.
const ENTRY: usize = 8;

/// A pair's drawing preparations on the device (A's, B's), and each side's mean centre-line
/// confidence (the line layer's side near the middle).
pub(crate) struct CelBufs {
    pub(crate) mask: [wgpu::Buffer; 2],
    pub(crate) radius: [wgpu::Buffer; 2],
    pub(crate) shift: [wgpu::Buffer; 2],
    pub(crate) index: [wgpu::Buffer; 2],
    pub(crate) table: wgpu::Buffer,
    pub(crate) conf: [f32; 2],
}

/// The quantisations' palettes as `ofl_palette_build` reads them: A's [`MAX_ENTRIES`] entries,
/// then B's.
fn table(pa: &DrawingPrep, pb: &DrawingPrep) -> Vec<f32> {
    let mut t = vec![0.0f32; 2 * MAX_ENTRIES * ENTRY];
    for (side, q) in [&pa.quant, &pb.quant].into_iter().enumerate() {
        for k in 0..MAX_ENTRIES.min(q.lab.len()).min(q.rgb.len()) {
            let o = (side * MAX_ENTRIES + k) * ENTRY;
            let (l, c) = (q.lab[k], q.rgb[k]);
            t[o..o + ENTRY].copy_from_slice(&[l[0], l[1], l[2], 1.0, c[0], c[1], c[2], 0.0]);
        }
    }
    t
}

/// Upload preparations `pa`, `pb` (made at `w × h`) of a pair whose field at that size is
/// `field` (its confidences pick the line layer's side).
pub(crate) fn upload(ctx: &GpuContext, p: &FlowPipes, pa: &DrawingPrep, pb: &DrawingPrep, field: &FlowField, w: usize, h: usize) -> Result<CelBufs, String> {
    if !pa.fits(w, h) || !pb.fits(w, h) {
        return Err("GPU synthesis: drawing preparations of another size".into());
    }
    let scaled;
    let f = if (field.w, field.h) == (w, h) {
        field
    } else {
        scaled = field.scaled_to(w, h);
        &scaled
    };
    let conf = [effectcraft_flow::line_layer::mean_conf(&pa.strokes, &f.conf), effectcraft_flow::line_layer::mean_conf(&pb.strokes, &f.conf_bw)];
    let mut g = Graph::default();
    let mut planes = vec![];
    for pr in [pa, pb] {
        planes.push(g.upload(&pr.strokes.mask.iter().map(|m| f32::from(u8::from(*m))).collect::<Vec<f32>>()));
        planes.push(g.upload(&pr.strokes.radius));
        planes.push(g.upload(&pr.strokes.shift.iter().map(|s| f32::from(*s)).collect::<Vec<f32>>()));
        planes.push(g.upload(&pr.quant.index.iter().map(|i| f32::from(*i)).collect::<Vec<f32>>()));
    }
    planes.push(g.upload(&table(pa, pb)));
    let (_, kept) = g.execute_keep(ctx, p, &[], &planes)?;
    let [ma, ra, sa, ia, mb, rb, sb, ib, t]: [wgpu::Buffer; 9] = kept.try_into().map_err(|_| "GPU synthesis: preparation buffers missing".to_string())?;
    Ok(CelBufs { mask: [ma, mb], radius: [ra, rb], shift: [sa, sb], index: [ia, ib], table: t, conf })
}

/// The exclusion masks of `cel` in a graph (A's, B's).
pub(crate) fn masks(g: &mut Graph, cel: &CelBufs) -> (B, B) {
    (g.external(&cel.mask[0]), g.external(&cel.mask[1]))
}

/// The palette snap of `out` (the pair's fill at `t`), in place, within ΔE `tol`.
pub(crate) fn snap(g: &mut Graph, pair: &splat::Pair, out: B, cel: &CelBufs, t: f32, tol: f32) {
    let (w, h) = (pair.w, pair.h);
    let (tw, th) = (w.div_ceil(TILE), h.div_ceil(TILE));
    let (ia, ib, tab) = (g.external(&cel.index[0]), g.external(&cel.index[1]), g.external(&cel.table));
    // The tiles' palettes, then each pixel's two indices (the snap's flatness gate).
    let pal = g.buf(tw * th * SLOTS * ENTRY + w * h);
    let mut p = Params::default();
    p.u[0] = [w as u32, h as u32, tw as u32, th as u32];
    g.run("ofl_palette_build", p, &[ia, ib, tab], &[pal], [tw as u32, th as u32, 1]);
    let mut s = Params::default();
    s.u[0] = [w as u32, h as u32, tw as u32, th as u32];
    s.f[0] = [t, tol, 0.0, 0.0];
    g.run("ofl_palette_snap", s, &[pair.a, pair.b, pair.vec, pal], &[out], groups16(w, h));
}

/// The line layer of the pair at `t` over `out`, in place.
pub(crate) fn draw(g: &mut Graph, pair: &splat::Pair, out: B, cel: &CelBufs, t: f32) {
    let (w, h) = (pair.w, pair.h);
    let n = w * h;
    let side = effectcraft_flow::line_layer::side(t, cel.conf[0], cel.conf[1]);
    let (k, tau, src) = match side {
        Side::A => (0usize, t, pair.a),
        Side::B => (1usize, 1.0 - t, pair.b),
    };
    let (radius, shift) = (g.external(&cel.radius[k]), g.external(&cel.shift[k]));
    let grid = g.buf(n);
    let mut p = Params::default();
    p.u[0] = [w as u32, h as u32, k as u32, 0];
    p.f[0] = [tau, 0.0, 0.0, 0.0];
    let gr = groups16(w, h);
    g.run_acc("ofl_line_splat", p, &[pair.vec, radius, shift], &[], Some(grid), gr);
    let (cover, id) = (g.buf(n), g.buf(n));
    g.run_acc("ofl_line_thin", p, &[pair.vec, radius, shift], &[cover, id], Some(grid), gr);
    let mut c = Params::default();
    c.u[0] = [w as u32, h as u32, k as u32, 0];
    c.f[0] = [tau, 0.0, 0.0, 0.0];
    g.run("ofl_line_comp", c, &[cover, id, src, pair.vec], &[out], gr);
}
