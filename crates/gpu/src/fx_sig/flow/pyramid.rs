//! The pyramid and the structure on the GPU (FLOW §3): from the uploaded luma
//! plane, each level is `ofl_blur_h` + `ofl_down` (σ 1 Gaussian, 2 × 2 box) of the one before
//! (`flow::Pyramid::build`), packed with its central-difference gradients (`ofl_grad`,
//! `flow::Level::new`) and second derivatives (`ofl_grad2`, the refinement's `second`). The
//! level count is `flow::pyramid::level_count`'s, so CPU and GPU pyramids have the same sizes.

use super::graph::{B, Graph, Params, groups16};

/// One level on the GPU: `pack` = [img, gx, gy], `pack2` = [gxx, gxy, gyy] per pixel.
/// Per pixel and channel (`ch` of them, interleaved: the shader's `ofl_at`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct GLevel {
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) ch: usize,
    pub(crate) pack: B,
    pub(crate) pack2: B,
}

/// The level sizes of a `w × h` structure image (`flow::Pyramid`'s rule).
pub(crate) fn sizes(w: usize, h: usize, min_side: usize) -> Vec<(usize, usize)> {
    let n = effectcraft_flow::pyramid::level_count(w, h, min_side, effectcraft_flow::pyramid::MAX_LEVELS);
    let mut v = Vec::with_capacity(n);
    let (mut cw, mut ch) = (w, h);
    for _ in 0..n {
        v.push((cw, ch));
        (cw, ch) = (cw.div_ceil(2).max(1), ch.div_ceil(2).max(1));
    }
    v
}

/// `track::Plane::gaussian(1.0)`'s seven taps, computed as it does.
pub(crate) fn taps() -> [f32; 7] {
    let sigma = 1.0f64;
    let mut k = [0.0f32; 7];
    for (j, v) in k.iter_mut().enumerate() {
        let i = j as f64 - 3.0;
        *v = (-(i * i) / (2.0 * sigma * sigma)).exp() as f32;
    }
    let s: f32 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= s);
    k
}

fn params(u0: [u32; 4]) -> Params {
    Params { u: [u0, [0; 4], [0; 4], [0; 4]], ..Params::default() }
}

/// A structure plane (`track::Plane`, channels interleaved per pixel) as the
/// pyramid takes it: channel-planar (channel c at c·w·h; one channel: the plane's own data).
pub(crate) fn planar(data: &[f32], ch: usize) -> Vec<f32> {
    if ch <= 1 {
        return data.to_vec();
    }
    let n = data.len() / ch;
    (0..ch).flat_map(|c| (0..n).map(move |i| data.get(i * ch + c).copied().unwrap_or(0.0))).collect()
}

/// The first four channel weights (each at least 0; the kernels' `ofl_wt`) and
/// their sum, as `flow::dis` / `flow::consistency` take them (a missing weight is 0).
pub(crate) fn weights4(weights: &[f32], ch: usize) -> ([f32; 4], f32) {
    let mut w = [0.0f32; 4];
    for (c, v) in w.iter_mut().enumerate().take(ch.min(4)) {
        *v = weights.get(c).copied().unwrap_or(0.0).max(0.0);
    }
    (w, w.iter().sum())
}

/// The pyramid of the `sizes[0]` plane `plane`; of `ch` channels, channel-planar
/// ([`planar`]).
pub(crate) fn build(g: &mut Graph, plane: B, sizes: &[(usize, usize)], ch: usize) -> Vec<GLevel> {
    let k = taps();
    let mut blur = params([0; 4]);
    blur.f[0] = [k[0], k[1], k[2], k[3]];
    blur.f[1] = [k[4], k[5], k[6], 0.0];
    let Some(&(w0, h0)) = sizes.first() else { return vec![] };
    let ch = ch.max(1);
    let cz = ch as u32;
    // Every kernel runs once per channel (the dispatch's z).
    let per_ch = |w: usize, h: usize| {
        let [x, y, _] = groups16(w, h);
        [x, y, cz]
    };
    let tmp = g.buf(ch * w0 * h0);
    let mut levels = Vec::with_capacity(sizes.len());
    let mut cur = plane;
    for (l, &(w, h)) in sizes.iter().enumerate() {
        let (wu, hu) = (w as u32, h as u32);
        let pack = g.buf(3 * ch * w * h);
        let pack2 = g.buf(3 * ch * w * h);
        g.run("ofl_grad", params([wu, hu, cz, 0]), &[cur], &[pack], per_ch(w, h));
        g.run("ofl_grad2", params([wu, hu, cz, 0]), &[pack], &[pack2], per_ch(w, h));
        levels.push(GLevel { w, h, ch, pack, pack2 });
        if let Some(&(nw, nh)) = sizes.get(l + 1) {
            let next = g.buf(ch * nw * nh);
            g.run("ofl_blur_h", Params { u: [[wu, hu, 0, 0], [0; 4], [0; 4], [0; 4]], ..blur }, &[cur], &[tmp], per_ch(w, h));
            g.run("ofl_down", Params { u: [[wu, hu, nw as u32, nh as u32], [0; 4], [0; 4], [0; 4]], ..blur }, &[tmp], &[next], per_ch(nw, nh));
            cur = next;
        }
    }
    levels
}
