//! The warp detector's fold-over / shear test and Auto Rigidity's feathered
//! replacement on the GPU: `ofl_jac`
//! (`flow::warp_detect::fold_shear` of the field's Jacobian in the segments' interiors) and
//! `ofl_rigid` (`flow::rigidity::replace`). The per-segment fits stay on the CPU (a few segments).
//! Both are the same f32 arithmetic as the CPU reference; `tests_fx_flow` holds them to it.

use effectcraft_flow::rigidity::Homography;

use super::graph::{Graph, Params, groups16};
use super::pipes;
use crate::context::GpuContext;

fn flat(v: &[[f32; 2]]) -> Vec<f32> {
    v.iter().flat_map(|p| [p[0], p[1]]).collect()
}

/// Fold-over and shear of field `fw` (`w × h`) where `interior` is set, shear ratio `ratio`, on
/// `ctx`. `Err`: mismatched sizes, the flow module or a kernel unavailable, a GPU failure.
pub fn fold_shear(ctx: &GpuContext, fw: &[[f32; 2]], interior: &[bool], w: usize, h: usize, ratio: f32) -> Result<(Vec<bool>, Vec<bool>), String> {
    let n = w * h;
    if n == 0 || fw.len() != n || interior.len() != n {
        return Err("warp kernels: sizes differ".into());
    }
    let p = pipes::pipes(ctx).ok_or("the flow module is unavailable")?;
    let mut g = Graph::default();
    let f = g.upload(&flat(fw));
    let m = g.upload(&interior.iter().map(|b| if *b { 1.0 } else { 0.0 }).collect::<Vec<f32>>());
    let (fold, shear) = (g.buf(n), g.buf(n));
    let mut pr = Params::default();
    pr.u[0] = [w as u32, h as u32, 0, 0];
    pr.f[0] = [ratio, 0.0, 0.0, 0.0];
    g.run("ofl_jac", pr, &[f, m], &[fold, shear], groups16(w, h));
    let mut out = g.execute(ctx, &p, &[fold, shear])?;
    let (Some(s), Some(fo)) = (out.pop(), out.pop()) else { return Err("warp kernels: a malformed readback".into()) };
    let bits = |v: Vec<f32>| v.into_iter().take(n).map(|x| x > 0.5).collect::<Vec<bool>>();
    Ok((bits(fo), bits(s)))
}

/// Auto Rigidity's replacement of field `v` (`w × h`) with the blend weights and model slots
/// `wts` (`flow::rigidity::feathered`) and `models`, on `ctx`.
pub fn replace(ctx: &GpuContext, v: &[[f32; 2]], w: usize, h: usize, wts: &[(f32, u32)], models: &[Option<Homography>]) -> Result<Vec<[f32; 2]>, String> {
    let n = w * h;
    if n == 0 || v.len() != n || wts.len() != n {
        return Err("warp kernels: sizes differ".into());
    }
    let p = pipes::pipes(ctx).ok_or("the flow module is unavailable")?;
    let mut m: Vec<f32> = models.iter().flat_map(|m| -> [f32; 9] { m.map_or([0.0; 9], |m| std::array::from_fn(|k| m.0[k / 3][k % 3] as f32)) }).collect();
    // A model that isn't there: no slot (the CPU keeps the vector).
    let slot = |k: u32| models.get(k as usize).is_some_and(Option::is_some);
    if m.is_empty() {
        m = vec![0.0; 9];
    }
    let mut g = Graph::default();
    let f = g.upload(&flat(v));
    let a = g.upload(&wts.iter().map(|(a, _)| *a).collect::<Vec<f32>>());
    let s = g.upload(&wts.iter().map(|(_, k)| if slot(*k) { *k as f32 } else { -1.0 }).collect::<Vec<f32>>());
    let mb = g.upload(&m);
    let out = g.buf(2 * n);
    let mut pr = Params::default();
    pr.u[0] = [w as u32, h as u32, models.len() as u32, 0];
    g.run("ofl_rigid", pr, &[f, a, s, mb], &[out], groups16(w, h));
    let mut r = g.execute(ctx, &p, &[out])?;
    let o = r.pop().ok_or("warp kernels: a malformed readback")?;
    if o.len() < 2 * n {
        return Err("warp kernels: a malformed readback".into());
    }
    Ok(o.as_chunks::<2>().0.iter().take(n).copied().collect())
}
