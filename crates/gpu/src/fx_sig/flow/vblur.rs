//! Vector motion blur on the GPU:
//! `ofl_vb_tile` (the tiles' longest vectors), `ofl_vb_near` (the neighbourhoods') and `ofl_vblur`
//! (the reconstruction filter), the same f32 arithmetic in the same order as the CPU reference
//! (`effectcraft_flow::vblur`). `tests_fx_flow` holds it to the CPU
//! within 1/255. The app's [`super::GpuEstimator`] runs Flow Retime's Motion Blur and Pixel Motion
//! Blur's fast path through it (`flow_lib::Estimator::vblur`); any failure there blurs on the CPU.

use effectcraft_flow::vblur::{MAX_SAMPLES, Motion, OCCLUDED, SAME_SPEED, SPACING, TILE, VblurOpts, near_radius};
use effectcraft_raster::Image;

use super::graph::{Graph, Params, groups16};
use super::pipes;
use crate::context::GpuContext;

/// `img` (premultiplied RGBA) blurred along `m` (scaled to `img`'s size when it differs) over the
/// shutter `o` on `ctx`. A zero shutter or still motion: `img` as it is (no dispatch). `Err`: the
/// flow module or the kernel unavailable, a frame past the device's storage binding size, a GPU
/// failure.
pub fn vblur(ctx: &GpuContext, img: &Image, m: &Motion, o: &VblurOpts) -> Result<Image, String> {
    let (w, h) = (img.width as usize, img.height as usize);
    let n = w * h;
    if n == 0 || img.data.len() != n || o.none() || !m.valid() || m.still() {
        return Ok(img.clone());
    }
    let scaled;
    let m = if (m.w, m.h) == (w, h) {
        m
    } else {
        scaled = m.scaled_to(w, h);
        &scaled
    };
    let bytes = (4 * n * std::mem::size_of::<f32>()) as u64;
    if bytes > ctx.device.limits().max_storage_buffer_binding_size {
        return Err(format!("vblur: a {w}x{h} frame is past the device's storage binding size"));
    }
    let p = pipes::pipes(ctx).ok_or("the flow module is unavailable")?;
    if !p.has_all(&["ofl_vb_tile", "ofl_vb_near", "ofl_vblur"]) {
        return Err("kernel ofl_vblur unavailable".into());
    }
    let (s, ph) = o.frames();
    let reach = o.reach();
    let (tw, th) = (w.div_ceil(TILE), h.div_ceil(TILE));
    let r = near_radius(m.max_len() * reach);
    let mut g = Graph::default();
    let im = g.upload(&img.data.iter().flat_map(|p| *p).collect::<Vec<f32>>());
    let mv = g.upload(&m.v.iter().flat_map(|v| *v).collect::<Vec<f32>>());
    let oc = g.upload(&m.occ.iter().map(|b| if *b { 1.0 } else { 0.0 }).collect::<Vec<f32>>());
    let (tiles, near, out) = (g.buf(2 * tw * th), g.buf(2 * tw * th), g.buf(4 * n));
    let groups8 = [(tw as u32).div_ceil(8), (th as u32).div_ceil(8), 1];
    let mut pt = Params::default();
    pt.u[0] = [w as u32, h as u32, tw as u32, th as u32];
    g.run("ofl_vb_tile", pt, &[im, mv], &[tiles], groups8);
    let mut pn = Params::default();
    pn.u[0] = [tw as u32, th as u32, r as u32, 0];
    g.run("ofl_vb_near", pn, &[tiles], &[near], groups8);
    let mut pr = Params::default();
    pr.u[0] = [w as u32, h as u32, o.cap().min(MAX_SAMPLES), tw as u32];
    pr.f[0] = [s, ph, OCCLUDED, SPACING];
    pr.f[1] = [reach, SAME_SPEED, 0.0, 0.0];
    g.run("ofl_vblur", pr, &[im, mv, oc, near], &[out], groups16(w, h));
    let mut r = g.execute(ctx, &p, &[out])?;
    let data = r.pop().ok_or("vblur: a malformed readback")?;
    if data.len() < 4 * n {
        return Err("vblur: a malformed readback".into());
    }
    let mut res = img.clone();
    res.data = data.as_chunks::<4>().0.iter().take(n).copied().collect();
    Ok(res)
}
