//! Pin Field 3D on the GPU. The CPU render `effectcraft_effects::pinfield` is the
//! oracle and describes the steps; both run its [`plan`](pf::plan).
//!
//! Passes: `pf_grid` sums the layer's cells (Columns × Rows) and the small image is read back
//! (B22); the CPU divides and plans (heights, camera, items sorted back to front); the items are
//! drawn by `fx_sim`'s tiled item raster (`fxm_raster`, the sprite layer, crate-internal); Glow is
//! Radiant Glow's pyramid pass; `fxm_post` puts the items over the background.
//!
//! Pins and Mesh ▸ Solid draw their solid items with `pf_raster` (the same tiled
//! item tables, in as many passes as the tables need, each over the last).

use effectcraft_effects::pinfield::{self as pf, Geo, Inputs, Settings, Solids};
use effectcraft_effects::{EffectCtx, Post};
use effectcraft_raster::Px;

use crate::context::{Enc, GpuImage, Params};
use crate::effects::GBuf;
use crate::fx_sim::Items;

/// The per-cell sums of `src` (`pf_grid`, read back); `None` when the readback fails.
pub(crate) fn grid_sums(e: &mut Enc, src: &GpuImage, cols: usize, rows: usize) -> Option<Vec<Px>> {
    let mut p = Params::default();
    p.u[0] = [src.width, src.height, cols as u32, rows as u32];
    let out = e.scratch(cols as u32, rows as u32);
    e.pixels("pf_grid", &p, src, None, &out, None);
    let img = e.download(&out)?;
    (img.data.len() == cols * rows).then_some(img.data)
}

/// The floats of a solid record before its vertices (`pf_raster`'s layout).
pub(crate) const SOLID_HEAD: usize = 14;

/// Draw `so` over a transparent frame of `src`'s size with `pf_raster`
/// (`pf::draw_solids`); `None` when one item alone outgrows a kernel's data.
pub(crate) fn solids_layer(e: &mut Enc, src: &GpuImage, so: &Solids) -> Option<GpuImage> {
    let (w, h) = (src.width, src.height);
    let stride = SOLID_HEAD + 2 * so.max_n.max(1) + 4;
    let mut items = Items::new(stride, w, h);
    let mut base: Option<GpuImage> = None;
    let mut rec = vec![0f32; stride - 4];
    for it in &so.items {
        let Some(verts) = so.verts.get(it.first as usize..(it.first as usize).saturating_add(it.n as usize)) else { continue };
        let bb = pf::solid_bbox(it, &so.verts);
        if !items.fits(bb) && !items.is_empty() {
            let full = std::mem::replace(&mut items, Items::new(stride, w, h));
            base = Some(pass(e, src, full, base, w, h)?);
        }
        rec.fill(0.0);
        rec[0] = it.kind as f32;
        rec[1] = it.n as f32;
        rec[2..6].copy_from_slice(&it.c);
        rec[6] = it.r;
        rec[7..10].copy_from_slice(&it.l);
        rec[10..14].copy_from_slice(&it.k);
        for (i, v) in verts.iter().enumerate() {
            rec[SOLID_HEAD + 2 * i] = v[0];
            rec[SOLID_HEAD + 2 * i + 1] = v[1];
        }
        items.push(bb, &rec);
    }
    if !items.is_empty() {
        base = Some(pass(e, src, items, base, w, h)?);
    }
    Some(match base {
        Some(b) => b,
        None => e.image(w, h),
    })
}

/// One `pf_raster` pass of `items` over `base` (a transparent frame when `None`).
fn pass(e: &mut Enc, src: &GpuImage, items: Items, base: Option<GpuImage>, w: u32, h: u32) -> Option<GpuImage> {
    let tx = items.tx as u32;
    let (data, items_at, stride) = items.data()?;
    let buf = e.data(&data);
    let base = base.unwrap_or_else(|| e.zeros(w, h));
    let mut p = Params::default();
    p.u[0] = [items_at, stride, tx, 0];
    let out = e.scratch(w, h);
    e.pixels("pf_raster", &p, src, Some(&base), &out, Some(&buf));
    Some(out)
}

pub(crate) fn apply(e: &mut Enc, ctx: &EffectCtx, b: GBuf) -> Option<GBuf> {
    let (w, h) = (b.img.width, b.img.height);
    let s = Settings::new(ctx);
    let geo = Geo { w, h, offset: b.offset, scale: b.scale };
    let layer = pf::layer_grid(ctx, &s, geo);
    let own = match s.needs_own(layer.is_some()) {
        true => Some(pf::grid_from_sums(&grid_sums(e, &b.img, s.cols, s.rows)?, s.cols, s.rows, w, h)),
        false => None,
    };
    let inp = Inputs { own, layer, audio: pf::audio_rows(ctx, &s) };
    let plan = pf::plan(&s, &inp, ctx, geo);
    let mut fx = match &plan.solids {
        Some(so) => solids_layer(e, &b.img, so)?,
        None => crate::fx_sim::sprite_layer(e, &b.img, &plan.sprites)?,
    };
    if let Some(gl) = &plan.glow {
        fx = super::radiant_glow::glow(e, gl, &fx, None);
    }
    // fx_sim::sprites' post (SpritePlan::finish).
    let mut p = Params::default();
    match plan.sprites.post {
        Post::Replace => return Some(GBuf { img: fx, ..b }),
        Post::Combine(m) => p.u[0] = [0, m, 0, 0],
        Post::Lerp(t) => {
            p.u[0][0] = 1;
            p.f[0][0] = t;
        }
        Post::OverBlack => p.u[0][0] = 2,
    }
    let out = e.scratch(w, h);
    e.pixels("fxm_post", &p, &b.img, Some(&fx), &out, None);
    Some(GBuf { img: out, ..b })
}
