//! Facet Trace on the GPU. The CPU render `effectcraft_effects::facet` is the
//! oracle; both share its plan (`facet::plan`).
//!
//! Passes:
//! 1. `ft_luma` (the shared kernel module, `shaders/fx_sig_facet_luma.wgsl`): the ¼-resolution
//!    integer luma, read back once; the CPU builds (or finds in its cache) the plan from it. With
//!    Hold > 1 the hold frame comes from the host on the CPU, so its luma is computed there.
//! 2. A module of its own (`shaders/fx_sig_facet.wgsl` after the atomics prelude,
//!    [`crate::fx_sig::atomics::cached_tex`]: storage buffers, the integer accumulator, the source
//!    texture and the output storage texture): the cell ids (`ft_tri_ids` over the plan's tile
//!    bins, or `ft_jfa_seed` and one `ft_jfa` per Jump Flood step), the fixed-point sums
//!    (`ft_sum`), the means and fills (`ft_resolve`) and the picture (`ft_draw`), recorded in the
//!    frame's encoder.
//!
//! Contours' band ids (`ft_contour_ids`, the field uploaded from the plan) and the
//! moved cells of Build / Extrude / Shatter-out (`ft_draw_anim`, the pieces and their tile bins
//! from the CPU, `effectcraft_effects::facet::animate`) in place of `ft_draw`.
//!
//! Buffers above the device's storage-binding size, a side above
//! [`effectcraft_effects::facet::GPU_MAX_SIDE`] or a missing kernel decline the frame (the CPU
//! renders it).

use std::sync::Arc;

use effectcraft_effects::EffectCtx;
use effectcraft_effects::facet::{self as ft, Geom, STYLE_CRYSTALS, Settings, animate, cells, plan};

use crate::context::{Enc, GpuImage, Params};
use crate::effects::GBuf;
use crate::fx_sig::atomics::{self, ACC_BINDING, Family, OUT_BINDING, Pipes, TEX_BINDING};

/// The module's kernels (one that fails to build sends Facet Trace to the CPU).
pub(crate) const KERNELS: &[&str] = &["ft_tri_ids", "ft_jfa_seed", "ft_jfa", "ft_sum", "ft_resolve", "ft_draw", "ft_contour_ids", "ft_draw_anim"];

/// Read-only and read-write storage bindings (1…5, 6…7) besides the accumulator.
const RO: usize = 5;
const RW: usize = 2;

pub(crate) static FAMILY: Family =
    Family { label: "effectcraft facet trace", body: include_str!("../shaders/fx_sig_facet.wgsl"), kernels: KERNELS, ro: RO, rw: RW, acc: true };

/// The module's pipelines on `ctx` (built once per device).
pub(crate) fn pipes(ctx: &crate::context::GpuContext) -> Option<Arc<Pipes>> {
    atomics::cached_tex(ctx, &FAMILY)
}

/// One kernel's uniforms (`FtParams` in the WGSL).
#[derive(Clone, Copy, Debug, Default)]
struct FtParams {
    u: [[u32; 4]; 4],
    f: [[f32; 4]; 8],
}

impl FtParams {
    fn bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(192);
        for x in self.u.iter().flatten() {
            v.extend_from_slice(&x.to_le_bytes());
        }
        for x in self.f.iter().flatten() {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    }
}

fn words(v: &[u32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len().max(4) * 4);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    while b.len() < 16 {
        b.push(0);
    }
    b
}

/// One dispatch of the module.
struct Run<'a> {
    kernel: &'static str,
    p: FtParams,
    ro: [Option<&'a wgpu::Buffer>; RO],
    rw: [Option<&'a wgpu::Buffer>; RW],
    acc: Option<&'a wgpu::Buffer>,
    out: Option<&'a GpuImage>,
    groups: (u32, u32),
}

impl<'a> Run<'a> {
    fn new(kernel: &'static str, p: FtParams, groups: (u32, u32)) -> Run<'a> {
        Run { kernel, p, ro: [None; RO], rw: [None; RW], acc: None, out: None, groups }
    }
}

/// The frame's recorder: the pipelines, the source view and the dummies unbound slots take.
struct Exec<'e, 'g> {
    e: &'e mut Enc<'g>,
    pipes: Arc<Pipes>,
    src: wgpu::TextureView,
    dummy_ro: wgpu::Buffer,
    dummy_rw: [wgpu::Buffer; 2],
    dummy_acc: wgpu::Buffer,
    dummy_out: GpuImage,
    limit: u64,
}

impl<'e, 'g> Exec<'e, 'g> {
    fn new(e: &'e mut Enc<'g>, pipes: Arc<Pipes>, src: &GpuImage) -> Exec<'e, 'g> {
        let g = e.g;
        let mk = || {
            g.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("facet dummy"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let limit = g.device.limits().max_storage_buffer_binding_size.min(g.device.limits().max_buffer_size);
        let dummy_out = e.scratch(1, 1);
        // The source may be another `Enc`'s image (a held frame): mark it escaped so its owner
        // doesn't reuse it before this encoder's passes ran (upstream's `Enc::record` rule).
        e.uses(src);
        Exec { src: src.texture.create_view(&Default::default()), dummy_ro: mk(), dummy_rw: [mk(), mk()], dummy_acc: mk(), dummy_out, pipes, e, limit }
    }

    /// A read-only storage buffer of `v` (`None`: over the binding limit).
    fn upload(&self, v: &[u32]) -> Option<wgpu::Buffer> {
        if (v.len() as u64) * 4 > self.limit {
            return None;
        }
        Some(self.e.g.buffer_init(Some("facet"), &words(v), wgpu::BufferUsages::STORAGE))
    }

    /// A zeroed read-write buffer of `n` words.
    fn zeroed(&self, n: u64) -> Option<wgpu::Buffer> {
        let size = (n.max(4) * 4).div_ceil(16) * 16;
        if size > self.limit {
            return None;
        }
        Some(self.e.g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("facet"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }))
    }

    fn run(&mut self, r: &Run) -> Option<()> {
        let g = self.e.g;
        let pipe = self.pipes.get(r.kernel)?;
        let ub = g.buffer_init(Some(r.kernel), &r.p.bytes(), wgpu::BufferUsages::UNIFORM);
        let out_img = r.out.unwrap_or(&self.dummy_out);
        let out_view = out_img.texture.create_view(&Default::default());
        let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() }];
        for (i, b) in r.ro.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry { binding: 1 + i as u32, resource: b.unwrap_or(&self.dummy_ro).as_entire_binding() });
        }
        for (i, b) in r.rw.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry { binding: 1 + (RO + i) as u32, resource: b.unwrap_or(&self.dummy_rw[i]).as_entire_binding() });
        }
        entries.push(wgpu::BindGroupEntry { binding: ACC_BINDING, resource: r.acc.unwrap_or(&self.dummy_acc).as_entire_binding() });
        entries.push(wgpu::BindGroupEntry { binding: TEX_BINDING, resource: wgpu::BindingResource::TextureView(&self.src) });
        entries.push(wgpu::BindGroupEntry { binding: OUT_BINDING, resource: wgpu::BindingResource::TextureView(&out_view) });
        let bg = g.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(r.kernel), layout: &self.pipes.bgl, entries: &entries });
        if let Some(o) = r.out {
            self.e.uav_barrier(&o.texture);
        }
        let max = g.device.limits().max_compute_workgroups_per_dimension;
        if r.groups.0 > max || r.groups.1 > max {
            return None;
        }
        let enc = self.e.record(&[out_img]);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(r.kernel), timestamp_writes: None });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(r.groups.0.max(1), r.groups.1.max(1), 1);
        Some(())
    }
}

fn groups16(w: u32, h: u32) -> (u32, u32) {
    (w.div_ceil(16), h.div_ceil(16))
}

fn groups64(n: usize) -> (u32, u32) {
    ((n as u32).div_ceil(64), 1)
}

/// The plan's input from the GPU: `ft_luma` read back (`None`: no readback, or no kernel).
pub(crate) fn luma(e: &mut Enc, img: &GpuImage, g: u32) -> Option<plan::Luma> {
    if !e.g.has_kernel("ft_luma") {
        return None;
    }
    let (pw, ph) = plan::cells_of(img.width, img.height, g);
    let tex = e.scratch(pw, ph);
    let mut p = Params::default();
    p.u[0] = [g, img.width, img.height, 0];
    e.pixels("ft_luma", &p, img, None, &tex, None);
    let bytes = e.read_texture(&tex.texture, pw, ph, 16)?;
    let data = bytes
        .as_chunks::<16>()
        .0
        .iter()
        .map(|c| {
            let f = |k: usize| f32::from_le_bytes([c[4 * k], c[4 * k + 1], c[4 * k + 2], c[4 * k + 3]]).clamp(0.0, 255.0) as u8;
            [f(0), f(1), f(2), f(3)]
        })
        .collect();
    Some(plan::Luma { w: pw, h: ph, g, data })
}

pub(crate) fn apply(e: &mut Enc, ctx: &EffectCtx, b: GBuf) -> Option<GBuf> {
    let (w, h) = (b.img.width, b.img.height);
    if w > ft::GPU_MAX_SIDE || h > ft::GPU_MAX_SIDE {
        return None;
    }
    let pipes = pipes(e.g)?;
    if !pipes.has_all(KERNELS) {
        return None;
    }
    let s = Settings::of(ctx, w, h, b.scale);
    let geom = Geom { w, h, offset: b.offset, scale: b.scale };
    let gsz = plan::grid(b.scale);
    let (src, l) = match ft::held_source(ctx, &s, &geom) {
        Some(held) => (e.g.upload_image(&held.img)?, plan::luma_of(&held.img, gsz)),
        None => {
            let l = luma(e, &b.img, gsz)?;
            (b.img.clone(), l)
        }
    };
    let plan = ft::frame_plan(ctx, &s, &geom, &l);
    let pieces = ft::frame_pieces(&s, &geom, &plan, &l);
    let out = run(e, pipes, &plan, &s, &src, pieces.as_deref())?;
    Some(GBuf { img: out, ..b })
}

/// Record the frame's passes on `src` (the bench and the tests call this with a plan of theirs).
pub(crate) fn run(e: &mut Enc, pipes: Arc<Pipes>, plan: &plan::Plan, s: &Settings, src: &GpuImage, pieces: Option<&[animate::Piece]>) -> Option<GpuImage> {
    let (w, h) = (src.width, src.height);
    if plan.w != w || plan.h != h || plan.cells.is_empty() {
        return Some(src.clone());
    }
    let crystals = plan.style == STYLE_CRYSTALS;
    let n = plan.cells.len();
    let px = u64::from(w) * u64::from(h);
    let out = e.scratch(w, h);
    let mut x = Exec::new(e, pipes, src);
    let pts = x.upload(&plan.points.iter().flat_map(|p| [p[0] as u32, p[1] as u32]).collect::<Vec<_>>())?;
    // 1. Cell ids.
    let (ids, geom) = if let Some(f) = &plan.field {
        // Contours: each pixel's band from the field.
        let planes = x.upload(&f.planes)?;
        let ids = x.zeroed(px)?;
        let mut p = FtParams::default();
        p.u[0] = [w, h, f.w, f.h];
        p.u[1] = [f.g, f.levels, u32::from(f.colour), 0];
        let mut r = Run::new("ft_contour_ids", p, groups16(w, h));
        r.ro[0] = Some(&planes);
        r.rw[0] = Some(&ids);
        x.run(&r)?;
        (ids, x.upload(&[])?)
    } else if crystals {
        let geom = x.upload(&plan.adj_off.iter().chain(&plan.adj).copied().collect::<Vec<_>>())?;
        let (mut cur, mut next) = (x.zeroed(px)?, x.zeroed(px)?);
        let mut p = FtParams::default();
        p.u[0] = [w, h, plan.points.len() as u32, 0];
        let mut r = Run::new("ft_jfa_seed", p, groups64(plan.points.len()));
        r.ro[0] = Some(&pts);
        r.rw[0] = Some(&cur);
        x.run(&r)?;
        for k in cells::jfa_steps(w, h) {
            let mut p = FtParams::default();
            p.u[0] = [w, h, k, 0];
            let mut r = Run::new("ft_jfa", p, groups16(w, h));
            r.ro[0] = Some(&pts);
            r.ro[1] = Some(&cur);
            r.rw[0] = Some(&next);
            x.run(&r)?;
            std::mem::swap(&mut cur, &mut next);
        }
        (cur, geom)
    } else {
        let tris: Vec<u32> = plan.tris.iter().zip(&plan.border).flat_map(|(t, b)| [t[0], t[1], t[2], u32::from(*b)]).collect();
        let geom = x.upload(&tris)?;
        let bins = cells::bins(plan);
        let tiles = bins.cols * bins.rows;
        let bins_buf = x.upload(&bins.off.iter().chain(&bins.list).copied().collect::<Vec<_>>())?;
        let ids = x.zeroed(px)?;
        let mut p = FtParams::default();
        p.u[0] = [w, h, bins.cols, tiles];
        let mut r = Run::new("ft_tri_ids", p, groups16(w, h));
        r.ro = [Some(&pts), Some(&geom), Some(&bins_buf), None, None];
        r.rw[0] = Some(&ids);
        x.run(&r)?;
        (ids, geom)
    };
    // 2. Sums.
    let acc = x.zeroed(10 * n as u64)?;
    let mut p = FtParams::default();
    p.u[0] = [w, h, u32::from(crystals), n as u32];
    let mut r = Run::new("ft_sum", p, groups16(w, h));
    r.ro[1] = Some(&ids);
    r.acc = Some(&acc);
    x.run(&r)?;
    // 3. Resolve.
    let info: Vec<u32> = plan
        .cells
        .iter()
        .flat_map(|c| {
            let centroid = c.centroid[1] * w + c.centroid[0];
            [c.a[0].to_bits(), c.a[1].to_bits(), c.b[0].to_bits(), c.b[1].to_bits(), c.fa.to_bits(), c.fb.to_bits(), c.shade.to_bits(), centroid]
        })
        .collect();
    let info = x.upload(&info)?;
    let colours = x.zeroed(4 * n as u64)?;
    let mut p = FtParams::default();
    p.u[0] = [n as u32, s.fill, s.palette.len().min(8) as u32, w];
    for (k, c) in s.palette.iter().take(8).enumerate() {
        p.f[k] = *c;
    }
    let mut r = Run::new("ft_resolve", p, groups64(n));
    r.ro[2] = Some(&info);
    r.rw[1] = Some(&colours);
    r.acc = Some(&acc);
    x.run(&r)?;
    // 4. Draw.
    let mut p = FtParams::default();
    let flags = u32::from(s.fill == ft::FILL_GRADIENT) | u32::from(s.stroke_solid.is_some()) << 1;
    p.u[0] = [w, h, u32::from(crystals), flags];
    p.u[1] = [plan.points.len() as u32, 0, 0, 0];
    p.f[0] = [s.fill_opacity, s.stroke_px, s.dot_px, s.mix];
    p.f[1] = s.stroke_solid.unwrap_or([0.0; 4]);
    // The moved cells: their pieces (16 words each) after the tile bins.
    let anim = match pieces {
        Some(pieces) => {
            let (cols, off, list) = animate::piece_bins(pieces, w, h);
            p.u[1] = [plan.points.len() as u32, cols, off.len() as u32, (off.len() + list.len()) as u32];
            let mut words: Vec<u32> = off.into_iter().chain(list).collect();
            for pc in pieces {
                words.extend(pc.v.iter().flat_map(|v| [v[0] as u32, v[1] as u32]));
                words.extend([pc.cell, u32::from(pc.side), pc.alpha.to_bits(), pc.shade.to_bits()]);
                words.extend(pc.inv.iter().map(|v| v.to_bits()));
            }
            Some(x.upload(&words)?)
        }
        None => None,
    };
    let mut r = Run::new(if anim.is_some() { "ft_draw_anim" } else { "ft_draw" }, p, groups16(w, h));
    r.ro = [Some(&pts), Some(&geom), Some(&info), Some(anim.as_ref().unwrap_or(&ids)), Some(&colours)];
    r.out = Some(&out);
    x.run(&r)?;
    Some(out)
}
