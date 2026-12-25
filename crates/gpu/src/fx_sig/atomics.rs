//! Integer atomics for deterministic sums on the GPU
//! A24): a self-contained pipeline set and bind group layout, `Pipes`-style like
//! `particles.rs`, that any `fx_sig` member reuses (built for Flow Retime's softmax splat earlier;
//! Facet Trace's cell sums and later ones take the same module).
//!
//! **Why integers.** WGSL has no float atomics, and a float sum in arbitrary order is not
//! deterministic. Values are quantised to **fixed point** (`round(v · 2^bits)`, ties to even)
//! and added as **64-bit two's complement integers** emulated on `u32` word pairs with a carry
//! ([`WGSL`]'s `at_add`): integer addition is associative, so the total is the same bits in any
//! order, on any device and in any run.
//!
//! **The module.** [`Pipes::build`] compiles `[WGSL, body]` as one shader module with one bind
//! group layout: a uniform block (binding 0), `ro` read-only storage buffers (1…), `rw`
//! read-write ones (after them) and the accumulator `at_acc: array<atomic<u32>>` at
//! [`ACC_BINDING`] (the prelude declares it; the body declares the others with any element type).
//! A device has 8 storage bindings per stage by default: `ro + rw` is at most 7. A family without
//! the accumulator ([`Family::acc`] false: the flow estimate) builds the same way without the
//! prelude.
//! Each kernel builds on its own: one the driver rejects is logged and listed in
//! [`Pipes::missing`], the family then falls back to its CPU path. [`cached`] keeps one set per
//! family and device (a `fx_sig` member never touches upstream's `GpuContext`).
//!
//! **Two stages (per-tile scale).** A kernel may first sum a tile's contributions in workgroup
//! memory (`var<workgroup> … : array<atomic<i32>, N>`, its own fixed `N`), then flush each
//! partial with `at_add_i32`. A partial must fit an `i32`: [`Scale::fit_tile`] gives the fraction
//! bits for which `tile_terms` values of magnitude ≤ `limit` can't overflow it. Contributions that
//! scatter (a splat) go straight to the global stage with `at_add`.
//!
//! **Overflow rule.** The caller clamps every value to ±`limit` before quantising and bounds the
//! terms a sum can receive; [`Scale::fit`] then guarantees `|sum| < 2^62` (a bit of headroom under
//! `i64`). Past that bound a sum wraps (two's complement), never traps. Example: the cell sums
//! (SDR values ≤ 1 at 2^12, a whole 4K frame in one cell: 8.3 M × 2^12 ≈ 2^35, far inside);
//! Flow Retime's splat (colour ≤ 64 × weight ≤ e^10 at 2^20 per contribution, ≈ 2^41, a few
//! million contributions per output pixel before the bound).
//!
//! **CPU twins.** [`quantize`] and [`to_f32`] are the WGSL `at_q` / `at_f32` in Rust (the same
//! f32 arithmetic), so a CPU oracle can use the same fixed point and match exactly.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::context::{GpuContext, init_resource};

/// The prelude every atomics module starts with (`at_` helpers, the accumulator binding).
pub(crate) const WGSL: &str = include_str!("../shaders/fx_sig_atomics.wgsl");

/// The accumulator's binding (`at_acc`).
pub(crate) const ACC_BINDING: u32 = 9;
/// A texture family's source texture and output storage texture ([`cached_tex`]).
pub(crate) const TEX_BINDING: u32 = 10;
pub(crate) const OUT_BINDING: u32 = 11;

/// A family's module: its label (log lines, the cache), its WGSL body (after [`WGSL`] when it
/// sums with the accumulator), its kernels and its storage bindings (`ro` read-only from 1, then
/// `rw` read-write; `1 + ro + rw` must not reach [`ACC_BINDING`]).
pub(crate) struct Family {
    pub label: &'static str,
    pub body: &'static str,
    pub kernels: &'static [&'static str],
    pub ro: usize,
    pub rw: usize,
    /// The accumulator binding and the `at_` prelude.
    pub acc: bool,
}

/// Storage bindings a stage may have on a default device.
const MAX_STORAGE: usize = 8;

/// A family's pipelines on one device.
pub(crate) struct Pipes {
    pub(crate) bgl: wgpu::BindGroupLayout,
    pipes: HashMap<&'static str, wgpu::ComputePipeline>,
    /// Entry points that failed to build, and why.
    pub(crate) missing: Vec<(&'static str, String)>,
    pub(crate) ro: usize,
    pub(crate) rw: usize,
    pub(crate) acc: bool,
    /// The family's kernels.
    pub(crate) kernels: &'static [&'static str],
}

impl Pipes {
    /// The pipeline of `kernel` (`None`: it didn't build, or a test hook drops it).
    pub(crate) fn get(&self, kernel: &str) -> Option<&wgpu::ComputePipeline> {
        #[cfg(test)]
        if test_hook::FORCE_MISSING.with(std::cell::Cell::get) == Some(kernel) {
            return None;
        }
        self.pipes.get(kernel)
    }

    /// Every kernel of `kernels` built.
    pub(crate) fn has_all(&self, kernels: &[&str]) -> bool {
        kernels.iter().all(|k| self.get(k).is_some())
    }

    /// Build `family` on `ctx`'s device. `Err`: the shader module or the layout failed (every
    /// kernel unavailable); a kernel that alone fails is in [`Pipes::missing`].
    /// With `tex`, the layout also has a sampled texture at
    /// [`TEX_BINDING`] (`texture_2d<f32>`) and an `rgba32float` write-only storage texture at
    /// [`OUT_BINDING`] (Facet Trace reads the layer and writes its output directly).
    pub(crate) fn build(ctx: &GpuContext, family: &Family, tex: bool) -> Result<Pipes, String> {
        let d = &ctx.device;
        let storage = family.ro + family.rw + usize::from(family.acc);
        if 1 + family.ro + family.rw > ACC_BINDING as usize || storage > MAX_STORAGE.min(d.limits().max_storage_buffers_per_shader_stage as usize) {
            return Err(format!("{}: {storage} storage bindings are too many", family.label));
        }
        let src = if family.acc { [WGSL, family.body].concat() } else { family.body.to_string() };
        let module = init_resource(d, family.label, || {
            d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(family.label), source: wgpu::ShaderSource::Wgsl(src.into()) })
        })?;
        let buffer = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let mut entries = vec![buffer(0, wgpu::BufferBindingType::Uniform)];
        for b in 0..family.ro {
            entries.push(buffer(1 + b as u32, wgpu::BufferBindingType::Storage { read_only: true }));
        }
        for b in 0..family.rw {
            entries.push(buffer(1 + (family.ro + b) as u32, wgpu::BufferBindingType::Storage { read_only: false }));
        }
        if family.acc {
            entries.push(buffer(ACC_BINDING, wgpu::BufferBindingType::Storage { read_only: false }));
        }
        // The texture pair.
        if tex {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: TEX_BINDING,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            });
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: OUT_BINDING,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: crate::context::FORMAT,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            });
        }
        let bgl =
            init_resource(d, family.label, || d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(family.label), entries: &entries }))?;
        let layout = init_resource(d, family.label, || {
            d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(family.label), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 })
        })?;
        let mut pipes = HashMap::new();
        let mut missing = vec![];
        for k in family.kernels {
            let made = init_resource(d, k, || {
                d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(k),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(k),
                    compilation_options: Default::default(),
                    cache: None,
                })
            });
            match made {
                Ok(p) => {
                    pipes.insert(*k, p);
                }
                Err(e) => {
                    log::warn!("gpu: kernel {k} unavailable ({} runs on the CPU): {e}", family.label);
                    missing.push((*k, e));
                }
            }
        }
        Ok(Pipes { bgl, pipes, missing, ro: family.ro, rw: family.rw, acc: family.acc, kernels: family.kernels })
    }
}

/// The pipelines of `family` on `ctx`'s device, built on first use (a module that fails is
/// logged once and remembered: `None` from then on).
///
/// Keyed by the family and the context. The context's identity is a `Weak` to one of its own
/// allocations (`display_free`, an `Arc` every context owns; compared by address, which can't be
/// reused while the `Weak` lives): not `wgpu::Device`, whose equality is its id within its
/// instance (two headless contexts can share an id, and one's pipelines on the other's device
/// panic), and not an `Arc<GpuContext>`, which the compositor's effect code doesn't hold. Entries
/// of dropped contexts go on the next lookup.
pub(crate) fn cached(ctx: &GpuContext, family: &'static Family) -> Option<Arc<Pipes>> {
    cached_with(ctx, family, false)
}

/// [`cached`] for a family that also binds a source texture and an output
/// storage texture ([`Pipes::build`]).
pub(crate) fn cached_tex(ctx: &GpuContext, family: &'static Family) -> Option<Arc<Pipes>> {
    cached_with(ctx, family, true)
}

/// (the family's address, the context's identity, its pipelines)
type Cache = Mutex<Vec<(usize, Weak<crate::display_free::DisplayFree>, Option<Arc<Pipes>>)>>;

fn cache() -> &'static Cache {
    static CACHE: OnceLock<Cache> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// Drop the pipelines of contexts that are gone (`DisplayFree`'s drop, so a
/// dropped context's device isn't kept alive until the next lookup, `1850-followups` 10 / 12).
pub(crate) fn forget_dead() {
    let dead: Vec<_> = {
        let mut c = cache().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (dead, live) = std::mem::take(&mut *c).into_iter().partition(|(_, w, _)| w.strong_count() == 0);
        *c = live;
        dead
    };
    drop(dead); // outside the lock
}

/// Cached families of the context `id` names (tests).
#[cfg(test)]
pub(crate) fn cached_for(id: &Weak<crate::display_free::DisplayFree>) -> usize {
    cache().lock().map(|c| c.iter().filter(|(_, w, _)| w.ptr_eq(id)).count()).unwrap_or(0)
}

fn cached_with(ctx: &GpuContext, family: &'static Family, tex: bool) -> Option<Arc<Pipes>> {
    let id = Arc::downgrade(&ctx.display_free);
    let fam = std::ptr::from_ref(family) as usize ^ usize::from(tex);
    let mut c = cache().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    c.retain(|(_, w, _)| w.strong_count() > 0);
    if let Some((.., p)) = c.iter().find(|(f, w, _)| *f == fam && w.ptr_eq(&id)) {
        return p.clone();
    }
    let built = match Pipes::build(ctx, family, tex) {
        Ok(p) => Some(Arc::new(p)),
        Err(e) => {
            log::warn!("gpu: the {} module is unavailable (it runs on the CPU): {e}", family.label);
            None
        }
    };
    c.push((fam, id, built.clone()));
    built
}

/// Fixed-point fraction bits of a sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scale {
    pub bits: u32,
}

// The rules and the CPU twins are for the families' oracles and plans (Facet Trace).
#[cfg_attr(not(test), allow(dead_code))]
impl Scale {
    /// `2^bits` as the kernels multiply by it.
    pub fn one(self) -> f32 {
        (1u64 << self.bits.min(62)) as f32
    }

    /// The most fraction bits (at most `max_bits`) with which `terms` values of magnitude ≤ `limit`
    /// sum to less than 2^62 (the global stage's overflow rule). `None`: not even 0 bits fit, or
    /// a bound that isn't a finite positive number.
    pub fn fit(limit: f64, terms: u64, max_bits: u32) -> Option<Scale> {
        Scale::fit_under(limit, terms, max_bits, 62)
    }

    /// [`Scale::fit`] for a workgroup partial: `tile_terms` values (a 16 × 16 tile: 256) of
    /// magnitude ≤ `limit` stay under 2^30 in an `i32` (the per-tile scale).
    pub fn fit_tile(limit: f64, tile_terms: u64, max_bits: u32) -> Option<Scale> {
        Scale::fit_under(limit, tile_terms, max_bits, 30)
    }

    fn fit_under(limit: f64, terms: u64, max_bits: u32, room: u32) -> Option<Scale> {
        if !limit.is_finite() || limit <= 0.0 {
            return None;
        }
        let total = limit * terms.max(1) as f64;
        let cap = 2f64.powi(room as i32);
        (0..=max_bits.min(40)).rev().find(|b| total * 2f64.powi(*b as i32) < cap).map(|bits| Scale { bits })
    }
}

#[cfg_attr(not(test), allow(dead_code))]
/// WGSL `at_q`: `round(v · one)` (ties to even, f32 arithmetic) as an `i64`. `v · one` must be
/// below 2^62 in magnitude (the caller clamped `v`). Non-finite values give 0.
pub fn quantize(v: f32, one: f32) -> i64 {
    let x = (v * one).round_ties_even();
    if !x.is_finite() {
        return 0;
    }
    let m = x.abs();
    let hi = (m / 4_294_967_296.0).floor();
    let lo = m - hi * 4_294_967_296.0;
    let q = ((hi as u64) << 32) | (lo as u64);
    if x < 0.0 { (q as i64).wrapping_neg() } else { q as i64 }
}

#[cfg_attr(not(test), allow(dead_code))]
/// WGSL `at_f32`: an `i64` sum as `f32` (sign and magnitude, `hi · 2^32 + lo` in f32).
pub fn to_f32(s: i64) -> f32 {
    let m = s.unsigned_abs();
    let v = ((m >> 32) as u32 as f32) * 4_294_967_296.0 + (m as u32 as f32);
    if s < 0 { -v } else { v }
}

/// Test hook: a kernel treated as missing on this thread.
#[cfg(test)]
pub(crate) mod test_hook {
    use std::cell::Cell;

    thread_local! {
        pub(crate) static FORCE_MISSING: Cell<Option<&'static str>> = const { Cell::new(None) };
    }
}

#[cfg(test)]
#[path = "atomics_tests.rs"]
mod tests;
