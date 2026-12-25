//! What the app's flow estimator ([`super::GpuEstimator`]) keeps on its device
//! between pairs:
//!
//! - **The pool** ([`super::graph::Pool`]): every buffer of the last pair, taken again by size and
//!   cleared before use (the graph then reads what fresh zeroed buffers give: the same bits).
//!   A pair of another size drops the buffers it doesn't take.
//! - **The pyramids of the last two frames**, keyed by their luma plane (compared bit for bit): an
//!   in-order run's pair k+1 starts from frame B of pair k, whose pyramid is then bound as it is
//!   (no upload, no rebuild). A third frame returns the oldest pyramid's buffers to the pool.
//!
//! At 1920 × 1080 this is about the pair's 421 MB tally plus one more frame's pyramid (≈ 66 MB):
//! [`Keep::bytes`], reported as `FlowStats::resident_bytes`. Dropped with the estimator, on a
//! device change or loss, after any failed pair, and on [`super::GpuEstimator::release`] (Purge,
//! Free GPU Memory).

use std::sync::Weak;

use super::graph::{Graph, Pool};
use super::pyramid::GLevel;
use crate::context::GpuContext;

/// Frames whose pyramids are kept.
const FRAMES: usize = 2;

/// One frame's pyramid on the device.
struct Kept {
    luma: Vec<f32>,
    sizes: Vec<(usize, usize)>,
    /// The structure image's channels (`luma` is the channel-planar plane).
    ch: usize,
    /// (pack, pack2) per level.
    levels: Vec<(wgpu::Buffer, wgpu::Buffer)>,
}

/// See the module docs.
#[derive(Default)]
pub(crate) struct Keep {
    pub(crate) pool: Pool,
    frames: Vec<Kept>,
    shape: Option<(usize, usize, usize, usize, usize)>,
    /// The device the buffers live on (the context's own `display_free` allocation, as the
    /// pipeline caches key it).
    device: Option<Weak<crate::display_free::DisplayFree>>,
}

fn same_bits(x: &[f32], y: &[f32]) -> bool {
    x.len() == y.len() && x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits())
}

impl Keep {
    /// Drop kept frames and pooled buffers when `(w, h, ch, min_side, stride)` changes.
    pub(crate) fn set_shape(&mut self, shape: (usize, usize, usize, usize, usize)) {
        if self.shape != Some(shape) {
            self.frames.clear();
            self.pool.set_shape(shape);
            self.shape = Some(shape);
        }
    }

    /// Use `ctx`'s device: anything kept for another one is dropped.
    pub(crate) fn bind(&mut self, ctx: &GpuContext) {
        let id = std::sync::Arc::downgrade(&ctx.display_free);
        if !self.device.as_ref().is_some_and(|d| d.ptr_eq(&id) && d.strong_count() > 0) {
            self.clear();
            self.device = Some(id);
        }
    }

    /// Drop everything.
    pub(crate) fn clear(&mut self) {
        *self = Keep::default();
    }

    /// The levels of the frame whose luma plane is `luma` with level sizes `sizes`, bound into `g`
    /// as external buffers; `None` when it isn't kept.
    /// Of `ch` channels (a kept pyramid of another channel count is another frame).
    pub(crate) fn levels(&self, g: &mut Graph, luma: &[f32], sizes: &[(usize, usize)], ch: usize) -> Option<Vec<GLevel>> {
        let k = self.frames.iter().find(|k| k.ch == ch && k.sizes == sizes && k.levels.len() == sizes.len() && same_bits(&k.luma, luma))?;
        Some(k.levels.iter().zip(sizes).map(|((p, p2), &(w, h))| GLevel { w, h, ch, pack: g.external(p), pack2: g.external(p2) }).collect())
    }

    /// Keep a frame's pyramid (its levels' buffers, finest first; of `ch`
    /// channels); the oldest of [`FRAMES`] goes back to the pool.
    pub(crate) fn add(&mut self, luma: Vec<f32>, sizes: Vec<(usize, usize)>, ch: usize, levels: Vec<(wgpu::Buffer, wgpu::Buffer)>) {
        if levels.len() != sizes.len() {
            levels.into_iter().for_each(|(a, b)| {
                self.pool.give(a);
                self.pool.give(b);
            });
            return;
        }
        self.frames.push(Kept { luma, sizes, ch, levels });
        while self.frames.len() > FRAMES {
            let old = self.frames.remove(0);
            for (a, b) in old.levels {
                self.pool.give(a);
                self.pool.give(b);
            }
        }
    }

    /// Forget the kept pyramids (their buffers go back to the pool).
    pub(crate) fn forget_frames(&mut self) {
        for k in std::mem::take(&mut self.frames) {
            for (a, b) in k.levels {
                self.pool.give(a);
                self.pool.give(b);
            }
        }
    }

    /// Bytes kept on the device.
    pub(crate) fn bytes(&self) -> u64 {
        self.pool.bytes() + self.frames.iter().flat_map(|k| &k.levels).map(|(a, b)| a.size() + b.size()).sum::<u64>()
    }

    /// Frames whose pyramid is kept (tests).
    #[cfg(test)]
    pub(crate) fn frames(&self) -> usize {
        self.frames.len()
    }
}
