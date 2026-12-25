//! Viewer frame textures the viewer released, kept for the next frame of the
//! same size ([`crate::context::Enc::display`]). Each displayed frame made a new texture with a
//! full mip chain; during playback that was one allocation per frame.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// Released display textures, oldest first, at most [`DisplayFree::KEEP`].
#[derive(Default)]
pub(crate) struct DisplayFree {
    free: Mutex<VecDeque<((u32, u32), wgpu::Texture)>>,
    /// Display textures created (diagnostics and tests).
    created: AtomicU64,
    /// Bumped by [`DisplayFree::clear`]: a texture handed out before a clear doesn't come back
    /// (the clear follows an out-of-memory error, and the failed frame's texture may be invalid).
    generation: AtomicU64,
}

impl DisplayFree {
    /// Textures kept: enough for the frames in flight between a release and the next display of
    /// one size, little enough that a size change holds no more than a few frames of memory.
    const KEEP: usize = 4;

    /// A released texture of `size`, if one is kept.
    pub(crate) fn take(&self, size: (u32, u32)) -> Option<wgpu::Texture> {
        let mut f = self.free.lock().ok()?;
        let i = f.iter().position(|(s, _)| *s == size)?;
        f.remove(i).map(|(_, t)| t)
    }

    /// Count a texture made because none was free.
    pub(crate) fn created(&self) {
        self.created.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn created_count(&self) -> u64 {
        self.created.load(Ordering::Relaxed)
    }

    fn give_back(&self, generation: u64, size: (u32, u32), texture: wgpu::Texture) {
        let Ok(mut f) = self.free.lock() else { return };
        if generation != self.generation.load(Ordering::Relaxed) {
            return;
        }
        if f.len() >= Self::KEEP {
            f.pop_front();
        }
        f.push_back((size, texture));
    }

    /// Video memory the kept textures hold (each with its full mip chain), for the
    /// viewer's GPU frame budget.
    pub(crate) fn bytes(&self) -> usize {
        self.free.lock().map(|f| f.iter().map(|((w, h), _)| texture_bytes(*w, *h)).sum()).unwrap_or(0)
    }

    /// Drop the oldest kept textures until the rest hold at most `max`
    /// bytes; the bytes kept.
    pub(crate) fn trim(&self, max: usize) -> usize {
        let Ok(mut f) = self.free.lock() else { return 0 };
        let mut kept: usize = f.iter().map(|((w, h), _)| texture_bytes(*w, *h)).sum();
        while kept > max {
            let Some(((w, h), _)) = f.pop_front() else { break };
            kept = kept.saturating_sub(texture_bytes(w, h));
        }
        kept
    }

    /// Forget the kept textures (memory pressure).
    pub(crate) fn clear(&self) {
        if let Ok(mut f) = self.free.lock() {
            self.generation.fetch_add(1, Ordering::Relaxed);
            f.clear();
        }
    }
}

/// The last context owning this list is gone: the static caches keyed by it
/// (`fx_sig::atomics`, the flow synthesis's resident pairs) drop its pipelines and buffers now,
/// not on their next lookup (they kept the dropped device and its video memory alive meanwhile).
impl Drop for DisplayFree {
    fn drop(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            crate::fx_sig::atomics::forget_dead();
            crate::fx_sig::flow::synth::forget_dead();
        }
    }
}

/// Bytes of a `w` × `h` RGBA8 texture with its full mip chain.
pub(crate) fn texture_bytes(w: u32, h: u32) -> usize {
    let (mut w, mut h, mut sum) = (w.max(1) as usize, h.max(1) as usize, 0usize);
    loop {
        sum = sum.saturating_add(w.saturating_mul(h).saturating_mul(4));
        if w == 1 && h == 1 {
            return sum;
        }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
}

/// Gives a display texture back to its context's [`DisplayFree`] when the last copy of its
/// [`crate::DisplayFrame`] is dropped (the frame cache and the viewers let go of it). The queue
/// runs in order, so a later frame's writes to it come after every draw already submitted.
pub(crate) struct Recycle {
    generation: u64,
    size: (u32, u32),
    texture: wgpu::Texture,
    free: Weak<DisplayFree>,
}

impl Recycle {
    pub(crate) fn new(free: &Arc<DisplayFree>, size: (u32, u32), texture: wgpu::Texture) -> Recycle {
        Recycle { generation: free.generation.load(Ordering::Relaxed), size, texture, free: Arc::downgrade(free) }
    }
}

impl std::fmt::Debug for Recycle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Recycle").field("size", &self.size).finish()
    }
}

impl Drop for Recycle {
    fn drop(&mut self) {
        if let Some(free) = self.free.upgrade() {
            free.give_back(self.generation, self.size, self.texture.clone());
        }
    }
}
