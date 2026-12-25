//! Footage frames upload once per decoded frame. `GpuContext::upload_buf` keeps
//! a texture while the same `Arc<Buf>` is alive, and plain footage used to reach it as a fresh
//! copy every frame (one upload per frame, even for a still). [`GpuContext::upload_footage`]
//! keeps the texture of the frame object the footage source hands over (the media pool's
//! `Arc<Image>`, which stands for its path, frame, reduced level, size and float curve) at the
//! bit depth it was quantised to, in the same cache: upstream's per-context byte budget, its
//! least-recently-used eviction and its one-time warning. The frame is held weakly (like the
//! layer buffers), so a frame the pool drops and decodes again uploads again, and its address
//! can't be taken by another frame while the entry exists.

use std::borrow::Cow;
use std::sync::{Arc, Weak};

use effectcraft_effects::Buf;
use effectcraft_raster::Image;

use super::{GpuContext, GpuImage, Upload};

/// What a cached upload was made from.
pub(super) enum Owner {
    /// A layer buffer (`upload_buf`).
    Buf(Weak<Buf>),
    /// A decoded footage frame quantised to `levels` (`f32` bits; `None`: 32 bpc, as decoded).
    Frame { frame: Weak<Image>, levels: Option<u32> },
}

impl Owner {
    /// The upload of layer buffer `b`.
    pub(super) fn is_buf(&self, b: &Arc<Buf>) -> bool {
        matches!(self, Owner::Buf(w) if w.upgrade().is_some_and(|x| Arc::ptr_eq(&x, b)))
    }

    /// The upload of `frame` at `levels`.
    fn is_frame(&self, frame: &Arc<Image>, levels: Option<f32>) -> bool {
        matches!(self, Owner::Frame { frame: w, levels: l } if *l == levels.map(f32::to_bits) && w.upgrade().is_some_and(|x| Arc::ptr_eq(&x, frame)))
    }

    /// What it was made from still exists.
    pub(super) fn alive(&self) -> bool {
        match self {
            Owner::Buf(w) => w.strong_count() > 0,
            Owner::Frame { frame, .. } => frame.strong_count() > 0,
        }
    }
}

impl GpuContext {
    /// The texture of footage frame `frame` quantised to `levels` (8/16 bpc; `None` in 32 bpc):
    /// the cached one while the same frame object is alive, else `prepare`'s pixels (the frame
    /// itself or its quantised copy) uploaded and kept. `None` when it doesn't fit the device.
    pub(crate) fn upload_footage<'f>(&self, frame: &Arc<Image>, levels: Option<f32>, prepare: impl FnOnce() -> Cow<'f, Image>) -> Option<GpuImage> {
        let key = Arc::as_ptr(frame) as usize;
        if let Ok(mut u) = self.uploads.lock() {
            u.clock += 1;
            let now = u.clock;
            if let Some(e) = u.map.get_mut(&key)
                && e.buf.is_frame(frame, levels)
            {
                e.last_use = now;
                return Some(e.img.clone());
            }
        }
        let px = prepare();
        let img = self.upload_image(&px)?;
        let entry = Upload {
            buf: Owner::Frame { frame: Arc::downgrade(frame), levels: levels.map(f32::to_bits) },
            img: img.clone(),
            bytes: px.data.len() * 16,
            last_use: 0,
        };
        self.keep_upload(key, entry);
        Some(img)
    }

    /// Keep upload `entry` under `key` within the upload budget, as `upload_buf` keeps its own:
    /// textures of freed sources go at once, then the least recently used over budget; a
    /// one-time warning when the budget is full.
    fn keep_upload(&self, key: usize, mut entry: Upload) {
        let Ok(mut u) = self.uploads.lock() else { return };
        entry.last_use = u.clock;
        let bytes = entry.bytes;
        if let Some(old) = u.map.insert(key, entry) {
            u.bytes -= old.bytes;
        }
        u.bytes += bytes;
        let budget = self.upload_budget();
        // Textures of freed sources go at once (nothing can hit them again), as
        // `upload_buf` drops them, not only over budget.
        let dead: Vec<usize> = u.map.iter().filter(|(_, e)| !e.buf.alive()).map(|(k, _)| *k).collect();
        for k in dead {
            if let Some(e) = u.map.remove(&k) {
                u.bytes -= e.bytes;
            }
        }
        if u.bytes > budget && !self.upload_full_warned.swap(true, std::sync::atomic::Ordering::Relaxed) {
            log::warn!(
                target: "effectcraft_gpu",
                "GPU upload cache full ({} MB): evicting layer textures, which upload again when next used; a frame whose static layers exceed it re-uploads them every frame",
                budget >> 20
            );
        }
        while u.bytes > budget {
            let Some(k) = u.map.iter().min_by_key(|(_, e)| e.last_use).map(|(k, _)| *k) else { break };
            if let Some(e) = u.map.remove(&k) {
                u.bytes -= e.bytes;
            }
        }
    }
}

#[cfg(test)]
#[path = "tests_upload_key.rs"]
mod tests;
