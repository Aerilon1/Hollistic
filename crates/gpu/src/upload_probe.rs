//! The frame threads' layer uploads (`GpuContext::upload_image`) in row
//! bands, and a timing probe around them. wgpu-core copies a `write_texture`'s data into its
//! staging buffer while it holds the queue's pending-writes lock (and the device's resource lock,
//! read), which the UI thread's `write_buffer` and `submit` need too: a 4K f32 frame is ≈ 130 MB
//! in one copy (the probe saw writes up to 0.6 s on `seq-4k --gpu`, under load). Bands of
//! [`BAND_BYTES`] let the UI's calls in between. The perf harness reads the probe
//! (`gpu_upload_write_max_ms`, the longest whole upload); always on (three atomics per upload).

use std::sync::atomic::{AtomicU64, Ordering};

static CALLS: AtomicU64 = AtomicU64::new(0);
static MAX_NS: AtomicU64 = AtomicU64::new(0);
static TOTAL_NS: AtomicU64 = AtomicU64::new(0);

/// The most bytes one `write_texture` of an upload copies.
pub(crate) const BAND_BYTES: usize = 8 << 20;

/// Write `img` (RGBA f32) into `texture` in row bands of at most `band` bytes (at least a row).
pub(crate) fn write_bands(queue: &wgpu::Queue, texture: &wgpu::Texture, img: &effectcraft_raster::Image, band: usize) {
    let _probe = Probe::start();
    let row = img.width as usize * 16;
    let rows = (band / row.max(1)).max(1);
    let bytes: &[u8] = bytemuck::cast_slice(&img.data);
    let mut y = 0usize;
    while y < img.height as usize {
        let h = rows.min(img.height as usize - y);
        let Some(chunk) = bytes.get(y * row..(y + h) * row) else { return };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: y as u32, z: 0 }, aspect: wgpu::TextureAspect::All },
            chunk,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(img.width * 16), rows_per_image: Some(h as u32) },
            wgpu::Extent3d { width: img.width, height: h as u32, depth_or_array_layers: 1 },
        );
        y += h;
    }
}

/// Times one upload (until dropped).
pub(crate) struct Probe(web_time::Instant);

impl Probe {
    pub(crate) fn start() -> Probe {
        Probe(web_time::Instant::now())
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        let ns = u64::try_from(self.0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        CALLS.fetch_add(1, Ordering::Relaxed);
        MAX_NS.fetch_max(ns, Ordering::Relaxed);
        TOTAL_NS.fetch_add(ns, Ordering::Relaxed);
    }
}

/// `(uploads, longest ms, total ms)` since the last call, which starts the count again.
pub fn take() -> (u64, f64, f64) {
    let calls = CALLS.swap(0, Ordering::Relaxed);
    let max = MAX_NS.swap(0, Ordering::Relaxed);
    let total = TOTAL_NS.swap(0, Ordering::Relaxed);
    (calls, max as f64 / 1e6, total as f64 / 1e6)
}
