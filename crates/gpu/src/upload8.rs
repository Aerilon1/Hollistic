//! Uploads of 8-bit images at 4 bytes per pixel instead of 16. A working image is RGBA f32, but
//! in an 8 bpc project almost every uploaded image (decoded 8-bit footage, a quantised layer
//! buffer) holds only the 256 values `effectcraft_raster::expand_u8` makes. Such an image
//! crosses the bus as packed RGBA8 ([`pack`]) and a kernel expands it on the device through a
//! table of those very floats ([`write`]), so the texture is bit for bit what the f32 upload
//! made. A 2560×1440 frame uploads 14 MB instead of 59 MB: on a card behind a narrow PCIe link
//! (a 2080 Ti on PCIe 3.0 ×1 moves ≈ 0.85 GB/s) that is ≈ 17 ms instead of ≈ 70 ms a frame.
//! Images with any other value take the f32 upload; [`pack`] stops at the first one.
//!
//! By default only images of at least [`DEFAULT_MIN_PIXELS`] (4K) are packed:
//! on an RTX 5060 Ti (a wide PCIe link) packing a 1080p frame cost more than the bytes it
//! saved. The W3 walk's 1080p export of 10-bit footage rendered its plain-footage stretches about
//! 25 % slower with it (33 to 50 s of a 150 s sequence: 6.3 s against 5.0 s with the f32 upload,
//! idle), `stab-1080` exported 84 against 96 fps; `seq-4k` kept a few percent from it.
//! [`UPLOAD8_ENV`] packs every size (a card behind a narrow link, the 2080 Ti on PCIe 3.0 ×1) or none.

use std::sync::atomic::{AtomicU8, Ordering};

use effectcraft_raster::Image;
use rayon::prelude::*;

use crate::context::GpuContext;

/// Images from this size (f32 bytes) are packed; smaller ones aren't worth the extra pass.
const PACK_MIN: usize = 1 << 20;

/// The most bytes one `write_buffer` of a packed upload copies (as `upload_probe` bands the
/// f32 uploads: wgpu holds the queue's lock while it copies).
const BAND_BYTES: usize = 8 << 20;

/// `EFFECTCRAFT_UPLOAD8=1` (or `on`) packs 8-bit uploads of every size, `0` (or
/// `off`) none; unset, from [`DEFAULT_MIN_PIXELS`] (read once per process).
pub const UPLOAD8_ENV: &str = "EFFECTCRAFT_UPLOAD8";

/// The fewest pixels a packed upload has by default (3840 × 2160).
pub const DEFAULT_MIN_PIXELS: usize = 3840 * 2160;

/// [`set_packed_uploads`]'s choice: 0 none (the environment decides), 1 every size, 2 none.
static FORCED: AtomicU8 = AtomicU8::new(0);

/// Pack uploads of every size, or none, for the whole process, whatever
/// [`UPLOAD8_ENV`] says (tests and before / after measurements; the pixels are the same).
#[doc(hidden)]
pub fn set_packed_uploads(on: bool) {
    FORCED.store(if on { 1 } else { 2 }, Ordering::Relaxed);
}

/// Whether `GpuContext::upload_image` packs an 8-bit image of `pixels` pixels
/// ([`set_packed_uploads`], else [`UPLOAD8_ENV`], else from [`DEFAULT_MIN_PIXELS`]).
pub(crate) fn packs(pixels: usize) -> bool {
    static ENV: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let mode = match FORCED.load(Ordering::Relaxed) {
        0 => *ENV.get_or_init(|| env_mode(std::env::var(UPLOAD8_ENV).ok().as_deref())),
        forced => forced,
    };
    decide(mode, pixels)
}

/// The mode the environment variable's value asks for (as [`FORCED`]'s values).
fn env_mode(env: Option<&str>) -> u8 {
    match env.map(str::trim) {
        Some("1" | "on") => 1,
        Some("0" | "off") => 2,
        _ => 0,
    }
}

/// [`packs`] for a mode (as [`FORCED`]'s values) and an image of `pixels` pixels.
fn decide(mode: u8, pixels: usize) -> bool {
    match mode {
        1 => true,
        2 => false,
        _ => pixels >= DEFAULT_MIN_PIXELS,
    }
}

/// The expansion kernel and its value table.
pub(crate) struct Upload8 {
    bgl: wgpu::BindGroupLayout,
    pipe: wgpu::ComputePipeline,
    lut: wgpu::Buffer,
}

/// The float `expand_u8` makes of each byte value.
fn lut() -> [f32; 256] {
    std::array::from_fn(|k| effectcraft_raster::expand_u8([k as u8; 4])[0])
}

impl Upload8 {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Upload8, String> {
        crate::context::init_resource(device, "upload8", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("upload8"),
                source: wgpu::ShaderSource::Wgsl(include_str!("shaders/upload8.wgsl").into()),
            });
            let storage =
                wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None };
            let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("upload8"),
                entries: &[
                    entry(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
                    entry(1, storage),
                    entry(2, storage),
                    entry(
                        3,
                        wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: crate::context::FORMAT,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                    ),
                ],
            });
            let layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("upload8"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("upload8"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("upload8"),
                compilation_options: Default::default(),
                cache: None,
            });
            let table = lut();
            let lut = crate::context::buffer_init(device, queue, Some("upload8 table"), bytemuck::cast_slice(&table), wgpu::BufferUsages::STORAGE);
            Upload8 { bgl, pipe, lut }
        })
    }
}

/// `img` as packed RGBA8 (red in the low byte) when it is large enough to be worth it and every
/// channel of every pixel is bit for bit one of `expand_u8`'s values; `None` otherwise.
pub(crate) fn pack(img: &Image) -> Option<Vec<u32>> {
    let n = (img.width as usize).checked_mul(img.height as usize)?;
    if n != img.data.len() || n.saturating_mul(16) < PACK_MIN {
        return None;
    }
    let table = lut();
    // (a value off the grid, out of range, negative zero or NaN maps to a byte whose float
    // differs from it)
    let byte = |v: f32| -> Option<u32> {
        let k = (v * 255.0 + 0.5) as u32;
        (table.get(k as usize)?.to_bits() == v.to_bits()).then_some(k)
    };
    const CHUNK: usize = 1 << 14;
    let mut out = vec![0u32; n];
    let ok = img.data.par_chunks(CHUNK).zip(out.par_chunks_mut(CHUNK)).all(|(src, dst)| {
        src.iter().zip(dst).all(|(p, d)| {
            let (Some(r), Some(g), Some(b), Some(a)) = (byte(p[0]), byte(p[1]), byte(p[2]), byte(p[3])) else { return false };
            *d = r | g << 8 | b << 16 | a << 24;
            true
        })
    });
    ok.then_some(out)
}

/// Write packed pixels `px` (`w`×`h`, from [`pack`]) into the working texture `texture` and
/// submit at once: before anything an open encoder records later, as `Queue::write_texture`
/// would. `false`: nothing was written (the buffer is over the device's limits, or its
/// allocation failed); the caller uploads the f32 image instead.
pub(crate) fn write(g: &GpuContext, up: &Upload8, px: &[u32], w: u32, h: u32, texture: &wgpu::Texture) -> bool {
    let bytes: &[u8] = bytemuck::cast_slice(px);
    let size = bytes.len() as u64;
    let limits = g.device.limits();
    if px.len() != w as usize * h as usize || size == 0 || size > limits.max_storage_buffer_binding_size || size > limits.max_buffer_size {
        return false;
    }
    let mut dims = [0u8; 16];
    dims[..4].copy_from_slice(&w.to_le_bytes());
    dims[4..8].copy_from_slice(&h.to_le_bytes());
    let made = crate::context::init_resource(&g.device, "upload8 buffers", || {
        let buf = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("upload8 pixels"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ub = g.buffer_init(Some("upload8 dims"), &dims, wgpu::BufferUsages::UNIFORM);
        (buf, ub)
    });
    let (buf, ub) = match made {
        Ok(b) => b,
        Err(e) => {
            log::warn!(target: "effectcraft_gpu", "packed upload: {e}");
            return false;
        }
    };
    // In bands, so other threads' queue calls get in between (`upload_probe`).
    let mut at = 0usize;
    for chunk in bytes.chunks(BAND_BYTES) {
        g.queue.write_buffer(&buf, at as u64, chunk);
        at += chunk.len();
    }
    let view = texture.create_view(&Default::default());
    let group = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("upload8"),
        layout: &up.bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: up.lut.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&view) },
        ],
    });
    let mut enc = g.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("upload8") });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("upload8"), timestamp_writes: None });
        pass.set_pipeline(&up.pipe);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
    }
    g.queue.submit([enc.finish()]);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(w: u32, h: u32, f: impl Fn(usize) -> [f32; 4]) -> Image {
        Image { width: w, height: h, data: (0..(w * h) as usize).map(f).collect() }
    }

    /// By default only 4K and larger images are packed: on the 5060 Ti packing a
    /// 1080p frame made a 1080p export of 10-bit footage about 25 % slower in its plain stretches.
    #[test]
    fn packed_uploads_are_for_4k_and_larger_by_default() {
        assert!(!decide(env_mode(None), 1920 * 1080), "1080p: the f32 upload");
        assert!(!decide(env_mode(None), 2560 * 1440));
        assert!(decide(env_mode(None), 3840 * 2160) && decide(env_mode(None), 6000 * 4000), "4K and larger: packed");
        assert!(decide(env_mode(Some(" on ")), 1920 * 1080) && decide(env_mode(Some("1")), 1920 * 1080), "the variable packs every size");
        assert!(!decide(env_mode(Some("off")), 3840 * 2160) && !decide(env_mode(Some("0")), 3840 * 2160), "or none");
        assert!(!decide(env_mode(Some("2")), 1920 * 1080), "anything else: the default");
    }

    #[test]
    fn packs_only_images_on_the_8_bit_grid() {
        let on = img(512, 512, |i| effectcraft_raster::expand_u8([(i % 256) as u8, (i / 256 % 256) as u8, 7, 255]));
        let px = pack(&on).unwrap();
        assert_eq!(px[3], 3 | (7 << 16) | (255 << 24));
        assert_eq!(px[300], (300 % 256) | (1 << 8) | (7 << 16) | (255 << 24));
        for bad in [0.5, -0.0, f32::NAN, 1.0 + f32::EPSILON, -1.0 / 255.0, 2.0] {
            let mut off = on.clone();
            off.data[100_000][1] = bad;
            assert!(pack(&off).is_none(), "{bad}");
        }
        // Too small to bother.
        assert!(pack(&img(16, 16, |_| [0.0; 4])).is_none());
    }

    /// A packed upload reads back bit for bit as the image it was made of, at a quarter of the
    /// bytes; an image off the grid uploads as f32, also unchanged. Skips without an adapter.
    #[test]
    fn packed_uploads_read_back_bit_for_bit() {
        let Some(gpu) = crate::tests::gpu() else { return };
        let g = gpu.context();
        // (1080p and smaller aren't packed by default; the pixels are the same
        // either way, so the other tests of this binary don't mind)
        set_packed_uploads(true);
        // (odd sizes: rows that don't fill the last workgroup)
        let on = img(723, 411, |i| effectcraft_raster::expand_u8([(i * 7 % 256) as u8, (i % 251) as u8, (i / 3 % 256) as u8, (255 - i % 256) as u8]));
        let mut off = on.clone();
        off.data[5000] = [0.3, 0.2, 0.1, 0.9];
        for (image, packed) in [(&on, true), (&off, false)] {
            let before = g.transfer_stats().upload_bytes;
            let tex = g.upload_image(image).unwrap();
            let up = g.transfer_stats().upload_bytes - before;
            assert_eq!(up as usize, image.data.len() * if packed { 4 } else { 16 });
            let back = crate::context::Enc::new(g).download(&tex).unwrap();
            assert!(back.data.iter().flatten().zip(image.data.iter().flatten()).all(|(a, b)| a.to_bits() == b.to_bits()), "packed {packed}");
        }
    }
}
