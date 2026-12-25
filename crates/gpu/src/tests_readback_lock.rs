//! Readbacks poll instead of blocking: a frame
//! thread's readback behind a long submit no longer holds wgpu-core's resource lock, so a present
//! or a resource destroy (the write lock) and the UI thread's queue calls behind it go on.
//! Timing tests (`--ignored`): run them on an idle GPU.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::time::{Duration, Instant};

use crate::tests::gpu;

const SPIN: &str = r"
struct P { iters: u32 }
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@group(0) @binding(1) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var x = id.x;
    for (var i = 0u; i < p.iters; i = i + 1u) {
        x = x * 1664525u + 1013904223u;
    }
    out[id.x] = x;
}
";

/// A compute pass that keeps the GPU busy for a while (`iters` per invocation).
struct Spin {
    pipe: wgpu::ComputePipeline,
    out: wgpu::Buffer,
}

const GROUPS: u32 = 1024;

impl Spin {
    fn new(d: &wgpu::Device) -> Spin {
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("spin"), source: wgpu::ShaderSource::Wgsl(SPIN.into()) });
        let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("spin"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let out = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spin out"),
            size: u64::from(GROUPS) * 64 * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        Spin { pipe, out }
    }

    fn submit(&self, g: &crate::Gpu, iters: u32) -> wgpu::SubmissionIndex {
        let d = &g.ctx.device;
        let p = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spin p"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        g.ctx.queue.write_buffer(&p, 0, &[iters.to_le_bytes(), [0; 4], [0; 4], [0; 4]].concat());
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spin"),
            layout: &self.pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.out.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: p.as_entire_binding() },
            ],
        });
        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("spin") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("spin"), timestamp_writes: None });
            pass.set_pipeline(&self.pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(GROUPS, 1, 1);
        }
        g.ctx.queue.submit([enc.finish()])
    }

    /// The `iters` one pass takes about `ms` with (measured; at most 2^24).
    fn calibrate(&self, g: &crate::Gpu, ms: f64) -> u32 {
        let mut iters = 1u32 << 12;
        loop {
            let t = Instant::now();
            let s = self.submit(g, iters);
            g.ctx.device.poll(wgpu::PollType::Wait { submission_index: Some(s), timeout: Some(Duration::from_secs(5)) }).unwrap();
            let took = t.elapsed().as_secs_f64() * 1e3;
            if took >= ms / 4.0 || iters >= 1 << 24 {
                return ((f64::from(iters) * ms / took.max(0.01)) as u32).clamp(1, 1 << 24);
            }
            iters *= 4;
        }
    }
}

/// A small buffer with a known pattern copied into a staging buffer after the long work: the
/// readback's bytes are the pattern.
fn staged(g: &crate::Gpu, enc: &mut wgpu::CommandEncoder, bytes: &[u8]) -> wgpu::Buffer {
    let d = &g.ctx.device;
    let size = bytes.len() as u64;
    let src = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pattern"),
        size,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    g.ctx.queue.write_buffer(&src, 0, bytes);
    let dst = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    enc.copy_buffer_to_buffer(&src, 0, &dst, 0, size);
    dst
}

/// A readback waiting behind ~400 ms of GPU work doesn't hold up a resource destroy (wgpu-core's
/// write lock, as a surface present takes it) and a `write_buffer` after it beyond a few polls,
/// and its bytes are the copy's. Before 2010 its blocking `poll(Wait)` held the lock until the
/// work finished: the destroy waited for all of it.
#[test]
#[ignore = "needs a GPU; ~400 ms of GPU work: slow"]
fn a_readback_behind_a_long_submit_doesnt_hold_up_the_queue() {
    let Some(g) = gpu() else { return };
    let spin = Spin::new(&g.ctx.device);
    let iters = spin.calibrate(g, 100.0);
    let pattern: Vec<u8> = (0..4096u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
    let victim = g.ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("victim"),
        size: 256,
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let ui =
        g.ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("ui"), size: 256, usage: wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    for _ in 0..4 {
        spin.submit(g, iters);
    }
    let mut enc = g.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("copy") });
    let staging = staged(g, &mut enc, &pattern);
    g.ctx.queue.submit([enc.finish()]);
    let t0 = Instant::now();
    let (read, held) = std::thread::scope(|s| {
        let reader = s.spawn(|| {
            let got = g.ctx.read_buffer(&staging, pattern.len(), pattern.len(), 1);
            (got, t0.elapsed())
        });
        std::thread::sleep(Duration::from_millis(40));
        let t = Instant::now();
        victim.destroy();
        g.ctx.queue.write_buffer(&ui, 0, &[7; 256]);
        let held = t.elapsed();
        (reader.join().unwrap(), held)
    });
    let (got, took) = read;
    assert_eq!(got.unwrap(), pattern, "the readback's bytes");
    eprintln!("readback {:.1} ms; destroy + write_buffer meanwhile {:.2} ms", took.as_secs_f64() * 1e3, held.as_secs_f64() * 1e3);
    if took < Duration::from_millis(200) {
        eprintln!("the GPU finished the long work in {took:?}: inconclusive, skipped");
        return;
    }
    assert!(held < Duration::from_millis(30), "the destroy waited {held:?} behind the readback ({took:?})");
}

/// Readback latency of a small texture right after its submit (median of 60): what polling costs
/// against a blocking wait (upstream's note: sleeping added latency). Prints only.
#[test]
#[ignore = "bench: prints timings, run with --ignored --nocapture"]
fn readback_latency() {
    let Some(g) = gpu() else { return };
    let tex = g.ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("latency"),
        size: wgpu::Extent3d { width: 256, height: 256, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut ms: Vec<f64> = (0..60)
        .map(|_| {
            let t = Instant::now();
            let got = crate::context::Enc::new(&g.ctx).read_texture(&tex, 256, 256, 4);
            assert_eq!(got.map(|b| b.len()), Some(256 * 256 * 4));
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    eprintln!("readback latency 256x256: median {:.3} ms, p90 {:.3} ms", ms[30], ms[54]);
}

/// A layer upload in row bands (a band of three rows here, a ragged last
/// one) gives the texture the image's exact bytes, as one write does.
#[test]
fn an_upload_in_row_bands_is_exact() {
    let Some(g) = gpu() else { return };
    let (w, h) = (64u32, 37u32);
    let mut img = effectcraft_raster::Image::new(w, h);
    for (i, px) in img.data.iter_mut().enumerate() {
        let v = (i as f32 * 0.618_034).fract();
        *px = [v, 1.0 - v, v * 0.5, 1.0];
    }
    let want: Vec<u8> = bytemuck::cast_slice(&img.data).to_vec();
    let banded = g.ctx.image(w, h);
    crate::upload_probe::write_bands(&g.ctx.queue, &banded.texture, &img, 3 * w as usize * 16);
    let got = crate::context::Enc::new(&g.ctx).read_texture(&banded.texture, w, h, 16).unwrap();
    assert_eq!(got, want);
    let whole = g.ctx.upload_image(&img).unwrap();
    assert_eq!(crate::context::Enc::new(&g.ctx).read_texture(&whole.texture, w, h, 16).unwrap(), want);
}
